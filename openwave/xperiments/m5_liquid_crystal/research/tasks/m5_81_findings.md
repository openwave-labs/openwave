# M5.81, findings: the author's charge kit rerun, the border of light on 24⁴ and 32⁴, the charges' mass on 24⁴

## 1. What this is

> The record of [M5.81](m5_81_task_details.md) under its plan (sections 1 to 9), its Amendment 1 (section 10: one extra reading on 16⁴) and its Amendment 2 (section 11: the wall cap of the go), run once from the scripts and the archive whose hashes are in § 9. The runs, the readers and this page are the work of AI agents; the text was drafted with that assistance. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). Numbers: [`m5_81_summary.json`](../data/m5_81_summary.json); raw outputs: [`m5_81_outputs/`](../data/m5_81_outputs/); receipt: [`m5_81_receipt.json`](../data/m5_81_receipt.json).

**The ask.** The author's comment of 2026-12-27 asked for a rerun of seven scripts of a kit and listed six requests open to any reader. This task took the reruns and requests 1 and 2: "`flux4d.c` on 24⁴ and 32⁴ cells near α = 0.160: is the border sharp, and what is the force just below it?" and "`dual4d.c` (the same sum with light done exactly, so only lines of charge are left) on 24⁴ and 32⁴ with a core of 1.895 to 1.91 ħ: how small does the charge's mass get, and does α keep running as one loop?" The plan took `dual4d.c` on 24⁴ only. On 2026-12-28 the author asked for one extra reading, `flux4d.c` on 16⁴ at the same couplings, and withdrew the two numbers that request 1 quoted.

**What ran.** The seven scripts as shipped; six gate runs of `dual4d.c` on 8⁴; the pilot of part D on 16⁴; 72 runs of `flux4d.c` on 24⁴ and 32⁴ (part F); 12 runs of `dual4d.c` on 24⁴ (part D); 36 runs of `flux4d.c` on 16⁴ (part X). Every job ended with its output; none was cut, stopped or run twice. The kit computes on a changed action, not the action on which cells of this column were read, so no cell of [`MODELS.md`](../../../../../MODELS.md) is read from it.

**Compute.** About 502 core-hours on 12 cores of one workstation (each job's time on one core, summed): part F 338, part D 149, part X 14, the reruns, the gate runs and the pilot together 0.8. The last job ended in the 43rd hour of the go, so the extension of Amendment 2 was not used.

**The reruns.** All seven scripts ran to their end with exit code 0, and each of the 120 lines that the plan's rule counts as a check ended on the script's own `PASS` or `ok`: every one counts as REPRODUCED (§ 3). Of those lines, 83 rest on programs that ran afresh on this machine and 37 evaluate runs that the kit ships (9 of `quick405.py`, 18 of `quick407.py`, 10 of `quick408.py`). So the rerun shows that the kit's programs return, on a second machine and compiler, numbers inside the kit's own tolerances for the 83; for the 37 it repeats the kit's arithmetic on the kit's stored runs. It is not a reading of a row of this column.

**The words and flags that appear below, as the plan defines them** (sections 6 and 10):

| Word Or Flag | Rule |
| --- | --- |
| STARTS TOGETHER | the six `V*m2` of a coupling lie within a factor of 1.5 |
| STARTS APART | every `V*m2` of one start is more than 3 times every value of the other; the higher start keeps at least 0.8 of its value between its runs with 10,000 and 20,000 sweeps of thermalization, and the lower start at most doubles |
| NEITHER | anything else |
| FILLED | in every run of a core the ratio of 1 − α(k)/α at the longest wave to that at the fourth is more than 4 |
| WITHIN 5 PERCENT | a loop of strength one, of a mass between 0.005 and 3, lies within 5 percent of the mean of the runs at each of the four longest waves |
| NOT WITHIN 5 PERCENT | no such loop does |
| BETWEEN (flag) | set unless that ratio is under 2.2 in every run |
| LOW PRECISION (flag) | the scatter of the mean at a wave is over 2.5 percent |
| MASS AT AN END OF THE RANGE (flag) | the mass of the mean or of a run lies within 2 percent of 0.005 or of 3 |

**Part F, the words.** At each of the six couplings, on 24⁴ and on 32⁴, the rule returned STARTS TOGETHER: the six runs of a coupling, three from the ordered start and three from the random start at 10,000, 15,000 and 20,000 sweeps of thermalization, gave a `V*m2` within a factor of 1.5. No coupling returned STARTS APART or NEITHER (§ 4).

| K | α = πK | 24⁴: Word | 24⁴: Largest Over Smallest `V*m2` | 32⁴: Word | 32⁴: Largest Over Smallest `V*m2` |
| --- | --- | --- | --- | --- | --- |
| 0.05000 | 0.1571 | STARTS TOGETHER | 1.069 | STARTS TOGETHER | 1.037 |
| 0.05061 | 0.1590 | STARTS TOGETHER | 1.042 | STARTS TOGETHER | 1.067 |
| 0.05120 | 0.1608 | STARTS TOGETHER | 1.494 | STARTS TOGETHER | 1.305 |
| 0.05160 | 0.1621 | STARTS TOGETHER | 1.037 | STARTS TOGETHER | 1.011 |
| 0.05200 | 0.1634 | STARTS TOGETHER | 1.013 | STARTS TOGETHER | 1.012 |
| 0.05300 | 0.1665 | STARTS TOGETHER | 1.007 | STARTS TOGETHER | 1.005 |

One of the twelve words stands close to its threshold: at K = 0.0512 on 24⁴ the six values span a factor of 1.494, against the 1.5 of the rule; a largest value half a percent higher, or a smallest value half a percent lower, would have returned NEITHER. Between the rows of K = 0.05061 and K = 0.0512, `V*m2` rises from about 2 to between 49 and 74 on 24⁴ and between 146 and 191 on 32⁴, and the strength of light at the longest wave falls from between 0.63 and 0.73 to between 0.24 and 0.30 on 24⁴ and between 0.18 and 0.20 on 32⁴; both go on changing at the higher couplings. The scan has no coupling between those two, 0.0006 apart in K. As the plan states, such a change is seen only as a difference between rows: this record gives no verdict on whether the border is sharp, and selects no coupling as the one just below it. STARTS TOGETHER says that the six runs ended within a factor of 1.5 of each other in `V*m2`; it does not say that longer runs would.

**Part F, the force read from the waves.** The plan prints it at every coupling and selects none; the full tables are in § 4. Of the six runs of a coupling, α over their mean strength of light at the longest wave, with the error from their spread:

| K | α = πK | 24⁴ | 32⁴ |
| --- | --- | --- | --- |
| 0.05000 | 0.1571 | 0.217 ± 0.003 | 0.221 ± 0.003 |
| 0.05061 | 0.1590 | 0.233 ± 0.004 | 0.235 ± 0.004 |
| 0.05120 | 0.1608 | 0.596 ± 0.018 | 0.840 ± 0.014 |
| 0.05160 | 0.1621 | 2.271 ± 0.017 | 3.776 ± 0.024 |
| 0.05200 | 0.1634 | 3.494 ± 0.016 | 5.966 ± 0.037 |
| 0.05300 | 0.1665 | 6.236 ± 0.026 | 10.765 ± 0.015 |

The longest wave is one turn over the side of the box, so it is a different wave on each size. The force is a reading: the paper does not name its estimator, and the author asked on the thread to keep this one. By Amendment 1 no force of this task is set beside the two withdrawn numbers.

**Part D, the words** (§ 5):

| Core μ | Word | Flags | Mass Of The Core At Strength One, In Units Of The Cell |
| --- | --- | --- | --- |
| 1.895 | NOT WITHIN 5 PERCENT | BETWEEN, LOW PRECISION, MASS AT AN END OF THE RANGE | none: the fit of every run sits at 0.005, the lower end of the range, which is the end of the search and not a mass |
| 1.900 | WITHIN 5 PERCENT | LOW PRECISION, MASS AT AN END OF THE RANGE | 0.043 ± 0.029; the three runs give 0.022, 0.005 and 0.101 |
| 1.905 | WITHIN 5 PERCENT | none | 0.165 ± 0.004 |
| 1.910 | WITHIN 5 PERCENT | none | 0.232 ± 0.002 |

Three limits of the plan go with this table. First, WITHIN 5 PERCENT does not exclude a loop of another strength at another mass: with four waves the mass takes up most of a change in the strength. A print formed after the run (§ 5) shows how much: with the strength free, loops within 5 percent of the mean at all four waves have masses from 0.154 to 0.403 at the core 1.910 and from 0.083 to 0.279 at the core 1.905. So the masses above are masses at strength one, and the word does not show that α runs as one loop of that strength and no other. Second, by the plan's control C-7 the error of a mass from three runs is too small, and a mass of this table is to be read with about twice its printed error. Third, under LOW PRECISION the runs scatter too much for the word to separate a loop from another curve: that holds for WITHIN 5 PERCENT at the core 1.900, where one run also fits at the end of the range, and for NOT WITHIN 5 PERCENT at the core 1.895, which the plan reads as possibly scatter. No core was FILLED, and none is selected as the one with the smallest mass. Every run of part D starts from an empty box, so part D has no counterpart of the two starts of part F.

**Part X, the extra reading** (§ 6) is a table without a word, as Amendment 1 registered it: the strength of light at the wave 16 cells long, on 16⁴ where it is the longest wave and on 32⁴ where it is the second.

| What The Run Gives | What It Does Not Give |
| --- | --- |
| the seven scripts of the kit, run as shipped on a second machine: 83 checks on programs run afresh and 37 on the kit's kept runs, every one inside the kit's own tolerance | a reading of any row of this column: the kit computes on a changed action; a fresh run behind the 37 |
| at six couplings from α = 0.157 to 0.167, on 24⁴ and 32⁴, six runs each whose `V*m2` lie within a factor of 1.5, from two starts and three thermalizations | a statement that the border is sharp or smooth; runs longer than 20,000 sweeps of thermalization; a coupling between 0.05061 and 0.0512 |
| the force read from the waves at each of those couplings and sizes, run by run | "the force just below the border": no coupling is selected, and the estimator is a reading |
| on 24⁴, at α = 1/137.036, the four longest waves of three runs at each of four cores, and the mass of the free loop of strength one that comes closest | the smallest mass the charge can have; that α runs as one loop of strength one and no other; a statement on 32⁴; a second start; a word on whether light and a filled box are two states at a core |
| the strength of light at one wavelength on two boxes, 16⁴ and 32⁴, at the six couplings | a statement on whether the border moves with the box |

**Scope**: the two programs of the author's kit as shipped (`flux4d.c`, all histories of one axis on cells of flat 4D; `dual4d.c`, closed lines of charges with light summed exactly), on periodic boxes of 16⁴, 24⁴ and 32⁴ cells, at the couplings, cores, starts and run lengths of the plan; it licenses the printed tables and the words of sections 3 to 6 as their rules define them, and it licenses no statement on the action of this column's cells, on a box larger than 32⁴, on runs longer than these, on a particle, and no move of any mark.

## 2. The programs and the reads

Both programs belong to the kit and are run unchanged; their sources are not tracked in this repository (the kit is filed in the local corpus, [`_CITATIONS.md`](../../theory/_CITATIONS.md)). The definitions below are those of the two sources as read; the lines named are lines of those sources.

**`flux4d.c`.** A unit vector $`n_x`$ on the sites of a periodic box of $`V = L^4`$ cells, with a flux $`F_p`$ on every plaquette p (half the solid angle the axis covers on it, whole coverings inside a cell included). The sum over histories has the weight

```math
e^{-S} , \qquad S = \frac{K}{2} \sum_{p} F_{p}^{2} , \qquad \alpha = \pi K
```

(the program's second coupling B is zero in every run of this task). The two quantities read from a run's line are averages over its 2,000 measurements:

```math
V m_{2} = \frac{1}{V} \Big\lvert \sum_{x} n_{x} \Big\rvert^{2} , \qquad F_{\mathrm{in}}(q) = \frac{1}{9} \sum_{d=1}^{3} \sum_{p \ni d} \frac{1}{V} \Big\lvert \sum_{x} F_{p}(x)\, e^{i q x_{d}} \Big\rvert^{2}
```

where d runs over the three directions of space and p over the three plaquettes that contain d. The line prints `V*m2`, then `K*Fin(k)`, which is $`K F_{\mathrm{in}}`$ at the longest wave $`q = 2\pi/L`$, and `K*Fin(2k)`, the same at the second wave $`q = 4\pi/L`$. The force read from the waves is

```math
f = \frac{\alpha}{K F_{\mathrm{in}}(2\pi/L)}
```

**`dual4d.c`.** Whole currents $`j`$ on the links of the same box, closed lines only, with the weight

```math
\exp\Big( -\mu \sum \lvert j \rvert - 2\pi^{2} K \sum j\, D\, j \Big)
```

where μ is the cost of the core and D the inverse of the lattice Laplacian. Its line prints the density of lines, the acceptance and, for the four longest waves k = 1 to 4 with $`q_k = 2\pi k/L`$, the ratio

```math
\frac{\alpha(k)}{\alpha} = 1 - \frac{4\pi^{2} K}{\hat{q}_{k}^{2}}\, y_{k} , \qquad y_{k} = \frac{1}{12} \sum_{h} \sum_{a \neq h} \frac{1}{V} \Big\langle \Big\lvert \sum_{x} j_{a}(x)\, e^{i q_{k} x_{h}} \Big\rvert^{2} \Big\rangle , \qquad \hat{q}_{k} = 2 \sin\frac{q_{k}}{2}
```

where h and a run over the four directions. The reader forms the response $`y_k`$ back from the printed ratio and compares it with the closed loop of one free charge without spin, of mass M, on the same cells, at strength one:

```math
w = \frac{1}{2\,(3 + \cosh M)} , \qquad G(p) = \frac{1}{1 - 2 w \sum_{\nu} \cos p_{\nu}} , \qquad \ell_{k}(M) = \Big\langle 4 w^{2} \sin^{2}(p_{0})\, G(p)\, \big( G(p) - G(p + q_{k} e_{1}) \big) \Big\rangle_{p}
```

with p over the momenta of the box, ν over the four directions and $`e_1`$ the unit vector of one direction other than 0. The mass of a run, or of the mean of the runs, is the M between 0.005 and 3 that makes the largest of the four relative deviations $`\lvert y_k / \ell_k(M) - 1 \rvert`$ smallest; no weight and no printed error enters.

**From the equations to the code.**

| Quantity | Where |
| --- | --- |
| the weight of `flux4d.c`; `V*m2`; $`F_{\mathrm{in}}`$; the printed line | the kit's `histories/flux4d.c`, lines 68, 91, 95 and 107 |
| the weight of `dual4d.c`; $`y_k`$; the printed line | the kit's `histories/dual4d.c`, lines 18, 21 and 22 |
| the jobs of parts F and X, their seeds and names | [`m5_81_run.py`, `jobs_F`](../scripts/m5_81_run.py#L116) |
| the jobs of part D, the pilot and the gate runs | [`m5_81_run.py`, `jobs_dual`](../scripts/m5_81_run.py#L131) |
| `V*m2`, `K*Fin(k)` and `K*Fin(2k)` read from a line | [`m5_81_read.py`, `parse_flux`](../scripts/m5_81_read.py#L78) and [`parse_flux2`](../scripts/m5_81_read.py#L88) |
| the word of a coupling | [`point_word`](../scripts/m5_81_read.py#L199) |
| the force read from the waves | [`force_of`](../scripts/m5_81_read.py#L212) and [`point_row`](../scripts/m5_81_read.py#L220) |
| the table of the extra reading | [`read_extra`](../scripts/m5_81_read.py#L277) |
| the density of lines, the acceptance and α(k)/α read from a line | [`parse_dual`](../scripts/m5_81_read.py#L97) |
| the loop $`\ell_k(M)`$ | [`loop`](../scripts/m5_81_read.py#L346) |
| the response $`y_k`$ | [`response`](../scripts/m5_81_read.py#L362) |
| the mass at strength one, and the fit with the strength free | [`fit_mass`](../scripts/m5_81_read.py#L375), [`fit_two`](../scripts/m5_81_read.py#L397) |
| the word and the flags of a core | [`core_row`](../scripts/m5_81_read.py#L411) |
| the gates and the cut rule of the pilot | [`gate`](../scripts/m5_81_read.py#L150), [`build_gate`](../scripts/m5_81_read.py#L159), [`read_pilot`](../scripts/m5_81_read.py#L462) |

## 3. Part R and the gates

| Script | Exit Code | Checks REPRODUCED | Checks NOT REPRODUCED | The Script |
| --- | --- | --- | --- | --- |
| `quick396.py` | 0 | 31 | 0 | RUN |
| `quick405.py` | 0 | 22 | 0 | RUN |
| `quick406.py` | 0 | 8 | 0 | RUN |
| `quick407.py` | 0 | 21 | 0 | RUN |
| `quick408.py` | 0 | 15 | 0 | RUN |
| `quick411.py` | 0 | 5 | 0 | RUN |
| `quick398.py` | 0 | 18 | 0 | RUN |

A line counts as a check when it starts with `PASS` or ends with `PASS` or `ok`, as section 3 of the plan fixes (22 of the 120 lines end with `ok`, those of `quick405.py`); the last line of a script, which sums its checks, is not a check. `quick398.py` has 18 such lines and its own last line sums 17 checks: two of its lines carry the same name. By the scripts' own sums the total is 119. The printed lines of the seven scripts are in [`m5_81_outputs/`](../data/m5_81_outputs/) as `R_<script>.txt`, with the rows each script wrote for its checks as `R_<script>.json` and its exit code as `R_<script>.rc`.

**The gate of part F,** read from the 22 rows of `histories/quick405.py`: OPEN, every check inside its tolerance. Of those checks, 13 run `flux4d.c` afresh and 9 evaluate runs the kit ships. **The first gate of part D,** from the 15 rows of `histories/quick408.py`: OPEN, every check inside; 10 of them evaluate runs the kit ships, and the script runs `dual4d.c` afresh for one number, the density of lines. **The build gate,** which the plan added for that reason: six fresh runs of `dual4d.c` on 8⁴ at the core 1.93 against the kit's 20 kept runs, OPEN.

| Quantity | Mean Of The 6 Fresh Runs | Mean Of The 20 Kept Runs | Apart, In Combined Errors (Limit 4) | Scatter, Fresh Over Kept (Limit 3) |
| --- | --- | --- | --- | --- |
| density of lines | 0.0102625 | 0.0102255 | 0.93 | 1.52 |
| α(k)/α, k = 1 | 0.9996765 | 0.9996792 | 0.40 | 1.51 |
| α(k)/α, k = 2 | 0.9997375 | 0.9997404 | 1.31 | 1.86 |
| α(k)/α, k = 3 | 0.9997742 | 0.9997745 | 0.24 | 1.80 |
| α(k)/α, k = 4 | 0.9997840 | 0.9997856 | 1.19 | 1.48 |

**The pilot of part D** (16⁴, one run a core) cut no core: no ratio above 4, no acceptance above 0.0045. Its lines are a pilot; no word on 24⁴ is drawn from them.

| Core μ | Density Of Lines | Acceptance | Ratio, Longest Over Fourth Wave | Cut |
| --- | --- | --- | --- | --- |
| 1.895 | 0.013954 | 0.0036 | 2.029 | no |
| 1.900 | 0.012923 | 0.0033 | 1.675 | no |
| 1.905 | 0.012399 | 0.0031 | 1.499 | no |
| 1.910 | 0.011915 | 0.0030 | 1.467 | no |

## 4. Part F: the tables

The three numbers of a cell are the runs with 10,000, 15,000 and 20,000 sweeps of thermalization, each its own chain with its own seed. Start 0 is the ordered start (all axes parallel), start 1 the random one. The program prints neither its start nor its thermalization, so those two are taken from the name the driver gave the file. The column "Largest Over Smallest Of The Six" is the quantity the rule compares with 1.5; it was formed after the run from the six values beside it.

### 4.1 On 24⁴

| K | α = πK | `V*m2`, Start 0 (10,000, 15,000, 20,000) | `V*m2`, Start 1 | Largest Over Smallest Of The Six | Word |
| --- | --- | --- | --- | --- | --- |
| 0.05000 | 0.1571 | 1.63, 1.59, 1.70 | 1.67, 1.67, 1.67 | 1.069 | STARTS TOGETHER |
| 0.05061 | 0.1590 | 2.00, 1.92, 1.97 | 2.00, 1.95, 1.96 | 1.042 | STARTS TOGETHER |
| 0.05120 | 0.1608 | 63.36, 57.20, 49.20 | 73.50, 61.85, 62.05 | 1.494 | STARTS TOGETHER |
| 0.05160 | 0.1621 | 734.67, 740.22, 716.92 | 742.78, 715.99, 727.18 | 1.037 | STARTS TOGETHER |
| 0.05200 | 0.1634 | 1364.95, 1382.26, 1365.00 | 1371.12, 1375.19, 1373.62 | 1.013 | STARTS TOGETHER |
| 0.05300 | 0.1665 | 3012.75, 2995.80, 2999.46 | 2999.73, 3014.79, 2993.30 | 1.007 | STARTS TOGETHER |

On 24⁴: STARTS TOGETHER at 0.05000, 0.05061, 0.05120, 0.05160, 0.05200, 0.05300; STARTS APART at none; NEITHER at none; INCOMPLETE at none; couplings without a run: none; the size is RUN.

| K | `K*Fin(k)`, Start 0 (10,000, 15,000, 20,000) | `K*Fin(k)`, Start 1 |
| --- | --- | --- |
| 0.05000 | 0.7224, 0.7329, 0.7145 | 0.6894, 0.7657, 0.7129 |
| 0.05061 | 0.6524, 0.6826, 0.6736 | 0.6585, 0.6997, 0.7298 |
| 0.05120 | 0.2515, 0.2817, 0.2992 | 0.2442, 0.2674, 0.2752 |
| 0.05160 | 0.0708, 0.0694, 0.0727 | 0.0715, 0.0711, 0.0728 |
| 0.05200 | 0.0463, 0.0470, 0.0470 | 0.0474, 0.0468, 0.0460 |
| 0.05300 | 0.0267, 0.0268, 0.0268 | 0.0270, 0.0267, 0.0262 |

The force read from the waves: of each run, α over its strength of light; of each start, α over the mean of its three runs and, in brackets, the factor between the largest and the smallest of the three strengths; of the six runs, where the word is STARTS TOGETHER. The error of a force is α times the error of the mean strength over the square of that mean, the error of the mean being the spread of the runs over the root of their number; it is not the spread of the forces of the single runs.

| K | Force Of Each Run, Start 0 | Force Of Each Run, Start 1 | Force Of Start 0 (Factor) | Force Of Start 1 (Factor) | Force Of The Six Runs |
| --- | --- | --- | --- | --- | --- |
| 0.05000 | 0.217, 0.214, 0.220 | 0.228, 0.205, 0.220 | 0.217 ± 0.002 (1.03) | 0.217 ± 0.007 (1.11) | 0.217 ± 0.003 |
| 0.05061 | 0.244, 0.233, 0.236 | 0.241, 0.227, 0.218 | 0.237 ± 0.003 (1.05) | 0.228 ± 0.007 (1.11) | 0.233 ± 0.004 |
| 0.05120 | 0.640, 0.571, 0.538 | 0.659, 0.602, 0.584 | 0.580 ± 0.029 (1.19) | 0.613 ± 0.022 (1.13) | 0.596 ± 0.018 |
| 0.05160 | 2.290, 2.336, 2.230 | 2.267, 2.280, 2.227 | 2.284 ± 0.031 (1.05) | 2.258 ± 0.016 (1.02) | 2.271 ± 0.017 |
| 0.05200 | 3.528, 3.476, 3.476 | 3.446, 3.491, 3.551 | 3.493 ± 0.017 (1.02) | 3.496 ± 0.030 (1.03) | 3.494 ± 0.016 |
| 0.05300 | 6.236, 6.213, 6.213 | 6.167, 6.236, 6.355 | 6.221 ± 0.008 (1.00) | 6.252 ± 0.055 (1.03) | 6.236 ± 0.026 |

### 4.2 On 32⁴

| K | α = πK | `V*m2`, Start 0 (10,000, 15,000, 20,000) | `V*m2`, Start 1 | Largest Over Smallest Of The Six | Word |
| --- | --- | --- | --- | --- | --- |
| 0.05000 | 0.1571 | 1.66, 1.61, 1.61 | 1.63, 1.62, 1.67 | 1.037 | STARTS TOGETHER |
| 0.05061 | 0.1590 | 2.02, 2.04, 2.04 | 1.93, 2.06, 2.00 | 1.067 | STARTS TOGETHER |
| 0.05120 | 0.1608 | 180.63, 183.81, 146.23 | 156.49, 190.85, 169.98 | 1.305 | STARTS TOGETHER |
| 0.05160 | 0.1621 | 2222.53, 2217.74, 2222.03 | 2206.95, 2231.24, 2222.60 | 1.011 | STARTS TOGETHER |
| 0.05200 | 0.1634 | 4242.77, 4277.26, 4286.44 | 4291.64, 4255.78, 4242.84 | 1.012 | STARTS TOGETHER |
| 0.05300 | 0.1665 | 9356.70, 9337.00, 9359.22 | 9378.64, 9379.59, 9371.89 | 1.005 | STARTS TOGETHER |

On 32⁴: STARTS TOGETHER at 0.05000, 0.05061, 0.05120, 0.05160, 0.05200, 0.05300; STARTS APART at none; NEITHER at none; INCOMPLETE at none; couplings without a run: none; the size is RUN.

| K | `K*Fin(k)`, Start 0 (10,000, 15,000, 20,000) | `K*Fin(k)`, Start 1 |
| --- | --- | --- |
| 0.05000 | 0.6822, 0.7085, 0.7181 | 0.7097, 0.7427, 0.7003 |
| 0.05061 | 0.6993, 0.6812, 0.6956 | 0.6723, 0.6853, 0.6277 |
| 0.05120 | 0.1814, 0.1869, 0.2000 | 0.1990, 0.1852, 0.1959 |
| 0.05160 | 0.0423, 0.0432, 0.0428 | 0.0434, 0.0421, 0.0438 |
| 0.05200 | 0.0278, 0.0270, 0.0279 | 0.0272, 0.0269, 0.0275 |
| 0.05300 | 0.0154, 0.0155, 0.0155 | 0.0155, 0.0154, 0.0155 |

| K | Force Of Each Run, Start 0 | Force Of Each Run, Start 1 | Force Of Start 0 (Factor) | Force Of Start 1 (Factor) | Force Of The Six Runs |
| --- | --- | --- | --- | --- | --- |
| 0.05000 | 0.230, 0.222, 0.219 | 0.221, 0.211, 0.224 | 0.223 ± 0.003 (1.05) | 0.219 ± 0.004 (1.06) | 0.221 ± 0.003 |
| 0.05061 | 0.227, 0.233, 0.229 | 0.236, 0.232, 0.253 | 0.230 ± 0.002 (1.03) | 0.240 ± 0.006 (1.09) | 0.235 ± 0.004 |
| 0.05120 | 0.887, 0.861, 0.804 | 0.808, 0.869, 0.821 | 0.849 ± 0.025 (1.10) | 0.832 ± 0.018 (1.07) | 0.840 ± 0.014 |
| 0.05160 | 3.832, 3.752, 3.788 | 3.735, 3.851, 3.701 | 3.790 ± 0.023 (1.02) | 3.761 ± 0.045 (1.04) | 3.776 ± 0.024 |
| 0.05200 | 5.876, 6.050, 5.855 | 6.006, 6.073, 5.940 | 5.926 ± 0.061 (1.03) | 6.006 ± 0.038 (1.02) | 5.966 ± 0.037 |
| 0.05300 | 10.812, 10.742, 10.742 | 10.742, 10.812, 10.742 | 10.765 ± 0.023 (1.01) | 10.765 ± 0.023 (1.01) | 10.765 ± 0.015 |

No file of part F was set aside: the line of every file carries the size, the coupling, B = 0 and R = 0 of its name.

## 5. Part D: the tables

`dual4d.c` on 24⁴ at K = 0.0023228 (α = 1/137.036), three runs a core with 1,000, 1,500 and 2,000 sweeps of thermalization, each followed by 2,000 measurements 2 sweeps apart; every run starts from an empty box.

| Core μ | Density Of Lines (1,000, 1,500, 2,000) | Acceptance | Ratio, Longest Over Fourth Wave | Word | Flags |
| --- | --- | --- | --- | --- | --- |
| 1.895 | 0.014024, 0.013881, 0.014072 | 0.0036, 0.0036, 0.0036 | 2.104, 1.847, 2.235 | NOT WITHIN 5 PERCENT | BETWEEN, LOW PRECISION, MASS AT AN END OF THE RANGE |
| 1.900 | 0.013219, 0.013211, 0.013101 | 0.0034, 0.0034, 0.0034 | 1.653, 1.776, 1.478 | WITHIN 5 PERCENT | LOW PRECISION, MASS AT AN END OF THE RANGE |
| 1.905 | 0.012472, 0.012465, 0.012517 | 0.0032, 0.0032, 0.0032 | 1.403, 1.382, 1.436 | WITHIN 5 PERCENT | none |
| 1.910 | 0.011904, 0.011927, 0.011880 | 0.0030, 0.0030, 0.0030 | 1.314, 1.309, 1.285 | WITHIN 5 PERCENT | none |

At the core 1.895 the ratio is 2.104, 1.847 and 2.235 in the three runs: one of the three is not under 2.2, which sets BETWEEN, and none is above 4.

| Core μ | 1 − α(k)/α Of The Mean, k = 1 to 4 | Response Of The Mean, k = 1 to 4 | Scatter Of The Mean, % Of It |
| --- | --- | --- | --- |
| 1.895 | 1.124e-03, 8.357e-04, 6.510e-04, 5.443e-04 | 8.353e-04, 2.442e-03, 4.159e-03, 5.936e-03 | 6.8, 2.7, 1.8, 1.3 |
| 1.900 | 7.780e-04, 6.467e-04, 5.520e-04, 4.750e-04 | 5.782e-04, 1.890e-03, 3.526e-03, 5.180e-03 | 6.4, 2.3, 2.0, 1.2 |
| 1.905 | 5.933e-04, 5.400e-04, 4.760e-04, 4.217e-04 | 4.409e-04, 1.578e-03, 3.041e-03, 4.598e-03 | 1.1, 0.6, 1.2, 0.3 |
| 1.910 | 4.993e-04, 4.650e-04, 4.223e-04, 3.833e-04 | 3.711e-04, 1.359e-03, 2.698e-03, 4.180e-03 | 0.8, 0.1, 0.5, 0.2 |

The scatter is that of the mean of the three runs at each wave, as a share of the mean; the flag LOW PRECISION is set above 2.5 percent.

| Core μ | Mass Of Each Run | Mass Of The Core | Mass Of The Mean | Deviation Of The Mean From That Loop, % | Largest, % | Free Fit: Strength At Mass (Largest Deviation, %) |
| --- | --- | --- | --- | --- | --- | --- |
| 1.895 | 0.0050, 0.0050, 0.0050 | 0.0050 ± 0.0000 | 0.0050 | +42.6, +26.6, +16.2, +12.1 | 42.6 | 1.273 at 0.0050 (12.0) |
| 1.900 | 0.0225, 0.0050, 0.1007 | 0.0427 ± 0.0294 | 0.0436 | +1.1, -0.3, -0.1, -1.1 | 1.1 | 0.982 at 0.0050 (0.4) |
| 1.905 | 0.1690, 0.1697, 0.1565 | 0.1651 ± 0.0043 | 0.1659 | -0.9, +0.9, +0.6, -0.0 | 0.9 | 1.017 at 0.1729 (0.8) |
| 1.910 | 0.2275, 0.2322, 0.2354 | 0.2317 ± 0.0023 | 0.2318 | -0.9, +0.4, +0.7, +0.9 | 0.9 | 1.042 at 0.2500 (0.3) |

The mass of the core is the mean of the masses of its three runs, with their spread over the root of three as its error; the mass of the mean is the fit to the mean of the three runs, and the deviations are those of the mean from that loop at the four waves. The last column is a print without a word: the loop that comes closest when the strength is free as well, searched on the reader's ladder of 400 masses.

At the core 1.895 every one of the three fits sits at 0.005, the lower end of the range: the 0.0050 of the table is that end, not a mass, and its error of zero is the spread of three equal ends, not a precision. At the core 1.900 the fit with the strength free also sits at that end. No file of part D was set aside.

**Prints formed after the run,** from the mean response of each core and the reader's own loop, on a ladder of 6,000 masses. They are no part of the registered tables. They show what the plan states of the word: four waves do not fix the strength and the mass together.

| Core μ | Free Fit On A Finer Ladder: Strength At Mass (Largest Deviation, %) | Masses Within 5 Percent At Strength One | Masses Within 5 Percent With The Strength Free |
| --- | --- | --- | --- |
| 1.895 | 1.273 at 0.0050 (12.0) | none | none |
| 1.900 | 0.982 at 0.0050 (0.4) | 0.005 to 0.071 | 0.005 to 0.128, at strengths from 0.94 to 1.13 |
| 1.905 | 1.020 at 0.1744 (0.7) | 0.150 to 0.184 | 0.083 to 0.279, at strengths from 0.86 to 1.27 |
| 1.910 | 1.047 at 0.2517 (0.3) | 0.216 to 0.252 | 0.154 to 0.403, at strengths from 0.85 to 1.45 |

**The prints of the plan's controls that bear on request 2,** which section 7 of the plan reports with the results. They are readings of runs the kit ships, made by the same reader, and they printed the same at PLAN and after the run:

| The Kit's Kept Runs | Word And Flags | Mass At Strength One | With The Strength Free |
| --- | --- | --- | --- |
| `charge4d.c`, 16⁴, core 1.91 (32 runs) | WITHIN 5 PERCENT; MASS AT AN END OF THE RANGE (one run of the 32 fits there) | 0.197 ± 0.008 | 0.97 at 0.18 |
| `charge4d.c`, 12⁴, core 1.91 (8 runs) | WITHIN 5 PERCENT | 0.182 ± 0.010 | 0.98 at 0.17 |
| `dual4d.c`, 8⁴, core 1.93 (20 runs) | WITHIN 5 PERCENT, largest deviation 1.7 percent | 0.301 ± 0.005 | 0.90 at 0.20 |
| `charge4d.c`, 12⁴, core 1.90 (3 runs), which the kit reads as light | NOT WITHIN 5 PERCENT; LOW PRECISION, MASS AT AN END OF THE RANGE | 0.021 ± 0.016 | not printed |

The kit states a mass of 0.18 at the core 1.91. On random triples of the kit's 32 kept 16⁴ runs at that core, the mass of three runs lay within one of its own errors of the mass of all 32 in 48 percent of 200 triples, and within two in 72 percent (C-7): hence the factor of two on the errors of this section.

## 6. Part X: the extra reading of Amendment 1

`flux4d.c` on 16⁴ at the couplings, starts, thermalizations and measurements of part F. The longest wave of 16⁴ and the second wave of 32⁴ are both 16 cells long. The table carries no word, and the plan registers no statement on whether the border moves with the box. As Amendment 1 says, a difference between the two columns can come from the size of the box, from runs that have not settled on one box at these lengths, and from the scatter between runs, and the error of a mean of three runs is itself rough.

| K | Start | 16⁴, `K*Fin(k)` (10,000, 15,000, 20,000) | 32⁴, `K*Fin(2k)` | 16⁴, Mean Of Three | 32⁴, Mean Of Three | 32⁴ Over 16⁴, % ‡ | Difference In Combined Errors ‡ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05000 | 0 | 0.7224, 0.7042, 0.7277 | 0.7103, 0.7276, 0.7547 | 0.7181 ± 0.0071 | 0.7309 ± 0.0129 | +1.8 | +0.9 |
| 0.05000 | 1 | 0.7128, 0.6993, 0.7525 | 0.7207, 0.6941, 0.7234 | 0.7215 ± 0.0160 | 0.7127 ± 0.0093 | -1.2 | -0.5 |
| 0.05061 | 0 | 0.6791, 0.6919, 0.6818 | 0.6888, 0.6649, 0.6759 | 0.6843 ± 0.0039 | 0.6765 ± 0.0069 | -1.1 | -1.0 |
| 0.05061 | 1 | 0.6788, 0.6862, 0.6669 | 0.6841, 0.6803, 0.6738 | 0.6773 ± 0.0056 | 0.6794 ± 0.0030 | +0.3 | +0.3 |
| 0.05120 | 0 | 0.3778, 0.3657, 0.4084 | 0.3642, 0.3654, 0.3829 | 0.3840 ± 0.0127 | 0.3708 ± 0.0060 | -3.4 | -0.9 |
| 0.05120 | 1 | 0.3838, 0.3445, 0.3362 | 0.3742, 0.3698, 0.3761 | 0.3548 ± 0.0147 | 0.3734 ± 0.0019 | +5.2 | +1.3 |
| 0.05160 | 0 | 0.1324, 0.1332, 0.1396 | 0.1400, 0.1398, 0.1366 | 0.1351 ± 0.0023 | 0.1388 ± 0.0011 | +2.8 | +1.5 |
| 0.05160 | 1 | 0.1355, 0.1304, 0.1404 | 0.1379, 0.1391, 0.1398 | 0.1354 ± 0.0029 | 0.1389 ± 0.0006 | +2.6 | +1.2 |
| 0.05200 | 0 | 0.0954, 0.0944, 0.0939 | 0.0935, 0.0931, 0.0933 | 0.0946 ± 0.0004 | 0.0933 ± 0.0001 | -1.3 | -2.8 |
| 0.05200 | 1 | 0.0934, 0.0944, 0.0965 | 0.0929, 0.0946, 0.0940 | 0.0948 ± 0.0009 | 0.0938 ± 0.0005 | -1.0 | -0.9 |
| 0.05300 | 0 | 0.0556, 0.0562, 0.0558 | 0.0567, 0.0554, 0.0556 | 0.0559 ± 0.0002 | 0.0559 ± 0.0004 | +0.1 | +0.1 |
| 0.05300 | 1 | 0.0562, 0.0560, 0.0565 | 0.0568, 0.0562, 0.0557 | 0.0562 ± 0.0001 | 0.0562 ± 0.0003 | +0.0 | +0.0 |

‡ The last two columns were formed after the run, from the two columns of means beside them, and are no part of the registered table: the mean on 32⁴ over the mean on 16⁴, and their difference in units of the two errors combined. Each error is the spread of three runs, which understates (§ 5), so the last column is not a count of standard deviations.

| K | Start | 16⁴, `V*m2` | 32⁴, `V*m2` | 16⁴, `K*Fin(2k)` |
| --- | --- | --- | --- | --- |
| 0.05000 | 0 | 1.70, 1.64, 1.68 | 1.66, 1.61, 1.61 | 0.7174, 0.7261, 0.7366 |
| 0.05000 | 1 | 1.69, 1.67, 1.63 | 1.63, 1.62, 1.67 | 0.7444, 0.7222, 0.7307 |
| 0.05061 | 0 | 2.00, 2.03, 1.96 | 2.02, 2.04, 2.04 | 0.6867, 0.6913, 0.6911 |
| 0.05061 | 1 | 2.00, 1.94, 1.97 | 1.93, 2.06, 2.00 | 0.6898, 0.6953, 0.6866 |
| 0.05120 | 0 | 23.25, 22.48, 18.22 | 180.63, 183.81, 146.23 | 0.5206, 0.5136, 0.5381 |
| 0.05120 | 1 | 19.92, 25.02, 25.81 | 156.49, 190.85, 169.98 | 0.5373, 0.5119, 0.5055 |
| 0.05160 | 0 | 162.71, 162.04, 155.35 | 2222.53, 2217.74, 2222.03 | 0.3135, 0.3217, 0.3213 |
| 0.05160 | 1 | 156.50, 157.50, 155.29 | 2206.95, 2231.24, 2222.60 | 0.3208, 0.3224, 0.3211 |
| 0.05200 | 0 | 289.11, 287.96, 289.76 | 4242.77, 4277.26, 4286.44 | 0.2491, 0.2494, 0.2460 |
| 0.05200 | 1 | 297.09, 285.26, 286.27 | 4291.64, 4255.78, 4242.84 | 0.2457, 0.2528, 0.2521 |
| 0.05300 | 0 | 615.13, 614.25, 616.86 | 9356.70, 9337.00, 9359.22 | 0.1678, 0.1688, 0.1680 |
| 0.05300 | 1 | 609.94, 616.68, 613.71 | 9378.64, 9379.59, 9371.89 | 0.1716, 0.1681, 0.1700 |

No file of part X or of part F on 32⁴ was set aside, and every line carries a readable second wave.

## 7. The controls and guards, and what counts as one

| Control Or Guard | What Was Compared | Result |
| --- | --- | --- |
| the readers' controls C-1 to C-9 of sections 7 and 10 | each reader on inputs made for its words, and on the kit's kept runs; run again after the run on the scripts as hashed at every call | 127 checks, every one PASS, and 19 prints without a word |
| the gate of part F | the 22 checks of `histories/quick405.py`: 13 on fresh runs of `flux4d.c`, 9 on the kit's kept runs | OPEN |
| the two gates of part D | the 15 checks of `histories/quick408.py`, 10 of them on the kit's kept runs and one fresh number of `dual4d.c`; six fresh runs of `dual4d.c` on 8⁴ against the kit's 20 kept runs | OPEN, OPEN |
| the pilot (a guard of the budget, not a control of a result) | four cores on 16⁴ against the cut rule | no core cut |
| the two starts and three thermalizations of part F | six separate chains at each coupling and size; this comparison is the rule of the word itself | § 4 |
| three runs a core in part D | three separate chains with three thermalizations, all from an empty box; the spread is every error of § 5 | § 5 |
| the name of every file against its line | size, coupling, core, B and R; the start and the thermalization of a run of `flux4d.c` are in its name only, since the program prints neither | nothing set aside |
| the hashes | the archive and its unpacked copy at every call; the two scripts recorded at every call, the two sources and compiled programs at each of the four calls that compile | the same throughout (§ 9) |

What is not among them: no run was repeated with another step, measurement count or generator; no box above 32⁴ was run; part D has no second start and no core between its four; nothing tested which strength and mass four waves can tell apart, beyond the prints of § 5; and the only second reading of the tables is the independent recomputation of § 10.

## 8. Deviations from the plan

| Deviation | What Was Done |
| --- | --- |
| the fixed-work test that opens the go had three legs, not one | the first leg ran `flux4d.c` on 32⁴ slower than the rate of PLAN, so two legs with a full pool of that program were added before the cut order was read; the projection stayed under 48 hours and no cut was taken |
| under the sustained load of the pool the programs ran slower than in that test | the first twelve jobs of `flux4d.c` on 32⁴ took 1.46 to 1.62 times the time at the rate of PLAN, past the margin of one and a half that the run budget names; this is why the cap was moved (section 11 of the plan) |
| one short run of `flux4d.c` was made beside the pool, eight hours into it | to read the rate under sustained load; at the coupling 0.0510, outside the scan, in a folder of its own |
| Amendment 2 moved the wall cap of the go from 48 to 56 hours while the pool ran | written, audited and committed while 20 of the 84 jobs of the pool had ended; the run's own declaration is that no output of part F or D had been opened by then, which the amendment's auditor could not check from the files; the last job ended in the 43rd hour, so the extension was not used and no call was made a second time |
| a script that would have made the further calls of Amendment 2 was started beside the pool, and replaced once | the first form could not tell a power warning from a call that reached its limit; it was replaced before it had made a call; the second made none either, since both calls ended before their limits |
| trials for Amendment 2 ran beside the pool | at a reduced scale and on the six gate runs, in new folders; none wrote into the run's working folder |
| columns and prints formed after the run | the two columns marked ‡ in § 6, the column "Largest Over Smallest Of The Six" in § 4 and the table of prints in § 5; each is marked where it stands |

The test at the go and the short run beside the pool, both at a coupling of 0.0510 or a core of 1.920, are not results and are not in the tables.

## 9. Provenance

| Item | Value |
| --- | --- |
| the kit's archive, sha256 | `5b7e9823dc40513f252c6cdc8ecc76865f738eb8a6c8f91877ee972ce6837f24` |
| `histories/flux4d.c`, sha256 of the source compiled at each of the four calls that compile | `3ab95bd24f73650f8a2165ead573ff0f1033ebfcd58fa1fe57111856cb32b4c3` |
| `histories/dual4d.c`, sha256 of the source compiled at each of those calls | `2c8a0518bc5a3653fa09bcf18a7d207aad71cd325b96aa386396b4126a068410` |
| the driver, [`m5_81_run.py`](../scripts/m5_81_run.py), sha256 recorded at every call | `e57d2a2f599448d77c731039b748c95667d8359297901751f3ac5e686751cfc1` |
| the reader, [`m5_81_read.py`](../scripts/m5_81_read.py), sha256 recorded at every call | `780364b999831c1ec9837d5bb4710fda0009c5e4ebe44a3c0aff1d82f5435ec7` |
| the compiler and its flags | gcc-16 (Homebrew GCC 16.2.0) 16.2.0; `-O3 -march=native -ffast-math`, the kit's own flags for the two programs |
| the interpreter and its libraries | Python 3.12.14, NumPy 2.5.3, SciPy 1.18.1 |
| the calls of the driver | parts R, G, P, FD and X, one call each, every one returned 0; the call of part R compiles nothing itself; at the other four the compiled programs had the same hash |
| containment | every program of the kit ran under a sandbox profile that refuses the network and every write outside the run's working folder and the system's device files |

**To run it again.** With the kit's archive from the thread, a GNU C compiler with OpenMP (the scripts of part R call `gcc` and build libraries with it), and Python with NumPy and SciPy:

```text
python3 scripts/m5_81_run.py --zip <M5_charge_kit.zip> --sha256 5b7e9823dc40513f252c6cdc8ecc76865f738eb8a6c8f91877ee972ce6837f24 --work <folder> --cc <gcc> --part R
  (then the same with --part G, --part P, --part FD and --part X, in that order)
python3 scripts/m5_81_read.py rerun|pilot|flux|dual|extra <folder>/out
python3 scripts/m5_81_read.py gate <folder>/out/R_quick405.json
python3 scripts/m5_81_read.py gate <folder>/out/R_quick408.json
python3 scripts/m5_81_read.py build <folder>/out <folder>/kit/M5_charge_kit/histories/runs407
python3 scripts/m5_81_read.py selftest <folder>/kit/M5_charge_kit/histories
```

The receipt [`m5_81_receipt.json`](../data/m5_81_receipt.json) lists the 137 jobs with their commands, exit codes and times; it was written with the repository's receipt tool from the driver's record of each job, and the log names in it are the names of the jobs, whose outputs are in [`m5_81_outputs/`](../data/m5_81_outputs/).

The driver's containment is that of macOS. Another compiler or processor gives another random path, so a rerun returns other lines of the same kind, not these.

## 10. The independent recomputation and the attempt to refute

Two independent AI agents read this page in its first form, each in a context of its own and with a neutral brief. One recomputed the tables with code of its own, written from the plan's text and the raw lines, without the project's reader. The other tried to refute each statement against the plan, the two programs' sources, the scripts, the outputs, the run's records and the thread.

**What stood.** The recomputation reproduced every entry of the tables of sections 3, 4 and 6, the words and flags, the masses at strength one, the core-hours and every quoted raw line. The second agent rebuilt the rows of sections 1, 4 and 6 from the raw lines, refitted the masses, and confirmed the hashes, the code anchors and the normalizations of both programs' printed quantities. It found no sentence that calls the border sharp, selects a coupling or a core, sets a force beside a withdrawn number, or reads a cell of this column.

**What they found, and what changed:**

| Finding | Change |
| --- | --- |
| "the kit's programs return, on a second machine, numbers inside the tolerances" did not hold for 37 of the 120 checks, which evaluate runs the kit ships; the two script gates have the same share | the split 83 and 37 in § 1 and § 3, and the gates' shares in § 3 and § 7 |
| the masses stood without the plan's limit that the word does not exclude another strength at another mass | the limit in § 1, with the prints of § 5: with the strength free, masses from 0.154 to 0.403 fit within 5 percent at the core 1.910 |
| the prints that section 7 of the plan reports with the results were absent | the table at the end of § 5 |
| the row on the participant's runs left out their masses at the same cores and their report on the core 1.895 | § 11, with the numbers of both sides and no verdict |
| the prerequisites named NumPy alone; one gate command was missing | § 9 |
| the loop was written with a shift of k where the code shifts by 2πk/L; three letters each stood for two things | § 2 rewritten with one meaning for each symbol |
| "none read" for the core 1.895 beside a table that prints 0.0050 | § 1 and § 5 say what that entry is |
| "its own PASS line" for lines of which 22 end with `ok`; 18 lines of `quick398.py` against the 17 of its own sum | § 1 and § 3 |
| the margin at K = 0.0512 was given as 0.4 percent; 0.41 is needed | "half a percent" |
| the free fit of § 5 is on the reader's ladder of 400 masses and is not the smallest deviation | said at the column; the finer search is among the prints formed after the run |
| the error of a force was not defined | § 4 |
| the flag BETWEEN and three words were used without their rules | the table of § 1 |
| the lists of § 7, § 8 and § 12 were incomplete; the pilot was called a control; "at every call" held for four of the five calls | completed and corrected |
| the last column of § 6 could be read as standard deviations | said at the column |
| no receipt was written | [`m5_81_receipt.json`](../data/m5_81_receipt.json) |

**Not settled by them.** Neither agent could check from the files that no output of part F or D had been opened before Amendment 2 was written; § 8 states it as the run's own declaration. The reporting standard keeps the number of cores out of a receipt; this page states the core-hours with the number of cores, and the receipt carries none. The changes of this section were checked against the generator's own tables and by the linters, not by a further audit.

## 11. Beside the thread (evidence, not resolution)

These comments were posted on the thread before or during the run. The table sets beside each what this record has at the same place. It draws no verdict from them: the participant's numbers come from another program, and a comment on the thread is evidence, not a result of this repository. The table is a selection, the comments that state a number at a coupling, a core or a size this record shares.

| Comment | What It States | What This Record Has At The Same Place |
| --- | --- | --- |
| the author, 2026-12-28 ([discussioncomment-20820979](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20820979)) | asks to keep the estimator of this plan; from the author's own fresh runs of `flux4d.c` at K = 0.05061 on 8⁴, a strength of 0.663(3) and a force of 0.240(2); withdraws the 0.232(2) on 8⁴ and the 0.22(1) on 16⁴ of request 1 | at K = 0.05061: 0.233 ± 0.004 on 24⁴ and 0.235 ± 0.004 on 32⁴, each at its own longest wave; no force set beside the two withdrawn numbers |
| a participant, 2026-12-28 ([discussioncomment-20834801](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20834801)) | with a rewritten program, three runs a core from an empty start under the rules of this plan, on 24⁴: 0.217(2) at the core 1.910; 0.151(11), low precision, at 1.905; 0.058(19), low precision, at 1.900; "still filling" at 1.895. From longer runs on 24⁴, up to 24,500 sweeps, from an empty and from a filled start: 1.895 ends filled from both, 1.900 and 1.905 end light from both; "on 24⁴ the border lies between 1.895 and 1.900" | with the kit's own `dual4d.c`: 0.232 ± 0.002 at 1.910, 0.165 ± 0.004 at 1.905, 0.043 ± 0.029 with two flags at 1.900 (§ 5). At 1.910 the two masses are 0.015 apart, about five times their two printed errors combined and about two and a half times with both doubled, as each side asks. At 1.895: three runs of 5,000 to 6,000 sweeps from an empty box, ratios 2.10, 1.85 and 2.23, not FILLED by the rule, NOT WITHIN 5 PERCENT with three flags |
| the author, 2026-12-28 ([discussioncomment-20841772](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20841772)) | takes that participant's runs as the answer to request 2: the border between 1.895 and 1.900 on 24⁴, a charge as light as 0.13 per cell, α running as one loop within 1 percent | § 5; no core is selected and no smallest mass is stated |
| the same participant, 2026-12-29, a reply under that comment ([discussioncomment-20864848](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20864848)) | longer runs near the transition: on 24⁴ the two sides weigh the same at the core 1.8946; about 490,000 sweeps in five runs with 13 crossings between the two sides; not decided at these sizes | the core 1.895 of § 5 lies 0.0004 above that point; its three runs have 5,000 to 6,000 sweeps each, all from an empty box, far fewer than the sweeps between two crossings reported there |

The second and the last row bear on how the core 1.895 of § 5 is read: three short runs from one start cannot show whether a second state exists at that core, or whether the box would fill in a longer run, and the plan registers no word for either.

## 12. Not computed

`dual4d.c` on 32⁴; requests 3 to 6 of the author's list; the pair energy by the kit's snake runs at these sizes; any other script of the kit; a run of `flux4d.c` at a coupling between 0.05061 and 0.0512; runs longer than those of sections 4 and 5; for part D, a second start (a filled box), a core between the four that were run, and a test of which strength and mass the four waves can separate; a histogram of the longest wave over a long run; a fresh run behind the 37 checks of the kit that evaluate its kept runs; a version of either program for a graphics processor; any cell of [`MODELS.md`](../../../../../MODELS.md).

## 13. The raw lines

The first line of each output the tables use, under the name of its file in [`m5_81_outputs/`](../data/m5_81_outputs/). The files of `flux4d.c` hold two more lines (`C1`, `C2`), which no table of this record reads.

**The six gate runs** (`dual4d.c`, 8⁴):

```text
G_L8_mu1.930_seed11
  dual L 8 K 0.0023228 mu 1.9300 | charge per cell and direction 0.010133 acc 0.0025 | alpha(k)/alpha 0.999701(0.000007) 0.999748(0.000005) 0.999780(0.000003) 0.999788(0.000004)
G_L8_mu1.930_seed12
  dual L 8 K 0.0023228 mu 1.9300 | charge per cell and direction 0.010355 acc 0.0026 | alpha(k)/alpha 0.999641(0.000026) 0.999729(0.000010) 0.999771(0.000006) 0.999780(0.000005)
G_L8_mu1.930_seed13
  dual L 8 K 0.0023228 mu 1.9300 | charge per cell and direction 0.010476 acc 0.0026 | alpha(k)/alpha 0.999663(0.000015) 0.999725(0.000007) 0.999765(0.000005) 0.999778(0.000004)
G_L8_mu1.930_seed14
  dual L 8 K 0.0023228 mu 1.9300 | charge per cell and direction 0.010219 acc 0.0025 | alpha(k)/alpha 0.999681(0.000014) 0.999740(0.000006) 0.999776(0.000004) 0.999785(0.000004)
G_L8_mu1.930_seed15
  dual L 8 K 0.0023228 mu 1.9300 | charge per cell and direction 0.010170 acc 0.0025 | alpha(k)/alpha 0.999690(0.000012) 0.999742(0.000007) 0.999776(0.000004) 0.999785(0.000004)
G_L8_mu1.930_seed16
  dual L 8 K 0.0023228 mu 1.9300 | charge per cell and direction 0.010222 acc 0.0025 | alpha(k)/alpha 0.999683(0.000010) 0.999741(0.000005) 0.999777(0.000003) 0.999788(0.000003)
```

**The pilot** (`dual4d.c`, 16⁴):

```text
P_L16_mu1.895_t500
  dual L 16 K 0.0023228 mu 1.8950 | charge per cell and direction 0.013954 acc 0.0036 | alpha(k)/alpha 0.999148(0.000051) 0.999363(0.000023) 0.999500(0.000010) 0.999580(0.000007)
P_L16_mu1.900_t500
  dual L 16 K 0.0023228 mu 1.9000 | charge per cell and direction 0.012923 acc 0.0033 | alpha(k)/alpha 0.999397(0.000026) 0.999500(0.000014) 0.999577(0.000008) 0.999640(0.000005)
P_L16_mu1.905_t500
  dual L 16 K 0.0023228 mu 1.9050 | charge per cell and direction 0.012399 acc 0.0031 | alpha(k)/alpha 0.999480(0.000016) 0.999551(0.000009) 0.999611(0.000006) 0.999653(0.000006)
P_L16_mu1.910_t500
  dual L 16 K 0.0023228 mu 1.9100 | charge per cell and direction 0.011915 acc 0.0030 | alpha(k)/alpha 0.999529(0.000012) 0.999583(0.000008) 0.999637(0.000004) 0.999679(0.000004)
```

**Part D** (`dual4d.c`, 24⁴):

```text
D_L24_mu1.895_t1000
  dual L 24 K 0.0023228 mu 1.8950 | charge per cell and direction 0.014024 acc 0.0036 | alpha(k)/alpha 0.998845(0.000073) 0.999144(0.000036) 0.999346(0.000016) 0.999451(0.000011)
D_L24_mu1.895_t1500
  dual L 24 K 0.0023228 mu 1.8950 | charge per cell and direction 0.013881 acc 0.0036 | alpha(k)/alpha 0.999021(0.000048) 0.999209(0.000027) 0.999371(0.000010) 0.999470(0.000009)
D_L24_mu1.895_t2000
  dual L 24 K 0.0023228 mu 1.8950 | charge per cell and direction 0.014072 acc 0.0036 | alpha(k)/alpha 0.998762(0.000080) 0.999140(0.000033) 0.999330(0.000019) 0.999446(0.000010)
D_L24_mu1.900_t1000
  dual L 24 K 0.0023228 mu 1.9000 | charge per cell and direction 0.013219 acc 0.0034 | alpha(k)/alpha 0.999208(0.000025) 0.999342(0.000013) 0.999440(0.000012) 0.999521(0.000005)
D_L24_mu1.900_t1500
  dual L 24 K 0.0023228 mu 1.9000 | charge per cell and direction 0.013211 acc 0.0034 | alpha(k)/alpha 0.999144(0.000047) 0.999335(0.000022) 0.999434(0.000011) 0.999518(0.000007)
D_L24_mu1.900_t2000
  dual L 24 K 0.0023228 mu 1.9000 | charge per cell and direction 0.013101 acc 0.0034 | alpha(k)/alpha 0.999314(0.000016) 0.999383(0.000010) 0.999470(0.000008) 0.999536(0.000005)
D_L24_mu1.905_t1000
  dual L 24 K 0.0023228 mu 1.9050 | charge per cell and direction 0.012472 acc 0.0032 | alpha(k)/alpha 0.999412(0.000012) 0.999463(0.000009) 0.999530(0.000006) 0.999581(0.000004)
D_L24_mu1.905_t1500
  dual L 24 K 0.0023228 mu 1.9050 | charge per cell and direction 0.012465 acc 0.0032 | alpha(k)/alpha 0.999414(0.000011) 0.999463(0.000010) 0.999529(0.000006) 0.999576(0.000005)
D_L24_mu1.905_t2000
  dual L 24 K 0.0023228 mu 1.9050 | charge per cell and direction 0.012517 acc 0.0032 | alpha(k)/alpha 0.999394(0.000015) 0.999454(0.000012) 0.999513(0.000008) 0.999578(0.000004)
D_L24_mu1.910_t1000
  dual L 24 K 0.0023228 mu 1.9100 | charge per cell and direction 0.011904 acc 0.0030 | alpha(k)/alpha 0.999494(0.000011) 0.999534(0.000008) 0.999574(0.000006) 0.999615(0.000005)
D_L24_mu1.910_t1500
  dual L 24 K 0.0023228 mu 1.9100 | charge per cell and direction 0.011927 acc 0.0030 | alpha(k)/alpha 0.999500(0.000008) 0.999536(0.000006) 0.999578(0.000006) 0.999618(0.000003)
D_L24_mu1.910_t2000
  dual L 24 K 0.0023228 mu 1.9100 | charge per cell and direction 0.011880 acc 0.0030 | alpha(k)/alpha 0.999508(0.000008) 0.999535(0.000006) 0.999581(0.000005) 0.999617(0.000004)
```

**Part F on 24⁴** (`flux4d.c`):

```text
F_L24_K0.05000_s0_t10000
  L 24 T 24 K 0.05000 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.63 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7224(0.0282) K*Fin(2k) 0.7233 Fout 8.2e-28 | xi 0.26 acc 0.56 link 0.065 del 3.16 km 1
F_L24_K0.05000_s0_t15000
  L 24 T 24 K 0.05000 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.59 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7329(0.0236) K*Fin(2k) 0.7312 Fout 8.8e-28 | xi 0.00 acc 0.56 link 0.065 del 3.16 km 1
F_L24_K0.05000_s0_t20000
  L 24 T 24 K 0.05000 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 1.70 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7145(0.0252) K*Fin(2k) 0.7295 Fout 9e-28 | xi 0.78 acc 0.56 link 0.065 del 3.16 km 1
F_L24_K0.05000_s1_t10000
  L 24 T 24 K 0.05000 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 1.67 nem 0.00000 nn 0.0141 | K<F^2> 0.3981 K*Fin(k) 0.6894(0.0252) K*Fin(2k) 0.7138 Fout 8.3e-28 | xi 0.70 acc 0.56 link 0.065 del 3.16 km 1
F_L24_K0.05000_s1_t15000
  L 24 T 24 K 0.05000 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 1.67 nem 0.00000 nn 0.0142 | K<F^2> 0.3980 K*Fin(k) 0.7657(0.0237) K*Fin(2k) 0.7391 Fout 8.7e-28 | xi 0.62 acc 0.56 link 0.065 del 3.16 km 1
F_L24_K0.05000_s1_t20000
  L 24 T 24 K 0.05000 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 1.67 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7129(0.0206) K*Fin(2k) 0.7376 Fout 9.2e-28 | xi 0.60 acc 0.56 link 0.065 del 3.16 km 1
F_L24_K0.05061_s0_t10000
  L 24 T 24 K 0.05061 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 2.00 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6524(0.0200) K*Fin(2k) 0.6780 Fout 7.7e-28 | xi 0.87 acc 0.56 link 0.061 del 3.16 km 1
F_L24_K0.05061_s0_t15000
  L 24 T 24 K 0.05061 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 1.92 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6826(0.0198) K*Fin(2k) 0.6703 Fout 8.1e-28 | xi 0.19 acc 0.56 link 0.061 del 3.16 km 1
F_L24_K0.05061_s0_t20000
  L 24 T 24 K 0.05061 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 1.97 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6736(0.0195) K*Fin(2k) 0.6678 Fout 8.3e-28 | xi 0.61 acc 0.56 link 0.061 del 3.16 km 1
F_L24_K0.05061_s1_t10000
  L 24 T 24 K 0.05061 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 2.00 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6585(0.0196) K*Fin(2k) 0.6873 Fout 7.5e-28 | xi 0.85 acc 0.56 link 0.061 del 3.16 km 1
F_L24_K0.05061_s1_t15000
  L 24 T 24 K 0.05061 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 1.95 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6997(0.0223) K*Fin(2k) 0.6763 Fout 7.9e-28 | xi 0.27 acc 0.56 link 0.061 del 3.16 km 1
F_L24_K0.05061_s1_t20000
  L 24 T 24 K 0.05061 B 0.0000 R 0 | m2 0.00001(0.00000) V*m2 1.96 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.7298(0.0249) K*Fin(2k) 0.6819 Fout 8.3e-28 | xi 0.59 acc 0.56 link 0.061 del 3.16 km 1
F_L24_K0.05120_s0_t10000
  L 24 T 24 K 0.05120 B 0.0000 R 0 | m2 0.00019(0.00001) V*m2 63.36 nem 0.00000 nn 0.0209 | K<F^2> 0.3618 K*Fin(k) 0.2515(0.0084) K*Fin(2k) 0.4349 Fout 5.4e-28 | xi 12.17 acc 0.56 link 0.055 del 3.16 km 1
F_L24_K0.05120_s0_t15000
  L 24 T 24 K 0.05120 B 0.0000 R 0 | m2 0.00017(0.00002) V*m2 57.20 nem 0.00000 nn 0.0207 | K<F^2> 0.3624 K*Fin(k) 0.2817(0.0192) K*Fin(2k) 0.4399 Fout 5.7e-28 | xi 11.53 acc 0.56 link 0.055 del 3.16 km 1
F_L24_K0.05120_s0_t20000
  L 24 T 24 K 0.05120 B 0.0000 R 0 | m2 0.00015(0.00002) V*m2 49.20 nem 0.00000 nn 0.0206 | K<F^2> 0.3631 K*Fin(k) 0.2992(0.0161) K*Fin(2k) 0.4488 Fout 6.1e-28 | xi 11.04 acc 0.56 link 0.055 del 3.16 km 1
F_L24_K0.05120_s1_t10000
  L 24 T 24 K 0.05120 B 0.0000 R 0 | m2 0.00022(0.00002) V*m2 73.50 nem 0.00000 nn 0.0210 | K<F^2> 0.3608 K*Fin(k) 0.2442(0.0091) K*Fin(2k) 0.4442 Fout 5.2e-28 | xi 12.84 acc 0.56 link 0.055 del 3.16 km 1
F_L24_K0.05120_s1_t15000
  L 24 T 24 K 0.05120 B 0.0000 R 0 | m2 0.00019(0.00002) V*m2 61.85 nem 0.00000 nn 0.0209 | K<F^2> 0.3618 K*Fin(k) 0.2674(0.0147) K*Fin(2k) 0.4313 Fout 5.6e-28 | xi 11.90 acc 0.56 link 0.055 del 3.16 km 1
F_L24_K0.05120_s1_t20000
  L 24 T 24 K 0.05120 B 0.0000 R 0 | m2 0.00019(0.00002) V*m2 62.05 nem 0.00000 nn 0.0209 | K<F^2> 0.3620 K*Fin(k) 0.2752(0.0146) K*Fin(2k) 0.4547 Fout 6e-28 | xi 12.25 acc 0.56 link 0.055 del 3.16 km 1
F_L24_K0.05160_s0_t10000
  L 24 T 24 K 0.05160 B 0.0000 R 0 | m2 0.00221(0.00002) V*m2 734.67 nem 0.00000 nn 0.0277 | K<F^2> 0.3283 K*Fin(k) 0.0708(0.0007) K*Fin(2k) 0.2059 Fout 3.3e-28 | xi 32.70 acc 0.56 link 0.049 del 3.16 km 1
F_L24_K0.05160_s0_t15000
  L 24 T 24 K 0.05160 B 0.0000 R 0 | m2 0.00223(0.00002) V*m2 740.22 nem 0.00000 nn 0.0277 | K<F^2> 0.3280 K*Fin(k) 0.0694(0.0008) K*Fin(2k) 0.2041 Fout 3.6e-28 | xi 32.42 acc 0.56 link 0.049 del 3.16 km 1
F_L24_K0.05160_s0_t20000
  L 24 T 24 K 0.05160 B 0.0000 R 0 | m2 0.00216(0.00003) V*m2 716.92 nem 0.00000 nn 0.0276 | K<F^2> 0.3285 K*Fin(k) 0.0727(0.0009) K*Fin(2k) 0.2079 Fout 3.9e-28 | xi 31.81 acc 0.56 link 0.049 del 3.16 km 1
F_L24_K0.05160_s1_t10000
  L 24 T 24 K 0.05160 B 0.0000 R 0 | m2 0.00224(0.00002) V*m2 742.78 nem 0.00000 nn 0.0277 | K<F^2> 0.3281 K*Fin(k) 0.0715(0.0009) K*Fin(2k) 0.2019 Fout 3.3e-28 | xi 33.24 acc 0.56 link 0.049 del 3.16 km 1
F_L24_K0.05160_s1_t15000
  L 24 T 24 K 0.05160 B 0.0000 R 0 | m2 0.00216(0.00002) V*m2 715.99 nem 0.00000 nn 0.0276 | K<F^2> 0.3285 K*Fin(k) 0.0711(0.0009) K*Fin(2k) 0.2055 Fout 3.7e-28 | xi 31.83 acc 0.56 link 0.049 del 3.16 km 1
F_L24_K0.05160_s1_t20000
  L 24 T 24 K 0.05160 B 0.0000 R 0 | m2 0.00219(0.00002) V*m2 727.18 nem 0.00000 nn 0.0276 | K<F^2> 0.3284 K*Fin(k) 0.0728(0.0009) K*Fin(2k) 0.2058 Fout 3.8e-28 | xi 32.46 acc 0.56 link 0.049 del 3.16 km 1
F_L24_K0.05200_s0_t10000
  L 24 T 24 K 0.05200 B 0.0000 R 0 | m2 0.00411(0.00002) V*m2 1364.95 nem 0.00000 nn 0.0319 | K<F^2> 0.3091 K*Fin(k) 0.0463(0.0005) K*Fin(2k) 0.1494 Fout 2.8e-28 | xi 39.45 acc 0.56 link 0.045 del 3.16 km 1
F_L24_K0.05200_s0_t15000
  L 24 T 24 K 0.05200 B 0.0000 R 0 | m2 0.00417(0.00002) V*m2 1382.26 nem 0.00000 nn 0.0319 | K<F^2> 0.3090 K*Fin(k) 0.0470(0.0004) K*Fin(2k) 0.1480 Fout 3e-28 | xi 42.34 acc 0.56 link 0.045 del 3.16 km 1
F_L24_K0.05200_s0_t20000
  L 24 T 24 K 0.05200 B 0.0000 R 0 | m2 0.00411(0.00003) V*m2 1365.00 nem 0.00000 nn 0.0319 | K<F^2> 0.3092 K*Fin(k) 0.0470(0.0004) K*Fin(2k) 0.1501 Fout 3.3e-28 | xi 39.71 acc 0.56 link 0.045 del 3.16 km 1
F_L24_K0.05200_s1_t10000
  L 24 T 24 K 0.05200 B 0.0000 R 0 | m2 0.00413(0.00002) V*m2 1371.12 nem 0.00000 nn 0.0319 | K<F^2> 0.3091 K*Fin(k) 0.0474(0.0005) K*Fin(2k) 0.1517 Fout 2.8e-28 | xi 39.94 acc 0.56 link 0.045 del 3.16 km 1
F_L24_K0.05200_s1_t15000
  L 24 T 24 K 0.05200 B 0.0000 R 0 | m2 0.00414(0.00002) V*m2 1375.19 nem 0.00000 nn 0.0320 | K<F^2> 0.3090 K*Fin(k) 0.0468(0.0005) K*Fin(2k) 0.1477 Fout 3e-28 | xi 41.51 acc 0.56 link 0.045 del 3.16 km 1
F_L24_K0.05200_s1_t20000
  L 24 T 24 K 0.05200 B 0.0000 R 0 | m2 0.00414(0.00003) V*m2 1373.62 nem 0.00000 nn 0.0320 | K<F^2> 0.3090 K*Fin(k) 0.0460(0.0005) K*Fin(2k) 0.1474 Fout 3.2e-28 | xi 39.16 acc 0.56 link 0.045 del 3.16 km 1
F_L24_K0.05300_s0_t10000
  L 24 T 24 K 0.05300 B 0.0000 R 0 | m2 0.00908(0.00003) V*m2 3012.75 nem 0.00000 nn 0.0406 | K<F^2> 0.2746 K*Fin(k) 0.0267(0.0002) K*Fin(2k) 0.0907 Fout 2e-28 | xi 54.02 acc 0.57 link 0.037 del 3.16 km 1
F_L24_K0.05300_s0_t15000
  L 24 T 24 K 0.05300 B 0.0000 R 0 | m2 0.00903(0.00002) V*m2 2995.80 nem 0.00000 nn 0.0406 | K<F^2> 0.2746 K*Fin(k) 0.0268(0.0003) K*Fin(2k) 0.0908 Fout 2.3e-28 | xi 53.73 acc 0.57 link 0.037 del 3.16 km 1
F_L24_K0.05300_s0_t20000
  L 24 T 24 K 0.05300 B 0.0000 R 0 | m2 0.00904(0.00002) V*m2 2999.46 nem 0.00000 nn 0.0406 | K<F^2> 0.2747 K*Fin(k) 0.0268(0.0002) K*Fin(2k) 0.0919 Fout 2.5e-28 | xi 51.32 acc 0.57 link 0.037 del 3.16 km 1
F_L24_K0.05300_s1_t10000
  L 24 T 24 K 0.05300 B 0.0000 R 0 | m2 0.00904(0.00002) V*m2 2999.73 nem 0.00000 nn 0.0406 | K<F^2> 0.2747 K*Fin(k) 0.0270(0.0002) K*Fin(2k) 0.0918 Fout 2.1e-28 | xi 53.88 acc 0.57 link 0.037 del 3.16 km 1
F_L24_K0.05300_s1_t15000
  L 24 T 24 K 0.05300 B 0.0000 R 0 | m2 0.00909(0.00002) V*m2 3014.79 nem 0.00000 nn 0.0407 | K<F^2> 0.2746 K*Fin(k) 0.0267(0.0003) K*Fin(2k) 0.0909 Fout 2.3e-28 | xi 53.26 acc 0.57 link 0.037 del 3.16 km 1
F_L24_K0.05300_s1_t20000
  L 24 T 24 K 0.05300 B 0.0000 R 0 | m2 0.00902(0.00003) V*m2 2993.30 nem 0.00000 nn 0.0406 | K<F^2> 0.2747 K*Fin(k) 0.0262(0.0003) K*Fin(2k) 0.0917 Fout 2.5e-28 | xi 53.32 acc 0.57 link 0.037 del 3.16 km 1
```

**Part F on 32⁴** (`flux4d.c`):

```text
F_L32_K0.05000_s0_t10000
  L 32 T 32 K 0.05000 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.66 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.6822(0.0232) K*Fin(2k) 0.7103 Fout 2.5e-27 | xi 0.50 acc 0.56 link 0.065 del 3.16 km 1
F_L32_K0.05000_s0_t15000
  L 32 T 32 K 0.05000 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.61 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7085(0.0347) K*Fin(2k) 0.7276 Fout 2.5e-27 | xi 0.00 acc 0.56 link 0.065 del 3.16 km 1
F_L32_K0.05000_s0_t20000
  L 32 T 32 K 0.05000 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.61 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7181(0.0279) K*Fin(2k) 0.7547 Fout 2.5e-27 | xi 0.00 acc 0.56 link 0.065 del 3.16 km 1
F_L32_K0.05000_s1_t10000
  L 32 T 32 K 0.05000 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.63 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7097(0.0292) K*Fin(2k) 0.7207 Fout 2.4e-27 | xi 0.00 acc 0.56 link 0.065 del 3.16 km 1
F_L32_K0.05000_s1_t15000
  L 32 T 32 K 0.05000 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.62 nem 0.00000 nn 0.0142 | K<F^2> 0.3980 K*Fin(k) 0.7427(0.0369) K*Fin(2k) 0.6941 Fout 2.5e-27 | xi 0.00 acc 0.56 link 0.065 del 3.16 km 1
F_L32_K0.05000_s1_t20000
  L 32 T 32 K 0.05000 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.67 nem 0.00000 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7003(0.0249) K*Fin(2k) 0.7234 Fout 2.5e-27 | xi 0.75 acc 0.56 link 0.065 del 3.16 km 1
F_L32_K0.05061_s0_t10000
  L 32 T 32 K 0.05061 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 2.02 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6993(0.0249) K*Fin(2k) 0.6888 Fout 2.3e-27 | xi 1.22 acc 0.56 link 0.061 del 3.16 km 1
F_L32_K0.05061_s0_t15000
  L 32 T 32 K 0.05061 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 2.04 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6812(0.0357) K*Fin(2k) 0.6649 Fout 2.3e-27 | xi 1.08 acc 0.56 link 0.061 del 3.16 km 1
F_L32_K0.05061_s0_t20000
  L 32 T 32 K 0.05061 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 2.04 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6956(0.0360) K*Fin(2k) 0.6759 Fout 2.3e-27 | xi 1.15 acc 0.56 link 0.061 del 3.16 km 1
F_L32_K0.05061_s1_t10000
  L 32 T 32 K 0.05061 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 1.93 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6723(0.0324) K*Fin(2k) 0.6841 Fout 2.3e-27 | xi 0.00 acc 0.56 link 0.061 del 3.16 km 1
F_L32_K0.05061_s1_t15000
  L 32 T 32 K 0.05061 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 2.06 nem 0.00000 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6853(0.0327) K*Fin(2k) 0.6803 Fout 2.2e-27 | xi 1.24 acc 0.56 link 0.061 del 3.16 km 1
F_L32_K0.05061_s1_t20000
  L 32 T 32 K 0.05061 B 0.0000 R 0 | m2 0.00000(0.00000) V*m2 2.00 nem 0.00000 nn 0.0162 | K<F^2> 0.3869 K*Fin(k) 0.6277(0.0204) K*Fin(2k) 0.6738 Fout 2.3e-27 | xi 1.03 acc 0.56 link 0.061 del 3.16 km 1
F_L32_K0.05120_s0_t10000
  L 32 T 32 K 0.05120 B 0.0000 R 0 | m2 0.00017(0.00001) V*m2 180.63 nem 0.00000 nn 0.0209 | K<F^2> 0.3616 K*Fin(k) 0.1814(0.0066) K*Fin(2k) 0.3642 Fout 1.3e-27 | xi 22.98 acc 0.56 link 0.055 del 3.16 km 1
F_L32_K0.05120_s0_t15000
  L 32 T 32 K 0.05120 B 0.0000 R 0 | m2 0.00018(0.00001) V*m2 183.81 nem 0.00000 nn 0.0209 | K<F^2> 0.3615 K*Fin(k) 0.1869(0.0067) K*Fin(2k) 0.3654 Fout 1.3e-27 | xi 22.87 acc 0.56 link 0.055 del 3.16 km 1
F_L32_K0.05120_s0_t20000
  L 32 T 32 K 0.05120 B 0.0000 R 0 | m2 0.00014(0.00001) V*m2 146.23 nem 0.00000 nn 0.0208 | K<F^2> 0.3624 K*Fin(k) 0.2000(0.0106) K*Fin(2k) 0.3829 Fout 1.5e-27 | xi 21.17 acc 0.56 link 0.055 del 3.16 km 1
F_L32_K0.05120_s1_t10000
  L 32 T 32 K 0.05120 B 0.0000 R 0 | m2 0.00015(0.00001) V*m2 156.49 nem 0.00000 nn 0.0208 | K<F^2> 0.3622 K*Fin(k) 0.1990(0.0095) K*Fin(2k) 0.3742 Fout 1.4e-27 | xi 21.69 acc 0.56 link 0.055 del 3.16 km 1
F_L32_K0.05120_s1_t15000
  L 32 T 32 K 0.05120 B 0.0000 R 0 | m2 0.00018(0.00001) V*m2 190.85 nem 0.00000 nn 0.0209 | K<F^2> 0.3614 K*Fin(k) 0.1852(0.0082) K*Fin(2k) 0.3698 Fout 1.3e-27 | xi 24.90 acc 0.56 link 0.055 del 3.16 km 1
F_L32_K0.05120_s1_t20000
  L 32 T 32 K 0.05120 B 0.0000 R 0 | m2 0.00016(0.00001) V*m2 169.98 nem 0.00000 nn 0.0209 | K<F^2> 0.3618 K*Fin(k) 0.1959(0.0077) K*Fin(2k) 0.3761 Fout 1.4e-27 | xi 22.11 acc 0.56 link 0.055 del 3.16 km 1
F_L32_K0.05160_s0_t10000
  L 32 T 32 K 0.05160 B 0.0000 R 0 | m2 0.00212(0.00001) V*m2 2222.53 nem 0.00000 nn 0.0276 | K<F^2> 0.3284 K*Fin(k) 0.0423(0.0004) K*Fin(2k) 0.1400 Fout 7.2e-28 | xi 58.34 acc 0.56 link 0.049 del 3.16 km 1
F_L32_K0.05160_s0_t15000
  L 32 T 32 K 0.05160 B 0.0000 R 0 | m2 0.00212(0.00002) V*m2 2217.74 nem 0.00000 nn 0.0276 | K<F^2> 0.3284 K*Fin(k) 0.0432(0.0006) K*Fin(2k) 0.1398 Fout 7.5e-28 | xi 58.94 acc 0.56 link 0.049 del 3.16 km 1
F_L32_K0.05160_s0_t20000
  L 32 T 32 K 0.05160 B 0.0000 R 0 | m2 0.00212(0.00002) V*m2 2222.03 nem 0.00000 nn 0.0276 | K<F^2> 0.3284 K*Fin(k) 0.0428(0.0005) K*Fin(2k) 0.1366 Fout 7.7e-28 | xi 59.46 acc 0.56 link 0.049 del 3.16 km 1
F_L32_K0.05160_s1_t10000
  L 32 T 32 K 0.05160 B 0.0000 R 0 | m2 0.00210(0.00001) V*m2 2206.95 nem 0.00000 nn 0.0276 | K<F^2> 0.3285 K*Fin(k) 0.0434(0.0005) K*Fin(2k) 0.1379 Fout 7.3e-28 | xi 59.45 acc 0.56 link 0.049 del 3.16 km 1
F_L32_K0.05160_s1_t15000
  L 32 T 32 K 0.05160 B 0.0000 R 0 | m2 0.00213(0.00002) V*m2 2231.24 nem 0.00000 nn 0.0276 | K<F^2> 0.3283 K*Fin(k) 0.0421(0.0004) K*Fin(2k) 0.1391 Fout 7.4e-28 | xi 58.59 acc 0.56 link 0.049 del 3.16 km 1
F_L32_K0.05160_s1_t20000
  L 32 T 32 K 0.05160 B 0.0000 R 0 | m2 0.00212(0.00001) V*m2 2222.60 nem 0.00000 nn 0.0276 | K<F^2> 0.3284 K*Fin(k) 0.0438(0.0005) K*Fin(2k) 0.1398 Fout 7.8e-28 | xi 59.06 acc 0.56 link 0.049 del 3.16 km 1
F_L32_K0.05200_s0_t10000
  L 32 T 32 K 0.05200 B 0.0000 R 0 | m2 0.00405(0.00002) V*m2 4242.77 nem 0.00000 nn 0.0319 | K<F^2> 0.3091 K*Fin(k) 0.0278(0.0003) K*Fin(2k) 0.0935 Fout 5.7e-28 | xi 72.77 acc 0.56 link 0.045 del 3.16 km 1
F_L32_K0.05200_s0_t15000
  L 32 T 32 K 0.05200 B 0.0000 R 0 | m2 0.00408(0.00002) V*m2 4277.26 nem 0.00000 nn 0.0320 | K<F^2> 0.3090 K*Fin(k) 0.0270(0.0003) K*Fin(2k) 0.0931 Fout 6e-28 | xi 78.08 acc 0.56 link 0.045 del 3.16 km 1
F_L32_K0.05200_s0_t20000
  L 32 T 32 K 0.05200 B 0.0000 R 0 | m2 0.00409(0.00001) V*m2 4286.44 nem 0.00000 nn 0.0319 | K<F^2> 0.3090 K*Fin(k) 0.0279(0.0002) K*Fin(2k) 0.0933 Fout 6.1e-28 | xi 76.01 acc 0.56 link 0.045 del 3.16 km 1
F_L32_K0.05200_s1_t10000
  L 32 T 32 K 0.05200 B 0.0000 R 0 | m2 0.00409(0.00001) V*m2 4291.64 nem 0.00000 nn 0.0320 | K<F^2> 0.3089 K*Fin(k) 0.0272(0.0003) K*Fin(2k) 0.0929 Fout 5.8e-28 | xi 74.31 acc 0.56 link 0.045 del 3.16 km 1
F_L32_K0.05200_s1_t15000
  L 32 T 32 K 0.05200 B 0.0000 R 0 | m2 0.00406(0.00001) V*m2 4255.78 nem 0.00000 nn 0.0319 | K<F^2> 0.3091 K*Fin(k) 0.0269(0.0003) K*Fin(2k) 0.0946 Fout 5.8e-28 | xi 74.45 acc 0.56 link 0.045 del 3.16 km 1
F_L32_K0.05200_s1_t20000
  L 32 T 32 K 0.05200 B 0.0000 R 0 | m2 0.00405(0.00002) V*m2 4242.84 nem 0.00000 nn 0.0319 | K<F^2> 0.3090 K*Fin(k) 0.0275(0.0003) K*Fin(2k) 0.0940 Fout 6.1e-28 | xi 68.95 acc 0.56 link 0.045 del 3.16 km 1
F_L32_K0.05300_s0_t10000
  L 32 T 32 K 0.05300 B 0.0000 R 0 | m2 0.00892(0.00002) V*m2 9356.70 nem 0.00000 nn 0.0406 | K<F^2> 0.2747 K*Fin(k) 0.0154(0.0001) K*Fin(2k) 0.0567 Fout 4.1e-28 | xi 94.28 acc 0.57 link 0.037 del 3.16 km 1
F_L32_K0.05300_s0_t15000
  L 32 T 32 K 0.05300 B 0.0000 R 0 | m2 0.00890(0.00002) V*m2 9337.00 nem 0.00000 nn 0.0406 | K<F^2> 0.2747 K*Fin(k) 0.0155(0.0002) K*Fin(2k) 0.0554 Fout 4.4e-28 | xi 91.91 acc 0.57 link 0.037 del 3.16 km 1
F_L32_K0.05300_s0_t20000
  L 32 T 32 K 0.05300 B 0.0000 R 0 | m2 0.00893(0.00001) V*m2 9359.22 nem 0.00000 nn 0.0406 | K<F^2> 0.2746 K*Fin(k) 0.0155(0.0001) K*Fin(2k) 0.0556 Fout 4.6e-28 | xi 96.59 acc 0.57 link 0.037 del 3.16 km 1
F_L32_K0.05300_s1_t10000
  L 32 T 32 K 0.05300 B 0.0000 R 0 | m2 0.00894(0.00001) V*m2 9378.64 nem 0.00000 nn 0.0406 | K<F^2> 0.2746 K*Fin(k) 0.0155(0.0001) K*Fin(2k) 0.0568 Fout 4.1e-28 | xi 96.21 acc 0.57 link 0.037 del 3.16 km 1
F_L32_K0.05300_s1_t15000
  L 32 T 32 K 0.05300 B 0.0000 R 0 | m2 0.00895(0.00001) V*m2 9379.59 nem 0.00000 nn 0.0406 | K<F^2> 0.2746 K*Fin(k) 0.0154(0.0001) K*Fin(2k) 0.0562 Fout 4.3e-28 | xi 95.89 acc 0.57 link 0.037 del 3.16 km 1
F_L32_K0.05300_s1_t20000
  L 32 T 32 K 0.05300 B 0.0000 R 0 | m2 0.00894(0.00002) V*m2 9371.89 nem 0.00000 nn 0.0406 | K<F^2> 0.2747 K*Fin(k) 0.0155(0.0001) K*Fin(2k) 0.0557 Fout 4.6e-28 | xi 97.69 acc 0.57 link 0.037 del 3.16 km 1
```

**Part X** (`flux4d.c`, 16⁴):

```text
X_L16_K0.05000_s0_t10000
  L 16 T 16 K 0.05000 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 1.70 nem 0.00002 nn 0.0142 | K<F^2> 0.3979 K*Fin(k) 0.7224(0.0134) K*Fin(2k) 0.7174 Fout 2.5e-28 | xi 0.66 acc 0.56 link 0.065 del 3.16 km 1
X_L16_K0.05000_s0_t15000
  L 16 T 16 K 0.05000 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 1.64 nem 0.00002 nn 0.0142 | K<F^2> 0.3980 K*Fin(k) 0.7042(0.0106) K*Fin(2k) 0.7261 Fout 2.8e-28 | xi 0.46 acc 0.56 link 0.065 del 3.16 km 1
X_L16_K0.05000_s0_t20000
  L 16 T 16 K 0.05000 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 1.68 nem 0.00002 nn 0.0142 | K<F^2> 0.3979 K*Fin(k) 0.7277(0.0152) K*Fin(2k) 0.7366 Fout 3.2e-28 | xi 0.65 acc 0.56 link 0.065 del 3.16 km 1
X_L16_K0.05000_s1_t10000
  L 16 T 16 K 0.05000 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 1.69 nem 0.00002 nn 0.0142 | K<F^2> 0.3981 K*Fin(k) 0.7128(0.0163) K*Fin(2k) 0.7444 Fout 2.5e-28 | xi 0.69 acc 0.56 link 0.065 del 3.16 km 1
X_L16_K0.05000_s1_t15000
  L 16 T 16 K 0.05000 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 1.67 nem 0.00002 nn 0.0142 | K<F^2> 0.3980 K*Fin(k) 0.6993(0.0141) K*Fin(2k) 0.7222 Fout 2.8e-28 | xi 0.63 acc 0.56 link 0.065 del 3.16 km 1
X_L16_K0.05000_s1_t20000
  L 16 T 16 K 0.05000 B 0.0000 R 0 | m2 0.00002(0.00000) V*m2 1.63 nem 0.00002 nn 0.0142 | K<F^2> 0.3980 K*Fin(k) 0.7525(0.0171) K*Fin(2k) 0.7307 Fout 3.2e-28 | xi 0.44 acc 0.56 link 0.065 del 3.16 km 1
X_L16_K0.05061_s0_t10000
  L 16 T 16 K 0.05061 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 2.00 nem 0.00001 nn 0.0162 | K<F^2> 0.3866 K*Fin(k) 0.6791(0.0163) K*Fin(2k) 0.6867 Fout 2.3e-28 | xi 0.74 acc 0.56 link 0.061 del 3.16 km 1
X_L16_K0.05061_s0_t15000
  L 16 T 16 K 0.05061 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 2.03 nem 0.00002 nn 0.0162 | K<F^2> 0.3871 K*Fin(k) 0.6919(0.0146) K*Fin(2k) 0.6913 Fout 2.6e-28 | xi 0.91 acc 0.56 link 0.061 del 3.16 km 1
X_L16_K0.05061_s0_t20000
  L 16 T 16 K 0.05061 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 1.96 nem 0.00002 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6818(0.0153) K*Fin(2k) 0.6911 Fout 3e-28 | xi 0.70 acc 0.56 link 0.061 del 3.16 km 1
X_L16_K0.05061_s1_t10000
  L 16 T 16 K 0.05061 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 2.00 nem 0.00002 nn 0.0163 | K<F^2> 0.3866 K*Fin(k) 0.6788(0.0168) K*Fin(2k) 0.6898 Fout 2.3e-28 | xi 0.75 acc 0.56 link 0.061 del 3.16 km 1
X_L16_K0.05061_s1_t15000
  L 16 T 16 K 0.05061 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 1.94 nem 0.00002 nn 0.0162 | K<F^2> 0.3868 K*Fin(k) 0.6862(0.0184) K*Fin(2k) 0.6953 Fout 2.6e-28 | xi 0.57 acc 0.56 link 0.061 del 3.16 km 1
X_L16_K0.05061_s1_t20000
  L 16 T 16 K 0.05061 B 0.0000 R 0 | m2 0.00003(0.00000) V*m2 1.97 nem 0.00002 nn 0.0162 | K<F^2> 0.3869 K*Fin(k) 0.6669(0.0150) K*Fin(2k) 0.6866 Fout 3e-28 | xi 0.73 acc 0.56 link 0.061 del 3.16 km 1
X_L16_K0.05120_s0_t10000
  L 16 T 16 K 0.05120 B 0.0000 R 0 | m2 0.00035(0.00005) V*m2 23.25 nem 0.00002 nn 0.0210 | K<F^2> 0.3612 K*Fin(k) 0.3778(0.0265) K*Fin(2k) 0.5206 Fout 1.9e-28 | xi 6.05 acc 0.56 link 0.055 del 3.16 km 1
X_L16_K0.05120_s0_t15000
  L 16 T 16 K 0.05120 B 0.0000 R 0 | m2 0.00034(0.00004) V*m2 22.48 nem 0.00002 nn 0.0211 | K<F^2> 0.3607 K*Fin(k) 0.3657(0.0204) K*Fin(2k) 0.5136 Fout 2.1e-28 | xi 5.76 acc 0.56 link 0.055 del 3.16 km 1
X_L16_K0.05120_s0_t20000
  L 16 T 16 K 0.05120 B 0.0000 R 0 | m2 0.00028(0.00005) V*m2 18.22 nem 0.00002 nn 0.0205 | K<F^2> 0.3636 K*Fin(k) 0.4084(0.0275) K*Fin(2k) 0.5381 Fout 2.6e-28 | xi 5.33 acc 0.56 link 0.056 del 3.16 km 1
X_L16_K0.05120_s1_t10000
  L 16 T 16 K 0.05120 B 0.0000 R 0 | m2 0.00030(0.00004) V*m2 19.92 nem 0.00002 nn 0.0207 | K<F^2> 0.3625 K*Fin(k) 0.3838(0.0201) K*Fin(2k) 0.5373 Fout 2e-28 | xi 5.59 acc 0.56 link 0.055 del 3.16 km 1
X_L16_K0.05120_s1_t15000
  L 16 T 16 K 0.05120 B 0.0000 R 0 | m2 0.00038(0.00004) V*m2 25.02 nem 0.00001 nn 0.0213 | K<F^2> 0.3599 K*Fin(k) 0.3445(0.0153) K*Fin(2k) 0.5119 Fout 2.2e-28 | xi 6.11 acc 0.56 link 0.055 del 3.16 km 1
X_L16_K0.05120_s1_t20000
  L 16 T 16 K 0.05120 B 0.0000 R 0 | m2 0.00039(0.00003) V*m2 25.81 nem 0.00001 nn 0.0214 | K<F^2> 0.3591 K*Fin(k) 0.3362(0.0149) K*Fin(2k) 0.5055 Fout 2.3e-28 | xi 6.12 acc 0.56 link 0.055 del 3.16 km 1
X_L16_K0.05160_s0_t10000
  L 16 T 16 K 0.05160 B 0.0000 R 0 | m2 0.00248(0.00004) V*m2 162.71 nem 0.00002 nn 0.0278 | K<F^2> 0.3277 K*Fin(k) 0.1324(0.0021) K*Fin(2k) 0.3135 Fout 1.5e-28 | xi 13.63 acc 0.56 link 0.049 del 3.16 km 1
X_L16_K0.05160_s0_t15000
  L 16 T 16 K 0.05160 B 0.0000 R 0 | m2 0.00247(0.00004) V*m2 162.04 nem 0.00002 nn 0.0277 | K<F^2> 0.3278 K*Fin(k) 0.1332(0.0019) K*Fin(2k) 0.3217 Fout 1.7e-28 | xi 13.77 acc 0.56 link 0.049 del 3.16 km 1
X_L16_K0.05160_s0_t20000
  L 16 T 16 K 0.05160 B 0.0000 R 0 | m2 0.00237(0.00005) V*m2 155.35 nem 0.00002 nn 0.0276 | K<F^2> 0.3284 K*Fin(k) 0.1396(0.0021) K*Fin(2k) 0.3213 Fout 2e-28 | xi 13.31 acc 0.56 link 0.049 del 3.16 km 1
X_L16_K0.05160_s1_t10000
  L 16 T 16 K 0.05160 B 0.0000 R 0 | m2 0.00239(0.00004) V*m2 156.50 nem 0.00002 nn 0.0277 | K<F^2> 0.3282 K*Fin(k) 0.1355(0.0018) K*Fin(2k) 0.3208 Fout 1.4e-28 | xi 13.25 acc 0.56 link 0.049 del 3.16 km 1
X_L16_K0.05160_s1_t15000
  L 16 T 16 K 0.05160 B 0.0000 R 0 | m2 0.00240(0.00004) V*m2 157.50 nem 0.00001 nn 0.0276 | K<F^2> 0.3283 K*Fin(k) 0.1304(0.0015) K*Fin(2k) 0.3224 Fout 1.8e-28 | xi 13.48 acc 0.56 link 0.049 del 3.16 km 1
X_L16_K0.05160_s1_t20000
  L 16 T 16 K 0.05160 B 0.0000 R 0 | m2 0.00237(0.00003) V*m2 155.29 nem 0.00001 nn 0.0276 | K<F^2> 0.3286 K*Fin(k) 0.1404(0.0023) K*Fin(2k) 0.3211 Fout 2e-28 | xi 13.47 acc 0.56 link 0.049 del 3.16 km 1
X_L16_K0.05200_s0_t10000
  L 16 T 16 K 0.05200 B 0.0000 R 0 | m2 0.00441(0.00003) V*m2 289.11 nem 0.00001 nn 0.0319 | K<F^2> 0.3091 K*Fin(k) 0.0954(0.0012) K*Fin(2k) 0.2491 Fout 1.3e-28 | xi 17.13 acc 0.56 link 0.045 del 3.16 km 1
X_L16_K0.05200_s0_t15000
  L 16 T 16 K 0.05200 B 0.0000 R 0 | m2 0.00439(0.00005) V*m2 287.96 nem 0.00002 nn 0.0319 | K<F^2> 0.3090 K*Fin(k) 0.0944(0.0011) K*Fin(2k) 0.2494 Fout 1.5e-28 | xi 16.90 acc 0.56 link 0.045 del 3.16 km 1
X_L16_K0.05200_s0_t20000
  L 16 T 16 K 0.05200 B 0.0000 R 0 | m2 0.00442(0.00003) V*m2 289.76 nem 0.00001 nn 0.0320 | K<F^2> 0.3089 K*Fin(k) 0.0939(0.0009) K*Fin(2k) 0.2460 Fout 1.8e-28 | xi 17.43 acc 0.56 link 0.045 del 3.16 km 1
X_L16_K0.05200_s1_t10000
  L 16 T 16 K 0.05200 B 0.0000 R 0 | m2 0.00453(0.00003) V*m2 297.09 nem 0.00002 nn 0.0321 | K<F^2> 0.3084 K*Fin(k) 0.0934(0.0012) K*Fin(2k) 0.2457 Fout 1.3e-28 | xi 17.83 acc 0.56 link 0.045 del 3.16 km 1
X_L16_K0.05200_s1_t15000
  L 16 T 16 K 0.05200 B 0.0000 R 0 | m2 0.00435(0.00005) V*m2 285.26 nem 0.00002 nn 0.0319 | K<F^2> 0.3093 K*Fin(k) 0.0944(0.0010) K*Fin(2k) 0.2528 Fout 1.5e-28 | xi 16.90 acc 0.56 link 0.045 del 3.16 km 1
X_L16_K0.05200_s1_t20000
  L 16 T 16 K 0.05200 B 0.0000 R 0 | m2 0.00437(0.00004) V*m2 286.27 nem 0.00002 nn 0.0320 | K<F^2> 0.3090 K*Fin(k) 0.0965(0.0010) K*Fin(2k) 0.2521 Fout 1.8e-28 | xi 17.06 acc 0.56 link 0.045 del 3.16 km 1
X_L16_K0.05300_s0_t10000
  L 16 T 16 K 0.05300 B 0.0000 R 0 | m2 0.00939(0.00003) V*m2 615.13 nem 0.00002 nn 0.0407 | K<F^2> 0.2744 K*Fin(k) 0.0556(0.0006) K*Fin(2k) 0.1678 Fout 1e-28 | xi 22.30 acc 0.57 link 0.037 del 3.16 km 1
X_L16_K0.05300_s0_t15000
  L 16 T 16 K 0.05300 B 0.0000 R 0 | m2 0.00937(0.00004) V*m2 614.25 nem 0.00002 nn 0.0407 | K<F^2> 0.2746 K*Fin(k) 0.0562(0.0006) K*Fin(2k) 0.1688 Fout 1.2e-28 | xi 22.65 acc 0.57 link 0.037 del 3.16 km 1
X_L16_K0.05300_s0_t20000
  L 16 T 16 K 0.05300 B 0.0000 R 0 | m2 0.00941(0.00004) V*m2 616.86 nem 0.00002 nn 0.0406 | K<F^2> 0.2746 K*Fin(k) 0.0558(0.0004) K*Fin(2k) 0.1680 Fout 1.5e-28 | xi 22.99 acc 0.57 link 0.037 del 3.16 km 1
X_L16_K0.05300_s1_t10000
  L 16 T 16 K 0.05300 B 0.0000 R 0 | m2 0.00931(0.00004) V*m2 609.94 nem 0.00002 nn 0.0406 | K<F^2> 0.2746 K*Fin(k) 0.0562(0.0006) K*Fin(2k) 0.1716 Fout 1e-28 | xi 21.63 acc 0.57 link 0.037 del 3.16 km 1
X_L16_K0.05300_s1_t15000
  L 16 T 16 K 0.05300 B 0.0000 R 0 | m2 0.00941(0.00003) V*m2 616.68 nem 0.00002 nn 0.0407 | K<F^2> 0.2743 K*Fin(k) 0.0560(0.0004) K*Fin(2k) 0.1681 Fout 1.3e-28 | xi 22.12 acc 0.57 link 0.037 del 3.16 km 1
X_L16_K0.05300_s1_t20000
  L 16 T 16 K 0.05300 B 0.0000 R 0 | m2 0.00936(0.00004) V*m2 613.71 nem 0.00002 nn 0.0406 | K<F^2> 0.2747 K*Fin(k) 0.0565(0.0006) K*Fin(2k) 0.1700 Fout 1.5e-28 | xi 22.72 acc 0.57 link 0.037 del 3.16 km 1
```
