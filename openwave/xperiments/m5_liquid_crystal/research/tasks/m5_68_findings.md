# M5.68, findings of the run of 2026-12-05 and 2026-12-06

> A part of the record of [M5.68](m5_68_task_details.md), three charge-one cores in one exterior and the tension of a ½ line against the box. The plan and amendment 1 are in the task document, amendments 2 and 3 in [`m5_68_amendment_2.md`](m5_68_amendment_2.md); section, equation, test, control and expectation numbers that name no file refer to them. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Why a third file.** The task document holds about as many formulas as the repository host typesets on one page; the amendments went to a second file for that reason, and the findings are kept here for the same one.

## THE RUN

**In brief.** One go, capped at 48 hours of wall time, ran every unit the plan and its amendments left standing: 464 units ended, none trimmed, none lost to a failed process. Part 0 (the census on one wall) is mostly a null: 18 of its 22 grafts read NOT CONVERGED and no word of it says anything about the author's statement; in the one group where the rows converged, the C seed ended on the centre-inverted image of the A end, which the plan's distance does not recognize. Part a gives the energy per unit length of the symmetric continuous-core line, RESOLVED on the author's action at three couplings (over the bound (4) at $R$ = 128: 43.036 and 110.18 at $K_\lambda = \sqrt{10}$, 24.200 and 60.677 with the factor ½, 1.0000020 at $K_\lambda = 0$; exponents in δ of 2.1443, 2.1633 and 3), and states no tension: every tension gate is closed, because the polar Hessian was not run. The kicked symmetric line at $\sqrt{10}$ in the frozen block returned to the symmetric line on two grids. The lattice words are withheld (control C11 not met); as prints, every lattice end kept an open core, most arms were still falling at their caps, and their energies lay far below the bound (4) through many walls.

| Part | Units | How They Ended |
| --- | --- | --- |
| 0 | 98 | 38 rows (13 at `f_tol`, 2 TAIL, 23 FALLING); 38 continuations and 22 kicked arms NOT RUN by their rules |
| a, one dimension | 164 | 158 CONVERGED, 6 NOT CONVERGED |
| a, lattice | 126 | 13 CONVERGED, 85 FALLING, 12 Hessian reads, 16 NOT RUN (no MELTED end to read) |
| a, polar relaxation | 76 | 32 symmetric ends CONVERGED; 16 kicked ends CONVERGED and 16 FALLING; 12 band units read |
| a, polar Hessian | 0 | not run (below) |

**What happened between the plan and the rows.**

| Step | What |
| --- | --- |
| The timing unit | ran twice: the first run did not hold the load of twelve processes (its filler processes ended early), which a code audit in a fresh context found before any row; the second ran under a held load, after the controls of part 0. Only wall times were read. The projection at caps fit the cap of 48 hours and nothing was trimmed |
| Code audits before the rows | each script was audited in a fresh context against the plan before its rows ran, and the findings were folded first: in part 0, the word of a graft whose continuation was cut, and the end a kicked arm needs (the stricter reading); in the lattice script, the words when arms are missing, every live end in a comparison, withholding by controls, and control C7 made to call the code it guards; in the radial script, the gate |
| Amendment 2 | the audit of the radial script found an angular artifact of the polar grid as the plan defined it, and control C13 exposed a one-dimensional solver that stopped short of stationarity. Every polar and one-dimensional unit was held; amendment 2 replaced both and was public before any of those rows |
| Amendment 3 | defined the polar Hessian read off the null directions and released the polar units; public before any polar row |
| The polar Hessian units | NOT RUN, by the maintainers' ruling of 2026-12-05: a code audit of the reader, in a fresh context, found its values and vectors not resolved on the rows' grids (a bisection tolerance set against a matrix scale near $10^{15}$; the residual bar of amendment 1 § III not applied), and control C26 could not be met as worded. Nothing was loosened: no polar Hessian label exists, the controls C9 (per ring), C17 (c), C20, C21 (ii), C22, C25 and C26 were not read, and every tension gate is closed for want of that read |
| Two passes | the polar relaxation units ran in a second pass after every other unit had ended, from the amended script, whose one-dimensional and lattice row functions were verified identical, function by function, to the code the first pass ran |

**Checks of this record.** Each part's record was recomputed with independent code from the stored end files and fields (every energy, measure, word and count; no mismatch in either part) and audited in a fresh context against the frozen rules. The audit of part 0 found no blocker and 2 major findings (the mirror-image match of one end, and that the reading which stopped one group's continuation had to be named in the lead); the audit of part a found 1 blocker (control C11, not met, also guards the lattice crossover and the lattice words by the plan's table of consumers: they now read WITHHELD) and 4 major findings (the one-dimensional numbers were called a tension with every gate closed; a mark the amendment requires on the ends at $K_\lambda = 0$; notes of the rulings missing where controls are cited; two expectations marked on ends that had not converged). All were folded; the folds were not verified again.

**What the run does not give.** A tension at any stage or coupling (no gate opened); any statement on whether the symmetric line is a minimum among continuous perturbations beyond the one kicked return at $\sqrt{10}$ in the frozen block; a check of the author's statement on one exterior at δ = 0.3 and 0.1; a lattice word; anything on physical δ. The sections "Not computed" of each part list the rest.

## FINDINGS OF PART 0: THE CENSUS ON ONE WALL

> Section 3 of the plan, run as frozen; the words by section 3.4, the reads of section 3.3, the sentences of section 3.5. Part 0 is a check of the author's statement, not a score, and it is not blind (section 3). Data: [`m5_68_part0.json`](../data/m5_68_part0.json); scripts [`m5_68_census.py`](../scripts/m5_68_census.py), [`m5_68_report.py`](../scripts/m5_68_report.py).

**Lead.** Of the 22 graft rows, 18 read NOT CONVERGED (the graft, its A row or the twin ended FALLING), 1 reads no label (control C2 not met in its group), and 3 carry the descriptive word of test 6, all at δ = 0.03 on the box of 48: T1 B7 ABOVE THE A END, FAR FROM A (tail); T1 C7 LEVEL WITH THE A END, NEAR A; T2 B7 ABOVE THE A END, NEAR A. No row reads ONTO A, DISTINCT, HELD or DISTINCT, LEFT ON A KICK. No kicked arm of test 4 ran (no graft reached test 4). No continuation of section 3.3 ran: in seven groups no graft lay below its A end by more than the floor; at P0-T1, δ = 0.3, the reading R4 decided it (section 3.3's sentence as written: the trigger stands under "Every comparison below widens its floors", and the A row's projected drop was infinite, so the widened floor was infinite). A second fair reading widens only the tests of section 3.4: under it the A row and the twin would each have run 10000 more iterations, and C7 too if still below the continued A end (C7 lay 4.84 percent below A against an unwidened floor of $3.6 \times 10^{-3}$); only C7's word could have changed, and only if the continued A row and twin had both ended at f_tol, the plateau or TAIL; B7, B19 and C19 read NOT CONVERGED under either reading. R4 was declared before the rows and is the stricter reading (it only withholds words). **No T1 row at δ = 0.3 or 0.1 carries a word, so the author's statement is not checked at those δ.** By section 3.5 a descriptive word states only the energy relation and the distance, and NOT CONVERGED and no label have no row there: **no word of part 0 says anything about the author's statement**, for or against. Control C2 after the rows was met in 2 of the 8 groups. Every other number below is a print. One of the three words, T1 C7 LEVEL WITH THE A END, NEAR A, stands beside a limit: C7 ended on the centre-inverted image of the A end (below).

### The measures

For a graft X and the A row of its group, on the free nodes,

$$
\epsilon = \frac{\lvert E_X - E_A \rvert}{E_A} , \qquad D = \frac{\lVert M_X - M_A \rVert}{\lVert M_A - \mathrm{diag}(1, \delta, 0) \rVert} ,
$$

with the floors $f_\epsilon = \max(10 \epsilon_{AA}, 10^{-6})$ and $f_D = \max(10 D_{AA}, 10^{-3})$ from the twin A2, the energy floor widened by $(r_X + r_A) / E_A$, where $r$ is the projected remaining drop of section 3.3 (0 at f_tol or the plateau, infinite when the last two drops of 2000 iterations do not decelerate).

### Controls

| Control | Tries | Met | Numbers (bar; plan-time or record) | The Input That Fails It |
| --- | --- | --- | --- | --- |
| C1, the census gates | 2 | yes | gradients $2.61 \times 10^{-9}$ (bar $5 \times 10^{-6}$; record the same); adjoint $1.28 \times 10^{-15}$ ($10^{-12}$); invariance $8.1 \times 10^{-16}$ ($10^{-10}$; record $1.8 \times 10^{-15}$); negative control 0.244 (above $10^{-6}$); vacuum $1.7 \times 10^{-30}$ ($10^{-12}$) | the gradient with its off-diagonal entries halved: gradient error 126.8, fails |
| C2, before the rows | 1 | yes | the twin's start differs from A's in all 8 groups: distance 0.0096 to 0.0184 | a twin seeded with $r_c$ = 4: distance 0, fails |
| C2, after the rows | 1 | 2 of 8 groups | $\epsilon_{AA} \le 10^{-6}$ and $D_{AA} \le 10^{-2}$: met at P0-T1 δ = 0.03 ($2.3 \times 10^{-12}$, $8.3 \times 10^{-6}$) and P0-T2 δ = 0.03 ($8.6 \times 10^{-12}$, $5.8 \times 10^{-4}$); not met in the other six (table of the groups) | the read after the rows is shown able to fail by its own six unmet groups (the input of the row above tests the twin's start, not this read); in three of those six groups (P0-T1 δ 0.3 and 0.1, P0-L) it was read on ends that were FALLING |
| C3, the graft (6) | 1 | yes | 22 grafts: inner largest $8.40 \times 10^{-6}$, outer largest $8.45 \times 10^{-6}$ (bar $10^{-5}$, per node); all 38 shells equal to A's bitwise | the shell of B19 in the box of 48 taken from $M_0$: off by $8.9 \times 10^{-4}$ (plan: up to $10^{-3}$), fails |

C1's second try changed only the script's summary of the gates (the first summary counted the gates' own pass flags as numbers); the gates and their pass flags were the same on both tries. C2 cannot be retried (it reads the rows' ends): where it is not met, tests 3 to 5 read no label (section 5), read here as no word past test 2 (reading R7 below).

### How the rows ended

| Unit Kind | Ended | Count |
| --- | --- | --- |
| rows (38) | F_TOL | 13 |
| rows | TAIL | 2 |
| rows | FALLING | 23 |
| continuations (38) | NOT RUN: no graft of any group lay below $E_A$ by more than the widened floor | 38 |
| kicked arms (22) | NOT RUN: test 4's condition not reached (the word decided without a kick) | 22 |

![Energy of every row against its group's A end, every 500 iterations; the legends carry each row's end and each graft's word (curves are prints)](../plots/m5_68_part0_histories.png)

### The groups: the A row, the twin, the floors and C2

> C2 is a read of the rule. In the six groups where C2 is not met the floors of section 3.4 are not set: their values were used only by the trigger of section 3.3. The energies of groups whose A row or twin ended FALLING are prints.

| Set | Term Set | δ | Box | A End | $E_A$ | A2 End | $E_{A2}$ | $\epsilon_{AA}$ | $D_{AA}$ | $f_\epsilon$ | $f_D$ | C2 Met | xstencil_ratio Of A | Census Own Wall A (M5.21.2b) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0-T1 | T1 | 0.3 | N 48, L 48 | FALLING | 5.25681907 | FALLING | 5.25491117 | $3.6 \times 10^{-4}$ | 0.0083 | $3.6 \times 10^{-3}$ | 0.083 | no | 1.147 | 5.261129 (12000 iterations, at the cap) |
| P0-T1 | T1 | 0.1 | N 48, L 48 | FALLING | 6.5844034 | FALLING | 6.58426643 | $2.1 \times 10^{-5}$ | 0.0074 | $2.1 \times 10^{-4}$ | 0.074 | no | 1.179 | 6.585821 (12000, at the cap) |
| P0-T1 | T1 | 0.03 | N 48, L 48 | F_TOL | 7.56587985 | F_TOL | 7.56587985 | $2.3 \times 10^{-12}$ | $8.3 \times 10^{-6}$ | $10^{-6}$ | $10^{-3}$ | yes | 1.030 | not on record |
| P0-T2 | T2 | 0.3 | N 48, L 48 | F_TOL | 6.83740087 | F_TOL | 6.77004298 | $9.9 \times 10^{-3}$ | 0.216 | 0.099 | 2.16 | no | 1.111 | 6.844572 (12000, at the cap) |
| P0-T2 | T2 | 0.1 | N 48, L 48 | F_TOL | 8.45468461 | F_TOL | 8.45534883 | $7.9 \times 10^{-5}$ | 0.032 | $7.9 \times 10^{-4}$ | 0.316 | no | 1.011 | not on record |
| P0-T2 | T2 | 0.03 | N 48, L 48 | F_TOL | 9.46624454 | F_TOL | 9.46624454 | $8.6 \times 10^{-12}$ | $5.8 \times 10^{-4}$ | $10^{-6}$ | 0.0058 | yes | 1.011 | not on record |
| P0-R | T1 | 0.03 | N 64, L 48 | F_TOL | 7.60907314 | TAIL | 7.60909525 | $2.9 \times 10^{-6}$ | 0.023 | $2.9 \times 10^{-5}$ | 0.226 | no | 1.027 | not on record |
| P0-L | T1 | 0.3 | N 72, L 72 | FALLING | 4.65603836 | FALLING | 4.63215684 | $5.1 \times 10^{-3}$ | 0.084 | 0.051 | 0.84 | no | **2.086** | not on record |

The consumer check of section 8 (xstencil_ratio at most 1.5 on the A rows) holds in 7 groups and fails at P0-L (2.086): P0-L's words cannot be used by the scorecard's lepton rows (they all read NOT CONVERGED in any case).

### The words (section 3.4)

> The numbers of a row whose word is NOT CONVERGED or no label are prints; only the three words of test 6 are read from them.

| Set | Term Set | Seed | $R_g$ | δ | Box | Word | Test | $E_X$ | $(E_X - E_A) / E_A$ | $D$ | X End | Census Own Wall X |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P0-T1 | T1 | B | 7 | 0.3 | N 48, L 48 | NOT CONVERGED | 2 | 5.3099699 | 0.0101 | 0.159 | FALLING | 84.08475 |
| P0-T1 | T1 | C | 7 | 0.3 | N 48, L 48 | NOT CONVERGED | 2 | 5.00224776 | **-0.0484** | 0.460 | F_TOL | 22.05929 |
| P0-T1 | T1 | B | 19 | 0.3 | N 48, L 48 | NOT CONVERGED | 2 | 7.03909954 | 0.339 | 0.747 | FALLING | 84.08475 |
| P0-T1 | T1 | C | 19 | 0.3 | N 48, L 48 | NOT CONVERGED | 2 | 6.18736907 | 0.177 | 0.523 | FALLING | 22.05929 |
| P0-T1 | T1 | B | 7 | 0.1 | N 48, L 48 | NOT CONVERGED | 2 | 6.58485305 | $6.8 \times 10^{-5}$ | 0.038 | FALLING | not on record |
| P0-T1 | T1 | C | 7 | 0.1 | N 48, L 48 | NOT CONVERGED | 2 | 6.58386734 | $-8.1 \times 10^{-5}$ | 0.042 | FALLING | not on record |
| P0-T1 | T1 | B | 19 | 0.1 | N 48, L 48 | NOT CONVERGED | 2 | 8.5371204 | 0.297 | 0.692 | FALLING | not on record |
| P0-T1 | T1 | C | 19 | 0.1 | N 48, L 48 | NOT CONVERGED | 2 | 9.59439833 | 0.457 | 0.555 | FALLING | not on record |
| P0-T1 | T1 | B | 7 | 0.03 | N 48, L 48 | **ABOVE THE A END, FAR FROM A (tail)** | 6 | 7.56692098 | $1.38 \times 10^{-4}$ | 0.142 | TAIL | not on record |
| P0-T1 | T1 | C | 7 | 0.03 | N 48, L 48 | **LEVEL WITH THE A END, NEAR A** | 6 | 7.56587985 | $1.9 \times 10^{-15}$ | 0.0114 | F_TOL | not on record |
| P0-T1 | T1 | B | 19 | 0.03 | N 48, L 48 | NOT CONVERGED | 2 | 9.52060705 | 0.258 | 0.626 | FALLING | not on record |
| P0-T1 | T1 | C | 19 | 0.03 | N 48, L 48 | NOT CONVERGED | 2 | 11.1563381 | 0.475 | 0.576 | FALLING | not on record |
| P0-T2 | T2 | B | 7 | 0.3 | N 48, L 48 | NOT CONVERGED | 2 | 6.96142086 | 0.0181 | 0.132 | FALLING | not on record |
| P0-T2 | T2 | C | 7 | 0.3 | N 48, L 48 | NOT CONVERGED | 2 | 6.7691585 | -0.0100 | 0.221 | FALLING | not on record |
| P0-T2 | T2 | B | 7 | 0.1 | N 48, L 48 | no label (C2 not met) | | 8.4542394 | $-5.3 \times 10^{-5}$ | 0.037 | F_TOL | not on record |
| P0-T2 | T2 | C | 7 | 0.1 | N 48, L 48 | NOT CONVERGED | 2 | 8.57650231 | 0.0144 | 0.057 | FALLING | not on record |
| P0-T2 | T2 | B | 7 | 0.03 | N 48, L 48 | **ABOVE THE A END, NEAR A** | 6 | 9.46674306 | $5.3 \times 10^{-5}$ | 0.0131 | F_TOL | not on record |
| P0-T2 | T2 | C | 7 | 0.03 | N 48, L 48 | NOT CONVERGED | 2 | 9.60641274 | 0.0148 | 0.047 | FALLING | not on record |
| P0-R | T1 | B | 7 | 0.03 | N 64, L 48 | NOT CONVERGED | 2 | 8.22131343 | 0.0805 | 0.305 | FALLING | not on record |
| P0-R | T1 | C | 7 | 0.03 | N 64, L 48 | NOT CONVERGED | 2 | 8.26765347 | 0.0866 | 0.276 | FALLING | not on record |
| P0-L | T1 | B | 19 | 0.3 | N 72, L 72 | NOT CONVERGED | 2 | 7.05581242 | 0.515 | 0.535 | FALLING | not on record |
| P0-L | T1 | C | 19 | 0.3 | N 72, L 72 | NOT CONVERGED | 2 | 6.23092471 | 0.338 | 0.385 | FALLING | not on record |

**The three rows that carry a word, one by one.** T1 B7 at δ = 0.03: $\epsilon = 1.38 \times 10^{-4}$ against the widened floor $1.03 \times 10^{-6}$ and $D$ = 0.142 against $f_D = 10^{-3}$; not ONTO A (test 3); $\epsilon \le 10^{-3}$, so test 4 does not apply; test 6 gives ABOVE (the signed difference above the floor) and FAR (above 0.10); the X end is TAIL ($r = 2.1 \times 10^{-7}$), hence "(tail)". T1 C7 at δ = 0.03: the energies agree to $1.9 \times 10^{-15}$ relative, below the floor $10^{-6}$, but $D$ = 0.0114 is above $f_D = 10^{-3}$ ($D_{AA} = 8.3 \times 10^{-6}$): not ONTO A; LEVEL WITH THE A END, NEAR A. **Limit:** C7's end is the image of the stored A end under the inversion through the box's centre ($\mathbf{r} \to -\mathbf{r}$): $D$ = $2.0 \times 10^{-5}$ to that image (largest pointwise difference $5.2 \times 10^{-4}$), the image's recomputed energy equals $E_A$ exactly, and the pinned shell is unchanged by the inversion; the A end itself breaks that symmetry ($D$ = 0.011 between A and its image, an odd part up to 0.77 near the core), and the twin found the same branch as A. $D$ compares fields point by point and does not allow for the box's exact symmetries, so test 3 withheld ONTO A by a route the plan did not foresee; the word is what the rule as written gives, and it stands. T2 B7 at δ = 0.03: $\epsilon = 5.3 \times 10^{-5}$ above $10^{-6}$, $D$ = 0.0131 above $f_D$ = 0.0058: ABOVE THE A END, NEAR A.

![Every graft against its A end: the signed relative energy against the distance D; crosses and squares carry no word past test 2 (prints); circles carry the word of test 6](../plots/m5_68_part0_eps_D.png)

### What each word says about the author's statement (section 3.5)

| Word | Rows | What It Says | What It Does Not Say |
| --- | --- | --- | --- |
| ABOVE THE A END, FAR FROM A (tail) | P0-T1 B7, δ 0.03 | only the energy relation and the distance read | a basin, a distinct state, or anything about the statement |
| LEVEL WITH THE A END, NEAR A | P0-T1 C7, δ 0.03 | the same | the same |
| ABOVE THE A END, NEAR A | P0-T2 B7, δ 0.03 | the same (T2 rows are prints against the statement, which concerns T1 only) | the same |
| NOT CONVERGED | 18 rows | section 3.5 has no row for it: nothing about the statement is read | anything |
| no label (C2 not met) | P0-T2 B7, δ 0.1 | the same | anything |

ONTO A, the only word by which one basin can be claimed (section 3.4), was not reached by any row; neither was a DISTINCT word.

### Reads that surprise, reported as they read (prints)

| Read | Numbers |
| --- | --- |
| P0-T1, δ 0.3, C7 ended at f_tol below its A end and below the twin | $E_{C7}$ = 5.00224776 against $E_A$ = 5.25681907 (FALLING) and $E_{A2}$ = 5.25491117 (FALLING): 4.84 percent below A; $D$ = 0.460; retention against C's frame 0.187, against A's 0.536. The word is NOT CONVERGED (A FALLING). No continuation ran: $r_A$ was infinite (A's last two drops of 2000 iterations, $3.435 \times 10^{-4}$ then $3.532 \times 10^{-4}$, did not decelerate), so the widened floor was infinite (reading R4 below) |
| P0-T2, δ 0.3: the A row and the twin both at f_tol, at different energies | $E_A$ = 6.83740087, $E_{A2}$ = 6.77004298 ($\epsilon_{AA} = 9.9 \times 10^{-3}$, $D_{AA}$ = 0.216); the graft C7, FALLING, at 6.7691585 |
| P0-T1, δ 0.03, C7 against A | energies equal to $1.9 \times 10^{-15}$ relative, fields 1.1 percent apart ($D$ = 0.0114), while the twin is $8.3 \times 10^{-6}$ from A. C7's end matches A's image under the inversion through the centre to $D = 2.0 \times 10^{-5}$ (largest pointwise difference $5.2 \times 10^{-4}$; the image's energy equals $E_A$ exactly; the shell is unchanged by the inversion; A against its own image: $D$ = 0.011, odd part up to 0.77 near the core) |
| P0-T2, δ 0.03: the twin | the image of A under the exchange of x and y to $D = 4.6 \times 10^{-6}$, so $D_{AA} = 5.8 \times 10^{-4}$ and $f_D$ = 0.0058 come from a mirror pair; T2 B7's word does not change (its $D$ to the nearest image is 0.0131) |
| P0-R, δ 0.03: the twin | nearer A's centre-inverted image ($D$ = 0.0030) than A itself (0.0226); C2 fails there on $\epsilon_{AA}$ in any case |
| P0-L: the A row | xstencil_ratio 2.086, above the census's bar of 1.5 |
| The grafts at $R_g$ = 19 (all 8) | all FALLING at 30000 iterations, 0.177 to 0.515 above their A ends, xstencil_ratio 1.81 to 3.39 |

The plane through the core of every seed and its end (the potential density of the instrument, one colour scale per figure; prints):

![P0-T1, δ = 0.3: seeds (top) and ends (bottom)](../plots/m5_68_part0_fields_P0T1_d0p3.png)

![P0-T1, δ = 0.03: seeds and ends](../plots/m5_68_part0_fields_P0T1_d0p03.png)

![P0-T2, δ = 0.03: seeds and ends](../plots/m5_68_part0_fields_P0T2_d0p03.png)

![P0-L, δ = 0.3, box 72: seeds and ends](../plots/m5_68_part0_fields_P0L_d0p3.png)

### The reads of section 3.3 per row (prints)

| Row | End | Iterations | $r$ | $E$ | Virial | xstencil_ratio | Retention Own | Retention A | $r_{1/2}$ | Least Gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `P0T1_d0.3_A` | FALLING | 30000 | inf | 5.25681907 | -0.2961 | 1.147 | 0.691 | 0.691 | 17.68 | 0.000356 |
| `P0T1_d0.3_A2` | FALLING | 30000 | 0.00635 | 5.25491117 | -0.2979 | 1.15 | 0.691 | 0.691 | 17.74 | 0.00109 |
| `P0T1_d0.3_B7` | FALLING | 30000 | 0.00109 | 5.3099699 | -0.2439 | 1.129 | 0.206 | 0.685 | 16.64 | 8.21e-06 |
| `P0T1_d0.3_C7` | F_TOL | 14246 | 0 | 5.00224776 | -0.4277 | 1.131 | 0.187 | 0.536 | 18.99 | 0.000117 |
| `P0T1_d0.3_B19` | FALLING | 30000 | 0.258 | 7.03909954 | -0.1315 | 1.924 | 0.768 | 0.141 | 19.62 | 0.000272 |
| `P0T1_d0.3_C19` | FALLING | 30000 | inf | 6.18736907 | -0.08958 | 3.335 | 0.357 | 0.409 | 18.73 | 0.00199 |
| `P0T1_d0.1_A` | FALLING | 30000 | 0.00243 | 6.5844034 | -0.03856 | 1.179 | 0.630 | 0.630 | 18.08 | 8.91e-05 |
| `P0T1_d0.1_A2` | FALLING | 30000 | 0.00164 | 6.58426643 | -0.0387 | 1.173 | 0.630 | 0.630 | 18.08 | 0.000391 |
| `P0T1_d0.1_B7` | FALLING | 30000 | 0.00406 | 6.58485305 | -0.04169 | 1.188 | 0.241 | 0.632 | 18.08 | 0.000176 |
| `P0T1_d0.1_C7` | FALLING | 30000 | 0.00249 | 6.58386734 | -0.04828 | 1.184 | 0.127 | 0.630 | 18.19 | 0.000287 |
| `P0T1_d0.1_B19` | FALLING | 30000 | 0.41 | 8.5371204 | 0.0398 | 3.336 | 0.744 | 0.154 | 20.02 | 0.000369 |
| `P0T1_d0.1_C19` | FALLING | 30000 | 0.737 | 9.59439833 | 0.4022 | 2.169 | 0.479 | 0.284 | 18.83 | 0.000769 |
| `P0T1_d0.03_A` | F_TOL | 16851 | 0 | 7.56587985 | 0.001338 | 1.03 | 0.577 | 0.577 | 18.08 | 0.000149 |
| `P0T1_d0.03_A2` | F_TOL | 17174 | 0 | 7.56587985 | 0.001338 | 1.03 | 0.577 | 0.577 | 18.08 | 0.00015 |
| `P0T1_d0.03_B7` | TAIL | 30000 | 2.12e-07 | 7.56692098 | -0.01279 | 1.072 | 0.279 | 0.519 | 18.24 | 0.000247 |
| `P0T1_d0.03_C7` | F_TOL | 16568 | 0 | 7.56587985 | 0.001338 | 1.033 | 0.170 | 0.577 | 18.08 | 0.000148 |
| `P0T1_d0.03_B19` | FALLING | 30000 | 0.436 | 9.52060705 | 0.04915 | 3.387 | 0.745 | 0.152 | 20.12 | 0.000142 |
| `P0T1_d0.03_C19` | FALLING | 30000 | 0.676 | 11.1563381 | 0.436 | 2.079 | 0.474 | 0.287 | 18.73 | 0.00148 |
| `P0T2_d0.3_A` | F_TOL | 16002 | 0 | 6.83740087 | 0.03289 | 1.111 | 0.895 | 0.895 | 12.11 | 0.0189 |
| `P0T2_d0.3_A2` | F_TOL | 11170 | 0 | 6.77004298 | 0.04605 | 1.111 | 0.837 | 0.837 | 12.84 | 0.0259 |
| `P0T2_d0.3_B7` | FALLING | 30000 | 0.0106 | 6.96142086 | 0.05378 | 1.114 | 0.036 | 0.936 | 11.17 | 0.016 |
| `P0T2_d0.3_C7` | FALLING | 30000 | inf | 6.7691585 | 0.04288 | 1.111 | 0.068 | 0.831 | 12.99 | 0.0212 |
| `P0T2_d0.1_A` | F_TOL | 10117 | 0 | 8.45468461 | 0.2627 | 1.011 | 0.950 | 0.950 | 9.631 | 0.009 |
| `P0T2_d0.1_A2` | F_TOL | 8037 | 0 | 8.45534883 | 0.2631 | 1.011 | 0.950 | 0.950 | 9.631 | 0.0092 |
| `P0T2_d0.1_B7` | F_TOL | 14117 | 0 | 8.4542394 | 0.2633 | 1.011 | 0.036 | 0.928 | 9.631 | 0.00584 |
| `P0T2_d0.1_C7` | FALLING | 30000 | 0.012 | 8.57650231 | 0.2921 | 1.139 | 0.019 | 0.962 | 9.631 | 0.00627 |
| `P0T2_d0.03_A` | F_TOL | 4001 | 0 | 9.46624454 | 0.2767 | 1.011 | 0.840 | 0.840 | 9.526 | 0.00278 |
| `P0T2_d0.03_A2` | F_TOL | 4145 | 0 | 9.46624454 | 0.2767 | 1.011 | 0.840 | 0.840 | 9.526 | 0.00278 |
| `P0T2_d0.03_B7` | F_TOL | 7943 | 0 | 9.46674306 | 0.2773 | 1.011 | 0.091 | 0.818 | 9.631 | 0.00143 |
| `P0T2_d0.03_C7` | FALLING | 30000 | 0.000471 | 9.60641274 | 0.3055 | 1.138 | 0.042 | 0.916 | 9.631 | 0.000807 |
| `P0R_d0.03_A` | F_TOL | 26236 | 0 | 7.60907314 | -0.009942 | 1.027 | 0.570 | 0.570 | 17.76 | 0.000178 |
| `P0R_d0.03_A2` | TAIL | 30000 | 2.64e-08 | 7.60909525 | -0.009813 | 1.024 | 0.570 | 0.570 | 17.76 | 3.6e-05 |
| `P0R_d0.03_B7` | FALLING | 30000 | 0.725 | 8.22131343 | 0.2313 | 1.082 | 0.334 | 0.338 | 11.92 | 5.96e-05 |
| `P0R_d0.03_C7` | FALLING | 30000 | inf | 8.26765347 | 0.2784 | 1.064 | 0.081 | 0.838 | 11.24 | 3.31e-05 |
| `P0L_d0.3_A` | FALLING | 30000 | 0.0467 | 4.65603836 | -0.3504 | 2.086 | 0.513 | 0.513 | 27.25 | 0.00118 |
| `P0L_d0.3_A2` | FALLING | 30000 | 0.0381 | 4.63215684 | -0.3529 | 2.115 | 0.516 | 0.516 | 27.18 | 0.000478 |
| `P0L_d0.3_B19` | FALLING | 30000 | 0.496 | 7.05581242 | 0.05514 | 1.961 | 0.770 | 0.140 | 20.17 | 0.000124 |
| `P0L_d0.3_C19` | FALLING | 30000 | inf | 6.23092471 | 0.04421 | 1.811 | 0.396 | 0.364 | 20.71 | 0.000815 |

The three parts of each energy, the consistency reads, the retention per shell and the last forces are in [`m5_68_part0.json`](../data/m5_68_part0.json) and the end files.

### The drafter's expectation

| # | Expectation | Read |
| --- | --- | --- |
| E1 | ONTO A or BELOW THE A END, ONE BASIN for every T1 graft row at $R_g$ = 7 (perhaps "(tail)"); less confidence at $R_g$ = 19, in P0-L and on T2 | **contradicted** at δ = 0.03 on the box of 48: B7 ABOVE THE A END, FAR FROM A (tail) ($\epsilon = 1.38 \times 10^{-4}$, $D$ = 0.142), C7 LEVEL WITH THE A END, NEAR A ($D$ = 0.0114 above $f_D = 10^{-3}$; limit: C7 ended on the centre-inverted image of A, $D = 2.0 \times 10^{-5}$ to it, so the mark is the rule's and not a distinct state); **not read** at δ = 0.3 and 0.1 and in P0-R (NOT CONVERGED). The lower-confidence rows: $R_g$ = 19 and P0-L not read (NOT CONVERGED); T2: B7 at δ 0.03 ABOVE THE A END, NEAR A, B7 at δ 0.1 no label, the rest NOT CONVERGED. Nothing is scored (the expectation names BELOW THE A END, ONE BASIN, a word the audit folds of the plan removed from section 3.4; it is read here as ONTO A or the descriptive BELOW THE A END of test 6, and neither was reached) |

### Limits

The plan's limits of part 0 stand (sections 3 and 3.5): OpenWave's construction of the graft (the author's radius, blend and box are not in the files read); at $R_g$ = 7 and 19 in the box of 48 the band from the blend to the shell is A by construction; the census's B state does not fit inside any graft of the box of 48; an ONTO A at $R_g$ = 19 could not have told the collapse of the graft's wall from a change of the core. No ONTO A was reached, so none of these limits was tested. Beyond them: $D$ compares fields point by point and does not allow for the exact symmetries of the box (the inversion through its centre, the exchanges of axes), which keep the pinned A shell and the energy. T1 C7 at δ 0.03 ended on A's centre-inverted image ($D = 2.0 \times 10^{-5}$ to it), so test 3 withheld ONTO A there; at P0-T2 δ 0.03 the twin is A's image under the exchange of x and y ($D = 4.6 \times 10^{-6}$), so that group's floors come from a mirror pair; at P0-R the twin is nearer A's centre-inverted image (0.0030) than A (0.0226). $D$ was not minimized over the box's symmetries for any other row; these cases are the ones checked.

### Deviations and readings that decide words

| # | Fact or Sentence | What Was Done |
| --- | --- | --- |
| F1 | The timing unit | ran twice: the first did not hold the load of 12 processes (its pads ended early), found by a code audit in a fresh context before any row; the second ran under a held load and its files are the ones the projection used. Only wall times were read. The projection at its caps fit the cap of 48 hours; nothing was trimmed. The controls C1 to C3 ran after the first timing run and before the second (section 9 puts the timing unit before any control); no word is affected |
| F2 | Code audit of part 0, before any row | folded before the rows: a graft whose continuation reads CUT reads CUT (test 1); the kicked arm's end, the stricter reading (R18). The census script's last change was written before the first part 0 end file; no reader or word function changed after a row's end was read. The report script gained tables and plots only after the rows (no word function) |
| F3 | Controls | C1 to C3 ran after the first timing run and before any row, in the order C1 (first try), C2, C1 (second try), C3; C2 after the rows was read once every row of part 0 had ended |
| R1 | the instrument's `fire` "reused unchanged" | the rows ran a line-for-line copy with a checkpoint every 500 iterations, checked bitwise against the instrument's `fire` on toy grids |
| R2 | "set" in sections 3.3 and 3.4 | a group: the rows of one row set and one δ, sharing one A row and one twin |
| R3 | the shell | every row's shell, the twin's included, set to A's ($r_c$ = 4) bitwise |
| R4 | "Every comparison below widens its floors by the $r$ of both rows compared" | the energy floor gains $(r_X + r_A) / E_A$; $D$ is not widened; an infinite $r$ makes the floor infinite, so no comparison against an A row with an infinite $r$ triggers a continuation. Declared before the rows; the stricter reading. **It decided that no continuation ran at P0-T1, δ = 0.3**, where C7 lay 4.84 percent below the A end. Under the other fair reading (the widening applied to the tests of section 3.4 only) the A row and the twin would each have run 10000 more iterations, and C7 too if still below the continued A end; only C7's word could have changed, and only if the continued A row and twin had both ended at f_tol, the plateau or TAIL; B7, B19 and C19 read NOT CONVERGED under either reading |
| R5 | "(tail)" | carried when the X, A or twin end compared is TAIL |
| R6 | an ABNORMAL end | "ABNORMAL: no word" (no row ended ABNORMAL) |
| R7 | C2 not met: "tests 3 to 5 read no label" | no word past test 2 (test 6 also uses the floors) |
| R8 | the kick "sized as in R25-K" | the six upper entries of every free node, $N(0, 1)$, symmetrized, scaled by three secant steps to an excess of 0.02 max(1, $\lvert E \rvert$); the generator from the unit's name; no kick ran |
| R10 | "continued by 10000 iterations" | the FIRE state carried on, the energy history restarted; no continuation ran |
| R11 | the A row or the twin CUT | CUT (none was cut) |
| R12 | power warning | an end file CUT (none occurred) |
| R13 | C2 | split into the twin's start before the rows and the plan's known answer after them |
| R14 | C1 | the gates' output written to the control's folder, so the data file of record of M5.21.2b was not overwritten |
| R18 | test 4 and 5: "the kicked continuation ... returns within $10^{-5}$ of $E_X$" (the plan states no end condition on the arm) | by the maintainers' ruling: HELD needs the arm ended at f_tol, the plateau or TAIL; an arm FALLING and not lower reads no label; an arm lower by more than $10^{-5}$ reads LEFT ON A KICK; no kick ran |

### Not computed

| Item | Why |
| --- | --- |
| every continuation of section 3.3 | no group met its trigger (R4 at P0-T1, δ 0.3) |
| every kicked arm of test 4 | no graft reached test 4 |
| a word on the author's statement | no row reached ONTO A or a DISTINCT word |
| the census's own-wall rows at δ 0.03, on T2 below δ 0.3, at N = 64 or 72 | not on record (M5.21.2b ran δ 0.3, 0.2, 0.1 at N = 48) |

### Equation-to-code map

| Term | Function | File |
| --- | --- | --- |
| the graft (6) and the shell | `graft_seed` | [`m5_68_census.py`](../scripts/m5_68_census.py) |
| energy, gradient, stencils, seeds, reads | `e_parts`, `grad`, `seed3`, `pin_shell`, `consistency`, `retention`, `r_half`, `min_gap` | [`m5_21_2b_a_instrument.py`](../scripts/m5_21_2b_a_instrument.py) (unchanged) |
| FIRE with checkpoints | `fire_resumable` | `m5_68_census.py` |
| the end rule of section 3.3 | `end_rule`, `r_of` | `m5_68_census.py` |
| the continuation rule | `continuation_plan`, `cont_decision` | `m5_68_census.py` |
| $\epsilon$, $D$, the floors, C2 | `compare`, `dist`, `floors_of` | `m5_68_census.py` |
| the kick of test 4 | `kick_field` | `m5_68_census.py` |
| the words of section 3.4 | `word_of`, `decide_graft` | `m5_68_census.py` |
| controls C1, C2, C3 | `control_c1`, `control_c2`, `control_c3` | `m5_68_census.py` |
| tables, section 3.5, plots | `group_table`, `graft_table`, `row_table`, `section_3_5`, `part0_plots` | [`m5_68_report.py`](../scripts/m5_68_report.py) |

### Regeneration of the heavy arrays (local, not tracked)

Each row's end field and last checkpoint (`end_state.npz`, `ckpt.npz`; about 16 MB at N = 48 and 54 MB at N = 72 each) are regenerated from `R/scripts` by `python3 -I m5_68_census.py --row <ID> --out ../checkpoints/m5_68/rows/<ID>`, deterministic (FIRE from the seed of equation (6), no random input), for the 38 row ids listed in the table above; then `python3 -I m5_68_report.py --part0 --out-json ../data/m5_68_part0.json --plots` rewrites the summary and the plots.

## FINDINGS OF PART A: THE STRAIGHT ½ LINE

> **Part a in brief.** Part a shows the energy per unit length of the symmetric continuous-core line, solved in one dimension and RESOLVED at every wall on action (i) at all three couplings: over (4) at $R$ = 128 it reads 43.036 and 110.18 at $\sqrt{10}$, 24.200 and 60.677 with ½, and 1.0000020 at 0, with exponents between δ = 0.03 and 0.01 of 2.1443, 2.1633 and 3; on action (ii) 22 of 28 keys are RESOLVED. It states no tension: every one of the 16 tension gates is closed for want of a Hessian read (the polar Hessian units were not run, deviation 4). One polar pair returned: the kicked symmetric line at $\sqrt{10}$, a1 reads STAYS SYMMETRIC on both grids at both δ. Everything else of part a carries no statement on a minimum or a floor: on action (ii) and at 0, a1 the polar pairs read SOFT ASYMMETRY LEFT; at a2 and a3, at $\sqrt{10}$ and at 0, every kicked polar relaxation was still FALLING at its cap and the pairs read NOT COMPARED (their energies below $E_{\mathrm{PS}}$ are prints); C17 (a) and (b) are met and C17 (c) is not read; every lattice word and crossover read is WITHHELD (control C11 not met), the ordered tests' reads (LINE LEFT, NOT CONVERGED, no label, "not monotone") kept as prints; every C23 word is NOT CONVERGED; the lattice Hessian labels were read on ends that are not stationary. Of the drafter's expectations, E8 and E9 are met (E9 could not fail once the Hessian units were not run); none is contradicted; E2, E3, E4, E5, E6 (its PR0 part; its C17 (a) and (b) met), E7 and E10 are not read.

Summary data: [`../data/m5_68_parta.json`](../data/m5_68_parta.json) (every number the tables below print). Scripts: [`../scripts/m5_68_terms.py`](../scripts/m5_68_terms.py), [`../scripts/m5_68_radial.py`](../scripts/m5_68_radial.py), [`../scripts/m5_68_lattice.py`](../scripts/m5_68_lattice.py). The words are the frozen rules of § 4.4 as amended, applied by the scripts' `words` functions to the end files; a read that carries no word is marked as a print.

### A.1 Controls

One rule (§ 5): at most three tries; a control not met withholds every word it guards.

| Control | Tries, Result | Read | Plan Time | Failing Input, As Read |
| --- | --- | --- | --- | --- |
| C4 | 2, met | relative error 0 (bar $10^{-13}$) | | eigenvalues taken unsorted, through `energy_i` with a per-node permuted eigensolver: 0.97, fails |
| C5 | 1, met | $1.1 \times 10^{-16}$; the rotation $2.7 \times 10^{-30}$ (bars $10^{-12}$, $10^{-14}$) | | differences of unsorted eigenvalues: 1215, fails |
| C6 | 1, met (amended form) | lattice $3.4 \times 10^{-9}$; one-dimensional $1.3 \times 10^{-9}$ (i), $9.2 \times 10^{-8}$ (ii); polar $3.4 \times 10^{-9}$ (i), $2.7 \times 10^{-8}$ (ii) | bar $10^{-7}$ | the eigenvector of the wrong eigenvalue: 0.134 (lattice), 0.062 (polar), fails |
| C6-0 | 1, met (amended form) | lattice $2.3 \times 10^{-10}$; one-dimensional $4.4 \times 10^{-11}$, $9.2 \times 10^{-8}$; polar $2.8 \times 10^{-9}$, $2.7 \times 10^{-8}$ | bar $10^{-7}$ | the coupling left at $\sqrt{10}$ in the gradient: 0.211, 0.214, fails |
| C7 | 2, met | the point ratio at $h = 5 \times 10^{-4}$: 1 within $4.5 \times 10^{-8}$ through `energy_i` and `energy_block_p`; orders 2.0000; the hedgehog 2.0000 (bars set at the build: the plan gives none) | ratio 1.0000000001; hedgehog 2.0000 | κ replaced by 4κ: 4.0000, fails |
| C8 | 1 under amendment 2 § VI (three tries under the replaced solver), met | $T$ over (4) = 1 within $10^{-5}$ at both δ and both inner radii; $\rho_{1/2}$ the closed form; the two parts equal | 1.00001 | the axis value left free: reads 1 within $10^{-5}$, **does not fail** |
| C9 | 1, met | IC: $\varphi = 5.6 \times 10^{-7}$ and $\nu = 1.4 \times 10^{-5}$ against a largest diagonal of 633, relative $8.8 \times 10^{-10}$ and $2.1 \times 10^{-8}$ (bar $10^{-5}$) | | a step of $10^{-2}$: fails |
| C10 | 3, **not met** as a whole; read per instrument (amendment 2 § IV) | lattice cases met (errors $10^{-9}$ and $10^{-8}$ of the largest diagonal); the polar part void with the retired reader (0.070 of the largest diagonal) | | no preconditioner, 400 iterations: fails on the polar part; on the lattice cases it does not fail |
| C10-0 | 1, met | errors $1.5 \times 10^{-12}$ to $3.3 \times 10^{-11}$ of the largest diagonal | | the reader stopped at 10 iterations: fails on the S cases |
| C11 | 1, **not met** | block sector lowest $+2.6 \times 10^{-9}$, nothing below $-10 \varphi = -1.6 \times 10^{-9}$ | $-2.6 \times 10^{-3}$ (the record) | the reader restricted to the director row: $-4.5 \times 10^{-9}$, below $-10\varphi$: **does not fail as named** |
| C12 | 1 under amendment 2 § VI, met (under the replaced solver: try 1 aborted on the solver's defect, try 2 stopped at the amendment) | $5.7 \times 10^{-6}$ at both stages and both δ | bar $10^{-4}$ | the pair mean left out of a2: 0.90 and 1.00 percent high, fails |
| C13 | 1 under amendment 2 § VI, met (under the replaced solver two tries **not met**: $6.7 \times 10^{-5}$, then $1.5 \times 10^{-5}$, against $10^{-8}$) | $7.1 \times 10^{-14}$ | bar $10^{-8}$ | the pin on unsorted eigenvalues: 0.42, fails; not shown able to fail on the stage mask |
| C13-0 | 1 under amendment 2 § VI, met (under the replaced solver: try 1 aborted, try 2 met at $3.8 \times 10^{-15}$) | $5.0 \times 10^{-15}$ | bar $10^{-8}$ | the pin on unsorted eigenvalues: 0.98, fails; not shown able to fail on the stage mask |
| C14 | 1, met | 2.1511 (relative $3.7 \times 10^{-5}$) | 2.151 | the line on a node 1.887, a full turn 4.011: fail |
| C15 | 1, met | orders 6.00, 4.00, 2.00; falls 3.90 and 4.30; ratio $3.2 \times 10^{-6}$; overlaps $2 \times 10^{-32}$ and 0.988 | 6, 4, 2; 3.9, 4.3; $3.2 \times 10^{-6}$ | the director-pair entry (2.83), the core mode (rises 9.5 and 3.0), the pointwise span (1.0): fail |
| C15-0 | 2, met | falls 3.96 and 3.99; ratio $7.6 \times 10^{-5}$ | 3.96, 3.99; $7.6 \times 10^{-5}$ | (a') the core angle mode, (d) the area-changing or pointwise span: fail; (a) has no failing input at 0 |
| C16 | 1, met | orders 1.95; falls 1.93, 1.96, 1.97 | 1.95; 1.94, 1.95, 1.98 | the dilation (orders 1.09 to 1.47): fails |
| C18 | 1, met | (a) 0; (b) ratios 27 within $1.1 \times 10^{-9}$ | $5 \times 10^{-7}$, $10^{-9}$ | the default coupling 0.22, the fixed mean 0.999: fail |
| C19 | 1, met (amended form) | twist $D_A$ $1.6 \times 10^{-13}$, $2.6 \times 10^{-13}$; maps $4.1 \times 10^{-4}$, $3.3 \times 10^{-4}$; $\beta_-$ $4.32 \times 10^{-6}$, $7.65 \times 10^{-7}$; $\epsilon_E$ $4.32 \times 10^{-5}$, $1.0 \times 10^{-5}$ | $2.6 \times 10^{-13}$; $3.6 \times 10^{-4}$; the expectation $4.3 \times 10^{-6}$, $7.6 \times 10^{-7}$ | the stretch: $D_A$ $6.0 \times 10^{-3}$ to 0.10, fails |
| C21 (i) | 1, met (amended form) | on the five toys none below $-2 \times 10^{-3}$ off (10); the lowest value off (10) $+6.3 \times 10^{-9}$ to $+6.9 \times 10^{-9}$ | none below the bar; $-8.0 \times 10^{-8}$ | the old lab-frame form: 39, 43, 42 (δ 0.03) and 51, 53 (δ 0.01) values, the lowest $-4.1 \times 10^5$ to $-8.5 \times 10^6$, the least negative $-3.8 \times 10^{-3}$ to $-0.11$; fails, **with other numbers than the amendment quotes** (8, 12, 10 and 6, 8; the least negative below $-0.2$; the lowest $-163$) |
| C24 | 1, met | $T$ within $2.2 \times 10^{-6}$ and $2.6 \times 10^{-6}$ of the plan-time values, CONVERGED | bar $2 \times 10^{-5}$ | the library-default stop: $1.6 \times 10^{-4}$, $2.7 \times 10^{-4}$ high, fails |
| C9 (per ring), C17 (c), C20, C21 (ii), C22, C25, C26 | **not read** | the polar Hessian units were not run (deviation 4) | | |
| C17 | 1; (a) and (b) met, (c) not read, so **not met** as a whole | (a) PS0 at a1 over (4): $1 + 4.84 \times 10^{-5}$ at both δ; (b) PR0 at a1 on G1 and G2: SOFT ASYMMETRY LEFT on CONVERGED ends at both δ, neither BREAKS SYMMETRY nor LOWER, REARRANGED | (a) $1 + 4.8 \times 10^{-5}$ | (a) C8's, which did not fail; (b) and (c) not shown able to fail |

C4, C5, C6 and C6-0 were executed once at their own small inputs before the timing unit, while the code paths were exercised; only their met flags were seen and their outputs were deleted. C6, C6-0 and C19 above are the reruns on the amended polar form; their earlier results on the old polar form are kept beside them and are not counted for the amended instrument.

### A.2 How every row of part a ended

| Family | Units | End Words |
| --- | --- | --- |
| R1-i ($\sqrt{10}$, both normalizations) and R1-i0 | 108 | 108 CONVERGED |
| R1-ii (a1, a2) | 56 | 50 CONVERGED, 6 NOT CONVERGED: `R1ii-a1-d0.03-R4-n3000`, `R1ii-a1-d0.03-R8-n3000`, `R1ii-a1-d0.03-R96-n3000`, `R1ii-a1-d0.03-R471-n3000`, `R1ii-a1-d0.01-R4-n3000`, `R1ii-a1-d0.01-R8-n3000` (the Newton polish of amendment 2 § VI ended on a step that lowers nothing, after 6 to 17 steps, its half-decrement over $T$ at $2.2 \times 10^{-11}$ to $1.6 \times 10^{-8}$ against the bar $10^{-13}$; 51 R1 ends ran their descent to 20000 iterations and 45 of them read CONVERGED) |
| C1 arms ($\sqrt{10}$) | 50 | 50 FALLING |
| C1-0 arms (0) | 30 | 13 CONVERGED, 17 FALLING |
| C23, C23-0 | 12 | 12 FALLING |
| CB, CB-0 | 6 | 6 FALLING |
| CH1, CH1-0 | 16 | 16 NOT RUN: "no MELTED end at this (delta, h)" (every end of every rung is classed UNMELTED) |
| CH23, CH23-0 | 12 | 12 READ |
| PS, PS0 on two grids | 32 | 32 CONVERGED |
| PR, PR0 on two grids | 32 | 16 CONVERGED, 16 FALLING (every PR and PR0 end at a2 and a3, at $\sqrt{10}$ and at 0) |
| C19 units on the PS0 ends | 12 | 12 READ; the known answer met on 10, not met on 2 (A.7) |
| PH, PH0 on two grids | 32 | not run (deviation 4) |

FALLING is the continuation test of § 4.3: 1000 more plain iterations moved the energy by more than $10^{-6}$ relative, or changed the core class. Every lattice arm ran to its cap (20000 iterations, 10000 for the kicked arm) except five C1-0 S arms at δ 0.03, $h$ 0.3 and 0.15, which stopped earlier, and so did their continuations (deviation 14).

### A.3 R1: the energy of the symmetric continuous-core line

Every tension gate is closed (A.8), so the tables below are printed as "the energy of the symmetric continuous-core line; no tension is stated: the gate is closed for want of a Hessian read", each key with its own gate's reasons in A.8. $T$ below is that energy per unit length at stage a1, solved by amendment 2 § VI on 1500 radial nodes and rerun on 3000; the value quoted is the rerun's. At $\sqrt{10}$ and 0 these are reruns of the plan-time solves of § 4.2 and amendment 1 § II (§ 11: not blind). The bound of amendment 1 § II:

$$
T \ge \frac{\pi}{3} \sqrt{\kappa H} \ \delta^3 \qquad (4)
$$

**Action (i), $T$ over (4); every key RESOLVED** (both ends CONVERGED, agreement within $10^{-4}$; the largest disagreement $1.3 \times 10^{-5}$). By C13 (guard not shown able to fail on the stage mask) these are also the symmetric values of stages a2 and a3. The rows are guarded by C8 (the named failing input did not fail), C12, C13 and C24, all met.

| $R$ | $\sqrt{10}$, δ 0.03 | $\sqrt{10}$, δ 0.01 | $\sqrt{10}$ with ½, δ 0.03 | $\sqrt{10}$ with ½, δ 0.01 | 0, δ 0.03 | 0, δ 0.01 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 55.73608 | 135.7203 | 30.27923 | 72.3303 | 1.0001993 | 1.0000011 |
| 1 | 49.07108 | 122.693 | 26.59235 | 65.42392 | 1.0000012 | 1.0000012 |
| 2 | 44.91695 | 114.1534 | 24.693 | 61.67266 | 1.0000013 | 1.0000013 |
| 4 | 43.24738 | 110.6287 | 24.22189 | 60.72139 | 1.0000014 | 1.0000014 |
| 8 | 43.03826 | 110.1834 | 24.19993 | 60.67685 | 1.0000015 | 1.0000015 |
| 15 | 43.03576 | 110.1781 | 24.19989 | 60.67678 | 1.0000016 | 1.0000016 |
| 32 | 43.03577 | 110.1781 | 24.1999 | 60.6768 | 1.0000018 | 1.0000018 |
| 128 | 43.0358 | 110.1782 | 24.19991 | 60.67683 | 1.0000020 | 1.0000020 |
| 471 | 43.03582 | 110.1783 | 24.19992 | 60.67686 | 1.0000023 | 1.0000023 |

At $K_\lambda = 0$ the ratio reads 1.0000012 to 1.0000023 at $R \ge 1$ and 1.0002 at $R$ = 0.5, δ = 0.03 (plan time: $1.2 \times 10^{-6}$ to $2.3 \times 10^{-6}$ above, and $2.0 \times 10^{-4}$ at 0.5). At $\sqrt{10}$, $R$ = 128: $T = 1.21681 \times 10^{-3}$ (δ 0.03) and $1.15378 \times 10^{-4}$ (δ 0.01), against the plan's § 4.2 values $1.21682 \times 10^{-3}$ and $1.15380 \times 10^{-4}$.

**Action (ii), $T$ over $T_{\mathrm{bps}}$ of R25-1** (the 3000-node end; 22 keys RESOLVED, 6 NOT RESOLVED):

| $R$ | a1, δ 0.03 | a1, δ 0.01 | a2, δ 0.03 | a2, δ 0.01 |
| --- | --- | --- | --- | --- |
| 4 | 1.55704 (a print: NOT RESOLVED, the 3000-node end NOT CONVERGED) | 1.55821 (a print: NOT RESOLVED, the 3000-node end NOT CONVERGED) | 1.48800 | 1.49464 |
| 8 | 1.00408 (a print: NOT RESOLVED, the 3000-node end NOT CONVERGED) | 1.00450 (a print: NOT RESOLVED, the 3000-node end NOT CONVERGED) | 0.85222 | 0.86536 |
| 15 | 0.99955 | 0.99995 | 0.84223 | 0.85598 |
| 24 | 0.99955 | 0.99995 | 0.84223 | 0.85598 |
| 48 | 0.99955 | 0.99995 | 0.84223 | 0.85598 |
| 96 | 0.99955 (a print: NOT RESOLVED, the 3000-node end NOT CONVERGED) | 0.99995 | 0.84223 | 0.85598 |
| 471 | 0.99955 (a print: NOT RESOLVED, the 3000-node end NOT CONVERGED) | 0.99995 | 0.84223 | 0.85598 |

The six keys NOT RESOLVED are those whose 3000-node end reads NOT CONVERGED (A.2); their 1500-node ends read CONVERGED and agree with the reruns' values within $6 \times 10^{-6}$, a print that carries no word. Stage a2 at $R \ge 15$ reads $2.040964 \times 10^{-7}$ to $2.040965 \times 10^{-7}$ (δ 0.03) and $2.558558 \times 10^{-9}$ to $2.558560 \times 10^{-9}$ (δ 0.01).

![R1: T over (4) against the wall, action (i); T over T_bps, action (ii)](../plots/m5_68_r1_energy.png)

![R1-i at R = 8: the profiles b/b0 at their ends, with the closed form](../plots/m5_68_r1_profiles.png)

### A.4 The exponents and the comparison of amendment 1 § VI (no word)

$p(R) = \ln [T_{0.03}(R) / T_{0.01}(R)] / \ln 3$, from the R1-i table:

| $R$ | $\sqrt{10}$ | $\sqrt{10}$ with ½ | 0 |
| --- | --- | --- | --- |
| 0.5 | 2.18992 | 2.20738 | 3.00018 |
| 1 | 2.16584 | 2.18054 | 3.00000 |
| 2 | 2.15099 | 2.16684 | 3.00000 |
| 4 | 2.14506 | 2.16345 | 3.00000 |
| 8 | 2.14432 | 2.16330 | 3.00000 |
| 15 | 2.14431 | 2.16330 | 3.00000 |
| 32 | 2.14431 | 2.16330 | 3.00000 |
| 128 | 2.14431 | 2.16330 | 3.00000 |
| 471 | 2.14431 | 2.16330 | 3.00000 |

At $K_\lambda = 0$ the exponent is 3 at $R \ge 1$, a control and not a result. At $\sqrt{10}$ it reads 2.14431 (no ½) and 2.16330 (with ½) at $R \ge 15$ (plan time at $R$ = 128: 2.144 and 2.163).

The volume's formula for the frozen plane, stated with "∼" (their number, not replayed):

$$
T \sim \frac{\pi K_\lambda \delta^2}{\log \left[ K_\lambda / (\delta \sqrt{\kappa H}) \right]}
$$

| Rows | δ | The Rows' $T$ At $R$ = 128 | The Formula At $\sqrt{10}$ | Rows Over Formula | Plan Time |
| --- | --- | --- | --- | --- | --- |
| $\sqrt{10}$ | 0.03 | $1.21681 \times 10^{-3}$ | $1.920 \times 10^{-3}$ | 0.634 | 0.634 |
| $\sqrt{10}$ | 0.01 | $1.15378 \times 10^{-4}$ | $1.726 \times 10^{-4}$ | 0.669 | 0.669 |
| $\sqrt{10}$ with ½ | 0.03 | $6.84236 \times 10^{-4}$ | $1.920 \times 10^{-3}$ | 0.356 | 0.356 |
| $\sqrt{10}$ with ½ | 0.01 | $6.35406 \times 10^{-5}$ | $1.726 \times 10^{-4}$ | 0.368 | 0.368 |

The formula's exponent between δ = 0.03 and 0.01 is 2.193, against the rows' 2.144 (no ½) and 2.163 (with ½). At $K_\lambda = 0$ the formula is not defined. No word is given to any of these comparisons.

![The exponent p(R) per wall and coupling, with the formula's exponent](../plots/m5_68_r1_exponent.png)

### A.5 The lattice words (C1, C1-0)

The word per (coupling, δ, $h$) by § 4.4 and amendment 1 § II, from the live ends of the rung; every arm of every rung has an end file (none trimmed). **Every C1 word and every crossover read is WITHHELD (control C11 not met).** § 8, Consumers, lists C10, C11 and C14 for the C1 crossover, and C11 guards these words and reads as C10 does (the audit of the record's ruling, deviation 12). The other guards are met: C4, C5, C6, C7, C14, the lattice cases of C10 and C15 at $\sqrt{10}$; C4, C6-0, C7, C14, C18, C10-0, C15-0, C16 at 0. Beside each withheld word, as a print, what the ordered tests of § 4.4 read, with its numbers:

| Coupling, δ, $h$ | Word | The Ordered Tests (A Print) | Lowest End | Its End | $E$ / (4) | $E$ Over The Closed Form On The Same Grid | Optimizer | Class | Walls | $v_S$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\sqrt{10}$, 0.03, 0.2 | WITHHELD (control C11 not met) | LINE LEFT | `C1-d0.03-h0.2-Skick` | FALLING (moved 0.013 in the continuation) | 0.000156 | (printed at 0 only) | preconditioned | UNMELTED | 56 | 0.633 |
| $\sqrt{10}$, 0.03, 0.1 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.03-h0.1-Skick` | FALLING (moved 0.11 in the continuation) | 0.0827 | (printed at 0 only) | preconditioned | UNMELTED | 120 | 0.528 |
| $\sqrt{10}$, 0.03, 0.05 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.03-h0.05-Skick` | FALLING (moved 0.24 in the continuation) | 0.000583 | (printed at 0 only) | preconditioned | UNMELTED | 466 | 0.425 |
| $\sqrt{10}$, 0.03, 0.025 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.03-h0.025-Upre` | FALLING (moved 0.032 in the continuation) | 0.699 | (printed at 0 only) | preconditioned | UNMELTED | 298 | 0.326 |
| $\sqrt{10}$, 0.03, 0.0125 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.03-h0.0125-Skick` | FALLING (moved 0.024 in the continuation) | 1.97 | (printed at 0 only) | preconditioned | UNMELTED | 410 | 0.237 |
| $\sqrt{10}$, 0.01, 0.1 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.01-h0.1-Upre` | FALLING (moved 0.024 in the continuation) | 0.0577 | (printed at 0 only) | preconditioned | UNMELTED | 36 | 0.604 |
| $\sqrt{10}$, 0.01, 0.05 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.01-h0.05-Skick` | FALLING (moved 0.028 in the continuation) | 0.145 | (printed at 0 only) | preconditioned | UNMELTED | 84 | 0.516 |
| $\sqrt{10}$, 0.01, 0.025 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.01-h0.025-Skick` | FALLING (moved 0.04 in the continuation) | 0.515 | (printed at 0 only) | preconditioned | UNMELTED | 136 | 0.428 |
| $\sqrt{10}$, 0.01, 0.0125 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.01-h0.0125-Skick` | FALLING (moved 0.019 in the continuation) | 1.06 | (printed at 0 only) | preconditioned | UNMELTED | 194 | 0.342 |
| $\sqrt{10}$, 0.01, 0.00625 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-d0.01-h0.00625-Upre` | FALLING (moved 0.032 in the continuation) | 2.94 | (printed at 0 only) | preconditioned | UNMELTED | 387 | 0.260 |
| 0, 0.03, 0.3 | WITHHELD (control C11 not met) | no label | `C1-0-d0.03-h0.3-Skick` | CONVERGED (moved 1.3e-14 in the continuation) | 0.0265 | 0.0448 | preconditioned | UNMELTED | 24 | 0.784 |
| 0, 0.03, 0.15 | WITHHELD (control C11 not met) | no label | `C1-0-d0.03-h0.15-Upre` | CONVERGED (moved 5.4e-10 in the continuation) | 0.0691 | 0.0774 | preconditioned | UNMELTED | 60 | 0.494 |
| 0, 0.03, 0.075 | WITHHELD (control C11 not met) | no label | `C1-0-d0.03-h0.075-Skick` | CONVERGED (moved 9.8e-07 in the continuation) | 0.00107 | 0.00109 | preconditioned | UNMELTED | 1 | 0.276 |
| 0, 0.01, 0.15 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-0-d0.01-h0.15-Upre` | FALLING (moved 1.2e-06 in the continuation) | 7.66e-05 | 0.000112 | preconditioned | UNMELTED | 114 | 0.724 |
| 0, 0.01, 0.075 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-0-d0.01-h0.075-Skick` | FALLING (moved 0.0012 in the continuation) | 0.00019 | 0.000207 | preconditioned | UNMELTED | 0 | 0.441 |
| 0, 0.01, 0.0375 | WITHHELD (control C11 not met) | NOT CONVERGED | `C1-0-d0.01-h0.0375-Skick` | FALLING (moved 0.0093 in the continuation) | 0.00309 | 0.00315 | preconditioned | UNMELTED | 0 | 0.242 |

How each print follows from the ordered tests (none is a word):

- **$\sqrt{10}$, δ 0.03, $h$ 0.2: LINE LEFT** (test 2), read on every live end of the rung (the stricter reading, declared before the rows): the end `C1-d0.03-h0.2-Upre`, FALLING, has its energy centroid 1.05 from the axis, against the bar $R_d / 2 = 1$. The lowest end of the rung, `C1-d0.03-h0.2-Skick`, has its centroid on the axis and reads FALLING; under a lowest-end reading the print would be NOT CONVERGED.
- **Every other rung at $\sqrt{10}$: NOT CONVERGED** (test 3). Every arm of every rung at $\sqrt{10}$ is FALLING (50 of 50).
- **0, δ 0.03, $h$ 0.3, 0.15, 0.075: no label.** The lowest end is CONVERGED and classed UNMELTED, and no end of the rung is classed MELTED. Tests 4 to 6 compare the lowest end with every end of the other class; with none, the rule gives no word (test 7).
- **0, δ 0.01, every rung: NOT CONVERGED** (test 3). At $h$ 0.15 the lowest end `C1-0-d0.01-h0.15-Upre` moved $1.18 \times 10^{-6}$ in the continuation, above the tolerance $10^{-6}$, while the S arms CONVERGED at an energy 232 times higher; at 0.075 and 0.0375 every arm is FALLING.

Every one of the 80 C1 and C1-0 ends is classed UNMELTED ($v$ = 0.977 to 1.000, against the thresholds $(v_S + 1)/2$ of 0.62 to 0.89). The ends carry 0 to 667 walls (bonds whose pair angle jumps by more than 150 degrees). Their lattice energies lie below (4) on every rung at 0 and on every rung with $h \ge 0.025$ at $\sqrt{10}$, down to $1.6 \times 10^{-4}$ of (4) at $\sqrt{10}$ and $7.7 \times 10^{-5}$ at 0. These are prints, not tensions (§ 8: lattice numbers are never quoted as the tension). The one-dimensional value at $R$ = 2, against which § 8 sets the lattice rows, is 44.92 (δ 0.03) and 114.15 (δ 0.01) times (4).

Every arm's end, over (4) (prints):

| Coupling, δ, $h$ | Splain | Spre | Skick | Uplain | Upre |
| --- | --- | --- | --- | --- | --- |
| $\sqrt{10}$, 0.03, 0.2 | FALLING, 0.000276 | FALLING, 0.000177 | FALLING, 0.000156 | FALLING, 0.0143 | FALLING, 0.0034, centroid at 1.05 |
| $\sqrt{10}$, 0.03, 0.1 | FALLING, 0.11 | FALLING, 0.0959 | FALLING, 0.0827 | FALLING, 0.125 | FALLING, 0.122 |
| $\sqrt{10}$, 0.03, 0.05 | FALLING, 0.258 | FALLING, 0.00144 | FALLING, 0.000583 | FALLING, 0.305 | FALLING, 0.269 |
| $\sqrt{10}$, 0.03, 0.025 | FALLING, 0.901 | FALLING, 0.816 | FALLING, 0.754 | FALLING, 0.803 | FALLING, 0.699 |
| $\sqrt{10}$, 0.03, 0.0125 | FALLING, 2.22 | FALLING, 2.08 | FALLING, 1.97 | FALLING, 2.3 | FALLING, 2.05 |
| $\sqrt{10}$, 0.01, 0.1 | FALLING, 0.0919 | FALLING, 0.0761 | FALLING, 0.0668 | FALLING, 0.0826 | FALLING, 0.0577 |
| $\sqrt{10}$, 0.01, 0.05 | FALLING, 0.189 | FALLING, 0.158 | FALLING, 0.145 | FALLING, 0.187 | FALLING, 0.171 |
| $\sqrt{10}$, 0.01, 0.025 | FALLING, 0.731 | FALLING, 0.573 | FALLING, 0.515 | FALLING, 0.847 | FALLING, 0.647 |
| $\sqrt{10}$, 0.01, 0.0125 | FALLING, 1.15 | FALLING, 1.1 | FALLING, 1.06 | FALLING, 1.33 | FALLING, 1.21 |
| $\sqrt{10}$, 0.01, 0.00625 | FALLING, 3.82 | FALLING, 3.15 | FALLING, 3.03 | FALLING, 3.41 | FALLING, 2.94 |
| 0, 0.03, 0.3 | CONVERGED, 0.0265 | CONVERGED, 0.0265 | CONVERGED, 0.0265 | CONVERGED, 0.0272 | CONVERGED, 0.0272 |
| 0, 0.03, 0.15 | CONVERGED, 0.081 | CONVERGED, 0.081 | CONVERGED, 0.081 | CONVERGED, 0.0691 | CONVERGED, 0.0691 |
| 0, 0.03, 0.075 | FALLING, 0.00113 | FALLING, 0.00107 | CONVERGED, 0.00107 | FALLING, 0.007 | FALLING, 0.00308 |
| 0, 0.01, 0.15 | FALLING, 0.0178 | CONVERGED, 0.0178 | CONVERGED, 0.0178 | FALLING, 7.67e-05 | FALLING, 7.66e-05 |
| 0, 0.01, 0.075 | FALLING, 0.000381 | FALLING, 0.000196 | FALLING, 0.00019 | FALLING, 0.0232 | FALLING, 0.0211 |
| 0, 0.01, 0.0375 | FALLING, 0.0156 | FALLING, 0.00632 | FALLING, 0.00309 | FALLING, 0.0301 | FALLING, 0.00511 |

![The lattice ladder: every arm's end over (4) against h; the words are withheld and the ordered tests' reads are prints](../plots/m5_68_lattice_ladder.png)

![Energy histories of the lowest end of each rung, arm then continuation (prints)](../plots/m5_68_lattice_histories.png)

![Cross-sections: the seed and the lowest end at two rungs (prints)](../plots/m5_68_lattice_fields.png)

**The crossover reads** (§ 4.4; at 0 per δ over its three rungs): WITHHELD (control C11 not met) at $\sqrt{10}$ for δ 0.03 and 0.01 and at 0 for δ 0.03 and 0.01, and the note in $\eta$ at 0 likewise. As prints, the ordered tests read "not monotone" for all four and "not monotone in $\eta$" for the note: no rung carries LOWEST UNMELTED or LOWEST MELTED, so each sequence falls to "any other sequence" of the rule.

**The lattice Hessian at the lowest MELTED end (CH1, CH1-0):** not run on any rung, since no rung has a MELTED end.

### A.6 The C23 words and the lattice Hessian labels at their ends

C23 (and C23-0) against CB (and CB-0), the in-block reference with the same start, optimizer and cap. Guards met: C4, C5, C6, C7, C13 (guard not shown able to fail on the stage mask), C15; at 0 C4, C6-0, C7, C18, C13-0 (the same note), C15-0, C16. CH23 is guarded by the lattice cases of C10 and by C10-0, both met; NEGATIVE DIRECTION on IC would also need C11, which is not met, and no CH23 reads it.

| Row | C23 End, $E$ | CB End, $E_{\mathrm{CB}}$ | $(E - E_{\mathrm{CB}}) / E_{\mathrm{CB}}$ (A Print) | Word | CH23 Label | $\lVert g \rVert_{G^{-1}}$ | $g^{\mathsf T} v$ Of The Lowest Vector (6811, 6812) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C23-0-a2-d0.01-h0.0375` | FALLING, 7.1518e-09 | FALLING, 5.4288e-09 | 3.17e-01 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 5.23e-06 | 9.3e-10, 3.4e-10 |
| `C23-0-a2-d0.03-h0.075` | FALLING, 3.0163e-08 | FALLING, 3.0163e-08 | -3.45e-07 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 9.32e-08 | 5.1e-11, 1.1e-10 |
| `C23-0-a3-d0.01-h0.0375` | FALLING, 6.5940e-09 | FALLING, 5.4288e-09 | 2.15e-01 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 3.56e-05 | -7.7e-09, 6.2e-09 |
| `C23-0-a3-d0.03-h0.075` | FALLING, 3.0163e-08 | FALLING, 3.0163e-08 | 3.01e-06 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 1.21e-07 | 8.5e-11, -2.0e-10 |
| `C23-a2-d0.01-h0.0125` | FALLING, 1.1511e-06 | FALLING, 1.1442e-06 | 6.03e-03 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 3.56e-03 | 7.6e-09, -1.4e-09 |
| `C23-a2-d0.01-h0.05` | FALLING, 1.6799e-07 | FALLING, 1.6655e-07 | 8.64e-03 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 1.75e-04 | -1.1e-08, -2.5e-11 |
| `C23-a2-d0.03-h0.0125` | FALLING, 5.8855e-05 | FALLING, 5.8594e-05 | 4.45e-03 | NOT CONVERGED | NEGATIVE ALONG SOFT DIRECTIONS ONLY (both starts at the cap of 3000 products) | 2.23e-02 | 2.0e-07, -2.6e-07 |
| `C23-a2-d0.03-h0.05` | FALLING, 3.8933e-08 | FALLING, 3.6562e-08 | 6.48e-02 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 4.89e-04 | -3.4e-08, -2.1e-08 |
| `C23-a3-d0.01-h0.0125` | FALLING, 1.1434e-06 | FALLING, 1.1442e-06 | -7.33e-04 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 1.87e-03 | 2.4e-08, 8.6e-09 |
| `C23-a3-d0.01-h0.05` | FALLING, 1.6865e-07 | FALLING, 1.6655e-07 | 1.26e-02 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 1.83e-04 | -1.0e-08, -1.1e-08 |
| `C23-a3-d0.03-h0.0125` | FALLING, 5.8833e-05 | FALLING, 5.8594e-05 | 4.07e-03 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 8.82e-03 | -4.6e-07, -1.7e-07 |
| `C23-a3-d0.03-h0.05` | FALLING, 4.2169e-08 | FALLING, 3.6562e-08 | 1.53e-01 | NOT CONVERGED | NOT CONVERGED AT CAP (both starts at the cap of 3000 products) | 9.69e-04 | 3.6e-08, -5.1e-08 |

Every C23 word is NOT CONVERGED: every C23 end and every CB end is FALLING, and the energy differences are prints (at 0, δ 0.03: $-3.45 \times 10^{-7}$ and $+3.01 \times 10^{-6}$, inside the band $10^{-5}$; at 0, δ 0.01: $+0.317$ and $+0.215$). Every CH23 label was read on a FALLING end, a point that is not stationary ($\lVert g \rVert_{G^{-1}}$ and $g^{\mathsf T} v$ printed). Both starts of every CH23 row stopped at the cap of 3000 products, after 239 iterations; eleven read NOT CONVERGED AT CAP. `CH23-a2-d0.03-h0.0125` reads NEGATIVE ALONG SOFT DIRECTIONS ONLY (test 4, which the plan applies at a start at its cap). Its vectors below $-10\varphi = -1.5 \times 10^{-4}$: on start 6811, $-6.07 \times 10^{-4}$ (EXTERIOR ANGLE) and $-4.22 \times 10^{-4}$ (FLAT, weight 0.52 in the flat span); on start 6812, $-4.25 \times 10^{-4}$ and $-1.69 \times 10^{-4}$ (both EXTERIOR ANGLE). Their Ritz residuals are 0.61 to 0.84, about 45 to 60 times $\tau = 0.0135$: the plan's end rule (every residual at most $\tau$) enters only "both starts converged" (tests 4a and 5), so the label stands as the rule gives it, read on vectors that are not converged. $\rho_{0.9}$ reads 0 on all twelve CH23 ends (every C23 end is UNMELTED: the mean of $b$ on the innermost shell is at least $0.9 \ b_0$), so "at least half the weight beyond $\rho_{0.9}$" holds for every vector and the class EXTERIOR ANGLE is decided by the angle components alone. The products' control (C9) is met on all twelve.

### A.7 The polar relaxation words on two grids

Every polar key ran on G1 (400 radii by 32 angles) and G2 (600 by 24); the key at 0, a3 on G1' (300 by 32) and G2' (450 by 24), its words printed "(on 300 and 450 radii)". The words are § 4.4 (at $\sqrt{10}$ and on (ii)) and amendment 1 § III (at 0) per grid, combined by the rule of amendment 2 § V as amended by amendment 3 § III. Every guard of the PR and PR0 words is met, so no word is withheld: C6, C6-0 and C19 on the amended form; C21 (i) (its failing input failed with other numbers than the amendment quotes); C24; C8 (the named failing input did not fail); C15 or C15-0; C16; C4, C5, C7; C17 (a), and at a2 and a3 C17 (b) (guard not shown able to fail). At 0 every word prints the crossing counts of its levels (the largest count along a ray, per level) and carries "(level not star-shaped)" when a level is crossed more than once (amendment 1 § III); the mark is printed with NOT CONVERGED words too.

**The symmetric minimum on each grid (PS, PS0).** Every end CONVERGED by amendment 2 § VI. The R1 value at the same wall is printed beside it, with the difference, and is not used:

| Key | $E_{\mathrm{PS}}$ G1 | $E_{\mathrm{PS}}$ G2 | R1 At The Same Wall, 1500 Nodes (The PS Seed) | (G1 Less R1) / G1 | (G2 Less R1) / G2 |
| --- | --- | --- | --- | --- | --- |
| $\sqrt{10}$, a1, 0.03 | 1.2169517e-03 | 1.2168895e-03 | 1.2168887e-03 | 5.17e-05 | 6.30e-07 |
| $\sqrt{10}$, a2, 0.03 | 1.2169517e-03 | 1.2168895e-03 | 1.2168887e-03 | 5.17e-05 | 6.30e-07 |
| $\sqrt{10}$, a3, 0.03 | 1.2169517e-03 | 1.2168895e-03 | 1.2168887e-03 | 5.17e-05 | 6.30e-07 |
| (ii), a1, 0.03 | 2.4222879e-07 | 2.4222410e-07 | 2.4222165e-07 | 2.95e-05 | 1.01e-05 |
| (ii), a2, 0.03 | 2.0410325e-07 | 2.0409930e-07 | 2.0409723e-07 | 2.95e-05 | 1.01e-05 |
| 0, a1, 0.03 | 2.8275701e-05 | 2.8274940e-05 | 2.8274508e-05 | 4.22e-05 | 1.53e-05 |
| 0, a2, 0.03 | 2.8275701e-05 | 2.8274940e-05 | 2.8274508e-05 | 4.22e-05 | 1.53e-05 |
| 0, a3, 0.03 | 2.8276769e-05 | 2.8275413e-05 | 2.8274508e-05 | 8.00e-05 | 3.20e-05 |
| $\sqrt{10}$, a1, 0.01 | 1.1537298e-04 | 1.1536703e-04 | 1.1538484e-04 | -1.03e-04 | -1.54e-04 |
| $\sqrt{10}$, a2, 0.01 | 1.1537298e-04 | 1.1536703e-04 | 1.1538484e-04 | -1.03e-04 | -1.54e-04 |
| $\sqrt{10}$, a3, 0.01 | 1.1537298e-04 | 1.1536703e-04 | 1.1538484e-04 | -1.03e-04 | -1.54e-04 |
| (ii), a1, 0.01 | 2.9889838e-09 | 2.9889258e-09 | 2.9888956e-09 | 2.95e-05 | 1.01e-05 |
| (ii), a2, 0.01 | 2.5586441e-09 | 2.5585945e-09 | 2.5585686e-09 | 2.95e-05 | 1.01e-05 |
| 0, a1, 0.01 | 1.0472482e-06 | 1.0472200e-06 | 1.0472040e-06 | 4.22e-05 | 1.53e-05 |
| 0, a2, 0.01 | 1.0472482e-06 | 1.0472200e-06 | 1.0472040e-06 | 4.22e-05 | 1.53e-05 |
| 0, a3, 0.01 | 1.0472877e-06 | 1.0472375e-06 | 1.0472040e-06 | 8.00e-05 | 3.20e-05 |

**The words per grid and per pair:**

| Key | G1: End, $(E - E_{\mathrm{PS}})/E_{\mathrm{PS}}$ (A Print), Word | G2: End, $(E - E_{\mathrm{PS}})/E_{\mathrm{PS}}$ (A Print), Word | Pair (Amendment 2 § V) |
| --- | --- | --- | --- |
| $\sqrt{10}$, a1, 0.03 | CONVERGED, -1.03e-07, STAYS SYMMETRIC | CONVERGED, 1.17e-09, STAYS SYMMETRIC | STAYS SYMMETRIC |
| $\sqrt{10}$, a2, 0.03 | FALLING, -1.27e-02, NOT CONVERGED | FALLING, -1.03e-03, NOT CONVERGED | NOT COMPARED (a PR end FALLING) |
| $\sqrt{10}$, a3, 0.03 | FALLING, -5.66e-03, NOT CONVERGED | FALLING, -4.31e-04, NOT CONVERGED | NOT COMPARED (a PR end FALLING) |
| (ii), a1, 0.03 | CONVERGED, 1.17e-08, SOFT ASYMMETRY LEFT | CONVERGED, 1.23e-08, SOFT ASYMMETRY LEFT | SOFT ASYMMETRY LEFT |
| (ii), a2, 0.03 | CONVERGED, 1.53e-09, SOFT ASYMMETRY LEFT | CONVERGED, 1.58e-09, SOFT ASYMMETRY LEFT | SOFT ASYMMETRY LEFT |
| 0, a1, 0.03 | CONVERGED, 4.74e-09, SOFT ASYMMETRY LEFT, crossings [1, 1, 1] | CONVERGED, 4.60e-09, SOFT ASYMMETRY LEFT, crossings [1, 1, 1] | SOFT ASYMMETRY LEFT |
| 0, a2, 0.03 | FALLING, -7.68e-01, NOT CONVERGED (level not star-shaped), crossings [3, 3, 5] | FALLING, -6.67e-01, NOT CONVERGED (level not star-shaped), crossings [3, 1, 5] | NOT COMPARED (a PR end FALLING) |
| 0, a3, 0.03 | FALLING, -9.18e-01, NOT CONVERGED (level not star-shaped), crossings [3, 3, 5]; C19 on the PS0 end did not meet its known answer: its band is not used | FALLING, -8.91e-01, NOT CONVERGED (level not star-shaped), crossings [3, 1, 3] | NOT COMPARED (on 300 and 450 radii) (a PR end FALLING) |
| $\sqrt{10}$, a1, 0.01 | CONVERGED, -1.08e-07, STAYS SYMMETRIC | CONVERGED, -7.08e-09, STAYS SYMMETRIC | STAYS SYMMETRIC |
| $\sqrt{10}$, a2, 0.01 | FALLING, -8.83e-02, NOT CONVERGED | FALLING, -4.37e-02, NOT CONVERGED | NOT COMPARED (a PR end FALLING) |
| $\sqrt{10}$, a3, 0.01 | FALLING, -9.63e-02, NOT CONVERGED | FALLING, -8.44e-02, NOT CONVERGED | NOT COMPARED (a PR end FALLING) |
| (ii), a1, 0.01 | CONVERGED, 6.17e-10, SOFT ASYMMETRY LEFT | CONVERGED, 5.49e-10, SOFT ASYMMETRY LEFT | SOFT ASYMMETRY LEFT |
| (ii), a2, 0.01 | CONVERGED, 1.61e-09, SOFT ASYMMETRY LEFT | CONVERGED, 1.83e-09, SOFT ASYMMETRY LEFT | SOFT ASYMMETRY LEFT |
| 0, a1, 0.01 | CONVERGED, 3.61e-09, SOFT ASYMMETRY LEFT, crossings [1, 1, 1] | CONVERGED, 3.88e-09, SOFT ASYMMETRY LEFT, crossings [1, 1, 1] | SOFT ASYMMETRY LEFT |
| 0, a2, 0.01 | FALLING, -9.00e-01, NOT CONVERGED (level not star-shaped), crossings [3, 3, 5] | FALLING, -8.82e-01, NOT CONVERGED (level not star-shaped), crossings [5, 3, 7] | NOT COMPARED (a PR end FALLING) |
| 0, a3, 0.01 | FALLING, -9.17e-01, NOT CONVERGED (level not star-shaped), crossings [3, 3, 7]; C19 on the PS0 end did not meet its known answer: its band is not used | FALLING, -9.11e-01, NOT CONVERGED (level not star-shaped), crossings [3, 1, 7] | NOT COMPARED (on 300 and 450 radii) (a PR end FALLING) |

**What decides each CONVERGED end's word** (the ratio of each measure at the end to its value right after the kick; STAYS SYMMETRIC needs every ratio at most 0.2, $Q$ and $\Delta_d$ at 0 included; at 0 also $D_A$ at most the larger of $f_A$ and $0.2 D_{A0}$):

| Key, Grid | $S_\lambda$ / $S_0$ | $Q$ / $Q_0$ | $\Delta_d$ / $\Delta_{d0}$ | $D_A$ (At 0: Against $f_A$) | Crossings | Test That Decides |
| --- | --- | --- | --- | --- | --- | --- |
| $\sqrt{10}$, a1, 0.03, G1 | 0.000829 | 0 / 0 | 9.69e-05 | 1.64e-05 | (not used at $\sqrt{10}$ and on (ii)) | STAYS SYMMETRIC: S_λ at most 0.2 S_0 |
| $\sqrt{10}$, a1, 0.03, G2 | 0.000268 | 0 / 0 | 6.1e-05 | 1.08e-06 | (not used at $\sqrt{10}$ and on (ii)) | STAYS SYMMETRIC: S_λ at most 0.2 S_0 |
| (ii), a1, 0.03, G1 | 0.736 | 0 / 0 | 0.693 | 2.35e-06 | (not used at $\sqrt{10}$ and on (ii)) | SOFT ASYMMETRY LEFT: S_λ above 0.2 S_0 |
| (ii), a1, 0.03, G2 | 0.813 | 0 / 0 | 0.699 | 2.11e-06 | (not used at $\sqrt{10}$ and on (ii)) | SOFT ASYMMETRY LEFT: S_λ above 0.2 S_0 |
| (ii), a2, 0.03, G1 | 1 | 0.998 | 1 | 2.18e-06 | (not used at $\sqrt{10}$ and on (ii)) | SOFT ASYMMETRY LEFT: S_λ above 0.2 S_0 |
| (ii), a2, 0.03, G2 | 1 | 0.998 | 1 | 2.17e-06 | (not used at $\sqrt{10}$ and on (ii)) | SOFT ASYMMETRY LEFT: S_λ above 0.2 S_0 |
| 0, a1, 0.03, G1 | 0.869 | 0 / 0 | 0.815 | 2.09e-05 (4.08e-03) | [1, 1, 1] | SOFT ASYMMETRY LEFT: Δ_d above 0.2 Δ_d0 |
| 0, a1, 0.03, G2 | 0.848 | 0 / 0 | 0.806 | 5.89e-06 (9.21e-03) | [1, 1, 1] | SOFT ASYMMETRY LEFT: Δ_d above 0.2 Δ_d0 |
| $\sqrt{10}$, a1, 0.01, G1 | 0.000391 | 0 / 0 | 0.000129 | 1.34e-05 | (not used at $\sqrt{10}$ and on (ii)) | STAYS SYMMETRIC: S_λ at most 0.2 S_0 |
| $\sqrt{10}$, a1, 0.01, G2 | 0.000592 | 0 / 0 | 0.000289 | 2.01e-06 | (not used at $\sqrt{10}$ and on (ii)) | STAYS SYMMETRIC: S_λ at most 0.2 S_0 |
| (ii), a1, 0.01, G1 | 0.724 | 0 / 0 | 0.494 | 3.53e-07 | (not used at $\sqrt{10}$ and on (ii)) | SOFT ASYMMETRY LEFT: S_λ above 0.2 S_0 |
| (ii), a1, 0.01, G2 | 0.751 | 0 / 0 | 0.45 | 2.80e-07 | (not used at $\sqrt{10}$ and on (ii)) | SOFT ASYMMETRY LEFT: S_λ above 0.2 S_0 |
| (ii), a2, 0.01, G1 | 1 | 1 | 1 | 7.32e-07 | (not used at $\sqrt{10}$ and on (ii)) | SOFT ASYMMETRY LEFT: S_λ above 0.2 S_0 |
| (ii), a2, 0.01, G2 | 1 | 1 | 1 | 7.29e-07 | (not used at $\sqrt{10}$ and on (ii)) | SOFT ASYMMETRY LEFT: S_λ above 0.2 S_0 |
| 0, a1, 0.01, G1 | 0.848 | 0 / 0 | 0.743 | 2.72e-07 (3.25e-03) | [1, 1, 1] | SOFT ASYMMETRY LEFT: Δ_d above 0.2 Δ_d0 |
| 0, a1, 0.01, G2 | 0.868 | 0 / 0 | 0.803 | 3.36e-07 (1.67e-03) | [1, 1, 1] | SOFT ASYMMETRY LEFT: Δ_d above 0.2 Δ_d0 |

How the pairs follow from the rule, one by one:

- **$\sqrt{10}$, a1, both δ: STAYS SYMMETRIC** on G1 and G2, the same word on both grids (row 3 of the rule). The ends lie within $1.1 \times 10^{-7}$ of $E_{\mathrm{PS}}$ and $S_\lambda$ fell to $2.7 \times 10^{-4}$ to $8.3 \times 10^{-4}$ of its value after the kick.
- **(ii), a1 and a2, both δ: SOFT ASYMMETRY LEFT** on both grids (row 3). The energies return to $E_{\mathrm{PS}}$ within $1.3 \times 10^{-8}$; at a1 $S_\lambda$ ends at 0.72 to 0.81 of $S_0$; at a2 $S_\lambda$, $Q$ and $\Delta_d$ end at their values after the kick (ratios 0.998 to 1), $S_0$ being $8.3 \times 10^{-9}$ and $9.3 \times 10^{-10}$.
- **0, a1, both δ: SOFT ASYMMETRY LEFT** on both grids (row 3). The ends lie within $4.8 \times 10^{-9}$ of $E_{\mathrm{PS}}$, inside $\epsilon_E$; $D_A$ is below $f_A$; $\Delta_d$ ends at 0.74 to 0.82 of $\Delta_{d0}$, above 0.2, which decides the word.
- **$\sqrt{10}$, a2 and a3, both δ: NOT COMPARED** (row 1: an end FALLING; both ends of every one of these pairs are FALLING).
- **0, a2 and a3, both δ: NOT COMPARED** (row 1: an end FALLING). On G1' at a3 the PR0 word is NOT CONVERGED by the plan's order (every end CONVERGED is tested first), its C19 band not used printed beside it.

No pair reads a breaking word, so the drop bar of 5 percent and NOT RESOLVED IN THE GRID are not reached.

**The 16 FALLING ends**, each as it reads (every one at its cap of 20000 iterations, then the continuation of 1000 moved it by more than $10^{-6}$):

| End | $(E - E_{\mathrm{PS}})/E_{\mathrm{PS}}$ | Moved In The Continuation | $S_\lambda$ (After The Kick) | $Q$ (After The Kick) | $D_A$ (After The Kick) | Crossings | Word On Its Grid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `PR-i-a2-d0.03` (G1) | -0.0127 | 1.42e-03 | 6.75e-04 (2.02e-05) | 2.34e-03 (6.37e-05) | 0.215 (5.00e-03) | [1, 1, 1] | NOT CONVERGED |
| `PR-i-a2-d0.03-G2` (G2) | -0.00103 | 1.90e-04 | 1.93e-04 (1.90e-05) | 6.60e-04 (5.99e-05) | 0.0149 (4.65e-03) | [1, 1, 1] | NOT CONVERGED |
| `PR-i-a3-d0.03` (G1) | -0.00566 | 1.36e-03 | 2.55e-04 (1.74e-05) | 1.20e-03 (6.79e-05) | 0.0628 (4.31e-03) | [1, 1, 1] | NOT CONVERGED |
| `PR-i-a3-d0.03-G2` (G2) | -0.000431 | 6.02e-05 | 9.35e-05 (1.63e-05) | 4.03e-04 (5.88e-05) | 0.0075 (3.97e-03) | [1, 1, 1] | NOT CONVERGED |
| `PR0-i-a2-d0.03` (G1) | -0.768 | 1.37e-01 | 4.27e-03 (3.67e-06) | 1.75e-02 (9.36e-06) | 0.81 (6.83e-04) | [3, 3, 5] | NOT CONVERGED (level not star-shaped) |
| `PR0-i-a2-d0.03-G2` (G2) | -0.667 | 1.39e-01 | 4.63e-03 (3.25e-06) | 1.69e-02 (8.08e-06) | 1.1 (5.68e-04) | [3, 1, 5] | NOT CONVERGED (level not star-shaped) |
| `PR0-i-a3-d0.03` (G1r) | -0.918 | 4.78e-02 | 5.61e-03 (3.84e-06) | 2.61e-02 (1.22e-05) | 0.932 (6.66e-04) | [3, 3, 5] | NOT CONVERGED (level not star-shaped); C19 on the PS0 end did not meet its known answer: its band is not used |
| `PR0-i-a3-d0.03-G2` (G2r) | -0.891 | 6.55e-02 | 3.86e-03 (3.53e-06) | 2.07e-02 (1.02e-05) | 0.897 (6.72e-04) | [3, 1, 3] | NOT CONVERGED (level not star-shaped) |
| `PR-i-a2-d0.01` (G1) | -0.0883 | 1.73e-03 | 4.90e-04 (8.13e-06) | 2.22e-03 (2.56e-05) | 0.874 (5.17e-03) | [1, 1, 1] | NOT CONVERGED |
| `PR-i-a2-d0.01-G2` (G2) | -0.0437 | 2.25e-03 | 3.28e-04 (7.86e-06) | 1.38e-03 (2.48e-05) | 0.561 (4.99e-03) | [1, 1, 1] | NOT CONVERGED |
| `PR-i-a3-d0.01` (G1) | -0.0963 | 1.39e-03 | 3.41e-04 (7.52e-06) | 1.67e-03 (2.93e-05) | 0.884 (4.78e-03) | [1, 1, 1] | NOT CONVERGED |
| `PR-i-a3-d0.01-G2` (G2) | -0.0844 | 1.72e-03 | 3.10e-04 (7.21e-06) | 1.37e-03 (2.60e-05) | 0.822 (4.58e-03) | [1, 1, 1] | NOT CONVERGED |
| `PR0-i-a2-d0.01` (G1) | -0.9 | 4.36e-02 | 1.91e-03 (1.58e-06) | 7.43e-03 (3.98e-06) | 0.921 (6.95e-04) | [3, 3, 5] | NOT CONVERGED (level not star-shaped) |
| `PR0-i-a2-d0.01-G2` (G2) | -0.882 | 5.04e-02 | 2.04e-03 (1.27e-06) | 6.82e-03 (3.09e-06) | 0.904 (5.30e-04) | [5, 3, 7] | NOT CONVERGED (level not star-shaped) |
| `PR0-i-a3-d0.01` (G1r) | -0.917 | 3.43e-02 | 1.87e-03 (1.68e-06) | 8.88e-03 (5.27e-06) | 0.92 (6.69e-04) | [3, 3, 7] | NOT CONVERGED (level not star-shaped); C19 on the PS0 end did not meet its known answer: its band is not used |
| `PR0-i-a3-d0.01-G2` (G2r) | -0.911 | 3.47e-02 | 2.07e-03 (1.36e-06) | 8.38e-03 (3.80e-06) | 0.917 (6.09e-04) | [3, 1, 7] | NOT CONVERGED (level not star-shaped) |

At $\sqrt{10}$, a2 and a3, the ends lie 0.04 to 9.6 percent below $E_{\mathrm{PS}}$, with $S_\lambda$ and $Q$ above their values after the kick; at 0, a2 and a3, 67 to 92 percent below, with $Q$ up to $2.6 \times 10^{-2}$. Every PR0 end at a2 and a3 has levels crossed several times along a ray (crossing counts up to 7) and reads "(level not star-shaped)": its $D_A$ (0.81 to 1.1) is a first-crossing read, not an area measure, and a value above 1 is that read's artifact. All of these are prints: by the rule an end that is not CONVERGED gives NOT CONVERGED on its grid and NOT COMPARED for the pair, and no word on symmetry or on a floor.

**The band of each C19 unit** (on its own PS0 end; $\epsilon_E$ and $f_A$ enter the PR0 word on that grid):

| C19 Unit (PS0 End) | Grid | Known Answer | Twist $D_A$ | Maps $D_A$ | $\epsilon_E$ | $f_A$ | Withholds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `C19-i-a1-d0.03` | G1 | met | 1.6e-13 | 4.08e-04 | 4.42e-05 | 4.08e-03 | nothing |
| `C19-i-a1-d0.03-G2` | G2 | met | 1.7e-13 | 9.21e-04 | 2.00e-05 | 9.21e-03 | nothing |
| `C19-i-a2-d0.03` | G1 | met | 1.6e-13 | 4.08e-04 | 4.42e-05 | 4.08e-03 | nothing |
| `C19-i-a2-d0.03-G2` | G2 | met | 1.7e-13 | 9.21e-04 | 2.00e-05 | 9.21e-03 | nothing |
| `C19-i-a3-d0.03` | G1r | **not met** (maps above $10^{-3}$) | 1.6e-13 | 1.87e-03 | 7.76e-05 | 1.87e-02 | its band is not used; the PR0 word on this grid would read no label on a CONVERGED end; its end is FALLING and reads NOT CONVERGED |
| `C19-i-a3-d0.03-G2` | G2r | met | 1.6e-13 | 8.36e-04 | 3.57e-05 | 8.36e-03 | nothing |
| `C19-i-a1-d0.01` | G1 | met | 2.6e-13 | 3.25e-04 | 1.00e-05 | 3.25e-03 | nothing |
| `C19-i-a1-d0.01-G2` | G2 | met | 2.6e-13 | 1.67e-04 | 1.00e-05 | 1.67e-03 | nothing |
| `C19-i-a2-d0.01` | G1 | met | 2.6e-13 | 3.25e-04 | 1.00e-05 | 3.25e-03 | nothing |
| `C19-i-a2-d0.01-G2` | G2 | met | 2.6e-13 | 1.67e-04 | 1.00e-05 | 1.67e-03 | nothing |
| `C19-i-a3-d0.01` | G1r | **not met** (maps above $10^{-3}$) | 2.6e-13 | 1.75e-03 | 1.36e-05 | 1.75e-02 | its band is not used; the PR0 word on this grid would read no label on a CONVERGED end; its end is FALLING and reads NOT CONVERGED |
| `C19-i-a3-d0.01-G2` | G2r | met | 2.6e-13 | 3.30e-04 | 1.00e-05 | 3.30e-03 | nothing |

The two C19 units on G1' (the key at 0, a3) read maps above $10^{-3}$, so their known answer is not met: their band is not used. On a CONVERGED PR0 end on G1' the word would read "no label"; both ends are FALLING and read NOT CONVERGED, and the pair is NOT COMPARED in any case. In every C19 unit $\beta_-$ includes the twist's energy drop (deviation 15).

![Polar relaxations on both grids: energy over E_PS every 500 iterations, and the asymmetry measure after the kick and at the end](../plots/m5_68_polar_histories.png)

![Polar ends inside rho = 1: a symmetric end (STAYS SYMMETRIC) and two ends that left the symmetric line (FALLING)](../plots/m5_68_polar_fields.png)

### A.8 The gates

Every tension gate reads closed; no TENSION READ is stated, and nothing is loosened. Each gate's sentence is worded by its own reason: "the energy of the symmetric continuous-core line; no tension is stated: the gate is closed for want of a Hessian read (not run: the Hessian units of the polar instrument were not run in this go)", followed by its other reasons and by the PR (or PR0) word on two grids. At $\sqrt{10}$ the sentence adds "(printed as the read that carries the question)" after that word and "(the gate was expected closed before any polar row: amendment 2 § X)".

| Gate | The PR Word On Two Grids | Why Closed |
| --- | --- | --- |
| (i) at $\sqrt{10}$, a1, both δ | STAYS SYMMETRIC (printed as the read that carries the question) | for want of a Hessian read |
| (i) at $\sqrt{10}$, a2 and a3, both δ | NOT COMPARED | for want of a Hessian read; the PR pair NOT COMPARED |
| (ii), a1, δ 0.03 | SOFT ASYMMETRY LEFT | for want of a Hessian read; R1 not RESOLVED at $R$ = 4, 8, 96, 471 |
| (ii), a1, δ 0.01 | SOFT ASYMMETRY LEFT | for want of a Hessian read; R1 not RESOLVED at $R$ = 4, 8 |
| (ii), a2, both δ | SOFT ASYMMETRY LEFT | for want of a Hessian read |
| (i) at 0, a1, both δ | SOFT ASYMMETRY LEFT | for want of a Hessian read; C17 not met as a whole, its part (c) not read |
| (i) at 0, a2 and a3, both δ | NOT COMPARED (on 300 and 450 radii at a3) | for want of a Hessian read; the PR0 pair NOT COMPARED |

The R1 tables of A.3 are printed under these sentences.

### A.9 The record sentences the outcomes select (amendment 1 § V, amendment 2 § IX)

Every sentence holds only for a line uniform along $z$, on the discretization named (the polar grid up to its wall, or OpenWave's stencil inside $R_d$ = 2), and says nothing on physical δ (amendment 1 § V).

| Outcome | Where | The Record's Sentence |
| --- | --- | --- |
| C1 words and crossover reads WITHHELD (control C11 not met) | every rung, every δ, both couplings | no sentence: a withheld word selects none; the ordered tests' reads are prints |
| NOT CONVERGED (C23, C23-0) | all twelve | the same |
| PH not read, C17 (c) not read | every polar key | at 0, a2 and a3 the row "PH READER FAILED, or C17 (c) not met": "no Hessian statement at this stage; the relaxation word stands alone"; at the other keys no row of § V names the case |
| PR SOFT ASYMMETRY LEFT, the same on both grids | (ii), a1 and a2, both δ; 0, a1, both δ | "no lower continuous field was found from this kick; no tension is stated" (the row "PR HELD ABOVE, SOFT ASYMMETRY LEFT (gate closed), NOT CONVERGED"), holding for a read that agrees on two grids (amendment 2 § IX) |
| PR STAYS SYMMETRIC, the same on both grids | $\sqrt{10}$, a1, both δ | the row "PR STAYS SYMMETRIC and PH test 5" needs a PH label, which was not read: not selected; the gate's sentence stands (A.8) |
| PR and PR0 pairs NOT COMPARED | $\sqrt{10}$ and 0, a2 and a3, both δ | "not compared on two grids: no statement" (amendment 2 § IX) |
| theorem (8), C17 met | 0, a1 | not selected: C17 is not met as a whole, its part (c) not read; (a) and (b) are met |

### A.10 The drafter's expectations (not scored)

An expectation is met or contradicted only on ends that carry the word it names; otherwise it is not read.

| # | Expectation | Read | Status |
| --- | --- | --- | --- |
| E2 (amendment 2 § X; not blind) | PH at $\sqrt{10}$, a1: a negative value at number 1, the pair NOT RESOLVED IN THE GRID, about 70 percent | PH not run | not read |
| E3 | C1: LOWEST UNMELTED at the coarse end, LOWEST MELTED at the fine end, a bracket within a factor 2 of § 4.2 | every word WITHHELD (C11); the ordered tests rest on FALLING ends at $\sqrt{10}$ (every end classed UNMELTED, a print) | not read |
| E4 (amendment 2 § X; not blind) | PH on (ii), a2: NEGATIVE DIRECTION in the director-pair entries; on (ii), a1: NOT RESOLVED IN THE GRID | PH not run | not read |
| E5 | C1-0: LOWEST MELTED on all six rungs, about 70 percent | every word WITHHELD (C11); as a print, the three converged rungs at δ 0.03 have no MELTED end, so the ordered tests could not read LOWEST MELTED there | not read |
| E6 (as amended by amendment 3) | C17 (a) and (b) met; PR0 at a2 and a3 STAYS SYMMETRIC | C17 (a) and (b) met; every PR0 end at a2 and a3 FALLING, the pairs NOT COMPARED | (a) and (b) met; the PR0 part not read |
| E7 | C23-0: STAYS IN BLOCK or HELD ABOVE THE IN-BLOCK END | all four NOT CONVERGED (every C23-0 and CB-0 end FALLING) | not read |
| E8 (written after the toy reads) | PR at $\sqrt{10}$, a1, STAYS SYMMETRIC on both grids, about 50 percent | STAYS SYMMETRIC on G1 and G2 at both δ | met |
| E9 (written after the toy reads) | no TENSION READ at $\sqrt{10}$ at any stage, about 90 percent | every gate closed, for want of a Hessian read rather than on the PH labels the expectation rested on; it could not fail once the Hessian units were not run | met as read |
| E10 (amendment 3; not blind) | PH0 at a2 and a3: NEGATIVE DIRECTION on each grid, about 60 percent | PH0 not run | not read |

E1 concerns part 0.

### A.11 Limits

As the plan and the amendments state them:

| Limit | Where Stated |
| --- | --- |
| every read is of a line uniform along $z$; bending and helical modes are not seen | § 11 |
| the lattice rows use OpenWave's stencil inside $R_d$ = 2 only; their energies are never quoted as the tension and are not the author's discretization | § 4.3, § 8, § 11 |
| the bound (4) holds over continuous frozen-block fields; over fields discontinuous at the line the infimum is 0 at every stage | § 1, amendment 1 § II |
| the polar grid holds the axis ring: it cannot see an unmelted core or a moving line | § 8 |
| at $K_\lambda = 0$ the two δ at a1 are one problem in $\eta$ only to about $1.5 \times 10^{-4}$ on the coarsest rung | amendment 1 § II |
| a C23-0 word is a statement at its one spacing | amendment 1 § II |
| the measure $D_A$ misses deformations of angular number 1 or more up to about 0.05 of a level's radius, levels not star-shaped, and fields with the same gap areas | amendment 1 § III |
| nothing is said on physical δ; the author registered no prediction for part a, and nothing is scored | § 6, amendment 1 § V |

The plan did not foresee these (the audit of the record of part a); none changes a word:

| Limit | What It Does To The Reads |
| --- | --- |
| every lattice end was classed UNMELTED ($v$ 0.977 to 1.000) | tests 4 to 6 had nothing to compare: the three converged rungs at 0, δ 0.03 cannot read LOWEST UNMELTED, CH1 never ran, and the crossover could only be the catch-all |
| on (ii), a2, $S_\lambda$, $Q$, $\Delta_d$ and $D_A$ are unchanged from the kick to the end ($S_0$ $8.3 \times 10^{-9}$ and $9.3 \times 10^{-10}$ against 0 on the PS end; $\Delta_d$ is the PS end's own slot shift) | the word SOFT ASYMMETRY LEFT there measures nothing: the test that $S_\lambda$ end at most at 0.2 $S_0$ could not be met by a descent that never moved them |
| at 0, a1 the word is decided by a $\Delta_d$ residue of about $4 \times 10^{-6}$ at $\rho$ about 0.019 | its energy weight is negligible |
| E9 | could not fail once the Hessian units were not run |
| the one CH23 label that is not a cap label | rests on Ritz residuals of 0.81 and 0.84 (about 60 $\tau$) at an end that is not stationary; with C11 not met the reader was never shown able to find a negative OTHER direction |
| LINE LEFT (a print) | rests on a FALLING end whose centroid is 1.05 against a bar of 1.00 |
| $Q$ | the Frobenius norm in the full matrix, both symmetric copies (ruling AL 9), the stricter reading against the $10^{-3} \delta$ bars |
| a row resumed after an interruption | does not equal an uninterrupted one exactly (ruling AL 10) |
| $\rho_{0.9}$ from the azimuthal mean of $b$; the classes in the order FLAT, EXTERIOR ANGLE, TRANSLATION-LIKE, OTHER | with $\rho_{0.9} = 0$ on every CH23 end, EXTERIOR ANGLE holds for every vector with its angle components (A.6) |
| the flat projector on IC | uses regularized normal equations; the span (10) on IC has a null space (checkerboards of spacing $2h$) |

### A.12 Deviations

1. The timing unit ran twice: the first run did not hold the 12-process load (its pads ended early), found by a code audit in a fresh context before any row; the second ran under a held load. Only wall times were read. The projection at its caps fit the cap of 48 hours; nothing was trimmed.
2. Code audits in a fresh context ran before the rows, of the lattice words (missing arms, every live end in the comparison, withholding by controls, C7 through the code it guards) and of the radial words and gate; their findings were folded before the rows they concern.
3. The polar instrument as the plan defined it had an angular artifact, and the one-dimensional solver stopped short of stationarity: amendments 2 and 3. Every polar and one-dimensional unit was held until amendment 2 was public, and the polar units until amendment 3 was public.
4. The polar Hessian units (PH, PH0 on every grid and coupling) were not run, by the maintainers' ruling of 2026-12-05: a code audit of the reader in a fresh context found its values and vectors not resolved on the rows' grids (a bisection tolerance set against a matrix scale near $10^{15}$; the residual bar of amendment 1 § III not applied) and control C26 not meetable as worded. Consequence, nothing loosened: no polar Hessian label; C9 (per ring), C17 (c), C20, C21 (ii), C22, C25, C26 not read; every tension gate closed for want of a Hessian read. C21 was read in its two parts of amendment 3 § IV: part (i) guards PR and PR0, part (ii) guards PH0 at a1.
5. The polar relaxation units ran in a second pass of the launcher after the first pass had ended, from the amended code, whose one-dimensional and lattice row functions were verified identical to the code the first pass ran.
6. Controls: C11 not met (its sentence pairs the ladder's own relaxed end with the known answer of another field of the record; not retried, not amended). C8's named failing input did not fail. C13 and C13-0 are not shown able to fail on the stage mask. C10 is read per instrument. C21 (i)'s failing input failed with other numbers than the amendment quotes (A.1). C4, C5, C6 and C6-0 executed once before the timing unit (A.1). C17 ran once, after the polar relaxation units had ended, its part (c) not read.
7. Declared before the rows and kept: every arm, PS and PR closes with the continuation test; the products of C9 on the polar grid by a colored assembly; the lattice optimizer loop reimplemented with R26-2's settings and the plan's sine-transform preconditioner; a lean block LOBPCG in place of the library's, for memory, with the same end rule and caps; the costlier action priced in the timing items; a power warning ends a row CUT with its state saved; a control run killed on a reader or solver defect is not counted if it left no result; one development solve on C13's input; C11's failing input fails in another way than named.
8. Readings that decide a print or a word: LINE LEFT is read on every live end of a rung, not only the lowest ($\sqrt{10}$, δ 0.03, $h$ 0.2); a rung with no end of the other class reads no label (the three rungs at 0, δ 0.03); RESOLVED needs both ends CONVERGED (the six keys of (ii), a1 that read NOT RESOLVED); the core class from the energy centroid and the four nodes nearest it; the wall count from the pair angle $2\theta$; C10's "within $10^{-6}$" relative to the largest diagonal.
9. The report function (`parta_report`: the summary and the plots) was added to `m5_68_radial.py` after the first pass had ended, while the polar relaxation units ran, and extended after the second pass had ended. The word changes ordered by the rulings of the Hessian reader (the Hessian units not run; C21 in two parts; C17 (b) and (c) counted only on CONVERGED PR0 ends with a word or label actually read; the PH pair NOT COMPARED after a PR end that is not CONVERGED; a unit not run closes its gate) were made before the polar relaxation units started.
10. The kick at $K_\lambda = 0$ (PR0) was sized to an excess of 2.09 to 4.31 percent of the energy, not 2 percent: the sizing search stopped at its cap of 40 evaluations on every PR0 row (at $\sqrt{10}$ and on (ii) the excess reads 0.02 within $2 \times 10^{-5}$). The PR0 words are read against the kick as it was applied ($S_0$, $Q_0$, $\Delta_{d0}$, $D_{A0}$ after it).
11. The asymmetry measures of the polar relaxations were recorded after the kick and at the end only; the energy every 500 iterations.
12. **Word code changed after the ends were read, by the audits of the record of part a** (no row or reader function changed): (a) C11 was added to the guards of the C1 words and of the crossover reads (`GUARDS_C1`, `GUARDS_CROSSOVER`, lattice `words`), from § 8, Consumers, row "C1 crossover": every one of the 16 C1 words and the four crossover reads and the note in $\eta$ changed from the ordered tests' word to WITHHELD (control C11 not met), those reads kept as prints; "no label" is now withheld too; (b) `pr0_word` tests "every end CONVERGED, else NOT CONVERGED" before the C19 band, the plan's order: the PR0 words on G1' at 0, a3 (both δ) changed from "no label" to NOT CONVERGED, their pairs unchanged (NOT COMPARED); (c) `pr0_word` prints the crossing counts and the mark "(level not star-shaped)" with every word, the NOT CONVERGED words included (the order of the print, not of the tests): the eight FALLING PR0 words now carry the mark; (d) each gate's sentence is worded by its own reason, the PR word printed beside it, and the note of amendment 2 § X at $\sqrt{10}$ only (no longer on (ii)).
13. Units that spent more node-evaluations than their size by the plan's unit (a line-search iteration counted as 1.5 evaluations, a product as two): 15 of 366. The twelve CH23 and CH23-0 rows by up to 1.3 percent (the 9 products of C9 and the recomputed quotients beside the 3000 products of each start); `C1-0-d0.03-h0.3-Spre`, 8820 against 2940 (26 evaluations of its line searches in 9 iterations); `PS-ii-a2-d0.01` and its G2 run, 45600 against 27400 and 42000 against 33900 (the 49 evaluations of the Newton polish beside 13 and 5 descent iterations). No unit passed its cap.
14. Five C1-0 S arms at δ 0.03 stopped before their caps and so did their continuations, after 40, 1 and 19 iterations (`C1-0-d0.03-h0.3-Splain`, `-Spre`, `-Skick`) and 6 and 1 (`C1-0-d0.03-h0.15-Spre`, `-Skick`), not 1000: their CONVERGED reads rest on those counts, and `C1-0-d0.03-h0.3-Skick`, the lowest end of its rung, is one of them.
15. In the C19 units $\beta_-$ includes the twist's energy drop, where amendment 1 names the maps: it sets $\epsilon_E = 1.36 \times 10^{-5}$ on `C19-i-a3-d0.01`, the one band not used; no word depends on it.

### A.13 Not computed

| Item | Why |
| --- | --- |
| every polar Hessian label (PH, PH0 on G1 and G2: 32 units), the reader controls C9 (per ring), C20, C21 (ii), C22, C25, C26, and C17 (c); with them every TENSION READ | deviation 4. What it would take: a reader whose values and vectors are resolved on the rows' grids (a bisection tolerance set against each ring's own scale, not a global one near $10^{15}$; vectors from converged inverse iteration; the residual rule of amendment 1 § III applied), C26 reworded so that correct code can meet it, those controls run with their failing inputs, then the 32 units at the sizes of amendment 3 § V (about 26100 factorizations in units of one at G1), in an amendment audited before any of it runs |
| the asymmetry of a polar relaxation between the kick and the end | not recorded (deviation 11) |
| a converged end of PR and PR0 at a2 and a3 | every one FALLING at its cap of 20000 iterations; a longer cap or another optimizer would be a new row |
| CH1, CH1-0 | no MELTED end on any rung |
| a lattice word from a converged comparison at $\sqrt{10}$ | every arm FALLING at its cap |
| part b | withdrawn by the author (amendment 1 § I) |
| perturbations varying along the line; action (ii) with all ten components; the author's discretization; lattice walls beyond $R_d$ = 2; other δ and $K_\lambda$ | § 11 |
| the crossing of the two seeds at $K_\lambda = 0$; a bound at stages a2 and a3; the computation behind the volume's formula | amendment 1 § IX |

### A.14 Equation to code

| Term | Function | File |
| --- | --- | --- |
| action (i) on the lattice: the quartic, the eigenvalue-gradient term, the pin | `energy_i`; `energy_block_p` (frozen block) | [`../scripts/m5_68_terms.py`](../scripts/m5_68_terms.py) |
| the closed form and (4) | `closed_form_b`, `bound4` | `m5_68_terms.py` |
| the flat spans (7) and (10) on the lattice | `flat_tangents`, `sd_operator`, `FlatProjector` | `m5_68_terms.py` |
| the one-dimensional functional of IR (a), both actions | `build_M`, `energy_1d` | [`../scripts/m5_68_radial.py`](../scripts/m5_68_radial.py) |
| the solver of amendment 2 § VI and its end word | `solve_1d`, `newton_polish_1d`, `hess_1d_banded` | `m5_68_radial.py` |
| RESOLVED | `resolved` | `m5_68_radial.py` |
| the exponent $p(R)$ and the comparison of amendment 1 § VI | `words`, `parta_report` | `m5_68_radial.py` |
| the polar grid and the co-rotating form (11), (12) | `Polar`, `phi_deriv`, `D_phi`, `energy_polar` | `m5_68_radial.py` |
| the polar relaxation words and their pairs, the gate | `pr_word`, `pr0_word`, `pr_pair`, `polar_words` | `m5_68_radial.py` |
| the lattice arms, the kick, the continuation test | `run_arm`, `size_kick`, `continuation` | [`../scripts/m5_68_lattice.py`](../scripts/m5_68_lattice.py) |
| the core class, the walls, $Q$, $\Delta_d$ | `core_read`, `core_class` | `m5_68_lattice.py` |
| the lattice word, the crossover read, the C23 word | `lattice_word`, `crossover_read`, `c23_word` | `m5_68_lattice.py` |
| the lattice Hessian reader and its labels | `lobpcg_read`, `classify`, `hessian_label`, `run_hessian_ic` | `m5_68_lattice.py` |
| the guards | `control_met`, `withhold` | `m5_68_lattice.py` |

### A.15 Regeneration of the heavy arrays

The arrays stay local in the run folder (`checkpoints/m5_68/rows/<id>/`): `profile.npz` and `solve_x.npy` (R1), and `end_field.npy`, `arm_x.npy`, `kick_x.npy`, `cont_x.npy` (lattice arms, C23, CB). Each is regenerated by its row, run from `scripts/` with one thread per process: `python3 -I m5_68_radial.py --row <id>` (R1, PS, PR) and `python3 -I m5_68_lattice.py --row <id>` (C1, C1-0, CB, C23, CH). The summary and plots: `python3 -I m5_68_radial.py --report-parta`.
