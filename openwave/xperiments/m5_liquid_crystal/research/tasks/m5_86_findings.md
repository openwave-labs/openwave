# M5.86, findings: half-turn lines from disorder, against a polar control

## 1. What this is

> The record of [M5.86](m5_86_task_details.md) under its plan as merged ([#879](https://github.com/openwave-labs/openwave/pull/879), commit `d10a82f1`), run once with the files pinned in its § 3 and with the integer 3507127025, the first eight hexadecimal digits of that commit read as a number, as the change-log of the roadmap says. Runs and page are the author's, made with AI assistants. Raw files: [`m5_86_outputs/`](../data/m5_86_outputs/), with their digests in [`m5_86_receipt.json`](../data/m5_86_receipt.json). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md).

**In one paragraph.** MET, 12 of 12 lines of the reader, and the condition on single runs holds. Eleven runs cooled from disorder, in which no line was put, have half-turn lines once they are ordered: 57 86 87 38 93 49 a in six, 62 48 a in two on a finer grid, 36 35 37 a in three whose start has an axis with a sign everywhere. What is left late weighs 1.026 of the line of the radial equation in the median. The vector field has none from 16 a/c on.

**What the plan asks the author to state.** The runs were made after the merge, with the files of the merge commit itself (the digests of § 3 of the plan hold), into an empty folder. No file was changed, no run was stopped or repeated, and no output is left out. The six readings of § 10 of the plan were not objected to.

**The machine.** Intel Xeon at 2.10 GHz, 2 processors seen, Linux in a container; gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0; Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1. Two threads. Start 2027-01-01 20:53:05 UTC, end 2027-01-01 21:03:02 UTC.

**The controls.** `check86.py`, before the run and after it, with the same files: 23 lines, 0 fail. `mutate86.py reader` on the records of this run: 12 lines, 0 never fail; 280 records that are not whole, 0 not noticed. `mutate86.py programs` was run before the merge (§ 5 of the plan) and not again.

## 2. The word

| Word | Row | Asked, by § 6 of the plan |
| --- | --- | --- |
| MET | Spin-½ statistics | ⚠️, the partial clause |

The mark is the maintainers' to decide, at the review of these results.

## 3. Each clause of the cell

| Clause | What the run gave |
| --- | --- |
| "half lines" | faces round which the axis comes back with the other sign; the energy inside for each a of line, over the tension of the radial equation: 1.026 in the median of 15 readings, 1.010 in the lightest |
| "selected by the dynamics" | no line was put in: after 24 a/c 68 a in the mean of six runs and 55 a of two on a finer grid, after 28 a/c 36 a of three whose start has an axis with a sign everywhere; melted sites by then: 0.2 % at most |
| "against a polar control" | a vector field with a connection, stiffness and mass of the same kind: no counted line in any reading from 16 a/c on, in three runs |

## 4. Every line, and the condition on single runs

12 of 12 lines of the reader.

| Line | Read | Wanted | Bar |
| --- | --- | --- | --- |
| disorder without a sign, six runs: over 15 a of half-turn line in the mean after 24 a/c | (57 86 87 38 93 49) |  |  |
| and by then under 3 % of the sites are melted | (0.002) |  |  |
| the same at the spacing 0.4 a, two runs: over 15 a of half-turn line in the mean after 24 a/c | (62 48) |  |  |
| and by then under 3 % of the sites are melted | (0.002) |  |  |
| an axis that has a sign at the start, three runs: over 15 a of half-turn line in the mean after 28 a/c | (36 35 37) |  |  |
| and by then under 3 % of the sites are melted | (0.001) |  |  |
| vector field, three runs: no line in any reading from 16 a/c on | (0) |  |  |
| and by then under 3 % of the sites are melted | (0.001) |  |  |
| the energy, with that of motion, falls at every step of every run | yes |  |  |
| six runs, from 40 a/c on: at least four readings with a line of over 10 a | (38 34 31 28 23 17 53 51 50 64 54 44 26 26 26) |  |  |
| the energy of the line for each a, over the tension of the radial equation: median | 1.0258 | 1.04 | ± 0.04 |
| the lightest of these readings | 1.0100 | 1 | ± 0.05 |

**The condition on single runs** (§ 4 of the plan, readings 2 to 4 of its § 10), from the lengths in the files, over 10 a at the time given: it holds.

| Runs | Time | Length of half-turn line, a | At 10 a or less | Allowed |
| --- | --- | --- | --- | --- |
| six without a sign | 24 | 56.9, 85.9, 86.8, 37.8, 93.0, 49.0 | 0 | 2 |
| two at 0.4 a | 24 | 62.3, 48.1 | 0 | 0 |
| three with a signed start | 28 | 36.0, 35.4, 36.7 | 0 | 1 |

## 5. What the reply to the review promised to show

None of this is a bar. It comes from [`beside86.py`](../scripts/m5_86/beside86.py), which imports the pinned programs and changes nothing in them, and from the files of the runs.

**The weight, both ways, run by run.** Energy inside over the length of the lines, over the tension 1.405. First the number that the record stores, which the bar reads; then the one with the energy at rest summed site by site.

| Run | Time | Line, a | Stored | Site by site |
| --- | --- | --- | --- | --- |
| tensor1 | 40 | 37.5 | 1.024 | 1.024 |
| tensor1 | 44 | 34.3 | 1.024 | 1.023 |
| tensor1 | 48 | 30.8 | 1.026 | 1.025 |
| tensor2 | 40 | 27.8 | 1.034 | 1.047 |
| tensor2 | 44 | 22.6 | 1.041 | 1.040 |
| tensor2 | 48 | 17.4 | 1.042 | 1.036 |
| tensor3 | 40 | 53.0 | 1.027 | 1.031 |
| tensor3 | 44 | 51.2 | 1.018 | 1.018 |
| tensor3 | 48 | 49.5 | 1.012 | 1.012 |
| tensor4 | 40 | 0.0 | not weighed |  |
| tensor4 | 44 | 0.0 | not weighed |  |
| tensor4 | 48 | 0.0 | not weighed |  |
| tensor5 | 40 | 64.4 | 1.020 | 1.021 |
| tensor5 | 44 | 54.5 | 1.042 | 1.048 |
| tensor5 | 48 | 44.2 | 1.133 | 1.142 |
| tensor6 | 40 | 26.2 | 1.066 | 1.085 |
| tensor6 | 44 | 26.2 | 1.010 | 1.024 |
| tensor6 | 48 | 26.1 | 1.018 | 1.019 |

Medians of all readings with over 10 a of line: 1.026 and 1.025; the lightest 1.010 and 1.012. A reading stays heavy for some a/c after two lines have joined (§ 7 of the plan).

**The lines of the control, also with the distance across the faces of its periodic box.** No counted line from 16 a/c on by either reading; the widest piece then is 0.5 a.

| Run | Time | Pieces | Widest piece, a: as they are, across the faces | Counted line, a: as they are, across the faces |
| --- | --- | --- | --- | --- |
| polar1 | 8 | 22 | 5.5, 5.5 | 15.8, 15.8 |
| polar1 | 12 | 6 | 2.5, 2.5 | 0.0, 0.0 |
| polar1 | 16 | 6 | 0.5, 0.5 | 0.0, 0.0 |
| polar1 | 20 | 6 | 0.5, 0.5 | 0.0, 0.0 |
| polar1 | 24 | 5 | 0.5, 0.5 | 0.0, 0.0 |
| polar2 | 8 | 36 | 7.0, 7.0 | 37.4, 50.8 |
| polar2 | 12 | 4 | 1.5, 1.5 | 0.0, 0.0 |
| polar2 | 16 | 2 | 0.5, 0.5 | 0.0, 0.0 |
| polar2 | 20 | 2 | 0.5, 0.5 | 0.0, 0.0 |
| polar2 | 24 | 2 | 0.5, 0.5 | 0.0, 0.0 |
| polar3 | 8 | 14 | 2.0, 2.0 | 0.0, 0.0 |
| polar3 | 12 | 11 | 0.5, 0.5 | 0.0, 0.0 |
| polar3 | 16 | 9 | 0.5, 0.5 | 0.0, 0.0 |
| polar3 | 20 | 5 | 0.5, 0.5 | 0.0, 0.0 |
| polar3 | 24 | 4 | 0.5, 0.5 | 0.0, 0.0 |

**The three runs with a signed start, at every reading from 8 a/c on.**

| Time | signed1 | signed2 | signed3 |
| --- | --- | --- | --- |
| 8 | 3085.5; 83.75; 1005.5 | 3607.9; 83.89; 1009.2 | 3824.2; 88.36; 1001.2 |
| 12 | 425.3; 58.65; 736.2 | 1312.9; 65.44; 733.3 | 672.2; 73.17; 761.7 |
| 16 | 71.4; 19.18; 456.8 | 170.7; 33.29; 509.6 | 91.5; 33.08; 561.1 |
| 20 | 46.4; 1.42; 188.8 | 67.2; 11.14; 273.5 | 40.1; 10.41; 268.1 |
| 24 | 41.5; 0.08; 90.5 | 37.0; 1.25; 133.6 | 37.8; 1.46; 124.4 |
| 28 | 36.0; 0.09; 62.5 | 35.4; 0.08; 66.9 | 36.7; 0.10; 68.8 |
| 32 | 17.0; 0.06; 45.0 | 26.4; 0.07; 50.3 | 35.1; 0.08; 55.1 |
| 36 | 15.0; 0.04; 27.1 | 26.3; 0.05; 38.4 | 33.6; 0.07; 49.1 |

Each cell: length of half-turn line in a; share of melted sites in %; energy inside in c₄/a.

**Their starts on finer grids.** The axis of the start is smooth over 1 a and has a sign everywhere. Where it is short its direction changes within one cell, and the reader finds pierced faces there. Cubic splines carry the start to grids two and four times as fine: a line would keep its length, a short spot shrinks with the spacing.

| Start | Spacing | Pierced faces | Length of all pieces, by the rule | Of it at least 4 a wide |
| --- | --- | --- | --- | --- |
| signed1 | 0.5 | 8,823 | 2,346 | 974 |
| signed1 | 0.25 | 9,697 | 1,302 | 17 |
| signed1 | 0.125 | 9,968 | 662 | 0 |
| signed2 | 0.5 | 8,477 | 2,249 | 813 |
| signed2 | 0.25 | 8,929 | 1,178 | 13 |
| signed2 | 0.125 | 9,108 | 604 | 0 |
| signed3 | 0.5 | 8,532 | 2,276 | 916 |
| signed3 | 0.25 | 9,151 | 1,212 | 14 |
| signed3 | 0.125 | 9,425 | 631 | 0 |

With each halving of the spacing the length falls to 0.51 to 0.56 of what it was, while the number of faces changes by 7 to 13 % in all. So these are short spots and not lines. On the finest grid no piece is 4 a wide.

**Seen before, with the integers 43 and 44**, by the same program: [`seen_43_44.json`](../data/m5_86_outputs/beside/seen_43_44.json) has the numbers of our reply. They are not scored.

## 6. What this does not show

- **No sign of −1** under a turn or an exchange of anything. That is the row's own test, and it is not read here.
- **Room for the lines is declared.** An axis without a sign can have half-turn lines and a field with a sign cannot (§ 2 of the plan). The control tests the reader and the cooling, not a law.
- **The disorder is smooth over 1 a.** Rougher disorder falls to Q = 0 and stays there (§ 7 of the plan).
- **Lines leave.** In a finite box with free faces they shorten, and one of the six runs without a sign had 15 a of line or less at 48 a/c (31, 17, 50, 0, 44, 26 a).
- **No line here ends in a charge or belongs to one.**
- **The control has a periodic box, the action free faces.** Counted line in the control before 16 a/c is not part of the bar.

## 7. How to repeat it

```bash
cd openwave/xperiments/m5_liquid_crystal/research/scripts/m5_86
python3 record86.py run 3507127025 OUT     # 10 minutes here
python3 record86.py read OUT --json lines.json
python3 beside86.py weight 3507127025 BESIDE     # also: starts, control
```
