# M5.85, findings: Coulomb's field from a wrong start; the cost of opening a charge

## 1. What this is

> The record of [M5.85](m5_85_task_details.md) under its plan as merged ([#876](https://github.com/openwave-labs/openwave/pull/876), commit `770effb1`), run once with the files pinned in its § 3 and with the integer 1997471665, the first eight hexadecimal digits of that commit, named by the maintainers on the pull request. Runs and page are the author's, made with AI assistants. Raw files: [`m5_85_outputs/`](../data/m5_85_outputs/), with their digests in [`m5_85_receipt.json`](../data/m5_85_receipt.json). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md).

**In one paragraph.** Group E (electric force): MET, 31 of 31 lines inside their bars. Group Q (charge quantization): MET, 23 of 23. Ten pairs that started with an interaction wrong by 14.5 times itself or more came back to 0.9948 to 1.0024 of Maxwell's.

**What the plan asks the author to state.** The runs were made after the merge, with the files of the merge commit itself (the digests of § 3 of the plan hold), into an empty folder. No file was changed, no run was stopped or repeated, and no output is left out. The four readings of § 10 of the plan were not objected to.

**The machine.** AMD Ryzen 9 5950X, 32 processors seen, Linux in a virtual machine; gcc (Ubuntu 11.4.0-1ubuntu1~22.04.5) 11.4.0; Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3. Ten threads. Start 2027-01-01 02:13:50 UTC, end 2027-01-01 02:22:38 UTC.

**The controls.** After the run: `check85.py`: 37 lines, 0 fail. `mutate85.py reader` on the records of this run: 54 lines, 0 never fail; 613 records that are not whole, 0 not noticed. `mutate85.py programs` was run before the merge (§ 5 of the plan) and not again.

## 2. The words

| Group | Word | Row | Asked, by § 6 of the plan |
| --- | --- | --- | --- |
| E | MET | Electric force | ✅, with the strength recorded as an anchor |
| Q | MET | Charge quantization | ✅, with the unit recorded as declared |

The marks are the maintainers' to decide, at the review of these results.

## 3. Each clause of the two cells

| Clause | What the run gave |
| --- | --- |
| "the 1/r⁴ tail extrapolated in the box" | energy density at 10, 12 and 14 a over 2c₄/r⁴, the box taken to infinity: 1.0150, 1.0033, 1.0013; the radial equation has 1.0125, 1.0018, 1.0002. At the start it was off by 0.58 or more |
| "the 1/d law on states" | ten pairs at 16.8 to 23.8 a at the end, interaction over Maxwell's: 0.9948 to 1.0024; the power of the distance -0.985 |
| "whose far field is returned, not put in at the start" | at the start the interaction was wrong by 14.5 times itself or more and the field off the cores by 0.59 of Maxwell's or more; at the end its size is 0.9932 of Maxwell's where it is farthest from it, and 0.032 at most is left over |
| "the same ladder with its boxes compared at the fine spacing" | four rings at 0.4 a, box of 16 a over 20 a: 1.0000, 1.0000, 0.9999, 0.9997 |
| "the exit clause … met on free-faced exits by a reader that tells a surface at the line from a blind one" | three exits: 11 of 11 surfaces, 170 readings; 13 of 13 surfaces, 335 readings; 12 of 12 surfaces, 110 readings. No reading on a surface round the core was blind |

## 4. Every line

54 of 54 lines. "Share" is the distance from the wanted value over the bar. The closest to its bar: "over 2 pi T a + 4 pi^2 c4/a", 73 % of it.

| Group | Line | Read | Wanted | Bar | Share |
| --- | --- | --- | --- | --- | --- |
| E | one charge: density of energy wrong at the start by over 0.25 | yes (0.58) |  |  |  |
| E | 64 a/c later, mean at 10 a over 2 c4/r^4, box to infinity | 1.0150 | 1.0125 | ± 0.01 | 25 % |
| E | in the box of 28 a | 1.0150 | 1.0125 | ± 0.01 | 25 % |
| E | 64 a/c later, mean at 12 a over 2 c4/r^4, box to infinity | 1.0033 | 1.0018 | ± 0.01 | 16 % |
| E | in the box of 28 a | 1.0034 | 1.0018 | ± 0.01 | 16 % |
| E | 64 a/c later, mean at 14 a over 2 c4/r^4, box to infinity | 1.0013 | 1.0002 | ± 0.01 | 11 % |
| E | in the box of 28 a | 1.0015 | 1.0002 | ± 0.01 | 12 % |
| E | spacing 0.5 a over 0.4 a | 1.0009 | 1.0000 | ± 0.01 | 9 % |
| E | its energy in four boxes, with Maxwell's outside: the spread over the mean | 1.6e-06 | 0.0000 | ± 0.0015 | 0 % |
| E | its energy over that of a charge started right | 1.0000 | 1.0000 | ± 0.001 | 0 % |
| E | pairs: interaction wrong at the start by over three times itself | yes (14.5) |  |  |  |
| E | all: field off the cores wrong at the start by over 0.4 | yes (0.59) |  |  |  |
| E | pair1, opposite, h5 at 16.8 a: interaction over Maxwell's | 0.9975 | 1.0000 | ± 0.012 | 21 % |
| E | pair1, equal, h5 at 20.9 a: interaction over Maxwell's | 1.0019 | 1.0000 | ± 0.012 | 16 % |
| E | pair2, opposite, h5 at 19.1 a: interaction over Maxwell's | 0.9968 | 1.0000 | ± 0.012 | 26 % |
| E | pair2, opposite, h4 at 19.1 a: interaction over Maxwell's | 0.9973 | 1.0000 | ± 0.012 | 23 % |
| E | pair2, opposite, wide at 18.7 a: interaction over Maxwell's | 0.9948 | 1.0000 | ± 0.012 | 44 % |
| E | pair2, equal, h5 at 23.5 a: interaction over Maxwell's | 1.0016 | 1.0000 | ± 0.012 | 13 % |
| E | pair2, equal, h4 at 23.5 a: interaction over Maxwell's | 1.0017 | 1.0000 | ± 0.012 | 14 % |
| E | pair2, equal, wide at 23.4 a: interaction over Maxwell's | 1.0012 | 1.0000 | ± 0.012 | 10 % |
| E | pair3, opposite, h5 at 21.1 a: interaction over Maxwell's | 0.9973 | 1.0000 | ± 0.012 | 23 % |
| E | pair3, equal, h5 at 23.8 a: interaction over Maxwell's | 1.0024 | 1.0000 | ± 0.012 | 20 % |
| E | opposite, middle distance: box less the wider box | 0.0020 | 0.0000 | ± 0.01 | 20 % |
| E | opposite, middle distance: spacing 0.5 a less 0.4 a | -0.0004 | 0.0000 | ± 0.01 | 4 % |
| E | equal, middle distance: box less the wider box | 0.0004 | 0.0000 | ± 0.01 | 4 % |
| E | equal, middle distance: spacing 0.5 a less 0.4 a | -0.0001 | 0.0000 | ± 0.01 | 1 % |
| E | interaction ~ d^p, both signs, three distances: p | -0.9853 | -1.0000 | ± 0.1 | 15 % |
| E | all: size of the field off the cores over Maxwell's | 0.9932 | 1.0000 | ± 0.015 | 46 % |
| E | what is left over, largest | 0.0316 | 0.0000 | ± 0.07 | 45 % |
| E | pairs at the end: energy of motion over that of the field | 0.0005 | 0.0000 | ± 0.002 | 23 % |
| E | the degree of the box: 2 for equal, 0 for opposite charges | yes  |  |  |  |
| Q | ring of 3.5 a at the fine spacing, box of 16 a over 20 a | 1.0000 | 1.0000 | ± 0.0015 | 1 % |
| Q | spacing 0.5 a over 0.4 a | 1.0041 | 1.0000 | ± 0.01 | 41 % |
| Q | over 2 pi T a + 4 pi^2 c4/a | 1.0109 | 1.0000 | ± 0.015 | 73 % |
| Q | ring of 5.2 a at the fine spacing, box of 16 a over 20 a | 1.0000 | 1.0000 | ± 0.0015 | 3 % |
| Q | spacing 0.5 a over 0.4 a | 0.9999 | 1.0000 | ± 0.01 | 1 % |
| Q | over 2 pi T a + 4 pi^2 c4/a | 1.0091 | 1.0000 | ± 0.015 | 61 % |
| Q | ring of 7.1 a at the fine spacing, box of 16 a over 20 a | 0.9999 | 1.0000 | ± 0.0015 | 7 % |
| Q | spacing 0.5 a over 0.4 a | 1.0010 | 1.0000 | ± 0.01 | 10 % |
| Q | over 2 pi T a + 4 pi^2 c4/a | 1.0060 | 1.0000 | ± 0.015 | 40 % |
| Q | ring of 8.9 a at the fine spacing, box of 16 a over 20 a | 0.9997 | 1.0000 | ± 0.0015 | 17 % |
| Q | spacing 0.5 a over 0.4 a | 1.0004 | 1.0000 | ± 0.01 | 4 % |
| Q | over 2 pi T a + 4 pi^2 c4/a | 1.0042 | 1.0000 | ± 0.015 | 28 % |
| Q | the cost per unit of radius rises towards 2 pi T | yes (0.76 0.87 0.93) |  |  |  |
| Q | surfaces inside every ring read 0, outside 1 | yes  |  |  |  |
| Q | exit1: every surface reads 1, is cut by the core, reads 0 | yes (11 of 11 surfaces, 170 readings) |  |  |  |
| Q | never two melted regions, none at the end | yes  |  |  |  |
| Q | 40 a/c later: energy in the box over that at the start | 1.6e-06 | 0.0000 | ± 0.02 | 0 % |
| Q | exit2: every surface reads 1, is cut by the core, reads 0 | yes (13 of 13 surfaces, 335 readings) |  |  |  |
| Q | never two melted regions, none at the end | yes  |  |  |  |
| Q | 40 a/c later: energy in the box over that at the start | 1.6e-05 | 0.0000 | ± 0.02 | 0 % |
| Q | exit3: every surface reads 1, is cut by the core, reads 0 | yes (12 of 12 surfaces, 110 readings) |  |  |  |
| Q | never two melted regions, none at the end | yes  |  |  |  |
| Q | 40 a/c later: energy in the box over that at the start | 2.1e-08 | 0.0000 | ± 0.02 | 0 % |

## 5. The exits

What each surface round the core read, once in each a/c, from the start to the end, outermost first; runs of one letter are written with their number.

**exit1**, half box 9 a, spacing 0.5 a, start at (2.2, 1, 0.6) a, 170 readings; surfaces that were not round the core at the start: 4.

- 1×159 C×10 0×1
- 1×159 C×10 0×1
- 1×158 C×10 0×2
- 1×157 C×11 0×2
- 1×155 C×12 0×3
- 1×150 C×17 0×3
- 1×143 C×23 0×4
- 1×130 C×34 0×6
- 1×110 C×52 0×8
- 1×79 C×80 0×11
- 1×31 C×121 0×18

**exit2**, half box 10 a, spacing 0.5 a, start at (2.1, 1.5, 0.6) a, 335 readings; surfaces that were not round the core at the start: 4.

- 1×325 C×9 0×1
- 1×325 C×9 0×1
- 1×324 C×10 0×1
- 1×323 C×10 0×2
- 1×320 C×13 0×2
- 1×316 C×16 0×3
- 1×308 C×23 0×4
- 1×295 C×35 0×5
- 1×275 C×53 0×7
- 1×246 C×78 0×11
- 1×206 C×111 0×18
- 1×149 C×158 0×28
- 1×72 C×218 0×45

**exit3**, half box 8 a, spacing 0.4 a, start at (1.9, 1.3, 0.4) a, 110 readings; surfaces that were not round the core at the start: 5.

- 1×100 C×9 0×1
- 1×99 C×10 0×1
- 1×99 C×10 0×1
- 1×98 C×10 0×2
- 1×97 C×11 0×2
- 1×95 C×13 0×2
- 1×92 C×15 0×3
- 1×87 C×19 0×4
- 1×79 C×27 0×4
- 1×66 C×38 0×6
- 1×48 C×55 0×7
- 1×22 C×78 0×10

## 6. What this does not show

- **A return, not a discovery.** The square of the curvature is declared (§ 2 of the plan). By the maintainers' reading for this cell it does not count as something still supplied; it stays recorded as declared, and the strength stays an anchor.
- **The comparison is with Maxwell's field in a grounded cube,** to which 1/d is the limit of a large box. In these boxes the interaction is less than half of 16πc₄/d.
- **The pairs drift** while the energy is read; what is read is the energy at rest at the distance that they have then.
- **The sign.** Opposite pairs read 0.9948 to 0.9975, equal pairs 1.0012 to 1.0024, all inside the bar of 0.012. In both signs the energy is thus a little above Maxwell's, as it would be in a field that has not come to rest fully after 64 a/c; charges that give way in each other's field (§ 7 of the plan) would put it below. No line tests this.
- **The letter C** says that a surface meets one compact core, not whether that core is a point or a ring narrower than about 4 a, and not whether it holds a charge.
- **The ladder** holds the faces and a tube of 0.8 a round the line. That surfaces inside a ring read 0 and outside 1 is forced by this and is no evidence on the charge. A split by another way than a ring is not read.
- **Lines that a clean run cannot miss** are named in § 6 of the [review of the plan](https://github.com/openwave-labs/openwave/pull/876#pullrequestreview-6580033625): the degrees of a ring, "none at the end", the lines for the start, and the power once the pairs are inside their bar.
- **Nothing here** is the charge, size or mass of the electron.

## 7. How to repeat it

```bash
cd openwave/xperiments/m5_liquid_crystal/research/scripts/m5_85
python3 record85.py run 1997471665 OUT     # 9 minutes here
python3 record85.py read OUT --json lines.json
```
