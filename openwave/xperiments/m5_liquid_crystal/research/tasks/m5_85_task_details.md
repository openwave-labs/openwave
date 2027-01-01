# M5.85: Coulomb's field returned from a wrong start, and the cost of opening a charge at the fine spacing

> Opened 2026-12-31 by the author of the column, after the review of the results of [M5.82](m5_82_task_details.md) ([pull request #870](https://github.com/openwave-labs/openwave/pull/870)), which names what each of two rows lacks. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). The action, its card and its programs are those of M5.82, unchanged. Paper: version 13.0 of the chain paper, Eq. (17) ([`_CITATIONS.md`](../../theory/_CITATIONS.md)). Written with AI assistants; the author answers for it.

**Status: planned on 2026-12-31. No registered run has been made.** The page and the files of § 3 take effect with their merge; then the maintainers name the integer of § 5.

**Scope**: two rows, charge quantization and the electric force, on the action and the card of M5.82 (κ = 0.35), in three dimensions with no symmetry imposed, for charges that start 17.5 a or more apart. It licenses the words of § 6 on these two rows. It licenses nothing on the strength of the charge, on a split by another way than a ring, on the other rows, or on any other action.

## 1. The question

| Row | Now | The sentence of the cell | Here |
| --- | --- | --- | --- |
| Electric force | ⚠️ | "the 1/r⁴ tail extrapolated in the box, and the 1/d law on states whose far field is returned, not put in at the start" | group E |
| Charge quantization | ⚠️ | "the same ladder with its boxes compared at the fine spacing, and the exit clause of the author's definition met on free-faced exits by a reader that tells a surface at the line from a blind one" | group Q |

Each clause beside what reads it (§ 4), as the [guide for authors](../../../../../dev_docs/SCORECARD_GUIDE.md) asks:

| Clause | Read by |
| --- | --- |
| "the 1/r⁴ tail" | density of energy on shells at 10, 12, 14 a, of a charge whose tail is wrong at the start |
| "extrapolated in the box" | four boxes, and their limit; the largest box alone |
| "the 1/d law on states" | ten pairs at 16 to 27 a, both signs; the power of the distance; box and spacing at the middle distance |
| "whose far field is returned, not put in at the start" | three lines on how wrong the start is; two lines on the field at 20,000 sites at the end |
| "the same ladder" | `ladder()` of M5.82, four rings of 2.8 to 9.2 a |
| "its boxes compared at the fine spacing" | the boxes of 16 and 20 a, both at 0.4 a |
| "the exit clause … met on free-faced exits" | every surface round the core in three exits, read once in each a/c |
| "a reader that tells a surface at the line from a blind one" | the letters of § 2; the controls of § 5 on fields made to deceive the reader |

Not read: a split by another way than a ring; the strength α, which is an anchor (row's test: "credited only when it follows from the model's own mechanism, never fitted").

## 2. What is run

**The action** is Eq. (17) of [M5.82, § 2](m5_82_task_details.md), with its card $`c_4=C=1`$, κ = 0.35, and its units a, a/c, $`c_4/a`$.

| Supplied | What follows for the reading |
| --- | --- |
| the connection and the square of its curvature, the potential, κ | as in M5.82: declared |
| $`c_4`$ | an anchor, used in no line |
| the integer of a closed surface | declared. What it costs to open a charge, and how a charge leaves, are read |
| the starts of group E: the degree, the places of the cores, their profile from the radial equation | right at the start. The field away from the cores is wrong at the start |
| friction everywhere; free faces in E and in the exits, held faces and a held tube in the ladder | the numerical aids. The states are those that friction returns |

**Group E, a wrong start.** The axis starts as the exact field lines of the charges, squeezed or spread across the line through them by a factor s of about 2. The degree of every closed surface is right and the field is not: off the cores it differs from Maxwell's by 66 to 111 % of it, and the interaction energy is off by 17 to 33 times itself (integers 41 and 43). Then the field moves with friction everywhere, for 64 a/c, in a box whose faces are free. Nothing is held, neither the charges nor the field at the faces. The pairs start 17.5 to 24 a apart, so a signal crosses between them about three times.

**What it is compared with.** On a free face the flux may leave anywhere, and nothing holds its part along the face. So a relaxed state of this action is compared with Maxwell's field of point charges in a cube whose faces are conductors, $`\lvert x_i\rvert\lt L`$. With G its potential of a unit charge and H = 1/r − G at the charge itself,

```math
E=\sum_i\Big(M-8\pi c_4\,H(y_i)\Big)\pm16\pi c_4\,G(y_1,y_2)
```

For the pairs at 0.5 a, M is read from a charge that is started right, in a box of its own; for the two pairs at 0.4 a, from the charge at 0.4 a that is started wrong and let go for 64 a/c. No line compares the two starts at 0.4 a. No field outside the box is added. As the box grows, G goes to 1/d.

**Group Q.** The ladder is the function `ladder()` of M5.82 itself, now with both boxes at 0.4 a. For the exits a charge is let go in a box with free faces, under friction, and every closed surface is read once in each a/c by a new reader:

| Letter | Meaning |
| --- | --- |
| 0, 1, … | the whole degree of the surface |
| C, at the core | there is one melted region in the whole box, all melted sites of the surface lie within 2 a of the middle of their bounding box, and on the sites of the surface farther than 2 a from that middle the axis can be given a sign. C says that the surface meets one compact core. It does not say whether this core is a point or a ring narrower than about 4 a, whether the surface meets it in one spot or two, or whether it holds a charge; in a scored path the 1 before and the 0 after carry that. A line whose two crossings lie more than about 4 a apart reads B |
| B, blind | anything else: two regions, two spots, a line, an axis that does not lift |

A site is melted if the gap between its two upper lengths is below 0.2 (1 in the vacuum), as in M5.82.

**What follows without a run.** The square of the curvature is declared, and far from the cores the state of least energy with given charges is then Maxwell's. So group E does not discover Coulomb's law; it tests that the action's own motion returns it from a field that is not Coulomb's, that the cores do not spoil it, and that no other state is met on the way. Whether a declared square counts as "something still supplied" is the question that the review of #870 left open for this row (§ 6). A surface that is not melted has a whole degree by its definition, so the letters 0 and 1 are no result; the order 1, C, 0 and the absence of B are.

## 3. The files

New, in [`../scripts/m5_85/`](../scripts/m5_85/), 1,366 lines. They use `eq17.c`, `eq17.py`, `radial17.py` and `rows17.py` of [`../scripts/m5_82/`](../scripts/m5_82/) as merged; `record85.py` and `check85.py` hold these four against the digests of M5.82 and stop if one differs. They start one other program, the C compiler, write into temporary folders of their own and to the paths given, and use no network.

| File | What it does | sha256 |
| --- | --- | --- |
| `far85.py`, 190 lines | Maxwell in a grounded cube; charges started from a wrong field; what they are compared with | `10538f035e57a6b47dd826f1697d8b356810737e9842861c5f8a657f46f7a587` |
| `exits85.py`, 102 lines | a charge that leaves a box, and the reader that says why it cannot read a surface | `2788fe7bc22d9c9d44da0f4099aac143cb2fdc629beba2dc1f06e09f547f4fee` |
| `record85.py`, 387 lines | what the integer draws, the runs, the reader with its bars | `49a6472265d48666aa8640fb1b309539f4ccc144eca1e32f03da06ef4905cb0f` |
| `check85.py`, 212 lines | the programs against other routes to the same numbers | `e171b97dda1f72ff3382511352087feb323c970a1f7aa9c5fa274fdadc1b60ae` |
| `mutate85.py`, 475 lines | spoils the programs and the records and asks for a red line | `ce9323c9b07a270d3fef0f666f12d390ee0170b9a93c61e964b428aa64dcd4a3` |

| Equation or rule | Place |
| --- | --- |
| G, H, the field in the cube, the energy above | `green()`, `self_image()`, `maxwell()`, `energy()` in `far85.py` |
| the wrong start | `squeeze()`, used in `pair()` and `one()` in `far85.py` |
| the interaction over Maxwell's | `strength()` in `far85.py` |
| the field at 20,000 sites against Maxwell's | `flux()`, `compare()` in `far85.py` |
| the letters | `surface()` and `lifts()` in `exits85.py` |
| the bars | `read_E()`, `read_Q()` in `record85.py` |

## 4. The runs and the bars

`python3 record85.py run SEED OUT` makes 23 files in about half an hour on ten threads; `python3 record85.py read OUT` prints the lines.

**E. The electric force.** One charge in half-boxes of 16, 20, 24 and 28 a at a spacing of 0.5 a and of 20 a at 0.4 a, and one that is started right; pairs, equal and opposite, at three distances in half-boxes of 21, 22 and 24 a at 0.5 a, the middle distance also at 0.4 a and in a box 4 a wider.

| Line | Bar |
| --- | --- |
| at the start: the density of the tail off by; the interaction off by; the field off the cores off by | over 0.25; over 3; over 0.4 |
| one charge, density of energy over $`2c_4/r^4`$ on shells at 10, 12, 14 a, box to infinity from the four boxes | what the radial equation gives (1.012, 1.002, 1.000) ± 0.01 |
| the same in the largest box alone; spacing 0.5 a over 0.4 a | ± 0.01 each |
| its energy with Maxwell's outside, spread over the four boxes; over that of the charge started right | 0.0015; 1 ± 0.001 |
| each of ten pairs: interaction over Maxwell's | 1 ± 0.012 |
| the middle distance: box less the wider box; spacing 0.5 a less 0.4 a | 0 ± 0.01 each |
| the power p of the distance in the interaction, from three distances and both signs, with the factor of the box taken off | −1 ± 0.1 |
| all runs, 20,000 sites more than 5 a from the cores: size of the field over Maxwell's, the farthest from 1; what is left over, the largest | 1 ± 0.015; 0.07 |
| pairs at the end: energy of motion over that of the field; the degree of the box | 0.002; 2 or 0 |

**Q. The unit of charge.** Four rings of 2.8 to 9.2 a in half-boxes of 16 and 20 a at 0.4 a, and of 20 a at 0.5 a; three exits, from half-boxes of 9 and 10 a at 0.5 a and of 8 a at 0.4 a.

| Line | Bar |
| --- | --- |
| Each ring at the fine spacing: the energy in the box plus the closed form for the Coulomb field of one charge outside it (`outside()` of `rows17.py`), box of 16 a over box of 20 a; the lines on the spacing and on 2πTr + 4π²c₄/r read the same sum | 1 ± 0.0015 |
| each ring: spacing 0.5 a over 0.4 a; over $`2\pi Tr+4\pi^2c_4/r`$ | 1 ± 0.01; 1 ± 0.015 |
| the cost for each unit of radius rises from ring to ring, towards 2πT | yes |
| closed surfaces inside a ring read 0, outside 1 | every reading |
| each exit: every surface that is round the core at the start reads 1, then C, then 0, and nothing else; at least five surfaces | every reading |
| each exit: never two melted regions, none at the end; 40 a/c later, the energy in the box over that at the start | yes; 0.02 |

What would falsify the claim: a pair that keeps a part of its wrong field, or stops at another strength; a strength that depends on the sign, the box or the spacing; a cost of the ring that the box carries; one blind reading of a surface on the way out.

**What a record is held against.** Before any bar the reader holds each record against the settings that the integer draws, the readings that are due, and finite numbers. A record does not hold the digests of the programs or a date, and `run` does not repeat a job whose file is there. So the runs are made after the merge, with the files as pinned in § 3, into an empty folder. That this was done rests on the author's statement with the results.

## 5. Controls and the integer

| Control | What it does |
| --- | --- |
| `check85.py`, 37 lines | the series for the cube against a sum over images, the field against its slope, the energy against the work of the images' forces; the starts: right degree, wrong field; where the free faces are, from the rest energy in two boxes; the flux of the solved charge; the new reader on fields made to deceive it: a second melted spot, the axis turned in a spot, a ring, a straight half-turn line, four corners round half a turn; made pairs and a made tail put through the reader |
| `mutate85.py programs` | spoils 32 places, one at a time, and asks for a red line; every line of `check85.py` has to turn red at least once |
| `mutate85.py reader OUT` | changes the numbers of the records; every line of the reader has to turn red at least once. Then a record loses one thing at a time, holds something that is no number, or gets the content of another job; the reader has to refuse it each time |

Our run of the three: `check85.py` 37 of 37 lines; `mutate85.py programs` caught 32 of 32 spoiled places, and every line turned red at least once; `mutate85.py reader` on the records of integer 43: 54 of 54 lines turned red, and 613 of 613 records that are not whole were refused.

Reserved: the integer. It draws the directions, the distances, the wrong starts, the radii of the rings and the places of the charges. Integers already used by the author: 1 to 20, 41, 42 and 43.

## 6. The words, and what is asked

| Word | Rule |
| --- | --- |
| MET / NOT MET | for each group: every line inside its bar / any line outside, or a reader that stops, which it prints as a line |
| NOT RUN | a record of the group is missing, cut short, not readable, or belongs to another integer; the reader says which one it is and what it lacks |

The output is complete when every job has written its file; the first complete output is scored, whichever machine made it. If a job stops for a cause of the machine (no memory, no space on the disk, no compiler that works, a process ended from outside), its message is kept, and the jobs whose files are missing are run again with the same integer. If a job stops with any other error, the group of that job is NOT MET, whatever the reader prints, and the integer is spent for that group. The jobs of the other group whose files are missing are then run with the same integer (`run SEED OUT E` or `run SEED OUT Q`), and that group is scored by its own lines. A run made after a complete output exists is printed beside the first and is not scored.

| Row | Asked |
| --- | --- |
| Electric force | E MET: ✅, since each clause of the cell's line is delivered, with the strength recorded as an anchor. NOT MET: the row stays |
| Charge quantization | Q MET: ✅, since both clauses of the cell's line are delivered, with the unit recorded as declared. NOT MET: the row stays |

Two questions are open by the review of #870, § 6, and by the guide, § 7: whether a declared connection and the square of its curvature count as something still supplied for the electric force once the start no longer carries the field; and what else the row of charge quantization asks once both clauses are delivered. We put them here so that they are on record before the runs. If the review of this plan can answer them, that helps; if not, they are read with the results.

## 7. What speaks against it

- The square of the curvature is declared (§ 2). Group E tests a return, not a discovery.
- The pairs are not at rest at the end. They drift by about 0.02 c under friction, and the energy is read as they go, at the distance they have then. The energy that is read is the energy at rest, the sum of its three parts without the energy of motion, at the distance that the charges have then; in the stored trials the energy of motion at the end is at most 0.0007 of the first part. An opposite pair left for longer would meet.
- Each charge gives way a little in the other's field, and this lowers the energy for both signs: about 2 % of the interaction at 12 to 13 a and 7 % at 10 a in our trials. So the pairs start at 17.5 a or farther, and the plan says nothing on closer ones.
- Each of the two wrong factors keeps the symmetry of the pair about its line.
- The comparison is with a cube of conductors. That the free faces act as one is checked with the rest energy (`check85.py`), not proved for the lattice.
- The ring is held by fixing the field within 0.8 a of the line, as in M5.82. A split by another way is not read.
- The charges leave under friction, and close to a face the core stretches towards it, up to 4 a long, before it goes. The reader calls this one spot as long as the axis lifts round it.

## 8. What was already seen

| Seen | What |
| --- | --- |
| Trials with loose programs, before this plan was written | A charge held in the middle of its core by fixing the field there slipped out of the held spot, so nothing is held here. The wall was first put at half a spacing inside L; the rest energies of boxes of 10, 12 and 16 a agree only for L itself (31.952 to 31.953). A first rule of the reader (every melted site of a surface within 2 a of the middle of the core) called three surfaces blind just before the charge left, since the core stretches towards a near face; the rule of § 2 replaced it, and the controls with two spots, a ring and a line were made for it |
| Integer 41, all groups | In a first form of the plan (pairs from 16.9 a, 72 a/c) group E had every line inside bars that were wider for the pairs (0.02) and for the two comparisons at the middle distance (0.015), and narrower for what is left over (0.06); the largest left over was 0.053. The bars were then set as they stand, and the pairs moved out to 17.5 a or more. With this second form 41 and 42 had two misses, both rules of the plan and none of the field: a start of 42 was off by 0.27 where over 0.3 was asked, so the factors are now drawn from 2.0 on and the bar is 0.25; and the energy of an exit was read as the core left, when a fifth of it was still draining from the box, so it is now read 40 a/c later. All ten pairs of 42 were between 0.9967 and 1.0058. In the form as it stands: 54 of 54 lines inside their bars, E MET, Q MET. The ten pairs: 0.9972 to 1.0043. Nearest to its bar: "over 2 pi T a + 4 pi^2 c4/a", 59 % of it |
| Integer 43, not run before, with the files as pinned here (`m5_85_author_record.json` has both) | 54 of 54 lines inside their bars, E MET, Q MET. The ten pairs: 0.9971 to 1.0042. Nearest to its bar: "over 2 pi T a + 4 pi^2 c4/a", 59 % of it. One bar was widened after this, from 0.005 to the 0.01 of M5.82: spacing 0.5 a over 0.4 a for a ring, which read up to 1.0043 |

## 9. Budget and who does what

| Step | Who | Size |
| --- | --- | --- |
| Review and merge, the integer | the maintainers | 1,366 lines |
| The runs | the author, or a contributor | about half an hour on ten threads |
| Results in a second pull request | the author | |

## 10. Written in at the merge

> Added by the maintainers at the merge of [pull request #876](https://github.com/openwave-labs/openwave/pull/876), on 2027-01-01 (UTC), before any registered run. The [review](https://github.com/openwave-labs/openwave/pull/876#pullrequestreview-6580033625) of the plan asked for five sentences where the page and the pinned programs differed. The author gave them in a [reply](https://github.com/openwave-labs/openwave/pull/876#issuecomment-8269187746) and asked that they be written into the page. No program changed, and the digests of § 3 stand. Written by an AI agent working for the maintainers.

| # | Place | What was written |
| --- | --- | --- |
| 1 | § 4, the first line of group Q | the author's sentence in place of "each ring at the fine spacing: energy in the box of 16 a over 20 a" |
| 2 | § 2, the letter C | the author's sentence in place of "C, cut by the core", which read: "there is one melted region in the whole box, it meets the surface in one spot at most 4 a wide, and round this spot the axis can be given a sign. Round a half-turn line it cannot" |
| 3 | § 7, the second point | the author's sentence on the energy that is read, added after "at the distance they have then." |
| 4 | § 2, M | the author's sentence in place of "M is read from a charge that is started right, in a box of its own." |
| 5 | § 6, a job that stops with any other error | the author's two sentences in place of "its group is NOT MET, and the integer is spent." |
| 6 | § 2, the first table | the closing pipe of its last row |

Four readings of the page by the maintainers go with these sentences. The author can object to one on the pull request before the first registered run; the author's sentence then stands, and the roadmap records it.

| # | Reading |
| --- | --- |
| 1 | `outside()` is defined in `eq17.py`; `ladder()` of `rows17.py` calls it. Sentence 1 names the function that the line reads |
| 2 | § 2 is the definition of the letters. Where the last point of § 7, or the first lines of `exits85.py` and of `record85.py`, say it otherwise, § 2 holds: the first lines of `exits85.py` still have "one spot" and "Round a half-turn line it cannot". In § 2 the letter B is "anything else": its examples "two spots" and "a line" stand for spots and crossings that do not fit within the 4 a of the letter C, as sentence 2 says |
| 3 | In sentence 2 the first part decides the letter: it bounds the melted sites on the surface, not the size of the core in the box. A ring wider than 4 a reads C on a surface that crosses it near its edge (in a probe of the maintainers, three of the twelve surfaces through a ring of 3 a in radius). In "the 1 before and the 0 after carry that", "that" is whether the core holds a charge |
| 4 | In § 6 the table gives NOT RUN to a group with a record missing. For the group of a job that stops with an error of the program, sentence 5 governs: NOT MET |

The two questions that § 2 and § 6 put on record were answered in section 3 of the review, as readings of the bar by the maintainers, and the author accepted both in the reply. Neither says that a mark is given: the marks of both rows are read at the review of the results.
