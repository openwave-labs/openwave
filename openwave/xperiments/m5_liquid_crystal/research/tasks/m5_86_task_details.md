# M5.86: Half-turn lines from disorder, against a polar control

> Opened 2027-01-01 by the author of the column, after the review of the results of [M5.82](m5_82_task_details.md) ([pull request #870](https://github.com/openwave-labs/openwave/pull/870)), which names what can move the row of spin-½ to partial. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). The action, its card and its programs are those of M5.82, unchanged. Paper: version 13.0 of the chain paper, Eq. (17) ([`_CITATIONS.md`](../../theory/_CITATIONS.md)). Written with AI assistants; the author answers for it.

**Status: planned on 2027-01-01. No registered run has been made.** The page and the files of § 3 take effect with their merge; then the maintainers name the integer of § 5.

**Scope**: the partial clause of one row, spin-½ statistics, on the action and the card of M5.82 in three dimensions. It licenses the words of § 6 on half-turn lines. It licenses nothing on a sign of −1 under a turn or an exchange, on a charge, or on a magnetic moment.

## 1. The question

| Row | Now | The sentence of the cell |
| --- | --- | --- |
| Spin-½ statistics | 🚧 | "half lines selected by the dynamics against a polar control (partial)" |

The action is cooled from disorder. Do half-turn lines form by themselves, is what is left at the end the action's own line, and does a field whose sign counts have none?

Each clause beside what reads it (§ 4), as the [guide for authors](../../../../../dev_docs/SCORECARD_GUIDE.md) asks:

| Clause | Read by |
| --- | --- |
| "half lines" | faces round which the axis comes back with the other sign; the weight of the lines against the radial equation |
| "selected by the dynamics" | the length of line once eleven runs from disorder are ordered; three of them start with an axis that has a sign everywhere |
| "against a polar control" | three runs of a vector field on the same kind of connection, with the same stiffness and the same mass |

Not read: the row's test itself, a sign of −1 under a turn or an exchange.

## 2. What is run

**The action** is Eq. (17) of [M5.82, § 2](m5_82_task_details.md) with its card κ = 0.35 and its units. In M5.82 every half-turn line was put in, as a ring. Here none is.

| Start | What it is |
| --- | --- |
| without a sign | six smooth random numbers for Q on every site, averaged over 1 a, mean square that of the vacuum |
| signed | the axis is a smooth random vector, so at the start it can be given a sign everywhere; the length is small where the vector is |
| the connection | none at the start |

Then friction everywhere, free faces, nothing held.

**The polar control** is a vector field f, whose sign counts, with a connection of its own:

```math
E=\sum_{i\lt j}2c_4\lvert F_{ij}\rvert^2+2\kappa\sum_i\lvert D_if\rvert^2+\tfrac16(f^2-1)^2
```

For $`Q=ff^T-\tfrac13`$ with |f| = 1 the first two terms are those of the action, and the third gives the length of f the mass that the length of Q has there. `check86.py` puts one smooth state into both programs and compares. The control starts from a smooth random vector on every site, averaged over 1 a, mean square one, with its length left as it comes (the signed start of the action cuts it at its root mean square and squares it). It is cooled with the same friction, in a periodic box of the same size.

**The reader.** A face of the grid is pierced by a half-turn line if the axis, carried round it with the connection, comes back with the other sign. Turning the frame of any site changes nothing in this. A line round which the axis makes a whole turn is read an even number of times in each layer, so it cannot pass for one half-turn line. A line of direction t meets $`\lvert t_d\rvert/h`$ faces of normal d on each unit of its length, so its length is the sum of $`h\lvert t_d\rvert`$ over its faces, with t from the faces within 2.5 a. Faces closer than 1.5 cells belong to one line; its width is the longest side of the box round it. Only lines at least 4 a wide are counted: the core of a charge is a spot of 1 to 2 a, and a ring narrower than 4 a is not counted either. Lines are read in the action two cells inside the faces, in the control in the whole box, and not before 8 a/c. In the control, faces are joined by their coordinates as they are, without the distance across the faces of the periodic box. A line that crosses such a face is cut there, and a piece narrower than 4 a is not counted.

**The weight** is the number that the record stores: the energy at rest of the whole box (the three parts of the action), times the share of all energy, motion included, that lies on the sites two cells inside the faces, over the length of the lines counted there. At 0.5 a these sites span 53 layers and the faces 52. Nothing is taken off for waves or for narrower pieces.

**Melted** is a site of the action where the two upper lengths of Q differ by less than 0.2 (1 in the vacuum), and a site of the control where f is shorter than 0.45. The share is that of the whole box.

**What follows without a run.** An axis without a sign has room for half-turn lines, and a field with a sign has not: that is a property of the declared fields. That a random start leads to lines at all, that they form out of a start which has a sign everywhere, that they last while everything else decays, and how much a line that is left weighs are results of the motion.

## 3. The files

New, in [`../scripts/m5_86/`](../scripts/m5_86/), 1,049 lines. They use `eq17.c`, `eq17.py`, `radial17.py` and, in the checks, `rows17.py` of [`../scripts/m5_82/`](../scripts/m5_82/) as merged; `record86.py` and `check86.py` hold the first three against the digests of M5.82 and stop if one differs. They start one other program, the C compiler, write into temporary folders of their own and to the paths given, and use no network.

| File | What it does | sha256 |
| --- | --- | --- |
| `quench86.py`, 116 lines | the action cooled from disorder, the reader of half-turn lines | `d5672ffd8ae1e7e4db5e3f21115801373d55778b346648880a51492ea5778212` |
| `polar86.py`, 85 lines | the control: a vector field with a connection of its own, cooled in the same way | `0c8d71adf303a3310aa1a06c034fc65366de7896882cfe10aaed4e876cbc81da` |
| `record86.py`, 235 lines | what the integer draws, the runs, the reader with its bars | `78a601b0d01a7002a778adbb2acdc54c2eb174136c14635a38815aba307e8db4` |
| `check86.py`, 220 lines | the programs against other routes to the same numbers | `86de229636391731208a30e70d81ce626fde1dbc00ba4f8c4dcd657d282cec7f` |
| `mutate86.py`, 393 lines | spoils the programs and the records and asks for a red line | `f1b91fd8acab469633aaafdc61c4c3f274c405c977b11866fe36578537a5dd2e` |

| Equation or rule | Place |
| --- | --- |
| the two starts | `disorder()` in `quench86.py` |
| a pierced face | `carry()`, `pierced()` in `quench86.py` |
| the length of the lines | `faces()`, `lengths()` in `quench86.py` |
| the energy of the control and its forces | `forces()` in `polar86.py` |
| the bars | `read_all()` in `record86.py` |

## 4. The runs and the bars

`python3 record86.py run SEED OUT` makes 15 files in about ten minutes on two cores: six runs of 48 a/c without a sign, three of 36 a/c with a signed start, two of 24 a/c at a spacing of 0.4 a, and three of the control for 24 a/c. Half-boxes of 14 a at 0.5 a, of 12 a at 0.4 a.

| Line | Bar |
| --- | --- |
| length of half-turn line, mean over the runs: six and the two finer ones after 24 a/c, three with a signed start after 28 a/c | over 15 a |
| melted sites by then, the largest share | under 3 % |
| control: length of the lines that are counted, in every run and every reading from 16 a/c on (one each 4 a/c); melted sites at 16 a/c | none; under 3 % |
| the energy of the whole box, with that of motion, from one reading to the next (4 a/c) in every run, the control included | does not rise by more than 10⁻⁶ of itself |
| of the 18 readings of the six runs at 40, 44 and 48 a/c, those with over 10 a of line | at least four |
| the weight (§ 2) in these readings, over the tension of the radial equation, 1.405: the median; the lightest | 1.04 ± 0.04; 1.00 ± 0.05 |

What would falsify the claim is: a mean length of 15 a or less in one of the three groups; 10 a of line or less at its time (24, 24 and 28 a/c) in more than two of the six runs, in one of the two finer runs, or in more than one of the three signed runs; a median or a lightest weight outside its bar; a counted line in the control from 16 a/c on. One empty run alone is no falsifier. The condition on single runs is new and part of MET. It is read from the lengths in the records. If it fails, the word is NOT MET, also where the reader prints MET.

**What a record is held against.** Before any bar the reader holds each record against the settings that the integer draws, the readings that are due, and finite numbers. A record does not hold the digests of the programs or a date, and `run` does not repeat a job whose file is there. So the runs are made after the merge, with the files as pinned in § 3, into an empty folder. That this was done rests on the author's statement with the results.

## 5. Controls and the integer

| Control | What it does |
| --- | --- |
| `check86.py`, 23 lines | the reader on a straight half-turn line, on the same with all frames turned at random, on a line of a whole turn, two rings, a made line across the grid, a charge, one axis everywhere; force of the control against its energy, and its energy with all frames turned; one smooth state in both programs; the mass of the length; the starts |
| `mutate86.py programs` | spoils 24 places, one at a time, and asks for a red line; every line of `check86.py` has to turn red at least once |
| `mutate86.py reader OUT` | changes the numbers of the records; every line of the reader has to turn red at least once. Then a record loses one thing at a time, holds something that is no number, or gets the content of another job; the reader has to refuse it each time |

Our run of the three: `check86.py` 23 of 23 lines; `mutate86.py programs` caught 24 of 24 spoiled places, and every line turned red at least once; `mutate86.py reader` on the records of integer 44: 12 of 12 lines turned red, and 280 of 280 records that are not whole were refused.

Reserved: the integer. It draws all disorder. Integers already used by the author: 1 to 20, 41, 43 and 44.

## 6. The words, and what is asked

| Word | Rule |
| --- | --- |
| MET / NOT MET | every line inside its bar / any line outside, or a reader that stops, which it prints as a line |
| NOT RUN | a record is missing, cut short, not readable, or belongs to another integer; the reader says which one it is and what it lacks |

The output is complete when every job has written its file; the first complete output is scored, whichever machine made it. If a job stops for a cause of the machine (no memory, no space on the disk, no compiler that works, a process ended from outside), its message is kept, and the jobs whose files are missing are run again with the same integer. If a job stops with any other error, the word is NOT MET, also where the reader prints NOT RUN because of the record that is missing, and the integer is spent. A run whose numbers stop being finite is an outcome: the word is NOT MET and the integer is spent, also where the reader prints NOT RUN because of that record. A run made after a complete output exists is printed beside the first and is not scored.

**Asked:** MET: ⚠️ for spin-½ statistics, the partial clause. NOT MET: the row stays.

Two points are for the review: whether this vector field is the polar control that the sentence means, and whether cooling from disorder counts as the dynamics selecting. If the review of this plan can answer them, that helps; if not, they are read with the results.

## 7. What speaks against it

- An axis without a sign is declared, and with it the room for half-turn lines (§ 2). That a cooled field with a sign has none is decided by its kind: the control tests the reader and the cooling, not a law.
- The disorder is smooth over 1 a. Rougher disorder falls to Q = 0 instead, which is a resting state of this potential, and stays there. In an earlier trial, disorder of a third of the size without smoothing did so.
- In a finite box with free faces lines shorten and leave, and a run may end empty: in earlier trials three of eight had less than 15 a of line left at 48 a/c.
- No line here ends in a charge or belongs to one, and nothing is said on a spin.
- The control has a periodic box, the action free faces.
- The weight is that of all field in the box beside the line. For some a/c after two lines have met and joined the box holds the waves from that, and a reading can be 20 to 60 % too heavy; hence the median. Even a quiet line comes out 3 to 5 % heavy, with its bends and its ends at the faces. Its profile is not read.

## 8. What was already seen

| Seen | What |
| --- | --- |
| Trials with loose programs, before this plan was written | Small rough disorder fell to Q = 0 and stayed there. Smooth disorder left half-turn lines in every run. The control was then written |
| Integer 41 | A first form of the plan was read as a miss, for four rules of its own: it asked for one straight line through the box at the end, which two of eight runs had; it read the signed start at 16 a/c, when half of its sites were still melted; it counted every pierced face, so the cores of the charges in the control were counted; and it left the energy of motion out of the energy that has to fall. The reader now measures connected lines, and the bars are as they stand. The same disorder with the files as pinned here: MET, 12 of 12 lines. Line in the six runs after 24 a/c: 55 43 65 58 52 55 a; after 28 a/c from a signed start: 42 13 44 a; in the control: none from 16 a/c on. The lines weigh 1.049 of the tension in the median, 1.035 in the lightest reading |
| Integer 43 | Read as a miss at first: the weight was asked of each line that was left at 48 a/c, and one was 22 % heavy, since two lines had joined 6 a/c before. The rule is now the median of all readings from 40 a/c on. The same records with the files as pinned here: MET, 12 of 12 lines. Line in the six runs after 24 a/c: 62 60 76 44 22 62 a; after 28 a/c from a signed start: 40 25 64 a; in the control: none from 16 a/c on. The lines weigh 1.052 of the tension in the median, 0.995 in the lightest reading |
| Integer 44, not run before, with the files as pinned here (`m5_86_author_record.json` has all three) | MET, 12 of 12 lines. Line in the six runs after 24 a/c: 43 72 55 7 36 11 a; after 28 a/c from a signed start: 19 21 53 a; in the control: none from 16 a/c on. The lines weigh 1.065 of the tension in the median, 1.011 in the lightest reading |

## 9. Budget and who does what

| Step | Who | Size |
| --- | --- | --- |
| Review and merge, the integer | the maintainers | 1,049 lines |
| The runs | the author, or a contributor | about ten minutes on two cores |
| Results in a second pull request | the author | |

## 10. Written in at the merge

> Added by the maintainers at the merge of [pull request #879](https://github.com/openwave-labs/openwave/pull/879), on 2027-01-01 (UTC), before any registered run. The [review](https://github.com/openwave-labs/openwave/pull/879#pullrequestreview-6585135444) of the plan asked for four sentences where the page and the pinned programs differed, and put one question on the three runs with a signed start. The author gave the sentences and the answer in a [reply](https://github.com/openwave-labs/openwave/pull/879#issuecomment-8288586329) and asked that the sentences be written into the page. No program changed, and the digests of § 3 stand. Written by an AI agent working for the maintainers.

| # | Place | What was written |
| --- | --- | --- |
| 1 | § 2, the weight | the author's two sentences in place of "**The weight** is the energy at rest (the three parts of the action, without motion) of all field two cells inside the faces, over the length of the lines that are counted there, in one reading." |
| 2 | § 2, the reader | the author's two sentences on the lines of the control, added after "and not before 8 a/c." |
| 3 | § 6, a run whose numbers stop being finite | the author's sentence, added after "and the integer is spent." |
| 4 | § 4, what would falsify the claim | the author's two sentences in place of "What would falsify the claim: a run of the action without lines once it is ordered; a line left with another weight than the action's own; a half-turn line in the control once it is cooled.", and after them the three sentences of the reply on the condition on single runs |

What the reply says that the results will print or show, in the author's words. None of it is a bar.

| On | The author's words |
| --- | --- |
| the weight | "The results will print both numbers; the bar reads the stored one." The second number is the weight "with the energy at rest summed site by site instead" |
| the lines of the control | "The results will print this second reading, too." The second reading is the one "with the distance across the faces" |
| the weights | "The results will also print the weights run by run." |
| the three runs with a signed start | "For each of the three the results will print the length, the melted share and the energy inside at every reading from 8 to 36 a/c." |
| the starts of those three runs | "The results will show the three starts of the registered integer on grids two and four times as fine. The random vector is smooth over 1 a, so cubic splines carry it there. A line would keep its length on a finer grid. A spot where the vector is short shrinks with the spacing." |

The reply also reports what the author saw on the integers 43 and 44, which were already used, "by a separate program that imports the pinned files. It is not scored, and it will come with the results." The three trials of § 8 pass the condition on single runs of § 4: the stored record shows one run at 10 a or less, one of the six with the integer 44.

Six readings of the page by the maintainers go with these sentences. The author can object to one on the pull request before the first registered run, with a sentence on how that place is read. The page is the author's, so that sentence then holds for the place. The maintainers set it beside the programs, as they did the four, and say on the pull request what they find; the roadmap records it.

| # | Reading |
| --- | --- |
| 1 | In the sentence on the weight, "the number that the record stores" is the energy: each reading of a record of the action holds the energy of the field inside (its fifth number) and the length of the counted lines (its third). The weight is that energy over that length; `read_all()` of `record86.py` forms it and puts it over the tension of the radial equation. § 2 is the definition of the weight: where the last point of § 7 has "all field in the box", § 2 holds |
| 2 | In § 4 the list of falsifiers decides, in each of its three groups: 10 a of line or less in one of the two finer runs at 24 a/c is a falsifier. "One empty run alone is no falsifier" holds for the six runs and for the three with a signed start, and not for the two finer runs. The case that tells the two apart: finer runs with 0 a and 31 a. Their mean passes its line, the reader prints MET, and by this reading the word is NOT MET |
| 3 | In § 6 the table of the words gives MET where every line is inside its bar. Where the condition on single runs of § 4 fails, § 4 governs: NOT MET. The table gives NOT RUN to a record that is not readable; for the record of a run whose numbers stopped being finite, the sentence written into § 6 governs: NOT MET. In § 8, "MET, 12 of 12 lines" is the word of the reader |
| 4 | The condition on single runs is read from the files of the jobs, which hold the lengths as computed, so the results are read with those files. The review did not ask for them; this reading does. The reader prints the lengths rounded to whole a: a run with 10.4 a prints as "10" and holds over 10 a |
| 5 | At the spacing 0.4 a, "at least 4 a wide" is ten cells. `lengths()` multiplies the coordinates by the spacing and compares the longest side of a piece with 4.0. For 4 of the 92 places that a side exactly ten cells long can take along an axis, that side reads just under 4.0, and a piece none of whose sides reads 4.0 or more is not counted. For such a piece the length is read as the program stores it. At 0.5 a there is no such place |
| 6 | The word follows the rule of § 2, also where the second reading of the control, which the results print beside it, counts a line that the first does not: § 4 names "a counted line", § 2 says what is counted, and the reply has the second reading printed beside it |

The two questions that § 6 put on record were answered in section 3 of the review, as readings of the maintainers for the M5 cell on this action, and the author accepted both in the reply. By the first, this vector field is a polar control in the sense of the sentence, as a run made for comparison. By the second, the clause "selected by the dynamics" is read on runs whose start is built without a half-turn line, which in this plan are the three with a signed start. Neither says that a mark is given: the mark of the row is read at the review of the results.
