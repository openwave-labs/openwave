# M5.87: Which sign of a full turn does the sum choose? Free signs for the steps of a charge

> Opened 2027-01-02 by the author of the column, for the `validated` clause of the spin-½ row as the review of [M5.86](m5_86_task_details.md) left it, and on the maintainers' reading of 2026-12-30 (change-log of the [roadmap](../m5_roadmap.md)): a sum over all histories of the model's own axis or field is read as the model's own process where a plan declares it and is merged before any registered run. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Paper: the chain paper, from version 14.1 on, paragraphs "One sign for the closed line and for the full turn" and "Why it takes three families" ([`_CITATIONS.md`](../../theory/_CITATIONS.md)). Written with AI assistants; the author answers for it.

**Status: planned on 2027-01-02. No registered run has been made.** The page and the files of § 4 take effect with their merge; then the maintainers name the integer of § 6.

**Scope**: a declared sum over histories on cells. Each step of a charge has two signs, because its body can be carried along in two ways that the tensor field does not tell apart. Both are summed. It asks which sign a turn by 2π has in the states that come out. It licenses the words of § 7 on one row. It licenses nothing on a mass, a charge, a moment, on why there are three families, or on real time.

## 1. The question

| Row | Regime | Now | What moves it, in [`MODELS.md`](../../../../../MODELS.md) |
| --- | --- | --- | --- |
| Spin-½ statistics (720° double cover) | static | ⚠️ | "a sign of −1 under a 2π rotation or an exchange, read on a state that the process selects, where the declared field does not fix it for every state (validated)" |

Each part of this sentence beside what reads it (§ 5), as the [guide for authors](../../../../../dev_docs/SCORECARD_GUIDE.md) asks:

| Part | Read by |
| --- | --- |
| "a sign of −1 under a 2π rotation" | S: R = exp(2πi S₃) on the lowest waves of each state, and the sign of a way round one face, whose direction makes one full turn |
| "read on a state that the process selects" | S: the states are those to which the sum comes from two starts that do not have the sign: signs at random, and signs with +1 round every face |
| "where the declared field does not fix it for every state" | both signs of every step are in the sum and count alike. T and P are the same sum with fewer waves, and with closed lines that count +1: there the states have no such sign |
| "or an exchange" | not read. That a closed line counts −1, which is the sign of an exchange, is supplied (§ 3) |

One point is not decided by the texts: whether a sum can answer a `static` row. What is read here are states of the sum and their lowest waves at rest; no motion is followed.

## 2. What is summed

**Where the signs come from.** A charge of the field carries the three axes of its body. From one cell to the next they are carried along by a turn of space. To each turn belong two elements of the double cover, u and −u. The tensor is even in its axes, so no state of the field says which of the two is meant, and a sum over histories has both. The field is taken at rest here, all turns are 1, and what is left is a sign on each link.

| | |
| --- | --- |
| **Signs** | $`s_m(x)=\pm1`$ on each link of a periodic box of L⁴ cells. Both count alike: no price, no preferred face. The sign of the whole box in each direction is summed as well |
| **Lines** | a line of charge is a wave $`\psi(x)`$ with one number for each cell. It goes one cell forth with $`s/2`$ and back with $`-s/2`$. A closed line counts −1, so the sum over all lines is the determinant of these steps, $`D_{x,x+m}=\tfrac12s_m(x)=-D_{x+m,x}`$ |
| **Kinds of charge** | W waves share the signs, since their lines run through the same field: the weight of a set of signs is $`(\det D)^W`$. Ordered signs make four Dirac waves of each, so a family of sixteen is two of them: W = 6 for three families, 4 for two |
| **Closed lines that count +1** (group P) | $`K=m^2+8-\sum_m(s\ \text{forth and back})`$, weight $`(\det K)^{-W}`$, m² = 0.01 |
| **Steps** | one sign changed at a time, with the exact change of the determinant (Metropolis; heat bath in group P); then the sign of the box |

There is no spinor, no matrix of Pauli or Dirac, and no turn in the programs that make the states.

**The reading.** Round one face the direction of the way makes one full turn, and the product of the four signs is what the wave gets. That is the first number. The second is read on the lowest waves of $`H=-iD`$ in a state. A small twist of the steps in direction m changes H by $`V_m`$. Between the sixteen lowest waves $`V_m`$ is a matrix, divided by its own size $`G_m`$. If these waves belong to a body with half a turn, the four obey $`G_mG_n+G_nG_m=2\delta_{mn}`$. The sixteen matrices that commute best with them turn the four copies of the wave among themselves and are averaged over. Then $`S_3=-\tfrac i4[G_1,G_2]`$ and so on are the turns of the spin alone, $`R=e^{2\pi iS_3}`$ is a full turn, and the number is the mean of its diagonal: −1 for half a turn, +1 for none. Nothing is fitted. In signs without order the sentences do not hold and the number lies anywhere.

## 3. What is put in, and what follows without a run

| Put in | What follows for the reading |
| --- | --- |
| a closed line counts −1 | this is the sign of an exchange. Group P has +1 in its place |
| the number of families, three in S and two in T | the model does not say why nature has three |
| one number for each cell, steps to the nearest cells, a grid of cubes | four copies of each wave, and the number 2.43 below |
| the field at rest | no light, no mass, no turn of the axes |

Not put in: which sign a step has, a price for one sign or for a face, a spin.

**Without a run.** Order among the signs gives up three of the four signs of each cell and costs 3 ln 2. The waves pay for it. In perfect order their sum is known, in random signs only the ways count that go back over their own links, as on a tree, and both weigh the same at

```math
N_c=\frac{3\ln2}{z_4-\ln(7^7/8^6)}=2.43,\qquad z_4=\Big\langle\ln\Big(8-2\sum_m\cos k_m\Big)\Big\rangle=1.99971
```

families of sixteen. So a calculation says that three order and two do not, before any run; the signs in perfect order have half a turn exactly. What no formula says is where the sum goes from a start without the sign, and whether the states that it makes, with one face in eight against the order, still have waves with half a turn.

## 4. The files

All in [`../scripts/m5_87/`](../scripts/m5_87/), 781 lines. They start one other program, the C compiler, write into temporary folders of their own and to the paths given, and use no network.

| File | What it does | sha256 |
| --- | --- | --- |
| `signs87.c`, 84 lines | the sum over the signs, one link at a time, with the exact change of the determinant, for both kinds of waves | `22bb05036fe3effca61bd9fad394e42aa400605a25cb6fcd9dc4c1f1dddc6c01` |
| `signs87.py`, 216 lines | boxes, starts, the runs, and the reading of a full turn on the lowest waves | `a979862bd4cc7953ecde9f021b9f6126e5fda298bef7b3b7c7ac888d7997a8ac` |
| `record87.py`, 172 lines | what the integer draws, the runs, the reader with its bars | `d8c83a1a0a95e0627ffc22204ee8f9054f282aa3ea852b12fa19644158e24978` |
| `check87.py`, 126 lines | the programs against other routes to the same numbers | `6a8b94a69c8ce4943ff6d902c0f74bd8a810eeee0a264f4fbc9c68cb3f72a676` |
| `mutate87.py`, 183 lines | spoils the programs and the records and asks for a red line | `f9b25f69176141c96a192115c1aed68f1422b7ba972baaa1029ab055b32e5c0e` |

| Equation | Place |
| --- | --- |
| the steps of a wave | `D()`, `T()`, `K()` in `signs87.py` (T joins even and odd cells, det D = (det T)²) |
| the weight of one change | `sweep_minus()`, `sweep_plus()` in `signs87.c` |
| the sign of the box | the loop over `wall()` in `histories()` |
| the starts | `start()`: `random`; `none` (+1 round every face); `half` (−1 round every face) |
| the reading | `turn()` in `signs87.py` |

## 5. The runs and the bars

`python3 record87.py run SEED OUT` makes 66 runs in about a quarter of an hour on one thread; `python3 record87.py read OUT` prints the lines. "Cells" are those of an edge. Four states of each run are kept and read, ten sweeps apart up to the last one (four in P on 6 cells).

| Group | Waves | Starts | Runs |
| --- | --- | --- | --- |
| **S**, three families | 6, a closed line counts −1 | random; none | 8 each on 4 cells (300 sweeps), 4 each on 6 cells (120) |
| **T**, two families | 4, a closed line counts −1 | random; half | 8 each on 4 cells (300), 4 each on 6 cells (120) |
| **P**, closed lines count +1 | 6 | random; none | 8 each on 4 cells (100), 1 each on 6 cells (24) |

| Line | S | T | P |
| --- | --- | --- | --- |
| mean sign round a face, last third of each run, every run | −0.80 to −0.68 | −0.35 to −0.15 | −0.05 to 0.05 |
| the same from both starts, mean over the runs, on 4 and on 6 cells | within 0.02 | within 0.02 | within 0.02 |
| no start had the sign: mean sign round a face at the start | above −0.1 | | |
| full turn, every state on 6 cells | below −0.99 | above −0.6 | above −0.6 |
| S², every state on 6 cells | 0.745 to 0.755 | | |
| full turn on 4 cells: share of the states below −0.9 | at least three quarters | at most a tenth | at most a tenth |
| logarithm of the determinant, kept step by step over a sweep and made anew | 10⁻⁶ | 10⁻⁶ | 10⁻⁶ |

On 4 cells two levels of a state can cross, and then the sixteen lowest waves are not those of one body; hence three quarters there, and every state on 6 cells.

**What would falsify the claim.** Any line outside its bar makes its group NOT MET. The last line tests the program. With any other outside, it is false for S that the sum comes to the sign −1 from starts without it; for T and P, that it does so only with three families and with closed lines that count −1.

**What a record is held against.** Before any bar the reader holds each record against the settings that the integer draws, the number of sweeps and states, and finite values, and compares the last state with the last mean and all states with their digest. A record does not hold the digests of the programs or a date, and `run` does not repeat a run whose file is there. So the runs are made after the merge, with the files as pinned in § 4, into an empty folder. That this was done rests on the author's statement with the results.

## 6. Controls and the integer

| Control | What it does |
| --- | --- |
| `check87.py`, 15 lines | the mean of (det T)² over all signs of 2⁴ cells against the 272 dimer coverings of the four-dimensional cube; the steps against direct sums, with one and with two waves; the determinant kept over a sweep against the determinant; det D = (det T)²; the reading on signs in perfect order and on signs without a half turn; that the sign of the wave in a cell is free; the count of § 3 |
| `mutate87.py programs` | spoils 17 places, one at a time, and asks for a red line; every line of `check87.py` has to turn red at least once |
| `mutate87.py reader OUT` | changes the numbers of the records; every line of the reader has to turn red at least once. Then a record loses one thing at a time, holds something that is no number, or gets the content of another run; the reader has to refuse it each time |

Our run of the three: `check87.py` with no line outside; `mutate87.py programs` noticed 17 of 17 spoiled places, and every line turned red at least once; `mutate87.py reader` on the records of integer 2: 20 of 20 lines turned red, and 168 of 168 records that are not whole were refused.

Reserved: the integer. It draws the signs at the start and every step. Integers already used by the author: 1 and 2.

## 7. The words, and what is asked

| Word | Rule |
| --- | --- |
| MET / NOT MET | for each group: every line inside its bar / any line outside, or a reader that stops, which it prints as a line |
| NOT RUN | a record of the group is missing, cut short, not readable, or belongs to another integer; the reader says which one it is and what it lacks |

The output is complete when every run has written its file; the first complete output is scored, whichever machine made it. If a run stops for a cause of the machine (no memory, no space on the disk, no compiler that works, a process ended from outside), its message is kept, and the runs whose files are missing are made again with the same integer. If a run stops with any other error, its group is NOT MET, also where the reader prints NOT RUN because of the record that is missing, and the integer is spent for this group. A run made after a complete output exists is printed beside the first and is not scored.

| Outcome | Asked, if the row can be answered so (§ 1) |
| --- | --- |
| S, T and P MET | ✅ on the row's own sentence: the sign −1 of a turn by 2π, read on states that the sum selects from starts without it, while both signs are in the sum. The sign of a closed line and the number of families stand in the cell as supplied; ⚠️ stays if one of them, or a sum for a `static` row, caps the row |
| S MET, T or P NOT MET | the row stays; written down in it |
| S NOT MET | the row stays; written down in it as what this sum gives |

## 8. What speaks against it

- The −1 of a closed line is put in. For a charge that is smooth inside, a closed line and a full turn have one sign in common (paper, "One sign for the closed line and for the full turn"). So the outcome is not independent of what is put in. What the runs add is that a sum which has both signs for every step goes to this one by itself, and only if the waves are enough to pay for the order.
- The tensor field is at rest and is not in the programs. Nor is the body of the charge: a step knows of it by its sign only.
- Three families are put in. With two the sum has no such state.
- The grid makes four copies of each wave, and the spin is read after they are taken off.
- The boxes are small, 4 and 6 cells. The limit of large boxes is not taken; a larger box takes longer to order (§ 9).
- It is a sum over histories in imaginary time, and the row is `static`.

## 9. What was already seen

| Seen | What |
| --- | --- |
| First tries on 4 and 6 cells, seeds 1 and 1000 to 1007, before the bars were written | three families come to −0.73 to −0.75 for a face from both starts; every state on 6 cells has −1.0000 for a full turn and S² = 0.7500; on 4 cells one state of 64 had −0.52 (two levels crossing), hence three quarters there. Two families stay at −0.25 and −0.22. Closed lines that count +1 leave a face at 0.02 |
| Integers 1 and 2 with earlier files, two passes | Group P had Metropolis steps at first: nearly every sign changed in each sweep, four changes leave a face as it was, and from signs without a half turn a face kept 0.05 to 0.10. It has a heat bath now. Group S had one more run, on 8 cells, 80 sweeps from signs at random, and with it S was NOT MET: the face goes to −0.72 and still falls when the run ends, since a larger box takes longer to order; of its four states the one at sweep 50 has no spin yet (0.36 for a full turn), the next has −0.986, the last two −1.0000 and −0.9983. This run is left out, as it takes half an hour. No bar was changed |
| Integer 1 again, all groups, with the files as pinned here | 20 of 20 lines, S MET, T MET, P MET. Three families: −0.751 to −0.729 for a face; full turn −1.0000 to −1.0000 and S² 0.7500 to 0.7500 in all 32 states on 6 cells. Two: −0.257 to −0.219, full turn −0.07 to 0.50. Closed lines with +1: −0.002 to 0.013 |
| Integer 2 again, all groups, with the files as pinned here (`m5_87_author_record.json` has both) | 20 of 20 lines, S MET, T MET, P MET. Three families: −0.750 to −0.729 for a face; full turn −1.0000 to −1.0000 and S² 0.7500 to 0.7500 in all 32 states on 6 cells. Two: −0.253 to −0.223, full turn −0.12 to 0.76. Closed lines with +1: −0.000 to 0.013 |
| Earlier, with other programs (paper, "The half turn comes out of the sum", "Why it takes three families") | the same with colour and weak turns in the run, and in stored fields of ten lines: three families order from signs at random, two do not; S² 0.749 to 0.750 |

## 10. Budget and who does what

| Step | Who | Size |
| --- | --- | --- |
| Review and merge, the integer | the maintainers | 781 lines |
| The runs | the author, or a contributor | about a quarter of an hour on one thread |
| Results in a second pull request | the author | |
