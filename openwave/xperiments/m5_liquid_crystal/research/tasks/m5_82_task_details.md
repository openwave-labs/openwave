# M5.82: A charge axis with a connection of its own, read on seven rows

> Opened 2026-12-30 by the author of the column, after the maintainers' answers of that day on the thread of discussion #186 on how an action enters the column: a reviewed plan with its scripts merged first, then an integer named by the maintainers, then the runs. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Paper: version 12.0 of the chain paper, Eq. (17) ([`_CITATIONS.md`](../../theory/_CITATIONS.md)). The task before it on this thread: [M5.81](m5_81_task_details.md). Written with AI assistants; the author answers for it.

**Status: planned on 2026-12-30. No registered run has been made.** The page and the files of § 3 take effect with their merge. Then the maintainers name the integer of § 6. A change of a file after that needs a new merge and a new integer.

**Scope**: seven rows of the column on one classical action with one card (κ = 0.35), in three dimensions with no symmetry imposed, for charges 6 a or more apart. It licenses the words of § 7 on charge quantization, Coulomb's law, Lorentz covariance, the class of a full turn, transverse waves, stability and annihilation. It licenses nothing on the strength of the charge, the size or the clock of the electron, its magnetic moment, the muon, or any other action of the paper.

## 1. The question

Does the column's next action return, from its own runs, what the sentences of [`MODELS.md`](../../../../../MODELS.md) ask on these rows?

| Row | Now | The sentence that moves it |
| --- | --- | --- |
| Charge quantization | ⚠️ | "a ladder whose hold follows the line itself, converged at the fine spacing in boxes that agree on the cost, with the exit clause of the author's definition met on free-faced exits" |
| Electric force | ⚠️ | "the 1/r⁴ tail and the 1/d law on relaxed states, extrapolated in the box at fixed spacing, with α not fitted" |
| Lorentz covariance | ⚠️ | "boosted defects transforming covariantly in-sim" |
| Spin-½ statistics | 🚧 | "the class of the 2π-rotation loop or of the exchange loop, read as −1 on relaxed states" |
| EM waves | 🚧 | "a transverse wave at c computed on the model's own action" |
| Particle stability | ✅ | on this action it has to be earned again |
| Antimatter + annihilation | ✅ | on this action it has to be earned again |

## 2. The action, and what is put in

$$
L = c_4\Big(\sum_i \lVert F_{0i}\rVert^2-\sum_{i\lt j}\lVert F_{ij}\rVert^2\Big)+\kappa\Big(\lVert D_tQ\rVert^2-\sum_i\lVert D_iQ\rVert^2\Big)-C\,U(Q)
$$

$$
U(Q)=\tfrac14\big(\mathrm{tr}\,Q^2\big)^2-\tfrac23\,\mathrm{tr}\,Q^3+\tfrac1{27}
$$

$$
D_\mu Q=\partial_\mu Q+[A_\mu,Q],\qquad F_{\mu\nu}=\partial_\mu A_\nu-\partial_\nu A_\mu+[A_\mu,A_\nu],\qquad \lVert X\rVert^2=\mathrm{tr}\,XX^T
$$

$`Q`$ is a real symmetric 3 × 3 field without trace, its long axis is the charge axis, and in the vacuum its eigenvalues are 2/3, −1/3, −1/3. $`A_\mu`$ is antisymmetric. Against the action of [M5.42](m5_42_task_details.md) two things change: the last two eigenvalues are equal in the vacuum, and the connection is a field of its own, where there it is made of the tensor.

**The card, the same in every run: $`c_4=C=1`$, $`\kappa=0.35`$.** The first two are units: lengths in $`a=(c_4/C)^{1/4}`$, times in $`a/c`$, energies in $`c_4/a`$. The third is the one number of the action. It was chosen before this plan, between 0.289, above which one swing of the eigenvalues lasts, and 3.8, above which two equal charges would rather share one ring.

| Put in before any run | What follows for the reading |
| --- | --- |
| The connection and the square of its curvature | Light and its speed are declared. For EM waves the most that is asked is ⚠️ |
| The form of the potential, with two equal eigenvalues | The vacuum, and the integer of a closed surface, are properties of the declared field. What the runs return is what opening a charge costs, what comes back when it is let go, and how a charge leaves a box |
| $`c_4=\alpha\hbar c/16\pi`$, if numbers in MeV are wanted | The strength of the charge is an anchor. It is used in no line of this plan |
| The starts: one hedgehog, a ring, pairs of hedgehogs, a contracted hedgehog in motion | Rest states come out of the action's own motion with friction. For the thrown charge the contracted form is a start, not a result; the lines read what it does afterwards |
| Friction in the outer 3 to 4 a of the box in the runs in time | What it takes is booked, and the sum is a line of its own |

## 3. The files

All in [`../scripts/m5_82/`](../scripts/m5_82/), Python with NumPy and SciPy and one C file. They start one other program, the C compiler, write into a temporary folder of their own and to the paths given on the command line, and use no network. 3,602 lines.

| File | What it does | sha256 |
| --- | --- | --- |
| `eq17.c`, 532 lines | the lattice action, its forces, leapfrog, Gauss's law, free faces, friction | `febbc1f3ea5d8fe1c91b64a1471aa28c4b7d3fa53f69215d962b56f987e977b7` |
| `eq17.py`, 547 lines | boxes, starts, relaxation, moving a field, the degree of a closed surface, the energy outside a box | `d3dccae3bfb45309fed8b5b1f910016401593d642acc7114ee0b45ac38d93ba2` |
| `radial17.py`, 142 lines | the ball and the straight half-turn line as radial equations | `84083ddefc7249d513909db0ec2a6b417ebbe94310f4c22ba8eebe6ec7029ddf` |
| `rows17.py`, 466 lines | the runs: ring, exit, shake, pair, tail, throw, release | `8a948b5ea40b9d442b85a9c3f72cc2af9198a35c22047706a5cd7687c721e8e1` |
| `class17.py`, 136 lines | the class of a full turn of the axes | `d73064356d370d27a0f53f53a9c1c1b88486e2ed5bbd02c87209ac7646509965` |
| `light17.py`, 81 lines | one pulse; two that cross | `30024ccea80c7d377ce1cb2fdbbff69106d194d9fa7ddb1c89b775d3b119c364` |
| `two_body17.py`, 75 lines | two charges on a line in classical electrodynamics | `e732ee4c18d519befea39122796a7a979ed6434b0e02118f63c229eedaf7b835` |
| `blind17.py`, 365 lines | part B: draws the settings from an integer, prints expectation and bar, runs | `51d595706895ecc900d63726a177543e05de9aabd5701ff28da294a64071ed06` |
| `record17.py`, 442 lines | part A: the jobs and the reader with its bars | `d5eb7ead88293c354e4e42ecd6cebac092195b4347c02900028898f53bcdb114` |
| `check17.py`, 233 lines | the programs against other routes to the same numbers | `8b56b3dfac4528a417123affa38c97a3813c211f8a8f9cb058e30ff4cb8a85ec` |
| `mutate17.py`, 583 lines | spoils the programs and the records and asks for a red line | `7e8e06bc653ef360edc9efa307623fe44baa1972b402d578df75a546c17e45f3` |

The equations sit here:

| Equation | Place |
| --- | --- |
| $`\lVert F_{ij}\rVert^2`$, $`\lVert D_iQ\rVert^2`$, $`U`$, $`\lVert F_{0i}\rVert^2`$, $`\lVert D_tQ\rVert^2`$ | `energy()`, `pot()` in `eq17.c`, the five sums in this order |
| the equations of motion | `kick()` (forces) and `drift()` in `eq17.c`; leapfrog |
| Gauss's law, imposed once at the start of a run with motion | `gauss()`, `project()` in `eq17.c` |
| the degree of the axis on a closed surface | `Box.read()`, `degree()` in `eq17.py` |
| the ball at rest, the straight half-turn line and its tension T | `ball()`, `line()` in `radial17.py` |
| retarded force, radiation reaction to first order, inertia E/c² | `two()` in `two_body17.py` |
| the class of a loop of maps of degree one | `winding()`, `one()` in `class17.py` |

Order at a machine: `python3 check17.py` (one minute), `python3 mutate17.py programs` (forty minutes on two cores), part A, part B.

## 4. Part A: runs at fixed settings

`python3 record17.py run OUT` makes 36 files: about five core-hours, ten minutes on 16 cores, at most 1 GB of memory. `python3 record17.py read OUT` prints the lines below. Before any bar the reader holds each record against the card of its job: the settings, every reading that is due, finite numbers, the job's name. A record that is missing, cut short, made with another card or not readable makes the row NOT RUN, and the reader says which record it was and what it lacks. The check covers what a record holds. A record does not hold κ, the digests of the programs or a date, nor the box of the stability runs and the random numbers of the spin runs, and `run` does not repeat a job whose file is there. So both parts are run after the merge, with the files as pinned in § 3, into empty folders. That this was done rests on the author's statement with the results. Its predictions come from the radial equations, for the largest box of the Coulomb row from the four smaller boxes, and for the released pair from the two-body program (see below the table). It takes no number from what the runs print.

| Row | Line | The runs it covers | Bar |
| --- | --- | --- | --- |
| charge | energy of a charge held open as a ring of half-turn line of radius r, over $`2\pi Tr+4\pi^2c_4/r`$ | r = 3, 5, 7, 9 a, each in three files: spacing 0.5 a in half-boxes of 16 and 20 a, 0.4 a in 16 a | 1 ± 0.015 |
| charge | the same energy in the box of 16 a over that of 20 a | each r, spacing 0.5 a | 1 ± 0.005 |
| charge | the same energy at spacing 0.5 a over 0.4 a | each r, box 16 a | 1 ± 0.01 |
| charge | $`2E(4a)-3E(6a)+E(10a)`$, which holds no tension, over $`4\pi^2c_4/10a`$ | spacings 0.5 and 0.4 a in 22 a | 1 ± 0.06 |
| charge | closed surfaces inside a ring read 0, outside 1 | every ring of the five files | every reading |
| charge | let go from 5 a: energy over that of the ball, and the degree | the two files with box 16 a | 1 ± 0.001; 1 |
| charge | energy of the ball over the radial equation | the same two | 1 ± 0.004 |
| charge | free faces: every surface that is round the core at the start reads 1, is cut by the core, then reads 0, and nothing else; at least three surfaces | spacing 0.5 a in 10 a, 0.4 a in 9 a | every reading |
| coulomb | density of energy of one relaxed charge times $`r^4/2c_4`$ | r = 12, 14, 16 a, spacing 0.5 a in 18 a | 1 ± 0.01 |
| coulomb | $`\lvert E_{12}\rvert d/16\pi c_4`$ of two relaxed charges, the field outside the box added | equal and opposite, started 12 a apart; boxes 14, 18, 22, 26, 30 a at 0.5 a, and 20 a at 0.4 a | 1 ± 0.03 |
| coulomb | the same, started 16 a apart | the same six boxes | 1 ± 0.012 |
| coulomb | energy in the box of 30 a over what the boxes of 14 to 26 a give for it (powers 1, 1/L, 1/L³, 1/L⁵) | equal and opposite, 12 and 16 a | 1 ± 0.001 |
| coulomb | strength from the five boxes alone, over that with the outside added | the same four | 1 ± 0.01 |
| release | distance of two equal charges let go 10 a apart, over the two-body program of `two_body17.py`: Coulomb's force with its delay, times a factor for the force at short distance, and radiation reaction to first order | after 20, 30, 40 a/c; spacing 0.5 a in 26 a | 1 ± 0.01 |
| release | it is nearer to that than to the same force without delay and radiation | the same three times | all three |
| release | energy in the box and at the walls over the start | smallest and largest of the run | 1 ± 0.0001 |
| lorentz | a charge thrown along (1,2,2): speed kept, over the speed given | 0.3 c at 1/3 a, 0.5 and 0.6 c at 0.25 a, 0.8 c at 0.2 a | 1 ± 0.008 |
| lorentz | width along the path times γ, width across, both over those at rest | the same four | 1 ± 0.01 |
| lorentz | energy over γM | the same four | 1 ± 0.005 |
| lorentz | speed kept, from the two finest grids with the square of the spacing taken to zero | the same four speeds | 1 ± 0.002 |
| spin | the class when the axes of a relaxed charge are turned once: odd; twice: even | 12 random axes on each of three charges (a shaken ball, a tilted and shaken ring at 0.5 and at 0.4 a) | all 36, all 36 |
| spin | the distance of a winding from an integer; the energy over that of the ball | the three charges | 10⁻⁶; 1 ± 0.004 |
| spin | degree 1 on both surfaces round the charge, and no point of a path lost | the three charges | yes |
| light | speed of a transverse pulse over c | the finest of the spacings 0.5, 0.4, 1/3 a; all three | 1 ± 0.004; 1 ± 0.01 |
| light | nearer to c on each finer grid; turn of the field's direction, started at 60° | all three | yes; 0 ± 0.1° |
| light | two pulses that cross with $`E\cdot B`$ above 0.3 of the largest field squared, against the sum of each alone | all three | 10⁻³ of the field |
| stability | a charge shaken in every component with 30, 60 and 100 % of its rest energy: one charge at every reading | spacings 0.5 and 0.4 a, 20 a/c each | every reading |
| stability | cooled afterwards: energy over that of the ball | the same six | 1 ± 0.002 |
| annihilation | opposite charges from rest, 10 a apart along (1,2,2): first reading without a charge | spacings 0.5 and 0.4 a, 40 a/c each | 12 ± 3 a/c |
| annihilation | no charge from 20 a/c on | both | every reading |
| annihilation | energy within 5 a of the middle at the end, over the start | both | at most 1/4 |
| annihilation | energy in the box and at the walls over the start | smallest and largest of both runs | 1 ± 0.012 |

"Held" means: the field within 0.8 a of the half-turn line is fixed to the profile of the straight line, and everything else relaxes. "Release" belongs to the row of the electric force.

The two-body program takes numbers from earlier runs of the author. Its factor is built from the strengths of two resting equal pairs, 8.43 and 10.33 a apart (κ = 0.35, box of 26 a). It is 0.955 at the start, 0.987 at 12 a and 0.997 at 14 a. The reaction term acts from the first instant, which is a step of 0.015 c at the release. Nothing is fitted to a released pair. By the reviewers' own program the line is also met with Coulomb's force alone, by 0.0005, and on no reading without the step. The 12 a/c of the annihilation row is the time seen in earlier runs of the author at this card, not a prediction.

## 5. What would show that a line cannot fail

| Control | What it does |
| --- | --- |
| `check17.py`, ten lines | the energies of a random field against a second program written in NumPy with matrices; the work of the forces against the change of the energy; the energies after every site's frame is turned at random; Gauss's law after a run; axis fields of known degree 0 to 3; 0, 1, 2, 2 point charges; the field outside a cube against its closed form; Derrick's identity on the two radial solutions; the two-body program against the closed form of the motion |
| `mutate17.py programs` | spoils 34 places, one at a time, and asks for a line that turns red; at the end every kind of line of `blind17.py` and `check17.py` has to have been red at least once |
| `mutate17.py reader OUT` | changes every number, word and text of the records of part A one by one; every line of the reader has to turn red at least once. Then each record loses one thing at a time (a key, the end of a list or of a text), gets another name or the content of another job; the reader has to refuse it each time |

Our run of the three: `check17.py` 10 of 10 lines; `mutate17.py programs` caught 34 of 34 spoiled places, and no kind of line was left that never fails; `mutate17.py reader`: each of the 70 lines turned red, and each of 809 losses was refused.

## 6. Part B: runs that an integer draws

`python3 blind17.py SEED --json FILE`, with the integer SEED named by the maintainers after the merge. The program draws the settings, prints what it expects and the bar, and only then runs; 5 to 15 minutes. Each row owes a fixed number of lines, 34 in all; a row that prints fewer is NOT RETURNED. Formulas and bars stand in the file:

| Row | Drawn | Expected, and why | Bar |
| --- | --- | --- | --- |
| charge | spacing, box, three radii of 3 to 9 a; the place of a charge in a box with free faces | 1.0075 times the ring's energy of § 4 (the bend of the line adds 0 to 1 %); surfaces inside a ring 0, outside 1; let go: energy 31.97, degree 1; free faces: 1, cut, 0 | 1 %; every reading; 0.05; every reading |
| coulomb | spacing, box, distances of 11.5 to 17.5 a; a random line and distance for an equal pair let go for 18 to 26 a/c | the 1/d law, with the part that falls off within a few a read from earlier runs in 26 a; for the pair, classical electrodynamics with that force, and nearer to it than without delay and radiation; energy kept | 0.007; 0.12 a; yes; 10⁻⁴ |
| lorentz | two random directions, one speed of 0.3 to 0.45 c, one of 0.45 to 0.6 c, two spacings | 1/γ along and 1 across; E = γM; the speed less the grid's loss, h² times a function of speed and direction with four numbers, fitted once to 20 other throws | 0.009; 0.006; 0.0015 |
| spin | the shakes, spacing, twelve axes | odd for one turn, even for two; the charge is at rest: energy 31.97, degree 1; no point of a path lost | all twelve; 0.12 |
| light | polarization of 5 to 85°, spacing | c less the grid's loss; direction kept; pulses that cross with $`E\cdot B`$ above 0.3 of the largest field squared add | 0.002; 0.1°; 10⁻³ |
| stability | a shake of 10 to 100 %, spacing | one charge, back to the ball | each of 14 readings; 0.2 % |
| annihilation | a distance of 8 to 10.5 a, a random line at least 10° away from the axes and the body diagonals of the grid (§ 9 says why) | at the start a surface round each end reads 1 and one round both 0; first reading without a charge after 5.5 to 13.5 a/c, by the distance; one reading every a/c, none with a charge from 20 to 36 a/c; at most a quarter of the energy within 5 a of the middle at the end; energy kept | 3 a/c; every reading; 1/4; 1.2 % |

Reserved: the integer. Until it is named nobody has run it, and no script of a review should. Integers already used by the author: 1 to 14, 21 to 25 and 31, and 1001 to 1048 for the row of annihilation alone; by the author of a second program, another AI system: 3529439173, 2904943931, 450570795 and 3264074707.

## 7. The words, and what is asked on each

| Word | Rule |
| --- | --- |
| MET / NOT MET | part A, for a row: every line inside its bar / any line outside |
| NOT RUN | a record of the row is missing or not whole: a job that was stopped, ran out of memory or found no compiler, or a file that is not what its job makes |
| RETURNED / NOT RETURNED | part B, for a row: every line that it owes is printed and inside its bar / any line outside or missing. A row whose program stops with an error prints the error as a line of its own and is NOT RETURNED |

An output of part B is complete if the program ran to its end and no row stopped for a cause of the machine. The first complete output is scored, with all rows from the same one. Causes of the machine are: no memory, no space on the disk, no compiler that works, a process ended from outside. The message of the error shows them, and it is kept. After such a cause the same integer is run again, all rows, until one output is complete, and every output is printed. A row that stops with any other error is NOT RETURNED, and the output counts as complete. If the program ends before any row has a word, there is no output: the message is kept and the run is made again. In part A only a job whose file is missing is run again. A run on a second machine is printed beside the first and is not scored.

| Part A | Part B | What the author asks for the row |
| --- | --- | --- |
| MET | RETURNED | the mark of the table below |
| MET | NOT RETURNED | no mark. The line is printed with its value and its bar; a new integer only after a file was changed by pull request |
| NOT MET | either | no mark. The line stays in the record as a miss of this action at this card |
| NOT RUN | either | the row stays as it is |

| Row | Asked, if MET and RETURNED |
| --- | --- |
| Charge quantization, Electric force, Lorentz covariance | ✅ |
| Spin-½ statistics | the class is read on relaxed states. It is the class of the axis field with the frame held at the faces of the box: with a connection of its own, a full turn of axes and connection together can be undone by a change of frame that reaches the faces. Whether that is the measured sign the row asks for is the maintainers' decision |
| EM waves | ⚠️, since the square of the curvature is declared |
| Particle stability, Antimatter + annihilation | ✅ kept, with this action as a second evidence base |

The marks are decided by the maintainers at the review of the results, a second pull request that brings the raw files of both parts and a findings page.

## 8. What speaks against this action

- The charge at rest is 1.4 fm wide in the eigenvalues and 5.7 fm in the connection, if $`c_4`$ and the rest energy are set to the electron's. Scattering allows far less. No size is claimed here.
- It has no magnetic moment at rest and no clock.
- Two equal charges started nearer than 4 to 5 a run together into one flat ring. It is 8 to 10 % heavier than two charges on this card, so it can last only for a while; above κ = 3.8 it would be the lighter state. Every row here is claimed for charges 6 a or more apart.
- A uniform swing of the eigenvalues by 20 % pumps waves of the connection: they grow by a factor of 9 in 40 periods. A charge shaken with its own rest energy did not show this within 20 a/c; no line of this plan excludes it for longer times.
- Which waves the pair of the annihilation row becomes is not identified.

## 9. What was already seen

This is not a forecast by someone who has not looked. Every line of part A was met by earlier runs of the author at the same card, except where the table says so, and the bars were chosen knowing them.

| Seen | What |
| --- | --- |
| At another card, κ = 1/4 | three bars were missed: the slope of the ring's energy without its 1/r part, 3 % on opposite charges at 12 a, the width of a charge that is pushed. The first two bars are now written with the missing part; the third line is not in this plan |
| Integers 1 to 10 | found three constants of `blind17.py` that belonged to the other card or were too short. They were replaced |
| Integers 11 to 14 | 132 of 132 lines inside, with the file as it was then |
| Integer 3529439173, by the author of a second program | 32 of 33. The miss was real: the grid's loss of speed had been written as the same for every direction and speed. The formula now has four numbers, fitted to 20 throws; 33 throws that were not used, this miss among them, lie within 0.0005 |
| 86 settings at the edges of what an integer can draw | the bars of the thrown charge were too tight: at 0.6 c on the coarsest spacing the widths came to 90 % of a bar of 0.007 and the energy to 99 % of one of 0.004. They are now 0.009 and 0.006. Opposite charges let go along an axis or a body diagonal of the grid meet exactly head-on and stay symmetric: a pair can come back for a few a/c, seen last at 36 a/c on a body diagonal |
| Integers 1001 to 1048, the row of annihilation alone, any direction | in 44 of 48 the charges were gone at once and for good. In four a pair came back for a while, on lines 3°, 8°, 9° and 16° from an axis or a body diagonal, and was last seen after 22, 15, 16 and 14 a/c. That is why the row now draws lines away from those and asks for none from 20 a/c on |
| Integers 2904943931, 450570795 and 3264074707, chosen and run by another AI system (Sol) with the first edition of the files | 34 of 34 lines inside for each |
| The same system read the first edition as an opponent would | ten holes: the reader took records that were cut short or had another job's name, a broken record stopped it without a word, a row without a line counted as returned at the end. All are closed in the files as pinned here; the lattice, the forces and the bars are unchanged |
| Integer 31 with an edition in between | 33 of 34. That edition asked the count of cubes for two charges at the start, and the count finds one or two of them in one tiling. The start is now read on a surface round each end |
| The late pairs on symmetric lines, read again | the count uses the eight corners of cubes of side 3 a. Read at every point of their faces, the cubes that still count a charge after 11 a/c (100 on an axis and a body diagonal) hold none in the 36 cases where this can be read; in the others a face touches a melted place. Found by Sol, repeated here. So nothing that can be read comes back, but the lines stay out of the draw |
| Integers 21 to 25 and 31, with the files as pinned here | 204 of 204 lines inside; the closest came to 57 % of its bar (held open on a ring of 3.61 a, energy in c4/a, integer 24) |
| Part A: 34 records made with the first edition and the two of the row of annihilation made again, read with the files as pinned here | 70 of 70 lines inside, all eight groups MET |
| A second program, written without ours by another AI system (Sol) on the equation alone | rings within 0.2 %; the pair let go within 0.01 a after 20 and after 30 a/c; thrown charges on three grids, speed kept 0.9999 with the spacing taken to zero; opposite charges gone after 11 a/c on both grids. Its files are not part of this pull request |

## 10. Budget and who does what

| Step | Who | Size |
| --- | --- | --- |
| Review and merge of this page and its files, then the integer | the maintainers | reading 3,602 lines; `check17.py` and `mutate17.py` if wished |
| Part A and part B | the author, and any contributor who wants to repeat them | about five core-hours, and 15 minutes |
| The results, in a second pull request: raw files, findings, one line of scope | the author | |
| The marks | the maintainers | |

No step asks the maintainers for a derivation or for the long runs.

## 11. The review of the plan, and what changed at the merge

> Added by the maintainers at the merge, 2026-12-31. Sections 1 to 10 are the author's. This section was drafted by an AI agent working for the maintainers.

The plan was reviewed on [pull request #867](https://github.com/openwave-labs/openwave/pull/867). The [first review](https://github.com/openwave-labs/openwave/pull/867#pullrequestreview-6573834022) asked for three points to be settled on the page. The author answered with the sentences for each ([reply of 2026-12-31](https://github.com/openwave-labs/openwave/pull/867#issuecomment-8257356336) on the pull request), and they were written in at the merge, word for word:

| Place | Change | Point of the review |
| --- | --- | --- |
| § 4, first paragraph | four sentences added after "what it lacks." | 3.2 |
| § 4, first paragraph | the sentence "Its predictions come from ..." replaced | 3.1 |
| § 4, the first line of "release" | the cell of the line replaced | 3.1 |
| § 4, below the table | one paragraph added ("The two-body program takes ...") | 3.1 |
| § 7, the row RETURNED / NOT RETURNED | the cell now ends at "NOT RETURNED" | 3.3 |
| § 7, below the first table | two sentences replaced by one paragraph ("An output of part B is complete ...") | 3.3 |

No file of § 3 changed, so its digests hold. By the author's reply, where the docstrings of `two_body17.py` (line 1) and of `record17.py` (lines 8 to 11) say something else than this page, the page holds.

"The reviewers' own program" of § 4 is [`m5_82_maintainer_release.py`](../scripts/m5_82_maintainer_release.py), with its output in [`m5_82_maintainer_release.txt`](../data/m5_82_maintainer_release.txt). It takes the stored distances and the stored rest energy of the author's record and the first two entries of the table of resting pairs of `two_body17.py` as data, and it runs no file of § 3. The reader of § 4 starts the prediction of the released pair at the first stored distance of the record, 10.27 a in the author's record, and the 0.955 and the 0.015 c of § 4 are the values there.

Three readings were stated at the approval:

1. Part A repeats a record that was already seen (§ 9), so its word is read as a reproduction. The table of § 7 stays as it is. The author raised no objection.
2. As long as no output of part B is complete (§ 7), no word of part B is scored for any row, and no mark is asked for it.
3. The row of the electric force has two groups in the reader, `coulomb` and `release`. Where one has a line outside its bar and the other a record that is missing or not whole, the row is NOT MET and NOT RUN at once, and the two are read together: no mark is asked, and the line outside stays in the record.

The author may object to the second and the third on the pull request before the first registered run.

Three outcomes of part B have no single reading in § 7, and the approval names them. In the first, the program ends after a row has its word, for a cause that is not one of the four of § 7: the compiled library crashes inside a later row, or the result file cannot be written after the last row. In the second, the first machine gives no complete output for a cause of the machine, and the same integer then gives a complete output on a second machine. In the third, one row of an output stops for a cause of the machine and another row with any other error. The maintainers stated no reading for them. If one of them occurs, the review of the results decides how it is read, from the outputs as they were printed. A sentence of the author on the pull request before the first registered run settles a case, and is then recorded in the change-log of the [roadmap](../m5_roadmap.md).

The integer of § 6 is named by the maintainers in a comment on the pull request, after the merge and against the merge commit.
