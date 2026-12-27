# M5.81: the author's charge kit, seven reruns and the first two runs of its help list

> Opened 2026-12-27 on the author's comment of that day ([discussioncomment-20805923](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20805923); evidence, not resolution) and the kit attached to the reply under the note that followed it ([discussioncomment-20807112](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20807112)). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: planned on 2026-12-27, not run.** The plan below fixes the inputs, the runs, the readers and the words before any run of record. At PLAN, two short fixed-work tests of the kit's two C programs sized the run, the driver was tried at a reduced scale, and six short runs of `dual4d.c` on 8⁴ tried the build gate of § 3; their numbers are not results.

## The ask

The comment asks for a rerun of seven of the kit's scripts and lists six requests under "Help wanted", open to any reader: "Ready to run: 1 and 2. To be written: 3 to 6." It adds: "Please write the criterion down before the run." This task takes the seven reruns and requests 1 and 2:

| Request | The comment's words |
| --- | --- |
| the reruns | `quick396.py`, `histories/quick405.py`, `histories/quick406.py`, `quick407.py`, `quick408.py`, `quick411.py`, `connection/quick398.py` |
| 1 | "`flux4d.c` on 24⁴ and 32⁴ cells near α = 0.160: is the border sharp, and what is the force just below it? Ours: 0.232(2) on 8⁴, 0.22(1) on 16⁴." |
| 2 | "`dual4d.c` (the same sum with light done exactly, so only lines of charge are left) on 24⁴ and 32⁴ with a core of 1.895 to 1.91 ħ: how small does the charge's mass get, and does α keep running as one loop?" |

## What the kit is

| Item | State |
| --- | --- |
| the archive | `M5_charge_kit.zip`, 99 files, sha256 `5b7e9823dc40513f252c6cdc8ecc76865f738eb8a6c8f91877ee972ce6837f24`; filed in the local corpus with its row in [`_CITATIONS.md`](../../theory/_CITATIONS.md); no file of it is tracked |
| the paper | version 9.0 of the chain paper, filed the same day ([`_CITATIONS.md`](../../theory/_CITATIONS.md)); its sections 10.2 to 10.5 are what the kit computes |
| the read before any run | every Python and C source line of the kit and its one shell script were read by AI agents, three reader agents in separate contexts, for what the files do to a machine beyond arithmetic: no network use, no shell strings, no deletion outside a script's own temporary folder; writes go to the kit's folder, the working folder and the temporary folder; the scripts overwrite the kept outputs beside them, so a run uses a copy |
| the action | not the action of [M5.42](m5_42_task_details.md) on which cells of this column were read. The kit's README names two changes: the two short lengths are equal, and the quadratic term acts on the last two axes only. A second part adds a connection as a field of its own; the part run here under requests 1 and 2 is a sum over histories on cells of flat 4D |

## Not in this task

`dual4d.c` on 32⁴ (its cost per sweep grows as the eighth power of the side: each accepted move updates a stored potential on every cell; it does not fit one go at the sweep counts the kit uses on 8⁴); a version of the two programs for a graphics processor; requests 3 to 6; the pair energy by the kit's snake runs at the new sizes; any other script of the kit; any cell of [`MODELS.md`](../../../../../MODELS.md). The reruns show whether programs return the same numbers on a second machine; they are not a reading of a row.

## TASK PLANNING (2026-12-27)

**Scope.** Four steps in one go, in this order: part R, the seven scripts as shipped; six short runs of `dual4d.c` on 8⁴ for the build gate; the pilot of part D; then part F (`flux4d.c` on 24⁴ and 32⁴ across the border between light and a line) and part D (`dual4d.c` on 24⁴ at four cores) together in one pool. The kit's files are run as they are and none is edited.

**What this plan registers, and what it does not.** It registers the runs, the tables that the record will print in full, and a small set of words. Each word names what its rule measures and nothing more: STARTS APART says that the runs of the two starts ended apart, not why; WITHIN 5 PERCENT says how far four waves stand from a fitted loop, not what the charge is. The plan registers no verdict on whether the border is "sharp", and it selects no single value as "the force just below" the border: three audits of earlier forms of this plan (§ 9) showed that a rule which draws those conclusions from runs of this length returns them for causes they do not name. It selects no core as the one with the smallest mass either. The tables are there for the author's reading.

**Definition of done.** Every job of § 3 to § 5 has its output or is listed as not finished with the reason; the readers have run on the outputs and each word of § 6 is stated by its rule; the controls of § 7 pass on the scripts as hashed at the launch; the findings page quotes every raw output line it uses; one independent attempt to refute the stated words has been made. **Gating:** the independent audits of this plan with their findings folded in (§ 9); the plan's post on the thread and the author's answer; the go. **Run budget:** part F is 1.24 × 10¹² site-sweeps in 72 jobs; part D is 12 jobs of 5,000 to 6,000 sweeps on 24⁴, about 5 × 10¹⁴ updates of the stored potential at the acceptance of the kit's kept runs; the pilot is about one percent of part D, and the reruns and the gate runs are minutes. Both programs were timed at PLAN with a fixed-work test, alone and in a pool of 12, and at that rate the go fits the cap with every job at its full length, also at a rate one and a half times slower. One go is capped at 48 hours of wall time on one workstation. **Load:** a sustained compute load.

**Blindspot pass.** What a plan of this kind tends to miss, and where each is handled:

| Unknown | Handled in |
| --- | --- |
| the error bars the two programs print cannot carry a rule: `flux4d.c` prints the squared mean axis and its error with five decimals, which is 0.00000 or 0.00001 on the side of light at these sizes, and a block error inside one run misses what differs between runs (on the kit's kept 16⁴ runs of `charge4d.c` the spread of the runs is about two and a half times the printed error at the longest wave) | § 4 to § 6: no printed error is used; every rule compares independent runs, and every error is the spread of independent runs |
| a local update can stay in one state far longer than a run, and can also relax slowly without two states | § 4: two starts, each at three lengths of thermalization; § 6: the rule on staying, and how slow a drift passes it |
| a fixed level for "light" or for "a line" is set from smaller boxes and can be wrong at the border of a larger one | § 6: no such level is used; the starts are compared with each other, and the tables carry every value |
| the four waves of one run are correlated, so an error on a fitted mass from their separate errors is too small; and the spread of three masses is itself a rough error | § 6: the mass is fitted to each run by itself, and its error is the spread of those masses; § 7 (C-7) prints what such an error is worth |
| all runs of `dual4d.c` start from an empty box | § 5: the three runs of a core differ in thermalization, so a drift with it shows in the table |
| the programs print only at their end and keep no state | § 2: a job that is stopped leaves nothing and is listed |
| another compiler and processor give another random path, so a check with a statistical tolerance can fail by chance | § 3: the gate of each long part allows one narrow miss |
| the script that gates part D runs `dual4d.c` afresh for one number only | § 3: the build gate compares six fresh runs with the kit's kept runs of the same program |
| the paper gives the force "itself" without naming the estimator, and has two (the energy of a pair, the waves) | § 6 and § 7 (C-5): the force is read from the waves, said in the results as a reading; every raw line is kept so another estimator can be applied |
| a fit of the mass alone takes up an error in the strength of the loop | § 6: the strength is fixed at one for the word and printed free beside it |
| a core under the border fills the box with charges and costs several times more per sweep | § 5: the pilot on 16⁴ and the cut rule |

**Consumers.** Part R: the gates of parts F and D, and the results post. Part F: the author's request 1; the instrument checks it needs are the two starts at three thermalizations (§ 4) and the control C-4. Part D: the author's request 2; its checks are the controls C-1 to C-3 and three runs a core. **Pilot.** Part D has its own pilot leg (§ 5); part F needs none, since no step or cap of it is set by a pilot. **Parallel shape.** Both programs are single-threaded; the jobs are independent and run as a pool of at most 12 processes, one thread each, the costlier job first. The reruns run one script at a time; each script starts its own programs as it is written (`quick405.py` 15 at once, `quick407.py` and `quick406.py` 5, each for a minute or two), and the compiled libraries of `quick396.py` and `quick398.py` get two threads. No job runs on a graphics processor. **Research body.** At FINISH the raw output lines are copied from the run's working folder to `research/data/m5_81_outputs/` and the readers' tables and words are written to `research/data/m5_81_summary.json`; the record is `tasks/m5_81_findings.md`; the scripts are [`m5_81_run.py`](../scripts/m5_81_run.py) and [`m5_81_read.py`](../scripts/m5_81_read.py).

### 1. The inputs

At every call the driver checks the sha256 of the archive against the value above and its unpacked copy against the archive, file by file; a difference stops the run. The two C programs are compiled from that copy at every call, with the flags the kit's own scripts use for them (`-O3 -march=native -ffast-math`), and the driver records the hash of each source and binary, the hashes of the two scripts, the compiler and its own arguments. The scripts of part R call `gcc`; on the workstation that name is pointed at a GNU compiler for the run, with no change to a file of the kit.

### 2. Containment and stops

Every program of the kit runs under a sandbox profile that refuses the network and every write outside the run's working folder and the system's device files. Each job writes its output when it ends; a job of the pool that ends on an error leaves none and is listed as NOT FINISHED. The driver of parts F and D is called once, with the wall time that is left of the 48 hours of the go: at that time the jobs still running are stopped, leave no output and are listed as NOT FINISHED, and those never started as NOT STARTED. At a power warning, which the pool hears when the workstation's power guard is given to the driver, no new job is started and the running ones go on. A finished job is never run again. Part R, the gate runs and the pilot are minutes; the gate runs and the pilot run under the same cap.

### 3. Part R and the gates

Each of the seven scripts runs once from a fresh copy of the kit, in its own folder, as its README line gives it; `quick396.py` is given its own option to write the rows of its checks, and a summary file that the kit ships under the name a script writes is taken out of the copy first. The printed lines and the exit code are kept. A check counts as REPRODUCED when the script's own line for it starts with `PASS` or ends with `PASS` or `ok`, and as NOT REPRODUCED, quoted whole, when it starts or ends with `FAIL`; the last line of a script, which sums its checks, is not a check. A script is NOT RUN when it ends on an error (a traceback, or an exit code other than 0 and 1) or prints no check. No check is run twice.

**The gate of part F** is read from the rows that `histories/quick405.py`, which runs `flux4d.c`, writes for its checks (the number found, the number expected, the tolerance): OPEN when every check is inside its tolerance, or when one check alone misses and stands less than twice its tolerance from the number expected; CLOSED otherwise, and when no rows were written.

**The two gates of part D.** The first is read the same way from `histories/quick408.py`. That script runs `dual4d.c` afresh for one number only, the density of lines, so the build gate tests the build on what part D reads: six fresh runs of `dual4d.c` on 8⁴ at the core 1.93 and α = 1/137.036 (500 sweeps of thermalization, 3,000 measurements 2 sweeps apart) against the kit's 20 kept runs of the same program, box, coupling and core. It is OPEN when the mean of the density of lines and of each of the four ratios α(k)/α agrees within 4 combined errors, and the fresh runs scatter at most 3 times as much as the kept ones; CLOSED otherwise, and with fewer than four runs on a side. The error of both means is taken from the spread of the kept runs, the more numerous. The lengths of the kept runs are not stated in the kit, so a correct build with much shorter fresh runs could close this gate on the scatter.

The driver reads the gates itself. A part whose gate is CLOSED is not queued, and the other part is not held by it.

### 4. Part F: the border between light and a line

`flux4d L T K B ntherm nmeas nskip seed start R out`, with L = T, B = 0, R = 0, no pair and no output file.

| Quantity | Value |
| --- | --- |
| sizes | 24⁴ and 32⁴ |
| couplings K (α = πK) | 0.0500, 0.05061, 0.0512, 0.0516, 0.0520, 0.0530 (α from 0.1571 to 0.1665; 0.05061 is α = 0.159, where the paper states its force) |
| starts | 0 (all axes parallel) and 1 (random) |
| runs of each start | three, each its own chain with its own seed, with 10,000, 15,000 and 20,000 sweeps of thermalization; each is followed by 2,000 measurements 5 sweeps apart |
| jobs | 6 couplings × 2 starts × 3 runs × 2 sizes = 72 |

Read from each job's line: `V*m2`, the squared mean axis times the number of cells (printed with two decimals), and `K*Fin(k)`, the strength of light at the longest wave. The longest wave is one turn over the side of the box, so it is a different wave at each size. A file whose line does not carry the size, the coupling, B = 0 and R = 0 of its name is set aside and listed.

### 5. Part D: the axis' own charges with light summed exactly

`dual4d L K mu ntherm nmeas nskip seed`, with K = 0.0023228 (α = 1/137.036).

| Quantity | Value |
| --- | --- |
| size | 24⁴ |
| cores μ | 1.895, 1.900, 1.905, 1.910 |
| runs of each core | three, each its own chain with its own seed, with 1,000, 1,500 and 2,000 sweeps of thermalization; each is followed by 2,000 measurements 2 sweeps apart |
| pilot | the same four cores on 16⁴, one run, 500 sweeps of thermalization and 1,500 measurements 2 sweeps apart |

**The pilot and the cut rule.** The pilot runs first and ends before part D is queued. A core is not run on 24⁴, and is named as cut, when its pilot on 16⁴ has a ratio of 1 − α(k)/α at the longest wave to that at the fourth of more than 4 (the kit's own read of a filled box), has a value that is not positive at one of those two waves, prints an acceptance above 0.0045, or gives no readable line: a core under the border fills the box with charges, its acceptance rises several times and the cost per sweep with it, and above 0.0045 a job is outside the budget this plan was sized for. The pilot's lines are kept and reported as a pilot, with no word on 24⁴ drawn from them.

### 6. The tables and the words

Every threshold is a constant of [`m5_81_read.py`](../scripts/m5_81_read.py). No printed error of either program enters a rule. At a threshold a tie counts for "within", "at least" and "at most", and does not count for "more than".

**Part F: the table.** `V*m2` of a run is the program's average over its 2,000 measurements, taken 5 sweeps apart. For each size and coupling the record prints the six `V*m2` (three runs of each start, by thermalization), the six strengths of light, the force read from the waves in each run (α over that run's strength of light; none where a strength is not positive) and for each start (α over the mean strength of its three runs, with the error from their spread and the factor between the largest and the smallest strength); where the word is STARTS TOGETHER it also prints the force from the six runs. The force is a reading: the paper does not name its estimator. No coupling is selected as "just below the border". A coupling without its six runs is printed with the runs it has and the word INCOMPLETE.

**Part F: the word of a coupling,** from its six `V*m2`, a value printed as 0.00 being taken as 0.01:

| Word | Rule |
| --- | --- |
| STARTS TOGETHER | the six values lie within a factor of 1.5 |
| STARTS APART | every value of one start is more than 3 times every value of the other; the run of the higher start with 20,000 sweeps of thermalization has at least 0.8 of the value of its run with 10,000; and the run of the lower start with 20,000 has at most twice the value of its run with 10,000 |
| NEITHER | anything else |

For each size the record lists the couplings under each word, the couplings without a run, and the files set aside. A size is NOT RUN when no coupling of it has its six runs and RUN otherwise; it carries no other word.

**What the words of part F say.** STARTS APART: at that coupling the three runs of one start all gave a `V*m2` more than 3 times that of each run of the other, and between the runs with the shortest and the longest thermalization, which are separate chains, the higher start is lower by a fifth at most and the lower start higher by a factor of two at most. It says nothing on what the two groups are (their strengths of light are in the table), on larger boxes or on longer runs, and a drift slower than those two limits is not told apart from staying. STARTS TOGETHER: the six runs gave a `V*m2` within a factor of 1.5; their strengths of light can still differ, and the table prints them. NEITHER and INCOMPLETE carry no statement. A change between two neighboring couplings (0.0004 to 0.0010 apart in K) is seen only as a difference between their rows.

**Part D: the table.** For each core the record prints, for each run, the density of lines, the acceptance and the ratio of 1 − α(k)/α at the longest wave to that at the fourth; for the mean of the runs, 1 − α(k)/α at the four waves, the response (the same times k̂²/4π²K, the quantity a loop is compared with) and the scatter of that mean at each wave as a share of it. The mass of a run, or of the mean, is the mass of the closed loop of a free charge without spin on the same cells, at strength one, whose largest relative deviation from the four waves is smallest, over the range 0.005 to 3 (in units of the cell); no weight and no error enters that fit. The record prints the mass of each run, the mass of the mean with its deviation at each wave, and, as a print without a word, the strength and the mass of the loop that comes closest when both are free, with its largest deviation. The mass of a core is the mean of the masses of its runs, and its error is their spread over the root of their number. The record prints the mass of every core; it selects none as "the smallest".

**Part D: the word of a core,** in this order:

| Word | Rule |
| --- | --- |
| NOT RUN | no run of the core is on file: not run, cut by the pilot, or set aside |
| ONE RUN | one run is on file; the table and the mass of that run, with no error and no word on the loop |
| FILLED | in every run the ratio of the longest to the fourth wave is more than 4 (the threshold of the kit's `quick407.py`, applied here to every run; a run whose value at one of those two waves is not positive does not count); no mass is read and no flag is set |
| WITHIN 5 PERCENT | a loop of strength one in the range lies within 5 percent of the mean at each of the four waves (0.05 is the kit's own tolerance on this ratio) |
| NOT WITHIN 5 PERCENT | no loop of strength one in the range does |

Flags, on a core that is not FILLED: BETWEEN unless the ratio of the longest to the fourth wave is under 2.2 in every run (the kit reads under 2.2 as light); LOW PRECISION when the scatter of the mean at a wave is over 2.5 percent, half of the tolerance; MASS AT AN END OF THE RANGE when the mass of the mean or of a run lies within 2 percent of 0.005 or of 3. TOO FEW WAVES stands for a box under 8 cells a side, which is not in this plan.

**What the words of part D say.** WITHIN 5 PERCENT: the mean of the runs lies within 5 percent of one free loop of strength one at each of the four longest waves. With the flag LOW PRECISION the runs scatter too much for that to separate a loop from another curve. It does not exclude a loop of another strength at another mass: with four waves the mass takes up most of a change in the strength (on the kit's kept 16⁴ runs the loop of strength one has a mass of 0.197 and the closest loop with the strength free a strength of 0.97 and a mass of 0.18). NOT WITHIN 5 PERCENT: no loop of strength one of the range comes that close to the mean; under LOW PRECISION this can be scatter. **The error of a mass from three runs is too small.** On the kit's 32 kept 16⁴ runs at the core 1.91, the mass of three runs lay within one such error of the mass of all 32 in 48 percent of 200 random triples, and within two in 72 percent (C-7); a mass of this plan is to be read with about twice its printed error. FILLED is the kit's threshold. NOT RUN and ONE RUN carry no statement.

### 7. The controls, run at PLAN

Each reader was run on inputs made for its words (`m5_81_read.py selftest` with the kit's kept runs: 95 checks, every one PASS on 2026-12-27, and 19 prints without a word):

| Control | What it shows | The input that makes it fail |
| --- | --- | --- |
| C-1, three lines | on the kit's kept runs of `charge4d.c`, the program with the axis, which prints the same ratios (16⁴ and 12⁴, cores 1.91 and 1.93), the reader's response over a loop at the kit's stated mass is within the kit's own 0.05 at the longest and the fourth wave, the two the kit checks | a wrong normalization of the response or of the loop |
| C-2, two lines | the kit's kept runs of `charge4d.c` under its border (core 1.88) are read FILLED, those over it (1.90) are not | a rule that never, or always, reads filled |
| C-3, twenty-three lines | made loops with scatter between three runs: a mass of 0.30 comes back WITHIN 5 PERCENT with its mass, and the error of the mass is the spread of the runs' own masses; a wave 25 percent off and a loop of strength 1.5 are NOT WITHIN 5 PERCENT; waves alternately 0 and 8.5 percent over a loop are WITHIN 5 PERCENT, by the loop that splits the difference, and alternately 0 and 12 percent are not; light with a mass is FILLED, and a fourth wave lost in its scatter is not; one run gives ONE RUN with a mass, no error and no scatter; eight percent of scatter carries LOW PRECISION; a loop lighter than the range carries the flag of the end of the range, under either word; a ratio of 2.4 carries BETWEEN; a loop of strength 0.8 prints that strength and its mass in the free fit; the printed ratio is that of 1 − α(k)/α; a printed ratio under zero is read; the pilot cuts a filled core, a core with an acceptance of 0.0060, a core whose fourth ratio prints above one and a core with a pilot of another size, and keeps a core at a ratio of exactly 4; files with another core, coupling or size than the plan's are set aside, and cores without a run are listed | a rule that cannot return one of the words, or returns it for another input |
| C-4, fifty-two lines | made runs on 24⁴ and on 32⁴ in the print's own format: each of the three words where it belongs, at the step of the five-decimal print, with scatter inside a start, with a value printed as zero, with the starts exchanged, with a weak higher start, at each threshold exactly, with a higher start that falls, with a lower start that rises, with interleaved runs; a fall as the sweeps to the power −0.4 passes, as § 6 states; the couplings sorted by word, an incomplete coupling printed with its runs, the force of six runs only where the starts are together and the force of each start where they are apart; files with another T, B, R, coupling, name, size or thermalization set aside | a rule that returns a word for another input |
| C-5, prints without a word | the wave reading on the kit's kept 8⁴ scan gives 0.241 at α = 0.1587, beside the paper's 0.232(2) at 0.159 | none: it is not a check |
| C-6, fifteen lines | the gates: OPEN with every check inside, with two checks at exactly their tolerance and with one narrow miss; CLOSED with a miss of twice the tolerance, two narrow misses and no rows; the build gate OPEN on runs like the kept ones and on one half of the kit's 20 kept runs against the other, CLOSED on ratios shifted by 0.0002, on the same shift behind six times the scatter, and on three runs; part R: checks counted, the last line not, a traceback and a bad exit code as NOT RUN | a gate that is always open |
| C-7, a print without a word | what the error of a mass from three runs is worth, on random triples of the kit's 32 kept 16⁴ runs (§ 6) | none: it is not a check |

Prints of these controls that bear on request 2, reported with the results as prints. On the kit's kept runs of `charge4d.c` at the core 1.91: a mass of 0.197(8) on 16⁴ (32 runs, with the flag of the end of the range, since a single run of the 32 fits there) and 0.182(10) on 12⁴ (8 runs) at strength one, where the kit states 0.18; with the strength free, 0.97 with 0.18 and 0.98 with 0.17. On the kit's 20 kept runs of `dual4d.c` on 8⁴ at the core 1.93: WITHIN 5 PERCENT, a mass of 0.301(5), a largest deviation of 1.7 percent, and with the strength free 0.90 with 0.20. On the kit's three kept 12⁴ runs of `charge4d.c` at the core 1.90, which the kit reads as light: NOT WITHIN 5 PERCENT, with the flags LOW PRECISION and MASS AT AN END OF THE RANGE.

At PLAN the driver was run inside the containment. At full scale it refuses an archive with another hash and a copy that differs from the archive or holds another file, and queues nothing while the gates are closed. Its trial at a reduced scale (the pilot and parts F and D on boxes of 6⁴, a few hundred sweeps) reads no gate and writes to its own folder; the readers set its files aside, or report no readable pilot, since they are outside the sizes of the plan. The six gate runs of § 3 were made once at their full size and the build gate was OPEN, the fresh runs scattering 1.5 to 1.9 times as much as the kept ones. They are made again at the go.

### 8. The cut order and the amendments

If the fixed-work test that opens the go projects more than 48 hours at the caps, jobs are cut in this order before the launch, by the driver's own two options, which take no other cut, and the review lists them: the third run of each core of part D (two runs a core remain); then part F on 24⁴ as a whole (that size is NOT RUN). The driver records the hashes of the two scripts at every call. Any change after this plan is frozen is a dated amendment below, with what was already seen when it was written.

### 9. The audits of this plan (2026-12-27)

Independent AI agents read this plan and its scripts before any run, each with a neutral brief: one for the numbers and four, in turn, for the design of its first four forms. The design audits fed the readers made inputs. The first three each found words returned for causes they did not name, and the plan changed its shape twice; the fourth confirmed the gates, the counts, the sources and the words of part F against the code and found the defects of the last three rows.

| Finding | Change |
| --- | --- |
| first and second form: the reader took the squared mean axis and its error from a print of five decimals, so a rounding step of the print on the side of light was read as two states | no printed error is used; the axis is read from `V*m2`; six independent runs at a coupling are compared with each other |
| a start decaying as one over the sweeps was read as two states; a band on each start then read the scatter of the lower start as relaxing | the rule on staying of § 6, on the higher and the lower start separately, with the limit it has |
| second and third form: words for "two states", "light" and "a line" rested on fixed levels of the axis; a weak line counted as light and gave a force of 1.07 as "the force just below the border"; a real pair under those levels could not be returned; a scan that held the border was read as having missed it | § 6 uses no level and draws no conclusion on the border: the words say whether the starts are apart or together, the force is printed at every coupling, and none is selected |
| second form: the block errors that `dual4d.c` prints are too small to carry the rules for seeds, loop and mass | three runs a core; every error is their spread |
| third form: the four waves are correlated, and the interval on the fitted mass from their separate errors held the true mass in about a third of the cases the audit simulated | the mass is fitted to each run by itself and its error is the spread of those masses |
| the fit of the mass alone takes up the strength of the loop; a mass under the range, large errors and a fourth wave lost in noise passed or failed for the wrong cause | the free fit as a print; FILLED in every run; the end of the range as a flag; what WITHIN 5 PERCENT does not exclude |
| the gate of part D rested on one fresh number of the script; excess scatter could open the build gate | the build gate of § 3, with its limit on the scatter of the fresh runs |
| all runs of part D start from an empty box with one thermalization | three thermalizations a core |
| the gates and the cut were applied by hand; the cut order had no option; a summary file the kit ships could be taken for a script's output; a crashed script was counted by its lines; the last line of a script was counted as a check; files with another T, B, R, coupling or size were accepted; a printed ratio under zero was not read; the archive was checked at the first unpacking only | the driver reads the gates and the cut and has the two options of § 8; the shipped summary is taken out of the copy; NOT RUN from the exit code and a traceback; the last line skipped; files checked against their names and the sizes of the plan; the pattern takes a sign; the archive and its copy are checked at every call |
| fourth form: a "smallest mass with its error" chosen among the cores without the flag of low precision selects triples that agree by chance, with a shifted mass and an understated error | no mass is selected; C-7 prints what the error of three runs is worth, and § 6 says so |
| fourth form: the word for "not within 5 percent" tested the loop of a weighted fit, while another loop could lie within 5 percent at every wave | the fit minimizes the largest deviation itself, so the word is exact; no weight enters |
| fourth form: the force at a coupling where the starts are apart averaged the two groups; one run printed a scatter of zero; ties at a threshold fell either way; "ended" was written of averages and "did not fall" of separate chains; "response" named two quantities | the force of each start; no scatter for one run; ties by the plan's own words; § 6 reworded |
| on each form the text and the scripts differed in a number of places | each corrected in the text or in the scripts |

A last check compared this text with the two scripts line by line, and each difference it found was corrected in the text or in the scripts. Those last corrections were checked by the controls and by trials of the driver, not by a further audit.
