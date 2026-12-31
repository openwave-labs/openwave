# m5_82: runs on a charge axis with a connection of its own

The plan, with the action, the bars and the words, is [`m5_82_task_details.md`](../../tasks/m5_82_task_details.md). These are its programs.

```bash
python3 check17.py                                  # the programs against other routes, one minute
python3 mutate17.py programs                        # can each line fail? forty minutes on two cores
python3 record17.py run OUT                         # part A, about five core-hours; a finished job is not repeated
python3 record17.py read OUT --json OUT/lines.json  # its bars; exit code 0 only if every row is MET
python3 mutate17.py reader OUT                      # can each line of that reader fail, and does it refuse records that are not whole?
python3 blind17.py SEED --json blind.json           # part B, for the integer that the maintainers name
```

Needs Python 3.10 or later, NumPy 2, SciPy, and a C compiler: `CC=gcc-14` names one, otherwise gcc, cc and clang are tried, with and without OpenMP. `OMP_NUM_THREADS` sets the number of threads. The results do not depend on it beyond rounding. No network. The programs write into a temporary folder of their own and to the paths on the command line.

| File | Lines | What it holds |
| --- | --- | --- |
| `eq17.c` | 532 | the lattice action, its forces, leapfrog, Gauss's law, free faces, friction |
| `eq17.py` | 547 | boxes, starts, relaxation, moving a field, the degree of a closed surface, the energy outside a box |
| `radial17.py` | 142 | the ball and the straight half-turn line as radial equations |
| `rows17.py` | 466 | the runs: ring, exit, shake, pair, tail, throw, release |
| `class17.py` | 136 | the class of a full turn of the axes |
| `light17.py` | 81 | one pulse; two that cross |
| `two_body17.py` | 75 | two charges on a line in classical electrodynamics |
| `blind17.py` | 365 | part B: draws the settings from an integer, prints expectation and bar, runs |
| `record17.py` | 442 | part A: the jobs and the reader with its bars |
| `check17.py` | 233 | the programs against other routes to the same numbers |
| `mutate17.py` | 583 | spoils the programs and the records and asks for a red line |

Units: lengths in a = (c4/C)^(1/4), times in a/c, energies in c4/a. One charge at rest has 32.04 (31.97 on these spacings); two at the distance d have 16 pi c4/d between them.
