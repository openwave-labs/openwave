# m5_87: which sign of a full turn the sum chooses

The plan is [`m5_87_task_details.md`](../../tasks/m5_87_task_details.md). These are its programs.

```bash
python3 check87.py                    # half a minute
python3 mutate87.py programs          # can each of those lines fail? JOBS=8 for eight at a time
python3 record87.py expect SEED
python3 record87.py run SEED OUT      # about a quarter of an hour on one thread
python3 record87.py read OUT          # exit code 0 only if every group is MET
python3 mutate87.py reader OUT
python3 signs87.py L=4 waves=6        # one run: signs at random, three families, one second
```

| File | Lines | What it holds |
| --- | --- | --- |
| `signs87.c` | 84 | the sum over the signs, one link at a time, with the exact change of the determinant, for both kinds of waves |
| `signs87.py` | 216 | boxes, starts, the runs, and the reading of a full turn on the lowest waves |
| `record87.py` | 172 | what the integer draws, the runs, the reader with its bars |
| `check87.py` | 126 | the programs against other routes to the same numbers |
| `mutate87.py` | 183 | spoils the programs and the records and asks for a red line |

Everything is in units of the cell. They need a C compiler, numpy and scipy.
