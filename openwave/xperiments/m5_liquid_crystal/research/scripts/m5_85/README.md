# m5_85: Coulomb's field from a wrong start; the cost of opening a charge at the fine spacing

The plan is [`m5_85_task_details.md`](../../tasks/m5_85_task_details.md). These are its programs. They stand on `eq17.c`, `eq17.py`, `radial17.py` and `rows17.py` in [`../m5_82/`](../m5_82/), and stop if one of these is not the file that was merged with M5.82.

```bash
python3 check85.py                    # three minutes on two cores
JOBS=4 python3 mutate85.py programs   # can each of those lines fail?
python3 record85.py expect SEED
python3 record85.py run SEED OUT      # about half an hour on ten threads
python3 record85.py read OUT          # exit code 0 only if every group is MET
python3 mutate85.py reader OUT
```

| File | Lines | What it holds |
| --- | --- | --- |
| `far85.py` | 190 | Maxwell in a grounded cube; charges started from a wrong field; what they are compared with |
| `exits85.py` | 102 | a charge that leaves a box, and the reader that says why it cannot read a surface |
| `record85.py` | 387 | what the integer draws, the runs, the reader with its bars |
| `check85.py` | 212 | the programs against other routes to the same numbers |
| `mutate85.py` | 475 | spoils the programs and the records and asks for a red line |

Lengths in a, times in a/c, energies in c4/a, as in M5.82. They need a C compiler, NumPy 2 and SciPy.
