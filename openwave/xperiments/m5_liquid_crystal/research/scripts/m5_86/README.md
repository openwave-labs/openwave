# m5_86: half-turn lines from disorder, against a polar control

The plan is [`m5_86_task_details.md`](../../tasks/m5_86_task_details.md). These are its programs. They stand on `eq17.c`, `eq17.py`, `radial17.py` and `rows17.py` in [`../m5_82/`](../m5_82/).

```bash
python3 check86.py                    # seconds
python3 mutate86.py programs          # can each of those lines fail? two minutes
python3 record86.py expect SEED
python3 record86.py run SEED OUT      # about ten minutes on two cores
python3 record86.py read OUT          # exit code 0 only if the word is MET
python3 mutate86.py reader OUT
```

| File | Lines | What it holds |
| --- | --- | --- |
| `quench86.py` | 116 | the action cooled from disorder, the reader of half-turn lines |
| `polar86.py` | 85 | the control: a vector field with a connection of its own, cooled in the same way |
| `record86.py` | 235 | what the integer draws, the runs, the reader with its bars |
| `check86.py` | 220 | the programs against other routes to the same numbers |
| `mutate86.py` | 393 | spoils the programs and the records and asks for a red line |
| `beside86.py` | 205 | not pinned and not scored, added with the results: what the review of the plan asked to see beside the bars |

Lengths in a, times in a/c, energies in c4/a, as in M5.82. They need a C compiler, NumPy 2 and SciPy.
