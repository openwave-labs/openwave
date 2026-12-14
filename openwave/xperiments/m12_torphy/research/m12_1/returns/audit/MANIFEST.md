# MANIFEST

## Files read (all inside this directory)

| File | How |
| --- | --- |
| `TASK_AUDIT.md` | read in full |
| `py` | read in full, to see which interpreter it runs |
| `solve.py`, `REPORT.md` | written by me; `REPORT.md` was re-read in part before I edited it |
| `results.json`, `d_series.json` | printed and parsed after my run; parsed by `audit/compare.py` |
| `solver/solve.py` | read in full; imported as a module by `audit/drift.py` (its `main` was not run) |
| `solver/results.json` | read in full; parsed by `audit/compare.py` |
| `solver/d_series.json` | parsed by `audit/compare.py` (not displayed) |
| `audit/compare.py`, `audit/drift.py` | written by me |

The directory listing (`ls -la`) showed `.room.sb`, which I did not open.

Loaded without being asked: the interpreter `./py` loads the Python standard library and `numpy` / `scipy` from its
environment outside this directory (the sandbox wrapper's own configuration). I did not read any of those files
myself. **I made no outside reads on purpose and know of none by accident.**

## First opening of `solver/`

2026-12-14 11:33:56 EST (16:33:56 UTC), with `ls -laR solver`. Before that, `solve.py`, `results.json`,
`d_series.json` and the step-one part of `REPORT.md` were saved (the last step-one write was at 11:33:55 EST). I did not
change any of those three output files afterwards.

## Interpreter and libraries

Python 3.12.14 (Clang 21.1.8), numpy 2.5.3, scipy 1.18.1, sympy 1.14.0, mpmath 1.3.0, all run via `./py`.

## Prior knowledge

I recognize the system in general terms: a lattice Abelian-Higgs / gauged two-component nonlinear Schroedinger system
with compact link variables in temporal gauge, and a Strang-type split-step scheme. In the linear regime its
longitudinal mode is the gapped plasma / Bogoliubov mode. I do not recognize this specific preparation. I did not
recall any value of `omega_hat` from memory. The only number I had before the run was my own linearized dispersion
`omega^2 = kappa^2 s^4 + 2 kappa rho0 (lambda s^2 + q^2)`, derived in this session and written into `REPORT.md` before
the run (it evaluates to 0.5192147).
