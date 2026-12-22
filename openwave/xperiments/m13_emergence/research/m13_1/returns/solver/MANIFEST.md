# MANIFEST

## Files read

* In this directory: `TASK.md`, `py`, `.room.sb`, and files made here (`results.json` and
  `profiles.json`, read back by `check_outputs.py`).
* Outside this directory: no data, notes or other source was opened deliberately. `./py` loaded the
  Python standard library and the packages below from `[interpreter install path redacted]`, plus system
  libraries. Directory listings of this directory also showed the `..` entry (its date and size only).
* Loaded without being asked for: the agent session's own instructions and context (tool descriptions,
  working directory, platform, date, account and commit-attribution notes). None of it concerns this
  problem. The shell may also have loaded the user's shell profile; its content was not shown.
* No network access.

## Files written

`solve.py`, `results.json`, `profiles.json`, `REPORT.md`, `MANIFEST.md`, and in addition
`levels.txt` (full log of `solve.py`), `check_equations.py` (symbolic check), `check_outputs.py`
(check of the two JSON files), `ver.py` (scratch, prints versions).

## Versions

Python 3.12.14 (Clang 21.1.8, macOS), numpy 2.5.3, scipy 1.18.1, sympy 1.14.0, mpmath 1.3.0
(mpmath was imported only to print its version and by sympy).

## Prior knowledge

* The system is recognized: it is the Skyrme model with the quartic term replaced by an omega-meson
  field coupled to the baryon density (Adkins and Nappi, 1984), in the hedgehog form. `N` is the baryon
  number, and `I_a`, `I_b` look like parts of a rotational moment of inertia.
* The particular parameter sets (`M = sqrt(3)`, `g = 15`, `m = 1` or `0`) are not recognized.
* General facts known beforehand: `N = 1` for these boundary conditions, the scaling (Derrick) argument
  behind R2, and `F ~ 1/r^2` for `m = 0`. No requested value other than `N` was recalled from memory
  before computing.
* Author: a Claude model (Opus 5.6) running as an agent.
