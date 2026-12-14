# MANIFEST

## Files read (by me, through tools)

- `TASK.md`
- `py`: the interpreter wrapper, read before running it
- `.room.sb`: the sandbox profile named by `py`, read to see what it does
- `results.json`: read back after the run to check its format
- `solve.py`, `REPORT.md`, `MANIFEST.md`: my own files

There were no outside reads by me. Only one directory listing was done, and it was of
this directory.

## Loaded without being asked for

Running `./py solve.py` makes the interpreter load the Python 3.12 standard library
and the `numpy` and `scipy` packages, plus their compiled libraries and system
libraries, from the interpreter's own environment outside this directory. The sandbox
profile allows these reads. I did not open or inspect any of those files.

## Files written

- `REPORT.md`
- `MANIFEST.md`
- `solve.py`
- `results.json`
- `d_series.json`

## Versions (printed by `solve.py`)

- Python 3.12.14 (run with `-S`, no site processing)
- numpy 2.5.3
- scipy 1.18.1
- `sympy` and `mpmath` were not used.

## Prior-knowledge statement

I recognise the general type of system: a lattice U(1) gauge field coupled to a
nonrelativistic two-component (CP^1-like) Schroedinger field with a contact
interaction. It has Gauss's law and a uniform background charge set by `rho_bar`. It
is a lattice "gauged Gross-Pitaevskii" model, and its small-amplitude density mode is
expected to be a gapped, plasma-like Bogoliubov mode. I do not recognise this specific
preparation, these parameter values, or this exact stepping scheme as coming from any
particular source.

I did not recall any value of `omega_hat` from memory. The only reference value,
`omega_lin = 0.519214719...`, I derived myself in this session by linearising the
given equations (see `REPORT.md`) before looking at the result.
