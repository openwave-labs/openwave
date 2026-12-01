"""M5.63 S40.13, the print of the box: the four rows in the half-boxes 9 and 18 (plan section S40.13 of
m5_63_task_details.md), one row per process, single thread.

Each row is the tilted J line of S40.2 at delta 0.4, spacing 0.3, eps 0.1 (T-...) or its untilted twin (R-...), in a
cube of half-width H = 9 (N 61) or 18 (N 121) with a node on the axis; the seed is m5_63_s_seeds.row_seed on that grid
(the tilt's factor cos^2(pi x / 2H) stretches with the box, its width 5 across the line is fixed, the outer shell held
at the untilted analytic line). Faces, optimizer, end rule and continuation are those of the rows T of S40.2: the
continuation of S40.3 in m5_63_s40_run.run_cont, called unchanged (six components).

    --row NAME --deadline EPOCH    run (or resume) one row
    --list                         the rows
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_e_run as RUN  # noqa: E402
import m5_63_s40_run as RUN40  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

H_SPACING = 0.3
WORK = RUN40.WORK / "box"
ROWS_DIR = WORK / "rows"


def build_rows():
    """In the queue order of S40.13."""
    R = {}
    for name, H, eps in (("T-J40-030-a-H18", 18.0, 0.1), ("T-J40-030-a-H09", 9.0, 0.1), ("R-J40-030-H18", 18.0, 0.0), ("R-J40-030-H09", 9.0, 0.0)):
        R[name] = dict(kind="T" if eps else "R", cls="J", delta=0.4, h=H_SPACING, eps=eps, step="six", half=H)
    return R


ROWS = build_rows()


def do_row(name, deadline):
    spec = ROWS[name]
    ef = ROWS_DIR / f"{name}.end.json"
    e = RUN40.read_end(ef)
    if e is not None and e.get("end") in RUN40.ENDED:
        print("already ended:", e["end"])
        return
    work = ROWS_DIR / name
    log = RUN.make_logger(work / "log.txt")
    log(f"starts {name} {json.dumps(spec)} deadline {deadline:.0f}")
    x = S.grid(H_SPACING, spec["half"])
    seed = S.row_seed(x, spec["delta"], spec["cls"], spec["eps"])
    d = RUN40.run_cont(name, spec, deadline, log, work, seed, x)
    RUN40.write_end(ef, d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row")
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k, v in ROWS.items():
            print(k, v, "N", len(S.grid(H_SPACING, v["half"])))
        return
    if a.row:
        assert a.deadline is not None, "--deadline EPOCH is required"
        do_row(a.row, a.deadline)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
