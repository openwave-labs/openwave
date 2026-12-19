"""M5.32: the tracked summaries of the two record files that are kept local-only.

Two records of M5.32 are larger than the repository's 1 MB cap on committed files (dev_docs/utils/check_file_size.py),
and neither fits under it by a compact rewrite alone:

    data/m5_32_r31_s1.json   R31, written by m5_32_r31_s1_run.py (controls, center, sweep, second, collect)
    data/m5_32_r18_1.json    R18-1, written by m5_32_r18_1_radial.py (scan, then collect)

Both are gitignored and stay on the working machine, where the scripts that read them find them unchanged
(m5_32_r31_s1_audit.py, m5_32_r32_strands.py, m5_32_r18_1_audit.py). A clone rebuilds them by running the producing
script, as it rebuilds the local-only arrays.

This script writes the tracked files from the local records:

    data/m5_32_r31_s1_summary.json   every top-level key of the record except `rows`
                                     (task, controls, center, points, second, collect)
    data/m5_32_r31_s1_rows.json      `rows`: every relaxation with all of its keys except `chunks`
                                     (the per-chunk history of the descent; the end state `final` is kept)
    data/m5_32_r18_1_summary.json    the record with `trace` (the per-iteration history) left out of each run's
                                     `descent`; every other key of every run and every other top-level key is kept

Nothing is recomputed, rounded or renamed: each value in a tracked file is the record's value, and the keys keep
the record's order. Each tracked file opens with an `_about` key that names its source and what was left out.

usage: python3 m5_32_local_records.py write     # write the three tracked files from the local records
       python3 m5_32_local_records.py check     # exit 1 unless each tracked file equals that subset of its record
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def about(source: str, left_out: str, rebuild: str) -> dict:
    return {
        "source": f"data/{source} (local-only, gitignored: larger than the 1 MB cap on committed files)",
        "left_out": left_out,
        "rebuild_the_source": rebuild,
        "written_by": "scripts/m5_32_local_records.py write",
    }


def r31_summary(rec: dict) -> dict:
    out = {"_about": about("m5_32_r31_s1.json", "`rows` (tracked without their descent histories in m5_32_r31_s1_rows.json)",
                           "scripts/m5_32_r31_s1_run.py, modes controls, center, sweep, second, collect")}
    out.update({k: v for k, v in rec.items() if k != "rows"})
    return out


def r31_rows(rec: dict) -> dict:
    return {
        "_about": about("m5_32_r31_s1.json", "`chunks` of every row (the per-chunk history of the descent) and every top-level "
                        "key other than `rows` (tracked in m5_32_r31_s1_summary.json)",
                        "scripts/m5_32_r31_s1_run.py, modes controls, center, sweep, second, collect"),
        "rows": {tag: {k: v for k, v in row.items() if k != "chunks"} for tag, row in rec["rows"].items()},
    }


def r18_summary(rec: dict) -> dict:
    out = {"_about": about("m5_32_r18_1.json", "`trace` of every run's `descent` (the per-iteration history)",
                           "scripts/m5_32_r18_1_radial.py scan, then collect")}
    for k, v in rec.items():
        if k == "runs":
            out[k] = {tag: {kk: ({dk: dv for dk, dv in vv.items() if dk != "trace"} if kk == "descent" else vv)
                            for kk, vv in run.items()} for tag, run in v.items()}
        else:
            out[k] = v
    return out


TRACKED = [
    ("m5_32_r31_s1.json", "m5_32_r31_s1_summary.json", r31_summary),
    ("m5_32_r31_s1.json", "m5_32_r31_s1_rows.json", r31_rows),
    ("m5_32_r18_1.json", "m5_32_r18_1_summary.json", r18_summary),
]


def same(x, y) -> bool:
    """Equality that keeps key order and treats NaN as equal to NaN."""
    if isinstance(x, dict):
        return isinstance(y, dict) and list(x) == list(y) and all(same(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return isinstance(y, list) and len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
        return True
    return type(x) is type(y) and x == y


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["write", "check"])
    args = ap.parse_args()
    bad = 0
    for source, target, build in TRACKED:
        src = os.path.join(DATA, source)
        if not os.path.exists(src):
            print(f"MISSING local record data/{source}: rebuild it with its producing script first")
            bad += 1
            continue
        want = build(json.load(open(src, encoding="utf-8")))
        dst = os.path.join(DATA, target)
        if args.mode == "write":
            with open(dst, "w", encoding="utf-8") as f:
                f.write(json.dumps(want, separators=(",", ":")) + "\n")
            print(f"wrote data/{target}: {os.path.getsize(dst)} bytes")
        else:
            ok = os.path.exists(dst) and same(json.load(open(dst, encoding="utf-8")), want)
            print(f"{'OK      ' if ok else 'MISMATCH'} data/{target}")
            bad += 0 if ok else 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
