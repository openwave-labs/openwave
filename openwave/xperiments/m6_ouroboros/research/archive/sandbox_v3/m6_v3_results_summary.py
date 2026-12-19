"""M6 sandbox v3: the tracked summary of the results file that is kept local-only.

../plots/m6_v3_chaoiton_results.json (written by m6_v3_chaoiton.py) is larger than the repository's 1 MB cap on
committed files (dev_docs/utils/check_file_size.py), because each solution carries its radial profiles `r`, `a`
and `b` as text. It is gitignored and stays on the working machine; a clone rebuilds it with m6_v3_chaoiton.py.

This script writes ../plots/m6_v3_chaoiton_results_summary.json: every solution of `calibration` and `neutral`
with all of its keys except those three profiles. Nothing is recomputed, rounded or renamed.

usage: python3 m6_v3_results_summary.py write     # write the tracked summary from the local results file
       python3 m6_v3_results_summary.py check     # exit 1 unless the tracked summary equals that subset
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PLOTS = Path(__file__).resolve().parent.parent / "plots"
SOURCE = PLOTS / "m6_v3_chaoiton_results.json"
TARGET = PLOTS / "m6_v3_chaoiton_results_summary.json"
PROFILES = ("r", "a", "b")


def build(rec: dict) -> dict:
    out = {"_about": {
        "source": "archive/plots/m6_v3_chaoiton_results.json (local-only, gitignored: larger than the 1 MB cap on committed files)",
        "left_out": "the radial profiles `r`, `a` and `b` of every solution",
        "rebuild_the_source": "archive/sandbox_v3/m6_v3_chaoiton.py",
        "written_by": "archive/sandbox_v3/m6_v3_results_summary.py write",
    }}
    out.update({group: [{k: v for k, v in sol.items() if k not in PROFILES} for sol in sols] for group, sols in rec.items()})
    return out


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
    mode = sys.argv[1] if len(sys.argv) == 2 else ""
    if mode not in ("write", "check"):
        print(__doc__)
        return 2
    if not SOURCE.exists():
        print(f"MISSING local results file {SOURCE.name}: rebuild it with m6_v3_chaoiton.py first")
        return 1
    want = build(json.loads(SOURCE.read_text(encoding="utf-8")))
    if mode == "write":
        TARGET.write_text(json.dumps(want, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {TARGET.name}: {TARGET.stat().st_size} bytes")
        return 0
    ok = TARGET.exists() and same(json.loads(TARGET.read_text(encoding="utf-8")), want)
    print(f"{'OK      ' if ok else 'MISMATCH'} {TARGET.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
