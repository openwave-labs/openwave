"""M13.1, a reading made after G6 and deciding nothing: where the remaining differences come from.

The author's scripts at commit e627fb6 (verify_p264.py line 303, verify_p268.py line 237) start every
radial integral at r = 1e-3, not at 0, and form the energy as the sum of the positive terms. This
script takes the solver room's saved profiles and computes what each output loses on [0, 1e-3], then
sets it beside the difference G6 found. It uses the leading behavior at the origin,
F = pi - a r, w = w0, s = b r^2, whose next corrections are of relative order 1e-6:

    lost N   = (2 / (3 pi)) a^3 q^3               lost T1 = 2 pi a^2 q^3
    lost T2  = (8 pi / 3) m^2 q^3                 lost T4 = 2 pi M^2 w0^2 q^3 / 3
    lost E   = lost T1 + lost T2 + lost T4        lost I_b = (16 pi / 3) b^2 q^3        q = 1e-3

For K it repeats the author's quadrature (verify_p264.py lines 303 to 365: the same radial nodes from
1e-3 to 20, trapezoids on 1200 points of k from 1e-3 to 30, the same kernel) on the solver room's w.
The author's code is not run and not imported.

Usage, from the repository root, after unpacking returns/solver/profiles.json.gz (gunzip -k):
    python3 openwave/xperiments/m13_emergence/research/scripts/m13_1_core_reading.py
Writes research/data/m13_1_core_reading.json.
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline

HERE = Path(__file__).resolve().parent
PROFILES = HERE.parent / "m13_1" / "returns" / "solver" / "profiles.json"
G6 = HERE.parent / "data" / "m13_1_g6_compare.json"
OUT = HERE.parent / "data" / "m13_1_core_reading.json"
Q, M2 = 1e-3, 3.0
r = 20.0 * (np.arange(4001) / 4000) ** 2


def lost(p, m):
    a, w0 = -p["dF"][0], p["w"][0]
    t1, t2 = 2 * math.pi * a**2 * Q**3, 8 * math.pi / 3 * m**2 * Q**3
    t4 = 2 * math.pi * M2 * w0**2 * Q**3 / 3
    return {"N": 2 / (3 * math.pi) * a**3 * Q**3, "T1": t1, "E": t1 + t2 + t4}


def author_quadrature_k(p):
    edges = np.geomspace(Q, 20.0, 201)
    x, wx = np.polynomial.legendre.leggauss(8)
    half = 0.5 * np.diff(edges)[:, None]
    rq = (0.5 * (edges[:-1] + edges[1:])[:, None] + half * x).ravel()
    wq = (half * wx).ravel()
    w = CubicHermiteSpline(r, p["w"], p["dw"])(rq)
    k = np.linspace(1e-3, 30.0, 1200)
    what = 4 * math.pi * (np.sin(np.outer(k, rq)) / k[:, None]) @ (rq * w * wq)
    kernel = (16 * k**4 + 60 * k**2 * M2 + 60 * M2**2) / (15 * (k**2 + M2))
    return float(np.trapezoid(k**2 * kernel * what**2, k) / (2 * math.pi**2))


def main():
    raw = json.loads(PROFILES.read_text())
    prof = {s: {k: np.array(v, float) for k, v in raw[s].items()} for s in "AB"}
    g6 = json.loads(G6.read_text())["outputs"]
    la, lb = lost(prof["A"], 1.0), lost(prof["B"], 0.0)
    b = prof["A"]["s"][20] / r[20] ** 2
    la["I_b"] = 16 * math.pi / 3 * b**2 * Q**3
    rows = {}
    for name, value in (("A E", la["E"]), ("A I_b", la["I_b"]), ("B E", lb["E"]), ("B T1", lb["T1"])):
        found = float(g6[name]["solver"]["value"]) - float(g6[name]["author"])
        rows[name] = {"found": found, "lost_on_0_to_1e-3": value, "ratio": found / value}
    kq = author_quadrature_k(prof["B"])
    ka = float(g6["B K"]["author"])
    out = {
        "decides": "nothing: a reading made after G6",
        "differences_solver_minus_author": rows,
        "N_missing": {"A": la["N"], "B": lb["N"]},
        "N_missing_stated_by_the_author": {"A": 1.1917638764735727e-08, "B": 1.0377949277717846e-08},
        "K": {
            "solver_room_w_through_the_author_quadrature": kq,
            "author": ka,
            "relative_difference": abs(kq - ka) / ka,
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
