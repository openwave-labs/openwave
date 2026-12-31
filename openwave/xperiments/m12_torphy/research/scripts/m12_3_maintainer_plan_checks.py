"""M12.3, the maintainers' checks at the review of the registration (pull request #869).

Written by an AI agent working for the maintainers, from the task page
(tasks/m12_3_task_details.md), the canonical page (m12_theory_canonical.md) and the wire format
of the author's README. Nothing of the author's code is imported or run, and no step, substep or
derivative of the model is applied to any state.

Three parts:

  1. The page. The digest table of section 8 against the inventory of the canonical page, the
     pins, the schedule arithmetic of section 7 and the site count of section 5.
  2. One cube. The largest degree that one cube of eight unit quaternions can carry when every
     edge of the cube meets the edge certificate of section 4 (dot above sqrt(3)/2), and when it
     only meets the solver's chart (dot above 0.6). A numerical search from random starts on a
     cube made here: a search, not a proof.
  3. The two rest states (only with --folder). Static readings of rest_18.bin and rest_24.bin,
     the two files that the plan does not reserve, set beside the author's time-zero receipt
     (inputs/static.json, read as text): the steepest link, the total degree, B5, B7, A5 and
     the half radius of the absolute charge, from a charge map integrated here.

The six reserved input files (inputs/C-R_*.bin, C-A_*.bin, F_*.bin) are never opened.

  python3 m12_3_maintainer_plan_checks.py
  python3 m12_3_maintainer_plan_checks.py --folder <m12_v2>

<m12_v2> is the folder openwave/m12_v2 of fiedorowiczsz-eng/torus-physics at commit
34a0142595295b6cef38762e62ab3faedf780d79. The recorded output is
data/m12_3_maintainer_plan_checks.txt.
"""

import argparse
import hashlib
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

RESEARCH = Path(__file__).resolve().parent.parent
REST_PINS = {
    18: "994ff5da3893fd65e9cada617cdafcf7b615b4718f58065249d35e340121840c",
    24: "49ba5ef9d95af072b0b077c401d41802c33cd60e33d17114787786766614cdae",
}
ENGINE = "7641caddc1433788650543033de7fcb9d2f00238ca84da4905b7bd7af9ed6f98"
MANIFEST = "fe7b8afa7407a9bd73b3d4a4174e8ee636123f1ed09ed5f9882408220b080684"
COMMIT = "34a0142595295b6cef38762e62ab3faedf780d79"

results = []


def line(name, passed, detail=""):
    results.append(bool(passed))
    print(("ok   " if passed else "FAIL ") + name + (" | " + detail if detail else ""))


def note(text):
    print("     " + text)


# ---------------------------------------------------------------- part 1: the page


def page_checks():
    page = (RESEARCH / "tasks" / "m12_3_task_details.md").read_text(encoding="utf-8")
    canon = (RESEARCH / "m12_theory_canonical.md").read_text(encoding="utf-8")
    table = dict(re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", page))
    inventory = {m[1]: m[0] for m in re.findall(r"^([0-9a-f]{64})  (\S+)$", canon, flags=re.M)}
    line(
        "section 8: 23 digests, equal to the inventory of the canonical page name by name",
        len(table) == 23 and table == inventory,
        f"{len(table)} rows, {len(inventory)} lines",
    )
    altered = dict(table)
    first = sorted(altered)[0]
    altered[first] = ("0" if altered[first][0] != "0" else "1") + altered[first][1:]
    line("armed: one altered digit of one digest is seen", altered != inventory)
    for name, value in (("solver", ENGINE), ("inventory file", MANIFEST), ("commit", COMMIT)):
        line(
            f"pin of the {name}: on the plan and on the canonical page",
            value in page and value in canon,
        )
    primary = sum(2 * (round(2 * n / 0.01) + round(2 * n / 0.005)) for n in (18, 24))
    free = sum(round(n / 0.01) for n in (18, 24))
    line(
        "section 7: 50,400 primary and 4,200 free steps",
        (primary, free) == (50400, 4200),
        f"{primary}, {free}",
    )
    frames = {n: 4 * (4 * n + 1) + (2 * n + 1) + 2 * 2 for n in (18, 24)}
    line("section 7: 774 frames over 14 runs", sum(frames.values()) == 774, str(frames))
    size = sum(frames[n] * 128 * n**3 for n in (18, 24))
    line("section 7: 1,028,920,320 bytes", size == 1028920320, str(size))
    hours = ((2 * (3600 + 7200) + 1800) * 0.06 + (2 * (4800 + 9600) + 2400) * 0.15) / 3600
    note(f"section 7: evolution at 0.06 and 0.15 s per step comes to {hours:.2f} CPU hours")
    ball = sum(
        1
        for v in itertools.product(range(-5, 6), repeat=3)
        if v[0] ** 2 + v[1] ** 2 + v[2] ** 2 <= 25
    )
    share = 100 * ball / 18**3
    line(
        "section 5: 515 sites in the closed ball of radius 5, at most 8.84 percent",
        ball == 515 and 8.8 < share <= 8.84,
        f"{ball}, {share:.3f}",
    )
    shell = sum(
        1
        for v in itertools.product(range(-2, 3), repeat=3)
        if v[0] ** 2 + v[1] ** 2 + v[2] ** 2 <= 3
    )
    line(
        "27 sites lie within sqrt(3) of a center (the shells below radius 2)",
        shell == 27,
        str(shell),
    )


# ---------------------------------------------------------------- the charge of a tetrahedron


def quadrature(order):
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = 0.5 * (x + 1), 0.5 * w
    s, t, v = np.meshgrid(x, x, x, indexing="ij")
    weight = (w[:, None, None] * w[None, :, None] * w[None, None, :]) * 6 * s * (1 - s)
    lam = np.stack([s * t, s * (1 - t), (1 - s) * v, (1 - s) * (1 - v)], -1)
    return lam.reshape(-1, 4), weight.ravel()


def paths():
    """The 24 three-edge paths of a cube: four body diagonals, six orders of the axes each."""
    out = []
    for b, c in itertools.product((0, 1), repeat=2):
        start = np.array([0, b, c])
        step = np.array([1, 1 - 2 * b, 1 - 2 * c])
        for order in itertools.permutations(range(3)):
            corner = [start.copy()]
            for axis in order:
                nxt = corner[-1].copy()
                nxt[axis] += step[axis]
                corner.append(nxt)
            inversions = sum(order[i] > order[j] for i in range(3) for j in range(i + 1, 3))
            sign = (-1) ** inversions * int(np.prod(step))
            out.append(([tuple(int(x) for x in v) for v in corner], sign))
    return out


PATHS = paths()
CORNER = {v: i for i, v in enumerate(itertools.product((0, 1), repeat=3))}
EDGES = [
    (CORNER[v], CORNER[tuple(np.add(v, e))])
    for v in CORNER
    for e in np.eye(3, dtype=int)
    if max(np.add(v, e)) <= 1
]


def cube_degree(corners, lam, weight):
    """Degree of one cube: the image volume on the unit 3-sphere over 2 pi^2, four triangulations."""
    total = 0.0
    for path, sign in PATHS:
        u = np.array([corners[CORNER[v]] for v in path])
        y = lam @ u
        total += sign * np.linalg.det(u) * np.sum(weight / np.sum(y * y, -1) ** 2) / 6
    return total / 4 / (2 * math.pi**2)


def flat_cube(edge):
    c = np.array([[1.0, edge * a, edge * b, edge * d] for a, b, d in CORNER])
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def cube_search():
    lam, weight = quadrature(10)
    edge = 1e-2
    small = cube_degree(flat_cube(edge), lam, weight)
    line(
        "armed: a small flat cube carries edge^3 / (2 pi^2)",
        abs(small / (edge**3 / (2 * math.pi**2)) - 1) < 1e-3,
        f"ratio {small / (edge**3 / (2 * math.pi**2)):.6f}",
    )
    mirror = flat_cube(edge)
    mirror[:, 3] *= -1
    line(
        "armed: the mirrored cube carries the negative",
        abs(cube_degree(mirror, lam, weight) + small) < 1e-12,
    )

    def unit(x):
        c = x.reshape(8, 4)
        return c / np.linalg.norm(c, axis=1, keepdims=True)

    rng = np.random.default_rng(869)
    found = {}
    for name, floor in (
        ("edge certificate, dot above sqrt(3)/2", math.sqrt(3) / 2),
        ("chart, dot above 0.6", 0.6),
    ):
        constraints = [
            {"type": "ineq", "fun": (lambda x, i=i, j=j: unit(x)[i] @ unit(x)[j] - floor)}
            for i, j in EDGES
        ]
        best = 0.0
        for _ in range(40):
            start = flat_cube(math.tan(math.acos(floor)) * rng.uniform(0.6, 0.98))
            start = start + 0.02 * rng.standard_normal((8, 4))
            res = minimize(
                lambda x: -cube_degree(unit(x), lam, weight),
                start.ravel(),
                constraints=constraints,
                method="SLSQP",
                options={"maxiter": 300, "ftol": 1e-12},
            )
            c = unit(res.x)
            if min(c[i] @ c[j] for i, j in EDGES) >= floor - 1e-9:
                best = max(best, cube_degree(c, lam, weight))
        found[name] = best
        note(
            f"{name}: largest cube degree found {best:.5f}; 27 cubes hold at most {27 * best:.3f}"
        )
    certificate, chart = found.values()
    line(
        "under the edge certificate 27 cubes stay below the 0.5 that a half radius below 2 needs",
        27 * certificate < 0.5,
        f"{27 * certificate:.3f}",
    )
    line("under the chart alone they do not", 27 * chart > 0.5, f"{27 * chart:.3f}")


# ---------------------------------------------------------------- part 3: the two rest states


def charge_map(u, lam, weight):
    """Degree per cube. Cube i has the corners u[i - 1 + d], d in {0, 1}^3: centered on primal site i."""
    n = u.shape[0]
    total = np.zeros((n, n, n))
    for path, sign in PATHS:
        corners = np.stack(
            [np.roll(u, tuple(1 - x for x in v), axis=(0, 1, 2)) for v in path], axis=-2
        )
        y = np.einsum("ql,xyzlk->xyzqk", lam, corners)
        mean = np.einsum("xyzq,q->xyz", 1.0 / np.sum(y * y, -1) ** 2, weight)
        total += sign * np.linalg.det(corners) * mean / 6
    return total / 4 / (2 * math.pi**2)


def squared_distance(n, center):
    x = np.arange(n)
    v = (x + n // 2) % n - n // 2
    d = np.array(np.meshgrid(v, v, v, indexing="ij"))
    return np.roll((d * d).sum(0), center, (0, 1, 2))


def half_radius(values, r2):
    shells = np.bincount(r2.ravel(), weights=values.ravel())
    return math.sqrt(int(np.searchsorted(np.cumsum(shells), 0.5 * shells.sum())))


def rest_states(folder):
    lam, weight = quadrature(12)
    receipt = json.loads((folder / "inputs" / "static.json").read_text(encoding="utf-8"))["states"]
    for n in (18, 24):
        raw = (folder / f"rest_{n}.bin").read_bytes()
        line(
            f"rest_{n}: digest and length",
            hashlib.sha256(raw).hexdigest() == REST_PINS[n] and len(raw) == 14 * n**3 * 8,
            f"{len(raw)} bytes",
        )
        x = np.frombuffer(raw, "<f8")
        m = n**3
        u = x[: 4 * m].reshape(n, n, n, 4)
        line(f"rest_{n}: zero momentum and zero phase", not x[4 * m : 11 * m].any())
        rec = receipt[f"rest_{n}.bin"]
        low = min(float((u * np.roll(u, -1, a)).sum(-1).min()) for a in range(3))
        line(
            f"rest_{n}: steepest link, against the receipt",
            abs(low - rec["chart"]["min_dot"]) < 1e-12,
            f"dot {low:.6f}, {math.degrees(math.acos(low)):.2f} degrees (certificate 30.00, chart 53.13)",
        )
        b = charge_map(u, lam, weight)
        line(f"rest_{n}: total degree", abs(b.sum() - 1) < 1e-9, f"{b.sum():.12f}")
        center = tuple(rec["profiles"][0]["center"])
        r2 = squared_distance(n, center)
        mine = {
            "B5": float(b[r2 <= 25].sum()),
            "B7": float(b[r2 <= 49].sum()),
            "A5": float(abs(b[r2 <= 25]).sum() / abs(b).sum()),
            "R50B_min": half_radius(abs(b), r2),
        }
        for key, value in mine.items():
            line(
                f"rest_{n}: {key}, against the receipt",
                abs(value - rec["scores"][key]) < 1e-7,
                f"here {value:.8f}, receipt {rec['scores'][key]:.8f}",
            )
        note(
            f"rest_{n}: largest cube degree {abs(b).max():.5f}; the 27 cubes within sqrt(3) of the"
            f" center hold {abs(b[r2 <= 3]).sum():.4f} of {abs(b).sum():.4f}"
        )
        note(
            f"rest_{n}: scores of the receipt: "
            + ", ".join(f"{k} {v:.4f}" for k, v in sorted(rec["scores"].items()))
        )
        moved = (center[0] + 1, center[1], center[2])
        shifted = float(b[squared_distance(n, moved) <= 25].sum())
        line(
            f"rest_{n}: armed, a center moved by one site changes B5 beyond the tolerance",
            abs(shifted - rec["scores"]["B5"]) > 1e-7,
            f"B5 {shifted:.6f}, a change of {shifted - mine['B5']:+.4f} (step limit 0.02)",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--folder",
        type=Path,
        help="openwave/m12_v2 of the author's repository at the pinned commit",
    )
    args = parser.parse_args()
    print("part 1: the page")
    page_checks()
    print("part 2: one cube")
    cube_search()
    if args.folder:
        print("part 3: the two rest states")
        rest_states(args.folder)
    print(f"{sum(results)} of {len(results)} checks ok")
    sys.exit(0 if all(results) else 1)
