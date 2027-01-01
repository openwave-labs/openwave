"""M12.3, the maintainers' recompute at the review of the results (pull request #874).

Written by an AI agent working for the maintainers. It reads the stored states of the 14 runs
and computes, with code written for this review from the formulas of the method note
(findings/m12_3_method_note.md, sections 1 and 2) and of the registered plan
(tasks/m12_3_task_details.md, sections 3 to 6):

  1. the energy density of every stored state, and from it the total energy, the centers, the
     energy fractions H5 and H7 and the half radius of the energy;
  2. a charge map of every stored state, integrated here, and from it B5, A5, B7 and the half
     radius of the absolute charge;
  3. the neighbor dots (the edge certificate) and the Gauss residual of every stored state;
  4. the step comparison of the 340 paired times, the energy drift, the free control and the
     size of the omission in the one-step copies;
  5. with --source, the same readings on the two rest states;
  6. with --rerun, the states of a second evolution of the pinned solver set beside the
     author's stored states.

Nothing of the author's code is imported or run by this script, and it applies no step of the
model to any state. What it takes from the contribution, and nothing else:

  - the stored arrays of the 14 run folders (state-<step>.bin, density-<step>.bin) and each
    folder's complete.json, checked against RAW_SHA256SUMS before use by a separate script;
    with --source, rest_18.bin and rest_24.bin of the pinned source folder;
  - the array layout, read from solver_v2.cpp and its README: 14 numbers per site in the order
    U (4), P (4), theta (3 axis blocks), E (3 axis blocks); site index x n^2 + y n + z; the link
    (a, i) leaves primal site i along axis a; the face (a, i) lies in the plane of the two other
    axes at site i; dual site i sits at i + (1/2, 1/2, 1/2); the charge cube of primal site i
    has the dual corners i - 1 + d; density-<step>.bin holds the charge map, then the energy
    map (used here only to compare with the maps computed here);
  - the constants alpha = 1/16, q = 1/2, J = S = 4 and the limits of the plan;
  - the author's observations.json (the reader's scores and control values), for the
    comparison only: every number printed as "here" is computed here from the stored arrays.

Not computed here: the stationarity of the rest states, the exact preimage count of the degree,
the reference for the first step, the radius that holds 90 percent, and anything between two
stored states.

  python3 -I m12_3_maintainer_recompute.py RAW_DIR OBSERVATIONS_JSON
          [--source DIR] [--rerun DIR] [--jobs N] [--out FILE]

RAW_DIR holds the 14 extracted run folders of the release openwave-m12-3-results of
fiedorowiczsz-eng/torus-physics (commit 07a593a9322e85ab76a21c11094677c82b94c75b), and
--source its folder openwave/m12_v2. The recorded output is
data/m12_3_maintainer_recompute.txt.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

ALPHA, Q, J, S = 1 / 16, 0.5, 4.0, 4.0
FLOORS = {"B5": 0.45, "A5": 0.43, "B7": 0.60, "H5": 0.35, "H7": 0.50}
PRIMARY = [f"{arm}_{n}_{s}" for n in (18, 24) for arm in ("C-R", "C-A") for s in ("h", "half")]
COPIES = [f"C-A_{n}_{s}" for n in (18, 24) for s in ("observe", "omit")]
FREE = ["F_18", "F_24"]
QUAD_ORDER = 8
REST_PINS = {
    18: "994ff5da3893fd65e9cada617cdafcf7b615b4718f58065249d35e340121840c",
    24: "49ba5ef9d95af072b0b077c401d41802c33cd60e33d17114787786766614cdae",
}

results = []
lines_out = []


def emit(text):
    lines_out.append(text)
    print(text, flush=True)


def line(name, passed, detail=""):
    results.append(bool(passed))
    emit(("ok   " if passed else "FAIL ") + name + (" | " + detail if detail else ""))


def note(text):
    emit("     " + text)


# ---------------------------------------------------------------- reading a stored state


def split_state(x, n):
    m = n**3
    assert x.size == 14 * m
    return (
        x[: 4 * m].reshape(n, n, n, 4),
        x[4 * m : 8 * m].reshape(n, n, n, 4),
        x[8 * m : 11 * m].reshape(3, n, n, n),
        x[11 * m :].reshape(3, n, n, n),
    )


def load(folder, step, n):
    m = n**3
    u, p, theta, e = split_state(np.fromfile(folder / f"state-{step}.bin", "<f8"), n)
    d = np.fromfile(folder / f"density-{step}.bin", "<f8")
    assert d.size == 2 * m, (folder, step)
    return u, p, theta, e, d[:m].reshape(n, n, n), d[m:].reshape(n, n, n)


# ---------------------------------------------------------------- the energy density


def energy_map(u, p, theta, e):
    """Energy at primal sites: 1/8 of each incident star and its kinetic energy, 1/4 of each face.

    Star of dual site i, from the method note: Z_a = 2 (2 d + 1) (U' - d U) / (3 (2 d - 1) (d + 1))
    for the six neighbors, V = alpha (1/4 sum |Z_a|^2 + 2 sum over the twelve perpendicular pairs
    of |Z_a ^ Z_b|^2), T = |P|^2 / (2 alpha). Face: J (1 - Re W), W = exp(i curl theta) times the
    product of sqrt(1 - (E / S)^2) over its four links. Directions are taken at unit length.
    Returns the map, the unit directions and the totals of the three parts (V, T, W).
    """
    un = u / np.linalg.norm(u, axis=-1, keepdims=True)
    z = []
    for a in range(3):
        for shift in (-1, 1):
            w = np.roll(un, shift, axis=a)
            d = np.sum(un * w, -1, keepdims=True)
            z.append(2 * (2 * d + 1) * (w - d * un) / (3 * (2 * d - 1) * (d + 1)))
    v2 = sum(np.sum(x * x, -1) for x in z)
    v4 = 0.0
    for i, j in itertools.combinations(range(6), 2):
        if i // 2 == j // 2:
            continue  # the two neighbors along one axis are not perpendicular
        v4 = v4 + np.sum(z[i] ** 2, -1) * np.sum(z[j] ** 2, -1) - np.sum(z[i] * z[j], -1) ** 2
    potential = ALPHA * (v2 / 4 + 2 * v4)
    kinetic = np.sum(p * p, -1) / (2 * ALPHA)
    star = potential + kinetic
    h = np.zeros(star.shape)
    for mask in itertools.product((0, 1), repeat=3):
        h += np.roll(star, mask, axis=(0, 1, 2)) / 8
    r = np.sqrt(1 - (e / S) ** 2)
    field = 0.0
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        curl = theta[b] + np.roll(theta[c], -1, axis=b) - np.roll(theta[b], -1, axis=c) - theta[c]
        prod = r[b] * np.roll(r[c], -1, axis=b) * np.roll(r[b], -1, axis=c) * r[c]
        face = J * (1 - np.cos(curl) * prod)
        field += float(face.sum())
        for sb, sc in itertools.product((0, 1), repeat=2):
            shift = [0, 0, 0]
            shift[b], shift[c] = sb, sc
            h += np.roll(face, tuple(shift), axis=(0, 1, 2)) / 4
    return h, un, (float(potential.sum()), float(kinetic.sum()), field)


# ---------------------------------------------------------------- the charge map, integrated here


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


def charge_map(un, lam, weight):
    """Degree per cube: the image volume on the unit 3-sphere over 2 pi^2, four triangulations.

    Cube i has the dual corners un[i - 1 + d], d in {0, 1}^3: it is centered on primal site i.
    """
    n = un.shape[0]
    total = np.zeros((n, n, n))
    for path, sign in PATHS:
        corners = np.stack(
            [np.roll(un, tuple(1 - x for x in v), axis=(0, 1, 2)) for v in path], axis=-2
        )
        y = np.einsum("ql,xyzlk->xyzqk", lam, corners)
        mean = np.einsum("xyzq,q->xyz", 1.0 / np.sum(y * y, -1) ** 2, weight)
        total += sign * np.linalg.det(corners) * mean / 6
    return total / 4 / (2 * math.pi**2)


# ---------------------------------------------------------------- balls and radii


def squared_distance(n):
    x = np.arange(n)
    v = (x + n // 2) % n - n // 2
    d = np.array(np.meshgrid(v, v, v, indexing="ij"))
    return (d * d).sum(0)


def shells(values, r2, center):
    """Sums over whole shells of squared minimum-image distance from the center."""
    return np.bincount(np.roll(r2, center, (0, 1, 2)).ravel(), weights=values.ravel())


def half_radius(shell):
    cum = np.cumsum(shell)
    return math.sqrt(int(np.argmax(cum >= 0.5 * shell.sum())))


def score(h, b, r2):
    """The nine scores of one state, the least favorable value over all exactly tied maxima.

    Also returns the number of tied maxima, the first center and the energy inside radius 5.
    """
    centers = np.argwhere(h == h.max())
    rows = []
    for c in centers:
        c = tuple(int(x) for x in c)
        sh, sb, sa = shells(h, r2, c), shells(b, r2, c), shells(abs(b), r2, c)
        rows.append(
            {
                "B5": sb[:26].sum(),
                "A5": sa[:26].sum() / sa.sum(),
                "B7": sb[:50].sum(),
                "H5": sh[:26].sum() / sh.sum(),
                "H7": sh[:50].sum() / sh.sum(),
                "R50B": half_radius(sa),
                "R50H": half_radius(sh),
                "ball": sh[:26].sum(),
            }
        )
    out = {k: float(min(r[k] for r in rows)) for k in FLOORS}
    for k in ("R50B", "R50H"):
        out[k + "_min"] = min(r[k] for r in rows)
        out[k + "_max"] = max(r[k] for r in rows)
    first = tuple(int(x) for x in centers[0])
    return out, len(centers), first, float(min(r["ball"] for r in rows))


def ball_scan(h, r2):
    """H5 around the fixed origin, and the largest H5 over all centers."""
    n = h.shape[0]
    inside = np.argwhere(np.roll(r2, (n // 2,) * 3, (0, 1, 2)) <= 25) - n // 2
    acc = np.zeros(h.shape)
    for off in inside:
        acc += np.roll(h, tuple(-int(x) for x in off), (0, 1, 2))
    acc /= h.sum()
    return float(acc[0, 0, 0]), float(acc.max())


# ---------------------------------------------------------------- one run


def read_run(args):
    raw, label, rerun = args
    folder = raw / label
    receipt = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    n, steps, every = receipt["n"], receipt["steps"], receipt["every"]
    sector = receipt["sector"]
    r2 = squared_distance(n)
    lam, weight = quadrature(QUAD_ORDER)
    second = rerun is not None and (rerun / label).is_dir()
    frames = []
    for step in range(0, steps + 1, every):
        u, p, theta, e, b_stored, h_stored = load(folder, step, n)
        h, un, parts = energy_map(u, p, theta, e)
        b = charge_map(un, lam, weight)
        row = {"step": step, "H": float(h.sum()), "parts": parts}
        row["map_gap"] = float(abs(h - h_stored).max())
        row["quad_gap"] = float(abs(b - b_stored).max())
        row["min_dot"] = float(min((un * np.roll(un, -1, a)).sum(-1).min() for a in range(3)))
        div = sum(e[a] - np.roll(e[a], 1, axis=a) for a in range(3))
        row["gauss"] = float(abs(div / Q - b + sector / n**3).max())
        row["charge"] = float(b.sum())
        if sector:
            row["scores"], row["ties"], row["center"], row["ball"] = score(h, b, r2)
            other = score(h, b_stored, r2)[0]
            row["stored_gap"] = max(abs(other[k] - row["scores"][k]) for k in ("B5", "A5", "B7"))
            row["stored_radii"] = all(
                other[k] == row["scores"][k] for k in ("R50B_min", "R50B_max")
            )
        else:
            row["H5_origin"], row["H5_peak"] = ball_scan(h, r2)
        if second:
            u2, p2, t2, e2, b2, h2 = load(rerun / label, step, n)
            row["rerun_gap"] = float(
                max(abs(u2 - u).max(), abs(p2 - p).max(), abs(t2 - theta).max(), abs(e2 - e).max())
            )
            row["rerun_map_gap"] = float(max(abs(b2 - b_stored).max(), abs(h2 - h_stored).max()))
            hh = energy_map(u2, p2, t2, e2)[0]
            row["rerun_H"] = float(hh.sum())
            if sector:
                c = tuple(int(x) for x in np.argwhere(hh == hh.max())[0])
                sh = shells(hh, r2, c)
                row["rerun_H5"] = float(sh[:26].sum() / sh.sum())
            else:
                row["rerun_H5_origin"], row["rerun_H5_peak"] = ball_scan(hh, r2)
        frames.append(row)
    return label, receipt, frames


# ---------------------------------------------------------------- the checks


def armed(raw):
    emit("part 0: the instrument, armed on one stored state (C-A, side 18, step 850)")
    n = 18
    rng = np.random.default_rng(874)
    u0, p0, t0, e0, b0, h0 = load(raw / "C-A_18_h", 850, n)
    hmap, un, _ = energy_map(u0, p0, t0, e0)
    base = abs(hmap - h0).max()
    line(
        "the energy map computed here equals the stored map",
        base < 1e-12,
        f"largest gap {base:.2e}",
    )
    u1 = u0.copy()
    u1[3, 4, 5] = un[3, 4, 5] + 1e-6 * rng.standard_normal(4)
    gap = abs(energy_map(u1, p0, t0, e0)[0] - h0).max()
    line(
        "armed: one direction moved by 1e-6, far from the core, is seen in the energy map",
        gap > 1e4 * base,
        f"{gap:.2e}, against {base:.1e} without the change",
    )
    p1 = p0.copy()
    p1[7, 7, 7, 1] += 1e-6
    gap = abs(energy_map(u0, p1, t0, e0)[0] - h0).max()
    line("armed: one momentum moved by 1e-6 is seen", gap > 1e4 * base, f"{gap:.2e}")
    t1 = t0.copy()
    t1[2, 1, 2, 3] += 1e-4
    gap = abs(energy_map(u0, p0, t1, e0)[0] - h0).max()
    line("armed: one link phase moved by 1e-4 is seen", gap > 1e4 * base, f"{gap:.2e}")
    e1 = e0.copy()
    e1[0, 9, 9, 9] += 1e-5
    gap = abs(energy_map(u0, p0, t0, e1)[0] - h0).max()
    line("armed: one link field moved by 1e-5 is seen", gap > 1e4 * base, f"{gap:.2e}")
    r2 = squared_distance(n)
    sc, _, c, _ = score(hmap, b0, r2)
    sh = shells(hmap, r2, (c[0] + 1, c[1], c[2]))
    moved = sh[:26].sum() / sh.sum() - sc["H5"]
    line("armed: a center moved by one site changes H5", abs(moved) > 1e-4, f"{moved:+.5f}")
    lam, weight = quadrature(QUAD_ORDER)
    bq = charge_map(un, lam, weight)
    line(
        "the charge map integrated here equals the stored map",
        abs(bq - b0).max() < 1e-9,
        f"largest gap {abs(bq - b0).max():.2e}, total {bq.sum():.12f}",
    )
    flipped = un.copy()
    flipped[..., 3] *= -1
    line(
        "armed: the mirrored state carries the opposite charge",
        abs(charge_map(flipped, lam, weight).sum() + bq.sum()) < 1e-9,
    )
    u2 = un.copy()
    u2[1, 1, 1] = -u2[1, 1, 1]
    gap = abs(charge_map(u2, lam, weight) - b0).max()
    line("armed: one direction reversed is seen in the charge map", gap > 1e-3, f"{gap:.2e}")


def rest_states(source):
    emit("part 5: the two rest states, with the same functions")
    lam, weight = quadrature(QUAD_ORDER)
    rest = {}
    for n in (18, 24):
        raw = (source / f"rest_{n}.bin").read_bytes()
        line(
            f"rest_{n}: the digest pinned by the plan",
            hashlib.sha256(raw).hexdigest() == REST_PINS[n],
        )
        u, p, theta, e = split_state(np.frombuffer(raw, "<f8"), n)
        h, un, parts = energy_map(u, p, theta, e)
        b = charge_map(un, lam, weight)
        sc, _, center, ball = score(h, b, squared_distance(n))
        rest[n] = {"H": float(h.sum()), "ball": ball, "peak": float(h.max()), "scores": sc}
        line(
            f"rest_{n}: zero momentum and phase, total degree 1, energy maximum at the origin",
            not p.any() and not theta.any() and abs(b.sum() - 1) < 1e-9 and center == (0, 0, 0),
            f"degree {b.sum():.12f}",
        )
        note(
            f"rest_{n}: energy {h.sum():.6f} (texture {parts[0]:.4f}, link field {parts[2]:.4f});"
            f" H5 {sc['H5']:.4f}, H7 {sc['H7']:.4f}, B5 {sc['B5']:.4f}, A5 {sc['A5']:.4f},"
            f" B7 {sc['B7']:.4f}; half radius of the energy {sc['R50H_min']:.3f}, of the absolute"
            f" charge {sc['R50B_min']:.3f}; energy inside radius 5: {ball:.4f};"
            f" largest site energy {h.max():.5f}"
        )
    a, b = rest[18], rest[24]
    note(
        "from side 18 to side 24 at rest: total energy "
        f"{100 * (b['H'] / a['H'] - 1):+.1f} percent, energy inside radius 5 "
        f"{100 * (b['ball'] / a['ball'] - 1):+.1f} percent, largest site energy "
        f"{100 * (b['peak'] / a['peak'] - 1):+.1f} percent"
    )
    return rest


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("raw", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--rerun", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    obs = json.loads(args.observations.read_bytes())
    runs = obs["runs"]

    armed(args.raw)

    emit("part 1: every stored state")
    jobs = [(args.raw, label, args.rerun) for label in PRIMARY + COPIES + FREE]
    with Pool(args.jobs) as pool:
        out = {label: (receipt, frames) for label, receipt, frames in pool.map(read_run, jobs)}
    every = [(label, receipt, f) for label, (receipt, frames) in out.items() for f in frames]

    count = len(every)
    steps = sum(r["steps"] for r, _ in out.values())
    line(
        "14 runs, 774 states, 54,604 steps",
        (len(out), count, steps) == (14, 774, 54604),
        f"{len(out)} runs, {count} states, {steps} steps",
    )
    sched = True
    for label, (receipt, frames) in out.items():
        n = receipt["n"]
        final = receipt["steps"] * Fraction(str(receipt["h"]))
        if label in PRIMARY:
            want = (2 * n, 0.01 if label.endswith("_h") else 0.005, 1)
        elif label in FREE:
            want = (n, 0.01, 0)
        else:
            want = (Fraction(1, 100), 0.01, 1)
        sched &= (final, receipt["h"], receipt["sector"]) == want
        spacing = receipt["every"] * Fraction(str(receipt["h"]))
        sched &= spacing == (Fraction(1, 100) if label in COPIES else Fraction(1, 2))
        sched &= receipt["control_no_L"] == label.endswith("_omit")
        sched &= [f["step"] for f in frames] == list(
            range(0, receipt["steps"] + 1, receipt["every"])
        )
    line(
        "final times 2n (primary), n (free), one step (copies); a state every 0.5; sectors", sched
    )
    same = all(
        np.array_equal(
            np.fromfile(args.raw / f"{arm}_{n}_h" / "state-0.bin", "<f8"),
            np.fromfile(args.raw / f"{arm}_{n}_{other}" / "state-0.bin", "<f8"),
        )
        for n in (18, 24)
        for arm, others in (("C-R", ("half",)), ("C-A", ("half", "observe", "omit")))
        for other in others
    )
    line("the runs of one kick start from the same stored state at both step sizes", same)

    gap = max(f["map_gap"] for _, _, f in every)
    line(
        "energy map computed here against the stored map, all 774 states, per site",
        gap < 1e-9,
        f"largest gap {gap:.2e} (the plan's limit for the reader's maps is 1e-9)",
    )
    hgap = max(
        abs(f["H"] - o["H"])
        for label, (_, fr) in out.items()
        for f, o in zip(fr, runs[label]["frames"])
    )
    line(
        "total energy here against the author's reader, all 774 states",
        hgap < 1e-8,
        f"largest gap {hgap:.2e}",
    )
    qg = max((f["quad_gap"], label, f["step"]) for label, _, f in every)
    line(
        f"charge map integrated here (order {QUAD_ORDER}) against the stored map, all 774 states, per site",
        qg[0] < 1e-9,
        f"largest gap {qg[0]:.2e} in {qg[1]} at step {qg[2]}",
    )
    ch = max(abs(f["charge"] - r["sector"]) for _, r, f in every)
    line(
        "total of the charge map integrated here equals the sector (1 or 0)",
        ch <= 1e-9,
        f"largest gap {ch:.2e}",
    )
    low = min((f["min_dot"], label, f["step"]) for label, _, f in every)
    line(
        "edge certificate: every neighbor dot above sqrt(3)/2 on all 774 states",
        low[0] > math.sqrt(3) / 2,
        f"least dot {low[0]:.6f} in {low[1]} at step {low[2]} (limit 0.866025)",
    )
    g = max(f["gauss"] for _, _, f in every)
    line(
        "Gauss residual with the fixed sector, from the stored link field and the charge map integrated here",
        g <= 1e-10,
        f"largest {g:.3e} (limit 1e-10)",
    )

    emit(
        "part 2: the scores of the eight primary runs (680 states) and of the four copies at launch"
    )
    worst = {}
    agree = 0.0
    ragree = True
    ties = 0
    held = True
    nframes = 0
    sgap = 0.0
    sradii = True
    for label in PRIMARY + COPIES:
        receipt, frames = out[label]
        use = frames if label in PRIMARY else frames[:1]
        for f, o in zip(use, runs[label]["frames"]):
            nframes += 1
            ties += f["ties"] > 1
            sgap = max(sgap, f["stored_gap"])
            sradii &= f["stored_radii"]
            for k, x in f["scores"].items():
                if k in FLOORS:
                    agree = max(agree, abs(x - o["scores"][k]))
                    held &= x >= FLOORS[k]
                    if label in PRIMARY and (k not in worst or x < worst[k][0]):
                        worst[k] = (x, label, f["step"] * receipt["h"])
                else:
                    ragree &= x == o["scores"][k]
                    held &= 2 <= x <= 7
    line(f"every inequality of the plan's section 5 holds on the {nframes} scored states", held)
    line(
        "the five fractions here against the author's reader",
        agree < 1e-9,
        f"largest gap {agree:.2e}",
    )
    line("the four half radii here equal the author's reader's (whole shells)", ragree)
    line(
        "the charge scores from the map integrated here against the same scores from the stored map",
        sgap < 1e-9 and sradii,
        f"largest gap of B5, A5, B7 {sgap:.2e}; half radii equal",
    )
    note(f"states with more than one exactly tied energy maximum: {ties}")
    for k in FLOORS:
        x, label, t = worst[k]
        note(
            f"least {k} over the 680 primary states: {x:.6f} in {label} at t = {t:g} (floor {FLOORS[k]})"
        )
    for n in (18, 24):
        fr = [f for label in PRIMARY if f"_{n}_" in label for f in out[label][1]]
        note(
            f"side {n}: {len(fr)} states; total energy {min(f['H'] for f in fr):.6f} to"
            f" {max(f['H'] for f in fr):.6f}; least "
            + ", ".join(f"{k} {min(f['scores'][k] for f in fr):.6f}" for k in FLOORS)
            + "; charge half radius"
            f" {min(f['scores']['R50B_min'] for f in fr):.3f} to"
            f" {max(f['scores']['R50B_max'] for f in fr):.3f}; energy half radius"
            f" {min(f['scores']['R50H_min'] for f in fr):.3f} to"
            f" {max(f['scores']['R50H_max'] for f in fr):.3f}"
        )
    moved = {label: sorted({f["center"] for f in out[label][1]}) for label in PRIMARY}
    note(
        "centers (the energy maximum, chosen again at every state): "
        + "; ".join(f"{label} {len(c)} site(s)" for label, c in moved.items())
    )

    emit("part 3: the time course on the four runs at h = 0.01")
    for label in PRIMARY:
        if not label.endswith("_h"):
            continue
        receipt, frames = out[label]
        s = np.array([f["scores"]["H5"] for f in frames])
        quarters = [float(x.mean()) for x in np.array_split(s, 4)]
        low = int(s.argmin())
        note(
            f"{label}: H5 at launch {s[0]:.4f}, least {s[low]:.4f} at t = {low / 2:g}, last"
            f" {s[-1]:.4f}; means of the four quarters " + ", ".join(f"{x:.4f}" for x in quarters)
        )
        v, t, w = (np.array([f["parts"][i] for f in frames]) for i in range(3))
        tot = np.array([f["H"] for f in frames])
        note(
            f"{label}: texture energy {v.min():.4f} to {v.max():.4f}, kinetic {t.min():.4f} to"
            f" {t.max():.4f}, link field {w.min():.4f} to {w.max():.4f}; their sum stays within"
            f" {tot.max() - tot.min():.2e}"
        )

    emit("part 4: the step comparison, the drift, the free control and the omission")
    peak = {}
    pairs = 0
    for n in (18, 24):
        for arm in ("C-R", "C-A"):
            coarse, fine = out[f"{arm}_{n}_h"][1], out[f"{arm}_{n}_half"][1]
            for a, b in zip(coarse, fine):
                assert a["step"] * 2 == b["step"]
                pairs += 1
                for k in a["scores"]:
                    d = b["scores"][k] - a["scores"][k]
                    if abs(d) >= abs(peak.get(k, (0.0,))[0]):
                        peak[k] = (d, f"{arm}_{n}", a["step"] * 0.01)
    fr_ok = all(abs(peak[k][0]) <= 0.02 for k in FLOORS)
    ra_ok = all(abs(peak[k][0]) <= 0.5 for k in peak if k not in FLOORS)
    line(
        f"{pairs} paired times: fractions within 0.02 and half radii within 0.5",
        pairs == 340 and fr_ok and ra_ok,
    )
    for k in FLOORS:
        note(
            f"largest step difference of {k}: {peak[k][0]:+.5e} (fine minus coarse) in"
            f" {peak[k][1]} at t = {peak[k][2]:g}"
        )
    for n in (18, 24):
        gap = 0.0
        for arm in ("C-R", "C-A"):
            for a, b in zip(out[f"{arm}_{n}_h"][1], out[f"{arm}_{n}_half"][1]):
                gap = max(gap, max(abs(b["scores"][k] - a["scores"][k]) for k in FLOORS))
        note(f"side {n}: largest step difference of a fraction {gap:.3e}")
    radius_gap = max(abs(peak[k][0]) for k in peak if k not in FLOORS)
    note(f"largest step difference of a half radius: {radius_gap} (radii are whole shells)")
    drift = {}
    for label, (receipt, frames) in out.items():
        drift[label] = max(
            (abs(f["H"] / frames[0]["H"] - 1), f["step"] * receipt["h"]) for f in frames
        )
    top = max((d[0], label, d[1]) for label, d in drift.items())
    line(
        "relative energy drift within 1e-5 on all 774 states",
        top[0] <= 1e-5,
        f"largest {top[0]:.7e} in {top[1]} at t = {top[2]:g}",
    )
    for n in (18, 24):
        side = max((d[0], label, d[1]) for label, d in drift.items() if f"_{n}" in label)
        note(
            f"side {n}: largest relative energy drift of its seven runs {side[0]:.3e} in"
            f" {side[1]} at t = {side[2]:g}"
        )
    dc = max(drift[label][0] for label in PRIMARY if label.endswith("_h"))
    df = max(drift[label][0] for label in PRIMARY if label.endswith("_half"))
    note(
        f"largest primary drift at h = 0.01: {dc:.5e}; at h = 0.005: {df:.5e}; ratio {dc / df:.3f}"
    )
    for n in (18, 24):
        frames = out[f"F_{n}"][1]
        window = frames[n:]
        low = min((f["H5_peak"], f["step"] * 0.01) for f in window)
        lowest = min((f["H5_peak"], f["step"] * 0.01) for f in frames)
        below = sum(f["H5_peak"] < 0.35 for f in window)
        o = runs[f"F_{n}"]["frames"]
        gapf = max(
            max(abs(f["H5_origin"] - x["H5_origin"]), abs(f["H5_peak"] - x["H5_peak"]))
            for f, x in zip(frames, o)
        )
        line(
            f"free control, side {n}: H5 at the origin at least 0.75 at launch, and a largest H5"
            " over all centers below 0.35 at a state in [n/2, n]",
            frames[0]["H5_origin"] >= 0.75 and low[0] < 0.35,
            f"launch {frames[0]['H5_origin']:.6f}; least in the window {low[0]:.6f} at t ="
            f" {low[1]:g}; {below} of {len(window)} states below; least of the run"
            f" {lowest[0]:.6f} at t = {lowest[1]:g}; last state {frames[-1]['H5_peak']:.6f};"
            f" gap to the reader {gapf:.1e}",
        )
    for n in (18, 24):
        a = split_state(np.fromfile(args.raw / f"C-A_{n}_observe" / "state-1.bin", "<f8"), n)
        b = split_state(np.fromfile(args.raw / f"C-A_{n}_omit" / "state-1.bin", "<f8"), n)
        dp = float(abs(a[1] - b[1]).max())
        others = float(max(abs(a[i] - b[i]).max() for i in (0, 2, 3)))
        ref = obs["controls"][str(n)]["delta_P"]
        line(
            f"omission, side {n}: after one step the momenta of the two copies differ by more than 1e-10",
            dp > 1e-10 and abs(dp - ref) < 1e-15,
            f"largest difference {dp:.6e} (the reader's {ref:.6e}); the other fields differ by"
            f" {others:.1e}",
        )

    if args.source is not None:
        rest = rest_states(args.source)
        for n in (18, 24):
            for arm in ("C-R", "C-A"):
                launch = out[f"{arm}_{n}_h"][1][0]
                ratio = launch["H"] / rest[n]["H"]
                line(
                    f"{arm}, side {n}: the launch energy is 1.02 times the rest energy",
                    abs(ratio - 1.02) <= 1e-11,
                    f"ratio minus 1.02: {ratio - 1.02:+.1e}",
                )
            for arm in ("C-R", "C-A"):
                frames = out[f"{arm}_{n}_h"][1]
                rel = np.array([f["ball"] for f in frames]) / rest[n]["ball"] - 1
                note(
                    f"{arm}_{n}_h: energy inside radius 5 against the rest state's"
                    f" {rest[n]['ball']:.4f}: {100 * rel.min():+.1f} to {100 * rel.max():+.1f}"
                    f" percent, last state {100 * rel[-1]:+.1f}, mean over the window"
                    f" {100 * rel.mean():+.1f}; the kick added"
                    f" {frames[0]['H'] - rest[n]['H']:.4f} to the whole box"
                )

    if args.rerun is not None:
        emit(
            "part 6: a second evolution of the pinned solver, set beside the author's stored states"
        )
        for label, (receipt, frames) in out.items():
            if "rerun_gap" not in frames[0]:
                continue
            sg = max(f["rerun_gap"] for f in frames)
            mg = max(f["rerun_map_gap"] for f in frames)
            hg = max(abs(f["rerun_H"] - f["H"]) for f in frames)
            line(
                f"{label}: {len(frames)} states of the second evolution against the stored ones",
                sg < 1e-6,
                f"largest gap of a state value {sg:.2e} (first state {frames[0]['rerun_gap']:.1e},"
                f" last {frames[-1]['rerun_gap']:.1e}); of a value of the maps stored with them"
                f" {mg:.2e}; of the total energy {hg:.2e}",
            )
            if receipt["sector"]:
                low5 = min((f["rerun_H5"], f["step"] * receipt["h"]) for f in frames)
                g5 = max(abs(f["rerun_H5"] - f["scores"]["H5"]) for f in frames)
                line(
                    f"{label}: H5 of the second evolution, from the energy map computed here",
                    g5 < 1e-9 and low5[0] >= FLOORS["H5"],
                    f"largest gap to the stored run {g5:.2e}; least {low5[0]:.6f} at t = {low5[1]:g}",
                )
            else:
                d2 = max(
                    (abs(f["rerun_H"] / frames[0]["rerun_H"] - 1), f["step"] * receipt["h"])
                    for f in frames
                )
                pk = min((f["rerun_H5_peak"], f["step"] * 0.01) for f in frames[receipt["n"] :])
                line(
                    f"{label}: drift and spreading of the second evolution",
                    d2[0] <= 1e-5 and pk[0] < 0.35,
                    f"largest drift {d2[0]:.7e} at t = {d2[1]:g}; least largest H5 in the window"
                    f" {pk[0]:.6f} at t = {pk[1]:g}",
                )

    emit(f"{sum(results)} of {len(results)} checks ok")
    if args.out:
        args.out.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
