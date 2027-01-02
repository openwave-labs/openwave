#!/usr/bin/env python3
"""record87.py expect SEED                what the integer draws
record87.py run SEED OUT [group ...]   the runs of plan M5.87, files into OUT
record87.py read OUT [--json FILE]     the bars of the plan applied to these files

S  three families of waves, from signs at random and from signs without any half turn
T  two families, from signs at random and from signs with a half turn everywhere
P  as many waves as in S whose closed lines count +1, from signs at random and without any half turn

The integer draws the signs at the start and every step. A file that is there is not made again. With a
record of a group missing, cut short, made for another integer or not readable the group is NOT RUN.
Exit code of `read`: 0 only if every group is MET."""

import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import signs87

# name: waves, kind, start, cells of an edge, sweeps, sweeps between the states that are kept, independent runs
RUNS = {
    "S": [("three_random_4", 6, "-", "random", 4, 300, 10, 8), ("three_none_4", 6, "-", "none", 4, 300, 10, 8),
          ("three_random_6", 6, "-", "random", 6, 120, 10, 4), ("three_none_6", 6, "-", "none", 6, 120, 10, 4)],
    "T": [("two_random_4", 4, "-", "random", 4, 300, 10, 8), ("two_half_4", 4, "-", "half", 4, 300, 10, 8),
          ("two_random_6", 4, "-", "random", 6, 120, 10, 4), ("two_half_6", 4, "-", "half", 6, 120, 10, 4)],
    "P": [("plus_random_4", 6, "+", "random", 4, 100, 10, 8), ("plus_none_4", 6, "+", "none", 4, 100, 10, 8),
          ("plus_random_6", 6, "+", "random", 6, 24, 4, 1), ("plus_none_6", 6, "+", "none", 6, 24, 4, 1)],
}
BOX = {}
WHAT = {"S": "three families choose the sign", "T": "two do not", "P": "closed lines that count +1 do not"}
OUT = []


def jobs(seed):
    for g, L in RUNS.items():
        for name, waves, kind, start, size, sweeps, every, n in L:
            for r in range(n):
                yield g, name, r, dict(signs87.KEYS, L=size, waves=waves, kind=kind, start=start, sweeps=sweeps, every=every, seed=1000 * seed + r)


def box(L):
    if L not in BOX:
        BOX[L] = signs87.Box(L)
    return BOX[L]


def expect(seed):
    print("integer %d: %d runs, each with its own start and steps; the first seed is %d" % (seed, len(list(jobs(seed))), 1000 * seed))


def digest(states):
    return hashlib.sha256(" ".join(states).encode()).hexdigest()


def one(a):
    path, k = a
    if os.path.exists(path):
        return path
    r = signs87.histories(**k)
    b = box(k["L"])
    r["turn"] = [signs87.turn(b, signs87.signs(u)) for u in r["states"]]
    r["digest"] = digest(r["states"])
    with open(path + ".part", "w") as f:
        json.dump(r, f)
    os.replace(path + ".part", path)
    return path


def run(seed, folder, groups):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "seed.json"), "w") as f:
        json.dump(dict(seed=seed), f)
    expect(seed)
    signs87.lib()
    for g, name, r, k in jobs(seed):
        if g in groups:
            one((os.path.join(folder, "%s_%d.json" % (name, r)), k))
            if r == 0:
                print("  %s: %s" % (g, name), flush=True)


def load(folder, seed):
    """group -> name -> runs; and what is wrong with the records"""
    got, bad = {g: {} for g in RUNS}, {g: [] for g in RUNS}
    for g, name, r, k in jobs(seed):
        p = os.path.join(folder, "%s_%d.json" % (name, r))
        try:
            with open(p) as f:
                d = json.load(f)
            x = np.array([[t[a] for a in ("full_turn", "spin2", "algebra", "off")] for t in d["turn"]], float)
            face = np.array(d["face"], float)
            if d["keys"] != k:
                raise ValueError("not made with the settings of the plan")
            if face.shape != (k["sweeps"] + 1,) or x.shape != (k["keep"], 4) or not (np.isfinite(face).all() and np.isfinite(x).all()) or len(d["states"]) != k["keep"]:
                raise ValueError("lacks a sweep, a state or a number")
            b = box(k["L"])
            if any(len(u) != 4 * b.V for u in d["states"]) or digest(d["states"]) != d["digest"]:
                raise ValueError("a state is cut short or changed")
            if abs(b.face(signs87.signs(d["states"][-1])).mean() - face[-1]) > 1e-9:
                raise ValueError("the last state has not the mean face of the last sweep")
            got[g].setdefault(name, []).append(dict(face=face, turn=x, off=float(d["off"]), L=k["L"]))
        except (OSError, KeyError, TypeError, ValueError, IndexError) as e:
            bad[g].append("%s_%d: %s" % (name, r, e))
    return got, bad


def line(group, what, ok, note):
    OUT.append(dict(group=group, what=what, value=note, ok=bool(ok)))
    print("  %s  %s: %s" % ("PASS" if ok else "FAIL", what, note))


late = lambda q: float(q["face"][2 * len(q["face"]) // 3:].mean())


def read(folder, out=None):
    with open(os.path.join(folder, "seed.json")) as f:
        seed = json.load(f)["seed"]
    got, bad = load(folder, seed)
    word = {}
    for g in RUNS:
        print("\n%s: %s" % (g, WHAT[g]))
        if bad[g]:
            word[g] = "NOT RUN"
            print("  NOT RUN: %s" % "; ".join(bad[g][:4]))
            continue
        R, n0 = got[g], len(OUT)
        a, b = {"S": ("random", "none"), "T": ("random", "half"), "P": ("random", "none")}[g]
        head = {"S": "three", "T": "two", "P": "plus"}[g]
        every = [late(q) for L in R.values() for q in L]
        lo, hi = {"S": (-0.80, -0.68), "T": (-0.35, -0.15), "P": (-0.05, 0.05)}[g]
        line(g, "mean sign round a face, last third of each run", lo <= min(every) and max(every) <= hi, "%.3f to %.3f in %d runs (%.2f to %.2f)" % (min(every), max(every), len(every), lo, hi))
        for L in (4, 6):
            u, v = [np.mean([late(q) for q in R["%s_%s_%d" % (head, x, L)]]) for x in (a, b)]
            line(g, "the same from both starts, %d cells" % L, abs(u - v) < 0.02, "%.4f and %.4f (0.02)" % (u, v))
        first = [q["face"][0] for L in R.values() for q in L]
        t4 = np.concatenate([q["turn"] for L in R.values() for q in L if q["L"] == 4])
        t6 = np.concatenate([q["turn"] for L in R.values() for q in L if q["L"] > 4])
        if g == "S":
            line(g, "no start had the sign", min(first) > -0.1, "mean sign of a face at the start %.3f to %.3f" % (min(first), max(first)))
            line(g, "full turn, every state on 6 cells", t6[:, 0].max() < -0.99, "%.4f to %.4f in %d states (below -0.99)" % (t6[:, 0].min(), t6[:, 0].max(), len(t6)))
            line(g, "S^2, every state on 6 cells", abs(t6[:, 1] - 0.75).max() < 0.005, "%.4f to %.4f (0.745 to 0.755)" % (t6[:, 1].min(), t6[:, 1].max()))
            line(g, "full turn on 4 cells", np.mean(t4[:, 0] < -0.9) >= 0.75, "below -0.9 in %d of %d states (three quarters)" % (np.sum(t4[:, 0] < -0.9), len(t4)))
        else:
            line(g, "no state on 6 cells has a half turn", t6[:, 0].min() > -0.6, "full turn %.3f to %.3f in %d states (above -0.6)" % (t6[:, 0].min(), t6[:, 0].max(), len(t6)))
            line(g, "hardly one on 4 cells", np.mean(t4[:, 0] < -0.9) <= 0.10, "below -0.9 in %d of %d states (a tenth)" % (np.sum(t4[:, 0] < -0.9), len(t4)))
        off = max(q["off"] for L in R.values() for q in L)
        line(g, "the determinant kept step by step is the determinant", off < 1e-6, "largest difference of its logarithm in a sweep %.1e (1e-6)" % off)
        word[g] = "MET" if all(x["ok"] for x in OUT[n0:]) else "NOT MET"
        print("  -> %s %s" % (g, word[g]))
    print("\n" + ", ".join("%s %s" % x for x in word.items()))
    if out:
        with open(out, "w") as f:
            json.dump(dict(seed=seed, word=word, lines=OUT), f, indent=1)
    return all(w == "MET" for w in word.values())


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "expect":
        expect(int(a[1]))
    elif len(a) >= 3 and a[0] == "run":
        run(int(a[1]), a[2], a[3:] or list(RUNS))
    elif len(a) >= 2 and a[0] == "read":
        sys.exit(0 if read(a[1], a[3] if len(a) == 4 and a[2] == "--json" else None) else 1)
    else:
        sys.exit(__doc__)
