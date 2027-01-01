#!/usr/bin/env python3
"""record86.py expect SEED                what the integer draws
record86.py run SEED OUT               the runs of plan M5.86, files into OUT
record86.py read OUT [--json FILE]     the bars of the plan applied to these files

The action of M5.82 is cooled from disorder (quench86.py): do half-turn lines form, and is what is
left the action's own line? The control is a vector field, whose sign counts, with a connection of
its own and the same masses (polar86.py).

The integer draws all disorder. A file that is there is not made again. With a record missing, cut
short, made for another integer or not readable the word is NOT RUN, and `read` says which record it
is and what it lacks. Exit code of `read`: 0 only if the word is MET.
"""

import hashlib
import json
import os
import sys
import time
from functools import lru_cache

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "m5_82")
sys.path[:0] = [HERE, BASE]
os.environ.setdefault("OMP_NUM_THREADS", str(min(os.cpu_count() or 2, 8)))

import numpy as np

import polar86
import quench86
import radial17

PINNED = {
    "eq17.c": "febbc1f3ea5d8fe1c91b64a1471aa28c4b7d3fa53f69215d962b56f987e977b7",
    "eq17.py": "d3dccae3bfb45309fed8b5b1f910016401593d642acc7114ee0b45ac38d93ba2",
    "radial17.py": "84083ddefc7249d513909db0ec2a6b417ebbe94310f4c22ba8eebe6ec7029ddf",
}
LONG, SHORT = 48, 24  # how long the disorder is cooled, in a/c
WEIGHED = 10.0  # lines longer than this are weighed
OUT = []


def pinned():
    for f, want in PINNED.items():
        with open(os.path.join(BASE, f), "rb") as g:
            if hashlib.sha256(g.read()).hexdigest() != want:
                sys.exit("m5_82/%s is not the file of M5.82" % f)


def jobs(seed):
    """file: program, what it is given"""
    d = [int(x) for x in np.random.default_rng([860, seed]).integers(1, 2**31, 14)]
    J = {}
    for i in range(6):
        a = dict(h=0.5, L=14, seed=d[i], kind="tensor", T=LONG)
        J["tensor%d.json" % (i + 1)] = (quench86.cool, a)
    for i in range(3):
        a = dict(h=0.5, L=14, seed=d[6 + i], kind="signed", T=36)
        J["signed%d.json" % (i + 1)] = (quench86.cool, a)
    for i in range(2):
        a = dict(h=0.4, L=12, seed=d[9 + i], kind="tensor", T=SHORT)
        J["fine%d.json" % (i + 1)] = (quench86.cool, a)
    for i in range(3):
        a = dict(h=0.5, L=14, seed=d[11 + i], T=SHORT)
        J["polar%d.json" % (i + 1)] = (polar86.cool, a)
    return J


def expect(seed):
    print("integer %d" % seed)
    for n, (_, a) in jobs(seed).items():
        print("  %-8s disorder %d" % (n[:-5], a["seed"]))


def run(seed, folder):
    pinned()
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "seed.json"), "w") as f:
        json.dump(dict(seed=seed), f)
    expect(seed)
    for name, (program, a) in jobs(seed).items():
        path = os.path.join(folder, name)
        if os.path.exists(path):
            continue
        t = time.time()
        r = program(**a)
        with open(path + ".work", "w") as f:
            json.dump(dict(given=a, seconds=round(time.time() - t), result=r), f)
        os.replace(path + ".work", path)
        print("== %s, %.0f s" % (name, time.time() - t), flush=True)


# ---- the reader
def say(what, x, want, tol):
    ok = bool(np.isfinite(x) and abs(x - want) <= tol)
    OUT.append(dict(what=what, value=float(x), wanted=float(want), bar=float(tol), ok=ok))
    print("  %s  %s: %.4f (%.4f +- %.4f)" % ("PASS" if ok else "FAIL", what, x, want, tol))


def true(what, ok, note=""):
    OUT.append(dict(what=what, value=str(note), ok=bool(ok)))
    print("  %s  %s %s" % ("PASS" if ok else "FAIL", what, note))


@lru_cache
def tension():
    """energy of the straight half-turn line for each a, from its radial equation"""
    return float(radial17.line(0.35)[0]["T"])


def at(r, t, k):
    """column k of a record at the time t"""
    return next(x[k] for x in r["steps"] if abs(x[0] - t) < 1e-6)


def read_all(R):
    group = lambda g: [r for n, r in R.items() if n.startswith(g)]
    note = lambda v: "(%s)" % " ".join("%.0f" % x for x in v)
    melted = "      and by then under 3 % of the sites are melted"
    for g, t, what in (
        ("tensor", 24, "disorder without a sign, six runs"),
        ("fine", 24, "   the same at the spacing 0.4 a, two runs"),
        ("signed", 28, "an axis that has a sign at the start, three runs"),
    ):
        v = [at(r, t, 2) for r in group(g)]
        what += ": over 15 a of half-turn line in the mean after %d a/c" % t
        true(what, np.mean(v) > 15, note(v))
        v = [at(r, t, 3) for r in group(g)]
        true(melted, max(v) < 0.03, "(%.3f)" % max(v))
    v = [x[2] for r in group("polar") for x in r["steps"] if x[0] >= 16]
    true(
        "vector field, three runs: no line in any reading from 16 a/c on",
        max(v) == 0,
        note([max(v)]),
    )
    v = [at(r, 16, 3) for r in group("polar")]
    true(melted, max(v) < 0.03, "(%.3f)" % max(v))
    down = lambda r: all(b[1] <= a[1] * (1 + 1e-6) for a, b in zip(r["steps"], r["steps"][1:]))
    true(
        "the energy, with that of motion, falls at every step of every run",
        all(map(down, R.values())),
    )
    left = [x for r in group("tensor") for x in r["steps"] if x[0] >= 40 and x[2] > WEIGHED]
    what = "six runs, from 40 a/c on: at least four readings with a line of over 10 a"
    true(what, len(left) >= 4, note([x[2] for x in left]))
    T = tension()
    e = [x[4] / x[2] / T for x in left] or [np.nan]
    what = "   the energy of the line for each a, over the tension of the radial equation: median"
    say(what, float(np.median(e)), 1.04, 0.04)
    say("   the lightest of these readings", min(e), 1.0, 0.05)


def whole(x):
    """every number in a record is a number"""
    if isinstance(x, dict):
        return all(map(whole, x.values()))
    if isinstance(x, list):
        return all(map(whole, x))
    return x is None or isinstance(x, str) or (isinstance(x, (int, float)) and np.isfinite(x))


def wrong(path, a):
    """what is wrong with a record, or nothing"""
    try:
        with open(path) as f:
            d = json.load(f)
        if d["given"] != a:
            return "was not made with the settings of the plan"
        r = d["result"]
        if not whole(r):
            return "holds something that is no number"
        t = [x[0] for x in r["steps"]]
        due = [4.0 * i for i in range(a["T"] // 4 + 1)]
        if (
            len(t) != len(due)
            or not np.allclose(t, due)
            or any(len(x) != (5 if "kind" in a else 4) for x in r["steps"])
        ):
            return "lacks a step"
        if any(y is None for x in r["steps"] for y in x):
            return "holds something that is no number"
    except FileNotFoundError:
        return "is not there"
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as e:
        return "cannot be read: %r" % e
    return ""


def load(path):
    with open(path) as f:
        return json.load(f)


def read(folder, js):
    seed = load(os.path.join(folder, "seed.json"))["seed"]
    expect(seed)
    print()
    files = jobs(seed)
    bad = [(n, wrong(os.path.join(folder, n), a)) for n, (_, a) in files.items()]
    broken = [n + " " + w for n, w in bad if w]
    for x in broken:
        print("  " + x)
    if not broken:
        try:
            read_all({n: load(os.path.join(folder, n))["result"] for n in files})
        except Exception as e:
            true("the reader stopped: %r" % e, False)
    k = [o["ok"] for o in OUT]
    word = "NOT RUN" if broken else "MET" if k and all(k) else "NOT MET"
    print("  -> " + word)
    if js:
        with open(js, "w") as f:
            json.dump(dict(seed=seed, word=word, not_whole=broken, lines=OUT), f, indent=1)
    return 0 if word == "MET" else 1


def main():
    arg = sys.argv[1:]
    js = None
    if "--json" in arg:
        i = arg.index("--json")
        js = arg[i + 1]
        del arg[i : i + 2]
    if len(arg) == 2 and arg[0] == "expect" and arg[1].isdigit():
        return expect(int(arg[1]))
    if len(arg) == 2 and arg[0] == "read":
        return read(arg[1], js)
    if len(arg) != 3 or arg[0] != "run" or not arg[1].isdigit():
        sys.exit(__doc__)
    return run(int(arg[1]), arg[2])


if __name__ == "__main__":
    sys.exit(main())
