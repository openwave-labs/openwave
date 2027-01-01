#!/usr/bin/env python3
"""mutate86.py programs [name ...] [--json FILE]     can each line of check86.py fail?
mutate86.py reader OUT [--json FILE]              can each line of record86.py read OUT fail?

programs: one place of a copy of the files is spoiled, then check86.py runs. CAUGHT: at least one
line is a FAIL. At the end every line must have failed at least once. JOBS=4
for four at a time; two minutes on two cores.
reader: the numbers of a copy of the records are changed, one record at a time, until every
line has gone from PASS to FAIL. Then a record loses one thing at a time, holds something that is no
number, or gets the content of another job: the reader has to say each time that it is not whole.
OUT is not changed. Exit code 0 only if nothing was missed.
"""

import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "m5_82")

# name, file, old, new, what is spoiled
LIST = [
    (
        "carry",
        "quench86.py",
        "return v + u[..., :1] * t",
        "return v - u[..., :1] * t",
        "the axis carried the wrong way",
    ),
    (
        "round",
        "quench86.py",
        "np.roll(s[i], -1, j) * s[j] < 0",
        "np.roll(s[i], -1, j) < 0",
        "one side of a face forgotten",
    ),
    (
        "place",
        "quench86.py",
        "at[:, [i, j]] += 0.5",
        "at[:, [i, j]] += 2.5",
        "a line read two cells beside its place",
    ),
    (
        "equal",
        "quench86.py",
        "(six(n, n) - ONE / 3)",
        "(six(n, n) - ONE * np.array([0.3, 0.4, 0.3, 0, 0, 0]))",
        "a signed start with three lengths",
    ),
    (
        "size",
        "quench86.py",
        "b.Q[:] = x * np.sqrt(2 / 3 / size)",
        "b.Q[:] = x * np.sqrt(1 / 3 / size)",
        "disorder of half the size",
    ),
    (
        "one",
        "quench86.py",
        "r = np.random.default_rng(seed)",
        "r = np.random.default_rng(1)",
        "the same disorder in every run",
    ),
    (
        "kind",
        "quench86.py",
        'if kind == "signed":',
        "if kind:",
        "both starts with a sign",
    ),
    (
        "curvature",
        "polar86.py",
        "p = qm(x, qm(np.roll(y, -1, i), qm(back(np.roll(x, -1, j)), back(y))))",
        "p = qm(x, qm(np.roll(y, -1, i), qm(back(np.roll(x, -1, j)), y)))",
        "a face with one side the wrong way",
    ),
    (
        "staple",
        "polar86.py",
        "qm(back(np.roll(x, 1, j)), z)",
        "qm(back(x), z)",
        "a wrong link in the force of the faces below",
    ),
    (
        "strength",
        "polar86.py",
        "E[0] += 8 / h",
        "E[0] += 9 / h",
        "curvature 12 % too dear, in the energy alone",
    ),
    (
        "stiff",
        "polar86.py",
        "K, LA = 0.7, 1 / 6",
        "K, LA = 0.75, 1 / 6",
        "the stiffness of another card",
    ),
    (
        "mass",
        "polar86.py",
        "K, LA = 0.7, 1 / 6",
        "K, LA = 0.7, 1 / 5",
        "another mass of the length",
    ),
    (
        "push",
        "polar86.py",
        "G += 2 * K * h * (np.roll",
        "G += 1.9 * K * h * (np.roll",
        "the force on the field 5 % too small",
    ),
    (
        "torque",
        "polar86.py",
        "T[..., d, :] = 2 * K * h * np.cross(w, f)",
        "T[..., d, :] = 2 * K * h * np.cross(f, w)",
        "the links pushed the wrong way",
    ),
    (
        "small",
        "polar86.py",
        "np.ones(a.shape[:-1] + (1,)), a / 2]",
        "np.ones(a.shape[:-1] + (1,)), a]",
        "small turns twice too large",
    ),
    (
        "integer",
        "record86.py",
        "np.random.default_rng([860, seed])",
        "np.random.default_rng([860])",
        "the integer not used",
    ),
    (
        "dice",
        "record86.py",
        "np.random.default_rng([860, seed])",
        "np.random.default_rng()",
        "disorder that nobody can draw again",
    ),
    (
        "other",
        "quench86.py",
        "np.roll(s[i], -1, j) * s[j] < 0",
        "np.roll(s[i], -1, j) * s[j] > 0",
        "every face counted that is not pierced",
    ),
    (
        "inside",
        "quench86.py",
        "k = slice(edge, -edge - 1 if edge else None)",
        "k = slice(edge, -edge - 7)",
        "a part of the box not looked at",
    ),
    (
        "edges",
        "quench86.py",
        "part[a] = h * abs(t[N[a]])",
        "part[a] = h",
        "the length along the edges of the grid taken for that of the line",
    ),
    (
        "across",
        "quench86.py",
        "t = np.linalg.eigh(Y.T @ Y)[1][:, 2]",
        "t = np.linalg.eigh(Y.T @ Y)[1][:, 1]",
        "a direction across the line taken for its own",
    ),
    (
        "normal",
        "quench86.py",
        "3 - i - j",
        "i",
        "the faces with a wrong normal",
    ),
    (
        "spots",
        "quench86.py",
        ">= least]",
        "> 0]",
        "a spot counted as a line",
    ),
    (
        "cells",
        "quench86.py",
        "X = X * h\n",
        "X = X\n",
        "lengths in cells",
    ),
]


def spoil(item):
    name, file, old, new, what = item
    t = time.time()
    with tempfile.TemporaryDirectory(prefix="mutate86_") as d:
        for x in (HERE, BASE):
            to = os.path.join(d, os.path.basename(os.path.normpath(x)))
            shutil.copytree(x, to, ignore=shutil.ignore_patterns("__pycache__", "*.json"))
        here = os.path.join(d, os.path.basename(HERE))
        path = os.path.join(here, file)
        with open(path) as f:
            text = f.read()
        found, lines, code = text.count(old) == 1, [], None
        if found:
            with open(path, "w") as f:
                f.write(text.replace(old, new))
            res = os.path.join(d, "out.json")
            cmd = [sys.executable, "-B", os.path.join(here, "check86.py"), "--json", res]
            code = subprocess.run(cmd, capture_output=True).returncode
            if os.path.exists(res):
                with open(res) as f:
                    lines = json.load(f)["lines"]
    bad = [x["what"] for x in lines if not x["ok"]]
    caught = bool(bad) and code == 1
    word = "CAUGHT" if caught else "MISSED"
    note = "" if found else "the place is not found once"
    n = (len(bad), len(lines), time.time() - t, note)
    print("%-7s %-11s %s  [%d of %d lines fail, %.0f s] %s" % (word, name, what, *n), flush=True)
    return dict(name=name, file=file, what=what, caught=caught, failed=bad), lines


def programs(names):
    seen, out = {}, []
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as pool:
        done = list(pool.map(spoil, [x for x in LIST if not names or x[0] in names]))
    for o, lines in done:
        out.append(o)
        for x in lines:
            k = x["what"].strip()
            seen.setdefault(k, set()).update([o["name"]] if not x["ok"] else [])
    print("\nlines, and the spoiled places that made them fail")
    for k, who in seen.items():
        print("  %-66s %s" % (k[:66], ", ".join(sorted(who)) or "NEVER"))
    never = [k for k, who in seen.items() if not who and not k.endswith(" ends")]
    n = sum(o["caught"] for o in out)
    print("\n%d of %d spoiled places caught; %d lines never fail" % (n, len(out), len(never)))
    return dict(spoiled=out, never=never), n == len(out) and (bool(names) or not never)


def leaves(x, at=()):
    """places of all numbers and words in a record"""
    if isinstance(x, (dict, list)):
        for k in x if isinstance(x, dict) else range(len(x)):
            yield from leaves(x[k], (*at, k))
    else:
        yield at


def put(x, at, f):
    x = copy.deepcopy(x)
    y = x
    for k in at[:-1]:
        y = y[k]
    y[at[-1]] = f(y[at[-1]])
    return x


def changed(v):
    if v is None or isinstance(v, (bool, str)):
        return []
    return [lambda y: y * 1.07 + 0.07, lambda y: 1.0, lambda y: y / 3, lambda y: y + 5]


def reader(folder):
    import record86

    seed = record86.load(os.path.join(folder, "seed.json"))["seed"]
    files = record86.jobs(seed)
    R = {n: record86.load(os.path.join(folder, n))["result"] for n in files}
    quiet = contextlib.redirect_stdout(io.StringIO())

    def lines(R):
        record86.OUT.clear()
        with quiet:
            try:
                record86.read_all(R)
            except Exception:
                return None  # the reader stops: no line is a pass, but none is tested
        return [o["ok"] for o in record86.OUT]

    base = lines(R)
    names = [o["what"].strip() for o in record86.OUT]
    hit, tried = [0] * len(base), 0
    for n, r in R.items():
        for at in leaves(r):
            v = r
            for k in at:
                v = v[k]
            for f in changed(v):
                tried += 1
                got = lines({**R, n: put(r, at, f)})
                if got is not None and len(got) == len(base):
                    hit = [h or (b and not o) for h, b, o in zip(hit, base, got)]
        if all(hit):
            break
    for c in 1, 2, 3, 4:  # the same change in every reading of every run
        for f in lambda y: y * 0.1, lambda y: y * 1.3:
            S = copy.deepcopy(R)
            for r in S.values():
                for x in r["steps"]:
                    x[c : c + 1] = [f(y) for y in x[c : c + 1]]
            got = lines(S)
            if got is not None and len(got) == len(base):
                hit = [h or (b and not o) for h, b, o in zip(hit, base, got)]
    for h, b, w in zip(hit, base, names):
        if not b:
            print("  this line is a FAIL on the records themselves: " + w)
        if not h:
            print("  NEVER FAILS: " + w)
    never = [w for h, w in zip(hit, names) if not h]
    print("%d lines, %d never fail, %d changes" % (len(base), len(never), tried))
    n, missed = cut(folder, record86, seed)
    out = dict(lines=len(base), never=never, cuts=n, not_noticed=missed)
    return out, bool(base) and not never and not missed


def cut(folder, record86, seed):
    """records that are not whole: does the reader say so?"""
    missed, total = [], 0
    every = {n: a for n, (_, a) in record86.jobs(seed).items()}
    text = {n: record86.load(os.path.join(folder, n)) for n in every}
    with tempfile.TemporaryDirectory(prefix="mutate86_") as d:
        path = os.path.join(d, "x.json")

        def noticed(x, a, what):
            nonlocal total
            total += 1
            with open(path, "w") as f:
                f.write(x if isinstance(x, str) else json.dumps(x))
            if not record86.wrong(path, a):
                missed.append(what)
                print("  NOT NOTICED: " + what)

        for n, a in every.items():
            x = text[n]
            if record86.wrong(os.path.join(folder, n), a):
                missed.append(n + " is not whole itself")
            noticed(json.dumps(x)[:-40], a, n + " cut short")
            noticed(x["result"], a, n + " without what it was given")
            for m in every:
                if m != n and every[m] != a:
                    noticed(text[m], a, n + " with the content of " + m)
            key = "steps"
            for k in (0, -1):
                y = copy.deepcopy(x)
                del y["result"][key][k]
                noticed(y, a, "%s without an entry of %s" % (n, key))
            y = copy.deepcopy(x)
            del y["result"][key]
            noticed(y, a, "%s without %s" % (n, key))
            last = ("steps", 2, 1)
            for bad in (float("nan"), None):
                noticed(
                    dict(x, result=put(x["result"], last, lambda _: bad)),
                    a,
                    "%s with %r" % (n, bad),
                )
    print("%d records that are not whole, %d not noticed" % (total, len(missed)))
    return total, missed


def main():
    arg = sys.argv[1:]
    js = None
    if "--json" in arg:
        i = arg.index("--json")
        js = arg[i + 1]
        del arg[i : i + 2]
    if arg[:1] == ["programs"] and set(arg[1:]) <= {x[0] for x in LIST}:
        out, ok = programs(arg[1:])
    elif arg[:1] == ["reader"] and len(arg) == 2:
        out, ok = reader(arg[1])
    else:
        sys.exit(__doc__)
    if js:
        with open(js, "w") as f:
            json.dump(out, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
