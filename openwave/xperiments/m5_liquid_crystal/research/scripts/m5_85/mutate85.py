#!/usr/bin/env python3
"""mutate85.py programs [name ...] [--json FILE]     can each line of check85.py fail?
mutate85.py reader OUT [--json FILE]              can each line of record85.py read OUT fail?

programs: one place of a copy of the files is spoiled, then check85.py runs. CAUGHT: at least one
line is a FAIL. At the end every line must have failed at least once. JOBS=4
for four at a time; an hour on two cores.
reader: numbers and words of a copy of the records are changed, one record at a time, until every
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
        "series",
        "far85.py",
        "g *= (1 - np.exp(-2 * k * lo))",
        "g *= (1 + np.exp(-2 * k * lo))",
        "one face of the cube not grounded",
    ),
    (
        "order",
        "far85.py",
        "np.outer(np.sin(p * X[0]) * np.sin(p * Y[0])",
        "np.outer(np.sin(p * X[0]) * np.sin(p * X[0])",
        "the place of one charge used twice",
    ),
    (
        "cells",
        "far85.py",
        "w = (-1.0) ** (i.sum(1) % 2)",
        "w = (1.0) ** (i.sum(1) % 2)",
        "images without their sign",
    ),
    (
        "itself",
        "far85.py",
        "i = r > 1e-9",
        "i = r > 25",
        "the nearest images of a charge left out",
    ),
    (
        "maxwell",
        "far85.py",
        "((d**2).sum(1) ** 1.5)",
        "((d**2).sum(1) ** 1.45)",
        "a field that falls off a little slower",
    ),
    (
        "half",
        "far85.py",
        "rest - K / 2 * self_image(L, y)",
        "rest - K * self_image(L, y)",
        "the energy with a charge's own images twice too large",
    ),
    (
        "squeeze",
        "far85.py",
        "return along + s * (X - along)",
        "return s * along + s * (X - along)",
        "all of space scaled, so that no line is squeezed",
    ),
    (
        "sideways",
        "far85.py",
        "return along + s * (X - along)",
        "return along + s * X",
        "the squeeze moves the line of the charges",
    ),
    (
        "nosign",
        "far85.py",
        "f = f * np.where((f * B).sum(1) < 0, -1, 1)[:, None]",
        "f = np.abs(f)",
        "the direction of the flux not kept",
    ),
    (
        "flux",
        "far85.py",
        'return np.einsum("...ia,...a->...i", F, n)',
        'return 1.05 * np.einsum("...ia,...a->...i", F, n)',
        "the flux read 5 % too large",
    ),
    (
        "faces",
        "far85.py",
        "b.go(every, free=True, fr=FRICTION, dt=0.4 * h)\n    E, last",
        "b.go(every, free=False, fr=FRICTION, dt=0.4 * h)\n    E, last",
        "a single charge relaxed with held faces",
    ),
    (
        "shell",
        "far85.py",
        "out.append(float((w * x * R**4 / 2).sum() / w.sum()))",
        "out.append(float((w * x * R**4 / 2.1).sum() / w.sum()))",
        "the density on a shell 5 % too small",
    ),
    (
        "strength",
        "far85.py",
        '(r["q"] * K * green(L, a, c))',
        "(K * green(L, a, c))",
        "the sign of the pair left out",
    ),
    (
        "distance",
        "far85.py",
        "return float(np.linalg.norm(a - c)), (sum(x[7:10])",
        "return float(np.linalg.norm(a)), (sum(x[7:10])",
        "the distance taken from the middle",
    ),
    (
        "oneregion",
        "exits85.py",
        "if regions != 1 or np.linalg.norm",
        "if np.linalg.norm",
        "a second melted spot in the box not minded",
    ),
    (
        "onespot",
        "exits85.py",
        'return "C" if lifts(n[I], T, np.linalg.norm(X - p, axis=1) > SPOT) else "B"',
        'return "C"',
        "the axis round the spot not looked at",
    ),
    (
        "lift",
        "exits85.py",
        "n[i] = -n[i]",
        "n[i] = n[i]",
        "the sign of the axis not carried along",
    ),
    (
        "anygap",
        "exits85.py",
        "GAP = 0.2",
        "GAP = 0.02",
        "a site called melted only close to zero",
    ),
    (
        "wide",
        "exits85.py",
        "GAP = 0.2",
        "GAP = 0.9",
        "a site called melted far too early",
    ),
    (
        "cutword",
        "exits85.py",
        're.fullmatch("1+C+0+", path)',
        're.fullmatch("1+C*0*", path)',
        "a path accepted that is not cut, or does not end",
    ),
    (
        "begin",
        "exits85.py",
        'return [x for x in s if x[0] == "1"]',
        'return [x for x in s if x[-1] == "0"]',
        "the surfaces that never held the core counted, too",
    ),
    (
        "power",
        "record85.py",
        "(r / np.array(L, float)) ** 10",
        "(r / np.array(L, float)) ** 4",
        "the box taken off with another power",
    ),
    (
        "sameints",
        "record85.py",
        "r = np.random.default_rng([850, seed])",
        "r = np.random.default_rng([850])",
        "the integer not used",
    ),
    (
        "dice",
        "record85.py",
        "r = np.random.default_rng([850, seed])",
        "r = np.random.default_rng()",
        "settings that nobody can draw again",
    ),
    (
        "rest",
        "record85.py",
        'return r["E"] + far85.K / 2',
        'return r["E"] + far85.K / 3',
        "the energy outside the box taken a third too small",
    ),
    (
        "solved",
        "record85.py",
        "e = 2 * (1 - C * C) ** 2 / r**4",
        "e = 1.9 * (1 - C * C) ** 2 / r**4",
        "the solved density 5 % too small",
    ),
    (
        "equal",
        "far85.py",
        "lambda X: nline(squeeze(X, s, ax), z, q, ax)",
        "lambda X: nline(squeeze(X, s, ax), z, -q, ax)",
        "equal and opposite charges exchanged",
    ),
    (
        "rightstart",
        "far85.py",
        "lambda X: nline(squeeze(X, s, ax), z, q, ax)",
        "lambda X: nline(X, z, q, ax)",
        "a start that is not wrong",
    ),
    (
        "otherface",
        "far85.py",
        "(1 - np.exp(-2 * k * (a - hi)))",
        "(1 + np.exp(-2 * k * (a - hi)))",
        "the opposite face of the cube not grounded",
    ),
    (
        "twofold",
        "far85.py",
        "return along + s * (X - along)",
        "return along + s**2 * (X - along)",
        "the squeeze taken twice",
    ),
    (
        "nolift",
        "exits85.py",
        "return len(o) == len(np.unique(E)) and bool(((n[E[:, 0]] * n[E[:, 1]]).sum(1) > 0).all())",
        "return True",
        "every surface said to lift",
    ),
    (
        "oneimage",
        "far85.py",
        "+ energy(L, rest, [(c, 1)])",
        "+ rest",
        "the images of one of the two charges left out",
    ),
]


def spoil(item):
    name, file, old, new, what = item
    t = time.time()
    with tempfile.TemporaryDirectory(prefix="mutate85_") as d:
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
            cmd = [sys.executable, "-B", os.path.join(here, "check85.py"), "--json", res]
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
    if isinstance(v, bool):
        return []
    if isinstance(v, str):
        return [lambda s: s.replace("0", "1"), lambda s: "B" + s[1:], lambda s: "2" + s[1:]]
    return [lambda y: y * 1.07 + 0.07, lambda y: 1.0, lambda y: y / 3, lambda y: y + 5]


def reader(folder):
    import record85

    seed = record85.load(os.path.join(folder, "seed.json"))["seed"]
    quiet = contextlib.redirect_stdout(io.StringIO())
    never, total = [], 0

    def lines(read, R):
        record85.OUT.clear()
        with quiet:
            try:
                read(R)
            except Exception:
                return None  # the reader stops: no line is a pass, but none is tested
        return [o["ok"] for o in record85.OUT]

    R = {}
    for g, files in record85.jobs(seed).items():
        there = all(os.path.exists(os.path.join(folder, n)) for n in files)
        if not there:
            never.append(g + ": no records")
            print(never[-1])
            continue
        R = {n: record85.load(os.path.join(folder, n))["result"] for n in files}
        read = dict(E=record85.read_E, Q=record85.read_Q)[g]
        base = lines(read, R)
        names = [o["what"].strip() for o in record85.OUT]
        hit, tried = [0] * len(base), 0
        for n, r in R.items():
            at = list(leaves(r))
            if len(at) > 600:  # a long record: its ends, and some of the middle
                at = at[:60] + at[60:-60:97] + at[-60:]
            for a in at:
                v = r
                for k in a:
                    v = v[k]
                for f in changed(v):
                    tried += 1
                    got = lines(read, {**R, n: put(r, a, f)})
                    if got is not None and len(got) == len(base):
                        hit = [h or (b and not o) for h, b, o in zip(hit, base, got)]
                if all(hit):
                    break
        for n in [x for x in R if x.startswith("ladder")]:  # a cost that does not rise
            r = copy.deepcopy(R[n])
            for x in r["rows"]:
                x["E"] = 40.0 + x["a"]
            got = lines(read, {**R, n: r})
            hit = [h or (b and not o) for h, b, o in zip(hit, base, got or hit)]
        for q in "one_", "pair":  # the same change in all records of a kind
            for key in (("density", 0), ("density", 1), ("density", 2), ("steps", -1, 7)):
                S = {n: r for n, r in R.items() if n.startswith(q) and key[0] in r}
                S = {n: put(r, key, lambda y: 1.05 * y) for n, r in S.items()}
                got = lines(read, {**R, **S})
                hit = [h or (b and not o) for h, b, o in zip(hit, base, got or hit)]
        both = {n: r for n, r in R.items() if n.startswith("one_")}
        for f in (1.0, 0.5):  # every single charge changed alike
            S = copy.deepcopy(both)
            for r in S.values():
                r["density_start"] = [f] * 3
            got = lines(read, {**R, **S})
            hit = [h or (b and not o) for h, b, o in zip(hit, base, got or hit)]
        total += len(base)
        k = sum(map(bool, hit))
        print("%s: %d of %d lines failed at least once in %d changes" % (g, k, len(base), tried))
        for h, b, w in zip(hit, base, names):
            if not b:
                print("  this line is a FAIL on the records themselves: " + w)
            if not h:
                never.append(g + ": " + w)
                print("  NEVER FAILS: " + w)
    print("\n%d lines, %d never fail" % (total, len(never)))
    n, missed = cut(folder, record85, seed) if total else (0, ["not tested"])
    out = dict(lines=total, never=never, cuts=n, not_noticed=missed)
    return out, total > 0 and not never and not missed


def cut(folder, record85, seed):
    """records that are not whole: does the reader say so?"""
    missed, total = [], 0
    every = {n: a for files in record85.jobs(seed).values() for n, (_, a) in files.items()}
    text = {n: record85.load(os.path.join(folder, n)) for n in every}
    with tempfile.TemporaryDirectory(prefix="mutate85_") as d:
        path = os.path.join(d, "x.json")

        def noticed(x, a, what):
            nonlocal total
            total += 1
            with open(path, "w") as f:
                f.write(x if isinstance(x, str) else json.dumps(x))
            if not record85.wrong(path, a):
                missed.append(what)
                print("  NOT NOTICED: " + what)

        for n, a in every.items():
            x = text[n]
            if record85.wrong(os.path.join(folder, n), a):
                missed.append(n + " is not whole itself")
            noticed(json.dumps(x)[:-40], a, n + " cut short")
            noticed(x["result"], a, n + " without what it was given")
            for m in every:
                if m != n and every[m] != a:
                    noticed(text[m], a, n + " with the content of " + m)
            key = next(k for k in ("steps", "rows", "density") if k in x["result"])
            for k in (0, -1) if key != "steps" or "d" in a else (0,):
                y = copy.deepcopy(x)
                del y["result"][key][k]
                noticed(y, a, "%s without an entry of %s" % (n, key))
            y = copy.deepcopy(x)
            del y["result"][key]
            noticed(y, a, "%s without %s" % (n, key))
            last = [p for p in leaves(x["result"]) if not isinstance(p[-1], str)][-1]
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
