#!/usr/bin/env python3
"""mutate87.py programs       spoils one place at a time and asks check87.py for a red line (JOBS=4 for four at a time)
mutate87.py reader OUT        changes and spoils the records in OUT and asks the reader of record87.py to notice

Every line of check87.py and every line of the reader has to turn red at least once."""

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# file, what stands there, what is put in its place, what it does
LIST = [
    ("signs87.c", "r = 1 - 2 * t * G[", "r = 1 + 2 * t * G[", "the change of the determinant has the wrong sign"),
    ("signs87.c", "double f = 2 * t / r,", "double f = t / r,", "the inverse is changed by half"),
    ("signs87.c", "double f = 2 * t / r,", "double f = 2.002 * t / r,", "the inverse is changed by a thousandth too much"),
    ("signs87.c", "if (2 * W * a < 0 && log(U()) >= 2 * W * a) continue;", "if (W * a < 0 && log(U()) >= W * a) continue;", "half the number of waves"),
    ("signs87.c", "  for (int k = 0; k < 6; k++) F[fb", "  for (int k = 0; k < 5; k++) F[fb", "one face of a link is forgotten"),
    ("signs87.c", "det = u * u - d * d * A * B, p = -W * log(det);", "det = u * u - d * d * A * B, p = W * log(det);", "waves of kind + in the numerator"),
    ("signs87.c", "ab = w * u;", "ab = -w * u;", "a wrong term in the inverse of kind +"),
    ("signs87.py", "self.c = 0.5 * np.where(even, 1.0, -1.0)", "self.c = 0.55 * np.where(even, 1.0, -1.0)", "a step longer than a half"),
    ("signs87.py", "np.add.at(a, (self.x, self.y), 0.5 * s)\n        return a - a.T", "np.add.at(a, (self.x, self.y), 0.5 * s)\n        return a + a.T", "the step back has the same sign in kind -"),
    ("signs87.py", "return a + a.T + (mass2 + 8) * np.eye(self.V)", "return a - a.T + (mass2 + 8) * np.eye(self.V)", "the step back has the opposite sign in kind +"),
    ("signs87.py", "self.faces = np.array([[4 * a + m, 4 * self.up[a, m] + k, 4 * self.up[a, k] + m, 4 * a + k]", "self.faces = np.array([[4 * a + m, 4 * self.up[a, m] + k, 4 * self.up[a, k] + m, 4 * self.up[a, m] + m]", "a face that does not close"),
    ("signs87.py", "return np.where(k == 1, -1, 1).ravel()", "return np.where(k == 1, 1, 1).ravel()", "the order has no half turn"),
    ("signs87.py", "P = 2 * W if minus else -W", "P = 0 * W if minus else -W", "the sign of the box without its weight"),
    ("signs87.py", "S = [-0.25j *", "S = [-0.5j *", "a spin twice as large"),
    ("signs87.py", "R = expm(2j * np.pi * S[2])", "R = expm(1j * np.pi * S[2])", "a turn by half a circle"),
    ("signs87.py", "C = [np.kron(I, g) - np.kron(g.T, I) for g in G]", "C = [np.kron(I, g) for g in G]", "the copies are taken off with the wrong matrices"),
    ("signs87.py", "return order, tree, 3 * np.log(2) / (order - tree)", "return order, tree, 2 * np.log(2) / (order - tree)", "two free signs for each cell"),
]


def lines(text):
    return [(a, b.strip()) for a, b in re.findall(r"^\s*(PASS|FAIL)  ([^:]+):", text, re.M)]


def programs():
    clean = subprocess.run([sys.executable, os.path.join(HERE, "check87.py")], capture_output=True, text=True)
    want = lines(clean.stdout)
    print("clean: %d lines, %d outside" % (len(want), sum(a == "FAIL" for a, _ in want)), flush=True)
    assert want and clean.returncode == 0, clean.stdout + clean.stderr

    def one(m):
        f, old, new, what = m
        with tempfile.TemporaryDirectory() as d:
            for x in ("signs87.c", "signs87.py", "check87.py"):
                shutil.copy(os.path.join(HERE, x), d)
            t = open(os.path.join(d, f)).read()
            assert t.count(old) == 1, (t.count(old), old)
            open(os.path.join(d, f), "w").write(t.replace(old, new))
            r = subprocess.run([sys.executable, os.path.join(d, "check87.py")], capture_output=True, text=True)
        red = [b for a, b in lines(r.stdout) if a == "FAIL"]
        stopped = r.returncode != 0 and "lines outside" not in r.stdout
        return what, red, stopped

    with ThreadPoolExecutor(int(os.environ.get("JOBS", "1"))) as P:
        res = list(P.map(one, LIST))
    hit, missed = set(), 0
    for what, red, stopped in res:
        missed += not (red or stopped)
        hit.update(red)
        print("%s  %s: %s%s" % ("noticed" if red or stopped else "MISSED ", what, "; ".join(red), " (the program stopped)" if stopped else ""))
    never = [b for _, b in want if b not in hit]
    print("%d of %d places noticed; lines that never turned red: %s" % (len(res) - missed, len(res), never or "none"))
    return missed == 0 and not never


def reader(folder):
    import record87 as R

    def ask(d):
        R.OUT.clear()
        t = io.StringIO()
        with contextlib.redirect_stdout(t):
            ok = R.read(d)
        return ok, [dict(x) for x in R.OUT], t.getvalue()

    ok, base, text = ask(folder)
    print("as made: %d lines, %d outside, %s" % (len(base), sum(not x["ok"] for x in base), text.strip().splitlines()[-1]), flush=True)
    assert ok, text
    names = {(x["group"], x["what"]) for x in base}
    seed = json.load(open(os.path.join(folder, "seed.json")))["seed"]
    J = [(g, n, r, k) for g, n, r, k in R.jobs(seed)]
    path = lambda d, n, r: os.path.join(d, "%s_%d.json" % (n, r))
    hit = set()

    def with_change(change):
        """a copy of the records with change(name, run, record) made on each of them"""
        with tempfile.TemporaryDirectory() as d:
            for f in os.listdir(folder):
                if f.endswith(".json"):
                    shutil.copy(os.path.join(folder, f), d)
            for g, n, r, k in J:
                q = json.load(open(path(d, n, r)))
                if change(g, n, r, q):
                    json.dump(q, open(path(d, n, r), "w"))
            return ask(d)

    def faces(shift, which):
        def c(g, n, r, q):
            if which(g, n, r):
                q["face"] = [x + shift for x in q["face"][:-1]] + [q["face"][-1]]
                return True
        return c

    def turns(key, value, which, share=1.0):
        def c(g, n, r, q):
            if which(g, n, r):
                m = max(1, round(share * len(q["turn"])))
                for t in q["turn"][:m]:
                    t[key] = value
                return True
        return c

    def start(g, n, r, q):
        if g == "S" and r == 0:
            q["face"][0] = -0.7
            return True

    def off(g, n, r, q):
        if r == 0:
            q["off"] = 1e-3
            return True

    L = lambda n: int(n.split("_")[-1])
    changes = [faces(0.2, lambda g, n, r: r == 0), faces(0.03, lambda g, n, r: "random" in n), start, off]
    changes += [turns("full_turn", v, lambda g, n, r, big=big: (L(n) > 4) == big) for v in (-1.0, -0.5) for big in (True, False)]
    changes += [turns("spin2", 0.80, lambda g, n, r: True)]
    for c in changes:
        _, out, _ = with_change(c)
        hit |= {(x["group"], x["what"]) for x in out if not x["ok"]}
    never = sorted(names - hit)
    print("%d of %d lines turned red; never: %s" % (len(names & hit), len(names), never or "none"), flush=True)

    # records that are not whole
    def refused(spoil):
        with tempfile.TemporaryDirectory() as d:
            for f in os.listdir(folder):
                if f.endswith(".json"):
                    shutil.copy(os.path.join(folder, f), d)
            g = spoil(d)
            ok, out, text = ask(d)
            return not ok and "%s NOT RUN" % g in text

    def edit(n, r, g, f):
        def s(d):
            q = json.load(open(path(d, n, r)))
            f(q)
            json.dump(q, open(path(d, n, r), "w"))
            return g
        return s

    tests = []
    for g, n, r, k in J[:: max(1, len(J) // 12)]:
        tests += [lambda d, n=n, r=r, g=g: (os.remove(path(d, n, r)), g)[1],
                  lambda d, n=n, r=r, g=g: (open(path(d, n, r), "r+").truncate(200), g)[1],
                  edit(n, r, g, lambda q: q["face"].pop()), edit(n, r, g, lambda q: q["turn"].pop()), edit(n, r, g, lambda q: q["states"].pop()),
                  edit(n, r, g, lambda q: q["face"].__setitem__(3, float("nan"))), edit(n, r, g, lambda q: q["turn"][0].__setitem__("full_turn", float("nan"))),
                  edit(n, r, g, lambda q: q["states"].__setitem__(-1, q["states"][-1][:-5])), edit(n, r, g, lambda q: q["states"].__setitem__(-1, q["states"][-1].translate(str.maketrans("+-", "-+"))[:7] + q["states"][-1][7:])),
                  edit(n, r, g, lambda q: q["keys"].__setitem__("seed", 5)), edit(n, r, g, lambda q: q.pop("turn")),
                  lambda d, n=n, r=r, g=g: (shutil.copy(path(d, n, (r + 1) % 2), path(d, n, r)) if len([1 for a in J if a[1] == n]) > 1 else os.remove(path(d, n, r)), g)[1]]
    got = [refused(t) for t in tests]
    print("%d of %d records that are not whole were refused" % (sum(got), len(got)))
    return not never and all(got)


if __name__ == "__main__":
    if sys.argv[1:] == ["programs"]:
        sys.exit(0 if programs() else 1)
    if len(sys.argv) == 3 and sys.argv[1] == "reader":
        sys.exit(0 if reader(sys.argv[2]) else 1)
    sys.exit(__doc__)
