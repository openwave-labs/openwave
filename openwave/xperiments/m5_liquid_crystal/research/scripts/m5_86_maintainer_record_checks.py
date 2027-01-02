"""M5.86, the maintainers' checks of the record of the registered run (pull request #880).

Written by an AI agent working for the maintainers. It reads files as text and JSON and imports or
runs no program of the task. The 14 runs themselves are built again by a second script,
m5_86_maintainer_rebuild.py.

Taken from the contribution, and nothing else:
  1. the 14 job files and seed.json, every number of every reading and the `given` blocks;
     lines.json, read.txt, the receipt, and the files of beside/ (weight, control, starts);
     the five pinned programs of the task, for their digests only, which are held against the
     digests of section 3 of the plan as typed into this script
  2. the recipe for the 14 disorder numbers and the table of the jobs, from jobs() of record86.py:
     numpy.random.default_rng([860, integer]).integers(1, 2**31, 14), then six runs without a
     sign, three with a signed start, two at the spacing 0.4 a, three of the control
  3. the tension of the radial equation, 1.4050948061379323, as stored in the merged record of
     M5.82 (data/m5_82_outputs/part_a/ladder_h5_L20.json); it is read here, not computed
  4. the recipe of the signed start (a normal number on each of 57^3 sites, three times, smoothed
     by a Gaussian of 1 a with a mirror at the faces), and the rule of the reader as section 2 of
     the plan states it
The bars are those of section 4 of the plan as merged, and the condition on single runs is read
as that section and readings 2 to 4 of its section 10 state it. Neither is taken from record86.py.

Part 1 holds the record against the integer and the plan. Part 2 forms the 12 lines and the
condition on single runs from the job files. Part 3 compares the printed lines and the receipt.
Part 4 sets the files of beside/ against the job files and prints the tables of section 5 of the
findings. Part 5 makes altered copies of the record in a temporary folder and asks that parts 1 to
3 turn red on each, and that each of their lines turns red at least once. Part 6 builds the three
signed starts again and carries them to finer grids by another route than the author's: the
author carries the smoothed vector there with cubic splines; here the Gaussian sum itself is
evaluated at the finer points. At the spacing of the
runs the field must equal the smoothed one to rounding, which arms the route. The rule of the
reader was written from the plan after the author's lengths() had been read, and it takes the
direction of a line as that function does.

  python3 m5_86_maintainer_record_checks.py

It takes a few seconds. The recorded output is data/m5_86_maintainer_record_checks.txt.
"""

import hashlib
import json
import math
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

RESEARCH = Path(__file__).resolve().parent.parent
OUTPUTS = RESEARCH / "data" / "m5_86_outputs"
RECEIPT = RESEARCH / "data" / "m5_86_receipt.json"
LADDER = RESEARCH / "data" / "m5_82_outputs" / "part_a" / "ladder_h5_L20.json"
MERGE = "d10a82f10452180c8bda83e0db14f837065e855c"
INTEGER = int(MERGE[:8], 16)  # the first eight hexadecimal digits, read as a number: 3507127025
PROGRAMS = {  # section 3 of the plan as merged
    "quench86.py": "d5672ffd8ae1e7e4db5e3f21115801373d55778b346648880a51492ea5778212",
    "polar86.py": "0c8d71adf303a3310aa1a06c034fc65366de7896882cfe10aaed4e876cbc81da",
    "record86.py": "78a601b0d01a7002a778adbb2acdc54c2eb174136c14635a38815aba307e8db4",
    "check86.py": "86de229636391731208a30e70d81ce626fde1dbc00ba4f8c4dcd657d282cec7f",
    "mutate86.py": "f1b91fd8acab469633aaafdc61c4c3f274c405c977b11866fe36578537a5dd2e",
}
NAMES = (
    ["tensor%d" % i for i in range(1, 7)]
    + ["signed%d" % i for i in range(1, 4)]
    + ["fine1", "fine2"]
    + ["polar%d" % i for i in range(1, 4)]
)


def load(p):
    with open(p) as f:
        return json.load(f)


def finite(x):
    if isinstance(x, dict):
        return all(finite(v) for v in x.values())
    if isinstance(x, list):
        return all(finite(v) for v in x)
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return math.isfinite(x)
    return isinstance(x, str) or x is None


def group(g):
    return [n for n in NAMES if n.startswith(g)]


def settings():
    """what the integer draws, by the recipe of jobs()"""
    drawn = [int(x) for x in np.random.default_rng([860, INTEGER]).integers(1, 2**31, 14)]
    want = {}
    for n, d in zip(NAMES, drawn):
        if n.startswith("tensor"):
            want[n] = dict(h=0.5, L=14, seed=d, kind="tensor", T=48)
        elif n.startswith("signed"):
            want[n] = dict(h=0.5, L=14, seed=d, kind="signed", T=36)
        elif n.startswith("fine"):
            want[n] = dict(h=0.4, L=12, seed=d, kind="tensor", T=24)
        else:
            want[n] = dict(h=0.5, L=14, seed=d, T=24)
    return want


def find_tension(x):
    """the first number stored under the key T, anywhere in the file"""
    if isinstance(x, dict):
        if isinstance(x.get("T"), float):
            return x["T"]
        x = list(x.values())
    if isinstance(x, list):
        for v in x:
            t = find_tension(v)
            if t is not None:
                return t
    return None


class Record:
    """the checks of parts 1 to 3 on one folder of outputs; `say` prints or stays silent"""

    def __init__(self, outputs, receipt, quiet=False, programs=None):
        self.programs = Path(programs) if programs else RESEARCH / "scripts" / "m5_86"
        self.out = Path(outputs)
        self.receipt = Path(receipt)
        self.quiet = quiet
        self.red = []
        self.names = []

    def check(self, name, ok, note=""):
        if not self.quiet:
            print("%s  %s%s" % ("PASS" if ok else "FAIL", name, (": " + note) if note else ""))
        self.names.append(name)
        if not ok:
            self.red.append(name)

    def at(self, n, t, k):
        return next(s[k] for s in self.R[n]["result"]["steps"] if s[0] == t)

    def part1(self):
        files = self.programs
        same = sum(
            hashlib.sha256((files / f).read_bytes()).hexdigest() == d for f, d in PROGRAMS.items()
        )
        self.check(
            "the five programs: the files, section 3 of the plan and the receipt give the same digests",
            same == 5 and load(self.receipt)["programs"] == PROGRAMS,
            "%d of 5 files" % same,
        )
        self.check(
            "seed.json holds the integer",
            load(self.out / "out" / "seed.json") == {"seed": INTEGER},
        )
        want = settings()
        self.R = {}
        same = whole = 0
        for n in NAMES:
            d = load(self.out / "out" / (n + ".json"))
            self.R[n] = d
            r = d["result"]
            same += d["given"] == want[n] and all(r[k] == want[n][k] for k in ("h", "L", "seed"))
            due = [4.0 * i for i in range(want[n]["T"] // 4 + 1)]
            width = 4 if n.startswith("polar") else 5
            whole += (
                [s[0] for s in r["steps"]] == due
                and all(len(s) == width for s in r["steps"])
                and finite(d)
            )
        self.check(
            "the 14 jobs have the settings that the plan and the integer give",
            same == 14,
            "%d of 14" % same,
        )
        self.check(
            "each has its readings every 4 a/c to its end, five numbers each (four in the control), all finite",
            whole == 14,
            "%d of 14" % whole,
        )
        files = sorted(p.name for p in (self.out / "out").iterdir())
        self.check(
            "out/ holds the 14 job files and seed.json and nothing else",
            files == sorted([n + ".json" for n in NAMES] + ["seed.json"]),
            "%d files" % len(files),
        )

    def part2(self):
        at = self.at
        for g, t, what, short in (
            ("tensor", 24.0, "six runs without a sign", "the six runs"),
            ("fine", 24.0, "two runs at the spacing 0.4 a", "the two finer runs"),
            ("signed", 28.0, "three runs with a signed start", "the three signed runs"),
        ):
            v = [at(n, t, 2) for n in group(g)]
            m = [at(n, t, 3) for n in group(g)]
            self.check(
                "%s: over 15 a of half-turn line in the mean after %g a/c" % (what, t),
                statistics.mean(v) > 15,
                "%.2f a, of %s" % (statistics.mean(v), " ".join("%.1f" % x for x in v)),
            )
            self.check(
                "   melted sites of %s by then, the largest share under 3 %%" % short,
                max(m) < 0.03,
                "%.3f %%" % (100 * max(m)),
            )
        v = [s[2] for n in group("polar") for s in self.R[n]["result"]["steps"] if s[0] >= 16]
        self.check(
            "control: no counted line in any reading from 16 a/c on",
            all(x == 0 for x in v),
            "%d readings, largest %.3f a" % (len(v), max(v)),
        )
        m = [at(n, 16.0, 3) for n in group("polar")]
        self.check(
            "   melted sites at 16 a/c under 3 %", max(m) < 0.03, "%.3f %%" % (100 * max(m))
        )
        worst = -1.0
        for n in NAMES:
            st = self.R[n]["result"]["steps"]
            worst = max([worst] + [b[1] / a[1] - 1 for a, b in zip(st, st[1:])])
        self.check(
            "the energy with that of motion does not rise by more than 1e-6 of itself from one reading to the next, 14 runs",
            worst <= 1e-6,
            "the smallest fall is %.1f %%" % (-100 * worst),
        )
        left = [
            s
            for n in group("tensor")
            for s in self.R[n]["result"]["steps"]
            if s[0] >= 40 and s[2] > 10
        ]
        self.check(
            "six runs, 40 to 48 a/c: at least four readings with over 10 a of line",
            len(left) >= 4,
            "%d of 18" % len(left),
        )
        T = find_tension(load(LADDER))
        w = [s[4] / s[2] / T for s in left] or [math.nan]
        self.median, self.lightest, self.left = statistics.median(w), min(w), left
        self.check(
            "the weight over the tension of the radial equation, median: inside 1.04 +- 0.04",
            abs(self.median - 1.04) <= 0.04,
            "%.4f" % self.median,
        )
        self.check(
            "   the lightest of these readings: inside 1.00 +- 0.05",
            abs(self.lightest - 1.00) <= 0.05,
            "%.4f" % self.lightest,
        )
        for g, t, allowed, what in (
            ("tensor", 24.0, 2, "the six runs"),
            ("fine", 24.0, 0, "the two finer runs"),
            ("signed", 28.0, 1, "the three signed runs"),
        ):
            v = [at(n, t, 2) for n in group(g)]
            low = sum(1 for x in v if x <= 10)
            self.check(
                "the condition on single runs, %s at %g a/c: at most %d with 10 a or less"
                % (what, t, allowed),
                low <= allowed,
                "%d; the shortest has %.3f a" % (low, min(v)),
            )

    def part3(self):
        at = self.at
        L = load(self.out / "lines.json")
        ok = L["word"] == "MET" and L["seed"] == INTEGER and L["not_whole"] == []
        ok = ok and len(L["lines"]) == 12 and all(x["ok"] for x in L["lines"])
        self.check(
            "lines.json: the word MET, the integer, 12 lines, all inside, no record refused", ok
        )

        def note(v):
            return "(%s)" % " ".join("%.0f" % x for x in v)

        same = (
            L["lines"][0]["value"] == note([at(n, 24.0, 2) for n in group("tensor")])
            and L["lines"][2]["value"] == note([at(n, 24.0, 2) for n in group("fine")])
            and L["lines"][4]["value"] == note([at(n, 28.0, 2) for n in group("signed")])
            and L["lines"][9]["value"] == note([s[2] for s in self.left])
            and abs(L["lines"][10]["value"] - self.median) < 1e-12
            and abs(L["lines"][11]["value"] - self.lightest) < 1e-12
        )
        self.check(
            "lines.json prints the lengths and the two weights that the job files give", same
        )
        txt = (self.out / "read.txt").read_text()
        self.check(
            "read.txt: 12 lines passed, none failed, the word MET",
            txt.count("\n  PASS") == 12 and "FAIL" not in txt and "-> MET" in txt,
        )
        rc = load(self.receipt)
        self.check(
            "the receipt names the merge commit and the integer",
            rc["merge"] == MERGE and rc["integer"] == INTEGER,
        )
        bad = sum(
            hashlib.sha256((self.out / rel).read_bytes()).hexdigest() != dg
            for rel, dg in rc["outputs"].items()
            if (self.out / rel).exists()
        )
        missing = sum(not (self.out / rel).exists() for rel in rc["outputs"])
        self.check(
            "every digest of the receipt holds",
            bad == 0 and missing == 0,
            "%d files" % len(rc["outputs"]),
        )
        there = sorted(str(p.relative_to(self.out)) for p in self.out.rglob("*") if p.is_file())
        self.check(
            "the receipt lists every file of the folder and no other",
            there == sorted(rc["outputs"]),
            "%d in the folder" % len(there),
        )

    def all(self):
        self.part1()
        self.part2()
        self.part3()
        return self.red


def part4(rec):
    T = find_tension(load(LADDER))
    want = settings()
    worst_l = worst_e = 0.0
    rows, same = [], 0
    for n in group("tensor"):
        b = load(OUTPUTS / "beside" / ("weight_%d_%s.json" % (INTEGER, n)))
        same += b["given"] == want[n]
        for s, o in zip(rec.R[n]["result"]["steps"], b["result"]):
            worst_l = max(worst_l, abs(s[2] - o["line"]))
            worst_e = max(worst_e, abs(s[4] - o["stored"]) / abs(s[4]))
            if s[0] >= 40:
                w = [
                    o[k] / o["line"] / T if o["line"] > 10 else None
                    for k in ("stored", "by_site", "by_site_52")
                ]
                rows.append((n, s[0], o["line"]) + tuple(w))
    rec.check("beside/weight: the six files have the settings of the six runs", same == 6)
    rec.check(
        "beside/weight repeats the stored lengths and energies inside of the job files",
        worst_l < 1e-6 and worst_e < 1e-9,
        "largest difference %.1e a and %.1e of the energy" % (worst_l, worst_e),
    )
    print(
        "      run      a/c   line, a   stored   site by site   the same with the outer layers of sites at half weight"
    )
    for n, t, line, a, b, c in rows:
        tail = "not weighed" if a is None else "%.3f    %.3f          %.3f" % (a, b, c)
        print("      %-8s %2.0f    %5.1f     %s" % (n, t, line, tail))
    cols = [[r[k] for r in rows if r[k] is not None] for k in (3, 4, 5)]
    print(
        "      medians %.4f, %.4f, %.4f; the lightest %.4f, %.4f, %.4f; %d readings of %d runs"
        % (
            tuple(statistics.median(c) for c in cols)
            + tuple(min(c) for c in cols)
            + (len(cols[0]), len({r[0] for r in rows if r[3] is not None}))
        )
    )
    late, same = 0.0, 0
    print(
        "      control  a/c   pieces   widest piece, a: as they are, across the faces   counted, a: as they are, across the faces"
    )
    for n in group("polar"):
        c = load(OUTPUTS / "beside" / ("control_%d_%s.json" % (INTEGER, n)))
        st = [s for s in rec.R[n]["result"]["steps"] if s[0] >= 8]
        same += (
            c["given"] == want[n]
            and len(st) == len(c["result"])
            and all(
                s[0] == x["t"]
                and abs(s[2] - x["stored"]) < 1e-9
                and abs(x["stored"] - x["plain"]["counted"]) < 1e-9
                for s, x in zip(st, c["result"])
            )
        )
        for x in c["result"]:
            print(
                "      %-8s %2.0f    %3d      %.1f, %.1f   %.1f, %.1f"
                % (
                    n,
                    x["t"],
                    x["plain"]["pieces"],
                    x["plain"]["widest"],
                    x["across"]["widest"],
                    x["plain"]["counted"],
                    x["across"]["counted"],
                )
            )
            if x["t"] >= 16:
                late = max(late, x["plain"]["counted"], x["across"]["counted"])
    rec.check(
        "beside/control: the settings of the three runs, their stored lengths, and a plain reading equal to them",
        same == 3,
    )
    rec.check("control from 16 a/c on: no counted line by either reading", late == 0)
    at = rec.at
    print(
        "      the three runs with a signed start: length of counted line, a; melted sites, %; energy inside"
    )
    for i in range(0, 10):
        t = 4.0 * i
        print(
            "      %2.0f   " % t
            + "   ".join(
                "%7.1f; %5.2f; %6.1f" % (at(n, t, 2), 100 * at(n, t, 3), at(n, t, 4))
                for n in group("signed")
            )
        )
    print("      (the length is stored as 0 before 8 a/c, where the reader is not applied)")
    w28 = [at(n, 28.0, 4) / at(n, 28.0, 2) / T for n in group("signed")]
    w36 = [at(n, 36.0, 4) / at(n, 36.0, 2) / T for n in group("signed")]
    print(
        "      their energy inside over length over the tension, which no bar reads: at 28 a/c %s; at 36 a/c %s"
        % (", ".join("%.2f" % x for x in w28), ", ".join("%.2f" % x for x in w36))
    )
    print(
        "      the six runs at 48 a/c, a: "
        + ", ".join("%.1f" % at(n, 48.0, 2) for n in group("tensor"))
    )
    print(
        "      largest melted share before 24 a/c: six and two finer runs %.1f %%, signed runs %.1f %%, control %.1f %%"
        % tuple(
            100 * max(s[3] for n in group(g) for s in rec.R[n]["result"]["steps"] if s[0] < 24)
            for g in (("tensor", "fine"), "signed", "polar")
        )
    )


def alter(name, fn):
    def m(d, rc):
        p = d / "out" / name
        x = load(p)
        fn(x)
        with open(p, "w") as f:
            json.dump(x, f)

    return m


def put(t, k, v):
    def fn(x):
        for s in x["result"]["steps"]:
            if s[0] == t:
                s[k] = v

    return fn


def scale(k, c, since):
    def fn(x):
        for s in x["result"]["steps"]:
            if s[0] >= since:
                s[k] *= c

    return fn


def several(*ms):
    def m(d, rc):
        for q in ms:
            q(d, rc)

    return m


def part5():
    def in_receipt(key, value, sub=None):
        def m(d, rc):
            x = load(rc)
            (x[sub] if sub else x)[key] = value
            with open(rc, "w") as f:
                json.dump(x, f)

        return m

    def extra(where):
        def m(d, rc):
            (d / where / "more.json").write_text("{}")

        return m

    def program(d, rc):
        shutil.copytree(RESEARCH / "scripts" / "m5_86", d.parent / "programs")
        with open(d.parent / "programs" / "polar86.py", "a") as f:
            f.write("\n")

    def integer(d, rc):
        with open(d / "out" / "seed.json", "w") as f:
            json.dump({"seed": 44}, f)

    def printed(key, value, line=None):
        def m(d, rc):
            x = load(d / "lines.json")
            if line is None:
                x[key] = value
            else:
                x["lines"][line][key] = value
            with open(d / "lines.json", "w") as f:
                json.dump(x, f)

        return m

    def word(d, rc):
        p = d / "read.txt"
        p.write_text(p.read_text().replace("-> MET", "-> NOT MET"))

    def every(g, t, k, v):
        return several(*[alter(n + ".json", put(t, k, v)) for n in group(g)])

    late = several(*[alter("tensor%d.json" % i, scale(2, 0.1, 40)) for i in (1, 2, 4, 5, 6)])
    cases = [
        (
            "the six runs at 14 a each at 24 a/c",
            every("tensor", 24.0, 2, 14.0),
            "six runs without a sign: over 15 a",
        ),
        (
            "the two finer runs at 14 a each at 24 a/c",
            every("fine", 24.0, 2, 14.0),
            "two runs at the spacing 0.4 a: over 15 a",
        ),
        (
            "the three signed runs at 14 a each at 28 a/c",
            every("signed", 28.0, 2, 14.0),
            "three runs with a signed start: over 15 a",
        ),
        (
            "5 % of one of the six runs melted at 24 a/c",
            alter("tensor2.json", put(24.0, 3, 0.05)),
            "melted sites of the six runs",
        ),
        (
            "5 % of a finer run melted at 24 a/c",
            alter("fine1.json", put(24.0, 3, 0.05)),
            "melted sites of the two finer runs",
        ),
        (
            "5 % of a signed run melted at 28 a/c",
            alter("signed3.json", put(28.0, 3, 0.05)),
            "melted sites of the three signed runs",
        ),
        (
            "a control line of 0.3 a at 20 a/c",
            alter("polar3.json", put(20.0, 2, 0.3)),
            "control: no counted line",
        ),
        (
            "4 % of the control melted at 16 a/c",
            alter("polar1.json", put(16.0, 3, 0.04)),
            "melted sites at 16",
        ),
        (
            "an energy that rises at 32 a/c",
            alter("tensor5.json", put(32.0, 1, 1e4)),
            "does not rise",
        ),
        ("late lines under 10 a in all but one run", late, "at least four readings"),
        (
            "every late weight heavier by a fifth",
            several(*[alter("tensor%d.json" % i, scale(4, 1.2, 40)) for i in range(1, 7)]),
            "median",
        ),
        (
            "one late reading lighter by a tenth",
            alter("tensor1.json", scale(4, 0.9, 48)),
            "the lightest",
        ),
        (
            "three of the six runs at 5 a at 24 a/c",
            several(*[alter("tensor%d.json" % i, put(24.0, 2, 5.0)) for i in (1, 2, 3)]),
            "the six runs at 24",
        ),
        (
            "one finer run at exactly 10 a at 24 a/c",
            alter("fine2.json", put(24.0, 2, 10.0)),
            "the two finer runs at 24",
        ),
        (
            "two signed runs at 9.9 a at 28 a/c",
            several(
                alter("signed1.json", put(28.0, 2, 9.9)), alter("signed2.json", put(28.0, 2, 9.9))
            ),
            "the three signed runs at 28",
        ),
        (
            "another disorder number in one job",
            alter("fine1.json", lambda x: x["given"].__setitem__("seed", 7)),
            "the settings",
        ),
        (
            "a reading removed from one job",
            alter("polar2.json", lambda x: x["result"]["steps"].pop()),
            "its readings",
        ),
        (
            "a number that is not finite",
            alter("tensor3.json", put(12.0, 4, math.nan)),
            "its readings",
        ),
        ("another integer in seed.json", integer, "seed.json holds"),
        ("a file in out/ that is no job", extra("out"), "nothing else"),
        ("one byte added to a program of the task", program, "the five programs"),
        (
            "a digest of a program changed in the receipt",
            in_receipt("quench86.py", "0" * 64, "programs"),
            "the five programs",
        ),
        ("the word NOT MET in lines.json", printed("word", "NOT MET"), "lines.json: the word MET"),
        (
            "another length printed in lines.json",
            printed("value", "(36 35 38)", 4),
            "lines.json prints",
        ),
        ("the word NOT MET in read.txt", word, "read.txt"),
        ("another integer in the receipt", in_receipt("integer", 44), "the receipt names"),
        (
            "a digest of the receipt changed",
            in_receipt("out/seed.json", "0" * 64, "outputs"),
            "every digest",
        ),
        (
            "a file in beside/ that the receipt does not list",
            extra("beside"),
            "the receipt lists every file",
        ),
    ]
    caught, reddened = 0, set()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def copy(mutate):
            d, rc = tmp / "outputs", tmp / "receipt.json"
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(OUTPUTS, d)
            shutil.copy(RECEIPT, rc)
            shutil.rmtree(tmp / "programs", ignore_errors=True)
            mutate(d, rc)
            own = tmp / "programs"
            rec = Record(d, rc, quiet=True, programs=own if own.exists() else None)
            try:
                rec.all()
            except Exception as e:  # a record that cannot be read to its end is refused as well
                rec.red.append("its readings: %r" % e)
            return rec

        clean = copy(lambda d, rc: None)
        for what, mutate, must in cases:
            red = copy(mutate).red
            hit = next((r for r in red if must in r), None)
            caught += hit is not None
            reddened.update(r for r in red if r in clean.names)
            print("      %-48s red: %s" % (what, (hit or "NOT NOTICED").strip()[:70]))
        red = copy(alter("signed1.json", put(28.0, 2, 9.9))).red
        allowed = not any("the condition on single runs" in r for r in red)
        print(
            "      %-48s the condition holds, as the plan allows one: %s"
            % ("one signed run at 9.9 a at 28 a/c", allowed)
        )
    never = [n for n in clean.names if n not in reddened]
    return caught, len(cases), allowed, len(clean.red), len(clean.names), never


# ---- part 6: the signed starts on finer grids
H, HALF, SIGMA = 0.5, 14, 1.0
N = 2 * int(round(HALF / H)) + 1


def kernel(k):
    """rows: the points i/k; columns: the 57 sites, with a mirror at the faces as the filter has"""
    s = SIGMA / H
    rad = int(4.0 * s + 0.5)
    norm = np.exp(-0.5 * (np.arange(-rad, rad + 1) / s) ** 2).sum()
    m = (N - 1) * k + 1
    M = np.zeros((m, N))
    for i in range(m):
        x = i / k
        for j in range(int(np.floor(x)) - rad, int(np.ceil(x)) + rad + 1):
            d = x - j
            if abs(d) > rad:
                continue
            jj = j
            while jj < 0 or jj >= N:
                jj = -jj - 1 if jj < 0 else 2 * N - 1 - jj
            M[i, jj] += np.exp(-0.5 * (d / s) ** 2) / norm
    return M


def pierced(v, edge):
    s = [np.sign((v * np.roll(v, -1, d)).sum(-1)) for d in range(3)]
    X, NN = [], []
    q = slice(edge, -edge - 1)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        f = s[i] * np.roll(s[j], -1, i) * np.roll(s[i], -1, j) * s[j] < 0
        p = np.argwhere(f[q, q, q]) + float(edge)
        p[:, [i, j]] += 0.5
        X.append(p)
        NN.append(np.full(len(p), 3 - i - j))
    return np.concatenate(X), np.concatenate(NN)


def rule(X, NN, h, near=2.5, least=4.0):
    """section 2 of the plan: the length of a line is the sum of h |t_d| over its faces, t from the
    faces within 2.5 a; faces closer than 1.5 cells are one piece; a piece counts from 4 a of width
    """
    P = X * h
    tree = cKDTree(P)
    part = np.zeros(len(P))
    for a, idx in enumerate(tree.query_ball_point(P, near)):
        Y = P[idx] - P[idx].mean(0)
        part[a] = h * abs(np.linalg.eigh(Y.T @ Y)[1][NN[a], 2])
    pr = tree.query_pairs(1.5 * h, output_type="ndarray")
    k, own = connected_components(
        coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), (len(P),) * 2), directed=False
    )
    width = np.array([np.ptp(P[own == c], axis=0).max() for c in range(k)])
    return (
        k,
        float(part.sum()),
        float(part[np.isin(own, np.nonzero(width >= least)[0])].sum()),
        float(width.max()),
    )


def part6(rec):
    want = settings()
    armed, faces_same, none_fine = 0.0, 0, 0
    print(
        "      start     spacing  pierced faces (author's)  pieces  all pieces, a  at least 4 a wide, a (author's)  widest, a  vector at the faces, median over its root mean square"
    )
    for n in group("signed"):
        theirs = load(OUTPUTS / "beside" / ("starts_%d_%s.json" % (INTEGER, n)))["result"]
        r = np.random.default_rng(want[n]["seed"])
        noise = [r.normal(size=(N,) * 3) for _ in range(3)]
        for k, t in zip((1, 2, 4), theirs):
            M = kernel(k)
            v = np.stack(
                [np.einsum("ia,jb,kc,abc->ijk", M, M, M, x, optimize=True) for x in noise], -1
            )
            if k == 1:
                ref = np.stack([gaussian_filter(x, SIGMA / H) for x in noise], -1)
                armed = max(armed, float(np.abs(v - ref).max() / np.abs(ref).max()))
            X, NN = pierced(v, 2 * k)
            pieces, every, counted, widest = rule(X, NN, H / k)
            short = np.sqrt((v[tuple(np.round(X).astype(int).T)] ** 2).sum(-1)) / np.sqrt(
                (v**2).sum(-1).mean()
            )
            print(
                "      %-8s  %.3f    %5d (%5d)             %4d    %7.1f        %6.1f (%6.1f)                  %5.2f      %.3f"
                % (
                    n,
                    H / k,
                    len(X),
                    t["faces"],
                    pieces,
                    every,
                    counted,
                    t["counted"],
                    widest,
                    float(np.median(short)),
                )
            )
            if k == 1:
                faces_same += len(X) == t["faces"] and abs(counted - t["counted"]) < 0.05
            if k == 4:
                none_fine += counted == 0 and t["counted"] == 0
    rec.check(
        "at the spacing of the runs our field equals the smoothed one to rounding",
        armed < 1e-12,
        "largest difference %.1e of the field" % armed,
    )
    rec.check(
        "at the spacing of the runs: the author's number of pierced faces and counted length, three starts",
        faces_same == 3,
    )
    rec.check(
        "at a quarter of the spacing no piece is 4 a wide, by the author's route and by ours, three starts",
        none_fine == 3,
    )


def main():
    rec = Record(OUTPUTS, RECEIPT)
    print("1. THE RECORD AGAINST THE INTEGER AND THE PLAN\n")
    rec.part1()
    print(
        "\n2. THE 12 LINES OF SECTION 4 OF THE PLAN AND THE CONDITION ON SINGLE RUNS, FROM THE JOB FILES\n"
    )
    rec.part2()
    print("\n3. THE PRINTED LINES AND THE RECEIPT\n")
    rec.part3()
    print(
        "\n4. THE FILES OF beside/ AGAINST THE JOB FILES; THE TABLES OF SECTION 5 OF THE FINDINGS\n"
    )
    part4(rec)
    print("\n5. ALTERED COPIES OF THE RECORD: PARTS 1 TO 3 MUST TURN RED\n")
    caught, cases, allowed, red, lines, never = part5()
    rec.check("the unaltered copy passes every line of parts 1 to 3", red == 0, "%d lines" % lines)
    rec.check(
        "every altered copy turns its check red", caught == cases, "%d of %d" % (caught, cases)
    )
    rec.check(
        "every line of parts 1 to 3 turns red in at least one altered copy",
        not never,
        "%d of %d" % (lines - len(never), lines) + "".join("; never: " + n.strip() for n in never),
    )
    rec.check("one signed run under 10 a leaves the condition on single runs standing", allowed)
    print("\n6. THE THREE SIGNED STARTS ON FINER GRIDS, BY ANOTHER ROUTE\n")
    part6(rec)
    print("\n%d line(s) failed" % len(rec.red))
    return 1 if rec.red else 0


if __name__ == "__main__":
    sys.exit(main())
