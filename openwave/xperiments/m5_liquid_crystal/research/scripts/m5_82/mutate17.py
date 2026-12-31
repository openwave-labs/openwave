#!/usr/bin/env python3
"""mutate17.py programs [name ...] [--json FILE]   can each line of blind17.py and check17.py fail?
mutate17.py reader OUT [--json FILE]              can each line of record17.py read OUT fail?

programs: one place of a copy of the files is spoiled, and the row that should notice runs with
one fixed integer (or check17.py runs). CAUGHT: at least one of its lines is OUT. At the end every
kind of line that the rows print must have been OUT at least once. About twenty minutes on two
cores.
reader: the numbers, words and texts of the records are changed one at a time (a little more, a
third, five more), until every line of the reader has gone from PASS to FAIL. Then the records
lose one thing at a time (a key, the end of a list or of a text), get another name or the content
of another job: the reader has to say each time that the record is not whole. OUT is not changed.
Exit code 0 only if nothing was missed.
"""

import contextlib
import copy
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = [
    "blind17.py",
    "check17.py",
    "class17.py",
    "eq17.c",
    "eq17.py",
    "light17.py",
    "radial17.py",
]
FILES += ["rows17.py", "two_body17.py"]
SEED = "11"

# name, row, file, old, new, what is spoiled
LIST = [
    (
        "lost_line",
        "lorentz",
        "blind17.py",
        'bar(R, "width across", x["across"][-1], 1.0, 0.009)',
        "pass",
        "a line that the row owes is not printed",
    ),
    (
        "lost_axis",
        "spin",
        "class17.py",
        "for k in range(12):",
        "for k in range(11):",
        "eleven axes instead of twelve",
    ),
    (
        "lost_point",
        "spin",
        "class17.py",
        "l[k].min()\n",
        "l[k].min() - 0.05\n",
        "points of the path near an edge count as lost",
    ),
    (
        "lost_reading",
        "stability",
        "rows17.py",
        "for i in range(int(T)):",
        "for i in range(int(T) - 1):",
        "the shaken charge is read once less",
    ),
    (
        "equal_pair",
        "annihilation",
        "rows17.py",
        "p = pair(b, d, -1, ax)",
        "p = pair(b, d, 1, ax)",
        "two equal charges are let go",
    ),
    (
        "every_other",
        "annihilation",
        "rows17.py",
        "        t += 1.0\n    s = [",
        "        t += 2.0\n    s = [",
        "only every other reading is made",
    ),
    (
        "tension",
        "charge",
        "eq17.c",
        "KAP = kap;",
        "KAP = .6 * kap;",
        "the axes 40 % softer than the formula of the ring is told",
    ),
    (
        "half_degree",
        "charge",
        "eq17.py",
        ".sum() / (4 * np.pi), bad",
        ".sum() / (8 * np.pi), bad",
        "the degree of a surface counted by half",
    ),
    (
        "flux",
        "coulomb",
        "eq17.c",
        "a0 += 16 * C4 / H *",
        "a0 += 16.5 * C4 / H *",
        "the energy of the flux read 3 % too large",
    ),
    (
        "drag",
        "coulomb",
        "rows17.py",
        "    b.loss = 0\n    e0 = b.en().sum()\n    rec = []\n    for i in",
        "    b.fr += 0.03\n    b.loss = 0\n    e0 = b.en().sum()\n    rec = []\n    for i in",
        "a weak friction inside the box, booked as such",
    ),
    (
        "heavy_lengths",
        "lorentz",
        "eq17.c",
        "f[a] / (H * H) - CC",
        "f[a] / (1.2 * H * H) - CC",
        "the tensor feels its slopes 17 % too weakly: its waves run slower than light",
    ),
    (
        "short_gamma",
        "lorentz",
        "eq17.py",
        "(g - 1) * np.outer(v, v) / s if s",
        "0.6 * (g - 1) * np.outer(v, v) / s if s",
        "the thrown charge contracted by 60 % of what its speed asks",
    ),
    (
        "all_ways",
        "lorentz",
        "eq17.py",
        "np.eye(3) + (g - 1) * np.outer(v, v) / s if s",
        "np.eye(3) * g if s",
        "the thrown charge contracted across its path as well",
    ),
    (
        "half_turn",
        "spin",
        "class17.py",
        "2 * np.pi * t * axis",
        "np.pi * t * axis",
        "the axes turned by half a turn instead of a whole one",
    ),
    (
        "tension_spin",
        "spin",
        "eq17.c",
        "KAP = kap;",
        "KAP = .6 * kap;",
        "the axes 40 % softer than the energy of the ball is told",
    ),
    (
        "fast_light",
        "light",
        "eq17.c",
        "-2 / (H * H * H) * P[a + 1]",
        "-2.1 / (H * H * H) * P[a + 1]",
        "the pull of the curvature 5 % too strong",
    ),
    (
        "one_way",
        "light",
        "eq17.c",
        "-2 / (H * H * H) * P[a + 1]",
        "-(d == 2 ? 2.1 : 2.) / (H * H * H) * P[a + 1]",
        "that pull 5 % too strong for links along z alone",
    ),
    (
        "glow",
        "light",
        "eq17.c",
        "t = .5 * H * dt * n,",
        "t = .5 * H * dt * n * (1 + E[9 * x + 5] * E[9 * x + 5]),",
        "all links turn faster where the field along y is strong: light acts on light",
    ),
    (
        "soft_current",
        "stability",
        "eq17.c",
        "+ KAP / (2 * C4 * H) * g[a]",
        "- KAP / (2 * C4 * H) * g[a]",
        "the turning axes push the connection the wrong way",
    ),
    (
        "half_degree_shaken",
        "stability",
        "eq17.py",
        ".sum() / (4 * np.pi), bad",
        ".sum() / (8 * np.pi), bad",
        "the degree of a surface counted by half",
    ),
    (
        "walls",
        "annihilation",
        "eq17.c",
        "t += 2 * C4 * E[9 * x + a]",
        "t += 1.8 * C4 * E[9 * x + a]",
        "what the walls take up booked 10 % too small for the connection",
    ),
    (
        "equal_signs",
        "annihilation",
        "rows17.py",
        "pair(b, d, -1, ax)",
        "pair(b, d, 1, ax)",
        "two equal charges in place of opposite ones",
    ),
    (
        "strong_pull",
        "coulomb",
        "eq17.c",
        "-2 / (H * H * H) * P[a + 1]",
        "-2.02 / (H * H * H) * P[a + 1]",
        "the pull of the curvature 1 % stronger than its energy says",
    ),
    (
        "blink",
        "annihilation",
        "rows17.py",
        "float(u.max()), int(n),",
        "float(u.max()), int(n) + (t == 25),",
        "the count of charges sees one more, at 25 a/c",
    ),
    (
        "whole_box",
        "annihilation",
        "rows17.py",
        "mid = rad(b.X) < 5.0",
        "mid = rad(b.X) < 50.0",
        "the energy near the middle summed over the whole box",
    ),
    (
        "flux_check",
        "check",
        "eq17.c",
        "a0 += 16 * C4 / H *",
        "a0 += 16.5 * C4 / H *",
        "the energy of the flux read 3 % too large",
    ),
    (
        "wrong_way",
        "check",
        "eq17.c",
        "trans(R, Q + 6 * (x + st(d)), p, 0);",
        "trans(R, Q + 6 * (x + st(d)), p, 1);",
        "in the energy, the next site brought here by the inverse rotation",
    ),
    (
        "current_check",
        "check",
        "eq17.c",
        "+ KAP / (2 * C4 * H) * g[a]",
        "- KAP / (2 * C4 * H) * g[a]",
        "the turning axes push the connection the wrong way",
    ),
    (
        "degree_check",
        "check",
        "eq17.py",
        ".sum() / (4 * np.pi), bad",
        ".sum() / (8 * np.pi), bad",
        "the degree of a surface counted by half",
    ),
    (
        "half_points",
        "check",
        "eq17.py",
        "np.rint(S / (4 * np.pi))",
        "np.rint(S / (8.1 * np.pi))",
        "the degree of a small cube counted by half",
    ),
    (
        "outside",
        "check",
        "eq17.py",
        "    return 2 * S",
        "    return 1.99 * S",
        "the energy outside the box 0.5 % too small",
    ),
    (
        "steep_ball",
        "check",
        "radial17.py",
        "(s**3 - s**2) / (3 * k)",
        "(s**3 - s**2) / (2.9 * k)",
        "the potential 3 % too strong in the equation of the ball",
    ),
    (
        "steep_line",
        "check",
        "radial17.py",
        "w + g[0] / (2 * k)",
        "w + g[0] / (1.9 * k)",
        "the potential 5 % too strong in one equation of the line",
    ),
    (
        "slow_fall",
        "check",
        "two_body17.py",
        "K / (2 * xi) ** 2 *",
        "K / (2 * xi) ** 1.98 *",
        "the force of the comparison falls as the power 1.98",
    ),
]


def kind(what):
    """a line's text without its numbers"""
    return re.sub(r"[-+]?\d+(\.\d+)?", "#", what)


def programs(names):
    out = []
    seen = {}  # row -> kinds of lines; kind -> spoiled places that turned it OUT
    for name, row, file, old, new, what in LIST:
        if names and name not in names:
            continue
        t = time.time()
        with tempfile.TemporaryDirectory(prefix="mutate17_") as d:
            for f in FILES:
                shutil.copy(os.path.join(HERE, f), d)
            path = os.path.join(d, file)
            with open(path) as f:
                text = f.read()
            js = os.path.join(d, "out.json")
            lines = []
            code = None
            if text.count(old) == 1:
                with open(path, "w") as f:
                    f.write(text.replace(old, new))
                run = ["check17.py"] if row == "check" else ["blind17.py", SEED, row]
                cmd = [sys.executable, "-B", os.path.join(d, run[0]), *run[1:]]
                code = subprocess.run(cmd + ["--json", js], capture_output=True).returncode
                if os.path.exists(js):
                    with open(js) as f:
                        lines = json.load(f)["lines"]
        bad = [x["what"] for x in lines if not x["ok"]]
        for x in lines:
            seen.setdefault((row, kind(x["what"])), set())
            if not x["ok"]:
                seen[row, kind(x["what"])].add(name)
        caught = bool(lines) and bool(bad) and code == 1
        note = "" if text.count(old) == 1 else "the place is not found once"
        out.append(dict(name=name, row=row, file=file, what=what, caught=caught, out=bad))
        print(
            "%-7s %-13s %-19s %s  [%d of %d lines out, %.0f s] %s"
            % (
                "CAUGHT" if caught else "MISSED",
                row,
                name,
                what,
                len(bad),
                len(lines),
                time.time() - t,
                note,
            ),
            flush=True,
        )
    print("\nkinds of lines, and the spoiled places that turned them OUT")
    never = []
    for (row, k), who in sorted(seen.items()):
        if k.startswith("stopped"):
            continue
        print("  %-13s %-75s %s" % (row, k[:75], ", ".join(sorted(who)) or "NEVER"))
        if not who:
            never.append(row + ": " + k)
    n = sum(o["caught"] for o in out)
    print(
        "\n%d of %d spoiled places caught; %d kinds of lines never OUT" % (n, len(out), len(never))
    )
    return dict(spoiled=out, never=never), n == len(out) and (bool(names) or not never)


def leaves(x, path=()):
    """places of a record to change one by one; a list of more than 60 numbers is one place"""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (k,))
    elif isinstance(x, list):
        if x and all(isinstance(v, (int, float)) for v in x) and len(x) > 60:
            yield path
        else:
            for i, v in enumerate(x):
                yield from leaves(v, path + (i,))
    else:
        yield path


def other(v, k):
    """another value for a place: 0 a little more, 1 a third, 2 five more"""
    if isinstance(v, bool):
        return not v
    if isinstance(v, (int, float)):
        return (v * 1.07 + 0.07, v / 3, v + 5)[k]
    if isinstance(v, str):
        return v.replace("1", "x").replace("0", "1") if v else "x"
    if isinstance(v, list):
        return [other(w, k) for w in v]
    return 7  # None


# what the records hold and the reader does not use
SPARE = {
    "ladder": "over time line_radius line_z T slopes",
    "exit": "held steps.3",
    "tail": "E",
    "pair": "full E1 strength_raw drift",
    "release": "M off mid E loss kin degree",
    "throw": "off_line E_start E1 t path",
    "class": "tilt",
    "light": "",
    "shake": "E E0 ledger after centre end",
    "meet": "met last low ledger left middle",
}


def spare(name, path):
    """is this place one of those? steps.3 is the third entry of every one of the steps"""
    words = SPARE[name.split("_")[0]].split()
    if any(q in words for q in path):
        return True
    return len(path) > 2 and "%s.%s" % (path[0], path[2]) in words


def losses(x, path=()):
    """everything that a record can lose; of the entries of a list the first, the middle and the
    last are gone into"""
    if isinstance(x, dict):
        for k, v in x.items():
            yield path + (k,)
            yield from losses(v, path + (k,))
    elif isinstance(x, list) and x:
        yield path + (len(x) - 1,)
        for i in sorted({0, len(x) // 2, len(x) - 1}):
            yield from losses(x[i], path + (i,))
    elif isinstance(x, str) and x:
        yield path + (-1,)


def without(d, path):
    """a copy of d that has lost what stands at the end of the path"""
    d = copy.deepcopy(d)
    *way, last = path
    if last == -1:
        *way, last = way
    x = d
    for q in way:
        x = x[q]
    if path[-1] == -1:
        x[last] = x[last][:-1]
    else:
        del x[last]
    return d


def cut(folder):
    """records that are not whole: does the reader say so?"""
    import record17

    missed = []
    total = 0
    for g, jobs in record17.JOBS.items():
        D = {}
        for n in jobs:
            with open(os.path.join(folder, n + ".json")) as f:
                D[n] = json.load(f)
        for n, job in jobs.items():
            if record17.wrong(n, job, D[n]):
                missed.append(n + " is not whole itself")
            for p in losses(D[n]["result"]):
                if spare(n, p):
                    continue
                total += 1
                if not record17.wrong(n, job, dict(D[n], result=without(D[n]["result"], p))):
                    missed.append("%s without %s" % (n, "/".join(map(str, p))))
            for m in jobs:
                total += 1
                if m == n and not record17.wrong(n, job, dict(D[n], job="another")):
                    missed.append(n + " under another name")
                if m != n and not record17.wrong(n, job, dict(D[n], result=D[m]["result"])):
                    missed.append("%s with the content of %s" % (n, m))
    print("\nrecords that are not whole: %d of %d noticed" % (total - len(missed), total))
    for m in missed:
        print("  NOT NOTICED: " + m)
    return total, missed


def reader(folder):
    import record17

    record17.OUT.clear()
    quiet = contextlib.redirect_stdout(io.StringIO())
    ball, _ = record17.radial17.ball(0.35, R=60.0)
    line, _ = record17.radial17.line(0.35, R=40.0)
    R = dict(ball=ball["E"], T=line["T"])
    never = []
    total = 0
    for g, jobs in record17.JOBS.items():
        J = {}
        for n in jobs:
            path = os.path.join(folder, n + ".json")
            if not os.path.exists(path):
                print("%s: %s is missing: this row was not tested" % (g, n))
                never.append("%s: no record of %s" % (g, n))
                break
            with open(path) as f:
                J[n] = json.load(f)["result"]
        if len(J) < len(jobs):
            continue
        read = record17.READ[g]

        def lines(K):
            record17.OUT.clear()
            with quiet:
                try:
                    read(K, R)
                except Exception:
                    return None  # the reader stops: no line is a pass, but none is tested
            return [o["ok"] for o in record17.OUT]

        base = lines(J)
        names = [o["what"].strip() for o in record17.OUT]
        hit = [0] * len(base)
        tried = 0
        for p, k in ((p, k) for p in list(leaves(J)) for k in range(3)):
            if all(hit):
                break
            tried += 1
            x = J
            for q in p[:-1]:
                x = x[q]
            keep = x[p[-1]]
            x[p[-1]] = other(copy.deepcopy(keep), k)
            got = lines(J)
            x[p[-1]] = keep
            if got is not None and len(got) == len(base):
                hit = [h + (b and not o) for h, b, o in zip(hit, base, got)]
        total += len(base)
        n = sum(h > 0 for h in hit)
        print("%s: %d of %d lines failed at least once in %d changes" % (g, n, len(base), tried))
        for h, b, w in zip(hit, base, names):
            if not b:
                print("  this line is a FAIL on the records themselves: %s" % w)
            if not h:
                never.append(g + ": " + w)
                print("  NEVER FAILS: %s" % w)
    print("\n%d lines, %d never fail" % (total, len(never)))
    n, missed = cut(folder) if not any("no record of" in w for w in never) else (0, ["not tested"])
    out = dict(lines=total, never=never, cuts=n, not_noticed=missed)
    return out, total > 0 and not never and not missed


def main():
    arg = sys.argv[1:]
    js = None
    if "--json" in arg:
        i = arg.index("--json")
        js = arg[i + 1]
        del arg[i : i + 2]
    if not arg or arg[0] not in ("programs", "reader") or (arg[0] == "reader" and len(arg) != 2):
        sys.exit(__doc__)
    sys.dont_write_bytecode = True
    sys.path.insert(0, HERE)
    o, ok = programs(arg[1:]) if arg[0] == "programs" else reader(arg[1])
    if js:
        with open(js, "w") as f:
            json.dump(o, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
