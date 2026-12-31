"""M5.82, the maintainers' checks of the record of the registered run (review of pull request #870).

Written by an AI agent working for the maintainers. It reads files as text and JSON and imports or
runs no program of the task. Two parts:

  1. The record against itself and against the plan: the digests of the receipt and that no file
     of the outputs folder is unlisted; the eleven programs against the digests of the task page,
     at the merge commit of the plan as well; the reader's output of part A, with a share of each
     bar computed here; the author's record from before the merge, its lines and the stored
     results of its 36 jobs against the 36 raw records of this run; the output of part B; and
     the two tables of the findings page against both.
  2. The maintainers' rerun of part B against the author's output. The rerun was made with
     the integer 3372542408, with the eleven programs exported from the merge commit of the plan,
     on one core, inside a sandbox with the network denied; the compiled library was built from
     the pinned eq17.c before the sandbox started (-O3 -ffast-math -march=native -DNOOMP) and
     handed to eq17.py through a stand-in for the compiler. A first start had printed the
     settings of the first row and stopped at the build of the library, on a fault of that
     stand-in, before any field was computed; the second start ran to its end. Its output is
     data/m5_82_maintainer_part_b_rerun.json and .txt. Part A was not run again.

  python3 m5_82_maintainer_record_checks.py

The recorded output is data/m5_82_maintainer_record_checks.txt.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
OUT = RESEARCH / "data" / "m5_82_outputs"
MERGE = "c904e9c86d867890b672593cb252f0582327e145"
PROGRAMS = "openwave/xperiments/m5_liquid_crystal/research/scripts/m5_82/"
results = []


def line(name, passed, detail=""):
    results.append(bool(passed))
    print(("ok   " if passed else "FAIL ") + name + (" | " + str(detail) if detail else ""))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def share(entry, value_key, wanted_key):
    """Largest distance of a line's values from the wanted value, over its bar; None without a bar."""
    if entry.get("bar") in (None, "") or entry.get(value_key) in (None, "", []):
        return None
    values = entry[value_key] if isinstance(entry[value_key], list) else [entry[value_key]]
    try:
        return max(abs(float(v) - float(entry[wanted_key])) for v in values) / float(entry["bar"])
    except (TypeError, ValueError):
        return None


def leaves(tree, path=""):
    """Every entry of a nested record, with its place."""
    if isinstance(tree, dict):
        for key in sorted(tree):
            yield from leaves(tree[key], f"{path}/{key}")
    elif isinstance(tree, list):
        for i, item in enumerate(tree):
            yield from leaves(item, f"{path}/{i}")
    else:
        yield path, tree


def raw_apart(stored, raw):
    """Compare two sets of job results entry by entry.

    Returns whether the places agree, the largest relative difference of the numbers of size 1e-9
    or more with their count, the largest absolute difference of the smaller numbers with their
    count, and the count of the other entries (text, yes or no, empty) with how many differ.
    """
    places, rel, n_rel, tiny, n_tiny, other, other_off = True, 0.0, 0, 0.0, 0, 0, 0
    if sorted(stored) != sorted(raw):
        return False, rel, n_rel, tiny, n_tiny, other, other_off
    for job in sorted(raw):
        a, b = dict(leaves(stored[job])), dict(leaves(raw[job]))
        if set(a) != set(b):
            places = False
            continue
        for place, x in a.items():
            y = b[place]
            if isinstance(x, bool) or not isinstance(x, (int, float)):
                other += 1
                other_off += x != y
            elif max(abs(x), abs(y)) >= 1e-9:
                n_rel += 1
                rel = max(rel, abs(x - y) / max(abs(x), abs(y)))
            else:
                n_tiny += 1
                tiny = max(tiny, abs(x - y))
    return places, rel, n_rel, tiny, n_tiny, other, other_off


def table_rows(text, start, stop):
    block = text.split(start)[1].split(stop)[0]
    rows = [r for r in block.split("\n") if r.startswith("| ")]
    return [[c.strip() for c in r.strip().strip("|").split(" | ")] for r in rows[2:]]


def record_checks():
    receipt = json.loads((RESEARCH / "data" / "m5_82_receipt.json").read_text())
    outputs, programs = receipt["outputs"], receipt["programs"]
    wrong = [k for k, v in outputs.items() if not (OUT / k).exists() or sha(OUT / k) != v]
    line(f"receipt: {len(outputs)} outputs, each with its digest", not wrong, wrong[:3])
    on_disk = sorted(
        os.path.relpath(os.path.join(d, f), OUT) for d, _, fs in os.walk(OUT) for f in fs
    )
    line(
        "receipt: no file of the outputs folder is unlisted",
        on_disk == sorted(outputs),
        len(on_disk),
    )
    page = (RESEARCH / "tasks" / "m5_82_task_details.md").read_text(encoding="utf-8")
    pinned = dict(re.findall(r"\| `([^`]+)`, \d+ lines \|[^|]*\| `([0-9a-f]{64})` \|", page))
    line("programs: eleven digests on the task page", len(pinned) == 11, len(pinned))
    here = {k: sha(RESEARCH / "scripts" / "m5_82" / k) for k in pinned}
    line("programs: the files in this tree equal the task page", here == pinned)
    root = subprocess.run(
        ["git", "-C", str(RESEARCH), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    at_merge = {}
    for k in pinned:
        blob = subprocess.run(
            ["git", "-C", root, "show", f"{MERGE}:{PROGRAMS}{k}"], capture_output=True
        ).stdout
        at_merge[k] = hashlib.sha256(blob).hexdigest()
    line(
        "programs: the files at the merge commit of the plan equal the task page",
        at_merge == pinned,
    )
    line(
        "programs: the receipt's digests equal the task page",
        {os.path.basename(k): v for k, v in programs.items()} == pinned,
    )
    part_a = json.loads((OUT / "part_a" / "lines.json").read_text())
    lines_a = part_a["lines"]
    line(
        "part A: 70 lines, all inside, 8 groups MET, no record not whole",
        len(lines_a) == 70
        and all(x["ok"] for x in lines_a)
        and list(part_a["words"].values()) == ["MET"] * 8
        and not part_a["not_whole"],
    )
    shares_a = [share(x, "values", "wanted") for x in lines_a]
    with_bar = [s for s in shares_a if s is not None]
    line(
        "part A: the share of the bar computed here is below 1 on every line with a bar",
        max(with_bar) < 1,
        f"{len(with_bar)} lines, largest {max(with_bar):.3f}",
    )
    author_record = json.loads((RESEARCH / "data" / "m5_82_author_record.json").read_text())
    before = author_record["lines"]
    same = [(a["row"], a["what"], a["ok"]) for a in before] == [
        (b["row"], b["what"], b["ok"]) for b in lines_a
    ]
    line("record from before the merge: the same 70 lines and verdicts", same)
    moved = 0.0
    for a, b in zip(before, lines_a):
        if share(b, "values", "wanted") is None:
            continue
        va = a["values"] if isinstance(a["values"], list) else [a["values"]]
        vb = b["values"] if isinstance(b["values"], list) else [b["values"]]
        moved = max(moved, max(abs(float(x) - float(y)) for x, y in zip(va, vb)) / float(b["bar"]))
    line(
        "record from before the merge: no value moved by more than 4.3e-07 of its bar",
        moved <= 4.35e-7,
        f"{moved:.2e}",
    )
    stored = {k: v["result"] for k, v in author_record["files"].items()}
    raw = {
        f.stem: json.loads(f.read_text())["result"]
        for f in sorted((OUT / "part_a").glob("*.json"))
        if f.name != "lines.json"
    }
    places, rel, n_rel, tiny, n_tiny, other, other_off = raw_apart(stored, raw)
    line(
        "raw records of part A: 36 jobs, with the same entries as the stored results from before the merge",
        len(raw) == 36 and places and other_off == 0,
        f"{n_rel + n_tiny} numbers, {other} other entries, {other_off} of them differ",
    )
    line(
        "raw records of part A: no number differs by more than 1e-09 of its size (the stored copy keeps ten digits)",
        rel < 1e-9 and tiny < 1e-12,
        f"largest {rel:.1e} on {n_rel} numbers; {n_tiny} numbers below 1e-09 differ by at most {tiny:.1e}",
    )
    # arming: an altered copy of one raw record must be seen
    altered = json.loads(json.dumps(raw))
    job = sorted(altered)[0]
    place = next(k for k, v in altered[job].items() if isinstance(v, float) and abs(v) >= 1e-9)
    altered[job][place] *= 1 + 1e-6
    seen = raw_apart(stored, altered)[1]
    line(
        "armed: a raw number moved by a millionth of its size is seen", seen >= 1e-9, f"{seen:.1e}"
    )
    part_b = json.loads((OUT / "part_b_3372542408_run1.json").read_text())
    lines_b = part_b["lines"]
    line(
        "part B: integer 3372542408, 34 lines, all inside",
        part_b["seed"] == 3372542408 and len(lines_b) == 34 and all(x["ok"] for x in lines_b),
    )
    shares_b = [share(x, "value", "predicted") for x in lines_b]
    with_bar_b = [s for s in shares_b if s is not None]
    line(
        "part B: the share of the bar computed here is below 1 on every line with a bar",
        max(with_bar_b) < 1,
        f"{len(with_bar_b)} lines, largest {max(with_bar_b):.3f}",
    )
    printed = (OUT / "part_b_3372542408_run1.txt").read_text()
    line(
        "part B: the printed output has 34 lines inside, 7 rows RETURNED and none not returned",
        len(re.findall(r"^   in  ", printed, flags=re.M)) == 34
        and printed.count("-> RETURNED") == 7
        and "not returned none" in printed,
    )
    findings = (RESEARCH / "tasks" / "m5_82_findings.md").read_text(encoding="utf-8")
    rows_a = table_rows(findings, "## 3. Part A", "## 4. Part B")
    rows_b = table_rows(findings, "## 4. Part B", "## 5. What")
    line(
        "findings: 70 rows for part A and 34 for part B",
        (len(rows_a), len(rows_b)) == (70, 34),
        f"{len(rows_a)}, {len(rows_b)}",
    )
    off = 0
    for cells, s in zip(rows_a, shares_a):
        if s is not None and cells[5] and abs(float(cells[5].rstrip(" %")) - 100 * s) > 0.51:
            off += 1
    line(
        "findings: every share of the part A table equals the share computed here",
        off == 0,
        f"{off} differ",
    )
    off = 0
    for cells, entry, s in zip(rows_b, lines_b, shares_b):
        if s is None:
            continue
        digits = len(cells[2].split(".")[-1]) if "." in cells[2] else 0
        if abs(float(cells[2]) - float(entry["value"])) > 0.6 * 10**-digits:
            off += 1
        if abs(float(cells[5].rstrip(" %")) - 100 * s) > 0.51:
            off += 1
    line(
        "findings: every value and share of the part B table equals the record, to the printed digits",
        off == 0,
        f"{off} differ",
    )
    return lines_b, printed


def rerun_checks(lines_b, printed):
    rerun = json.loads((RESEARCH / "data" / "m5_82_maintainer_part_b_rerun.json").read_text())
    mine = rerun["lines"]
    line("rerun: the same integer and 34 lines", rerun["seed"] == 3372542408 and len(mine) == 34)
    line(
        "rerun: the same row, text, expectation and bar on every line",
        all(
            (a["row"], a["what"], a.get("predicted"), a.get("bar"))
            == (b["row"], b["what"], b.get("predicted"), b.get("bar"))
            for a, b in zip(mine, lines_b)
        ),
    )
    line(
        "rerun: every line inside its bar",
        all(a["ok"] for a in mine),
        f"{sum(a['ok'] for a in mine)} of 34",
    )
    apart, closest, n = 0.0, 0.0, 0
    for a, b in zip(mine, lines_b):
        s = share(a, "value", "predicted")
        if s is None:
            continue
        n += 1
        closest = max(closest, s)
        apart = max(apart, abs(float(a["value"]) - float(b["value"])) / float(a["bar"]))
    line(
        "rerun: no value differs from the author's by more than 1e-06 of its bar",
        apart < 1e-6,
        f"largest {apart:.1e}, on {n} lines with a value and a bar",
    )
    print(f"     rerun: the line closest to its bar is at {closest:.3f} of it")

    def no_times(text):
        out = []
        for row in text.rstrip("\n").split("\n"):
            row = re.sub(r", \d+ s\)", ", N s)", row.rstrip())
            out.append(re.sub(r"; \d+ s$", "; N s", row))
        return out

    mine_printed = (RESEARCH / "data" / "m5_82_maintainer_part_b_rerun.txt").read_text()
    a, b = no_times(mine_printed), no_times(printed)
    differ = sum(x != y for x, y in zip(a, b))
    line(
        "rerun: the printed output equals the author's apart from run times",
        len(a) == len(b) and differ == 0,
        f"{len(a)} lines, {differ} differ",
    )
    # arming: an altered copy of the rerun must be seen
    altered = json.loads(json.dumps(mine))
    first = next(x for x in altered if share(x, "value", "predicted") is not None)
    first["value"] = float(first["value"]) + 0.001 * float(first["bar"])
    seen = max(
        abs(float(a["value"]) - float(b["value"])) / float(a["bar"])
        for a, b in zip(altered, lines_b)
        if share(a, "value", "predicted") is not None
    )
    line("armed: a value moved by a thousandth of its bar is seen", seen >= 1e-6, f"{seen:.1e}")


if __name__ == "__main__":
    print("part 1: the record against itself and against the plan")
    b_lines, b_printed = record_checks()
    print("part 2: the maintainers' rerun of part B against the author's output")
    rerun_checks(b_lines, b_printed)
    print(f"{sum(results)} of {len(results)} checks ok")
    sys.exit(0 if all(results) else 1)
