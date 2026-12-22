"""M13.1 packet check: nothing in the rooms' packet can carry a target.

Mechanical audit of the four files that enter the clean rooms (research/m13_1/packet/), per
dev_docs/CLEAN_ROOM_STANDARDS.md section 4:

  1. withheld vocabulary: no name of the framework, its author, this platform or the column, no
     name of the model or of its physical reading, no word about a reference or a tolerance;
  2. numbers: every numeric token is one the definition, the requests or the file layout need, and
     no decimal literal appears, so neither a reference value nor a figure derived from one can;
  3. structures: no negative power, no value given for N, no relation between the terms;
  4. each check is mutation-tested: a planted violation must turn it red.

With --words-only DIR it scans a room's returns before they are handed to the audit room: names of
the framework, its author and this platform, and hash-like runs. Every hit is printed for the
designer to read. profiles.json must hold number strings only.

Run from the repository root:
    python3 openwave/xperiments/m13_emergence/research/scripts/m13_1_packet_check.py
Writes research/data/m13_1_packet_check.json and exits 1 on any violation.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKET = HERE.parent / "m13_1" / "packet"
OUT = HERE.parent / "data" / "m13_1_packet_check.json"
FILES = ("TASK.md", "TASK_AUDIT.md", "OPENING_PROMPT.md", "OPENING_PROMPT_AUDIT.md")

NAMES = [
    r"emergence", r"vantasner\w*", r"woods", r"openwave", r"models\.md", r"m13(\.\d+)?",
    r"p26[0-9]", r"zenodo", r"adkins", r"nappi", r"skyrm\w*",
]  # fmt: skip
WITHHELD = NAMES + [
    r"authors?", r"columns?", r"applica\w*", r"certif\w*", r"reference", r"commit\w*", r"hash\w*",
    r"tolerances? of", r"within a tolerance", r"agree\w*", r"predict\w*", r"expected value",
    r"target values?", r"hedgehog", r"soliton\w*", r"pions?", r"baryon\w*", r"nucle\w*",
    r"omega", r"vector", r"chiral", r"topolog\w*", r"winding", r"degree", r"virial", r"derrick",
    r"inertia", r"rotor\w*", r"rotat\w*", r"clock\w*", r"toroid\w*", r"stiff\w*", r"shear\w*",
    r"convex\w*", r"stable", r"stability", r"yukawa", r"dipole", r"gauss\w*", r"charge\w*",
    r"energ\w*", r"mass", r"massive", r"massless",
    r"identit\w*",
    r"integers?",
    r"conserv\w*",
    r"mesons?",
    r"proca",
    r"sigma",
    r"spin\w*",
    r"isospin\w*",
    r"moments?",
    r"curvature",
]  # fmt: skip
# Every integer the definition, the requests and the file layout need. Nothing else may appear.
ALLOWED_NUMBERS = {
    "0", "1", "2", "3", "4", "8", "9", "10", "12", "15", "20", "24", "4000", "4001",
}  # fmt: skip
# Lines that would state a tolerance or a relation the gates use.
STRUCTURES = {
    "a power that could be a tolerance": r"\d[eE][-+]?\d|(\^|\*\*)\s*\(?\s*-\s*\d",
    "a value given for N": r"\bN`?\s*(=|is|equals)\s*1\b",
    "a relation between terms": r"T[1-5][^=\n]*=[^=\n]*T[1-5]",
}
HASHLIKE = r"(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{12,}"
NUMBER = r"[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?"


def words(text, patterns):
    low = text.lower()
    return [
        m.group(0)
        for pat in patterns
        for m in re.finditer(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", low)
    ]


def violations(text):
    found = [f"withheld word: {w!r}" for w in words(text, WITHHELD)]
    found += [f"decimal literal: {m.group(0)}" for m in re.finditer(r"\d*\.\d+", text)]
    found += [f"hex run: {m.group(0)}" for m in re.finditer(r"[0-9a-f]{8,}", text.lower())]
    found += [
        f"structure: {label}: {m.group(0)!r}"
        for label, pat in STRUCTURES.items()
        for m in re.finditer(pat, text)
    ]
    for m in re.finditer(r"(?<![A-Za-z_\d.])\d+(?![\d.]*\d)", text):
        if m.group(0) not in ALLOWED_NUMBERS:
            found.append(f"number outside the declared set: {m.group(0)}")
    return found


def scan_returns(folder):
    hits = {}
    for f in sorted(Path(folder).rglob("*")):
        if not f.is_file():
            continue
        if f.name == "profiles.json":
            data = json.loads(f.read_text())
            want = {"A": {"F", "dF", "w", "dw", "s", "ds"}, "B": {"F", "dF", "w", "dw"}}
            shape = {k: set(v) for k, v in data.items()} == want
            bad = [
                v
                for part in data.values()
                for series in part.values()
                for v in series
                if not isinstance(v, str) or not re.fullmatch(NUMBER + "|nan", v.lower())
            ]
            sizes = {len(series) for part in data.values() for series in part.values()}
            if bad or not shape or sizes != {4001}:
                hits[f.name] = [f"shape {shape}, sizes {sorted(sizes)}, {len(bad)} not a number"]
        elif f.suffix in (".py", ".md", ".json", ".txt"):
            low = f.read_text(errors="replace").lower()
            nums = re.sub(rf"(?<![0-9a-z.]){NUMBER}(?![0-9a-z.])", " ", low)
            h = words(low, NAMES) + [m.group(0) for m in re.finditer(HASHLIKE, nums)]
            if h:
                hits[f.name] = sorted(set(h))
    for name, h in hits.items():
        print(f"{name}: {h}")
    print(
        "no hits" if not hits else f"{len(hits)} file(s) with hits: read each before the handoff"
    )
    return 0 if not hits else 1


# Each planted line is caught by the rule named in its label.
PLANTS = {
    "a model name": ("This is the Adkins-Nappi system.", "withheld word"),
    "a framework name": ("It comes from Emergence.", "withheld word"),
    "a physical reading": ("The field w is a massive vector.", "withheld word"),
    "an identity by name": ("Check the virial relation.", "withheld word"),
    "a decimal value": ("The answer is close to 7.25.", "decimal literal"),
    "a decimal with no leading digit": ("The answer is close to .25.", "decimal literal"),
    "an undeclared integer": ("The answer is close to 93.", "number outside"),
    "a bare hash": ("Then check c20295bb54954568d5dd86fd.", "hex run"),
    "the value of N": ("The integral N is 1.", "structure"),
    "a tolerance as a power": ("Checked to 10^-4.", "structure"),
    "a tolerance in brackets": ("Checked to 10^(-4).", "structure"),
    "a tolerance in e notation": ("Checked to 1e-4.", "structure"),
    "a relation between terms": ("T5 = 2 * (T3 + T4)", "structure"),
    "a word about a reference": ("Compare with the reference file.", "withheld word"),
}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--words-only":
        return scan_returns(sys.argv[2])
    record, ok = {"files": {}, "violations": {}, "mutations": {}}, True
    for name in FILES:
        raw = (PACKET / name).read_bytes()
        v = violations(raw.decode("utf-8"))
        record["files"][name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        record["violations"][name] = v
        ok &= not v
        print(f"{record['files'][name]['sha256']}  {len(raw):5d}  {name}  violations: {len(v)}")
        for item in v:
            print("   ", item)
    base = (PACKET / "TASK.md").read_text()
    before = len(violations(base))
    for label, (line, rule) in PLANTS.items():
        new = violations(base + "\n" + line + "\n")
        caught = len(new) > before and any(item.startswith(rule) for item in new)
        record["mutations"][label] = "caught" if caught else "MISSED"
        ok &= caught
    record["verdict"] = "clean" if ok else "violations"
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    print("mutations:", record["mutations"])
    print(record["verdict"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
