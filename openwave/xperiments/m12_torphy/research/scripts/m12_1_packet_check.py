"""M12.1 packet check: nothing in the rooms' packet can carry a target.

Mechanical audit of the four files that enter the clean rooms
(research/m12_1/packet/), per dev_docs/CLEAN_ROOM_STANDARDS.md section 4:

  1. withheld vocabulary: no name of the framework, its author, this platform or
     the column, nothing about the reference value or its commitment, and no word
     that names a mode, a branch or a closed-form frequency;
  2. numbers: every numeric token is one the system, the preparation, the scheme
     and the requested outputs need, and no decimal literal appears;
  3. each check is mutation-tested: a planted violation must turn it red.

With --words-only DIR it scans a room's returns before they are handed to the audit
room: names of the framework, its author and this platform, and hash-like runs; every
hit is printed for the designer to read.

Run from the repository root:
    python3 openwave/xperiments/m12_torphy/research/scripts/m12_1_packet_check.py
Writes research/data/m12_1_packet_check.json and exits 1 on any violation.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKET = HERE.parent / "m12_1" / "packet"
OUT = HERE.parent / "data" / "m12_1_packet_check.json"
FILES = ("TASK.md", "TASK_AUDIT.md", "OPENING_PROMPT.md", "OPENING_PROMPT_AUDIT.md")

# Names and outcome words the rooms must not be handed. Word-bounded, case-insensitive.
WITHHELD = [
    r"torus", r"torphy", r"lekcja", r"modulo", r"fiedorowicz\w*", r"szymon", r"openwave",
    r"models\.md", r"m12(\.\d+)?", r"columns?", r"authors?", r"applica\w*", r"certif\w*",
    r"reference", r"salt\w*", r"hash\w*", r"sha", r"sha-?256", r"commit\w*", r"reveal\w*",
    r"plasma", r"photon\w*", r"maxwell", r"gauss\w*", r"electr\w*", r"magnet\w*",
    r"charge\w*", r"bogoliubov", r"dispersion", r"longitudinal", r"transverse",
    r"gap\w*", r"linear\w*", r"continuum", r"continuous", r"predict\w*", r"expected value",
    r"target values?", r"tolerances? of", r"agree\w*", r"modes?", r"oscillat\w*",
    r"frequenc\w*", r"density", r"nonlinear\w*", r"superfluid\w*", r"sound",
]
# Every integer the definition, the requests and the file layout need. Nothing else may appear.
ALLOWED_NUMBERS = {"0", "1", "2", "3", "4", "8", "10", "17", "20", "32", "3999", "4000"}


def violations(text):
    found = []
    low = text.lower()
    for pat in WITHHELD:
        for m in re.finditer(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", low):
            found.append(f"withheld word: {m.group(0)!r}")
    for m in re.finditer(r"\d*\.\d+", text):
        found.append(f"decimal literal: {m.group(0)}")
    for m in re.finditer(r"[0-9a-f]{8,}", low):
        found.append(f"hex run: {m.group(0)}")
    for m in re.finditer(r"(?<![A-Za-z_\d.])\d+(?![\d.]*\d)", text):
        if m.group(0) not in ALLOWED_NUMBERS:
            found.append(f"number outside the declared set: {m.group(0)}")
    return found


def strip_names(text):
    """Identifiers that carry a digit by name, not a value (z_r1, z_r2, d_0, d_4000 as an index)."""
    text = re.sub(r"\bz_r[12]\b", "ID", text)
    return re.sub(r"\bd_(0|4000)\b", "ID", text)


# Names only, for the returns scan: the solver's ordinary vocabulary (density, mode, linear,
# frequency) is read by the designer in solve.py, not gated on.
NAMES = [r"torus", r"torphy", r"lekcja", r"fiedorowicz\w*", r"szymon", r"openwave", r"models\.md", r"m12(\.\d+)?"]
HASHLIKE = r"(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{12,}"

if len(sys.argv) == 3 and sys.argv[1] == "--words-only":
    # Scan a room's returns before they are handed to another room: names of the framework,
    # its author or this platform, and hash-like runs (letters a-f and digits, 12 or more).
    # d_series.json must be a list of number strings and nothing else.
    hits = {}
    for f in sorted(Path(sys.argv[2]).rglob("*")):
        if not f.is_file():
            continue
        if f.name == "d_series.json":
            vals = json.loads(f.read_text())
            bad = [v for v in vals if not isinstance(v, str) or not re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?|nan", v.lower())]
            if bad or len(vals) != 4001:
                hits[f.name] = [f"{len(vals)} entries, {len(bad)} not a number string"]
            continue
        if f.suffix in (".py", ".md", ".json", ".txt"):
            low = f.read_text(errors="replace").lower()
            h = [m.group(0) for pat in NAMES for m in re.finditer(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", low)]
            nums = re.sub(r"(?<![0-9a-z.])[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?(?![0-9a-z.])", " ", low)
            h += [m.group(0) for m in re.finditer(HASHLIKE, nums)]
            if h:
                hits[f.name] = sorted(set(h))
    for name, h in hits.items():
        print(f"{name}: {h}")
    print("no hits" if not hits else f"{len(hits)} file(s) with hits: read each before the handoff")
    sys.exit(0 if not hits else 1)

record = {"files": {}, "mutations": {}, "violations": {}}
ok = True
for name in FILES:
    raw = (PACKET / name).read_bytes()
    text = strip_names(raw.decode("utf-8"))
    v = violations(text)
    record["files"][name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    record["violations"][name] = v
    ok &= not v

# Mutation tests: each planted line must be caught, on the real task file.
base = strip_names((PACKET / "TASK.md").read_text())
assert not violations(base), f"mutation baseline is not clean: {violations(base)}"
PLANTS = {
    "a framework name": "This system comes from Torus Physics.",
    "a mode word": "The density oscillation is a longitudinal mode.",
    "a decimal value": "The answer is close to 0.5192.",
    "an undeclared integer": "Use 93 percent of the steps.",
    "a commitment word": "Compare with the salted file afterwards.",
    "a decimal with no leading digit": "The answer is close to .5192.",
    "a bare hex hash": "Then check c20295bb54954568d5dd86fd0383a24a3c8148dca6.",
    "a frequency word": "Report the frequency you find.",
}
for label, line in PLANTS.items():
    caught = bool(violations(base + "\n" + line + "\n"))
    record["mutations"][label] = "caught" if caught else "MISSED"
    ok &= caught

record["verdict"] = "clean" if ok else "violations"
OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
for name, meta in record["files"].items():
    print(f"{meta['sha256']}  {meta['bytes']:5d}  packet/{name}  violations: {len(record['violations'][name])}")
for name, v in record["violations"].items():
    for item in v:
        print(f"  {name}: {item}")
print("mutations:", record["mutations"])
print(record["verdict"])
sys.exit(0 if ok else 1)
