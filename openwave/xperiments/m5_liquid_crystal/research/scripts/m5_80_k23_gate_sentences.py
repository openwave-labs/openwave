# M5.80, K-23: the nine gate sentences of versions 4.0 and 4.1, token by token
# the check added by Amendment 1; made after the freeze of the reading
# run from the repository root: python3 openwave/xperiments/m5_liquid_crystal/research/scripts/m5_80_k23_gate_sentences.py openwave/xperiments/m5_liquid_crystal/research/data/m5_80_k23_gates_v40.txt openwave/xperiments/m5_liquid_crystal/research/data/m5_80_k23_gates_v41.txt
# the two transcripts quote the paper and are stored beside the outputs: openwave/xperiments/m5_liquid_crystal/research/data/m5_80_k23_gates_v40.txt (version 4.0) and openwave/xperiments/m5_liquid_crystal/research/data/m5_80_k23_gates_v41.txt (version 4.1)
"""K-23 of M5.80: the nine gate sentences of two releases, token by token.

Usage:
    python3 m5_80_k23_gate_sentences.py TRANSCRIPT_A TRANSCRIPT_B

Each transcript is a plain text file of nine lines, one per gate: the label
(G1 to G9), a tab, the sentence as typed from the page images of one release
(pp. 34 and 35 of the PDF). The typing conventions are those of the task's
findings, section on K-23.

What is computed: for each gate the two token lists are aligned, and every
token that is in one transcript and not in the other is printed with its
neighbours from both. A token is a run of letters, a number, or any other
single character that is not white space.

Counts as a failure: a word, a number, an index or a grade letter that
differs.

Failing input: a copy of transcript A in which one grade letter is replaced
by another. The comparison of transcript A with that copy must report exactly
one differing token, the altered letter. If it does not, the script says so
and exits 1; otherwise it exits 0, whatever the comparison of A with B gives.
"""

import difflib
import hashlib
import re
import sys

TOKEN = re.compile(r"[^\W\d_]+|\d+(?:\.\d+)?|\S", re.UNICODE)
LABELS = ["G%d" % i for i in range(1, 10)]
GRADES = "SCHO"


def read_transcript(path):
    with open(path, encoding="utf-8") as handle:
        raw = handle.read()
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    lines = [line for line in raw.split("\n") if line.strip()]
    gates = {}
    for line in lines:
        label, _, text = line.partition("\t")
        gates[label.strip()] = text.strip()
    return gates, digest, len(lines)


def tokens(text):
    return TOKEN.findall(text)


def context(seq, lo, hi, pad=4):
    return " ".join(seq[max(0, lo - pad):min(len(seq), hi + pad)])


def compare(gates_a, gates_b):
    """Return a list of (label, kind, tokens_a, tokens_b, context_a, context_b)."""
    found = []
    for label in LABELS:
        if label not in gates_a or label not in gates_b:
            found.append((label, "missing line", [], [], "", ""))
            continue
        ta, tb = tokens(gates_a[label]), tokens(gates_b[label])
        matcher = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
        for kind, a0, a1, b0, b1 in matcher.get_opcodes():
            if kind == "equal":
                continue
            found.append((label, kind, ta[a0:a1], tb[b0:b1],
                          context(ta, a0, a1), context(tb, b0, b1)))
    return found


def alter_one_grade(gates):
    """Copy of the transcript with the first grade letter in brackets changed."""
    out = dict(gates)
    for label in LABELS:
        text = out.get(label, "")
        hit = re.search(r"\(([SCHO])(?=[\s,;)])", text)
        if hit:
            old = hit.group(1)
            new = GRADES[(GRADES.index(old) + 1) % len(GRADES)]
            out[label] = text[:hit.start(1)] + new + text[hit.end(1):]
            return out, label, old, new
    return out, None, None, None


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    path_a, path_b = argv[1], argv[2]
    gates_a, sha_a, n_a = read_transcript(path_a)
    gates_b, sha_b, n_b = read_transcript(path_b)

    print("K-23: the nine gate sentences, two transcripts, token by token")
    print("inputs:")
    print("  transcript A: %s lines, sha256 %s" % (n_a, sha_a))
    print("  transcript B: %s lines, sha256 %s" % (n_b, sha_b))
    print("tokens per gate (A, B):")
    for label in LABELS:
        print("  %s  %4d  %4d" % (label, len(tokens(gates_a.get(label, ""))),
                                  len(tokens(gates_b.get(label, "")))))

    found = compare(gates_a, gates_b)
    print()
    print("differences between A and B: %d" % len(found))
    for label, kind, ta, tb, ca, cb in found:
        print("  %s  %s" % (label, kind))
        print("    A has: %s" % (" ".join(ta) if ta else "(nothing)"))
        print("    B has: %s" % (" ".join(tb) if tb else "(nothing)"))
        print("    A near: ... %s ..." % ca)
        print("    B near: ... %s ..." % cb)
    by_gate = {label: 0 for label in LABELS}
    for item in found:
        by_gate[item[0]] += 1
    print("per gate: " + ", ".join("%s %d" % (k, v) for k, v in by_gate.items()))

    print()
    print("failing input: transcript A against a copy with one grade letter changed")
    altered, label, old, new = alter_one_grade(gates_a)
    if label is None:
        print("  NOT RUN: no grade letter in brackets found in transcript A")
        return 1
    print("  altered: %s, the letter %s typed as %s" % (label, old, new))
    planted = compare(gates_a, altered)
    ok = (len(planted) == 1 and planted[0][0] == label
          and planted[0][2] == [old] and planted[0][3] == [new])
    for plabel, kind, ta, tb, ca, cb in planted:
        print("  reported: %s %s, %s against %s" % (plabel, kind, " ".join(ta), " ".join(tb)))
    print("  FLAGGED: the altered letter was found, and nothing else" if ok
          else "  NOT FLAGGED: the comparison did not report exactly the altered letter")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
