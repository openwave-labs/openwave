"""M13.1 check G6: the author's values at commit e627fb6 against the rooms' numbers.

Step 4 of the plan (task document, Amendment 2, "G6, declared now" and "Ordering"), under the
declarations of the commitment page, section 8:

  1. Each room's results.json must hash to the value on the commitment page, section 7, or nothing is
     compared.
  2. The author's values are the maintainers' transcription below (AUTHOR), each with its file, record
     and field. With --author-dir the author's two results.json files are read, their SHA-256
     checked against the pins and every transcribed value against the file.
  3. The solver room's outputs are compared with the author's values, each at its declared relative
     tolerance, |ours - author| <= tol * |author|: agree or disagree, both numbers shown. The audit
     room and the second solver room are shown beside and decide nothing.
        set A: E, I_a, I_b, I_a + I_b    against E_tot, Lambda_pi, Lambda_toroidal, Lambda_full   1e-6
        set B: E, T1                     against E_tot_corr, E2 + E2_tail                         1e-6
        set B: K                         against shear_curv_fourier                               1e-4
  4. Mutations on each side must turn the comparison red: every author value and every solver value
     moved by twice its tolerance, each way; E2 without its tail; a changed results.json; and, with
     --author-dir, a changed file and a transcription off by one digit.

The inequality K > 2 T1 is reported from each room's own numbers.
Arithmetic is in Decimal on the strings as written, so no binary rounding enters a verdict.

Usage, from the repository root:
    python3 openwave/xperiments/m13_emergence/research/scripts/m13_1_g6_compare.py [--author-dir DIR]
DIR holds the author's files, saved as P264.json and P268.json. Writes research/data/m13_1_g6_compare.json;
exit 0 when every pin holds and every mutation is caught, whatever the verdicts are.
"""

import argparse
import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RETURNS = HERE.parent / "m13_1" / "returns"
OUT = HERE.parent / "data" / "m13_1_g6_compare.json"

ROOMS_SHA256 = {  # the commitment page, section 7
    "solver": "829ccf397447e3fadb04a7d7315971e0d449506725f07e77702f09f1c5f3418c",
    "audit": "936e429055ffba780235c07ecd7e044344f377584d921bb06d9179891ecd536a",
    "solver_2": "1cecde8520f0dcf103e67faa5067acaa31b54ad1ae765434a0489666ebf857b4",
}
COMMIT = "e627fb68cca78b54fb0bf9f22cd6f3396c600804"
FILES = {  # the author's files at COMMIT: path in vantasnerdan/emergence, SHA-256
    "P268": (
        "proposals/P268-resolved-core-quantum-spectrum/attempts/0001/results.json",
        "96e9b2422772b33b8950fbdac9544b710bf5a4bf98860e6250b4a8b5c2d5ce5d",
    ),
    "P264": (
        "proposals/P264-stage3-nonlinear-condensed-matter/attempts/0001/results.json",
        "b42bb358215fb8c3d256ef33a1f20ff5e2580ab676118a67b048c74872c7703e",
    ),
}
AUTHOR = {  # field: the value as written in the file
    "P268": {  # part2_toroidal_clock.family, the record with Omega 0.0 and include_toroidal true
        "E_tot": "26.75167515220882",
        "Lambda_pi": "0.9191949114963142",
        "Lambda_toroidal": "0.701638106498451",
        "Lambda_full": "1.6208330179947652",
    },
    "P264": {  # part2_route_B2.box_convergence, the record with R_max 24.0
        "E_tot_corr": "25.48946489238169",
        "E2": "15.8331679448777",
        "E2_tail": "0.00010772481147057345",
        "shear_curv_fourier": "35.16288159602712",
    },
}
OUTPUTS = [  # name, set, the room's fields (summed), the author's file and fields (summed), tolerance
    ("A E", "A", ("E",), "P268", ("E_tot",), "1e-6"),
    ("A I_a", "A", ("I_a",), "P268", ("Lambda_pi",), "1e-6"),
    ("A I_b", "A", ("I_b",), "P268", ("Lambda_toroidal",), "1e-6"),
    ("A I_a + I_b", "A", ("I_a", "I_b"), "P268", ("Lambda_full",), "1e-6"),
    ("B E", "B", ("E",), "P264", ("E_tot_corr",), "1e-6"),
    ("B T1", "B", ("T1",), "P264", ("E2", "E2_tail"), "1e-6"),
    ("B K", "B", ("K",), "P264", ("shear_curv_fourier",), "1e-4"),
]


def open_room(name, raw):
    if hashlib.sha256(raw).hexdigest() != ROOMS_SHA256[name]:
        raise ValueError(f"{name}/results.json is not the committed file")
    return json.loads(raw, parse_float=Decimal)


def check_author(tag, raw, transcribed):
    """The file's hash, then every transcribed value against the one record it was read from."""
    if hashlib.sha256(raw).hexdigest() != FILES[tag][1]:
        raise ValueError(f"{tag}: the file is not the one at the pinned commit")
    d = json.loads(raw, parse_float=Decimal)
    if tag == "P268":
        records = d["part2_toroidal_clock"]["family"]
        records = [x for x in records if x["Omega"] == 0 and x["include_toroidal"] is True]
    else:
        records = d["part2_route_B2"]["box_convergence"]
        records = [x for x in records if x["R_max"] == max(y["R_max"] for y in records)]
        if records[0]["R_max"] != 24:
            raise ValueError("P264: the largest box is not R = 24")
    if len(records) != 1:
        raise ValueError(f"{tag}: {len(records)} records match, not one")
    for field, value in transcribed.items():
        if records[0][field] != Decimal(value):
            raise ValueError(f"{tag} {field}: transcribed {value}, the file has {records[0][field]}")


def room_value(results, which, fields):
    return sum(Decimal(results[which][k]) for k in fields)


def author_value(tag, fields):
    return sum(Decimal(AUTHOR[tag][k]) for k in fields)


def compare(ours, author, tol):
    relative = (ours - author) / abs(author)
    return {"relative_difference": f"{relative:.3e}", "agree": abs(relative) <= Decimal(tol)}


def refused(call, *args):
    try:
        call(*args)
    except ValueError:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author-dir", type=Path)
    a = ap.parse_args()
    raw = {n: (RETURNS / n / "results.json").read_bytes() for n in ROOMS_SHA256}
    rooms = {n: open_room(n, b) for n, b in raw.items()}
    out = {
        "author_commit": COMMIT,
        "author_files": {t: {"path": p, "sha256": h} for t, (p, h) in FILES.items()},
        "outputs": {},
        "K_above_twice_T1": {
            n: Decimal(x["B"]["K"]) > 2 * Decimal(x["B"]["T1"]) for n, x in rooms.items()
        },
    }
    caught = {}
    for name, which, ours, tag, fields, tol in OUTPUTS:
        ref, mine = author_value(tag, fields), room_value(rooms["solver"], which, ours)
        row = {"author": str(ref), "author_fields": f"{tag} {' + '.join(fields)}", "tolerance": tol}
        for n in rooms:
            v = room_value(rooms[n], which, ours)
            row[n] = {"value": str(v), **compare(v, ref, tol)}
        row["verdict"] = "agree" if row["solver"]["agree"] else "disagree"
        out["outputs"][name] = row
        for sign in (1, -1):
            f = 1 + sign * 2 * Decimal(tol)
            caught[f"{name}: author value x {f}"] = not compare(mine, ref * f, tol)["agree"]
            caught[f"{name}: solver value x {f}"] = not compare(mine * f, ref, tol)["agree"]
        print(f"{name:12s} author {ref} solver {mine} {row['solver']['relative_difference']} {row['verdict']}")
    bare = author_value("P264", ("E2",))
    caught["B T1: E2 without its tail"] = not compare(
        room_value(rooms["solver"], "B", ("T1",)), bare, "1e-6"
    )["agree"]
    for n, b in raw.items():
        caught[f"{n}/results.json with one byte changed"] = refused(
            open_room, n, b.replace(b"0", b"1", 1)
        )
    if a.author_dir:
        for tag in FILES:
            b = (a.author_dir / f"{tag}.json").read_bytes()
            check_author(tag, b, AUTHOR[tag])
            caught[f"{tag}: one byte of the file changed"] = refused(
                check_author, tag, b.replace(b"0", b"1", 1), AUTHOR[tag]
            )
            for field, v in AUTHOR[tag].items():
                off = v[:-1] + ("1" if v[-1] != "1" else "2")
                caught[f"{tag} {field}: transcription off in the last digit"] = refused(
                    check_author, tag, b, {field: off}
                )
    out["transcription_checked_against_the_files"] = bool(a.author_dir)
    out["mutations_caught"] = caught
    out["mutations_all_caught"] = all(caught.values())
    out["G6"] = "agree" if all(x["agree"] for x in (r["solver"] for r in out["outputs"].values())) else "disagree"
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"G6: {out['G6']}; mutations caught: {sum(caught.values())} of {len(caught)}")
    print("transcription checked against the files:", bool(a.author_dir))
    return 0 if out["mutations_all_caught"] else 1


if __name__ == "__main__":
    sys.exit(main())
