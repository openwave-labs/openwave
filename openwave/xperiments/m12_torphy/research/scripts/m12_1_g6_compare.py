"""M12.1 check G6: the author's revealed reference value against the rooms' omega_hat.

Step 5 of the plan (task document, Amendment 2, "Ordering"), under the declarations of the
commitment page, section 8:

  1. The reference file's SHA-256, over its bytes as received, must equal the replacement
     commitment the author posted on 2026-12-13 (Amendment 1). No match, no comparison.
  2. The maintainers' own transcription of the revealed value (TRANSCRIBED below, typed by
     hand from a hex dump of the file) must equal the value parsed from the file.
  3. Each room's results.json must hash to the value on the commitment page, section 7, and the
     solver room's omega_hat must equal the value declared in section 8 (implied by its hash,
     checked as written all the same); otherwise no comparison.
     The solver room's omega_hat is then compared with the revealed value at an absolute
     tolerance of 1e-9: agree or disagree, both numbers shown. The audit room's value is shown
     beside it. If the difference sits within 1.5e-12 of the tolerance
     (the distance between the two rooms), the verdict carries an at-the-edge note.
  4. Mutations on each side must turn the comparison red: the reference value moved by 2e-9,
     the solver's value moved by 2e-9, one byte of the file changed (the hash refuses it),
     a transcription that differs from the file (the transcription check refuses it), and each
     room's results.json with its value altered (the pin refuses it).

Beyond the declared check, and computed after the reveal, the output also records whether each
room's value lies within half a unit of the last written digit of the author's value. That reading
was not declared in section 8 and decides nothing.

Arithmetic is in Decimal on the strings as written, so no binary rounding enters the verdict.

Usage, from the repository root:
    python3 openwave/xperiments/m12_torphy/research/scripts/m12_1_g6_compare.py
It writes research/data/m12_1_g6_compare.json. It exits 1 if the hash or the transcription
check refuses the file, if a room's results.json is not the committed file, or if a
mutation is not caught. A disagreement exits 0: it is a result.
"""

import hashlib
import json
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
REFERENCE = RESEARCH / "m12_1" / "reference" / "L47-reference-v2.txt"
RETURNS = RESEARCH / "m12_1" / "returns"
OUT = RESEARCH / "data" / "m12_1_g6_compare.json"

COMMITMENT_V2 = "2343f8c43d424ae492268f4bb40ff44fcb639c3667f51a8771eb27295ff81768"
RESULTS_SHA256 = {  # the commitment page, section 7
    "solver": "88546f2c3a735f27710ce07678fcfc68139b9e7cc1e1d0bb018e775428e980e3",
    "audit": "19d1b29d524d0504e95a6e9cd2a55a47ddf4c7755de3ec4d0fc465f6dd2bcbf3",
}
SOLVER_DECLARED = "0.51922636505414810"  # the commitment page, section 8
TRANSCRIBED = "0.5192263651"
TOL_G6 = Decimal("1e-9")
EDGE = Decimal("1.5e-12")
MUTATION = Decimal("2e-9")


def parse_reference(raw):
    """Return the header line and the omega string of the reference file's bytes."""
    lines = raw.decode("utf-8").split("\n")
    if lines[-1] != "":
        raise ValueError("the file does not end with a line feed")
    fields = dict(line.split("=", 1) for line in lines[1:-1])
    if set(fields) != {"omega", "salt"}:
        raise ValueError(f"unexpected fields {sorted(fields)}")
    return lines[0], fields["omega"]


def open_reference(raw, transcribed):
    """Hash check, then transcription check. Returns (ok, reason, header, omega string)."""
    digest = hashlib.sha256(raw).hexdigest()
    if digest != COMMITMENT_V2:
        return False, f"hash {digest} is not the commitment", None, None
    header, omega = parse_reference(raw)
    if Decimal(omega) != Decimal(transcribed):
        return False, f"transcription {transcribed} differs from the file's {omega}", header, omega
    return True, "hash and transcription match", header, omega


def read_rooms(solver_bytes, audit_bytes):
    """The rooms' omega_hat strings, refused unless both files are the committed bytes."""
    for name, raw in (("solver", solver_bytes), ("audit", audit_bytes)):
        if hashlib.sha256(raw).hexdigest() != RESULTS_SHA256[name]:
            raise ValueError(f"{name} results.json is not the committed file")
    solver = json.loads(solver_bytes)["omega_hat"]
    if Decimal(solver) != Decimal(SOLVER_DECLARED):
        raise ValueError("the solver value is not the one declared in section 8")
    return solver, json.loads(audit_bytes)["omega_hat"]


def half_unit_last_digit(value):
    """Half a unit in the last written digit of a plain decimal string."""
    return Decimal(1).scaleb(Decimal(value).as_tuple().exponent) / 2


def refused(call):
    try:
        call()
    except ValueError:
        return True
    return False


def compare(ours, reference):
    diff = Decimal(ours) - Decimal(reference)
    agree = abs(diff) <= TOL_G6
    at_edge = abs(abs(diff) - TOL_G6) <= EDGE
    return {"difference": str(diff), "agree": agree, "at_edge": at_edge}


def main():
    raw = REFERENCE.read_bytes()
    ok, reason, header, omega_ref = open_reference(raw, TRANSCRIBED)
    out = {
        "reference_file": REFERENCE.relative_to(RESEARCH).as_posix(),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "commitment_v2": COMMITMENT_V2,
        "opened": ok,
        "open_reason": reason,
    }
    if not ok:
        OUT.write_text(json.dumps(out, indent=2) + "\n")
        print("REFUSED:", reason)
        return 1
    solver_raw = (RETURNS / "solver" / "results.json").read_bytes()
    audit_raw = (RETURNS / "audit" / "results.json").read_bytes()
    try:
        solver, audit = read_rooms(solver_raw, audit_raw)
    except ValueError as err:
        out.update({"opened": False, "open_reason": f"rooms refused: {err}"})
        OUT.write_text(json.dumps(out, indent=2) + "\n")
        print("REFUSED:", err)
        return 1
    half_unit = half_unit_last_digit(omega_ref)
    g6 = compare(solver, omega_ref)
    beside = compare(audit, omega_ref)
    out.update(
        {
            "header_line": header,
            "omega_reference": omega_ref,
            "rooms_results_sha256_match_commitment": True,
            "post_reveal_reading_not_declared": {
                "omega_reference_half_unit_last_digit": str(half_unit),
            },
            "omega_solver": str(Decimal(solver)),
            "omega_audit": str(Decimal(audit)),
            "tolerance": str(TOL_G6),
            "G6": {"room": "solver", **g6, "verdict": "agree" if g6["agree"] else "disagree"},
            "audit_beside": {**beside, "verdict": "agree" if beside["agree"] else "disagree"},
        }
    )
    out["post_reveal_reading_not_declared"].update(
        {
            "solver_within_half_unit": abs(Decimal(solver) - Decimal(omega_ref)) <= half_unit,
            "audit_within_half_unit": abs(Decimal(audit) - Decimal(omega_ref)) <= half_unit,
        }
    )
    flipped = bytearray(raw)
    flipped[raw.index(b"omega=") + 6 + 5] ^= 0x01
    mutations = {
        "reference value + 2e-9": not compare(solver, Decimal(omega_ref) + MUTATION)["agree"],
        "reference value - 2e-9": not compare(solver, Decimal(omega_ref) - MUTATION)["agree"],
        "solver value + 2e-9": not compare(Decimal(solver) + MUTATION, omega_ref)["agree"],
        "solver value - 2e-9": not compare(Decimal(solver) - MUTATION, omega_ref)["agree"],
        "one byte of the file changed": not open_reference(bytes(flipped), TRANSCRIBED)[0],
        "transcription off in the last digit": not open_reference(raw, TRANSCRIBED[:-1] + "2")[0],
        "solver results.json with an altered value": refused(
            lambda: read_rooms(
                solver_raw.replace(b"5.1922636505414810e-01", b"5.1922636600000000e-01"), audit_raw
            )
        ),
        "audit results.json with an altered value": refused(
            lambda: read_rooms(
                solver_raw,
                audit_raw.replace(b"5.19226365055602157e-01", b"5.19226366000000000e-01"),
            )
        ),
    }
    out["mutations_caught"] = mutations
    out["mutations_all_caught"] = all(mutations.values())
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("opened:", reason)
    print("reference", omega_ref, "| solver", solver, "| audit", audit)
    print(
        "G6:",
        out["G6"]["verdict"],
        "difference",
        g6["difference"],
        "at edge" if g6["at_edge"] else "",
    )
    print("audit beside:", out["audit_beside"]["verdict"], "difference", beside["difference"])
    for k, v in mutations.items():
        print(f"mutation {k}: {'caught' if v else 'NOT CAUGHT'}")
    return 0 if out["mutations_all_caught"] else 1


if __name__ == "__main__":
    sys.exit(main())
