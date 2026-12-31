"""M12.3 headline check on a single pinned, already scored record.

Usage: python3 -IB m12_3_reproduce.py PATH_TO_m12_3_results
Standard library only. Reconstruct the primary scores from the radial shells.
The frozen binary reader supplies the shells, the F scans and the control data.
This check neither runs the solver nor issues a review.
"""
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import sys

INVENTORY = "1fc7c1f9c9ab4c2a4892d59380c24da5a6e07abb012d9d99c3f2ae7e51ac5bcb"
FLOORS = {"B5": 0.45, "A5": 0.43, "B7": 0.60, "H5": 0.35, "H7": 0.50}


def require(test, label):
    if not test:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def half(shell):
    target = math.fsum(shell) / 2
    total = 0.0
    for squared_radius, mass in enumerate(shell):
        total += mass
        if total >= target:
            return math.sqrt(squared_radius)
    raise ValueError("empty shell record")


def reconstruct(frame):
    # Shell j includes the full surface at squared minimum-image distance j.
    scores = []
    for profile in frame["profiles"]:
        s = profile["shells"]
        h, a, b = s["H"], s["absB"], s["B"]
        require(abs(math.fsum(h) - frame["H"]) <= 1e-8, "energy shells")
        row = {"A5": math.fsum(a[:26]) / math.fsum(a),
               "R50B": half(a), "R50H": half(h)}
        for radius in (5, 7):
            stop = radius**2 + 1
            row[f"B{radius}"] = math.fsum(b[:stop])
            row[f"H{radius}"] = math.fsum(h[:stop]) / math.fsum(h)
        scores.append(row)
    result = {k: min(p[k] for p in scores) for k in FLOORS}
    for k in ("R50B", "R50H"):
        result[k + "_min"] = min(p[k] for p in scores)
        result[k + "_max"] = max(p[k] for p in scores)
    for k, x in result.items():
        require(abs(x - frame["scores"][k]) < 1e-11, k)
        if k in FLOORS:
            require(x >= FLOORS[k], k)
        else:
            require(2 <= x <= 7, k)
    return result


def check(root):
    listing = (root / "RESULTS_SHA256SUMS").read_bytes()
    require(digest(listing) == INVENTORY, "results inventory")
    pins = {}
    for line in listing.decode("ascii").splitlines():
        sha, name = line.split("  ")
        require(digest((root / name).read_bytes()) == sha, name)
        pins[name] = sha
    data = json.loads((root / "observations.json").read_bytes())
    formal = json.loads((root / "verdict.json").read_bytes())
    require(formal["provenance"] == dict(data["provenance"], review=pins["review.json"]),
            "review binding")
    runs = data["runs"]
    primary = {}
    drift = []
    count = 0
    for label, run in runs.items():
        frames = run["frames"]
        receipt = run["receipt"]
        n = receipt["n"]
        charged = not label.startswith("F_")
        steps = range(0, receipt["steps"] + 1, receipt["every"])
        require([f["step"] for f in frames] == list(steps), label)
        for f in frames:
            count += 1
            require(Fraction(f["time"]) == f["step"] * Fraction(str(receipt["h"])), label)
            require(abs(f["N"] - int(charged)) <= 1e-9, "fixed sector")
            require(f["gauss"] <= 1e-10 and f["chart"]["bloch_inf"] <= 1e-11, label)
            require(f["chart"]["min_dot"] > math.sqrt(3) / 2, "edge")
            require([r["degree"] for r in f["rays"]] == [[int(charged)] * 4] * 2, "degree")
            drift.append((abs(f["H"] / frames[0]["H"] - 1), label, f["time"]))
        if label.endswith(("_h", "_half")):
            require([Fraction(f["time"]) for f in frames] ==
                    [Fraction(i, 2) for i in range(4 * n + 1)], label)
            primary[label] = [reconstruct(f) for f in frames]
        elif charged:
            reconstruct(frames[0])
    require(len(runs) == 14 and count == 774 and max(drift)[0] <= 1e-5, "record")
    peak = {}
    free = {}
    pairs = 0
    for n in (18, 24):
        f = runs[f"F_{n}"]["frames"]
        require(len(f) == 2 * n + 1 and f[0]["H5_origin"] >= 0.75, "F launch")
        free[n] = min(row["H5_peak"] for row in f[n:])
        require(free[n] < 0.35, "F spread")
        m = data["controls"][str(n)]
        require(m["ordinary_impulse"] > 0 and m["omitted_impulse"] == 0, "L")
        require(m["reference_gap"] <= 1e-12 and m["ordinary_error"] <= 1e-11, "reference")
        require(m["delta_P"] > 1e-10 and m["omitted_error_P"] > 1e-11, "omission")
        for arm in ("C-R", "C-A"):
            case = f"{arm}_{n}"
            for coarse, fine in zip(primary[case + "_h"], primary[case + "_half"]):
                pairs += 1
                for k, x in coarse.items():
                    delta = abs(fine[k] - x)
                    require(delta <= (0.02 if k in FLOORS else 0.5), "step " + k)
                    peak[k] = max(peak.get(k, 0), delta)
    require(pairs == 340, "matched observations")
    require(all(abs(x - formal["max_step_difference"][k]) < 1e-11
                for k, x in peak.items()), "step summary")
    require(formal["verdict"] == "PASS", "agreement with formal result")
    rows = [r for sequence in primary.values() for r in sequence]
    return dict(frames=count, pairs=pairs, maximum_drift=max(drift),
                minima={k: min(r[k] for r in rows) for k in FLOORS},
                step_peaks=peak, free_min_peak=free, headline="PASS")


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2, allow_nan=False))
