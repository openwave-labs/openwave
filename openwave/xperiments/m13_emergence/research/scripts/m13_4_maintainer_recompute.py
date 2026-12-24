"""M13.4 maintainer recompute: run states and verdict of the frozen plan, read from the raw records.

Reads the four raw result files of the author's run (vantasnerdan/emergence at commit
7c7777444d08ebf1fb6efd525173a576cabce24c, folder results/m13_4) as data, checks their SHA-256
against the values of data/m13_4_receipt.json, and recomputes from the sampled series what
sections 4 and 5 of tasks/m13_4_task_details.md need: the sampling cadence, the limits of
INVALID_NUMERICS, the annihilation time, the charge balance, the G5 conditions of the like-charge
runs, the time-step test and the verdict. It also prints the series around contact. With --symbol-test it adds a
test of the principal symbol of section 2 of the plan on random states (this part needs numpy).

Nothing of the author's code is imported or run. Flags that the records carry ready-made (the two
resolved lumps, the admissible cuts and the half-box degrees) are taken as given and listed as such.

Usage:
    python3 m13_4_maintainer_recompute.py --raw <folder with the four JSON files> \
        --out m13_4_maintainer_recompute.json [--summary ../data/m13_4_summary.json] [--symbol-test]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

RAW_COMMIT = "vantasnerdan/emergence@7c7777444d08ebf1fb6efd525173a576cabce24c"
RAW_SHA256 = {
    "m13_4_results.json": "b4bc7101fec8bd977f00054fd6e544f7808f7ed79af7866f8af6c43557be20c2",
    "m13_4_g6_results.json": "8f3d13bd4746b0844b1276aca580e7a56ca9d5fd5b82c0d098388a9933201bc3",
    "m13_4_dt_results.json": "00041bee202a66c3d4b340274b32742e23fd03cd291ff00f3a196b61f33db849",
    "m13_4_unit_tests.json": "75159b7660162c333f89e1c2a6829ecaba49617dd63ed9ceebd51427d28fe105",
}
REQUIRED = [f"{r}_{a}" for a in ("A_headon", "C_rebound") for r in ("R1", "R2", "R3")]
AUDIT = ["G6_A_headon", "G6_C_rebound"]
SOFT = ("ledger", "S2 mismatch", "norm", "tangency")  # the limits that open the second attempt


def load(folder: Path) -> dict:
    out = {}
    for name, want in RAW_SHA256.items():
        raw = (folder / name).read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} is not the receipt's {want}")
        out[name] = json.loads(raw)
    return out


def cadence_ok(series: list, t_end: float) -> bool:
    """0.10 up to t = 6.0 and 0.20 after it, with t = 0, 6.0 and T, no sample missing or doubled."""
    want = [round(0.1 * i, 9) for i in range(61) if 0.1 * i <= t_end + 1e-9]
    want += [round(6.0 + 0.2 * i, 9) for i in range(1, 21) if 6.0 + 0.2 * i <= t_end + 1e-9]
    return [round(x["t"], 9) for x in series] == want


def t_ann(series: list) -> float | None:
    """Later of the last downward crossings of 0.5 by B_+ and |B_-|, linear between samples."""
    times = []
    for key in ("B_plus", "B_minus"):
        v = [abs(x[key]) for x in series]
        t = [x["t"] for x in series]
        down = [j for j in range(1, len(v)) if v[j - 1] >= 0.5 > v[j]]
        if not down or v[-1] >= 0.5:
            return None
        j = down[-1]
        times.append(t[j - 1] + (t[j] - t[j - 1]) * (v[j - 1] - 0.5) / (v[j - 1] - v[j]))
    return max(times)


def pre_contact(series: list) -> list:
    """Every sample before d_meas first falls below 0.80."""
    out = []
    for x in series:
        if x["d_meas"] < 0.80:
            break
        out.append(x)
    return out


def seed_misses(name: str, run: dict, r0: float) -> list:
    s0, h0 = run["series"][0], run["H0"]
    hb = s0["half_box"]
    miss = []
    if min(hb["min_phi0_mid"], hb["min_phi0_seam"]) < 0.70:
        miss.append("seed cut")
    if s0["d_meas"] < 4.0 * r0:
        miss.append("seed separation")
    if run["E_chi2_0"] / h0 < 0.98:
        miss.append("seed energy inside S2")
    if "C_rebound" in name:
        if not 1.94 <= s0["B_plus"] <= 2.04 or abs(s0["B_minus"]) >= 0.03:
            miss.append("seed charges")
        if s0["deg"] != [2, 2, 2] or hb["deg_L"] != [1, 1, 1] or hb["deg_R"] != [1, 1, 1]:
            miss.append("seed degrees")
    else:
        if not (0.97 <= s0["B_plus"] <= 1.02 and 0.97 <= abs(s0["B_minus"]) <= 1.02):
            miss.append("seed charges")
        if abs(s0["B_tot"]) >= 1e-3:
            miss.append("seed total charge")
        if hb["deg_L"] != [1, 1, 1] or hb["deg_R"] != [-1, -1, -1]:
            miss.append("seed degrees")
    return miss


def read_run(name: str, run: dict, r0: float) -> dict:
    s, h0 = run["series"], run["H0"]
    top = lambda key: max(x[key] for x in s)  # noqa: E731
    pre = pre_contact(s)
    out = {
        "samples": len(s),
        "cadence_ok": cadence_ok(s, run["T"]),
        "all_finite": bool(run["all_finite"]),
        "max_amb": max(x["deg_ambiguous_count"] for x in s),
        "max_eta": top("eta_max"),
        "max_k4v2": top("k4_v2_max"),
        "pre_norm_max": top("pre_norm_max"),
        "pre_tang_max": top("pre_tang_max"),
        "max_ledger": max(abs(x["H"] + x["E_abs"] - h0) / h0 for x in s),
        "ledger_as_stored": top("ledger_rel"),
        "max_s2_mismatch": max(abs(x["E_chi2"] + x["W2_comm"] - run["E_chi2_0"]) / h0 for x in s),
        "s2_mismatch_as_stored": top("s2_mismatch"),
        "max_hdefect": top("H_defect_frac"),
        "max_hi_k": top("hi_k_frac"),
        "pre_contact_gauss_core": max(x["gauss_core_rel_0"] for x in pre),
        "pre_contact_gauss_full": max(x["gauss_full_rel_0"] for x in pre),
        "max_gauss_core": top("gauss_core_rel_0"),
        "t_ann": t_ann(s),
        "charge_balance": abs((s[0]["B_left"] - s[-1]["B_left"]) - (s[-1]["F_mid"] + s[-1]["F_seam"])),
        "F_mid_T": s[-1]["F_mid"],
        "F_seam_T": s[-1]["F_seam"],
        "W2_frac_T": s[-1]["W2_comm"] / h0,
        "first_eta_crossing": run["first_eta_crossing"],
    }
    miss = seed_misses(name, run, r0)
    if not out["cadence_ok"] or not out["all_finite"]:
        miss.append("incomplete or non-finite")
    if out["max_amb"] > 0:
        miss.append("degree ambiguous")
    if out["max_eta"] > 0.999:
        miss.append("eta")
    if out["pre_norm_max"] >= 1e-3:
        miss.append("norm")
    if out["pre_tang_max"] >= 1e-3:
        miss.append("tangency")
    if out["charge_balance"] > 0.25:
        miss.append("charge balance")
    if max(out["pre_contact_gauss_core"], out["pre_contact_gauss_full"]) >= 0.05:
        miss.append("pre-contact Gauss")
    if "C_rebound" in name:
        if out["max_ledger"] >= 1e-3:
            miss.append("ledger")
        if out["max_gauss_core"] >= 0.05:
            miss.append("core Gauss")
        if any(x["deg"] != [2, 2, 2] for x in s):
            miss.append("degree")
        out["g5"] = g5(run, r0)
    else:
        if abs(out["F_seam_T"]) >= 0.05:
            miss.append("seam")
        if out["max_ledger"] >= 0.10:
            miss.append("ledger")
        if out["max_s2_mismatch"] >= 0.10:
            miss.append("S2 mismatch")
        if out["max_hdefect"] >= 0.05:
            miss.append("H_defect")
    out["missed_limits"] = miss
    if miss:
        out["state"] = "INVALID_NUMERICS"
    elif "C_rebound" in name and out["t_ann"] is None and out["g5"]["late_lumps_flag"]:
        out["state"] = "RETAINED_OR_RESEPARATED"
    else:
        out["state"] = "valid numerics, physics state not read here"
    return out


def g5(run: dict, r0: float) -> dict:
    """The G5 conditions of a like-charge run, from its series."""
    s, h0 = run["series"], run["H0"]
    d = [x["d_meas"] for x in s]
    t = [x["t"] for x in s]
    b0 = s[0]["B_plus"]
    i_min = d.index(min(d))
    j = i_min
    while j + 1 < len(d) and d[j + 1] > d[j]:
        j += 1
    late = [x for x in s if 4.5 - 1e-9 <= x["t"] <= 6.0 + 1e-9]
    d_late = sum(x["d_meas"] for x in late) / len(late)
    first_out = next((x for x in s[i_min:] if x["d_meas"] > d[0] + 0.10), None)
    out = {
        "charge_kept": max(abs(x["B_plus"] - b0) / b0 for x in s) < 0.02,
        "no_negative_charge": max(abs(x["B_minus"]) / b0 for x in s) < 0.02,
        "degree_2_throughout": all(x["deg"] == [2, 2, 2] and x["deg_ambiguous_count"] == 0 for x in s),
        "d0": d[0],
        "d_min": min(d),
        "t_of_d_min": t[i_min],
        "outward_duration": t[j] - t[i_min],
        "d_late": d_late,
        "clearance_ok": first_out is not None and first_out["d_meas"] / 2 + 2 * r0 < 0.375 * run["L"],
        "E_abs_frac_T": s[-1]["E_abs"] / h0,
        # taken as given from the record:
        "late_lumps_flag": all(x["lumps"]["two_resolved_lumps"] for x in late),
        "late_half_box_flag": all(
            x["half_box"]["cut_admissible"]
            and x["half_box"]["deg_L"] == [1, 1, 1]
            and x["half_box"]["deg_R"] == [1, 1, 1]
            for x in late
        ),
    }
    out["pass"] = bool(
        out["charge_kept"]
        and out["no_negative_charge"]
        and out["degree_2_throughout"]
        and out["d_min"] < out["d0"] - 0.10
        and out["outward_duration"] >= 1.0
        and out["d_late"] > out["d0"] + 0.10
        and out["clearance_ok"]
        and out["E_abs_frac_T"] < 0.05
        and out["late_lumps_flag"]
        and out["late_half_box_flag"]
    )
    return out


def time_step_test(dt: dict) -> dict:
    a, b = dt["dt1"], dt["dt2"]
    sa, sb = a["series"], b["series"]
    same_times = [round(x["t"], 9) for x in sa] == [round(x["t"], 9) for x in sb]
    ta, tb = t_ann(sa), t_ann(sb)
    return {
        "span": [sa[0]["t"], sa[-1]["t"]],
        "same_sample_times": same_times,
        "dt": [a["dt"], b["dt"]],
        "t_ann": [ta, tb],
        "t_ann_diff": None if ta is None or tb is None else abs(ta - tb),
        "W2_diff_max_over_samples": max(abs(x["W2_comm"] / a["H0"] - y["W2_comm"] / b["H0"]) for x, y in zip(sa, sb)),
        "B_left_diff_max_over_samples": max(abs(x["B_left"] - y["B_left"]) for x, y in zip(sa, sb)),
        "W2_diff_at_end": abs(sa[-1]["W2_comm"] / a["H0"] - sb[-1]["W2_comm"] / b["H0"]),
        "B_left_diff_at_end": abs(sa[-1]["B_left"] - sb[-1]["B_left"]),
        "field_norm_diffs_as_reported": dt["matched_time_field_rel_diffs"],
        "max_eta": [max(x["eta_max"] for x in sa), max(x["eta_max"] for x in sb)],
        "first_eta_crossing_t": [a["first_eta_crossing"]["t"], b["first_eta_crossing"]["t"]],
    }


def contact_table(run: dict) -> list:
    keys = ("t", "d_meas", "B_plus", "F_mid", "eta_max", "k4_v2_max", "min_phi0", "hi_k_frac")
    return [{k: x[k] for k in keys} for x in run["series"] if 0.95 <= x["t"] <= 3.25]


def compare_with_summary(runs: dict, mine: dict, summary: dict) -> dict:
    pairs = (
        ("max_eta", "max_eta"),
        ("pre_tang_max", "pre_tang_max"),
        ("pre_norm_max", "pre_norm_max"),
        ("max_ledger", "max_ledger"),
        ("max_s2_mismatch", "max_s2_mismatch"),
        ("max_hdefect", "max_hdefect"),
        ("max_hi_k", "max_hi_k"),
        ("W2_frac_T", "W2_frac_T"),
        ("charge_balance", "charge_bal_err"),
        ("F_mid_T", "F_mid_T"),
        ("t_ann", "t_ann"),
    )
    worst, count = 0.0, 0
    for name in runs:
        ref = summary["primary_runs"].get(name) or summary["g6_runs"][name.replace("G6_", "")]
        for a, b in pairs:
            x, y = mine[name][a], ref[b]
            count += 1
            if x is None or y is None:
                worst = max(worst, 0.0 if x is y else 1.0)
            else:
                worst = max(worst, abs(x - y) / max(abs(y), 1e-300))
    return {"values_compared": count, "largest_relative_difference": worst}


KAPPA4 = 0.0189270  # the pinned value of the plan


def symbol_test(states: int = 300, directions: int = 400, seed: int = 841) -> list:
    """Roots of the principal symbol of section 2 of the plan on random states, below and above eta = 1.

    Q(c; a, n) = (c^2 - 1) D + k4 |a ^ (v + c X n)|^2 with D = |a|^2 + k4 sum_alpha |a ^ X e_alpha|^2, the e_alpha
    perpendicular to n, and a, v and the columns of X in the tangent space. As a form in a it is a^T M(c, n) a with
    M = c^2 A + c B + C; the six roots of det M = 0 are the characteristic speeds along n."""
    import numpy as np

    rng = np.random.default_rng(seed)
    eye = np.eye(3)

    def eta(x, v):
        b = np.linalg.solve(eye + KAPPA4 * x.T @ x, -KAPPA4 * x.T @ v)
        return b @ b + KAPPA4 * np.sum((v + x @ b) ** 2)

    def largest_imaginary_part(x, v):
        worst = 0.0
        dirs = rng.standard_normal((directions, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        for n in dirs:
            e1 = np.cross(n, [1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.cross(n, [0.0, 1.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n, e1)
            xn, x1, x2 = x @ n, x @ e1, x @ e2
            g = eye + KAPPA4 * ((x1 @ x1 + x2 @ x2) * eye - np.outer(x1, x1) - np.outer(x2, x2))
            a = g + KAPPA4 * ((xn @ xn) * eye - np.outer(xn, xn))
            b = KAPPA4 * (2 * (v @ xn) * eye - np.outer(v, xn) - np.outer(xn, v))
            c = -g + KAPPA4 * ((v @ v) * eye - np.outer(v, v))
            comp = np.block([[np.zeros((3, 3)), eye], [-np.linalg.solve(a, c), -np.linalg.solve(a, b)]])
            worst = max(worst, float(np.abs(np.linalg.eigvals(comp).imag).max()))
        return worst

    rows = []
    for target in (0.90, 0.98, 1.02, 1.10, 1.50, 3.60):
        complex_states, smallest = 0, None
        for _ in range(states):
            x = rng.standard_normal((3, 3)) * rng.choice([0.3, 1.0, 3.0, 10.0]) / np.sqrt(KAPPA4)
            v = rng.standard_normal(3)
            lo, hi = 0.0, 1.0
            while eta(x, hi * v) < target:
                hi *= 2
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if eta(x, mid * v) < target else (lo, mid)
            m = largest_imaginary_part(x, hi * v)
            if m > 1e-7:
                complex_states += 1
                smallest = m if smallest is None else min(smallest, m)
        rows.append(
            {
                "eta": target,
                "states": states,
                "directions_per_state": directions,
                "states_with_a_complex_root": complex_states,
                "smallest_of_the_largest_imaginary_parts": smallest,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path)
    ap.add_argument("--symbol-test", action="store_true")
    args = ap.parse_args()

    files = load(args.raw)
    full = files["m13_4_results.json"]
    r0 = full["bvp"]["r_rms"]
    runs = dict(full["runs"])
    runs.update({f"G6_{k}": v for k, v in files["m13_4_g6_results.json"]["runs"].items()})
    mine = {name: read_run(name, run, r0) for name, run in runs.items()}

    invalid_required = [n for n in REQUIRED if mine[n]["state"] == "INVALID_NUMERICS"]
    misses = [m for n in REQUIRED + AUDIT for m in mine[n]["missed_limits"]]
    result = {
        "task": "M13.4",
        "route": "maintainer recompute from the raw records",
        "raw_record": RAW_COMMIT,
        "raw_sha256_checked": RAW_SHA256,
        "r0": r0,
        "runs": mine,
        "time_step_test": time_step_test(files["m13_4_dt_results.json"]),
        "unit_tests_as_reported": files["m13_4_unit_tests.json"],
        "contact_series": {
            n: contact_table(runs[n]) for n in ("R2_A_headon", "R2_A_gentle", "G6_A_headon", "R2_C_rebound")
        },
        "required_runs_invalid": invalid_required,
        "priority_1_fires": bool(invalid_required),
        "second_attempt_open": bool(misses) and all(m in SOFT for m in misses),
        "verdict": "INCONCLUSIVE — NUMERICS" if invalid_required else "not priority 1: read the gates",
        "taken_as_given": [
            "lumps.two_resolved_lumps",
            "half_box.cut_admissible, deg_L, deg_R",
            "the per-sample maxima over the stages between samples (eta_max, k4_v2_max, defects)",
            "the Parseval decomposition and the field-norm differences of the time-step test",
            "the unit tests",
        ],
    }
    if args.summary:
        result["against_the_shipped_summary"] = compare_with_summary(runs, mine, json.loads(args.summary.read_text()))
    if args.symbol_test:
        result["symbol_test"] = symbol_test()
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{'run':14s} {'cadence':>7s} {'max eta':>8s} {'tangency':>9s} {'ledger':>9s} {'t_ann':>8s}  state")
    for name, r in mine.items():
        ta = "none" if r["t_ann"] is None else f"{r['t_ann']:.4f}"
        why = f" ({', '.join(r['missed_limits'])})" if r["missed_limits"] else ""
        print(
            f"{name:14s} {str(r['cadence_ok']):>7s} {r['max_eta']:8.3f} {r['pre_tang_max']:9.2e} "
            f"{r['max_ledger']:9.2e} {ta:>8s}  {r['state']}{why}"
        )
    print("required runs invalid:", invalid_required)
    print("second attempt open:", result["second_attempt_open"], "| verdict:", result["verdict"])
    if args.summary:
        print("against the shipped summary:", result["against_the_shipped_summary"])


if __name__ == "__main__":
    main()
