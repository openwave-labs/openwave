"""M12.1 checks G1 to G5 on the rooms' returns, written and frozen before any room opens.

Reads the two rooms' returns (research/m12_1/returns/solver/ and .../audit/) and judges:

  G1  the solver's omega_hat against the audit room's: agree within 1e-9 (absolute)
  G2  each room's largest constraint residual over all sites and steps: below 1e-10
  G3  each room's largest relative change of the total norm: below 1e-10
  G4  each room's broken stepper is rejected: its constraint or norm reading reaches
      1e-10, or its omega_hat differs from the same room's good omega_hat by more than 1e-9
  G5  each room's omega_hat against the continuous-time frequency of the small
      density oscillation, inside a relative band of 5e-3 (designer side; the formula
      and its value never entered the packet)

omega_hat is recomputed from each room's d_series with the task's formula and must match
the room's stated value within 1e-11 (the arccos is ill-conditioned near one, so summation
order alone moves it by a few 1e-13). The constraint, norm and control numbers are read as
the rooms state them; the designer reruns each room's solve.py in its sandbox after copy-out
and checks the regenerated files byte for byte (the plan's Amendment 2). Every gate reads
numbers parsed from the returns, never constants.

Usage, from the repository root:
    python3 openwave/xperiments/m12_torphy/research/scripts/m12_1_compare_rooms.py
    python3 openwave/xperiments/m12_torphy/research/scripts/m12_1_compare_rooms.py --selftest
The first writes research/data/m12_1_compare_rooms.json and exits 1 if a gate fails.
The self-test builds synthetic returns, checks that the clean set passes, and that each
planted defect turns its gate red.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RETURNS = HERE.parent / "m12_1" / "returns"
OUT = HERE.parent / "data" / "m12_1_compare_rooms.json"

H = 1.0 / 20.0
KAPPA = LAM = Q = 0.5
EPS = 1e-4
K = 2.0 * math.pi / 32.0
TOL_G1 = 1e-9
TOL_G23 = 1e-10
TOL_G4_OMEGA = 1e-9
BAND_G5 = 5e-3
TOL_RECOMPUTE = 1e-11


def omega_continuous():
    """Continuous-time frequency of the small density oscillation about the uniform state."""
    kk = 2.0 - 2.0 * math.cos(K)
    rho_bar = 1.0 + EPS**2 / 2.0
    w2 = KAPPA**2 * kk**2 + 2.0 * LAM * rho_bar * KAPPA * kk + 2.0 * KAPPA * Q**2 * rho_bar
    return math.sqrt(w2)


def omega_from_series(d):
    num = sum(d[n] * (d[n + 1] + d[n - 1]) for n in range(1, 4000))
    den = 2.0 * sum(d[n] ** 2 for n in range(1, 4000))
    return math.acos(num / den) / H


def load_room(folder):
    res = json.loads((folder / "results.json").read_text())
    series = [float(x) for x in json.loads((folder / "d_series.json").read_text())]
    if len(series) != 4001:
        raise ValueError(f"{folder.name}: d_series has {len(series)} entries, not 4001")
    ctrl = res["control"]
    return {
        "omega_hat": float(res["omega_hat"]),
        "max_constraint": float(res["max_constraint"]),
        "max_norm_change": float(res["max_norm_change"]),
        "control": {
            "omega_hat": float(ctrl["omega_hat"]),
            "max_constraint": float(ctrl["max_constraint"]),
            "max_norm_change": float(ctrl["max_norm_change"]),
        },
        "omega_recomputed": omega_from_series(series),
        "series": series,
    }


def judge(solver, audit):
    w_lin = omega_continuous()
    rooms = {"solver": solver, "audit": audit}
    out = {"omega_continuous": w_lin, "rooms": {}, "gates": {}}
    recompute_ok = True
    for name, r in rooms.items():
        diff = abs(r["omega_recomputed"] - r["omega_hat"])
        recompute_ok &= diff <= TOL_RECOMPUTE
        out["rooms"][name] = {
            "omega_hat": r["omega_hat"],
            "omega_recomputed_from_series": r["omega_recomputed"],
            "recompute_difference": diff,
            "max_constraint": r["max_constraint"],
            "max_norm_change": r["max_norm_change"],
            "control": r["control"],
            "relative_offset_from_continuous": r["omega_hat"] / w_lin - 1.0,
        }
    g1 = abs(solver["omega_hat"] - audit["omega_hat"])
    out["gates"]["recompute"] = {"pass": recompute_ok, "rule": f"stated omega_hat equals the series recompute within {TOL_RECOMPUTE}"}
    out["gates"]["G1"] = {"pass": g1 < TOL_G1, "difference": g1, "series_max_difference": max(abs(a - b) for a, b in zip(solver["series"], audit["series"]))}
    out["gates"]["G2"] = {"pass": all(r["max_constraint"] < TOL_G23 for r in rooms.values())}
    out["gates"]["G3"] = {"pass": all(r["max_norm_change"] < TOL_G23 for r in rooms.values())}
    rejected = {}
    for name, r in rooms.items():
        c = r["control"]
        rejected[name] = (c["max_constraint"] >= TOL_G23 or c["max_norm_change"] >= TOL_G23
                          or abs(c["omega_hat"] - r["omega_hat"]) > TOL_G4_OMEGA)
    out["gates"]["G4"] = {"pass": all(rejected.values()), "rejected": rejected}
    out["gates"]["G5"] = {"pass": all(abs(r["omega_hat"] / w_lin - 1.0) <= BAND_G5 for r in rooms.values()), "band": BAND_G5}
    out["verdict"] = "pass" if all(g["pass"] for g in out["gates"].values()) else "fail"
    return out


def write_room(folder, omega, series, max_c, max_n, ctrl):
    folder.mkdir(parents=True)
    (folder / "results.json").write_text(json.dumps({
        "omega_hat": repr(omega), "max_constraint": max_c, "max_norm_change": max_n,
        "constraint_at_time_zero": 0.0, "control": ctrl}))
    (folder / "d_series.json").write_text(json.dumps([repr(x) for x in series]))


def selftest():
    w = omega_continuous() * (1.0 + 2e-4)
    series = [1e-6 * math.cos(w * H * n + 0.3) for n in range(4001)]
    wt = omega_from_series(series)
    good_ctrl = {"omega_hat": repr(wt + 1e-6), "max_constraint": 1e-4, "max_norm_change": 1e-15, "verdict": "broken"}
    cases = {
        "clean": ({}, "pass", None),
        "G1: audit omega off by 2e-9": ({"audit_omega": wt + 2e-9, "audit_series_shift": True}, "fail", "G1"),
        "G2: solver constraint 1e-10": ({"solver_max_c": 1e-10}, "fail", "G2"),
        "G3: audit norm 2e-10": ({"audit_max_n": 2e-10}, "fail", "G3"),
        "G4: solver control not rejected": ({"solver_ctrl": {"omega_hat": repr(wt), "max_constraint": 1e-14, "max_norm_change": 1e-15, "verdict": "x"}}, "fail", "G4"),
        "G5: both rooms 1 percent high": ({"scale": 1.01}, "fail", "G5"),
        "recompute: stated value not the series value": ({"solver_stated": wt + 1e-9}, "fail", "recompute"),
        "G4 by omega only: control keeps the constraint, moves omega": ({"solver_ctrl": {"omega_hat": repr(wt + 1e-6), "max_constraint": 1e-14, "max_norm_change": 1e-15, "verdict": "x"}}, "pass", None),
    }
    report = {}
    ok_all = True
    for label, (p, want, gate) in cases.items():
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            scale = p.get("scale", 1.0)
            if scale != 1.0:
                s_series = [1e-6 * math.cos(w * scale * H * n + 0.3) for n in range(4001)]
            else:
                s_series = series
            ws = omega_from_series(s_series)
            a_series = s_series
            wa = ws
            if p.get("audit_series_shift"):
                a_series = [1e-6 * math.cos((p["audit_omega"]) * H * n + 0.3) for n in range(4001)]
                wa = omega_from_series(a_series)
            write_room(base / "solver", p.get("solver_stated", ws), s_series, p.get("solver_max_c", 1e-14), 1e-15, p.get("solver_ctrl", good_ctrl))
            write_room(base / "audit", wa, a_series, 1e-14, p.get("audit_max_n", 1e-15), good_ctrl)
            res = judge(load_room(base / "solver"), load_room(base / "audit"))
            got = res["verdict"]
            right_gate = gate is None or not res["gates"][gate]["pass"]
            ok = got == want and right_gate
            ok_all &= ok
            report[label] = f"{got} ({'as planted' if ok else 'WRONG'})"
    for k, v in report.items():
        print(f"{k}: {v}")
    print("selftest", "clean" if ok_all else "FAILED")
    return 0 if ok_all else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    res = judge(load_room(RETURNS / "solver"), load_room(RETURNS / "audit"))
    OUT.write_text(json.dumps(res, indent=2) + "\n")
    for g, v in res["gates"].items():
        print(g, "pass" if v["pass"] else "FAIL")
    print(res["verdict"])
    return 0 if res["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
