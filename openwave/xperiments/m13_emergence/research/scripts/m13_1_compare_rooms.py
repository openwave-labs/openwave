"""M13.1 checks G1 to G5 on the rooms' returns, written and frozen before any room opens.

Reads research/m13_1/returns/solver/ and .../audit/ (results.json, profiles.json) and judges:

  recompute  each room's stated numbers against the maintainers' own integrals of that room's saved
             profiles: E, the five terms, N, I_a and I_b within 1e-6 (relative), K within 1e-4; and
             E equal to T1 + T2 - T3 - T4 + T5 of the stated terms within 1e-9; and the last mesh
             level and the last box level equal to the reported value within the G1 tolerance
  equations  the three printed equations, each multiplied by r^2, hold on the saved profiles within
             1e-4, two points at each end left out (second derivatives by a fourth-order difference of the saved first
             derivatives)
  G1  the solver room against the audit room, every output: E, T1 (set B), I_a, I_b and their sum
      within 1e-6 (relative), K within 1e-4
  G2  the integral N of each solution within 1e-6 of 1
  G3  at each solution, identities the rooms are not told: scaling x -> a x gives
      T1 + 3 T2 = T3 + 3 T4, and the equation for w gives T5 = 2 (T3 + T4); in set A, the
      equation for s gives I_b = (8 pi / 3) * integral of s * (g / (2 pi^2)) * (-F') sin(F)^2 dr,
      taken on the saved profiles; each within 1e-6 relative
  G4  between the two finest meshes and between the two largest boxes, every output of each room
      moves by less than its G1 tolerance
  G5  each room's broken solver returns finite numbers and is rejected by G2 or by the first two
      identities of G3 as they stand here; a number that is not finite leaves G5 open, which is not
      a pass. Its declared signature (N and the second identity kept, the first missed by 1/9) is
      reported beside the verdict

The integrals use Simpson's rule in u, with r = 20 u^2 and 4001 points. For set B the part of T1
outside r = 20 is added from the leading 1/r^2 fall of F. K is recomputed by a route of its own:
(8/3) T1 plus the second derivative of the w part, written in Fourier space for the carried density.
No reference value of the author appears here, and no gate reads one.

Usage, from the repository root:
    python3 openwave/xperiments/m13_emergence/research/scripts/m13_1_compare_rooms.py [--selftest]
The first form writes research/data/m13_1_compare_rooms.json and exits 1 if a gate fails. The
self-test builds synthetic returns from a trial profile (not a solution), checks that the clean set
passes, and that each planted defect turns its own gate red.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RETURNS = HERE.parent / "m13_1" / "returns"
OUT = HERE.parent / "data" / "m13_1_compare_rooms.json"

G, MV, RMAX, N_PTS = 15.0, 3.0**0.5, 20.0, 4001
SETS = {"A": 1.0, "B": 0.0}  # the parameter m of each set; f = 1
TOL, TOL_K, TOL_SUM, TOL_EQ = 1e-6, 1e-4, 1e-9, 1e-4
TERMS = ("T1", "T2", "T3", "T4", "T5")
OUTPUTS = {"A": ("E", "I_a", "I_b"), "B": ("E", "T1", "K")}
u = np.linspace(0.0, 1.0, N_PTS)
r = RMAX * u**2
simpson = np.full(N_PTS, 2.0)
simpson[1::2], simpson[0], simpson[-1] = 4.0, 1.0, 1.0
W = simpson * (u[1] / 3.0) * 2.0 * RMAX * u  # integral dr over [0, RMAX]


def tol_of(name):
    return TOL_K if name == "K" else TOL


def rel(a, b):
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("inf")
    return abs(a - b) / max(abs(b), 1e-300)


def second_derivative_k(density, t1):
    """K = (8/3) T1 + d2/dt2 of (g^2/2) * integral d3k/(2pi)^3 |n(k_t)|^2 / (k^2 + M^2) at t = 0."""
    k = np.linspace(0.0, 60.0, 6001)
    wk = np.full(k.size, 2.0)
    wk[1::2], wk[0], wk[-1] = 4.0, 1.0, 1.0
    wk *= k[1] / 3.0
    nk = np.array([np.sum(W * 4.0 * np.pi * r**2 * density * np.sinc(q * r / np.pi)) for q in k])
    what2 = (G * nk / (k**2 + MV**2)) ** 2
    kernel = -(4.0 / 3.0) * k**2 + (16.0 / 15.0) * k**4 / (k**2 + MV**2)
    return (8.0 / 3.0) * t1 + float(np.sum(wk * k**2 / (2.0 * np.pi**2) * kernel * what2))


def integrals(p, name):
    """The outputs of one set from its saved profiles."""
    m, vol = SETS[name], 4.0 * np.pi
    sf2 = np.sin(p["F"]) ** 2
    fall = -p["dF"] * sf2 / (2.0 * np.pi**2)  # r^2 n
    out = {
        "T1": vol * np.sum(W * (0.5 * (r * p["dF"]) ** 2 + sf2)),
        "T2": vol * m**2 * np.sum(W * r**2 * (1.0 - np.cos(p["F"]))),
        "T3": vol * np.sum(W * 0.5 * (r * p["dw"]) ** 2),
        "T4": vol * np.sum(W * 0.5 * (MV * r * p["w"]) ** 2),
        "T5": vol * G * np.sum(W * p["w"] * fall),
        "N": vol * np.sum(W * fall),
    }
    if name == "B":
        out["T1"] += vol * (p["F"][-1] * RMAX**2) ** 2 / RMAX**3
        density = np.zeros(N_PTS)
        density[1:] = fall[1:] / r[1:] ** 2
        density[0] = -p["dF"][0] ** 3 / (2.0 * np.pi**2)
        out["K"] = second_derivative_k(density, out["T1"])
    else:
        over = np.zeros(N_PTS)
        over[1:] = p["s"][1:] / r[1:]
        c8 = 8.0 * np.pi / 3.0
        out["I_a"] = c8 * np.sum(W * r**2 * sf2)
        out["I_b"] = c8 * np.sum(W * (p["ds"] ** 2 + 2.0 * over**2 + (MV * p["s"]) ** 2))
    out["E"] = out["T1"] + out["T2"] - out["T3"] - out["T4"] + out["T5"]
    return {key: float(v) for key, v in out.items()}


def source_of_s(p):
    return (G / (2.0 * np.pi**2)) * (-p["dF"]) * np.sin(p["F"]) ** 2


def equation_residuals(p, name, force=0.0):
    """Largest residual of r^2 times each printed equation on the saved points."""

    def r2_ddr(f):  # r^2 df/dr = 10 u^3 df/du, fourth order inside
        h, d = u[1], np.zeros(N_PTS)
        d[2:-2] = (f[:-4] - 8.0 * f[1:-3] + 8.0 * f[3:-1] - f[4:]) / (12.0 * h)
        return 10.0 * u**3 * d

    m, c, sf2 = SETS[name], G / (2.0 * np.pi**2), np.sin(p["F"]) ** 2
    eq = {
        "F": r2_ddr(p["dF"])
        + 2.0 * r * p["dF"]
        - np.sin(2.0 * p["F"])
        - m**2 * r**2 * np.sin(p["F"])
        - c * p["dw"] * sf2
        - force,  # zero for a room; the self-test passes what its trial F misses
        "w": r2_ddr(p["dw"]) + 2.0 * r * p["dw"] - (MV * r) ** 2 * p["w"] - c * p["dF"] * sf2,
    }
    if name == "A":
        eq["s"] = -r2_ddr(p["ds"]) + (2.0 + (MV * r) ** 2) * p["s"] - r**2 * source_of_s(p)
    return {k: float(np.max(np.abs(v[2:-2]))) for k, v in eq.items()}


def identities(t):
    left = t["T1"] + 3.0 * t["T2"]
    return {
        "scaling": rel(t["T3"] + 3.0 * t["T4"], left),
        "w_equation": rel(2.0 * (t["T3"] + t["T4"]), t["T5"]),
    }


def numbers(node):
    if isinstance(node, dict):
        return {k: (v if k in ("label", "verdict") else numbers(v)) for k, v in node.items()}
    if isinstance(node, list):
        return [numbers(v) for v in node]
    return float(node)


def strict(node):
    """The record as strict JSON: a number that is not finite becomes a string."""
    if isinstance(node, dict):
        return {k: strict(v) for k, v in node.items()}
    if isinstance(node, list):
        return [strict(v) for v in node]
    return repr(node) if isinstance(node, float) and not np.isfinite(node) else node


def load_room(folder):
    res = numbers(json.loads((folder / "results.json").read_text()))
    raw = json.loads((folder / "profiles.json").read_text())
    want = {"A": {"F", "dF", "w", "dw", "s", "ds"}, "B": {"F", "dF", "w", "dw"}}
    if {k: set(v) for k, v in raw.items()} != want:
        raise ValueError(f"{folder.name}: profiles.json does not have the packet's shape")
    prof = {s: {k: np.array(v, dtype=float) for k, v in raw[s].items()} for s in SETS}
    for s in SETS:
        for k, v in prof[s].items():
            if v.size != N_PTS:
                raise ValueError(f"{folder.name}: {s}.{k} has {v.size} points, not {N_PTS}")
        for kind in ("meshes", "boxes"):
            if len(res[s][kind]) < 3:
                raise ValueError(f"{folder.name}: {s}.{kind} has fewer than three levels")
    return {"results": res, "profiles": prof}


def judge(solver, audit):
    rooms = {"solver": solver, "audit": audit}
    out = {"rooms": {}, "gates": {}}
    bad = {g: [] for g in ("recompute", "equations", "G1", "G2", "G3", "G4", "G5")}
    for name, room in rooms.items():
        res, rep = room["results"], {}
        for s in SETS:
            t, own = res[s], integrals(room["profiles"][s], s)
            stated = t["T1"] + t["T2"] - t["T3"] - t["T4"] + t["T5"]
            diffs = {k: rel(t[k], own[k]) for k in own if not (k == "T2" and s == "B")}
            if s == "B" and not abs(t["T2"]) <= TOL:
                bad["recompute"].append(f"{name} B T2")
            bad["recompute"] += [f"{name} {s} {k}" for k, d in diffs.items() if not d <= tol_of(k)]
            if not rel(stated, t["E"]) <= TOL_SUM:
                bad["recompute"].append(f"{name} {s} sum of terms")
            residuals = equation_residuals(
                room["profiles"][s], s, room.get("force", {}).get(s, 0.0)
            )
            bad["equations"] += [
                f"{name} {s} {k}" for k, d in residuals.items() if not d <= TOL_EQ
            ]
            for kind in ("meshes", "boxes"):
                for k in OUTPUTS[s]:
                    if not rel(t[kind][-1][k], t[k]) <= tol_of(k):
                        bad["recompute"].append(f"{name} {s} last of {kind} {k}")
            ids = identities(t)
            if s == "A":
                p = room["profiles"][s]
                on_shell = (8.0 * np.pi / 3.0) * np.sum(W * p["s"] * source_of_s(p))
                ids["s_equation"] = rel(t["I_b"], float(on_shell))
            if not abs(t["N"] - 1.0) <= TOL:
                bad["G2"].append(f"{name} {s}")
            bad["G3"] += [f"{name} {s} {k}" for k, d in ids.items() if not d <= TOL]
            moves = {}
            for kind in ("meshes", "boxes"):
                last, prev = t[kind][-1], t[kind][-2]
                for k in OUTPUTS[s]:
                    moves[f"{kind} {k}"] = d = rel(prev[k], last[k])
                    if not d < tol_of(k):
                        bad["G4"].append(f"{name} {s} {kind} {k}")
            rep[s] = {
                "stated": {k: v for k, v in t.items() if isinstance(v, float)},
                "recompute_relative_difference": diffs,
                "N_minus_1": t["N"] - 1.0,
                "identities": ids,
                "equation_residuals": residuals,
                "refinement_moves": moves,
            }
        ctrl = res["control"]
        ids = identities(ctrl)
        finite = all(np.isfinite(ctrl[k]) for k in (*TERMS, "E", "N"))
        fails = not abs(ctrl["N"] - 1.0) <= TOL or any(not d <= TOL for d in ids.values())
        rejected = finite and fails
        declared = (
            finite
            and abs(ctrl["N"] - 1.0) <= TOL
            and ids["w_equation"] <= TOL
            and abs(ids["scaling"] - 1.0 / 9.0) <= 10.0 * TOL
        )
        if not rejected:
            bad["G5"].append(name)
        rep["control"] = {
            "N_minus_1": ctrl["N"] - 1.0,
            "identities": ids,
            "rejected": rejected,
            "signature_as_declared": declared,
        }
        out["rooms"][name] = rep
    a, b = solver["results"], audit["results"]
    g1 = {f"{s} {k}": rel(a[s][k], b[s][k]) for s in SETS for k in OUTPUTS[s]}
    g1["A I_a + I_b"] = rel(a["A"]["I_a"] + a["A"]["I_b"], b["A"]["I_a"] + b["A"]["I_b"])
    bad["G1"] = [k for k, d in g1.items() if not d <= tol_of(k.split()[-1])]
    out["G1_relative_differences"] = g1
    out["K_above_twice_T1"] = {n: x["results"]["B"]["K"] > 2.0 * x["results"]["B"]["T1"] for n, x in rooms.items()}  # fmt: skip
    out["gates"] = {g: {"pass": not v, "failed": v} for g, v in bad.items()}
    out["verdict"] = "pass" if not any(bad.values()) else "fail"
    return out


def trial_profiles(name):
    """A trial F of size a (not a solution) with w and s from their linear equations by quadrature."""
    r_ = np.where(r > 0, r, 1e-300)

    def cumulative(f):  # integral of f dr from 0, fourth order in u
        g = f * 2.0 * RMAX * u
        h = u[1]
        mid = np.empty(N_PTS - 1)
        mid[1:-1] = (-g[:-3] + 13 * g[1:-2] + 13 * g[2:-1] - g[3:]) * h / 24.0
        mid[0] = (5 * g[0] + 8 * g[1] - g[2]) * h / 12.0
        mid[-1] = (5 * g[-1] + 8 * g[-2] - g[-3]) * h / 12.0
        return np.concatenate([[0.0], np.cumsum(mid)])

    def build(a):
        x = r / a
        if name == "A":  # exponential fall
            F, dF = np.pi * np.exp(-x), -(np.pi / a) * np.exp(-x)
        else:  # 1/r^2 fall
            root = np.sqrt(1.0 + x**2)
            F, dF = np.pi * (1.0 - x / root), -(np.pi / a) / root**3
        q = -dF * np.sin(F) ** 2 / (2.0 * np.pi**2)  # r^2 n
        mr = MV * r_
        e, sh = np.exp(-mr), np.sinh(mr)
        inner, tail = cumulative(sh * q / r_), cumulative(e * q / r_)
        outer = tail[-1] - tail
        inner[0] = 0.0
        w = np.where(r > 0, G * (e * inner + sh * outer) / mr, G * outer)
        dw = np.where(r > 0, G * (-e * inner + np.cosh(mr) * outer) / r_ - w / r_, 0.0)
        reg, sing = np.cosh(mr) - sh / mr, e * (1.0 + 1.0 / mr)
        reg = np.where(mr < 1e-2, mr**2 / 3.0 + mr**4 / 30.0, reg)
        i2, o2 = cumulative(reg * q), cumulative(np.where(r > 0, sing * q, 0.0))
        o2 = o2[-1] - o2
        s = np.where(r > 0, G * (sing * i2 + reg * o2) / MV, 0.0)
        dreg = np.where(
            mr < 1e-2, 2 * mr / 3.0 + 2 * mr**3 / 15.0, sh - np.cosh(mr) / mr + sh / mr**2
        )
        dsing = -e * (1.0 + 1.0 / mr + 1.0 / mr**2)
        ds = np.where(r > 0, G * (dsing * i2 + dreg * o2), 0.0)
        p = {"F": F, "dF": dF, "w": w, "dw": dw}
        return p | ({"s": s, "ds": ds} if name == "A" else {})

    def gap(a):
        t = integrals(build(a), name)
        return t["T1"] + 3 * t["T2"] - t["T3"] - 3 * t["T4"]

    lo, hi = 0.2, 2.0
    assert gap(lo) < 0 < gap(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return build(0.5 * (lo + hi))


def selftest():
    with np.errstate(all="ignore"):  # the r = 0 entries are replaced by their limits
        prof = {s: trial_profiles(s) for s in SETS}
    force = {}
    for s in SETS:  # the trial F is not a solution: carry what it misses as a known force
        q, h = prof[s], u[1]
        d = np.zeros(N_PTS)
        d[2:-2] = (q["dF"][:-4] - 8 * q["dF"][1:-3] + 8 * q["dF"][3:-1] - q["dF"][4:]) / (12 * h)
        sf2 = np.sin(q["F"]) ** 2
        force[s] = 10 * u**3 * d + 2 * r * q["dF"] - np.sin(2 * q["F"])
        force[s] = force[s] - (
            SETS[s] ** 2 * r**2 * np.sin(q["F"]) + G / (2 * np.pi**2) * q["dw"] * sf2
        )
    base = {}
    for s in SETS:
        t = integrals(prof[s], s)
        level = {"label": "x", **{k: t[k] for k in {"E", "T1", "N", *OUTPUTS[s]}}}
        base[s] = {**t, "meshes": [dict(level) for _ in range(3)], "boxes": [dict(level) for _ in range(3)]}  # fmt: skip
    broken = {k: base["A"][k] for k in (*TERMS, "E", "N")}
    broken["T3"] = broken["T3"] * 0.98
    base["control"] = {**broken, "verdict": "broken"}
    clean = {"results": base, "profiles": prof, "force": force}

    # K against a direct second difference of the carried w part, integrated over directions
    dens = np.zeros(N_PTS)
    p = prof["B"]
    dens[1:] = -p["dF"][1:] * np.sin(p["F"][1:]) ** 2 / (2 * np.pi**2 * r[1:] ** 2)
    dens[0] = -p["dF"][0] ** 3 / (2 * np.pi**2)
    xs, ws = np.polynomial.legendre.leggauss(24)
    kk, wkk = np.polynomial.legendre.leggauss(400)
    kk, wkk = 15.0 * (kk + 1), 15.0 * wkk
    ph = (np.arange(48) + 0.5) * 2 * np.pi / 48
    fine = np.linspace(0, 45, 9001)
    nk = np.array([np.sum(W * 4 * np.pi * r**2 * dens * np.sinc(q * r / np.pi)) for q in fine])

    def w_part(t):
        total = 0.0
        for c, wc in zip(xs, ws):
            st = np.sqrt(1 - c**2)
            stretch = np.sqrt((np.exp(t) * st * np.cos(ph)) ** 2 + (np.exp(-t) * st * np.sin(ph)) ** 2 + c**2)  # fmt: skip
            for z in stretch:
                total += wc * (2 * np.pi / 48) * np.sum(wkk * kk**2 * np.interp(kk * z, fine, nk) ** 2 / (kk**2 + MV**2))  # fmt: skip
        return 0.5 * G**2 * total / (2 * np.pi) ** 3

    h = 0.05
    d2 = (-w_part(2 * h) + 16 * w_part(h) - 30 * w_part(0) + 16 * w_part(-h) - w_part(-2 * h)) / (12 * h**2)  # fmt: skip
    k_direct = (8.0 / 3.0) * base["B"]["T1"] + d2
    k_gap = rel(base["B"]["K"], k_direct)
    print(f"K by Fourier kernel against a direct second difference: {k_gap:.1e} relative")
    ok_all = k_gap < 1e-4

    def shift(room, path, factor, both=False):
        def apply(rooms):
            for one in rooms if both else [rooms[room]]:
                node = one["results"]
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] *= factor

        return apply

    def fix_control(rooms):
        for k in (*TERMS, "E", "N"):
            rooms[1]["results"]["control"][k] = rooms[1]["results"]["A"][k]

    def no_force(rooms):
        rooms[0]["force"]["B"] = 0.0

    def nan_control(rooms):
        for one in rooms:
            for k in (*TERMS, "E", "N"):
                one["results"]["control"][k] = float("nan")

    def zero_control(rooms):  # finite and wrong: rejected, with another signature than declared
        for one in rooms:
            for k in (*TERMS, "E", "N"):
                one["results"]["control"][k] = 0.0

    def wrong_s(rooms):  # a shared error in s, consistently stated
        for one in rooms:
            for key in ("s", "ds"):
                one["profiles"]["A"][key] = one["profiles"]["A"][key] * 1.01
            i_b = integrals(one["profiles"]["A"], "A")["I_b"]
            one["results"]["A"]["I_b"] = i_b
            for kind in ("meshes", "boxes"):
                for level in one["results"]["A"][kind]:
                    level["I_b"] = i_b

    def scale_w(rooms):  # both rooms solve with a wrong coupling, consistently stated
        for one in rooms:
            for key in ("w", "dw"):
                one["profiles"]["A"][key] = one["profiles"]["A"][key] * 1.001
            one["results"]["A"].update(integrals(one["profiles"]["A"], "A"))
            for kind in ("meshes", "boxes"):
                for level in one["results"]["A"][kind]:
                    level.update({k: one["results"]["A"][k] for k in ("E", "T1", "N")})

    cases = {
        "clean": (None, set()),
        "F misses its equation in one room": (no_force, {"equations"}),
        "s solves a wrong equation in both rooms": (wrong_s, {"equations", "G3"}),
        "last mesh level is not the reported value": (
            shift(0, ("A", "meshes", 2, "E"), 1 + 2e-6),
            {"recompute", "G4"},
        ),
        "control all nan": (nan_control, {"G5"}),
        "control all zero": (zero_control, set()),
        "stated E off by 2e-6 in one room": (shift(0, ("A", "E"), 1 + 2e-6), {"recompute", "G1"}),
        "I_b of one room off by 2e-6": (
            shift(1, ("A", "I_b"), 1 + 2e-6),
            {"recompute", "G1", "G3"},
        ),
        "K of one room off by 3e-4": (shift(0, ("B", "K"), 1 + 3e-4), {"recompute", "G1"}),
        "K off by 5e-5 stays inside": (shift(0, ("B", "K"), 1 + 5e-5), set()),
        "N off by 2e-6 in both rooms": (shift(0, ("B", "N"), 1 + 2e-6, True), {"recompute", "G2"}),
        "w scaled by 1.001 in both rooms": (scale_w, {"equations", "G3"}),
        "second mesh off by 2e-6": (shift(0, ("A", "meshes", 1, "E"), 1 + 2e-6), {"G4"}),
        "second box off by 2e-6": (shift(1, ("B", "boxes", 1, "T1"), 1 + 2e-6), {"G4"}),
        "control equal to the good solver": (fix_control, {"G5"}),
        "a nan in one room": (shift(0, ("A", "I_a"), float("nan")), {"recompute", "G1"}),
    }
    for label, (plant, want) in cases.items():
        rooms = [copy.deepcopy(clean), copy.deepcopy(clean)]
        if plant:
            plant(rooms)
        res = judge(*rooms)
        red = {g for g, v in res["gates"].items() if not v["pass"]}
        ok = red == want
        ok_all &= ok
        print(f"{label}: red {sorted(red)} ({'as planted' if ok else 'WRONG, want ' + str(sorted(want))})")  # fmt: skip
    print("selftest", "clean" if ok_all else "FAILED")
    return 0 if ok_all else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    res = judge(load_room(RETURNS / "solver"), load_room(RETURNS / "audit"))
    OUT.write_text(json.dumps(strict(res), indent=2, allow_nan=False) + "\n")
    for g, v in res["gates"].items():
        print(g, "pass" if v["pass"] else f"FAIL {v['failed']}")
    for name, room in res["rooms"].items():
        print(name, "control signature as declared:", room["control"]["signature_as_declared"])
    print(res["verdict"])
    return 0 if res["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
