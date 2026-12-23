"""M5.78, first part, the report: a reader of the run's result files (written by the frozen copies of m5_78_energy.py and
m5_78_run.py). It was written after the words, apart from the frozen set, and imports none of it. It decides no word and
changes none, evaluates no energy and no gradient, and writes nothing into the run folder but its matplotlib cache. It
copies the words, the numbers and the prints into the tracked summary, draws the two figures from the recorded
energies and the stored fields, prints the tables of the findings page, and takes C-41's listing a third time.

EQUATIONS (the plan's numbering, m5_78_task_details.md; implemented in the frozen scripts, read here)
    (H7)  E_int = E_pair - E_1 - E_2 + c_arm T_out, c_A = 1, c_B = 8 c(delta)
    (H8)  K_r = 4 E_r(4), Delta_n = (K_{n+1} - K_n)/|K_4|, q = (Delta_3 - Delta_2)/(Delta_2 - Delta_1),
          b = Delta_3 - (Delta_3 - Delta_2) q/(q - 1)
    (H9)  kappa_d = (E_4 - E_3)/(E_3 - E_2), E_inf = E_4 + (E_4 - E_3) kappa_d/(1 - kappa_d)
    (H11) s(Theta) = (1 - delta) INT_0^Theta sqrt(sin^2 t + delta^2 cos^2 t) dt, s = s(pi)(1 - u)/2
What this reader forms from the recorded numbers (arithmetic on recorded energies, no energy is evaluated):
    (H7) to (H9) again from every state's record, compared with final.json      consistency
    each clause of the rule in its order, met or missed, on final.json's numbers   clauses
    (H11) on the grid of a figure, for the start that the difference is taken from  start_theta

EQUATION-TO-CODE MAP OF THE RECORD: printed by --tables from the sources, with line anchors   code_map

MODES (the run folder defaults to ../checkpoints/m5_78/run, relative to this script)
    python3 -I -B m5_78_report.py --summary ../data/m5_78_summary.json
    python3 -I -B m5_78_report.py --figures ../plots
    python3 -I -B m5_78_report.py --tables OUT.md
    (any of them together; --kdir DIR names another run folder)
"""
import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RDIR = HERE.parent
KDEF = RDIR / "checkpoints" / "m5_78" / "run"
PAGE = RDIR / "tasks" / "m5_78_task_details.md"

import numpy as np  # noqa: E402

H = {1: 1 / 4, 2: 1 / 8, 3: 1 / 16, 4: 1 / 32}
DIST = {1: (2.0, 4.0), 2: (1.0, 2.0, 4.0), 3: (1.0, 2.0, 4.0), 4: (1.0, 2.0, 4.0)}
R0, R2 = 40.0, 80.0
BOXN = {R0: "R0", R2: "2R0"}
GROUPS = {"B": "arm B, the ladder", "S2": "arm B, the second start", "C39": "arm B at delta = 0 (C-39)",
          "A34": "arm A (C-34)", "C42": "the unwound state (C-42)"}
SCRIPTS = ("m5_78_energy.py", "m5_78_run.py", "m5_21_2b_a_instrument.py")


# ================= reading =================
def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_all(kdir):
    r = {"k": kdir, "final": load(kdir / "items" / "final.json"), "done": load(kdir / "ALL_DONE")}
    r["states"] = {p.stem: load(p) for p in sorted((kdir / "items").glob("*.json"))
                   if p.stem.split("_")[0] in ("B", "S2", "C39", "A34", "C42")}
    r["controls"] = {p.stem[8:]: load(p) for p in sorted((kdir / "items").glob("control_*.json"))}
    r["identity"] = load(kdir / "scripts_frozen" / "identity.json")
    r["listings"] = [load(kdir / "items" / ("listing_%s.json" % n))["files"] for n in ("first", "second")]
    for name, s in r["states"].items():                   # the trail of a descent: the opening ratio, the window
        if "gate" in s:
            with np.load(kdir / "states" / (name + ".npz"), allow_pickle=False) as z:
                h = z["hist"]
            s["trail"] = {"length": len(h), "E_1": float(h[0, 0]), "smallest_ratio": float(h[:, 1].min())}
            at = s["gate"]["opened_at"]
            if at:
                s["trail"]["opening_ratio"] = float(h[at - 1, 1])
                s["trail"]["below_before_opening"] = int(np.sum(h[:at - 1, 1] <= 1e-6))
    return r


def third_listing():
    """C-41 a third time: every file of the scripts folder with its size and sha256, this task's own left out."""
    return {str(p.relative_to(HERE)): [p.stat().st_size, sha(p)] for p in sorted(HERE.rglob("*"))
            if p.is_file() and not p.name.startswith("m5_78_")}


def listings(r):
    three = r["listings"] + [third_listing()]
    digest = [hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest() for x in three]
    changed = sorted(k for k in set(three[0]) | set(three[2]) if three[0].get(k) != three[2].get(k))
    return {"files": [len(x) for x in three], "sha256": digest, "identical": len(set(digest)) == 1,
            "changed_first_to_third": changed}


# ================= the arithmetic again, beside final.json =================
def sid(group, r, kind, d, R):
    return "%s_r%d_%s_d%g_R%g" % (group, r, kind, d, R)


def key(r, d, R):
    return "r%d d%g R%g" % (r, d, R)


def interaction(r, group, coefficient, one_single):
    out, T = {}, r["final"]["O19"]["T_out"]
    for rung in H:
        for d in DIST[rung]:
            for R in (R0, R2):
                e = [r["states"][sid(group, rung, k, d, R)]["E"] for k in (("pair", "s1", "s1") if one_single else ("pair", "s1", "s2"))]
                out[key(rung, d, R)] = e[0] - e[1] - e[2] + coefficient * T["d%g R%g" % (d, R)]
    return out


def ladder(E):
    X = {(g, d): E[key(g, d, R2)] for g in H for d in DIST[g]}
    K = [4 * X[(g, 4.0)] for g in H]
    D = [(K[i + 1] - K[i]) / abs(K[3]) for i in range(3)]
    q = (D[2] - D[1]) / (D[1] - D[0])
    n = {"K": K, "Delta": D, "ratio": q, "drift": D[2] - (D[2] - D[1]) * q / (q - 1)}
    n["p_r"] = {str(g): float(-np.polyfit(np.log(DIST[g]), np.log([-X[(g, d)] for d in DIST[g]]), 1)[0]) for g in H}
    n["kappa"] = {str(d): (X[(4, d)] - X[(3, d)]) / (X[(3, d)] - X[(2, d)]) for d in DIST[4]}
    n["E_inf"] = [X[(4, d)] + (X[(4, d)] - X[(3, d)]) * n["kappa"][str(d)] / (1 - n["kappa"][str(d)]) for d in DIST[4]]
    n["p_inf"] = float(-np.polyfit(np.log(DIST[4]), np.log(np.abs(n["E_inf"])), 1)[0])
    n["K_inf"] = 4 * n["E_inf"][2]
    n["box_residual"] = {"r%d d%g" % k: (X[k] - E[key(*k, R0)]) / abs(X[k]) for k in X}
    return n


def largest_gap(a, b):
    """the largest relative difference of two nested records over the keys of the first."""
    if isinstance(a, dict):
        return max(largest_gap(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return max(largest_gap(x, y) for x, y in zip(a, b))
    return abs(a - b) / max(abs(b), 1e-300)


def consistency(r):
    f, out = r["final"], []

    def check(what, ok, detail):
        out.append({"check": what, "holds": bool(ok), "detail": detail})

    ident = r["identity"]["identity"]
    lines = sorted("%s  %s" % (sha(r["k"] / "scripts_frozen" / n), n) for n in SCRIPTS)
    check("the identity formed again from the frozen files", hashlib.sha256("\n".join(lines).encode()).hexdigest() == ident, ident)
    check("the tracked scripts equal their frozen copies", all(sha(HERE / n) == sha(r["k"] / "scripts_frozen" / n) for n in SCRIPTS), "3 files")
    seen = {s["identity"] for s in r["states"].values()} | {t["identity"] for c in r["controls"].values() for t in c["tries"]}
    check("every state and every try of a control carries that identity", seen == {ident}, "%d states, %d controls" % (len(r["states"]), len(r["controls"])))
    cB = 8 * c_delta(0.3)
    A, B = interaction(r, "A34", 1.0, True), interaction(r, "B", cB, False)
    g = max(largest_gap(A, f["O19"]["arm_A"]), largest_gap(B, f["O19"]["arm_B"]))
    check("(H7) formed again from every record's energy", g < 1e-10, "largest relative difference %.1e" % g)
    gaps = []
    for E, n in ((A, f["C-34"]["reading"]["numbers"]), (B, f["arm_B"]["ladder_alone"]["numbers"])):
        m = ladder(E)
        gaps.append(max(abs(np.array(m["Delta"]) - n["Delta"]).max(), abs(m["ratio"] - n["ratio"]), abs(m["drift"] - n["drift"]),
                        abs(m["p_inf"] - n["p_inf"]), abs(m["K_inf"] / n["K_inf"] - 1), largest_gap(m["p_r"], n["p_r"]),
                        largest_gap(m["kappa"], n["kappa"])))
    check("(H8), (H9) and p_r formed again", max(gaps) < 1e-6, "largest difference %.1e in arm A, %.1e in arm B" % tuple(gaps))
    gated = {n: s for n, s in r["states"].items() if s["spec"]["arm"] == "B" and s["spec"]["gated"]}
    ok = all(s["status"] == "gate" and s["gradient_ratio"] <= 1e-6 and s["gate"]["energy_change"] < 1e-9 and s["evals"] <= s["cap"]
             and s["evals"] - s["gate"]["opened_at"] == 200 and s["trail"]["length"] == s["evals"]
             and s["trail"]["opening_ratio"] <= 1e-6 and s["cores_held"] for s in gated.values())
    check("every gated state meets the gate's clauses in its record and its trail", ok, "%d states" % len(gated))
    ok = all(s["status"] == "solved" and s["solve"]["residual"] <= 1e-12 for s in r["states"].values() if s["spec"]["arm"] == "A")
    check("every solve of arm A is at its residual", ok, "%d solves" % sum(s["spec"]["arm"] == "A" for s in r["states"].values()))
    n = f["arm_B"]["ladder_alone"]["numbers"]
    both = abs(n["ratio"]) >= 1 and any(abs(k) > 0.75 for k in n["kappa"].values())
    check("the reason final.json names for arm B's word lists every part of the clause that held", not both,
          "final.json names %s; the ratio of (H8), %.4f, is at least 1 as well" % (f["arm_B"]["why"], n["ratio"]))
    check("ALL_DONE and final.json give the same words", r["done"]["arm_B"] == f["arm_B"]["word"] and r["done"]["constant"] == f["O25"], f["arm_B"]["word"])
    return out


def c_delta(delta):
    from scipy.special import ellipe
    return float(((1 - delta) * ellipe(1 - delta ** 2)) ** 2)


# ================= the rule, clause by clause =================
def clauses(n, arm, word, refused, signs):
    """section 5's table as amended, in its order: each clause on the recorded numbers. A row after the word's is not
    reached; its clauses are arithmetic on the same numbers."""
    D = [abs(x) for x in n["Delta"]]
    big = max(n["box_residual"].items(), key=lambda q: abs(q[1]))
    pi, p4, q, b = n["p_inf"], n["p_4"], n["ratio"], n["drift"]
    c2 = {d: n["changes"][d] for d in n["kappa"]}
    kap = "; ".join("%sd0: kappa_d = %.4f, last two changes %.2e and %.2e of E_4" % ("" if d == "1.0" else d[0], n["kappa"][d], *c2[d]) for d in c2)
    slow = any(abs(n["kappa"][d]) > 0.75 and not max(map(abs, c2[d])) < 2e-4 for d in c2)
    rows = [
        ("NOT READ", "a control guarding it not met, or a state it needs missed the gate", "%d such" % len(refused), bool(refused)),
        ("SIGN CHANGES", "the interaction energy does not have one sign over all distances, rungs and boxes", "%d values, %d of them negative" % signs, 0 < signs[1] < signs[0])]
    if arm == "B":
        rows.append(("NOT DECIDED, BOX RESIDUAL ABOVE BAR", "the residual from R0 to 2R0 above 5e-4 in magnitude somewhere",
                     "largest %.2e, at %s" % (abs(big[1]), nice(big[0])), abs(big[1]) > 5e-4))
    rows += [
        ("NO LIMIT UNDER REFINEMENT", "both of the last two changes at least 1e-3", "%.3e, %.3e" % (D[1], D[2]), D[1] >= 1e-3 and D[2] >= 1e-3),
        ("NO LIMIT UNDER REFINEMENT", "each at least 0.9 of the one before", "%.4f, %.4f" % (D[1] / D[0], D[2] / D[1]), D[1] >= 0.9 * D[0] and D[2] >= 0.9 * D[1]),
        ("NOT DECIDED, DRIFT NOT SEPARATED", "the ratio of (H8) below 1 in magnitude", "%.4f" % q, abs(q) < 1),
        ("NOT DECIDED, DRIFT NOT SEPARATED", "the drift b at least 1e-3 in magnitude", "%.3e" % b, abs(b) >= 1e-3),
        (NC, "either: the ratio of (H8) at least 1 in magnitude", "%.4f" % q, abs(q) >= 1),
        (NC, "or: at some distance kappa_d above 0.75 in magnitude, unless both of its last two changes are below 2e-4 of E_4", kap, slow),
        ("EXPONENT 1", "p_inf within 0.01 of 1", "%.4f" % pi, abs(pi - 1) <= 0.01),
        ("EXPONENT 1", "p_4 within 0.1 of 1", "%.4f" % p4, abs(p4 - 1) <= 0.1),
        ("EXPONENT ABOVE 1", "p_inf - 1 and p_4 - 1 both at least 0.1", "%.4f, %.4f" % (pi - 1, p4 - 1), pi - 1 >= 0.1 and p4 - 1 >= 0.1),
        ("EXPONENT BELOW 1", "p_inf - 1 and p_4 - 1 both at most -0.1", "%.4f, %.4f" % (pi - 1, p4 - 1), pi - 1 <= -0.1 and p4 - 1 <= -0.1)]
    out, reached = [], True
    for i, (o, c, x, m) in enumerate(rows):
        if i and rows[i - 1][0] == word and o != word:
            reached = False
        out.append({"outcome": o, "clause": c, "read": x, "met": bool(m), "reached": reached})
    out.append({"outcome": "NOT DECIDED, BETWEEN BARS", "clause": "none of the above", "read": "the word is " + word, "met": False, "reached": False})
    return out


NC = "NOT DECIDED, NOT CONVERGING"


def nice(k):
    r_, d = k.split()[:2]
    return "rung %s, %sd0" % (r_[1:], "" if d == "d1" else d[1:])


def with_changes(E, n):
    """the last two changes of each distance's energy between the rungs, over |E_4|."""
    n = dict(n)
    n["changes"] = {}
    for d in DIST[4]:
        e = [E[key(g, d, R2)] for g in (2, 3, 4)]
        n["changes"][str(d)] = [(e[1] - e[0]) / abs(e[2]), (e[2] - e[1]) / abs(e[2])]
    return n


# ================= the plan's control rows =================
def plan_rows():
    """the controls' rows of the task page, copied: known answer, failing input, guards, already read."""
    rows = {}
    for line in PAGE.read_text().splitlines():
        m = re.match(r"\| (C-\d\d) \| ", line)
        cells = [c.strip() for c in re.split(r"(?<!\\) \| ", line.strip("| "))]
        if m and len(cells) == 6:
            rows[m.group(1)] = dict(zip(("control", "known_answer", "failing_input", "guards", "already_read"), cells[1:]))
    for n, text in AMENDED.items():
        rows[n]["amended"] = text
    rows["C-39"]["already_read"] += ". " + ALREADY_C39
    return rows


AMENDED = {  # where an amendment changes a row, in its words
    "C-37": "Amendment 2, B1: the known answer also asks the stopped state's gradient above 1e-6 of the start's and the read field's, computed again, at most 1e-6; the failing input is the first evaluation of the full descent that the weak gate accepts",
    "C-39": "Amendment 1, A4: both singles",
    "C-40": "Amendment 1, A5: its arm A half; in arm B the difference is printed",
    "C-41": "Amendment 2, B2: one try",
    "C-42": "Amendment 1, A3: a pair 4 spacings apart, after 2500 evaluations, with no gate asked",
    "C-38": "Amendment 1, A4: the restated and added sets, and two for the constant"}
ALREADY_C39 = "Amendment 1, A7: on an off-plan toy at the same 8 spacings 1.96e-2 off against a bar of 2.29e-2 at R = 20, and 1.97e-2 against 2.32e-2 at 40"
PLAN_LADDER = {  # Amendment 1, A7: K_r over -64 pi c(delta) of the unrelaxed fields at 2R0
    "(H11)": (1.0104, 1.0026, 1.0006, 1.0001), "arccos u": (1.130, 1.181, 1.229, 1.276)}
PLAN_TIME = {  # the plan-time numbers named in the plan and its amendments (probes Q28 to Q56)
    "C-31": "gradient 2.6e-10 on other toys", "C-32": "2.3e-6 at d0, by differences; the failing map 0.90", "C-33": "1.83e-3 at z = -d0/2",
    "C-34": "the start's ladder: K_inf 1.000096 of -8 pi (Q45); without T_out BETWEEN BARS", "C-35": "0.56085, 0.56069, 0.56005 at R0; 0.28044, 0.28042, 0.28034 at 2R0",
    "C-36": "none", "C-37": "none on this input; three other single cores (Amendment 2, B1)", "C-38": "every set read its word (Q37, Q53)",
    "C-39": "an off-plan toy at 8 spacings: 1.96e-2 and 1.97e-2 against bars 2.29e-2 and 2.32e-2", "C-40": "none",
    "C-41": "none", "C-42": "off-plan toys at 4 spacings: 0 carried, 1 in magnitude uncarried; energy near 0.12/h",
    "C-43": "2.7e-15; swapped 6e-2 at delta = 0.3", "C-44": "3e-16 and 5e-9 on two grids; arccos u 2.9e-2 and 0.9"}


def control_reads(r):
    """what each control read and what its failing input read, from its last try."""
    t = {n: c["tries"][-1] for n, c in r["controls"].items()}
    f, e = {n: x["failing_input"] for n, x in t.items()}, "%.1e"
    a = {
        "C-31": ("asymmetry %s, form %s, gradient %s; beside the record's stencil %s" % tuple(e % t["C-31"][k] for k in ("matrix_asymmetry", "matrix_against_H5", "gradient_against_differences", "record_stencil_relative")),
                 "gradient off by %.2f" % f["C-31"]["flipped adjoint"]),
        "C-32": ("largest %s on %d points" % (e % t["C-32"]["largest"], t["C-32"]["points"]), "median %.3f off" % f["C-32"]["angle-additive median"]),
        "C-33": ("largest %.2e on 8 grids" % max(q["largest"] for q in t["C-33"]["rows"]), "%.2f off" % f["C-33"]["axis nodes left free"]),
        "C-34": ("%s; K_inf %.6f of -8 pi; largest box residual %.1e" % (t["C-34"]["reading"]["word"], t["C-34"]["K_inf_over_reference"], t["C-34"]["largest_box_residual"]),
                 "%s; residual %.3f to %.3f" % (f["C-34"]["without the box term"], *f["C-34"]["residuals"])),
        "C-35": ("largest deviation %s" % (e % max(q["deviation"] for q in t["C-35"]["rows"])), "at least %.4f off" % f["C-35"]["lids left out"]),
        "C-36": ("energies within %s" % (e % t["C-36"]["relative_range"]), "%.2f off" % f["C-36"]["ten iterations"]),
        "C-37": ("stopped at 50: ratio %.2e, refused; the full descent: gate, kept field's ratio %.2e" % (t["C-37"]["stopped_gradient_ratio"], t["C-37"]["kept_gradient_ratio_recomputed"]),
                 "accepts at evaluation %d, ratio %.2e, where the gate had not opened" % (f["C-37"]["the weak gate accepts at"], f["C-37"]["gradient ratio there"])),
        "C-38": ("%d of %d sets; %s and %s" % (sum(q["ok"] for q in t["C-38"]["rows"]), len(t["C-38"]["rows"]), *t["C-38"]["constant"]),
                 "%s; without the box step %s on %d sets" % (f["C-38"]["first NO LIMIT clause on a converging ladder"], f["C-38"]["box step left out"][0], len(f["C-38"]["box step left out"]))),
        "C-39": ("%d of %d within their bars; closest to its bar %.2f of it" % (sum(q["ok"] for q in t["C-39"]["rows"]), len(t["C-39"]["rows"]), max(q["off"] / q["bar"] for q in t["C-39"]["rows"])),
                 "at 4d0 off by %s" % ", ".join("%.3f" % x for x in f["C-39"]["c_B = 1, off at 4d0"])),
        "C-40": ("arm A largest %s" % (e % max(q["relative"] for q in t["C-40"]["rows"])), "at least %s off" % (e % f["C-40"]["lattice shifted by h/2"])),
        "C-41": ("%d files, %d changed" % (t["C-41"]["files"], len(t["C-41"]["changed"])), "one digest changed: seen"),
        "C-42": ("%d of %d starts read their charges" % (sum(q["ok"] for q in t["C-42"]["rows"]), len(t["C-42"]["rows"])), "read on the unwound state"),
        "C-42_unwound": ("0 on both paths of both cores after %d evaluations; energy %.4f" % (t["C-42_unwound"]["evals"], t["C-42_unwound"]["E"]), "+1, +1 and -1, -1, the lift not carried"),
        "C-43": ("largest %s" % (e % max(q["largest"] for q in t["C-43"]["rows"])), "medians %s" % ", ".join("%.1e" % q["swapped_median"] for q in t["C-43"]["rows"])),
        "C-44": ("map %s, residual %s on %d outer sets" % (e % t["C-44"]["largest"]["map"], e % t["C-44"]["largest"]["stokes"], len(t["C-44"]["rows"])),
                 "map at least %.3f off, residual at least %.2f" % (f["C-44"]["arccos u, map"], f["C-44"]["arccos u, residual"]))}
    return a


# ================= the record in the task's own words: readings, reads of the code =================
CODE_READS = [
    ("first, by a second reader with tests of its own: the equations and gradients, the gate, the controls, the readouts", 0, 4, 10),
    ("first, by a third reader with tests of its own: the rule, the readings, the launcher, the page's rules", 0, 2, 8),
    ("Amendment 2's text against the plan and both reports, by the third reader", 0, 2, 6),
    ("again, by the second reader, after the fixes", 0, 1, 1),
    ("again, by the third reader, after the fixes", 0, 1, 4)]
FIXES = [
    ("C-37 could not fail on the gate it guards, and its failing input did not fail as § 9 wrote", "Amendment 2, B1; the control asks the stopped, the opening and the kept ratio against 1e-6 and scans the full descent with the weak gate"),
    ("a control was met though its failing input did not fail", "Amendment 2, B2; one function joins the known answer and the failing input for every control"),
    ("results of two script versions could mix unseen", "every record and every saved descent carries the frozen identity and the state's parameters; another is refused"),
    ("the controls formed in the pool counted no tries", "C-34, C-39, C-41 and the unwound state count theirs; between tries only the control's own function may differ from the frozen copy"),
    ("a control's fix could loosen its own bar", "every bar and known answer in one table outside the functions; a changed comparison inside a control is refused"),
    ("the check after § 11's one fix would have reproduced C-42's ungated toy", "it would reproduce the cheapest gated state of arm B's ladder and one state of arm A"),
    ("C-37 stayed met with a gate loosened to 2e-6 or 1e-5 on toys", "it asks the ratio at the opening evaluation as well"),
    ("C-31 compared (H5) with weights of its own source", "the edges are summed again from the node positions alone"),
    ("C-32 compared two formulas typed in the control", "it runs on the map the starts use, in 40 digits"),
    ("(H9)'s exception at a converged distance was not in the page", "Amendment 2, B3; both forms are printed, with a flag"),
    ("prints missing or suppressed: O22 for arm A, the two singles, the drift sentence, the spreads, partial O19 and O20", "printed"),
    ("C-41 did not guard arm A's word; two starts could run at once; a missing cap time meant no cap", "guarded; one lock; the start is refused"),
    ("a freeze that brings back earlier scripts could confuse the chain; saves of the standing identity could be set aside; a control's traceback left the run blocked", "freezes keyed by folder; only refused saves set aside; that control's fix clears it")]
DEVIATIONS = [
    ("reading", "§ 2: \"200 further evaluations changing the energy by less than 1e-9 of it\"", "the fall from the opening evaluation to the lowest energy of the window; if it is larger the gate waits for the next evaluation at or below 1e-6; the state read is the lowest of the window that is itself at or below 1e-6; the 200 count within the cap (B4 for the first part)", "every arm B energy, below 1e-9 of it"),
    ("reading", "§ 2: \"limited-memory quasi-Newton descent (20 pairs) from the seed\"", "the L-BFGS-B routine of scipy without bounds, stepped so that its workspace can be saved; where it ends by itself it starts again from its point with an empty memory. No state of the run needed it", "none"),
    ("form", "§ 2, the descent", "the energy is summed with a carry and the routine compares the energy less its start value: with a plain sum a single core on rung 4 stalled at round-off above the gate before the freeze", "whether the gate is reached on rung 4"),
    ("reading", "§ 9, C-34: \"within 1e-3 of −8π\"; A4: \"within 1e-3 of −64π c(δ)\"", "relative; C-35's 1e-9 is absolute", "C-34, O25"),
    ("reading", "§ 5, (H8): \"b = Δ_3 if Δ_2 = Δ_1\"", "equality within 1e-12; the ratio is then 0 if the third change is equal too, and otherwise infinite. Not used by either ladder", "none"),
    ("reading", "§ 9: \"no word from what it guards\"", "every control guards arm B's word, C-36 and C-40 through C-34", "none: every control was met"),
    ("reading", "A2: \"makes the word NOT DECIDED\"", "the second start overrides every word of the ladder but NOT READ; the ladder's own word is printed beside. It overrode nothing", "none"),
    ("reading", "§ 10, O21: \"two far windows, one near the equator and one near the axis\"", "from R/4 to R/2 of the core, |cos θ| at most 0.2 and sin θ at most 0.2, averaged by volume; in arm A the density times r⁴ without the 1/8, so that a unit charge reads 1", "O21"),
    ("reading", "A3: \"a pair 4 spacings apart, after 2500 evaluations, with no gate asked\"", "h = 1/7, uniform to 3, growth 1.10, R = 12", "C-42"),
    ("reading", "§ 9, C-41: \"the imported scripts of record and of their folders\"", "every file of the scripts folder but this task's own; the one script of record imported is the instrument of the stencil, from a copy, for a print beside C-31 with no bar", "C-41"),
    ("reading", "§ 11 as amended: \"longest first\"; the pool order of § 11", "the pool started in § 11's order; the projection took the larger end of the two orders", "none: nothing was cut"),
    ("reading", "§ 9: \"between tries only a defect of the control's own script may change\"", "no second try under the same function; a comparison inside the function may not change either. Not used", "none"),
    ("reading", "§ 11: \"a code fault\"", "an exception or a value that is not finite; a process ended by a signal is an interruption and resumes from its save. Neither occurred", "none"),
    ("form", "§ 5, the reason of a word", "final.json's reason for arm B's word names 1d0 only; the other part of the same clause, the ratio of (H8) at least 1, held as well (section 3). The word is the same", "none"),
    ("note", "§ 9, C-39: \"the box term with c_B = 1: about 4 percent off at 4d0\"", "3.9 percent at 2R0 and 7.8 percent at R0; at 1d0 on rung 2 the wrong term stays inside the bar in both boxes", "C-39's failing input fails on other rows"),
    ("note", "Amendment 2, B1 and B4", "C-37 is met with the gate's energy clause left out or its window shortened; both are tested on planted traces before the freeze only", "C-37"),
    ("form", "§ 11: \"the readers, the rule, the summary, the figures and C-41's second listing\"", "the summary, the figures and this page were written after the words by a script outside the frozen set, whose sha256 is printed; it took C-41's listing a third time", "none"),
    ("reading", "§ 9, the second start: \"the difference of the two interaction energies over the first's magnitude\"", "both interaction energies are formed with the main ladder's singles, since only pairs have a second start; the spread compares the pairs' energies", "the spreads; no word depends on it"),
    ("reading", "Amendment 2, B2: \"the same control is not met on its failing input\"", "a failing input made of several rows counts as failed when any of its rows misses the bar", "C-39, whose wrong coefficient stays inside the bar on two of twelve rows; C-35, C-40, C-43 and C-44, where every row misses")]


# ================= the summary =================
def rounded(x, n=12):
    if isinstance(x, dict):
        return {str(k): rounded(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return float("%.*g" % (n, x)) if math.isfinite(x) else None
    return x


def strip(x):
    """no wall time and no clock time."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ("seconds", "when", "hours_at_the_caps", "steps", "traceback")}
    return [strip(v) for v in x] if isinstance(x, list) else x


def start_of(s):
    p = s["spec"]
    if p["arm"] == "A":
        return "(H6)"
    return ("(H11)" if p["inside"] == "closed" else "arccos u") + (", psi drawn within 0.1, seed 7803" if p["draw"] else "")


def sizes(r):
    out = {}
    for s in r["states"].values():
        if s["spec"]["arm"] == "B":
            g = s["spec"]["group"] + (" rung %d" % s["spec"]["rung"] if s["spec"]["group"] == "B" else "")
            q = out.setdefault(g, {"states": 0, "planned": 0.0, "at_the_caps": 0.0, "used": 0.0})
            q["states"] += 1
            for k, v in (("planned", s["spec"]["planned"]), ("at_the_caps", s["cap"]), ("used", s["evals"])):
                q[k] += v * s["nodes"]
    return out


def summary(r):
    f = r["final"]
    A, B = f["O19"]["arm_A"], f["O19"]["arm_B"]
    nA, nB = (with_changes(E, n) for E, n in ((A, f["C-34"]["reading"]["numbers"]), (B, f["arm_B"]["ladder_alone"]["numbers"])))
    rows, reads = plan_rows(), control_reads(r)
    missed = [n for n, ok in f["controls_met"].items() if not ok]
    unread = {a: missed + [n for n, q in r["states"].items() if q["spec"]["group"] == g and not q["read"]] for a, g in (("A", "A34"), ("B", "B"))}

    def signs(E):
        return len(E), sum(x < 0 for x in E.values())

    controls = {}
    for n, c in r["controls"].items():
        last = {k: v for k, v in c["tries"][-1].items() if k not in ("reading", "prints", "interaction_energy", "identity")}
        controls[n] = dict(rows[n[:4]], tries=len(c["tries"]), met=c["met"], read=reads[n][0], failing_input_read=reads[n][1],
                           plan_time=PLAN_TIME[n[:4]], record=strip(last))
    controls["C-37"]["amendment_2"] = "known answer and failing input as Amendment 2, B1, reads"
    states = {}
    for n, s in r["states"].items():
        p = s["spec"]
        q = {"group": GROUPS[p["group"]], "arm": p["arm"], "rung": p["rung"], "h": p["h"], "d": p["d"], "box": p["R"], "kind": p["kind"],
             "delta": p["delta"] if p["arm"] == "B" else None, "start": start_of(s), "status": s["status"], "nodes": s["nodes"],
             "E": s["E"], "E_start": s["E_start"], "fall": s["fall"], "largest_change_u": s["largest_change_u"], "far": s.get("far")}
        if p["arm"] == "A":
            q.update(iterations=s["solve"]["iterations"], residual=s["solve"]["residual"])
        else:
            q.update(evaluations=s["evals"], planned=p["planned"], cap=s["cap"], gate=dict(s["gate"], opening_ratio=s["trail"].get("opening_ratio"),
                     kept_ratio=s["gradient_ratio"], window=s["evals"] - s["gate"]["opened_at"] if s["gate"]["opened_at"] else None),
                     gradient_start=s["gradient_start"], own_restarts=s["restarts"], core_reads=s["core_reads"], psi_range_deg=s["psi_range_deg"],
                     u_from_closed_beyond_8h=s.get("u_from_closed_beyond_8h"))
        states[n] = {k: v for k, v in q.items() if v is not None}
    ref = {"arm_A": -8 * math.pi, "arm_B": -64 * math.pi * c_delta(0.3), "c_delta": c_delta(0.3)}
    out = {
        "task": "M5.78, first part", "note": "a reader's summary, written after the words: every word copied from final.json, every number from the result files; no wall time or speed",
        "identity": r["identity"]["identity"], "scripts_sha256": {q.split("  ")[1]: q.split("  ")[0] for q in r["identity"]["files"]},
        "report_script_sha256": sha(HERE / "m5_78_report.py"),
        "words": {"arm_A": f["arm_A"], "arm_B": {k: f["arm_B"][k] for k in ("word", "why", "word_no_exception", "words_differ", "constant", "second_start")},
                  "arm_B_clause_parts_that_held": [c["clause"] for c in clauses(nB, "B", f["arm_B"]["word"], unread["B"], signs(B)) if c["outcome"] == NC and c["met"]]},
        "clauses": {"arm_A": clauses(nA, "A", f["arm_A"]["word"], unread["A"], signs(A)), "arm_B": clauses(nB, "B", f["arm_B"]["word"], unread["B"], signs(B))},
        "references": ref, "K_inf_over_reference": {"arm_A": nA["K_inf"] / ref["arm_A"], "arm_B": nB["K_inf"] / ref["arm_B"]},
        "O19": f["O19"], "O20": {"arm_A": nA, "arm_B": nB}, "O21": {k: v for k, v in f["O21"].items() if k != "far_coefficient"},
        "O23": f["O23"], "O24_like_pair_with_a_seam": f["O24_like_pair_with_a_seam"], "singles_difference_B": f["singles_difference_B"],
        "K_r_of_the_starts_over_reference": start_ladder(r), "plan_time_unrelaxed_ladder": PLAN_LADDER, "controls": controls, "C-39": strip(f["C-39"]),
        "second_start_gradient_at_the_start_over_the_main": second_gradients(r),
        "cuts": {"taken": f["cut"]["taken"], "cap_factor": f["cut"]["cap_factor"], "c39_rungs": f["cut"]["c39_rungs"], "node_evaluations": sizes(r),
                 "arm_A_node_products": sum(s["solve"]["node_products"] for s in r["states"].values() if s["spec"]["arm"] == "A")},
        "states": states, "listings_C-41": listings(r), "consistency": consistency(r),
        "code_reads": [dict(zip(("reading", "blocker", "major", "minor"), q)) for q in CODE_READS],
        "fixes_before_the_freeze": [dict(zip(("found", "fix"), q)) for q in FIXES],
        "deviations": [dict(zip(("id", "kind", "plan_sentence", "reading", "rests_on_it"), ("E-%d" % (i + 1),) + q)) for i, q in enumerate(DEVIATIONS)],
        "datasets_sha256": {p.name: sha(p) for p in sorted((r["k"] / "states").glob("*.npz"))}}
    return rounded(out)


def second_gradients(r):
    """the gradient's norm at the second start over the main start's, on the six pairs of rung 2."""
    return {"d%g R%g" % (d, R): r["states"][sid("S2", 2, "pair", d, R)]["gradient_start"] / r["states"][sid("B", 2, "pair", d, R)]["gradient_start"]
            for d in DIST[2] for R in (R0, R2)}


def start_ladder(r):
    """K_r of the unrelaxed starts over -64 pi c(delta), from the recorded start energies."""
    out, cB = {}, 8 * c_delta(0.3)
    for g in H:
        e = [r["states"][sid("B", g, k, 4.0, R2)]["E_start"] for k in ("pair", "s1", "s2")]
        out[g] = 4 * (e[0] - e[1] - e[2] + cB * r["final"]["O19"]["T_out"]["d4 R80"]) / (-64 * math.pi * c_delta(0.3))
    return out


# ================= the tables =================
def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
                     + ["| " + " | ".join(str(c) for c in q) + " |" for q in rows])


def dn(d):
    return "%sd0" % ("" if float(d) == 1 else "%g" % float(d))


SPOTS = [
    ("(H5), the lattice of section 2", "m5_78_energy.py", ("line_nodes", "Grid", "energy_A", "matrix_A")),
    ("arm A's solve", "m5_78_energy.py", ("solve_A",)),
    ("(H3): M, the generator, the commutator", "m5_78_energy.py", ("tensor6", "rot6", "comm")),
    ("(H3) on the lattice, its gradient", "m5_78_energy.py", ("_kernel_B", "energy_B")),
    ("(H3) and (H10) at a point", "m5_78_energy.py", ("density_H3", "density_H10")),
    ("(H6), the angle-additive map", "m5_78_energy.py", ("u_map", "u_angle_additive")),
    ("(H11), its inverse, c(δ)", "m5_78_energy.py", ("s_of", "s_inverse", "c_delta", "theta_closed")),
    ("the starts, the held nodes", "m5_78_energy.py", ("start_B", "start_A")),
    ("the core read of C-42", "m5_78_energy.py", ("core_flux",)),
    ("(H7), its box term, the inside integral of C-35", "m5_78_energy.py", ("e_int", "t_out", "cross_inside")),
    ("O21's density", "m5_78_energy.py", ("density_B", "density_A")),
    ("the descent and the gate", "m5_78_run.py", ("Descent", "run_state")),
    ("every bar and known answer", "m5_78_run.py", ("bar", "bar_C39")),
    ("(H8), (H9), O20", "m5_78_run.py", ("ladder_numbers",)),
    ("the rule, the constant, the second start", "m5_78_run.py", ("rule", "_decide", "constant_word", "word_B")),
    ("C-31 to C-33, C-35, C-36", "m5_78_run.py", ("control_C31", "control_C32", "control_C33", "control_C35", "control_C36")),
    ("C-37, C-38, C-40, C-42 to C-44", "m5_78_run.py", ("control_C37", "control_C38", "control_C40", "control_C42", "unwound_read", "control_C43", "control_C44")),
    ("C-34, C-39, C-41", "m5_78_run.py", ("read_C34", "read_C39", "read_C41")),
    ("when a control is met", "m5_78_run.py", ("settle", "add_try")),
    ("the states, the sizes of A9, the cut order", "m5_78_run.py", ("state_list", "projection", "cut_order")),
    ("the pool, the driver, the words", "m5_78_run.py", ("run_pool", "driver", "final")),
    ("the stencil of record", "m5_21_2b_a_instrument.py", ("d1", "branches")),
    ("this page's tables, the clauses, the checks, the figures", "m5_78_report.py", ("tables", "clauses", "consistency", "figures"))]


def code_map():
    lines = {n: {q.name: q.lineno for q in ast.parse((HERE / n).read_text()).body if isinstance(q, (ast.FunctionDef, ast.ClassDef))}
             for n in {s[1] for s in SPOTS}}
    return md(("Equation Or Rule", "Script", "Function (Line Anchor)"),
              [(w, "[`%s`](../scripts/%s)" % (n, n), ", ".join("[`%s`](../scripts/%s#L%d)" % (q, n, lines[n][q]) for q in fs)) for w, n, fs in SPOTS])


def tables(r, s):
    T, f = {}, r["final"]
    nA, nB, E = s["O20"]["arm_A"], s["O20"]["arm_B"], s["O19"]
    refA, refB = s["references"]["arm_A"], s["references"]["arm_B"]
    T["code_map"] = code_map()
    w = s["words"]
    T["words"] = md(("Item", "Word As Given", "What Gave It"), [
        ("arm B, the ladder and the second start", "**%s**" % w["arm_B"]["word"], "both parts of one clause: the ratio of (H8) is %.4f, at least 1; κ_d at 1d0 is %.4f, above 0.75, its last two changes %.2e and %.2e of E_4, not below 2e-4" % (nB["ratio"], nB["kappa"]["1.0"], *nB["changes"]["1.0"])),
        ("arm B by (H9) with no exception (B3)", w["arm_B"]["word_no_exception"], "the same word; the flag is not set" if not w["arm_B"]["words_differ"] else "THE FLAG IS SET"),
        ("arm B's constant (O25)", "none", w["arm_B"]["constant"]["why"]),
        ("arm B's second start", "within its bar", "largest spread %.1e against 1e-3; every second start passed the gate" % max(w["arm_B"]["second_start"]["spreads"].values())),
        ("arm A (C-34), a control with a known answer", w["arm_A"]["word"], "every clause of the word met; K_inf is %.6f of −8π" % w["arm_A"]["K_inf_over_reference"])])
    for arm in ("arm_B", "arm_A"):
        T["clauses_" + arm] = md(("Outcome, In Order", "Clause", "Numbers Read", "Met"),
                                 [(c["outcome"], c["clause"], c["read"], ("met" if c["met"] else "missed") + ("" if c["reached"] else " (not reached)")) for c in s["clauses"][arm]])
    for arm, n, ref in (("arm_B", nB, refB), ("arm_A", nA, refA)):
        for g in H:
            T["%s_r%d" % (arm, g)] = md(("Distance", "E_int At R0", "E_int At 2R0", "Box Residual", "E_int d At 2R0, Over The Constant"),
                [(dn(d), "%.6f" % E[arm][key(g, d, R0)], "%.6f" % E[arm][key(g, d, R2)], "%.2e" % n["box_residual"]["r%d d%g" % (g, d)],
                  "%.6f" % (E[arm][key(g, d, R2)] * d / ref)) for d in DIST[g]])
        T[arm + "_exponents"] = md(("Rung", "h", "p_r", "Local Exponents", "K_r", "K_r Over The Constant", "Change Of K To The Next Rung, Over K_4"),
            [(g, "d0/%d" % round(1 / H[g]), "%.6f" % n["p_r"][str(g)], ", ".join("%.6f" % x for x in n["p_local"][str(g)]), "%.6f" % n["K"][g - 1],
              "%.6f" % (n["K"][g - 1] / ref), "%.6e" % n["Delta"][g - 1] if g < 4 else "") for g in H])
        T[arm + "_orders"] = md(("Distance", "Change From Rung 2 To 3, Over E_4", "Change From Rung 3 To 4, Over E_4", "κ_d", "Order In h/d", "E_inf (H9)"),
            [(dn(d), "%.4e" % n["changes"][d][0], "%.4e" % n["changes"][d][1], "%.4f" % n["kappa"][d], "%.3f" % n["order"][d], "%.5f" % n["E_inf"][i])
             for i, d in enumerate(n["kappa"])])
    st = s["states"]
    T["starts"] = md(("Rung", "Start", "Plan Time, Unrelaxed (H11)", "Plan Time, Unrelaxed arccos u", "K_r Of The Start", "K_r Relaxed", "Fall Of A Pair's Energy", "Fall Of A Single's", "Largest Change Of u", "Largest u Off (H11) Beyond 8h, Singles", "E_int Of The Start Less The Relaxed, 1d0, 2d0, 4d0 At 2R0"),
        [(g, st[sid("B", g, "pair", 4.0, R2)]["start"], "%.4f" % PLAN_LADDER["(H11)"][g - 1], "%.3f" % PLAN_LADDER["arccos u"][g - 1], "%.4f" % s["K_r_of_the_starts_over_reference"][str(g)], "%.4f" % (nB["K"][g - 1] / refB),
          span([v["fall"] for v in pick(st, g, True)]), span([v["fall"] for v in pick(st, g, False)]),
          span([v["largest_change_u"] for v in pick(st, g, True) + pick(st, g, False)]), span([v["u_from_closed_beyond_8h"] for v in pick(st, g, False)]),
          ", ".join("%.3f" % s["O23"][key(g, d, R2)] for d in DIST[g])) for g in H])
    T["second"] = md(("Distance", "Box", "Spread", "Bar", "Evaluations, Main", "Evaluations, Second", "ψ At The Second End, Degrees"),
        [(dn(d), BOXN[R], "%.1e" % w["arm_B"]["second_start"]["spreads"]["d%g R%g" % (d, R)], "1e-3", st[sid("B", 2, "pair", d, R)]["evaluations"],
          st[sid("S2", 2, "pair", d, R)]["evaluations"], "%.2f to %.2f" % tuple(st[sid("S2", 2, "pair", d, R)]["psi_range_deg"])) for d in DIST[2] for R in (R0, R2)])
    T["singles"] = md(("Rung", "1d0, R0", "1d0, 2R0", "2d0, R0", "2d0, 2R0", "4d0, R0", "4d0, 2R0"),
        [[g] + ["%.2e" % s["singles_difference_B"][key(g, d, R)] if key(g, d, R) in s["singles_difference_B"] else "not in the ladder" for d in (1.0, 2.0, 4.0) for R in (R0, R2)] for g in H])
    rows = []
    for grp in ("B", "S2", "C39"):
        for g in (1, 2, 3, 4):
            for k, kn in (("pair", "pair"), ("s1", "lower single"), ("s2", "upper single")):
                for R in (R0, R2):
                    q = [st.get(sid(grp, g, k, d, R)) for d in (1.0, 2.0, 4.0)]
                    if any(q):
                        one = next(x for x in q if x)
                        rows.append((GROUPS[grp].replace("delta", "δ"), g, kn, BOXN[R], *[x["evaluations"] if x else "" for x in q], "%d" % one["planned"], one["cap"]))
    T["evaluations"] = md(("States", "Rung", "Kind", "Box", "Used, 1d0", "Used, 2d0", "Used, 4d0", "Planned", "Cap"), rows)
    gated = [v for v in st.values() if v["arm"] == "B" and v["status"] == "gate"]
    T["evaluations_max"] = "%d gated states; the largest share of a cap used %.2f, the largest over a planned count %.2f; %d states used more than planned" % (
        len(gated), max(v["evaluations"] / v["cap"] for v in gated), max(v["evaluations"] / v["planned"] for v in gated), sum(v["evaluations"] > v["planned"] for v in gated))
    T["gates"] = md(("Over The Gated States", "Smallest", "Largest"), [
        ("gradient ratio at the opening evaluation", *ends([v["gate"]["opening_ratio"] for v in gated])),
        ("gradient ratio of the state read", *ends([v["gate"]["kept_ratio"] for v in gated])),
        ("fall of the energy over the 200 evaluations, relative", *ends([v["gate"]["energy_change"] for v in gated]))])
    T["far"] = md(("Rung", "Near The Equator, R0", "Near The Axis, R0", "Near The Equator, 2R0", "Near The Axis, 2R0"),
        [[g] + [span([v["far"][z] for v in pick(st, g, False) if v["box"] == R], "%.4f") for R in (R0, R2) for z in ("equator", "axis")] for g in H])
    T["controls"] = md(("#", "Control", "Known Answer, Bar", "Tries", "Read", "The Input That Fails It", "What It Read", "Guards", "Already Read"),
        [(n.replace("_unwound", ", unwound"), c["control"], c["known_answer"] + (". " + c["amended"] if "amended" in c else ""), "%d, %s" % (c["tries"], "met" if c["met"] else "NOT MET"), c["read"], c["failing_input"],
          c["failing_input_read"], c["guards"], c["already_read"]) for n, c in sorted(s["controls"].items())])
    c = s["controls"]["C-37"]["record"]
    q = c["failing_input"]
    T["c37"] = md(("C-37 Under Amendment 2", "Read", "Asked"), [
        ("the single stopped at %d evaluations: its gradient over the start's" % c["stopped_at"], "%.3e" % c["stopped_gradient_ratio"], "above 1e-6"),
        ("the full descent", "%s, opened at %d, passed at %d of a cap of %d" % (c["full"], c["gate_opened_at"], c["evals"], c["cap"]), "the gate"),
        ("the ratio at the opening evaluation", "%.3e" % c["gradient_ratio_at_the_opening"], "at most 1e-6"),
        ("the ratio of the field that is read, computed again from it", "%.3e" % c["kept_gradient_ratio_recomputed"], "at most 1e-6"),
        ("the weak gate accepts at evaluation", q["the weak gate accepts at"], "before the gate opens"),
        ("the ratio there", "%.3e" % q["gradient ratio there"], "above 1e-6"),
        ("the energy there less the gated, relative", "%.2e" % q["energy there less the gated, relative"], "printed")])
    T["c39"] = md(("Rung", "Distance", "Box", "Off 8 Times C-34's", "Bar", "Off With c_B = 1"),
        [(q["rung"], dn(q["d"]), BOXN[q["R"]], "%.2e" % q["off"], "%.2e" % q["bar"], "%.2e" % q["wrong_box_term_off"]) for q in s["C-39"]["rows"]])
    T["sizes"] = md(("Part", "States", "Planned", "At The Caps", "Used"),
        [(k.replace("B rung", "arm B, rung").replace("S2", "the second start").replace("C39", "C-39").replace("C42", "C-42, unwound"), v["states"], "%.1e" % v["planned"], "%.1e" % v["at_the_caps"], "%.1e" % v["used"]) for k, v in sorted(s["cuts"]["node_evaluations"].items())])
    T["checks"] = md(("Check", "Holds", "Detail"), [(q["check"], "yes" if q["holds"] else "**no**", q["detail"]) for q in s["consistency"]])
    q = s["listings_C-41"]
    T["listings"] = md(("Listing", "Files", "sha256"), [(n, a, "`%s`" % b) for n, a, b in zip(("first, before the first import", "second, in the final process, after the pool", "third, by the report script"), q["files"], q["sha256"])])
    T["code_reads"] = md(("Reading", "Blocker", "Major", "Minor"), [tuple(q.values()) for q in s["code_reads"]])
    T["fixes"] = md(("#", "Found", "Fix"), [(i + 1, q["found"], q["fix"]) for i, q in enumerate(s["fixes_before_the_freeze"])])
    T["deviations"] = md(("#", "Kind", "The Plan's Sentence", "The Reading Taken, Or What Was Done", "What Rests On It"),
                         [tuple(x.replace("|cos", "\\|cos").replace("θ|", "θ\\|") for x in q.values()) for q in s["deviations"]])
    T["scripts"] = md(("Script", "sha256"), [("`%s`" % n, "`%s`" % h) for n, h in list(s["scripts_sha256"].items()) + [("m5_78_report.py", s["report_script_sha256"])]])
    return T


def pick(st, g, pair):
    return [v for n, v in st.items() if n.startswith("B_r%d_" % g) and (v["kind"] == "pair") == pair]


def ends(v):
    return "%.4e" % min(v), "%.4e" % max(v)


def span(v, form="%.3f"):
    a, b = form % min(v), form % max(v)
    return a if a == b else a + " to " + b


# ================= the figures =================
INK, SOFT = "#191919", "#666666"
RUNG = {1: "#84b9f3", 2: "#338ced", 3: "#1b64be", 4: "#0e3d7e"}       # one hue, light to dark: the spacing halves


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": SOFT, "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def figures(r, s, folder):
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for ax, arm, name in zip(axes, ("arm_A", "arm_B"), ("arm A, the curvature energy", "arm B, the functional of record at δ = 0.3")):
        ref, E = s["references"][arm], s["O19"][arm]
        ax.axhline(ref, color=INK, lw=1, ls=(0, (4, 3)), label="the continuum constant")
        for g in H:
            for R in (R2, R0):
                y = [E[key(g, d, R)] * d for d in DIST[g]]
                if R == R2:
                    ax.plot(DIST[g], y, color=RUNG[g], lw=1.8, marker="o", ms=5, label="rung %d, h = d0/%d, box 2R0" % (g, round(1 / H[g])))
                else:
                    ax.plot(DIST[g], y, color=RUNG[g], lw=0, marker="o", ms=10, mfc="none", mew=1.1, label="box R0, the same rung" if g == 4 else None)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4], ["1", "2", "4"])
        ax.set_xlim(0.88, 4.55)
        ax.set_xlabel("distance d, in d0")
        ax.set_ylabel("interaction energy times d, box term included")
        ax.set_title(name, fontsize=9.5, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    h, lab = axes[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(Path(folder) / "m5_78_exponent.png", dpi=170)
    plt.close(fig)

    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("one hue", ["#f4f8fe", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    div = LinearSegmentedColormap.from_list("two hues", ["#1b64be", "#84b9f3", "#ececec", "#f6a57c", "#c4480c"])
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 8.2), sharex=True, sharey=True)
    names = (sid("B", 4, "pair", 1.0, R2), sid("B", 4, "s1", 1.0, R2))
    diffs = []
    for name in names:
        rho, z = nodes(r["states"][name]["spec"])
        with np.load(r["k"] / "states" / (name + ".npz"), allow_pickle=False) as f:
            T, P = f["T"], f["P"]
        diffs.append((name, rho, z, T, P, np.degrees(T - start_theta(r["states"][name]["spec"], rho, z))))
    big = max(np.max(abs(q[5][:, abs(q[2]) <= 1.25][q[1] <= 1.5])) for q in diffs)
    for row, (name, rho, z, T, P, D) in zip(axes, diffs):
        i, j = rho <= 1.55, abs(z) <= 1.3
        for ax, F, cm, lim, lab in ((row[0], np.degrees(T), seq, (0, 180), "axis angle Θ, degrees"),
                                    (row[1], D, div, (-big, big), "Θ less its start, degrees"),
                                    (row[2], np.degrees(P) - 90, div, (-1, 1), "twist ψ less 90, degrees")):
            m = ax.pcolormesh(rho[i], z[j], F[np.ix_(i, j)].T, cmap=cm, vmin=lim[0], vmax=lim[1], shading="nearest", rasterized=True)
            fig.colorbar(m, ax=ax, fraction=0.05, pad=0.03).set_label(lab)
            ax.set_xlim(0, 1.5)
            ax.set_ylim(-1.25, 1.25)
            ax.set_aspect("equal")
            for zc in ((-0.5, 0.5) if "pair" in name else (-0.5,)):
                ax.plot([0], [zc], marker="o", ms=6, mfc="none", mec=INK, mew=1.2, clip_on=False, zorder=5)
        row[0].set_ylabel("%s\nz, in d0" % ("a pair 1d0 apart" if "pair" in name else "the lower core alone"))
    for ax in axes[1]:
        ax.set_xlabel("ρ, in d0")
    fig.tight_layout()
    fig.savefig(Path(folder) / "m5_78_fields.png", dpi=170)
    plt.close(fig)
    return {"fields_shown": names, "largest_difference_shown_degrees": big, "largest_twist_off_90_degrees": max(float(np.max(abs(np.degrees(q[4]) - 90))) for q in diffs)}


def nodes(p):
    """section 2's lattice from its words: uniform to 6, then each spacing 1.04 times the last, the last node on the box."""
    x, step = [i * p["h"] for i in range(round(p["uniform"] / p["h"]) + 1)], p["h"]
    while x[-1] < p["R"]:
        step *= p["growth"]
        x.append(x[-1] + step if p["R"] - x[-1] - step > 0.5 * step else p["R"])
    x = np.array(x)
    return x, np.concatenate([-x[::-1], x[1:]])


def start_theta(p, rho, z):
    """(H11) on the grid of a rung 4 state, by interpolation in a fine table of s."""
    a, b = np.meshgrid(rho, z, indexing="ij")

    def cos(zc):
        q = np.hypot(a, b - zc)
        return np.where(q > 0, (b - zc) / np.where(q > 0, q, 1), 0)

    u = 1 - cos(-p["d"] / 2) + cos(p["d"] / 2) if p["kind"] == "pair" else -cos(-p["d"] / 2)
    t = np.linspace(0, np.pi, 200001)
    w = np.sqrt(np.sin(t) ** 2 + (p["delta"] * np.cos(t)) ** 2)
    c = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2)])
    T = np.interp((1 - np.clip(u, -1, 1)) / 2, c / c[-1], t)
    T[0] = np.where(abs(u[0]) < 0.5, np.pi / 2, np.where(u[0] > 0, 0, np.pi))
    return T


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kdir", type=Path, default=KDEF)
    a.add_argument("--summary", type=Path)
    a.add_argument("--figures", type=Path)
    a.add_argument("--tables", type=Path)
    o = a.parse_args()
    os.environ["MPLCONFIGDIR"] = str(o.kdir / "cache" / "mpl")
    r = read_all(o.kdir)
    s = summary(r)
    if o.figures:
        print(figures(r, s, o.figures))
    if o.tables:
        o.tables.write_text("".join("<!-- %s -->\n%s\n\n" % q for q in tables(r, s).items()))
    if o.summary:
        o.summary.write_text(json.dumps(s, separators=(",", ":"), ensure_ascii=False) + "\n")
        print(o.summary.name, o.summary.stat().st_size, "bytes")
    for q in s["consistency"]:
        print("holds  " if q["holds"] else "DIFFERS", q["check"], "|", q["detail"])
    print("C-41's three listings identical:", s["listings_C-41"]["identical"], s["listings_C-41"]["files"])


if __name__ == "__main__":
    main()
