"""M5.71.1, the reader (written after the words): reads the result files of the read of record named by the run's
RECORD.json and writes the summary JSON, the four plots and the tables of the findings page. It decides no word and
changes no result file; every word it carries is the words file's.

EQUATIONS FIRST
---------------
    No equation of its own. It prints the run's numbers: per scored number of the plan's sections 2 to 6 the
    review's value, the bar, the deciding and the second path's values, their difference, the word and what it
    rests on; the controls with their parts, tries, numbers beside the plan-time numbers and their failing inputs;
    the printed numbers of sections 2 to 6; the points flagged noise_floor by the guard of read 2. Derived prints:
    the barrier's difference from the review in units of its bar is the words file's bar_units; W / W_c along the
    clock branch is J / (2 d^2) / sqrt(V_dd / 2) with path 1's d; the plots' F4 axis is sign(F4) |F4|^(1/4), the
    review's Fig. 5 b scale.

EQUATION-TO-CODE MAP
--------------------
    the read of record, the files            load_record
    the summary                              build_summary (controls_table, scored_table, printed_*)
    computed after the words                 after_reading_a, after_literal_residual
    the other readings, from the files       other_readings
    the four plots                           plot_clock_law, plot_branches, plot_spectral_counts, plot_shape
    the page's tables                        tables_md, code_map

MODES
-----
    python3 -I -B m5_71_1_report.py --summary ../data/m5_71_1_summary.json --plots ../plots --tables OUT.md
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
KDIR = HERE.parent / "checkpoints" / "m5_71_1" / "run"
sys.dont_write_bytecode = True
os.environ["MPLCONFIGDIR"] = str(KDIR / "cache" / "mpl")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # categorical, fixed order
INK, INK2 = "#191919", "#666666"
SCRIPTS = ("m5_71_1_ldg.py", "m5_71_1_spectral.py", "m5_71_1_maier_saupe.py", "m5_71_1_controls.py",
           "m5_71_1_run.py")

# the plan's guards (section 9, the Guards column, as the run read them) and its plan-time numbers (sections 9, 12)
GUARDS = {"C-1": "items 1, 2", "C-2": "items 1, 2", "C-3": "item 1", "C-4": "item 2",
          "C-5": "item 2, reading (b)'s prints", "C-6": "item 3", "C-7": "item 4", "C-8": "item 4's printing",
          "C-9": "4a (ii)", "C-10": "item 4", "C-11": "item 5", "C-12": "(a) to (c): 5b; (d): path A's prints of 5b",
          "C-13": "every word", "C-14": "item 2"}
PLAN_TIME = {
    "C-1": "I = d^2, J = 2 d^2 W (derived); the second axis: I = ((3S + d)/2)^2 (derived)",
    "C-2": "path 2 within 1.2e-20 in d and 2.5e-20 in S - 1 (P10); a minimizer returning its start misses by 4.7e-2 "
           "or more (P6); toy B: slope 1/3 (P1)",
    "C-3": "path 2 with its energy in double: 6.1e-4 in d (P6, a two-variable simplex); the simplex on the "
           "double-cast energy: 1.9e-2 in S - 1 (P10)",
    "C-4": "the seven closed-form points (derived)",
    "C-5": "unpolished top within 7.5e-4 in energy (P8); the straight segment tops at 2.92 (P2)",
    "C-6": "7/460 (P1)",
    "C-7": "the bound's ends 1/4 and 7/12 (derived); p5 makes F quartic (V4)",
    "C-8": "a sextic plant: Hessian values 0.34, 1.00, 2.65, 12 of 12 nearby starts return (P7); the grouping bar "
           "1e-3 merges a split of 1e-4 (derived)",
    "C-9": "(x, y, z) recovered to round-off (P3)",
    "C-10": "exact equality (derived)",
    "C-11": "(a) within 6e-14 (P4); (b) within 1e-13 (P4); (d) 2/15, the P2 coupling 1/5 (V5)",
    "C-12": "(a) path B 0.0688626, path A gaps 1.2e-4, 1.7e-6, 2.9e-7, 4.0e-5 at 0.003, 0.01, 0.03, 0.1 (P5)",
    "C-13": "each record reads its word (derived)",
    "C-14": "top error 1.0e-15, value error 6e-16, clock within 4e-11, J_* 0.226316; the bracket minimizer 0.146 "
            "(P11)",
}
SECOND_CONSTRUCTION = {"5b.F4_0.0": -45.34, "5b.F4_0.2": -0.188, "5b.F4_smallest": 0.053, "5b.F4_largest": 0.075,
                       "5b.lambda_star": 0.2285}
REVIEW_B = {1e-6: 0.177, 0.1: 0.12, 0.3: 0.043}
SEEDS = {"71101": "the 1,500 random quartics (section 5)", "71102": "the 400 random quartics (section 5)",
         "71103": "the counter's starts (section 5)", "71106": "the places and spectra of C-8's plants (section 5)",
         "71105": "C-9's 1e6 quartics (section 5)",
         "71110": "the three random (A, B, C) of the second chart (fixed by the code)",
         "71121": "4a (i) instances (fixed by the code)", "71122": "4a (ii), (iii) instances (fixed by the code)",
         "71123": "4a (iv) instances (fixed by the code)", "71124": "C-10's instances (fixed by the code)",
         "71125": "C-7's 1e5 vectors (fixed by the code)", "71126": "C-9's 100 constructed quartics (fixed by the code)",
         "71127": "the starts of C-8's failing input (fixed by the code)"}


def sha(p):
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


def load_record():
    rec = json.loads((KDIR / "RECORD.json").read_text())
    n = rec["record"]
    items = KDIR / f"read_{n}" / "items"
    R = {f.stem: json.loads(f.read_text()) for f in items.glob("*.json")}
    return rec, n, R


def g(x, n=6):
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    if isinstance(x, float):
        if x == 0:
            return "0"
        a = abs(x)
        if a < 1e-3 or a >= 1e5:
            return f"{x:.{max(n - 4, 1)}e}"
        return f"{x:.{n}g}"
    return str(x)


def bar_text(b):
    k = b["kind"]
    if k == "le":
        return f"at most {g(b['hi'])}"
    if k == "within":
        return f"within {g(b['tol'])} of {g(b['ref'])}"
    if k == "interval":
        return f"[{g(b['lo'])}, {g(b['hi'])}{')' if b.get('hi_open') else ']'}"
    if k == "exact_value":
        return f"exactly {b['value']}"
    if k == "exact_bool":
        return "the identity, exactly"
    if k == "exact_rule":
        return "the symbolic route and 1,000 rational instances"
    return "the statement on every value"


# ============================================================================ the summary
def controls_table(R, words):
    out = []
    tries = json.loads((KDIR / "control_tries.json").read_text())
    for cid in ["C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-7", "C-8", "C-9", "C-10", "C-11", "C-12", "C-13",
                "C-14"]:
        r = R[f"control_{cid}"]
        keep = {k: v for k, v in r.items() if k not in ("identity", "read", "status", "id", "failing_input", "met",
                                                         "tries_not_met", "runs", "toy", "string", "rows",
                                                         "plants", "points", "closed", "compare")}
        parts = [dict(part="before the items", met=bool(r["met"]))]
        parts += [dict(part=p["part"], met=p["met"], item=p["item"]) for p in words["control_parts"].get(cid, [])]
        if cid == "C-12":
            parts += [dict(part=p["part"], met=p["met"], item=p["item"])
                      for p in words["control_parts"].get("C-12d", [])]
        t = tries[cid]
        out.append(dict(id=cid, met=bool(words["controls"][cid]), tries_not_met=t["tries_not_met"],
                        runs=t["runs"], history=t["history"], parts=parts, guards=GUARDS[cid],
                        plan_time=PLAN_TIME[cid], failing_input=r.get("failing_input"), numbers=keep,
                        detail={k: r[k] for k in ("toy", "plants", "string", "compare") if k in r}))
    return out


def scored_table(R, words):
    recs = {}
    for k in range(1, 6):
        for n in R[f"item_{k}"]["result"]["numbers"]:
            recs[n["id"]] = n
    out = []
    for w in words["words"]:
        n = recs[w["id"]]
        row = dict(id=w["id"], item=w["item"], what=n.get("what"), review=n.get("review"), bar=n["bar"],
                   bar_text=bar_text(n["bar"]), word=w["word"], rests_on=w["reason"], guards=n["guards"],
                   agree_rule=n.get("agree_rule"))
        for f in ("deciding", "second", "deciding_equal", "second_err", "second_tol", "second_ok", "deciding_ok",
                  "sym_ok", "inst_all_agree", "inst_counterexample", "both_paths", "single_path", "no_end"):
            if f in n:
                row[f] = n[f]
        if "difference" in w:
            row["difference"] = w["difference"]
        if "bar_units" in w:
            row["bar_units"] = w["bar_units"]
        if w["id"] in SECOND_CONSTRUCTION:
            sc = SECOND_CONSTRUCTION[w["id"]]
            row["review_second_construction"] = sc
            if isinstance(n.get("deciding"), float):
                row["minus_second_construction"] = n["deciding"] - sc
        out.append(row)
    return out


def thin(xs, k):
    return xs[::k] if len(xs) > 2 * k else xs


def printed_item1(r):
    rows = [dict(e10=x["e10"], J=float(x["J"]), dev_d1=x["p1"]["dev_d"], dev_d2=x["p2"]["dev_d"],
                 dev_W1=x["p1"]["dev_W"], dev_W2=x["p2"]["dev_W"], s1=x["p1"]["abs_s"], s2=x["p2"]["abs_s"],
                 clock_is_lowest=x["p2"]["clock_is_lowest"], c3=x["c3"]) for x in r["rows"]]
    return dict(vacuum=r["vacuum"], Vdd_symbolic=r["Vdd_symbolic"], Vdd_difference=r["Vdd_difference"],
                chart2=r["chart2"], law=r["law"], c3=r["c3"], rows=rows)


def printed_item2(r, Oc):
    pts = [dict(J=p["J"], E_clock1=float(p["clock1"]["E"]), E_rotor1=float(p["rotor1"]["E"]),
                E_clock2=p["clock2"]["E"], E_rotor2=p["rotor2"]["E"], d_clock1=float(p["clock1"]["d"]),
                rotor_over_J2_9=p["rotor_over_J2_9"], W_over_Wc=p["W_path1"] / Oc, below1=p["below1"],
                below2=p["below2"], noise_floor_clock=p["clock2"]["noise_floor"],
                noise_floor_rotor=p["rotor2"]["noise_floor"]) for p in r["points"]]
    cont = [dict(J=c[0], d=c[1], S=c[2], W_over_Wc=c[0] / (2 * c[1] ** 2) / Oc) for c in r["cont_path1"]]
    prof = []
    for p in r["profiles"]:
        q = dict(J=p["J"], B1=p["B1"], B2=p["B2"], top1=p["top1"], top2=p["top2"], past_J_star=p["past_J_star"])
        if not p["past_J_star"]:
            q.update(d_clock1=p["d_clock1"], d_rot1=p["d_rot1"], d_clock2=p["d_clock2"], d_rot2=p["d_rot2"],
                     reading_a=p.get("reading_a"))
            if p.get("curve1"):
                c = p["curve1"]
                q["curve1"] = dict(d=thin(c["d"], 2), P=thin(c["P"], 2), S=thin(c["S"], 2))
        prof.append(q)
    rb = [dict(J=b["J"], barrier_b=b["barrier_b"], saddle_b=b["saddle_b"], n_points=b["n_points"],
               points=b["points"], string=b.get("string")) for b in r["reading_b"]]
    return dict(J_star_1=r["J_star_1"], J_star_2=r["J_star_2"], cap=r["cap"], reading_a_J_star=r["reading_a_J_star"],
                reading_b_J_star=r["reading_b_J_star"], stationary_J0=r["stationary_J0"], points=pts,
                clock_branch=cont, profiles=prof, reading_b=rb,
                V_rot=dict(symbolic=r["V_rot_minus_V_vac_symbolic"], trace=r["V_rot_minus_V_vac_trace"]),
                control_parts=r["control_parts"])


def printed_item5(r):
    p = dict(r["params"])
    grids = {}
    for n, gr in r["grids"].items():
        grids[n] = {k: gr[k] for k in ("lambda_c", "F4", "lambda_star", "sign_changes", "sign_positive_between",
                                       "anchor", "lambda_c_t5b")}
    grids["56"]["curve"] = r["grids"]["56"]["curve"]
    return dict(params=p, grids=grids, second_5a=r["second_5a"], anchor_red=r["anchor_red"],
                anchor_diff=r["anchor_diff"], pathA=r["pathA"], pathA_beside_lambda_star=r["pathA_beside_lambda_star"],
                c12c=r["c12c"], c12d=r["c12d"], c11c=r["c11c"], prints=r["prints"],
                second_construction=SECOND_CONSTRUCTION)


DEVIATIONS = [
    ("section 2, 'accepted only when its residual is below 1e-40 J'",
     "the residual is the gradient in (S, ln u): the plain dE/du has O(1) terms whose 50-digit round-off passes "
     "1e-40 J at J = 1e-12"),
    ("section 2, 'the scan's lowest interior local minimum of smallest d'",
     "the interior local minimum of smallest d; whether it is also the lowest is recorded per J"),
    ("section 9 C-2, toy B (no mass term)", "path 1 starts at u = J^(2/3) there and runs in u alone"),
    ("section 9 C-2, toy A's constants", "(k, K, g, c) = (0.6, 2.3, 0.4, 0.05) from probe P1, consistent with 7/460"),
    ("sections 5, 9: the seeds", "the seeds the plan does not fix were fixed in the code before any run (71110, "
                                 "71121 to 71127)"),
    ("section 3, path 2 'from 41 starts'", "41 windows of one spacing about the starts, bounded Brent in each"),
    ("section 3, the smooth top 'to 1e-12'", "Brent's method from the grid's three nodes with tol 1e-12; a smooth "
                                             "top's position is limited by flatness in double"),
    ("section 3, path 2 written separately", "path 2 finds its own clock, rotor, grid and brackets with its own "
                                             "evaluation (folded after the code audit)"),
    ("section 3, J_* has one method", "its second path is the same continuation on path 2's evaluation, compared at "
                                      "C-14's J_* bar 1e-5"),
    ("section 3, 'about 60 values of J'", "one per decade 1e-12 to 1e-3, 0.1, 0.3 and 30 logarithmic values between "
                                          "1e-3 and J_* (42 profiles)"),
    ("section 3, the energies at J = 1e-3", "path 1 at 50 digits, path 2 in double; their agreement at 1e-10 (C-14's "
                                            "bar on energies, a reading)"),
    ("section 9, C-4 and C-5 guard 'item 2, reading (b)'", "C-4 guards all of item 2; C-5 only reading (b)'s prints"),
    ("section 9, C-4's failing input", "a flipped Hessian keeps a 2-D saddle at index 1; the minima read index 2 "
                                       "on the curved well"),
    ("section 4, 'the windows agree within 1e-8'", "every window within 1e-8 of path 1 and of each other"),
    ("section 5, a plant 'found'", "a start within 1e-5 of the spread of the planted spectrum with its pattern"),
    ("section 6, the nematic root 'continued from lam = 0'", "the largest positive root of s = (3/2)<T_zz>"),
    ("section 9, C-12 (d)", "2 percent relative for rods, the larger of 1e-3 relative and 1e-4 absolute elsewhere"),
    ("section 6, 5a's and the anchor's second path", "the averages within C-11 (b)'s 1e-11, each path's own value "
                                                     "inside the bar, and the two own values within a tenth of the "
                                                     "bar (a choice of the code beyond the plan's words, stricter)"),
    ("section 6, lam_* and the sign row", "read on path B; their second path is C-12 (d) at the six scored lam"),
    ("section 9, in-item parts of controls", "C-3, C-11 (c), C-12 (c), (d) and C-14 on (E1) read inside the items, "
                                             "folded into the control's flag; a part that compared nothing is not met"),
    ("section 8, one path inside and one outside", "no word"),
    ("section 9 C-2, the law test", "one law function for item 1 and C-2, its verdict through the fitted slope "
                                    "(tolerance 0.01, a choice of the code); added check, not of the plan: toy A at "
                                    "J = 0.5, 1, 2 reads the bar exceeded"),
    ("section 3, the continuation's end", "a cap at J = 5 (a choice of the code); a clock that does not end below it "
                                          "is recorded as no end"),
    ("sections 9, 10, the tries", "only a try that ended not met counts toward the three"),
    ("section 10, the code fault of read 1", "the guard of read 2 on path 2's points of item 2 (section 10 of this "
                                             "page)"),
    ("before the freeze", "C-7's reduction once at its own input and C-11 (d) once at rods on a 24^3 grid, in a "
                          "first selftest; neither is a scored number"),
]


def build_summary(rec, n, R, words, report_sha):
    i1, i2, i3, i4, i5 = (R[f"item_{k}"]["result"] for k in range(1, 6))
    Oc = math.sqrt(0.75 / 2)
    freezes = []
    for d in sorted(KDIR.glob("scripts_frozen*")):
        ident = (d / "IDENTITY.txt").read_text().strip()
        man = dict(reversed(ln.split("  ")) for ln in (d / "MANIFEST.txt").read_text().splitlines() if ln.strip())
        freezes.append(dict(identity=ident, scripts=man))
    fault = (KDIR / "read_1" / "CODE_FAULT").read_text().strip().splitlines()
    nf = i2["noise_floor"]
    summary = dict(
        task="M5.71.1",
        review=dict(title="Superfluid liquid crystals", version="1.0", md5_pin="18ac346ed40adb0ee92d383c52d9a620",
                    md5_read=json.loads((KDIR / "summary_run.json").read_text())["review_md5"]),
        freezes=freezes, record_identity=R["item_1"]["identity"],
        reads=dict(record=n, faulted_reads=rec["faulted_reads"],
                   compared=[dict(first=c["first"], second=c["second"], values_compared=c["compared"],
                                  differences=c["differences"] or "none") for c in rec["comparisons"]]),
        code_fault=dict(read=1, item=2, message=fault[-1].strip(),
                        guard="only when the 100 Newton steps fail, and only for path 2's clock and rotor points "
                              "of item 2: the iterate is accepted when its last 10 steps are all below 1e-9 d and "
                              "f'' > 0, flagged noise_floor with its last step and residual; otherwise the "
                              "exception as before (ldg newton_point, accept_noise_floor)"),
        noise_floor=nf,
        controls=controls_table(R, words),
        scored=scored_table(R, words),
        items=words["items"],
        printed=dict(item1=printed_item1(i1), item2=printed_item2(i2, Oc),
                     item3={k: v for k, v in i3.items() if k != "numbers"},
                     item4=dict({k: v for k, v in i4.items() if k != "numbers"},
                                counts_1500=R["control_C-8"]["counts_1500"], counts_400=R["control_C-8"]["counts_400"],
                                plants=R["control_C-8"]["plants"]),
                     item5=printed_item5(i5)),
        other_readings=other_readings(i2, i5),
        computed_after_the_words=dict(reading_a=after_reading_a(i2), item1_literal_residual=after_literal_residual()),
        prints_void=words["prints"], seeds=SEEDS,
        deviations=[dict(plan=a, reading=b) for a, b in DEVIATIONS],
        report_script_sha256=report_sha)
    return summary


# ============================================================================ computed after the words
def after_reading_a(i2):
    """COMPUTED AFTER THE WORDS, not part of the frozen run: reading (a) of item 2 as (E4) defines it, with the
    frozen definitions (ldg's Tools1 with the bound S >= d/3, the same grid step 1e-4 from each profile's clock
    point to 3/2, the end 3/2 included): the maximum over the closed interval, and the highest interior local
    maximum of the grid where one exists, refined by the frozen top_refine"""
    sys.path.insert(0, str(HERE))
    import m5_71_1_ldg as LDG
    E0 = LDG.poly_Sd(LDG.sym_V_chart(*LDG.TEXTBOOK))
    t1 = LDG.Tools1(E0)
    out = []
    for p in i2["profiles"]:
        if p["past_J_star"]:
            continue
        J, dc = p["J"], p["d_clock1"]
        n = int(math.floor((1.5 - dc) / LDG.STEP_D)) + 1
        d = dc + LDG.STEP_D * np.arange(n)
        if d[-1] < 1.5:
            d = np.r_[d, 1.5]
        P, Sx = t1.profile(d, J, bound=True)
        k = int(np.argmax(P))
        row = dict(J=J, d_clock=dc, max_closed=float(P[k] - P[0]), at=float(d[k]),
                   at_end=bool(k == len(d) - 1))
        inner = [i for i in range(1, len(d) - 1) if P[i] >= P[i - 1] and P[i] >= P[i + 1] and P[i] > P[0]]
        if inner:
            i = max(inner, key=lambda j: P[j])
            top = LDG.top_refine(t1, d, P, Sx, i, J, 1, bound=True)
            row.update(interior_top=dict(d_top=top["d_top"], value_above_clock=top["P_top"] - float(P[0]),
                                         kind=top["kind"]))
        else:
            row["interior_top"] = None
        out.append(row)
    return dict(label="computed after the words by the reader, not part of the frozen run: reading (a) as (E4) "
                      "defines it (the maximum over the closed interval [d_clock, 3/2])", rows=out)


def after_literal_residual():
    """COMPUTED AFTER THE WORDS, not part of the frozen run: item 1's path 1 at the 91 charges with the frozen
    p1_solve at 50 and 80 digits, the residual read literally as max(|dE/dS|, |dE/du|) against 1e-40 J"""
    sys.path.insert(0, str(HERE))
    import mpmath as mp
    import m5_71_1_ldg as LDG
    P = LDG.poly_su(LDG.sym_V_chart(*LDG.TEXTBOOK))
    Ps, Pu = P.d(0), P.d(1)
    res = {}
    dvals = {}
    for dps in (50, 80):
        above, worst, rows = 0, 0.0, []
        for e in LDG.ITEM1_E10:
            r = LDG.p1_solve(P, lambda: LDG.J_of(e), dps)
            with mp.workdps(dps):
                J = LDG.J_of(e)
                s_, u = r["s"], r["u"]
                lit = max(abs(Ps.ev_mp(s_, u)), abs(Pu.ev_mp(s_, u) - J**2 / (4 * u * u)))
                ratio = float(lit / (mp.mpf(10) ** -40 * J))
            above += int(ratio >= 1)
            worst = max(worst, ratio)
            rows.append(dict(e10=e, ratio=ratio))
            dvals.setdefault(e, {})[dps] = r["d"]
        res[str(dps)] = dict(points_above_bar=above, of=len(LDG.ITEM1_E10), worst_ratio_to_bar=worst,
                             rows=rows)
    with mp.workdps(80):
        agree = max(float(abs(v[50] / v[80] - 1)) for v in dvals.values())
    return dict(label="computed after the words by the reader, not part of the frozen run: the literal residual "
                      "max(|dE/dS|, |dE/du|) of item 1's path 1 against 1e-40 J", digits=res,
                max_rel_d_50_vs_80=agree)


def other_readings(i2, i5):
    """from the result files: the plan's other readings printed beside the taken ones"""
    pr = {round(math.log10(p["J"]), 6): p for p in i2["profiles"]}
    small = {}
    for J in (1e-8, 1e-4):
        p = pr[round(math.log10(J), 6)]
        small[str(J)] = dict(B=p["B1"], d_top=p["top1"]["d_top"], kind=p["top1"]["kind"])
    g = i5["grids"]["56"]
    ls, lc = g["lambda_star"], g["lambda_c_t5b"]
    inside = [c for c in g["curve"] if ls < c["lam"] < lc]
    mn = min(inside, key=lambda c: c["F4"])
    mx = max(inside, key=lambda c: c["F4"])
    return dict(small_J=small, whole_curve=dict(smallest=dict(lam=mn["lam"], F4=mn["F4"]),
                                                largest=dict(lam=mx["lam"], F4=mx["F4"]),
                                                note="path B's curve on the step 0.005, between lam_* and lam_c"))


# ============================================================================ the plots
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


def plot_clock_law(S, path):
    p1 = S["printed"]["item1"]["rows"]
    p2 = S["printed"]["item2"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    J = [r["J"] for r in p1]
    ax = axs[0]
    ax.loglog(J, [abs(r["dev_d1"]) for r in p1], color=COLORS[0], lw=2, label="|d / d_law - 1|, path 1")
    ax.loglog(J, [abs(r["dev_d2"]) for r in p1], color=COLORS[0], lw=0, marker="o", ms=3, mfc="none",
              label="|d / d_law - 1|, path 2")
    ax.loglog(J, [abs(r["dev_W1"]) for r in p1], color=COLORS[1], lw=2, ls="--", label="|W / W_c - 1|, path 1")
    ax.loglog(J, [abs(r["dev_W2"]) for r in p1], color=COLORS[1], lw=0, marker="s", ms=3, mfc="none",
              label="|W / W_c - 1|, path 2")
    ax.axhline(0.004, color=COLORS[0], lw=1, ls=":", label="the review's ceiling 0.4 percent (d)")
    ax.axhline(0.007, color=COLORS[1], lw=1, ls=":", label="the review's ceiling 0.7 percent (W)")
    ax.set_xlabel("J (review's chart)")
    ax.set_ylabel("deviation from the law")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    ax = axs[1]
    pts = [q for q in p2["points"]]
    ax.semilogx([q["J"] for q in pts], [q["W_over_Wc"] for q in pts], color=COLORS[0], lw=0, marker="o", ms=3,
                label="clock points, path 1")
    cb = p2["clock_branch"]
    ax.semilogx([c["J"] for c in cb], [c["W_over_Wc"] for c in cb], color=COLORS[2], lw=2,
                label="the continued clock, path 1")
    ax.axvline(p2["J_star_1"], color=INK2, lw=1, ls="--", label=f"J_* = {p2['J_star_1']:.4f}")
    ax.set_xlabel("J (review's chart)")
    ax.set_ylabel("W / W_c")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_branches(S, path):
    p2 = S["printed"]["item2"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axs[0]
    for c, prof in zip(COLORS, [q for q in p2["profiles"] if q.get("curve1")]):
        cv = prof["curve1"]
        ax.plot(cv["d"], cv["P"], color=c, lw=2, label=f"J = {g(prof['J'], 3)}")
        t = prof["top1"]
        ax.plot([cv["d"][0]], [cv["P"][0]], marker="o", ms=7, color=c, mec="white")
        ax.plot([t["d_top"]], [t["P_top"]], marker="^", ms=8, color=c, mec="white")
        ax.plot([cv["d"][-1]], [cv["P"][-1]], marker="s", ms=7, color=c, mec="white")
    ax.plot([], [], marker="o", color=INK2, lw=0, label="clock point")
    ax.plot([], [], marker="^", color=INK2, lw=0, label="top (a kink at every J shown)")
    ax.plot([], [], marker="s", color=INK2, lw=0, label="rotor point")
    ax.set_xlabel("d (review's chart)")
    ax.set_ylabel("P_J(d), energy from the static vacuum")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    ax = axs[1]
    pr = [q for q in p2["profiles"] if not q["past_J_star"]]
    ax.semilogx([q["J"] for q in pr], [q["B1"] for q in pr], color=COLORS[0], lw=2, label="B(J), path 1")
    ax.semilogx([q["J"] for q in pr], [q["B2"] for q in pr], color=COLORS[0], lw=0, marker="o", ms=3, mfc="none",
                label="B(J), path 2")
    rb = p2["reading_b"]
    ax.semilogx([q["J"] for q in rb], [q["barrier_b"] for q in rb], color=COLORS[3], lw=1.5, ls="--",
                label="reading (b), the index-one saddle")
    ax.semilogx(list(REVIEW_B), list(REVIEW_B.values()), lw=0, marker="D", ms=7, color=COLORS[1],
                label="the review's values")
    ax.axvline(p2["J_star_1"], color=INK2, lw=1, ls=":", label=f"J_* (profile) = {p2['J_star_1']:.4f}")
    ax.axvline(0.7, color=COLORS[1], lw=1, ls="-.", label="the review's J_* (near 0.7)")
    ax.set_xlabel("J (review's chart)")
    ax.set_ylabel("barrier")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    ax = axs[2]
    pts = p2["points"]
    ax.loglog([q["J"] for q in pts], [q["E_clock1"] for q in pts], color=COLORS[0], lw=2, label="clock, path 1")
    ax.loglog([q["J"] for q in pts], [q["E_rotor1"] for q in pts], color=COLORS[1], lw=2, ls="--",
              label="rotor, path 1")
    ax.loglog([q["J"] for q in pts], [q["J"] ** 2 / 9 for q in pts], color=INK2, lw=1, ls=":", label="J^2 / 9")
    ax.set_xlabel("J (review's chart)")
    ax.set_ylabel("energy from the static vacuum")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


PATTERNS = ["2+2", "3+1", "1+3", "1+2+1", "2+1+1", "1+1+2", "1+1+1+1", "isotropic", "not decided", "not a minimum"]


def plot_spectral_counts(S, path):
    p4 = S["printed"]["item4"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[2, 2, 1.2]))
    for ax, key, title in ((axs[0], "counts_1500", "1,500 quartics, 6 starts"), (axs[1], "counts_400",
                                                                                   "400 quartics, 12 starts")):
        cnt = p4[key]
        x = np.arange(len(PATTERNS))
        for k, (sg, c) in enumerate((("c>0", COLORS[0]), ("c<0", COLORS[1]))):
            v = [cnt.get(sg, {}).get(pt, 0) for pt in PATTERNS]
            ax.bar(x + (k - 0.5) * 0.38, v, width=0.36, color=c, label=f"{sg}", edgecolor="white", linewidth=1)
            for xi, vi in zip(x, v):
                if vi:
                    ax.text(xi + (k - 0.5) * 0.38, vi, str(vi), ha="center", va="bottom", fontsize=6, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(PATTERNS, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("count of local minimizations")
        ax.set_xlabel(f"pattern of the minimum ({title})")
        ax.legend(fontsize=7, frameon=False)
        style(ax)
    ax = axs[2]
    pl = p4["plants"]
    kinds = ["middle", "edge", "four", "middle8"]
    for k, kd in enumerate(kinds):
        found = [q["n_found"] for q in pl if q["kind"] == kd]
        ax.scatter([k] * len(found), found, color=COLORS[k], s=40, edgecolor="white", zorder=3)
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels(["middle pair", "edge pair", "four distinct", "degree eight"], rotation=30, ha="right",
                       fontsize=7)
    ax.set_ylim(0, 6.5)
    ax.set_ylabel("starts of 6 reaching the plant")
    ax.set_xlabel("the 16 plants (each found and classified)")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def q4(v):
    return math.copysign(abs(v) ** 0.25, v)


def plot_shape(S, path):
    p5 = S["printed"]["item5"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axs[0]
    for c, (t, row) in zip(COLORS, p5["prints"]["mb2_ratio"].items()):
        ax.plot([a for a, b in row], [b for a, b in row], color=c, lw=2, label=f"t = {t}")
        lc = p5["grids"]["56"]["lambda_c"][t]
        ax.plot([lc], [0], marker="v", ms=8, color=c, mec="white")
    ax.plot([], [], marker="v", lw=0, color=INK2, label="lam_c (56^3)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("entity biaxiality lam")
    ax.set_ylabel("m_b^2 / m_b^2 (rods)")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    ax = axs[1]
    cv = p5["grids"]["56"]["curve"]
    ax.plot([c["lam"] for c in cv], [q4(c["F4"]) for c in cv], color=COLORS[0], lw=2, label="F4, path B (56^3)")
    sc = {0.0: -45.0, 0.20: -0.19}
    ax.plot(list(sc), [q4(v) for v in sc.values()], lw=0, marker="D", ms=6, color=COLORS[2],
            label="the review's values (-45, -0.19)")
    pA = p5["pathA"]
    ax.plot([float(k) for k in pA], [q4(v["windows"]["0.03"]) for v in pA.values()], lw=0, marker="o", ms=9,
            mfc="none", mew=1.5, color=COLORS[1], label="F4, path A (window 0.03)")
    ax.axhspan(q4(0.05), q4(0.075), color=COLORS[2], alpha=0.15, label="the review's +0.05 to +0.075")
    ls = p5["grids"]["56"]["lambda_star"]
    ax.axvline(ls, color=INK2, lw=1, ls="--", label=f"lam_* = {ls:.4f}")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("entity biaxiality lam (t = 0.12)")
    ax.set_ylabel("sign(F4) |F4|^(1/4)")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ============================================================================ the page's tables
def code_map():
    rows = []
    want = {
        "m5_71_1_ldg.py": ["sym_V_chart", "poly_su", "ChartTrace", "p1_solve", "p2_solve", "law_verdict",
                           "vdd_difference", "chart2_identity", "Tools1", "Tools2", "top_refine", "barrier",
                           "newton_point", "continue_clock", "mp_point", "saddle_reading", "continue_clock_2d",
                           "c14_parts", "series_path1", "fit_path2", "fixed_charge_check", "kink_check", "item1",
                           "item2_on", "item3"],
        "m5_71_1_spectral.py": ["route_i", "instances_i", "Family", "frac_point", "route_ii_iii", "instances_ii_iii",
                                "route_iv", "instances_iv", "c10_compare", "local_min", "classify", "count_samples",
                                "make_plants", "enumerate_e9", "c9_inertia", "item4"],
        "m5_71_1_maier_saupe.py": ["Grid", "Ensemble", "s_root_grid", "mb2_grid", "lambda_c_grid", "Z1d", "M2d",
                                   "lambda_c_red", "invert", "pathA", "pathB", "anchor_grid", "anchor_red",
                                   "item5", "item5_numbers"],
        "m5_71_1_controls.py": ["c1", "c2", "c3_pre", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11_pre",
                                "c12_pre", "c13", "c14_pre"],
        "m5_71_1_run.py": ["word_of", "controls_met", "words_from_files", "run_sequence", "settle_record",
                           "verify_frozen", "constants_check"],
    }
    for f, names in want.items():
        src = (HERE / f).read_text().splitlines()
        for nme in names:
            for i, ln in enumerate(src, 1):
                if re.match(rf"^(def|class) {re.escape(nme)}\b", ln):
                    rows.append((f, nme, i))
                    break
    return rows


def tables_md(S):
    L = []
    L.append("## scored\n")
    L.append("| Number | Review | Bar | Deciding | Second | Difference | Units Of Bar | Word | Rests On |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in S["scored"]:
        dec = r.get("deciding")
        sec = r.get("second")
        if r["bar"]["kind"] == "exact_rule":
            dec, sec = f"route {g(r['sym_ok'])}", f"instances agree {g(r['inst_all_agree'])}"
        elif r["bar"]["kind"] == "exact_bool":
            dec, sec = f"symbolic {g(r['deciding_equal'])}", f"numeric {g(r['second_ok'])}"
        elif r["bar"]["kind"] == "bool":
            dec, sec = g(r.get("deciding_ok")), g(r.get("second_ok"))
        L.append(f"| {r['id']} | {r['review']} | {r['bar_text']} | {g(dec, 9) if isinstance(dec, float) else dec} | "
                 f"{g(sec, 9) if isinstance(sec, float) else sec} | {g(r.get('difference'), 3)} | "
                 f"{g(r.get('bar_units'), 4)} | {r['word']} | {r['rests_on']} |")
    L.append("\n## controls\n")
    for c in S["controls"]:
        L.append(f"- {c['id']}: met {c['met']}, tries not met {c['tries_not_met']}, runs {c['runs']}, parts "
                 f"{[(p['part'], p['met']) for p in c['parts']]}")
        L.append(f"  numbers {json.dumps(c['numbers'])[:900]}")
        L.append(f"  failing input {json.dumps(c['failing_input'])[:900]}")
    L.append("\n## noise floor\n")
    L.append("| J | Point | Last Step / d | Residual | Rel. d Diff From Path 1 | Rel. E Diff | Abs. E Diff |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for p in S["noise_floor"]["points"]:
        L.append(f"| {g(p['J'], 5)} | {p['point']} | {g(p['last_step_rel'], 2)} | {g(p['residual'], 2)} | "
                 f"{g(p['rel_d_diff'], 2)} | {g(p['rel_E_diff'], 2)} | {g(p['abs_E_diff'], 2)} |")
    L.append("\n## code map\n")
    for f, nme, i in code_map():
        L.append(f"| {nme} | [`{f}#L{i}`](../scripts/{f}#L{i}) |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--plots", required=True)
    ap.add_argument("--tables", required=True)
    a = ap.parse_args()
    rec, n, R = load_record()
    words = R["words"]
    S = build_summary(rec, n, R, words, sha(Path(__file__)))
    txt = json.dumps(S, indent=1, sort_keys=False)
    Path(a.summary).write_text(txt + "\n")
    pd = Path(a.plots)
    plot_clock_law(S, pd / "m5_71_1_clock_law.png")
    plot_branches(S, pd / "m5_71_1_branches.png")
    plot_spectral_counts(S, pd / "m5_71_1_spectral_counts.png")
    plot_shape(S, pd / "m5_71_1_shape.png")
    Path(a.tables).write_text(tables_md(S) + "\n")
    print(f"summary {len(txt)} bytes; read of record {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
