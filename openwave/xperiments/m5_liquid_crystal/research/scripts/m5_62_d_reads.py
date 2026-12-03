"""M5.62 part D (the plan of M5.60): the words, the scores, the summary JSON and the plots, from the records of
m5_62_d_relax.py and the controls of m5_62_d_hold.py (all rules are those of plan sections 2 to 9).

Usage (cwd: the research folder):
  python m5_62_d_reads.py --summary        writes ../data/m5_62_d_summary.json and ../plots/m5_62_d_*.png
  python m5_62_d_reads.py --table          prints the rows
"""

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_51_reads as RD  # noqa: E402
import m5_56_turn as T  # noqa: E402
import m5_57_hold as H  # noqa: E402
import m5_62_d_hold as DH  # noqa: E402
import m5_62_d_relax as DR  # noqa: E402

DATA = HERE.parent / "data"
PLOTS = HERE.parent / "plots"
KD = DH.KD
IN_T, OUT_T, C9_T, SEC_T = DR.IN_T, DR.OUT_T, DR.C9_T, DR.SEC_T


# ----------------------------------------------------------------------------- the rows

def row_entry(n, k5=False):
    r = DR.rec(n, k5)
    spec = DR.ROWS[n]
    d = dict(row=n, k5=k5, name=DR.kname(n, k5), grid=spec["grid"], kind=spec["kind"], group=spec["group"])
    if r is None:
        d.update(end="no record")
        return d
    d.update(end_state=r.get("end_state"), reason=r.get("reason"))
    if "end" not in r:
        if r.get("end_state") == "CUT":
            d.update(iterations=r.get("iterations"))
        return d
    e = r["end"]
    d.update(word=r["end_state"] if k5 else DR.word(n), rule=r.get("rule") if k5 else DR.rule_of(n), iterations=r["iterations"], message=r["message"],
             restarts=[q["iteration"] for q in r["restarts"]], gate=e["gate"], gate_threshold=e["gate_threshold"], torque=e["torque"], U=e["U"],
             Dprime=e["Dprime"], target=r.get("target"), mu=r.get("mu"), f=e.get("f"), hold_energy=e.get("hold_energy"), noise_seed=r.get("noise_seed"),
             start=r.get("info", {}).get("start"), second_step=(r.get("second_step") or {}).get("ok"),
             second_step_values=(r.get("second_step") or {}).get("values"), regime=e["dprime_regime"]["in_regime"], share=e["dprime_regime"]["share"])
    if not k5:
        d.update(k5_state=DR.k5_state(n), in_hold=DR.in_hold(n) if spec["kind"] == "held" else None)
    else:
        d.update(k5=r.get("k5"))
    if "pair" in e:
        pr = DR.pair_reads(e)
        d.update(pair_word=pr["word"], s=pr.get("s"), s_x=pr.get("s_x"), theta=pr.get("theta"), RL=pr.get("RL"), centers=pr.get("c"), normals=pr.get("nu"),
                 offset=e.get("offset"), D=e.get("dmoment", {}).get("D"), D_in_regime=e.get("dmoment", {}).get("in_regime"))
        if pr["word"] == "ONE OBJECT":
            d["one_object"] = e["pair"].get("one_object")
    else:
        d.update(center=e.get("center"), normal=e.get("normal"), RL=e.get("RL"), one_ring=e.get("one_ring"))
    if n in (5, 6) and not k5:
        d["against_R375m"] = r.get("against_R375m") or r.get("k5_of_R375m")
    return d


def all_rows():
    out = {}
    for n in DR.ROWS:
        if n > 200 and DR.rec(n) is None:
            continue
        out[str(n)] = row_entry(n)
        if DR.rec(n, True) is not None:
            out[f"k5_{n}"] = row_entry(n, True)
    return out


def c7_fixed_costs():
    """Printed by C7: U of the free ring moved rigidly by a_j - D'_nu,free along nu (the moved copy, no noise, at fixed
    field) minus the free U, per grid and target."""
    out = {}
    for grid in ("H1", "H2"):
        fo = DR.free_one(grid)
        x = DH.axis_of(grid)
        hold = DH.far_of(grid, x)
        mod = H.make_model(x, hold)
        U0 = mod.evaluate(mod.hold_faces(fo["m6"]), need_grad=False)["U"]
        rows = []
        for jj in DR.JS:
            b = (2 * jj - 1) * (x[1] - x[0]) / 2
            m6 = DH.translate(fo["m6"], x, b * fo["nu"], hold)
            rows.append(dict(j=jj, shift=b, D_nu=DH.dprime_nu(m6, x, fo["nu"])["value"], dU=mod.evaluate(m6, need_grad=False)["U"] - U0))
        out[grid] = dict(U_free=U0, D_nu_free=fo["Dnu"], nu=list(fo["nu"]), rows=rows)
    return out


# ----------------------------------------------------------------------------- the controls

def latest(pattern):
    fs = sorted(KD.glob(pattern))
    return (json.loads(fs[-1].read_text()), fs[-1].name, len(fs)) if fs else (None, None, 0)


def controls():
    out = {}
    c0, f, n = latest("control_C0_try*.json")
    out["C0"] = dict(file=f, tries=n, passed=None if c0 is None else c0["passed"], chains=None if c0 is None else c0["chains"],
                     failing_input=None if c0 is None else c0["failing_input"], mock_queue=None if c0 is None else c0["mock_queue"])
    for k in ("C1", "C2", "C3", "C4", "C5", "C6"):
        c, f, n = latest(f"control_{k}_try*.json")
        out[k] = dict(file=f, tries=n, passed=None if c is None else c["passed"])
        if c is None:
            continue
        if k == "C1":
            out[k]["rows"] = [{q: v for q, v in r.items() if q != "regime"} for r in c["rows"]]
            out[k]["failing_inputs"] = c["failing_inputs"]
        elif k == "C2":
            out[k].update(worst_error=c["worst_error"], largest_analytic_entry=c["largest_analytic_entry"], failing_input=c["failing_input"])
        elif k == "C3":
            out[k].update(worst_step_error=c["worst_step_error"], total_change=c["total_change"],
                          failing_input={q: v for q, v in c["failing_input"].items() if q not in ("steps", "fixed_lift_steps")})
        elif k == "C4":
            out[k]["rows"] = [dict(input=r["input"], D=r["D"], Qp=r["Qp"], Qm=r["Qm"], in_regime=r["in_regime"], passed=r["passed"]) for r in c["rows"]]
            out[k]["failing_inputs"] = c["failing_inputs"]
        elif k == "C5":
            out[k].update(C6=c["C6"], C17_pair=c["C17_pair"])
        elif k == "C6":
            out[k].update(a_ring=[dict(grid=a["grid"], passed=a["passed"], worst_fit_err=max(r["fit_err"] for r in a["rows"]),
                                       worst_transverse=max(r["transverse"] for r in a["rows"]),
                                       worst_D1_err_at_half_cells=max(r["D1_err"] for r in a["rows"] if r["k"] % 4 == 0),
                                       gains=a["gains_between_multiples_of_half_h"], slopes=dict(min=a["slopes_dD1_dc"]["min"], max=a["slopes_dD1_dc"]["max"]),
                                       fitted_steps=a["fitted_steps"]) for a in c["a_ring"]],
                          a_pair=dict(passed=c["a_pair"]["passed"], worst_err=max(r["err"] for r in c["a_pair"]["rows"] if r["err"] is not None),
                                      fitted_steps=c["a_pair"]["fitted_steps"]),
                          b=[dict(grid=b["grid"], passed=b["passed"], worst_D1_err=b["worst_D1_err"],
                                  normal_deg=[min(r["normal_deg_from_x"] for r in b["rows"]), max(r["normal_deg_from_x"] for r in b["rows"])]) for b in c["b"]],
                          c=dict(passed=c["c"]["passed"], rows=c["c"]["rows"]), failing_inputs=c["failing_inputs"])
    return out


# ----------------------------------------------------------------------------- section 5: the ladders

def ladder_reads(sp, dec, c9w):
    off = 0 if sp == 0.5 else 30
    R = dec.get("R50" if sp == 0.5 else "R375")
    out = dict(spacing=sp, ran=bool(dec.get(f"gate_{sp}") is True))
    if not out["ran"]:
        out["why"] = DR.rec(51 + off).get("reason") if DR.rec(51 + off) else "no record"
        return out
    merged = DR.record_end("m5_56:33") if sp == 0.5 else DR.merged_end375()
    band = 2e-4 if c9w == "NOT READABLE" else 1e-4
    r_ = 0.05 if sp == 0.5 else 0.10
    lad = {}
    for which, ts, base in (("in", IN_T, 51 + off), ("out", OUT_T, 65 + off)):
        rungs = []
        bad = 0
        broke = False
        for i, t in enumerate(ts):
            d = DR.rung_info(base + i) | dict(ladder=which, target=t)
            d["K5"] = DR.k5_state(base + i) if DR.rec(base + i) is not None else None
            hold = bool(d.get("in_hold"))
            if broke:
                d["after_break"] = True
                d["usable"] = False
            bad = 0 if hold else bad + 1
            if bad >= 2 and not broke:
                broke = True
                d["break_here"] = True
            if bad >= 1 and not hold:
                d["not_in_hold"] = True
            rungs.append(d)
        for k, d in enumerate(rungs):
            d["after_a_rung_not_in_hold"] = bool(any(not q.get("in_hold") and q.get("end_word") != "NOT RUN" for q in rungs[:k]))
        lad[which] = rungs
    out["ladders"] = lad
    # read steps (the ladder's own acceptance) and the step identity along each ladder
    steps = []
    jumps = []
    for which in ("in", "out"):
        pts = [q for q in lad[which] if q.get("usable") and q.get("word") == "TWO RINGS"]
        if which == "in":
            pts = [dict(row="reference", target=R["Dprime"], s=R["s"], U=R["U"], f=0.0, Dprime=R["Dprime"], word="TWO RINGS")] + pts
        for a, b in zip(pts[:-1], pts[1:]):
            g = (b["s"] - a["s"]) / (b["target"] - a["target"])
            steps.append(dict(ladder=which, rows=[a["row"], b["row"]], targets=[a["target"], b["target"]], gain=g))
            si = DR.step_identity(a["U"], b["U"], a.get("f") or 0.0, b.get("f") or 0.0, a["Dprime"], b["Dprime"], r_, 2e-4)
            si.update(ladder=which, rows=[a["row"], b["row"]], jump=not si["passes"])
            jumps.append(si)
    out["read_steps"] = steps
    out["step_identity"] = jumps
    if len(steps) < 2:
        out["acceptance"] = "TOO FEW STEPS"
    elif all(s["gain"] >= 0.2 for s in steps):
        out["acceptance"] = "THE SEPARATION FOLLOWS THE TARGET"
    else:
        out["acceptance"] = "NOT MONOTONE AT " + ", ".join(str(s["targets"][1]) for s in steps if s["gain"] < 0.2)
    lv = DR.levels(sp, dec)
    out["second_starts"] = lv["second"]
    out["turns_on_the_ladder"] = []
    for which in ("in", "out"):
        prev = None
        for q in lad[which]:
            if q.get("theta") is None:
                continue
            if prev is not None and any(abs(a - b) > 10.0 for a, b in zip(q["theta"], prev["theta"])):
                out["turns_on_the_ladder"].append(dict(ladder=which, rows=[prev["row"], q["row"]], theta=[prev["theta"], q["theta"]]))
            prev = q
    # BRANCHES
    br = []
    for t in sorted(set(IN_T) & set(OUT_T), reverse=True):
        a = [q for q in lad["in"] if q["target"] == t][0]
        b = [q for q in lad["out"] if q["target"] == t][0]
        if a.get("in_hold") and b.get("in_hold") and abs(a["U"] - b["U"]) > 1e-4:
            br.append(dict(target=t, U_in=a["U"], U_out=b["U"], lower="in" if a["U"] < b["U"] else "out"))
    out["BRANCHES"] = br
    two = [q for which in ("in", "out") for q in lad[which] if q.get("usable") and q.get("word") == "TWO RINGS"]
    if two:
        c = min(two, key=lambda q: q["s"])
        out["closest_approach"] = dict(row=c["row"], s=c["s"], RL_sum=sum(c["RL"]))
    # the level rule
    tg = lv["targets"]
    rng = lv["range"]
    us_all = [q for which in ("in", "out") for q in lad[which] if q.get("usable")] + \
             [q for t in SEC_T for q in tg[t]["rungs"] if q.get("ladder") == "second" and q.get("usable")]
    E_min = min([R["U"], merged["U"]] + [q["U"] for q in us_all])
    levels = []
    for t in rng:
        levels.append(dict(target=t, E_low=tg[t].get("E_low"), rung=tg[t].get("rung"), ladder=tg[t].get("ladder"), word=tg[t].get("word")))
    out["levels"] = levels
    out["E_min"] = E_min
    out["E_ring"] = 0.5 * R["U"]
    out["U_ref"], out["U_merged"], out["D_merged"], out["D_ref"] = R["U"], merged["U"], merged["Dprime"], R["Dprime"]
    # skip rule and no-label rule
    seq = [dict(target="free end", E=R["U"])] + [dict(target=lv_["target"], E=lv_["E_low"]) for lv_ in levels] + [dict(target="merged end", E=merged["U"])]
    skipped, nolabel = [], []
    for i in range(1, len(seq) - 1):
        if seq[i]["E"] is None:
            if seq[i - 1]["E"] is not None and seq[i + 1]["E"] is not None:
                skipped.append(seq[i]["target"])
            else:
                nolabel.append(seq[i]["target"])
    out["skipped"] = skipped
    filled = [lv_ for lv_ in levels if lv_["E_low"] is not None]
    Mc = None
    why = []
    if nolabel:
        why.append(f"two neighboring targets hold no usable rung ({nolabel})")
    if not filled:
        why.append("no target of the range holds a usable rung")
    top = max(filled, key=lambda q: q["E_low"]) if filled else None
    Estar = top["E_low"] if top else None
    if Estar is not None and Estar >= merged["U"]:
        mx_row = top["rung"]
        k5 = DR.k5_state(mx_row)
        if k5 != "met":
            why.append(f"the rung of the maximum (row {mx_row}) has K5 {k5}")
        out["maximum"] = dict(row=mx_row, target=top["target"], ladder=top["ladder"], word=top["word"], E=Estar, K5=k5,
                              s=DR.rung_info(mx_row).get("s"), RL_sum=sum(DR.rung_info(mx_row).get("RL") or [0]))
    else:
        out["maximum"] = dict(row="merged end", E=merged["U"])
    if c9w == "not met":
        why.append("C9 read and not met")
    if not why:
        Mc = (max(Estar if Estar is not None else -np.inf, merged["U"]) - E_min) / out["E_ring"]
    out["Mc"] = Mc
    out["Mc_no_label"] = why
    if Mc is not None and Estar is not None:
        out["interior_word"] = "INTERIOR MAXIMUM" if Estar - merged["U"] > band else "NO INTERIOR MAXIMUM"
    else:
        out["interior_word"] = None
    out["Estar"] = Estar
    out["band"] = band
    # the merged end, two readings
    if sp == 0.5:
        r1 = "A LOCAL MINIMUM"
        merged_ok = True
    else:
        mm = DR.merged375_met()
        merged_ok = bool(mm)
        r1 = "A LOCAL MINIMUM" if mm else "no label"
    out["merged_reference_met"] = merged_ok
    e95 = tg.get(9.5, {}).get("E_low")
    e75 = tg.get(7.5, {}).get("E_low")
    if not merged_ok or e95 is None or e75 is None:
        r2 = "no label"
    elif e95 - merged["U"] > 1e-4 and e75 - merged["U"] > 1e-4:
        r2 = "A HELD MINIMUM"
    else:
        r2 = "NOT A HELD MINIMUM"
    guard = bool(R["word"] == "TWO RINGS" and merged["word"] == "ONE OBJECT")
    if not guard or not merged_ok:
        out["Mc"] = None
        out["Mc_no_label"] = why + (["a reference is not what it is called"] if not guard else []) + ([] if merged_ok else ["the merged reference at 0.375 is not met"])
        out["interior_word"] = None
        r1 = "no label"
    out["merged_reading_i"] = r1
    out["merged_reading_ii"] = r2
    out["E_low_at_9.5_and_7.5"] = [e95, e75]
    # releases
    out["releases"] = {}
    for n in (77 + off, 78 + off):
        e = row_entry(n)
        out["releases"][str(n)] = dict(start=e.get("start"), word=e.get("word"), pair_word=e.get("pair_word"), U=e.get("U"), s=e.get("s"),
                                       reason=e.get("reason"))
    out["cut_rows"] = [n for n in list(range(51 + off, 79 + off)) if (DR.rec(n) or {}).get("end_state") == "CUT"
                       or "task's cap" in str((DR.rec(n) or {}).get("reason"))]
    return out


def score_ow57_2(sp, L, dec, c9w):
    """The strict score of M5.57 section 6 with the additions (a) to (f) of plan section 8, and the score as written."""
    nw = []
    R = dec.get("R50" if sp == 0.5 else "R375")
    if not L.get("ran"):
        nw.append("(a) its ladder did not run")
        if R and R.get("lower_end_not_converged"):
            nw.append("(d) A LOWER END NOT CONVERGED")
        if sp == 0.375 and not DR.merged375_met():
            nw.append("(e) the merged reference is not met (R375m's K5, row 6, not met (stalled))")
    else:
        if L["acceptance"].startswith("NOT MONOTONE"):
            nw.append("(b) " + L["acceptance"])
        if any(v["word"] == "TWO STATES" for v in L["second_starts"].values()):
            nw.append("(c) a target reads TWO STATES")
        R = dec.get("R50" if sp == 0.5 else "R375")
        if R and R.get("lower_end_not_converged"):
            nw.append("(d) A LOWER END NOT CONVERGED")
        if not L["merged_reference_met"]:
            nw.append("(e) the merged reference is not met")
        if L["cut_rows"]:
            nw.append(f"(f) rows cut: {L['cut_rows']}")
    out = dict(no_word_by=nw)
    if not L.get("ran"):
        out.update(strict="no word", as_written="no word", interior=None)
        return out
    band = L["band"]
    Mc = L["Mc"]
    Es = L["Estar"]
    if Mc is not None and Es is not None:
        dm, df = Es - L["U_merged"], Es - L["U_ref"]
        out.update(delta_m=dm, delta_f=df)
        if dm > band and df > band:
            interior = "a maximum before the merged end"
        elif dm < -band or df < -band:
            interior = "none"
        else:
            interior = "unresolved"
    else:
        interior = "unresolved"
    out["interior"] = interior
    r1 = L["merged_reading_i"]
    if interior == "a maximum before the merged end" and Mc < 0.1 and r1 == "A LOCAL MINIMUM":
        s = "met"
    elif interior == "none" or (Mc is not None and Mc >= 0.1) or r1 == "NOT A LOCAL MINIMUM":
        s = "not met"
    else:
        s = "no word"
    if Mc is not None and Mc < 0.1 and r1 == "A LOCAL MINIMUM":
        aw = "met"
    elif (Mc is not None and Mc >= 0.1) or r1 == "NOT A LOCAL MINIMUM":
        aw = "not met"
    else:
        aw = "no word"
    if nw:
        s = aw = "no word"
    out.update(strict=s, as_written=aw)
    return out


def combine(a, b):
    if a == b == "met":
        return "met"
    if a != "no word" and b != "no word" and a != "met" and b != "met":
        return "not met"
    return "not scored"


# ----------------------------------------------------------------------------- the summary

def summary(write=True):
    dec = DR.decisions()
    out = dict(task="M5.62 part D (plan: M5.60)", controls=controls(), decisions={k: v for k, v in dec.items() if k != "start"},
               starts=dec.get("start", {}), rows=all_rows())
    v7 = {str(sp): DR.c7_verdict(sp) for sp in (0.5, 0.375)}
    v8 = {}
    for sp, key in ((0.5, "R50"), (0.375, "R375")):
        v8[str(sp)] = DR.c8_verdict(sp, dec[key]) if key in dec else None
    out["C7"], out["C8"] = v7, v8
    out["C7_fixed_field_costs"] = c7_fixed_costs()
    c9 = {str(sp): (DR.c9_verdict(sp) if dec.get(f"gate_{sp}") is True else None) for sp in (0.5, 0.375)}
    out["C9"] = c9
    lad, sc = {}, {}
    for sp in (0.5, 0.375):
        c9w = c9[str(sp)]["word"] if c9[str(sp)] else None
        lad[str(sp)] = ladder_reads(sp, dec, c9w)
        sc[str(sp)] = score_ow57_2(sp, lad[str(sp)], dec, c9w)
    out["ladders"] = lad
    out["OW57_2"] = dict(per_spacing=sc, strict=combine(sc["0.5"]["strict"], sc["0.375"]["strict"]),
                         as_written=combine(sc["0.5"]["as_written"], sc["0.375"]["as_written"]))
    out["OW57_1"] = dict(score="not scored (plan section 8)", angles_on_record=dict(F375=36, A2=43, A5=50))
    out["expectations"] = expectations(out, dec)
    if write:
        DATA.mkdir(exist_ok=True)
        f = DATA / "m5_62_d_summary.json"
        f.write_text(json.dumps(out, indent=1, default=T._jsonable) + "\n")
        print("wrote", f, f.stat().st_size)
    return out


def expectations(s, dec):
    X = {}
    c7 = s["C7"]["0.5"]
    if c7 is None:
        X["X1"] = "not scored (pending)"
    else:
        gs = [g for v in c7.get("clauses", {}).get("gains", {}).values() for g in v]
        if c7["word"] == "no label (FELL)":
            X["X1"] = "not scored (C7 at 0.5 reads no label (FELL))"
        else:
            X["X1"] = "right" if (c7["met"] and all(g is not None and 0.8 <= g <= 1.2 for g in gs)) else "wrong"
    for k, key in (("X2", "R50"), ("X3", "R375")):
        X[k] = "not scored (no reference)" if key not in dec else ("right" if dec[key]["branch"] == "TURNED" else "wrong")
    c8 = [s["C8"][k] for k in ("0.5", "0.375")]
    X["X4"] = "not scored (pending)" if any(v is None for v in c8) else ("right" if all(v["met"] for v in c8) else "wrong")
    c7b = s["C7"]["0.375"]
    X["X5"] = "not scored (pending)" if c7b is None else ("wrong" if any(r.get("FELL") for r in c7b["rows"].values()) else "right")
    L = s["ladders"]["0.5"]
    if not L.get("ran"):
        X["X6"] = X["X7"] = "not scored (the ladder at 0.5 did not run)"
    else:
        one = [q for q in L["ladders"]["in"] if q.get("word") == "ONE OBJECT" or q.get("pair_word") == "ONE OBJECT"]
        X["X6"] = "right" if any(q["target"] >= 1.5 for q in L["ladders"]["in"] if q.get("in_hold") and q.get("pair_word", q.get("word")) == "ONE OBJECT") \
            else ("wrong" if all(q.get("pair_word", q.get("word")) in ("TWO RINGS",) or q.get("EVADED") for q in L["ladders"]["in"] if q.get("in_hold")) else "not scored")
        X["X6_detail"] = [q["row"] for q in one]
        X["X7"] = "not scored (M_c no label)" if L["interior_word"] is None else ("right" if L["interior_word"] == "INTERIOR MAXIMUM" else "wrong")
    X["X8"] = "right" if s["OW57_2"]["strict"] == "not scored" else "wrong"
    return X


# ----------------------------------------------------------------------------- the plots

def plots(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(exist_ok=True)
    made = []
    # C7: the fitted coordinate against the target, one ring along its normal
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, sp in zip(ax, ("0.5", "0.375")):
        c = s["C7"].get(sp)
        a.set_title(f"C7, one ring, h = {sp}: " + (c["word"] if c else "pending"), fontsize=9)
        if not c:
            continue
        a0, x0 = c["free"]["Dnu"], float(np.asarray(c["free"]["center"]) @ np.asarray(c["nu"]))
        for st, mk, col in (("direct", "o", "C0"), ("moved", "s", "C1")):
            rows = [r for r in c["rows"].values() if r.get("start_type") == st and r.get("coord") is not None]
            ok = [r for r in rows if not r["FELL"]]
            fl = [r for r in rows if r["FELL"]]
            a.plot([r["target"] - a0 for r in ok], [r["coord"] - x0 for r in ok], mk, color=col, label=f"{st} start")
            if fl:
                a.plot([r["target"] - a0 for r in fl], [r["coord"] - x0 for r in fl], "x", color=col, ms=9, label=f"{st} start, FELL")
        t = np.linspace(0, 3, 10)
        a.plot(t, t, "k:", lw=0.8, label="rigid move (gain 1)")
        a.set_xlabel("target minus the free D'_nu")
        a.set_ylabel("fitted center along nu minus the free center")
        a.legend(fontsize=7)
    fig.tight_layout()
    f = PLOTS / "m5_62_d_c7.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    made.append(f)
    # C8: the fitted separation and U against the target, the pair on its branch
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for k, sp in enumerate(("0.5", "0.375")):
        c = s["C8"].get(sp)
        a, b = ax[0, k], ax[1, k]
        a.set_title(f"C8, h = {sp}: " + (c["word"] if c else "pending"), fontsize=9)
        if not c:
            continue
        R = s["decisions"]["R50" if sp == "0.5" else "R375"]
        for st, mk, col in (("continuation", "o", "C0"), ("moved", "s", "C1")):
            rows = [r for r in c["rows"].values() if r.get("start_type") == st and r.get("s") is not None]
            hold = [r for r in rows if r.get("in_hold")]
            out = [r for r in rows if not r.get("in_hold")]
            a.plot([R["Dprime"]] + [r["target"] for r in hold], [R["s"]] + [r["s"] for r in hold], mk + "-", color=col, label=f"{st}, in hold")
            b.plot([r["s"] for r in hold], [r["U"] for r in hold], mk, color=col, label=f"{st}, in hold")
            if out:
                a.plot([r["target"] for r in out], [r["s"] for r in out], "x", color=col, ms=9, label=f"{st}, not in hold")
                b.plot([r["s"] for r in out], [r["U"] for r in out], "x", color=col, ms=9, label=f"{st}, not in hold")
        t = np.linspace(R["Dprime"] - 7, R["Dprime"], 10)
        a.plot(t, t - R["Dprime"] + R["s"], "k:", lw=0.8, label="gain 1")
        b.plot([R["s"]], [R["U"]], "k*", ms=10, label="the reference")
        a.set_xlabel("target of D'")
        a.set_ylabel("fitted separation s")
        b.set_xlabel("fitted separation s")
        b.set_ylabel("U")
        a.legend(fontsize=7)
        b.legend(fontsize=7)
    fig.tight_layout()
    f = PLOTS / "m5_62_d_c8.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    made.append(f)
    # the branch search
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for sp, key, mk in (("0.5", "R50", "o"), ("0.375", "R375", "s")):
        d = s["decisions"].get(key)
        if not d:
            continue
        for c in d["candidates"]:
            if c.get("U") is None or c.get("theta") is None:
                continue
            lab = f"h = {sp}: {c['name']}" + (" (reference)" if c["name"] == d["name"] else "") + ("" if c["eligible"] else ", not eligible")
            ax.plot(max(c["theta"]), c["U"], mk, ms=9 if c["name"] == d["name"] else 5, label=lab)
    ax.set_xlabel("larger angle of a ring normal from x (degrees)")
    ax.set_ylabel("U")
    ax.legend(fontsize=6)
    fig.tight_layout()
    f = PLOTS / "m5_62_d_branch.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    made.append(f)
    return made


def field_plot(items, fname):
    """g12 on a coordinate plane through the box center: items = [(title, m6, x, axis)], axis 2 (z = 0) or 1 (y = 0)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(items)
    cols = min(k, 4)
    rows = (k + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    for a in ax.flat:
        a.axis("off")
    for a, (t, m6, x, axis) in zip(ax.flat, items):
        w, _ = T.eigs(m6)
        g = w[..., 0] - w[..., 1]
        ic = (len(x) - 1) // 2
        a.imshow((g[:, :, ic] if axis == 2 else g[:, ic, :]).T, origin="lower", extent=[x[0], x[-1], x[0], x[-1]], cmap="viridis", vmin=0, vmax=1)
        a.set_title(t, fontsize=7)
        a.axis("on")
        a.tick_params(labelsize=6)
    fig.tight_layout()
    f = PLOTS / fname
    fig.savefig(f, dpi=100)
    plt.close(fig)
    return f


def fields():
    """The field cross-sections of the findings: starts and the ends that carry a word."""
    items = []
    xP, x3, xH1, xH2 = DH.axis_of("P"), DH.axis_of("P375"), DH.axis_of("H1"), DH.axis_of("H2")

    def end(n, x, title):
        if DR.rec(n) is not None and "end" in DR.rec(n):
            items.append((title, DR.end_field(n), x, 2))
    items.append(("row 1 start: F375 on 73^3 (turned)", DR.build(1).start_clean, xP, 2))
    end(1, xP, "row 1 end (CONVERGED, coaxial)")
    end(2, xP, "row 2 end = R50 (coaxial)")
    items.append(("R375 = F375 (M5.57, turned)", DH.load57("r06_F375")[0], x3, 2))
    items.append(("row 3 start: row 30 on 97^3 (coaxial)", DR.build(3).start_clean, x3, 2))
    end(3, x3, "row 3 end (STALLED, turned)")
    end(33, xP, "C8 0.5, k = 3 (in hold)")
    end(34, xP, "C8 0.5, k = 4 (CAPPED, turned)")
    end(41, x3, "C8 0.375, k = 1 (CAPPED)")
    end(44, x3, "C8 0.375, k = 4 (CAPPED)")
    f1 = field_plot(items, "m5_62_d_fields_pair.png")
    items.clear()
    items.append(("H1 free ring (M5.56 row 22)", DR.free_one("H1")["m6"], xH1, 2))
    end(14, xH1, "C7 0.5, j = 6, direct (row 14)")
    end(18, xH1, "C7 0.5, j = 6, moved (row 18)")
    end(20, xH1, "C7 0.5, release of row 14")
    items.append(("H2 free ring (M5.56 row 24)", DR.free_one("H2")["m6"], xH2, 2))
    end(24, xH2, "C7 0.375, j = 6, direct (FELL)")
    end(25, xH2, "C7 0.375, j = 1, moved (kept)")
    end(30, xH2, "C7 0.375, release (FELL)")
    f2 = field_plot(items, "m5_62_d_fields_ring.png")
    return [f1, f2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        for n in sorted(DR.ROWS):
            e = row_entry(n)
            if e.get("end") == "no record":
                continue
            print(n, e["name"], e.get("word", e.get("end_state")), e.get("rule"), e.get("iterations"), e.get("U"), e.get("Dprime"), e.get("target"),
                  e.get("pair_word"), e.get("s"), e.get("theta"), e.get("k5_state"), e.get("in_hold"), e.get("reason"))
        return
    if a.summary:
        s = summary()
        for f in plots(s) + fields():
            print("plot", f, f.stat().st_size)


if __name__ == "__main__":
    main()
