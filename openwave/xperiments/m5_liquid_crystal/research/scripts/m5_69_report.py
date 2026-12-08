"""M5.69: the words of section 8 of m5_69_task_details.md (the three-grid fits, the box band, the comparison words),
the pair words of section 5 and the stability word of section 6 gathered from the end files; control W1 of section 7.

The fits and the band (section 8): for X = E, the mean moment Ibar and the baryon rms, through the three HEDGEHOG ENDS of
RH-72, RH-96 and RH-144,

    X(h) = Xhat + b h^2 + c h^4 ,   h = 10 / (N - 1) exactly ,
    (Delta - N)hat = 3 (hbar c)^2 / (2 Ihat) ,   M_N hat = Ehat + (Delta - N)hat / 4                                     (7)

the box band between the infinite-space and the radius-5 rows of section 3: E [1450.903, 1450.995] MeV,
Ibar [198.798, 199.373] MeV fm^2, rms [0.52512, 0.52522] fm; the widening w = 3e-4 relative for E and 1e-3 for Ibar
and rms, applied to the band's ends (lower end times 1 - w, upper end times 1 + w). The words, in this order:
FIT NOT ASYMPTOTIC (|c| h_144^2 > 0.2 |b|; no band word is then given for that X); MATCHES THE RADIAL HEDGEHOG (Xhat
inside the widened band); ABOVE THE RADIAL HEDGEHOG (above it); BELOW THE RADIAL HEDGEHOG (below it); no word when any
of the three rows is not a HEDGEHOG END. (Delta - N)hat and M_N hat carry the words of Ibar and E.

Equation-to-code map:

    term or read                                   function
    the fit and its coefficients                    m5_69_energy.fit3, fit_of
    the band, the widening, the words               band_word, comparison_words
    the pair words, the task word, the labels       m5_69_static.pair_word, m5_69_hessian.task_labels, task_word
    every word from the end files                   words_from_records, words_from_end_files (the control gates of
                                                    m5_69_radial.words_allowed; the lines of sections 5 and 8)
    control W1                                      control_W1

Commands (from this folder, with the interpreter's -I flag):

    --control W1 --out DIR            one try of the control; DIR/result.json
    --words [--out FILE]              every word of the plan from the end files of the run folder (after the rows)
    --selftest [--out FILE]           checks of the word functions on synthetic records (not controls of the plan)
    --summary                         the summary JSON of the record (data/m5_69_summary.json)
    --plots                           the figures of the record (plots/m5_69_*.png)
    --copy-ends                       the five end fields copied into data/ as m5_69_<row>_end.npz (local only)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_69_energy as EN  # noqa: E402
import m5_69_hessian as HE  # noqa: E402
import m5_69_radial as RAD  # noqa: E402
import m5_69_static as ST  # noqa: E402

KDIR = RAD.KDIR
HBARC = RAD.HBARC
BAND = dict(E=(1450.903, 1450.995), I=(198.798, 199.373), rms=(0.52512, 0.52522))
WIDEN = dict(E=3e-4, I=1e-3, rms=1e-3)
ASYM = 0.2
NS = (72, 96, 144)
MATCH, ABOVE, BELOW, NOTASYM = "MATCHES THE RADIAL HEDGEHOG", "ABOVE THE RADIAL HEDGEHOG", "BELOW THE RADIAL HEDGEHOG", "FIT NOT ASYMPTOTIC"
RADIAL = dict(E=1450.90271, rms=0.525221, I=199.37324, DeltaN=292.95259, MN=1524.14086)
AUTHOR = dict(radial=dict(E=1450.93, MN=1524.2, DeltaN=292.9, rms=0.525), three_dimensional=dict(E=1450.9, MN=1524.3, DeltaN=293.6, rms=0.525))
write_json = RAD.write_json
jsonable = RAD.jsonable


def fit_of(vals, Ns=NS):
    a, b, c = EN.fit3([EN.h_of(N) for N in Ns], vals)
    return dict(hat=a, b=b, c=c, values=list(vals), asym_ratio=abs(c) * EN.h_of(Ns[-1]) ** 2 / abs(b) if b != 0 else float("inf"))


def band_word(key, fit, widen=None):
    """The word of section 8 for one quantity from its fit."""
    w = WIDEN[key] if widen is None else widen
    if fit["asym_ratio"] > ASYM:
        return NOTASYM
    lo, hi = BAND[key]
    x = fit["hat"]
    if x > hi * (1.0 + w):
        return ABOVE
    if x < lo * (1.0 - w):
        return BELOW
    return MATCH


def comparison_words(ends, widen=None):
    """ends: {72: record, 96: record, 144: record} of the RH rows (end records of m5_69_static, or synthetic records with
    row_word, E, I_mean, rms). Returns the fits, the words and the derived (Delta - N)hat and M_N hat."""
    if any(ends.get(N) is None or ends[N].get("row_word") != ST.HEDGEHOG for N in NS):
        return dict(word=None, reason="not three HEDGEHOG ENDS", words={})
    get = {"E": lambda r: r["E"], "I": lambda r: r.get("I_mean", (r.get("read") or {}).get("I_mean")),
           "rms": lambda r: r.get("rms", (r.get("read") or {}).get("rms"))}
    fits = {k: fit_of([get[k](ends[N]) for N in NS]) for k in ("E", "I", "rms")}
    words = {k: band_word(k, fits[k], None if widen is None else widen) for k in fits}
    dn = 3.0 * HBARC ** 2 / (2.0 * fits["I"]["hat"])
    return dict(fits=fits, words=words, DeltaN_hat=dn, MN_hat=fits["E"]["hat"] + dn / 4.0, DeltaN_word=words["I"], MN_words=(words["E"], words["I"]),
                radial=RADIAL, author=AUTHOR)


def load_end(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def words_from_records(rows, units, states):
    """Every word of the plan from the end records (rows: relaxation ids; units: Hessian ids; states: the control
    results of m5_69_radial.control_states). The functions were fixed before any row."""
    pairs = {N: ST.pair_word(rows.get(f"RH-{N}"), rows.get(f"RD-{N}")) for N in (96, 144)}
    labels = HE.task_labels(units)
    tw = HE.task_word(rows.get("RH-96"), rows.get("RH-144"), labels["units"].get("HE-RH-96"), labels["units"].get("HE-RH-144"), pairs[96], pairs[144])
    gate = RAD.words_allowed(states)
    if gate["allowed"]:
        comp = comparison_words({N: rows.get(f"RH-{N}") for N in NS})
    else:
        comp = dict(word=None, reason=gate["reason"], words={})
    lines = []
    lowest = {}
    for N in (96, 144):
        rh, rd = rows.get(f"RH-{N}"), rows.get(f"RD-{N}")
        cand = [(r["E"], k) for k, r in ((f"RH-{N}", rh), (f"RD-{N}", rd)) if r and r.get("row_word") in (ST.HEDGEHOG, ST.DEFORMED)]
        lowest[N] = min(cand)[1] if cand else None
        if (rh and rd and rh.get("row_word") == ST.HEDGEHOG and rd.get("row_word") == ST.HEDGEHOG and pairs[N] is None
                and rd["E"] < rh["E"] - ST.PAIR_REL * abs(rh["E"])):
            h = EN.h_of(N)
            off = (np.array(rd["read"]["centroid"]) - np.array(rh["read"]["centroid"])) / h
            lines.append(dict(N=N, line=f"a hedgehog lower by {rh['E'] - rd['E']:.6g} MeV at {N} from the deformed start",
                              centroid_offset_spacings=off.tolist()))
        if pairs[N] == ST.LOWER and comp.get("words"):
            comp.setdefault("lines", []).append(f"not the lowest state found (a lower state than the hedgehog at {N})")
    return dict(rows={k: (v or {}).get("end") for k, v in rows.items()}, row_words={k: (v or {}).get("row_word") for k, v in rows.items()},
                pair_words={str(k): v for k, v in pairs.items()}, labels=labels, task_word=tw, comparison=comp,
                lowest_end={str(k): v for k, v in lowest.items()}, lines=lines, controls=states)


def words_from_end_files(kdir=KDIR):
    """Every word of the plan from the end files of the run folder."""
    rows = {rid: load_end(kdir / "rows" / rid / "end.json") for rid in ST.ROWS}
    units = {uid: load_end(kdir / "rows" / uid / "end.json") for uid in HE.UNITS}
    return words_from_records(rows, units, RAD.control_states(kdir))


# ----------------------------------------------------------------------------- control W1

W1_PLAN = dict(radius5=dict(E=MATCH, I=MATCH, rms=MATCH), radius3=dict(E=ABOVE, I=BELOW, rms=BELOW, E_fit=1453.137, I_fit=192.675, rms_fit=0.522761),
               synthetic=dict(E=BELOW))


def control_W1(out, cells=3200):
    """W1: the fit and the band rule on R3's placed fields: the ball of radius 5 (R2's profile) reads MATCHES for E,
    Ibar and rms; the ball of radius 3 (the same solve with f(3) = 0, 3200 cells) reads ABOVE for E and BELOW for Ibar
    and rms; a synthetic energy 0.1 percent below the band reads BELOW for E. The failing input: the band widened by
    5 percent (every case reads MATCHES)."""
    n = RAD.next_try(out)
    p5 = EN.control_profile("ball5")
    s_inf = RAD.solve_inf(cells)
    s3 = RAD.solve_ball(3.0, cells, s_inf)
    p3 = RAD.profile_arrays(s3)
    res = dict(id="W1", started=time.time(), plan_time=W1_PLAN, ball3=dict(reads=RAD.reads(s3), solver=s3["info"]))
    cases = {}
    for tag, prof in (("radius5", p5), ("radius3", p3)):
        rows, fits = EN.r3_reads(prof)
        ends = {N: dict(row_word=ST.HEDGEHOG, E=rows[N]["E"], I_mean=rows[N]["I_mean"], rms=rows[N]["rms"]) for N in NS}
        cw = comparison_words(ends)
        cf = comparison_words(ends, widen=0.05)
        cases[tag] = dict(fits={k: v["hat"] for k, v in cw["fits"].items()}, words=cw["words"], widened=cf["words"])
    lo = BAND["E"][0]
    syn = dict(hat=lo * (1.0 - 1e-3), b=1.0, c=0.0, asym_ratio=0.0)
    cases["synthetic"] = dict(fits=dict(E=syn["hat"]), words=dict(E=band_word("E", syn)), widened=dict(E=band_word("E", syn, widen=0.05)))
    res["cases"] = cases
    ok = all(cases[t]["words"][k] == W1_PLAN[t][k] for t in ("radius5", "radius3", "synthetic") for k in cases[t]["words"])
    res["met"] = bool(ok)
    res["fail_input"] = {t: cases[t]["widened"] for t in cases}
    res["fail_input_fails"] = bool(not all(cases[t]["widened"][k] == W1_PLAN[t][k] for t in cases for k in cases[t]["widened"]))
    res["fail_input_as_plan_says"] = bool(all(v == MATCH for t in cases for v in cases[t]["widened"].values()))
    print("W1:", {t: (c["fits"], c["words"]) for t, c in cases.items()}, "| widened 5 percent:", {t: c["widened"] for t, c in cases.items()}, flush=True)
    return RAD.finish_control(out, n, res)


CONTROLS = dict(W1=control_W1)


# ----------------------------------------------------------------------------- the script's own checks

def selftest():
    out = {}
    ok = True
    hs = [EN.h_of(N) for N in NS]

    def ends_of(hat, b, c, key="E", others=None):
        e = {}
        for N, h in zip(NS, hs):
            base = dict(row_word=ST.HEDGEHOG, E=1450.95 - 900 * h ** 2, I_mean=199.0 - 30 * h ** 2, rms=0.52515 + 0.08 * h ** 2)
            base[{"E": "E", "I": "I_mean", "rms": "rms"}[key]] = hat + b * h ** 2 + c * h ** 4
            e[N] = base
        return e

    cases = [("E", 1450.95, -900.0, 0.0, MATCH), ("E", 1451.5, -900.0, 0.0, ABOVE), ("E", 1450.40, -900.0, 0.0, BELOW),
             ("E", 1450.95, -900.0, 2e5, NOTASYM), ("I", 199.0, -30.0, 0.0, MATCH), ("I", 199.6, -30.0, 0.0, ABOVE), ("I", 198.5, -30.0, 0.0, BELOW),
             ("rms", 0.52515, 0.08, 0.0, MATCH), ("rms", 0.5260, 0.08, 0.0, ABOVE), ("rms", 0.5240, 0.08, 0.0, BELOW)]
    got = []
    for key, hat, b, c, want in cases:
        cw = comparison_words(ends_of(hat, b, c, key))
        got.append((key, hat, cw["words"][key], want, round(cw["fits"][key]["hat"], 9)))
        ok &= cw["words"][key] == want and abs(cw["fits"][key]["hat"] - hat) < 1e-8 * abs(hat)
    out["words"] = got
    e = ends_of(1450.95, -900.0, 0.0)
    e[96]["row_word"] = ST.DEFORMED
    out["not_three"] = comparison_words(e)["word"]
    ok &= comparison_words(e)["words"] == {}
    # the band's edges: inside the widening reads MATCHES, just beyond reads ABOVE / BELOW
    edge = [(band_word("E", dict(hat=1450.995 * (1 + 2.9e-4), asym_ratio=0.0)), MATCH), (band_word("E", dict(hat=1450.995 * (1 + 3.1e-4), asym_ratio=0.0)), ABOVE),
            (band_word("I", dict(hat=198.798 * (1 - 0.99e-3), asym_ratio=0.0)), MATCH), (band_word("I", dict(hat=198.798 * (1 - 1.01e-3), asym_ratio=0.0)), BELOW)]
    out["edges"] = edge
    ok &= all(a == b for a, b in edge)
    # W1's machinery on a toy profile placed at 20, 22, 24 nodes is not meaningful (the band is the continuum's); the
    # synthetic case of W1 is checked here
    syn = dict(hat=BAND["E"][0] * (1 - 1e-3), asym_ratio=0.0)
    ok &= band_word("E", syn) == BELOW and band_word("E", syn, widen=0.05) == MATCH
    # the words from records: the gates of the controls and the two lines of section 5 and section 8
    allmet = {c: dict(exists=True, met=True, tries=1) for c in RAD.CONTROL_IDS}
    hs3 = {N: dict(row_word=ST.HEDGEHOG, end="CONVERGED", E=1450.95 - 900 * h ** 2, I_mean=199.0 - 30 * h ** 2, rms=0.52515 + 0.08 * h ** 2,
                   read=dict(centroid=[0.0, 0.0, 0.0])) for N, h in zip(NS, hs)}
    rows = {f"RH-{N}": hs3[N] for N in NS}
    rows["RD-96"] = dict(hs3[96], E=hs3[96]["E"] - 0.01, read=dict(centroid=[0.5 * EN.h_of(96), 0.0, 0.0]))
    rows["RD-144"] = dict(hs3[144], row_word=ST.DEFORMED, E=hs3[144]["E"] - 0.01, read=dict(centroid=[0.0, 0.0, 0.0]))
    w = words_from_records(rows, {}, allmet)
    ok &= len(w["lines"]) == 1 and w["lines"][0]["N"] == 96 and abs(w["lines"][0]["centroid_offset_spacings"][0] - 0.5) < 1e-12
    ok &= w["pair_words"]["144"] == ST.LOWER and any("not the lowest state found" in x for x in w["comparison"].get("lines", []))
    ok &= w["comparison"]["words"]["E"] == MATCH and w["task_word"]["word"] is None
    w1 = words_from_records(rows, {}, dict(allmet, R3=dict(exists=True, met=False, tries=3)))
    ok &= w1["comparison"]["words"] == {} and w1["comparison"]["reason"] == "control R3 not met"
    out["records"] = dict(lines=w["lines"], comparison_lines=w["comparison"].get("lines"), withheld=w1["comparison"]["reason"])
    out["ok"] = bool(ok)
    print("report selftest", "PASSED" if ok else "FAILED", json.dumps(jsonable(out)), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--control")
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        r = selftest()
        if a.out:
            write_json(Path(a.out), r)
        sys.exit(0 if r["ok"] else 1)
    if a.control:
        if a.control not in CONTROLS:
            raise SystemExit(f"unknown control {a.control}")
        CONTROLS[a.control](Path(a.out) if a.out else KDIR / "controls" / a.control)
        return
    if a.words:
        w = words_from_end_files()
        if a.out:
            write_json(Path(a.out), w)
        print(json.dumps(jsonable(w), indent=1))
        return
    ap.print_help()


# ----------------------------------------------------------------------------- the record: summary, plots, local copies
# (added after the rows; reads end files, result files and stored fields only; no word, label or reader is changed)

DATA = RAD.HERE.parent / "data"
PLOTS = RAD.HERE.parent / "plots"
SUMMARY = DATA / "m5_69_summary.json"
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
CLASS_COLOR = {HE.TRANS: COLORS[0], HE.ISO: COLORS[1], HE.ROT: COLORS[5], HE.OTHER: COLORS[2]}
CLASS_MARK = {HE.TRANS: "o", HE.ISO: "s", HE.ROT: "D", HE.OTHER: "^"}
ROW_IDS = ("RH-72", "RH-96", "RH-144", "RD-96", "RD-144")
CONTROL_ORDER = ("R1", "R2", "C1", "C2", "C7", "R3", "C3", "C4", "C5", "C6", "W1", "H1", "H2", "H5", "H6")


def _r(x, n=10):
    """Round floats to n significant digits for the summary (lists and dicts recursively)."""
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{n}g}") if np.isfinite(x) else str(x)
    return x


def margins_of(units):
    """The margins m_cf and the lines of the two steps from the unit records (amendment 1 section II)."""
    ex = {N: HE.unit_extras(units.get(f"HE-RH-{N}")) for N in NS}
    sizes = {N: HE.unit_size(units.get(f"HE-RH-{N}")) for N in NS}
    out = {}
    for c, f in ((72, 96), (96, 144)):
        pc, gc, ec = ex[c]
        pf, gf, ef = ex[f]
        if None in (pc, pf, gc, gf, ec, ef):
            out[f"{c}_to_{f}"] = None
            continue
        m = 10.0 * max(pc, pf) + gc + gf + ec + ef
        rho = (c - 1) / (f - 1)
        ac, af = sizes[c], sizes[f]
        out[f"{c}_to_{f}"] = dict(margin=m, rho=rho, a_c=ac, a_f=af, terms=dict(floor_10phi=10.0 * max(pc, pf), gamma_c=gc, gamma_f=gf, eps_c=ec, eps_f=ef),
                                  down_line=(rho * ac - m) if ac is not None else None, up_line=(rho * ac + m) if ac is not None else None,
                                  zero_limit=10.0 * pf, word=HE.step_word(ac, af, rho, pc, pf, (gc, gf), (ec, ef)))
    return out


def unit_print(u):
    """The prints of a Hessian unit beside its label."""
    if u is None or u.get("status") != "RAN":
        return dict(status=(u or {}).get("status"), reason=(u or {}).get("not_run_reason"))
    runs = {}
    for k, rr in u["runs"].items():
        runs[k] = dict(end=rr["end"], iterations=rr["iterations"], solver_products=rr["solver_products"], check_products=rr["check_products"],
                       lowest=rr["lowest"], pairs=[dict(value=p["theta"], residual=p["resid"], o_t=p["o_t"], o_r=p["o_r"], cls=p["cls"]) for p in rr["pairs"]])
    neg = [dict(run=v["run"], index=v["index"], q_1e6=v["q1"], q_1e5=v["q2"], value=v["value"], rho_perp_1e6=v["rho1"], rho_perp_1e5=v["rho2"],
                o_t=v["o_t"], o_r=v["o_r"], cls=v["cls"], residual=v["resid"], gap=v["gap"], ratio=v["ratio"], o_t_lower=v["ot_lower"],
                clean=v["clean"], beyond=v["beyond"], gTv=v["gTv"], gTv_over_w2=v["gTv_over_w2"]) for v in u["negatives"]]
    return dict(status="RAN", E_check=u.get("E_check"), phi=u["phi"], nu=u["nu"], floor_10phi=u["floor_10phi"], gamma=u["gamma"], eps_N=u["eps_N"],
                g_Ginv=u["g_Ginv"], isorotation_terms_signed=u["iso_values"], centroid=u["centroid"], centroid_offset_spacings=u["centroid_offset_spacings"],
                r_E=u["r_E"], cos_tr_largest=max(u["cos_tr"]), agreement=u["agreement"], h3=dict(met=u["h3"]["met"], phi=u["h3"]["phi"], nu=u["h3"]["nu"],
                fail_input=u["h3"]["fail_input"]), h4=dict(met=u["h4"]["met"], errors=[c["error"] for c in u["h4"]["cases"]], classes=[c["cls"] for c in u["h4"]["cases"]],
                fail_input_plan=u["h4"]["fail_input"], fail_input_added=u["h4"]["fail_input_added"]), runs=runs, negatives=neg, products=u["products"],
                node_evals=u["node_evals"])


def row_print(d):
    rd = d.get("read") or {}
    rt = d.get("repeat_test") or {}
    return dict(end=d.get("end"), row_word=d.get("row_word"), seed=d.get("seed"), N=d.get("N"), h=d.get("h"), iterations=d.get("iteration"),
                restarts=d.get("restarts"), segments=[dict(k=s["k"], iterations=s["iterations"], gate=s["gate"], E_stop=s["E_stop"], message=s["message"])
                                                      for s in (d.get("continuation") or {}).get("segments", [])],
                resumes=(d.get("continuation") or {}).get("resumes"), node_evals=d.get("node_evals"), E=d.get("E"), parts=d.get("parts"), gate=d.get("gate"),
                degree=rd.get("degree"), largest_link_angle=rd.get("largest_link_angle"), B_sum=rd.get("B_sum"), rms=rd.get("rms"), centroid=rd.get("centroid"),
                centroid_spacings=rd.get("centroid_spacings"), r_E=rd.get("r_E"), inertia_eig=rd.get("inertia_eig"), I_mean=rd.get("I_mean"), spread=rd.get("spread"),
                derrick=rd.get("derrick"), DeltaN_lattice=rd.get("DeltaN"), MN_lattice=rd.get("MN"),
                repeat=dict(checks=rt.get("checks"), dE_rel=rt.get("dE_rel"), dI_rel=rt.get("dI_rel"), d_rms=rt.get("d_rms"), d_centroid=rt.get("d_centroid"),
                            d_centroid_spacings=rt.get("d_centroid_spacings"), second_end=rt.get("second_end"), second_iterations=rt.get("second_iteration")))


def control_print(cid, kdir=KDIR):
    f = kdir / "controls" / cid / "result.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    tries = sorted(p.name for p in (kdir / "controls" / cid).glob("result_try*.json"))
    keep = {k: v for k, v in d.items() if k not in ("started", "finished", "fail_input_finished", "grids", "toys", "rows", "parts", "runs", "cases")}
    if cid == "C3":
        keep["grids"] = {N: {k: dict(read=v["read"]["points"], flipped=v["flipped"]["points"]) for k, v in g.items()} for N, g in d["grids"].items()}
    if cid == "R3":
        keep["rows"] = {N: dict(E=v["E"], I_mean=v["I_mean"], rms=v["rms"]) for N, v in d["rows"].items()}
    if cid == "C6":
        keep["grids"] = {N: dict(err_spacings=v["err_spacings"], r_E=v["r_E"]) for N, v in d["grids"].items()}
    if cid in ("H1",):
        keep["runs"] = {k: dict(end=v["end"], iterations=v["iterations"], max_rel=v["max_rel"], theta=v["theta"]) for k, v in d["runs"].items()}
    if cid == "H2":
        keep["toys"] = {k: dict(dense_lowest=v["dense_lowest"][:5], n_negative=v["n_negative"], runs={t: dict(end=r["end"], max_err5=r["max_err5"]) for t, r in v["runs"].items()},
                                fail_err5=v["fail_err5"]) for k, v in d["toys"].items()}
    if cid == "H6":
        keep["parts"] = {k: dict(met=v["met"], fail_inputs_fail=v["fail_inputs_fail"]) for k, v in d["parts"].items()}
        keep["parts"]["a"]["toy"] = d["parts"]["a"]["toy"]
        keep["parts"]["b"]["axes"] = d["parts"]["b"]["axes"]
        keep["parts"]["c"]["gamma"] = d["parts"]["c"]["terms"]["gamma"]
    if cid == "W1":
        keep["cases"] = d["cases"]
    keep["tries"] = len(tries)
    return keep


EXPECTATIONS = {"XE1": "RH-96 and RH-144 read HEDGEHOG END, CONVERGED or SETTLED, within the cap", "XE2": "the pair words read SAME HEDGEHOG at 96 and 144",
                "XE3": "E MATCHES THE RADIAL HEDGEHOG; the lattice E of RH-144 between 1425 and 1436 MeV (below 1435.827)",
                "XE4": "Ibar and rms MATCH", "XE5": "the stability word STABLE ON TWO GRIDS (no negative OTHER: 85; both Hessians converged within the cap: 60)",
                "XE6": "the three translation values of HE-RH-144 smaller in magnitude than the lowest OTHER by a factor of at least 10"}


def expectations_of(rows, units, words):
    """XE1 to XE6 of section 9 read against the record (met, contradicted, not read), with the numbers."""
    out = {}
    ok1 = all(rows[r] and rows[r].get("row_word") == ST.HEDGEHOG and rows[r].get("end") in ("CONVERGED", "SETTLED") for r in ("RH-96", "RH-144"))
    out["XE1"] = dict(read="met" if ok1 else "contradicted", numbers={r: rows[r].get("end") for r in ("RH-96", "RH-144")})
    pw = words["pair_words"]
    out["XE2"] = dict(read="met" if pw.get("96") == ST.SAME and pw.get("144") == ST.SAME else "contradicted", numbers=pw)
    cw = words["comparison"].get("words", {})
    e144 = rows["RH-144"]["E"]
    if not cw:
        out["XE3"] = dict(read="not read", numbers=dict(E_144=e144))
    else:
        out["XE3"] = dict(read="met" if cw.get("E") == MATCH and 1425.0 <= e144 <= 1436.0 and e144 < 1435.827 else "contradicted",
                          numbers=dict(word=cw.get("E"), E_144=e144))
    out["XE4"] = dict(read=("not read" if not cw else "met" if cw.get("I") == MATCH and cw.get("rms") == MATCH else "contradicted"),
                      numbers=dict(I=cw.get("I"), rms=cw.get("rms")))
    tw = words["task_word"]
    negs = [v for uid in ("HE-RH-96", "HE-RH-144") for v in ((units.get(uid) or {}).get("negatives") or []) if v.get("negative")]
    conv = all(all(rr["end"] == "CONVERGED" for rr in (units.get(uid) or {}).get("runs", {}).values()) for uid in ("HE-RH-96", "HE-RH-144"))
    out["XE5"] = dict(read="met" if tw.get("word") == "STABLE ON TWO GRIDS" else "contradicted",
                      numbers=dict(word=tw.get("word"), line=tw.get("line"), sub_no_negative_OTHER=("met" if not any(v["cls"] == HE.OTHER for v in negs) else "contradicted"),
                                   sub_both_converged=("met" if conv else "contradicted")))
    u = units.get("HE-RH-144")
    if u and u.get("status") == "RAN":
        tr = [p["theta"] for rr in u["runs"].values() for p in rr["pairs"] if p["cls"] == HE.TRANS]
        lo_other = min(p["theta"] for rr in u["runs"].values() for p in rr["pairs"] if p["cls"] == HE.OTHER)
        ratio = lo_other / max(abs(t) for t in tr)
        out["XE6"] = dict(read="met" if ratio >= 10 else "contradicted", numbers=dict(largest_translation=max(abs(t) for t in tr), lowest_other=lo_other, factor=ratio))
    else:
        out["XE6"] = dict(read="not read")
    for k in out:
        out[k]["expectation"] = EXPECTATIONS[k]
    return out


def summary(kdir=KDIR, path=SUMMARY):
    """The summary JSON of the record (every number the findings' tables print)."""
    rows = {rid: load_end(kdir / "rows" / rid / "end.json") for rid in ST.ROWS}
    units = {uid: load_end(kdir / "rows" / uid / "end.json") for uid in HE.UNITS}
    words = words_from_records(rows, units, RAD.control_states(kdir))
    proj = load_end(kdir / "projection.json") or {}
    out = dict(task="M5.69", what="the record of the go of 2026-12-08 (relaxations, Hessian units, controls, words)",
               projection=dict(trimmed=proj.get("trimmed"), go_does_not_start=proj.get("go_does_not_start"), below_five_eighths_of_the_cap=bool(
                   proj.get("after", {}).get("projection_s", 1e99) <= 5 / 8 * (proj.get("cap", 0) - proj.get("go", 0)))),
               controls={c: control_print(c, kdir) for c in CONTROL_ORDER}, rows={r: row_print(rows[r]) for r in ROW_IDS if rows.get(r)},
               units={u: unit_print(units.get(u)) for u in HE.UNITS}, words=words, margins=margins_of(units),
               expectations=expectations_of(rows, units, words),
               node_evals=dict(rows={r: (rows[r] or {}).get("node_evals") for r in ROW_IDS}, units={u: (units.get(u) or {}).get("node_evals") for u in HE.UNITS}))
    out = _r(jsonable(out))
    write_json(path, out)
    print(f"summary written: {path.name}, {path.stat().st_size} bytes", flush=True)
    return out


def _field(kdir, rid, N):
    with np.load(kdir / "rows" / rid / "cont" / "end.npz", allow_pickle=False) as d:
        x = np.array(d["x"], float)
    q = np.zeros((N, N, N, 4))
    q[..., 0] = 1.0
    q[1:-1, 1:-1, 1:-1] = x.reshape(N - 2, N - 2, N - 2, 4)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def plots(kdir=KDIR, out_dir=PLOTS):
    """The four figures of the record (from the end files, the histories and the stored ends; the seeds regenerated
    from their generators)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = {rid: load_end(kdir / "rows" / rid / "end.json") for rid in ROW_IDS}
    units = {uid: load_end(kdir / "rows" / uid / "end.json") for uid in HE.UNITS}
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.5})
    # (1) the relaxation histories
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, rid in enumerate(ROW_IDS):
        hist = [json.loads(ln) for ln in (kdir / "rows" / rid / "cont" / "history.jsonl").read_text().splitlines() if ln.strip()]
        it = np.array([h["iteration"] for h in hist])
        E = np.array([h["E"] for h in hist])
        G = np.array([h["gate"] for h in hist])
        Eend = rows[rid]["E"]
        c = COLORS[i]
        ax[0].plot(it, E, color=c, label=rid)
        ax[1].semilogy(it, np.maximum(E - Eend, 1e-12), color=c, label=rid)
        ax[2].semilogy(it, G, color=c, label=rid)
        for sgm in rows[rid]["continuation"]["segments"][1:]:
            for a in ax:
                a.axvline(sgm["start_iteration"] if "start_iteration" in sgm else 0, color=c, lw=0.8, ls=":")
    ax[0].set(xlabel="iteration", ylabel="E (MeV, lattice)", title="energy")
    ax[1].set(xlabel="iteration", ylabel="E - E(end) (MeV)", title="energy above the end")
    ax[2].axhline(1e-4, color="#555555", lw=1, ls="--")
    ax[2].axhline(1e-2, color="#555555", lw=1, ls="-.")
    ax[2].set(xlabel="iteration", ylabel="G (fm$^{-2}$)", title="gate G (dashed 1e-4, dash-dot 1e-2)")
    ax[0].legend(frameon=False)
    fig.suptitle("M5.69: the five relaxations (reads every 10 iterations; dotted: restarts)")
    fig.tight_layout()
    f = out_dir / "m5_69_histories.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f)
    # (2) cross-sections through the centroid: the seed and the end, baryon density and q0
    fig, ax = plt.subplots(len(ROW_IDS), 4, figsize=(11, 13.5))
    for i, rid in enumerate(ROW_IDS):
        N = rows[rid]["N"]
        x, h = EN.grid(N)
        seed = EN.hedgehog_seed(N) if rows[rid]["seed"] == "hedgehog" else EN.deformed_seed(N)
        end = _field(kdir, rid, N)
        c = np.array(rows[rid]["read"]["centroid"])
        k = int(np.argmin(np.abs(x - c[2])))
        ext = [x[0], x[-1], x[0], x[-1]]
        for j, (q, tag) in enumerate(((seed, "seed"), (end, "end"))):
            B = np.zeros((N, N, N))
            EN._bdens(np.ascontiguousarray(q), h, B)
            B *= EN.BSIGN
            im = ax[i, j].imshow(B[:, :, k].T, origin="lower", extent=ext, cmap="Blues")
            fig.colorbar(im, ax=ax[i, j], fraction=0.046)
            ax[i, j].set_title(f"{rid} {tag}: baryon density, z = {x[k]:.3f} fm", fontsize=8)
            im = ax[i, j + 2].imshow(q[:, :, k, 0].T, origin="lower", extent=ext, cmap="RdBu", vmin=-1, vmax=1)
            fig.colorbar(im, ax=ax[i, j + 2], fraction=0.046)
            ax[i, j + 2].set_title(f"{rid} {tag}: q0, z = {x[k]:.3f} fm", fontsize=8)
        for a in ax[i]:
            a.set_xlim(-2.0, 2.0)
            a.set_ylim(-2.0, 2.0)
            a.grid(False)
            a.set_xlabel("x (fm)", fontsize=7)
            a.set_ylabel("y (fm)", fontsize=7)
    fig.suptitle("M5.69: the seed (regenerated from its generators) and the end, on the node plane nearest the end's energy centroid")
    fig.tight_layout()
    f = out_dir / "m5_69_sections.png"
    fig.savefig(f, dpi=72)
    plt.close(fig)
    files.append(f)
    # (3) the lowest 10 values of both runs of each RH unit
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for i, N in enumerate(NS):
        u = units.get(f"HE-RH-{N}")
        a = ax[i]
        if not u or u.get("status") != "RAN":
            a.set_title(f"HE-RH-{N}: not run")
            continue
        phi = u["phi"]
        for j, (tag, rr) in enumerate(sorted(u["runs"].items())):
            for p in rr["pairs"]:
                idx = rr["pairs"].index(p) + (0.18 if tag == "B" else -0.18)
                a.scatter(idx, p["theta"], color=CLASS_COLOR.get(p["cls"], "#888888"), marker=CLASS_MARK.get(p["cls"], "x"), s=36,
                          edgecolor="white", linewidth=0.8, zorder=3)
        for lev, ls, lab in ((10 * phi, "--", "+10 phi"), (-10 * phi, "--", "-10 phi"), (HE.TAU, ":", "tau")):
            a.axhline(lev, color="#555555", lw=1, ls=ls)
            a.text(9.6, lev, lab, fontsize=7, va="bottom", ha="right", color="#333333")
        a.set_yscale("symlog", linthresh=1e-9)
        a.set(xlabel="pair (run A left, run B right)", title=f"HE-RH-{N}: lowest 10 values, both runs")
    ax[0].set_ylabel("value (fm$^{-2}$, symmetric log, linear below 1e-9)")
    hs_ = [ax[0].scatter([], [], color=CLASS_COLOR[cls], marker=CLASS_MARK[cls], s=36, label=cls) for cls in (HE.TRANS, HE.ISO, HE.OTHER)]
    fig.legend(handles=hs_, frameon=False, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("M5.69: the Hessian units of the RH ends (classes marked; the levels +-10 phi and tau)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    f = out_dir / "m5_69_he_lowest.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f)
    # (4) the three-grid fits against h^2 with the box band
    ends = {N: rows[f"RH-{N}"] for N in NS}
    cw = comparison_words(ends)
    fig, axs = plt.subplots(2, 3, figsize=(13, 7.2))
    ax = axs[0]
    hs = np.array([EN.h_of(N) for N in NS])
    hh = np.linspace(0, hs[0] * 1.05, 200)
    for i, (key, lab) in enumerate((("E", "E (MeV)"), ("I", "mean moment (MeV fm$^2$)"), ("rms", "baryon rms (fm)"))):
        ft = cw["fits"][key]
        a = ax[i]
        a.axhspan(*BAND[key], color="#cccccc", alpha=0.6, lw=0, label="box band")
        a.plot(hh ** 2, ft["hat"] + ft["b"] * hh ** 2 + ft["c"] * hh ** 4, color=COLORS[0], label="fit a + b h^2 + c h^4")
        a.scatter(hs ** 2, ft["values"], color=COLORS[1], s=40, zorder=3, edgecolor="white", label="lattice ends (72, 96, 144)")
        a.scatter([0.0], [ft["hat"]], color=COLORS[0], marker="D", s=40, zorder=3, edgecolor="white", label=f"fit at h = 0: {ft['hat']:.6g}")
        a.set(xlabel="h$^2$ (fm$^2$)", ylabel=lab, title=f"{lab}: {cw['words'][key]}")
        a.title.set_fontsize(8)
        a.legend(frameon=False, fontsize=7)
        z = axs[1, i]
        lo, hi = BAND[key]
        w = WIDEN[key]
        z.axhspan(lo, hi, color="#cccccc", alpha=0.6, lw=0, label="box band")
        z.axhline(lo * (1 - w), color="#555555", lw=1, ls="--", label=f"band widened by w = {w:g}")
        z.axhline(hi * (1 + w), color="#555555", lw=1, ls="--")
        z.errorbar([0.0], [ft["hat"]], fmt="D", color=COLORS[0], label=f"fit at h = 0: {ft['hat']:.7g}")
        z.axhline(RADIAL[key], color=COLORS[5], lw=1, ls=":", label=f"radial (infinite space): {RADIAL[key]:g}")
        span = hi * (1 + w) - lo * (1 - w)
        z.set_ylim(lo * (1 - w) - 0.3 * span, hi * (1 + w) + 0.3 * span)
        z.set_xlim(-1, 1)
        z.set_xticks([])
        z.set(ylabel=lab, title=f"{lab} at h = 0 against the band")
        z.title.set_fontsize(8)
        z.legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("M5.69: the three-grid fits of the RH ends (top) and the fit at h = 0 against the box band of section 8 (bottom)")
    fig.tight_layout()
    f = out_dir / "m5_69_fits.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    files.append(f)
    for f in files:
        print(f"plot {f.name}: {f.stat().st_size} bytes", flush=True)
    return files


def copy_ends(kdir=KDIR, data=DATA):
    """The five end fields copied (not moved) into the data folder as m5_69_<row>_end.npz (local only)."""
    import shutil
    out = []
    for rid in ROW_IDS:
        src = kdir / "rows" / rid / "cont" / "end.npz"
        dst = data / f"m5_69_{rid.lower().replace('-', '_')}_end.npz"
        shutil.copy2(src, dst)
        out.append((dst.name, dst.stat().st_size))
        print(f"copied {dst.name}: {dst.stat().st_size} bytes", flush=True)
    return out


def main_record():
    """The modes added after the rows: --summary, --plots, --copy-ends."""
    ap = argparse.ArgumentParser(description="M5.69: the record of the go")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--copy-ends", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    if a.plots:
        plots()
    if a.copy_ends:
        copy_ends()


if __name__ == "__main__":
    if any(m in sys.argv for m in ("--summary", "--plots", "--copy-ends")):
        main_record()
    else:
        main()
