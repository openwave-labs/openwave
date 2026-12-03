"""M5.63 stage S at delta = 0.4: the reads of the ended rows, the reference twin, RES, the words of S.7, the read for
stage X, the prints of S40.4, the summary JSON and the plots (plan sections S40.2 to S40.7 of m5_63_task_details.md);
with --cont, the same for the optional part S40.10 (the seven rows of stage S continued).

Inputs: the end files of m5_63_s40_run.py (checkpoints/m5_63/s40/rows, .../cont); for the optional part, the ends and
reads of stage S (checkpoints/m5_63/s/, read-only) and the stored ends of part E of M5.62 at delta 0.5 (read-only).
The reads of each row are made once by m5_63_s_reads.read_row_end and kept in checkpoints/m5_63/s40/reads/<row>.json.

Outputs: data/m5_63_s40_summary.json, plots/m5_63_s40_*.png; with --cont, data/m5_63_s40_cont_summary.json and
plots/m5_63_s40_cont_*.png.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_e_seeds as SD  # noqa: E402
import m5_63_s40_reads as R40  # noqa: E402
import m5_63_s40_run as RUN40  # noqa: E402
import m5_63_s_reads as RD3  # noqa: E402
import m5_63_s_report as RP3  # noqa: E402
import m5_63_s_run as RUN3  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

RESEARCH = HERE.parent
WORK = RUN40.WORK
READS = WORK / "reads"
OUT_JSON = RESEARCH / "data" / "m5_63_s40_summary.json"
OUT_CONT = RESEARCH / "data" / "m5_63_s40_cont_summary.json"
PLOTS = RESEARCH / "plots"
END_OK = ("CONVERGED", "LOOSE", "CAPPED", "ABNORMAL")
DELTA = 0.4
SPACINGS = (0.3, 0.25)


def names40(h):
    t = RUN3.tag_h(h)
    return dict(K=f"R-K40-{t}", twin=f"R-J40-{t}", twinS=f"R-J40-{t}-S", a=f"T-J40-{t}-a", b=f"T-J40-{t}-b", I=f"R-I40-{t}")


# ----------------------------------------------------------------------------- the ends and their reads

def load_end(path_json, path_npz):
    e = json.loads(path_json.read_text()) if path_json.exists() else None
    if e is None:
        return dict(end="NOT ENDED"), None, None
    if e["end"] not in END_OK:
        return e, None, None
    z = np.load(path_npz, allow_pickle=False)
    return e, np.asarray(z["m6"], float), np.asarray(z["x"], float)


def reads_of(name, m6, x, delta, wdelta):
    f = READS / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = RD3.jsonable(RD3.read_row_end(m6, x, delta, wdelta))
    READS.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r) + "\n")
    return r


def seg_print(e):
    return [dict(k=s["k"], kind=s["kind"], iterations=s["iterations"], end_iteration=s["end_iteration"], message=s["message"], gate=s["gate"],
                 U_stop=s["U_stop"], U_first=s.get("U_first"), s4_word=s.get("s4_word"), restart_moved=s.get("restart_moved"),
                 U_first_equals_previous_stop=s.get("U_first_equals_previous_stop"),
                 reads=[dict(pieces=p["pieces"], classes=p["classes"], core=p["core"]) for p in (s.get("reads") or [])])
            for s in e.get("segments", [])]


def row_record(name, e, rd, h, role):
    rec = dict(role=role, h=h, end=e["end"], gate=e.get("gate"), iteration=e.get("iteration"), restarts=e.get("restarts"),
               restart_moved=e.get("restart_moved"), restart_moved_at=e.get("restart_moved_at"), segment1_s4_word=e.get("segment1_s4_word"),
               evaluations=e.get("evaluations"), message=e.get("message"), U=e.get("U"), per_length=(e.get("energy") or {}).get("per_length"),
               U_seed=e.get("U_seed"), gate_seed=e.get("gate_seed"), esym_seed=e.get("esym_seed"), esym_end=e.get("esym_end"),
               esym_log=e.get("esym_log"), symmetry=e.get("symmetry"), resumes=e.get("resumes"), end_file=e.get("end_file"),
               reason=e.get("reason"), segments=seg_print(e))
    if rd is not None:
        rec["planes"] = [RP3.plane_print(p) for p in rd["reader_k"]]
        rec["l_axis"] = RP3.l_print(rd["l_axis"], h)
        if "l_core" in rd:
            rec["l_core"] = dict(center=rd["l_core"]["center"], **RP3.l_print(rd["l_core"], h))
        rec["print_j"] = RP3.j_print(rd["print_j"])
        rec["gap_profile_axis"] = rd["l_axis"]["profile"]
        rec["esym_end_read"] = rd["esym"]
    return rec


def res_info(rec, rd):
    if rd is None:
        return dict(end=rec["end"], flagged=bool(rec.get("restart_moved")), planes=[{}], r_c=None)
    return dict(end=rec["end"], flagged=bool(rec.get("restart_moved")), planes=rd["reader_k"], r_c=rd["l_axis"]["r_c"])


def word_row(rec, rd, esym_seed, res, ref_ok):
    """The word of one row T: S.7 (word_T at its end word, RES taken as met) plus the reasons of the addition: RESTART
    MOVED, RES not met or not read, TWIN NOT SYMMETRIC; CUT reads no label (cap)."""
    if rec["end"] == "CUT":
        return dict(word=None, reasons=["CUT (cap)"], piece_class=None, end="CUT")
    if rd is None:
        return dict(word=None, reasons=[rec["end"]], piece_class=None, end=rec["end"])
    word, why, pc = RD3.word_T(rd["reader_k"], rec["esym_end"], esym_seed, rec["end"], True)
    why = list(why)
    if rec.get("restart_moved"):
        why.append("RESTART MOVED")
    if not ref_ok:
        why.append("TWIN NOT SYMMETRIC")
    elif res["state"] != "met":
        why.append(res["reason"] if res.get("reason") else "UNRESOLVED")
    if why:
        return dict(word=None, reasons=why, piece_class=None, end=rec["end"], esym_ratio=rec["esym_end"] / esym_seed)
    return dict(word=word, reasons=[], piece_class=pc, end=rec["end"], esym_ratio=rec["esym_end"] / esym_seed)


def stage_x_read(ta, tb, ref, ref_name):
    if ref is None:
        return dict(read="not read", reason="TWIN NOT SYMMETRIC")
    ends = dict(a=ta["end"], b=tb["end"], reference=ref["end"])
    if any(v == "CUT" for v in ends.values()):
        return dict(read="not read", reason="cap", ends=ends)
    if not all(v == "CONVERGED" for v in ends.values()):
        return dict(read="not read", reason="not all CONVERGED", ends=ends)
    dU = [(t["U"] - ref["U"]) / ref["U"] for t in (ta, tb)]
    yes = all(v < -1e-6 for v in dU)
    return dict(read="YES" if yes else "NO", dU_rel=dU, reference=ref_name, ends=ends)


def main_rows():
    rows, reads, fields = {}, {}, {}
    for h in SPACINGS:
        for role, nm in names40(h).items():
            e, m6, x = load_end(RUN40.ROWS_DIR / f"{nm}.end.json", RUN40.ROWS_DIR / nm / "end.npz")
            rd = reads_of(nm, m6, x, DELTA, DELTA) if m6 is not None else None
            rows[nm] = row_record(nm, e, rd, h, role)
            reads[nm] = rd
            if m6 is not None:
                fields[nm] = (m6, x)
            print(nm, e["end"], e.get("gate"), flush=True)
    out = dict(delta=DELTA, rows=rows, groups=[])
    for h in SPACINGS:
        nm = names40(h)
        g = dict(h=h, rows=nm)
        # the reference twin (S40.2)
        tests = {}
        for key in ("twin", "twinS"):
            r = rows[nm[key]]
            if r["end"] == "CUT":
                tests[key] = dict(passed=False, reasons=["CUT (cap)"])
            elif reads[nm[key]] is None:
                tests[key] = dict(passed=False, reasons=[f"end {r['end']}"])
            else:
                tests[key] = R40.twin_test(r["end"], bool(r.get("restart_moved")), reads[nm[key]]["reader_k"], r["esym_end"])
        ref_key = "twin" if tests["twin"]["passed"] else ("twinS" if tests["twinS"]["passed"] else None)
        g["twin_tests"] = tests
        g["reference"] = nm[ref_key] if ref_key else None
        ref = rows[nm[ref_key]] if ref_key else None
        k = rows[nm["K"]]
        if ref_key is None:
            res = dict(state="not read", reason="TWIN NOT SYMMETRIC")
        else:
            res = R40.res40(res_info(ref, reads[nm[ref_key]]), res_info(k, reads[nm["K"]]), h)
        g["RES"] = res
        for key in ("twin", "twinS", "K", "I"):
            r = rows[nm[key]]
            if "l_axis" in r:
                g.setdefault("radii", {})[key] = dict(r_c=r["l_axis"]["r_c"], r_c_over_h=r["l_axis"]["r_c_over_h"], R_in=r["l_axis"]["R_in"],
                                                      R_out=r["l_axis"]["R_out"], band_width_over_2h=r["l_axis"]["band_width_over_2h"], end=r["end"])
        eseed = {s: rows[nm[s]]["esym_seed"] for s in ("a", "b")}
        g["sizes"] = {}
        for s in ("a", "b"):
            t = rows[nm[s]]
            w = word_row(t, reads[nm[s]], eseed[s], res, ref_key is not None)
            if ref is not None and t.get("U") is not None and ref.get("U") is not None:
                w["dU_rel"] = (t["U"] - ref["U"]) / ref["U"]
                w["dU_per_length_rel"] = (t["per_length"] - ref["per_length"]) / ref["per_length"]
            g["sizes"][s] = w
        g["word"] = RP3.combine(g["sizes"]["a"], g["sizes"]["b"])
        g["for_stage_X"] = stage_x_read(rows[nm["a"]], rows[nm["b"]], ref, g["reference"])
        # the prints of S40.4
        tS, tw = rows[nm["twinS"]], rows[nm["twin"]]
        pr = dict(symmetry=tS.get("symmetry"))
        if tS.get("U") is not None and tw.get("U") is not None:
            pr["U_twinS_vs_twin_rel"] = (tS["U"] - tw["U"]) / tw["U"]
            pr["within_1e-6"] = bool(abs(pr["U_twinS_vs_twin_rel"]) <= 1e-6)
        if tS.get("U") is not None:
            pr["U_rows_T_vs_twinS_rel"] = {s: ((rows[nm[s]]["U"] - tS["U"]) / tS["U"] if rows[nm[s]].get("U") is not None else None) for s in ("a", "b")}
        g["prints_S40_4"] = pr
        out["groups"].append(g)
    ws = [g["word"] for g in out["groups"]]
    agree = ws[0]["word"] is not None and ws[0]["word"] == ws[1]["word"] and ws[0]["piece_class"] == ws[1]["piece_class"]
    out["word_at_delta"] = dict(word=ws[0]["word"] if agree else None, piece_class=ws[0]["piece_class"] if agree else None,
                                spacings=[(w["word"], w["piece_class"], w.get("reason")) for w in ws],
                                reason=None if agree else "the two spacings do not agree or a spacing reads no label")
    G = out["groups"]
    allrows = [rows[n] for h in SPACINGS for n in names40(h).values()]
    out["expectations"] = dict(
        EX12=dict(expectation="RES is met at both spacings at delta 0.4", outcome=[g["RES"]["state"] for g in G], met=all(g["RES"]["state"] == "met" for g in G)),
        EX13=dict(expectation="the word at delta 0.4 is PIECE LEFT, I", outcome=[out["word_at_delta"]["word"], out["word_at_delta"]["piece_class"]],
                  met=out["word_at_delta"]["word"] == "PIECE LEFT" and out["word_at_delta"]["piece_class"] == "I"),
        EX14=dict(expectation="all twelve rows end CONVERGED, none flagged RESTART MOVED", outcome=[(r["end"], bool(r.get("restart_moved"))) for r in allrows],
                  met=all(r["end"] == "CONVERGED" and not r.get("restart_moved") for r in allrows)),
        EX15=dict(expectation="R-J40 is the reference at both spacings, with U within 1e-6 relative of R-J40-S",
                  outcome=[(g["reference"], g["prints_S40_4"].get("U_twinS_vs_twin_rel")) for g in G],
                  met=all(g["reference"] == g["rows"]["twin"] and g["prints_S40_4"].get("within_1e-6") for g in G)),
        EX16=dict(expectation="the read for stage X is YES at both spacings", outcome=[g["for_stage_X"]["read"] for g in G],
                  met=all(g["for_stage_X"]["read"] == "YES" for g in G)))
    ctl = {}
    for f in ("selftest_try1.json", "cr_try1.json", "selftest_try2.json", "cr_try2.json", "selftest_try3.json", "cr_try3.json"):
        p = WORK / "controls" / f
        if p.exists():
            ctl[f[:-5]] = json.loads(p.read_text())["summary"]
    out["controls"] = ctl
    OUT_JSON.write_text(json.dumps(RD3.jsonable(out), indent=1) + "\n")
    print("summary", OUT_JSON.name, OUT_JSON.stat().st_size, "bytes")
    plots40(out, fields)
    return out


# ----------------------------------------------------------------------------- the optional part (S40.10)

CONT_GROUPS = [(0.5, 0.375), (0.32, 0.3), (0.32, 0.25)]


def stage_s_row(name):
    """A row of stage S, unchanged: its end, its reads (stage S's own), as stage S's report recorded them."""
    if name in RUN3.STORED:
        info, m6, x = RP3.stored_end(name)
        rd = json.loads((RUN3.WORK / "reads" / f"{name}.json").read_text())
        return info, rd, m6, x
    e = RUN3.read_end(name)
    rd = json.loads((RUN3.WORK / "reads" / f"{name}.json").read_text())
    z = np.load(RUN3.ROWS_DIR / name / "end.npz", allow_pickle=False)
    return e, rd, np.asarray(z["m6"], float), np.asarray(z["x"], float)


def main_cont():
    summ_s = json.loads((RESEARCH / "data" / "m5_63_s_summary.json").read_text())
    out = dict(note="the optional part of S40.10: the seven LOOSE rows of stage S continued under S40.3; not blind", rows={}, groups=[])
    cont, creads, fields = {}, {}, {}
    for nm in RUN40.CONT_ROWS:
        cn = f"C-{nm}"
        e, m6, x = load_end(RUN40.CONT_DIR / f"{cn}.end.json", RUN40.CONT_DIR / cn / "end.npz")
        spec = RUN3.ROWS[nm]
        rd = reads_of(cn, m6, x, spec["delta"], spec["delta"]) if m6 is not None else None
        rec = row_record(cn, e, rd, spec["h"], "continued")
        se = RUN3.read_end(nm)
        rec["stage_s"] = dict(end=se["end"], iteration=se["iteration"], gate=se["gate"], U=se["U"], esym_seed=se.get("esym_seed"), esym_end=se.get("esym_end"))
        rec["esym_seed_stage_s"] = se.get("esym_seed")
        if rec.get("U") is not None:
            rec["U_change_from_stage_s_rel"] = (rec["U"] - se["U"]) / se["U"]
        cont[nm] = rec
        creads[nm] = rd
        if m6 is not None:
            fields[cn] = (m6, x)
        print(cn, e["end"], e.get("gate"), flush=True)
    out["rows"] = {f"C-{k}": v for k, v in cont.items()}
    for d, h in CONT_GROUPS:
        nm = RP3.names(d, h)
        g = dict(delta=d, h=h, rows=nm)
        sg = [q for q in summ_s["groups"] if q["delta"] == d and q["h"] == h][0]
        g["stage_s_word"] = sg["word"]
        g["stage_s_for_stage_X"] = sg["for_stage_X"]
        # the rows of the group: continued if in CONT_ROWS, else stage S's own
        ents = {}
        for key in ("twin", "K", "a", "b"):
            r = nm[key]
            if r in cont:
                ents[key] = dict(name=f"C-{r}", rec=cont[r], rd=creads[r], esym_seed=cont[r]["esym_seed_stage_s"], continued=True)
            else:
                info, rd, _, _ = stage_s_row(r)
                rec = dict(end=info["end"], gate=info.get("gate"), U=info.get("U"), per_length=(info.get("energy") or {}).get("per_length"),
                           esym_end=info.get("esym_end"), restart_moved=False)
                ents[key] = dict(name=r, rec=rec, rd=rd, esym_seed=info.get("esym_seed"), continued=False)
        tw = ents["twin"]
        if d == 0.32:
            bar = 0.1 * RD3.esym(S.row_seed(S.grid(h), d, "J", 0.1))
            t = R40.twin_test(tw["rec"]["end"], bool(tw["rec"].get("restart_moved")), tw["rd"]["reader_k"], tw["rec"]["esym_end"], bar=bar) if tw["rd"] else dict(passed=False, reasons=[tw["rec"]["end"]])
            g["twin_test"] = t
            ref_ok = t["passed"]
            res = (R40.res40(res_info(tw["rec"], tw["rd"]), res_info(ents["K"]["rec"], ents["K"]["rd"]), h) if ref_ok
                   else dict(state="not read", reason="TWIN NOT SYMMETRIC"))
        else:
            # delta 0.5: RES of stage S stands (S40.10: it could not change); the twin is the stored end of part E
            ref_ok = True
            res = dict(state="met" if sg["RES"]["met"] else "not met", reason=None, from_stage_s=True)
            g["twin_test"] = R40.twin_test(tw["rec"]["end"], False, tw["rd"]["reader_k"], tw["rec"]["esym_end"],
                                           bar=0.1 * RD3.esym(S.row_seed(S.grid(h), d, "J", 0.1)))
        g["RES"] = res
        g["radii"] = {key: dict(r_c=ents[key]["rd"]["l_axis"]["r_c"], r_c_over_h=ents[key]["rd"]["l_axis"]["r_c"] / h, end=ents[key]["rec"]["end"],
                                R_in=ents[key]["rd"]["l_axis"]["R_in"], R_out=ents[key]["rd"]["l_axis"]["R_out"])
                      for key in ("twin", "K") if ents[key]["rd"] is not None}
        g["sizes"] = {}
        for s in ("a", "b"):
            en = ents[s]
            if en["continued"]:
                w = word_row(en["rec"], en["rd"], en["esym_seed"], res, ref_ok)
            else:
                w = dict(sg["sizes"][s], unchanged_from_stage_s=True)
            w["row"] = en["name"]
            if en["rec"].get("U") is not None and tw["rec"].get("U") is not None:
                w["dU_rel"] = (en["rec"]["U"] - tw["rec"]["U"]) / tw["rec"]["U"]
                w["dU_per_length_rel"] = (en["rec"]["per_length"] - tw["rec"]["per_length"]) / tw["rec"]["per_length"]
            g["sizes"][s] = w
        g["word"] = RP3.combine(g["sizes"]["a"], g["sizes"]["b"])
        refrec = tw["rec"] if ref_ok else None
        g["for_stage_X"] = stage_x_read(ents["a"]["rec"], ents["b"]["rec"], refrec, tw["name"])
        out["groups"].append(g)
    # the words at each delta: delta 0.5 with the word of (0.5, 0.5) from stage S, unchanged
    s50 = [q for q in summ_s["groups"] if q["delta"] == 0.5 and q["h"] == 0.5][0]["word"]
    wd = {}
    for d, pair in ((0.5, [s50, out["groups"][0]["word"]]), (0.32, [out["groups"][1]["word"], out["groups"][2]["word"]])):
        agree = pair[0]["word"] is not None and pair[0]["word"] == pair[1]["word"] and pair[0]["piece_class"] == pair[1]["piece_class"]
        wd[str(d)] = dict(word=pair[0]["word"] if agree else None, piece_class=pair[0]["piece_class"] if agree else None,
                          spacings=[(w["word"], w["piece_class"]) for w in pair], stage_s_word=summ_s["word_at_delta"][str(d)])
    out["word_at_delta"] = wd
    out["expectations"] = dict(EX17=dict(expectation="all seven continued rows end CONVERGED", outcome={k: v["end"] for k, v in out["rows"].items()},
                                         met=all(v["end"] == "CONVERGED" for v in out["rows"].values())))
    OUT_CONT.write_text(json.dumps(RD3.jsonable(out), indent=1) + "\n")
    print("summary", OUT_CONT.name, OUT_CONT.stat().st_size, "bytes")
    plots_cont(out, fields)
    return out


# ----------------------------------------------------------------------------- plots

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def cross_figure(plt, panels, x, gs, title, fname, LIM=7.5):
    idx = RD3.plane_indices(x)
    fig, axs = plt.subplots(len(panels), 6, figsize=(17, 2.9 * len(panels)), constrained_layout=True)
    ext = [x[0], x[-1], x[0], x[-1]]
    im = None
    for i, (lab, m6, rec) in enumerate(panels):
        for j in range(6):
            ax = axs[i, j]
            ax.set_xlim(-LIM, LIM)
            ax.set_ylim(-LIM, LIM)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            if m6 is None:
                ax.text(0, 0, "no end field", ha="center", va="center", fontsize=8)
                continue
            if j < 5:
                p6 = np.asarray(m6[idx[j]], float)
                least, upper, _ = RD3.node_gaps(p6)
                im = ax.imshow(least.T, origin="lower", extent=ext, cmap="Blues_r", vmin=0, vmax=2 * gs, interpolation="nearest")
                ax.contour(x, x, least.T, levels=[gs], colors="white", linewidths=0.8)
                ax.contour(x, x, np.where(least < gs, upper, 9).T, levels=[gs], colors="black", linewidths=0.7, linestyles="dashed")
                if rec is not None and "planes" in rec:
                    for q in rec["planes"][j]["candidates"]:
                        ax.plot(*q["centroid"], marker="o", ms=6, mfc="none", mec="#c2410c" if q["piece"] else "#6b7280", mew=1.4)
                ax.set_title(f"x = {x[idx[j]]:.3g}" if i == 0 else "", fontsize=8)
            elif "K line" in lab or "I line" in lab:
                ax.text(0, 0, "the symmetry of e_sym\nis the J line's", ha="center", va="center", fontsize=8)
            else:
                dm = RP3.defect_map(np.asarray(m6[idx[0]], float))
                im2 = ax.imshow(dm.T, origin="lower", extent=ext, cmap="Oranges", vmin=0, interpolation="nearest")
                fig.colorbar(im2, ax=ax, shrink=0.8).ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title("J-symmetry defect per node, x = 0", fontsize=8)
        axs[i, 0].set_ylabel(lab, fontsize=8)
    if im is not None:
        fig.colorbar(im, ax=axs[:, :5], shrink=0.5, label="least gap (white: g*; dashed black: K-kind edge)")
    fig.suptitle(title, fontsize=10)
    fig.savefig(PLOTS / fname, dpi=60)
    plt.close(fig)


def plots40(out, fields):
    plt = _style()
    PLOTS.mkdir(parents=True, exist_ok=True)
    gs = RD3.gstar(DELTA)
    for h in SPACINGS:
        nm = names40(h)
        x = S.grid(h)
        panels = [("seed, eps 0.3", S.row_seed(x, DELTA, "J", 0.3), None)]
        for key, lab in (("a", "eps 0.1"), ("b", "eps 0.3"), ("twin", "twin"), ("twinS", "twin, isometric step"), ("K", "K line"), ("I", "I line")):
            r = nm[key]
            rec = out["rows"][r]
            panels.append((f"{r} ({lab}): {rec['end']}", fields[r][0] if r in fields else None, rec))
        cross_figure(plt, panels, x, gs, f"delta = 0.4, spacing {h}: the least gap in the five planes of reader (k) (y right, z up); open circles: candidates (orange: a piece)",
                     f"m5_63_s40_cross_{RUN3.tag_h(h)}.png")
    # e_sym against the iteration
    colors = {"a": "#2563eb", "b": "#93c5fd", "twin": "#c2410c", "twinS": "#16a34a"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    for h, ls in zip(SPACINGS, ("solid", "dashed")):
        nm = names40(h)
        for s in ("a", "b"):
            r = out["rows"][nm[s]]
            if r.get("esym_log"):
                it = [0] + [q[0] for q in r["esym_log"]]
                ev = [r["esym_seed"]] + [q[1] for q in r["esym_log"]]
                axs[0].plot(it, np.array(ev) / r["esym_seed"], color=colors[s], ls=ls, lw=2, label=f"{nm[s]}")
        for s in ("twin", "twinS"):
            r = out["rows"][nm[s]]
            if r.get("esym_log"):
                it = [q[0] for q in r["esym_log"]]
                ev = [max(q[1], 1e-17) for q in r["esym_log"]]
                axs[1].plot(it, ev, color=colors[s], ls=ls, lw=2, label=f"{nm[s]}")
    axs[0].axhline(0.1, color="#6b7280", lw=1, ls="dotted")
    axs[0].text(0, 0.1, " 0.1 of the seed (SYMMETRIC HELD)", va="bottom", fontsize=8)
    axs[0].set_ylabel("e_sym over its value on the row's seed")
    axs[1].axhline(R40.TWIN_BAR, color="#6b7280", lw=1, ls="dotted")
    axs[1].text(0, R40.TWIN_BAR, " 0.0060 (the twin test)", va="bottom", fontsize=8)
    axs[1].axhline(1e-8, color="#9ca3af", lw=1, ls="dotted")
    axs[1].text(400, 1e-8, " 1e-8 (SYMMETRY KEPT)", va="bottom", fontsize=8)
    axs[1].set_ylabel("e_sym")
    for ax, t in zip(axs, ("rows T (solid: spacing 0.3, dashed: 0.25)", "twins: six components and isometric step")):
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.savefig(PLOTS / "m5_63_s40_esym.png", dpi=80)
    plt.close(fig)
    # the gap profiles of reader (l)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    rad = RD3.RC_RADII[::5]
    for k, h in enumerate(SPACINGS):
        ax = axs[k]
        nm = names40(h)
        for key, col, lab in (("twin", "#2563eb", "twin (J)"), ("twinS", "#16a34a", "twin, isometric step"), ("K", "#c2410c", "K line"), ("I", "#7c3aed", "I line")):
            r = out["rows"][nm[key]]
            if r.get("gap_profile_axis"):
                ax.plot(rad[:len(r["gap_profile_axis"])], r["gap_profile_axis"], color=col, lw=2, label=lab, ls="dashed" if key == "twinS" else "solid")
        ax.axhline(RD3.gstar(DELTA), color="black", lw=1)
        ax.axvline(h, color="#6b7280", lw=1, ls="dotted")
        ax.set_title(f"delta 0.4, spacing {h} (dotted: r = h)", fontsize=9)
        ax.set_xlabel("radius about the box axis, plane x = 0")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    axs[0].set_ylabel("azimuthal mean of the least gap")
    fig.savefig(PLOTS / "m5_63_s40_gap_profiles.png", dpi=80)
    plt.close(fig)
    for f in sorted(PLOTS.glob("m5_63_s40_*.png")):
        print(f.name, f.stat().st_size)


def plots_cont(out, fields):
    plt = _style()
    for d, hs in ((0.5, (0.375,)), (0.32, (0.3, 0.25))):
        panels = []
        x = None
        for h in hs:
            x = S.grid(h)
            for nm in RUN40.CONT_ROWS:
                spec = RUN3.ROWS[nm]
                if spec["delta"] != d or spec["h"] != h:
                    continue
                cn = f"C-{nm}"
                rec = out["rows"][cn]
                panels.append((f"{cn}: {rec['end']}", fields[cn][0] if cn in fields else None, rec))
        if d == 0.32:
            # two spacings in one figure: draw them separately to keep each grid's axis
            for h in hs:
                x = S.grid(h)
                sub = [p for p in panels if RUN3.ROWS[p[0].split(": ")[0][2:]]["h"] == h]
                z = np.load(RUN3.ROWS_DIR / f"T-J32-{RUN3.tag_h(h)}-a" / "end.npz", allow_pickle=False)
                sub = [(f"T-J32-{RUN3.tag_h(h)}-a, stage S end (the start)", np.asarray(z["m6"], float), None)] + sub
                cross_figure(plt, sub, x, RD3.gstar(d), f"Continued rows, delta = {d}, spacing {h}: the least gap in the five planes of reader (k)",
                             f"m5_63_s40_cont_cross_32_{RUN3.tag_h(h)}.png")
        else:
            z = np.load(RUN3.ROWS_DIR / "T-J50-0375-b" / "end.npz", allow_pickle=False)
            sub = [("T-J50-0375-b, stage S end (the start)", np.asarray(z["m6"], float), None)] + panels
            cross_figure(plt, sub, x, RD3.gstar(d), f"Continued row, delta = {d}, spacing 0.375: the least gap in the five planes of reader (k)",
                         "m5_63_s40_cont_cross_50_0375.png")
    for f in sorted(PLOTS.glob("m5_63_s40_cont_*.png")):
        print(f.name, f.stat().st_size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cont", action="store_true")
    a = ap.parse_args()
    if a.cont:
        main_cont()
    else:
        main_rows()


if __name__ == "__main__":
    main()
