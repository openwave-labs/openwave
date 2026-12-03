"""M5.63 stage S: the reads of the ended rows, RES, the words of S.7, the prints, the summary JSON and the plots
(plan sections S.3, S.6, S.7 of m5_63_task_details.md).

Inputs: the end files of the rows of m5_63_s_run.py (checkpoints/m5_63/s/rows), and the stored end fields of part E
of M5.62 at delta = 0.5 (checkpoints/m5_62/e/rows/R-J50-*, R-K50-*; read-only). The reads of each row are made once
by m5_63_s_reads.read_row_end and kept in checkpoints/m5_63/s/reads/<row>.json; a later run reuses them.

Outputs: data/m5_63_s_summary.json, plots/m5_63_s_*.png.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_42_eq42 as Q  # noqa: E402
import m5_62_e_seeds as SD  # noqa: E402
import m5_63_s_reads as RD3  # noqa: E402
import m5_63_s_run as RUN3  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

RESEARCH = HERE.parent
WORK = RUN3.WORK
READS = WORK / "reads"
OUT_JSON = RESEARCH / "data" / "m5_63_s_summary.json"
PLOTS = RESEARCH / "plots"
GROUPS = [(0.5, 0.5), (0.5, 0.375), (0.32, 0.3), (0.32, 0.25)]
END_OK = ("CONVERGED", "LOOSE", "CAPPED", "ABNORMAL")


def dname(d):
    return "50" if d == 0.5 else "32"


def names(d, h):
    t = RUN3.tag_h(h)
    return dict(twin=f"R-J{dname(d)}-{t}", K=f"R-K{dname(d)}-{t}", a=f"T-J{dname(d)}-{t}-a", b=f"T-J{dname(d)}-{t}-b")


# ----------------------------------------------------------------------------- the ends

def stored_end(name):
    """A stored end of part E at delta 0.5: the field, and its gate, U and energy per length recomputed here."""
    z = np.load(RUN3.STORED_DIR / name / "end.npz", allow_pickle=False)
    m6, x = np.asarray(z["m6"], float), np.asarray(z["x"], float)
    e = json.loads((RUN3.STORED_DIR / f"{name}.end.json").read_text())
    N = len(x)
    mod = Q.Model(N, float(x[-1]), delta=0.5, L1=RUN3.L1)
    p = mod.evaluate(m6, 0.0, need_grad=True, need_I=False)
    gate = float(np.abs(p["grad"]).max() / mod.h ** 3)
    end = "CONVERGED" if gate <= RUN3.GATE_CONVERGED else ("LOOSE" if gate <= RUN3.GATE_LOOSE else "ABNORMAL")
    info = dict(row=name, stored=True, N=N, end=end, gate=gate, gate_part_e=e.get("gate"), iteration=e.get("iteration"), message=e.get("message"),
                U=float(p["U"]), U_part_e=e.get("U"), energy=RUN3.energy_line(mod, m6), esym_end=RD3.esym(m6),
                end_file=f"checkpoints/m5_62/e/rows/{name}/end.npz")
    return info, m6, x


def run_end(name):
    e = RUN3.read_end(name)
    if e is None:
        return dict(row=name, end="NOT ENDED"), None, None
    if e["end"] not in END_OK:
        return e, None, None
    z = np.load(RUN3.ROWS_DIR / name / "end.npz", allow_pickle=False)
    return e, np.asarray(z["m6"], float), np.asarray(z["x"], float)


def load(name):
    return stored_end(name) if name in RUN3.STORED else run_end(name)


def reads_of(name, m6, x, delta):
    f = READS / f"{name}.json"
    if f.exists():
        return json.loads(f.read_text())
    r = RD3.jsonable(RD3.read_row_end(m6, x, delta))
    READS.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(r) + "\n")
    return r


# ----------------------------------------------------------------------------- the words

def plane_print(p):
    core = p.get("core") or {}
    return dict(plane=p["plane"], core_distance_from_axis=core.get("distance_from_axis"), core_moved=core.get("moved"),
                core_nodes=core.get("nodes"), core_K_kind_nodes=core.get("K_kind_nodes"), core_rule=p.get("core_rule"), rings=len(p.get("rings", [])),
                candidates=[dict(distance_from_core=q["distance_from_core"], cls=q["cls"], enclosed=q["enclosed"], piece=q["piece"],
                                 nodes=q["nodes"], K_kind_nodes=q["K_kind_nodes"], in_window=q["in_window"], ring_clear=q["ring_clear"],
                                 centroid=q["centroid"]) for q in p.get("candidates", [])],
                pieces=p["pieces"], whole=dict(cls=p["whole"]["cls"], valid=p["whole"].get("valid"), radius=p["whole"].get("radius")))


def l_print(l, h):
    w = (l["R_out"] - l["R_in"]) / (2 * h) if (l.get("R_in") is not None and l.get("R_out") is not None) else None
    return dict(r_c=l["r_c"], R_in=l["R_in"], R_out=l["R_out"], bands=l["bands"], band_width_over_2h=w, r_c_over_h=(l["r_c"] / h if l["r_c"] is not None else None))


def j_print(pj):
    return [dict(plane=q["plane"], clusters=[dict(centroid=c["centroid"], nodes=c["nodes"], K_kind_nodes=c["K_kind_nodes"], holonomy=c["holonomy"],
                                                  circles=[(z.get("radius"), z.get("cls") if z.get("drawn") else "not drawn") for z in c["circles"]])
                                         for c in q["clusters"]]) for q in pj]


def combine(wa, wb):
    """The word at a delta and spacing from the words of the two sizes (S.7)."""
    if wa["word"] == "PIECE LEFT" and wb["word"] == "PIECE LEFT" and wa["piece_class"] == wb["piece_class"]:
        return dict(word="PIECE LEFT", piece_class=wa["piece_class"], reason=None)
    if wa["word"] == "SYMMETRIC HELD" and wb["word"] == "SYMMETRIC HELD":
        return dict(word="SYMMETRIC HELD", piece_class=None, reason=None)
    if any(w["end"] == "CUT" for w in (wa, wb)):
        return dict(word=None, piece_class=None, reason="cap")
    held = [f"{k}: {', '.join(w['reasons'])}" for k, w in (("eps 0.1", wa), ("eps 0.3", wb)) if w["word"] is None]
    if held:
        return dict(word=None, piece_class=None, reason="a size reads no label (" + "; ".join(held) + ")")
    return dict(word=None, piece_class=None, reason="TILT-DEPENDENT")


def main():
    rows, fields = {}, {}
    for d, h in GROUPS:
        for k, nm in names(d, h).items():
            info, m6, x = load(nm)
            rows[nm] = dict(info=info, delta=d, h=h, role=k)
            if m6 is not None:
                fields[nm] = (m6, x)
                rows[nm]["reads"] = reads_of(nm, m6, x, d)
            print(nm, info["end"], info.get("gate"), flush=True)
    out = dict(groups=[], rows={})
    for nm, r in rows.items():
        info, rd = r["info"], r.get("reads")
        rec = dict(delta=r["delta"], h=r["h"], role=r["role"], stored=bool(info.get("stored")), end=info["end"], gate=info.get("gate"),
                   iteration=info.get("iteration"), evaluations=info.get("evaluations"), message=info.get("message"), U=info.get("U"),
                   per_length=(info.get("energy") or {}).get("per_length"), U_seed=info.get("U_seed"), esym_seed=info.get("esym_seed"),
                   esym_end=info.get("esym_end"), esym_log=info.get("esym_log"), end_file=info.get("end_file"), reason=info.get("reason"))
        if rd is not None:
            rec["planes"] = [plane_print(p) for p in rd["reader_k"]]
            rec["l_axis"] = l_print(rd["l_axis"], r["h"])
            if "l_core" in rd:
                rec["l_core"] = dict(center=rd["l_core"]["center"], **l_print(rd["l_core"], r["h"]))
            rec["print_j"] = j_print(rd["print_j"])
            rec["gap_profile_axis"] = rd["l_axis"]["profile"]
        out["rows"][nm] = rec
    for d, h in GROUPS:
        nm = names(d, h)
        tw, kk = out["rows"][nm["twin"]], out["rows"][nm["K"]]
        both_conv = tw["end"] == "CONVERGED" and kk["end"] == "CONVERGED"
        rct = tw.get("l_axis", {}).get("r_c")
        rck = kk.get("l_axis", {}).get("r_c")
        # RES by the letter of S.3 (r_c >= h on both), the ends of the twin and the K line stated beside it; the
        # stricter reading first applied (both CONVERGED) is kept as a print (findings S.16, item 11)
        res = RD3.res_met(rct, rck, h)
        g = dict(delta=d, h=h, rows=nm, RES=dict(met=res, r_c_twin=rct, r_c_K=rck, twin_end=tw["end"], K_end=kk["end"],
                                                 stricter_reading_first_applied=bool(both_conv and res)), sizes={})
        for sz in ("a", "b"):
            t = out["rows"][nm[sz]]
            rd = rows[nm[sz]].get("reads")
            if rd is None:
                w = dict(word=None, reasons=[t["end"]], piece_class=None, end=t["end"])
            else:
                word, why, pc = RD3.word_T(rd["reader_k"], t["esym_end"], t["esym_seed"], t["end"], res)
                w = dict(word=word, reasons=why, piece_class=pc, end=t["end"], esym_ratio=t["esym_end"] / t["esym_seed"])
            if t.get("U") is not None and tw.get("U") is not None:
                w["dU_rel"] = (t["U"] - tw["U"]) / tw["U"]
                w["dU_per_length_rel"] = (t["per_length"] - tw["per_length"]) / tw["per_length"]
                w["dU_per_length"] = t["per_length"] - tw["per_length"]
            g["sizes"][sz] = w
        g["word"] = combine(g["sizes"]["a"], g["sizes"]["b"])
        below = [g["sizes"][s].get("dU_rel") for s in ("a", "b")]
        conv = all(out["rows"][nm[s]]["end"] == "CONVERGED" for s in ("a", "b")) and tw["end"] == "CONVERGED"
        below_all = all(v is not None and v < -1e-6 for v in below)
        g["for_stage_X"] = dict(read=("YES" if below_all else "NO") if conv else "not read (LOOSE)",
                                dU_rel=below, all_converged=bool(conv))
        out["groups"].append(g)
    words_d = {}
    for d in (0.5, 0.32):
        ws = [g["word"] for g in out["groups"] if g["delta"] == d]
        agree = ws[0]["word"] is not None and ws[0]["word"] == ws[1]["word"] and ws[0]["piece_class"] == ws[1]["piece_class"]
        words_d[str(d)] = dict(word=ws[0]["word"] if agree else None, piece_class=ws[0]["piece_class"] if agree else None,
                               spacings=[w["word"] for w in ws], reason=None if agree else "the two spacings do not agree or a spacing reads no label")
    out["word_at_delta"] = words_d
    g32 = [g for g in out["groups"] if g["delta"] == 0.32 and g["h"] == 0.3][0]
    out["expectations"] = dict(
        EX1=dict(expectation="the word at delta 0.32 is PIECE LEFT", outcome=words_d["0.32"]["word"], met=words_d["0.32"]["word"] == "PIECE LEFT"),
        EX2=dict(expectation="the word at delta 0.5 is SYMMETRIC HELD", outcome=words_d["0.5"]["word"], met=words_d["0.5"]["word"] == "SYMMETRIC HELD"),
        EX11=dict(expectation="RES is met at spacing 0.3 at delta 0.32", outcome=g32["RES"]["met"], met=g32["RES"]["met"]))
    ctl = {}
    for tag in ("try1", "try2"):
        f = WORK / "controls" / f"selftest_{tag}.json"
        if f.exists():
            ctl[tag] = json.loads(f.read_text())["summary"]
    out["controls"] = ctl
    out["step_symmetry_on_the_seed"] = step_symmetry()
    OUT_JSON.write_text(json.dumps(RD3.jsonable(out), indent=1) + "\n")
    print("summary", OUT_JSON, OUT_JSON.stat().st_size, "bytes")
    plots(out, fields)


def step_symmetry():
    """A print (findings S.11): on the untilted J seed of each delta and spacing, the defect of the J symmetry of the
    gradient of U taken as a matrix (dU/dM) and of the six-component gradient that L-BFGS-B steps along (off-diagonal
    entries doubled), both on the free nodes."""
    res = []
    for d, h in GROUPS:
        x = S.grid(h)
        mod = Q.Model(len(x), float(x[-1]), delta=d, L1=RUN3.L1)
        seed = S.row_seed(x, d, "J", 0.0)
        p = mod.evaluate(seed, 0.0, need_grad=True, need_I=False)
        gm = Q.to6(mod.gU * mod.mask[..., None, None])
        res.append(dict(delta=d, h=h, seed_esym=RD3.esym(seed), matrix_gradient_defect=RD3.esym(gm), six_component_gradient_defect=RD3.esym(p["grad"]),
                        six_component_gradient_max=float(np.abs(p["grad"]).max())))
    return res


# ----------------------------------------------------------------------------- plots

def defect_map(p6):
    F = RD3.frame_F()
    mr = np.swapaxes(np.flip(p6, axis=0), 0, 1)
    D = np.einsum("ik,...kl,jl->...ij", F, SD.from6(mr), F) - SD.from6(p6)
    return np.sqrt((D * D).sum((-1, -2)))


def plots(out, fields):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(parents=True, exist_ok=True)
    LIM = 7.5
    for d, h in GROUPS:
        nm = names(d, h)
        gs = RD3.gstar(d)
        x = S.grid(h)
        seed = S.row_seed(x, d, "J", 0.3)
        panels = [("seed, eps 0.3", seed, None)]
        for key, lab in (("a", "eps 0.1"), ("b", "eps 0.3"), ("twin", "twin"), ("K", "K line")):
            r = nm[key]
            if r in fields:
                panels.append((f"{r} ({lab}) end", fields[r][0], out["rows"][r]))
            else:
                panels.append((f"{r} ({lab}): {out['rows'][r]['end']}", None, None))
        idx = RD3.plane_indices(x)
        fig, axs = plt.subplots(len(panels), 6, figsize=(17, 2.95 * len(panels)), constrained_layout=True)
        ext = [x[0], x[-1], x[0], x[-1]]
        for i, (title, m6, rec) in enumerate(panels):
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
                        pp = rec["planes"][j]
                        for q in pp["candidates"]:
                            ax.plot(*q["centroid"], marker="o", ms=6, mfc="none", mec="#c2410c" if q["piece"] else "#6b7280", mew=1.4)
                    ax.set_title(f"x = {x[idx[j]]:.3g}" if i == 0 else "", fontsize=8)
                elif i == len(panels) - 1:
                    ax.text(0, 0, "the symmetry of e_sym\nis the J line's", ha="center", va="center", fontsize=8)
                else:
                    dm = defect_map(np.asarray(m6[idx[0]], float))
                    im2 = ax.imshow(dm.T, origin="lower", extent=ext, cmap="Oranges", vmin=0, interpolation="nearest")
                    fig.colorbar(im2, ax=ax, shrink=0.8).ax.tick_params(labelsize=6)
                    if i == 0:
                        ax.set_title("symmetry defect per node, x = 0", fontsize=8)
            axs[i, 0].set_ylabel(title, fontsize=8)
        fig.colorbar(im, ax=axs[:, :5], shrink=0.5, label="least gap (white: g*; dashed black: K-kind edge)")
        fig.suptitle(f"Stage S, delta = {d}, spacing {h}: the least gap in the five planes of reader (k) (y right, z up); open circles: candidates (orange: a piece)", fontsize=10)
        fig.savefig(PLOTS / f"m5_63_s_cross_{dname(d)}_{RUN3.tag_h(h)}.png", dpi=72)
        plt.close(fig)
    # e_sym against the iteration
    colors = ["#2563eb", "#93c5fd", "#c2410c", "#fdba74"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for k, d in enumerate((0.5, 0.32)):
        ax = axs[k]
        c = 0
        for dd, h in GROUPS:
            if dd != d:
                continue
            for sz in ("a", "b"):
                r = out["rows"][names(d, h)[sz]]
                if r.get("esym_log"):
                    it = [0] + [q[0] for q in r["esym_log"]]
                    ev = [r["esym_seed"]] + [q[1] for q in r["esym_log"]]
                    ax.plot(it, np.array(ev) / r["esym_seed"], color=colors[c], lw=2, label=f"spacing {h}, eps {0.1 if sz == 'a' else 0.3}")
                c += 1
        ax.axhline(0.1, color="#6b7280", lw=1, ls="dashed")
        ax.text(0, 0.1, " 0.1 of the seed (SYMMETRIC HELD)", va="bottom", fontsize=8, color="#374151")
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.set_ylabel("e_sym over its value on the row's seed")
        ax.set_title(f"delta = {d}", fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(PLOTS / "m5_63_s_esym.png", dpi=90)
    plt.close(fig)
    # the gap profiles of reader (l)
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), constrained_layout=True)
    rad = RD3.RC_RADII[::5]
    for k, (d, h) in enumerate(GROUPS):
        ax = axs[k]
        nm = names(d, h)
        for key, col, lab in (("twin", "#2563eb", "twin (J)"), ("K", "#c2410c", "K line")):
            r = out["rows"][nm[key]]
            if r.get("gap_profile_axis"):
                ax.plot(rad[:len(r["gap_profile_axis"])], r["gap_profile_axis"], color=col, lw=2, label=lab)
        ax.axhline(RD3.gstar(d), color="black", lw=1)
        ax.axvline(h, color="#6b7280", lw=1, ls="dotted")
        ax.set_title(f"delta {d}, spacing {h} (dotted: r = h)", fontsize=9)
        ax.set_xlabel("radius about the box axis, plane x = 0")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    axs[0].set_ylabel("azimuthal mean of the least gap")
    fig.savefig(PLOTS / "m5_63_s_gap_profiles.png", dpi=90)
    plt.close(fig)
    for f in sorted(PLOTS.glob("m5_63_s_*.png")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
