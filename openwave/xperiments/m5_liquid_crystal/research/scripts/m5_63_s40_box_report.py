"""M5.63 S40.13, the print of the box: the prints of distance and energy over the half-boxes 9, 12 and 18, the
readings, FACE-NEAR and the by-products (plan section S40.13 of m5_63_task_details.md).

Inputs: the ends of m5_63_s40_box_run.py (checkpoints/m5_63/s40/box/rows); for the half-box 12, the ends of
T-J40-030-a and of the reference twin of spacing 0.3 of S40.2 (checkpoints/m5_63/s40/rows, the reference named in
data/m5_63_s40_summary.json); the record of control BX (checkpoints/m5_63/s40/box/controls/bx_try<n>.json, the last
try). A part of BX not met means no such print: the distance prints (and so the readings) need DIST and PLANES, the
energy prints ENERGY, the reader (k) beside WINDOW.

Outputs: data/m5_63_s40_box_summary.json, plots/m5_63_s40_box_*.png.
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
import m5_63_s40_box_reads as B  # noqa: E402
import m5_63_s40_box_run as BR  # noqa: E402
import m5_63_s40_run as RUN40  # noqa: E402
import m5_63_s_reads as RD3  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

RESEARCH = HERE.parent
OUT_JSON = RESEARCH / "data" / "m5_63_s40_box_summary.json"
PLOTS = RESEARCH / "plots"
CTL = RUN40.WORK / "box" / "controls"
END_OK = ("CONVERGED", "LOOSE", "CAPPED", "ABNORMAL")


def load(path_json, path_npz):
    e = RUN40.read_end(path_json)
    if e is None:
        return dict(end="NOT ENDED"), None, None
    if e["end"] not in END_OK:
        return e, None, None
    z = np.load(path_npz, allow_pickle=False)
    return e, np.asarray(z["m6"], float), np.asarray(z["x"], float)


def bx_record():
    tries = sorted(CTL.glob("bx_try*.json"))
    if not tries:
        return None, None
    return tries[-1].name, json.loads(tries[-1].read_text())["summary"]


def main():
    s40 = json.loads((RESEARCH / "data" / "m5_63_s40_summary.json").read_text())
    g030 = [g for g in s40["groups"] if g["h"] == 0.3][0]
    ref12 = g030["reference"]
    bx_file, bx = bx_record()
    ok = {k: bool(bx and bx.get(k, {}).get("passed")) for k in ("DIST", "PLANES", "ENERGY", "WINDOW")}
    dist_ok = ok["DIST"] and ok["PLANES"]
    out = dict(BX=dict(record=bx_file, parts=bx), distances_printed=dist_ok, energies_printed=ok["ENERGY"], beside_printed=ok["WINDOW"],
               reference_12=ref12, boxes={})
    fields = {}
    for H in B.BOXES:
        if H == 12.0:
            names = dict(T="T-J40-030-a", R=ref12)
            paths = {k: (RUN40.ROWS_DIR / f"{v}.end.json", RUN40.ROWS_DIR / v / "end.npz") for k, v in names.items()} if ref12 else None
        else:
            tag = f"H{int(H):02d}"
            names = dict(T=f"T-J40-030-a-{tag}", R=f"R-J40-030-{tag}")
            paths = {k: (BR.ROWS_DIR / f"{v}.end.json", BR.ROWS_DIR / v / "end.npz") for k, v in names.items()}
        box = dict(H=H, rows=names)
        ends = {}
        for k in ("T", "R"):
            if paths is None or names[k] is None:
                ends[k] = (dict(end="NO REFERENCE"), None, None)
            else:
                ends[k] = load(*paths[k])
            e = ends[k][0]
            box[k] = dict(row=names[k], end=e["end"], gate=e.get("gate"), iteration=e.get("iteration"), restarts=e.get("restarts"),
                          restart_moved=e.get("restart_moved"), U=e.get("U"), esym_seed=e.get("esym_seed"), esym_end=e.get("esym_end"),
                          stops=[dict(k=s["k"], end_iteration=s["end_iteration"], U=s["U_stop"], gate=s["gate"]) for s in e.get("segments", [])])
            if ends[k][1] is not None:
                fields[(H, k)] = (ends[k][1], ends[k][2])
        mT, xT = ends["T"][1], ends["T"][2]
        mR, xR = ends["R"][1], ends["R"][2]
        if mT is not None:
            pr = B.box_prints(mT, xT, H)
            box["distances_raw_computed"] = True
            if dist_ok:
                box["T"]["prints"] = pr
                box["T"]["face_near"] = bool(any(p["f"] < 2.0 for q in pr["reading"] for p in q["pieces"]))
            else:
                box["T"]["prints"] = "not printed (control BX, part DIST or PLANES, not met)"
            if ok["WINDOW"]:
                box["T"]["beside_k"] = B.beside_k(mT, xT, H)
            fields[(H, "Tpr")] = pr
        if mR is not None:
            i0 = int(np.argmin(np.abs(xR)))
            box["R"]["r_c"] = RD3.reader_l(mR[i0], xR, B.DELTA, (0.0, 0.0))["r_c"]
            tw = RD3.read_planes(mR, xR, B.DELTA, B.wkey(H))
            box["R"]["twin_test"] = __import__("m5_63_s40_reads").twin_test(box["R"]["end"], bool(box["R"].get("restart_moved")), tw, box["R"]["esym_end"])
            if ok["WINDOW"]:
                box["R"]["beside_k"] = B.beside_k(mR, xR, H)
        # the energy
        if ok["ENERGY"] and mT is not None and mR is not None:
            mod = Q.Model(len(xT), H, delta=B.DELTA, L1=B.L1)
            eT, eR = B.energy_mid(mod, mT, H), B.energy_mid(mod, mR, H)
            both = box["T"]["end"] == "CONVERGED" and box["R"]["end"] == "CONVERGED"
            twin_ok = box["R"]["twin_test"]["passed"]
            en = dict(dU=eT["U"] - eR["U"], dU_mid_per_length=eT["mid_per_length"] - eR["mid_per_length"],
                      dU_slab6_per_length=eT["slab6_per_length"] - eR["slab6_per_length"], T=eT, R=eR,
                      print_only=not both, across_two_steps=bool(H == 12.0 and ref12 and ref12.endswith("-S")))
            box["energy"] = en if twin_ok else "not printed (TWIN NOT SYMMETRIC)"
        else:
            box["energy"] = "not printed" + ("" if ok["ENERGY"] else " (control BX, part ENERGY, not met)")
        out["boxes"][str(int(H))] = box
    out["readings"] = readings(out, dist_ok)
    out["by_products"] = dict(
        U_at_stops={k: {r: out["boxes"][k][r]["stops"] for r in ("T", "R")} for k in out["boxes"]},
        note="d at a stop is not stored by S40.3 (its reads keep the core cluster's centroid, the pieces per plane and their classes); d is printed at the end only")
    exps = dict(EX18=dict(expectation="the reading is UNCHANGED", outcome=out["readings"]["reading"], met=out["readings"]["reading"] == "UNCHANGED"),
                EX19=dict(expectation="both tilted rows in the new boxes end CONVERGED",
                          outcome=[out["boxes"][k]["T"]["end"] for k in ("9", "18")], met=all(out["boxes"][k]["T"]["end"] == "CONVERGED" for k in ("9", "18"))))
    out["expectations"] = exps
    OUT_JSON.write_text(json.dumps(RD3.jsonable(out), indent=1) + "\n")
    print("summary", OUT_JSON.name, OUT_JSON.stat().st_size, "bytes")
    print(json.dumps(RD3.jsonable(out["readings"]), indent=1))
    plots(out, fields, dist_ok)


def readings(out, dist_ok):
    b = out["boxes"]
    if not dist_ok:
        return dict(reading="not read", reason="control BX, part DIST or PLANES, not met: no distance print")
    why = []
    for k in ("9", "12", "18"):
        for r in ("T", "R"):
            if b[k][r]["end"] != "CONVERGED":
                why.append(f"{b[k][r]['row']} {b[k][r]['end']}")
            if b[k][r].get("restart_moved"):
                why.append(f"{b[k][r]['row']} RESTART MOVED")
    pr = {k: b[k]["T"].get("prints") for k in ("9", "12", "18")}
    if any(not isinstance(p, dict) for p in pr.values()):
        why.append("a box has no distance print")
        return dict(reading="not read", reason="; ".join(why))
    face_set_only_12_18 = False
    for k in ("9", "12", "18"):
        if not pr[k]["one_piece_every_plane"]:
            if k == "9" and all(n == 0 for n in pr[k]["pieces_per_plane"] if n != 1) and pr["12"]["one_piece_every_plane"] and pr["18"]["one_piece_every_plane"]:
                face_set_only_12_18 = True
            else:
                why.append(f"box {k}: pieces per plane {pr[k]['pieces_per_plane']}")
    at_face = [k for k in ("9", "12", "18") if pr[k]["cluster_at_face_no_piece"]]
    if at_face:
        base0 = dict(d={k: pr[k]["d_H"] for k in pr}, f={k: pr[k]["f_H"] for k in pr},
                     at_face={k: [q["at_face"] for q in pr[k]["reading"]] for k in at_face})
        return dict(base0, reading="not read", reason="CLUSTER AT A FACE (box " + ", ".join(at_face) + ")" + ("; also " + "; ".join(why) if why else ""))
    qs = [pr[k]["q_H"] for k in ("9", "12", "18") if pr[k]["q_H"] is not None]
    if len(qs) == 3 and max(qs) - min(qs) > 0.3:
        why.append(f"q_H differ by {max(qs) - min(qs):.3f}")
    face_near = any(b[k]["T"].get("face_near") for k in ("9", "12", "18"))
    base = dict(d={k: pr[k]["d_H"] for k in pr}, f={k: pr[k]["f_H"] for k in pr}, q={k: pr[k]["q_H"] for k in pr}, face_near=face_near)
    if why:
        return dict(base, reading="not read", reason="; ".join(why))
    d9, d12, d18 = base["d"]["9"], base["d"]["12"], base["d"]["18"]
    f9, f12, f18 = base["f"]["9"], base["f"]["12"], base["f"]["18"]
    if face_set_only_12_18:
        fs = abs(f18 - f12) <= 0.3
        return dict(base, reading="FACE-SET" if fs else "not read", reason="read on 12 and 18 alone (a plane at 9 holds no piece)")
    hold = []
    if abs(d9 - d12) <= 0.3 and abs(d18 - d12) <= 0.3:
        hold.append("UNCHANGED")
    if abs(d9 / d12 - 9 / 12) <= 0.1 and abs(d18 / d12 - 18 / 12) <= 0.1:
        hold.append("SCALES WITH THE BOX")
    if abs(f9 - f12) <= 0.3 and abs(f18 - f12) <= 0.3:
        hold.append("FACE-SET")
    if len(hold) > 1:
        return dict(base, reading="not read", reason="TWO READINGS: " + ", ".join(hold))
    return dict(base, reading=hold[0] if hold else "IN BETWEEN", reason=None)


def plots(out, fields, dist_ok):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gs = RD3.gstar(B.DELTA)
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.6), constrained_layout=True)
    im = None
    for j, H in enumerate(B.BOXES):
        x = B.grid(H)
        for i, k in enumerate(("T", "R")):
            ax = axs[i, j]
            box = out["boxes"][str(int(H))]
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            ax.set_title(f"{box[k]['row']}: {box[k]['end']} (H = {H:g})", fontsize=8)
            if (H, k) not in fields:
                ax.text(0, 0, "no end field", ha="center", va="center", fontsize=8)
                ax.set_xlim(-H, H)
                ax.set_ylim(-H, H)
                continue
            m6, xx = fields[(H, k)]
            p6 = np.asarray(m6[int(np.argmin(np.abs(xx)))], float)
            least, upper, _ = RD3.node_gaps(p6)
            im = ax.imshow(least.T, origin="lower", extent=[xx[0], xx[-1], xx[0], xx[-1]], cmap="Blues_r", vmin=0, vmax=2 * gs, interpolation="nearest")
            ax.contour(xx, xx, least.T, levels=[gs], colors="white", linewidths=0.7)
    # the seed (eps 0.1) at H 18, plane x = 0, and the bow
    xs = B.grid(18.0)
    seed = S.row_seed(xs, B.DELTA, "J", 0.1)
    least, _, _ = RD3.node_gaps(np.asarray(seed[int(np.argmin(np.abs(xs)))], float))
    axs[0, 3].imshow(least.T, origin="lower", extent=[xs[0], xs[-1], xs[0], xs[-1]], cmap="Blues_r", vmin=0, vmax=2 * gs, interpolation="nearest")
    axs[0, 3].set_title("seed, eps 0.1, H = 18, x = 0 (the start)", fontsize=8)
    axs[0, 3].set_aspect("equal")
    ax = axs[1, 3]
    if dist_ok:
        for H, col in zip(B.BOXES, ("#c2410c", "#2563eb", "#16a34a")):
            pr = fields.get((H, "Tpr"))
            if pr is None:
                continue
            pts = sorted([(q["x"] / H, q["pieces"][0]["d"]) for q in pr["reading"] + pr["bow"] if len(q["pieces"]) == 1])
            if pts:
                endw = out["boxes"][str(int(H))]["T"]["end"]
                loose = endw != "CONVERGED"
                ax.plot(*zip(*pts), marker="o", color=col, ls="dashed" if loose else "solid", mfc="none" if loose else col,
                        label=f"H = {H:g}" + (f" ({endw} end, a print)" if loose else f" ({endw})"))
        ax.set_xlabel("x / H")
        ax.set_ylabel("d, piece to core")
        ax.legend(fontsize=7, loc="lower center")
        ax.grid(alpha=0.25)
        ax.set_title("the bow: d against x / H", fontsize=8)
    else:
        ax.text(0.5, 0.5, "distances not printed\n(control BX, part DIST, not met)", ha="center", va="center", fontsize=9, transform=ax.transAxes)
        ax.set_axis_off()
    if im is not None:
        fig.colorbar(im, ax=axs[:, :3], shrink=0.5, label="least gap, plane x = 0 (white: g*)")
    fig.suptitle("S40.13, delta 0.4, spacing 0.3: the tilted row (top) and its twin (bottom) in the half-boxes 9, 12, 18, plane x = 0", fontsize=10)
    fig.savefig(PLOTS / "m5_63_s40_box_cross.png", dpi=60)
    plt.close(fig)
    for f in sorted(PLOTS.glob("m5_63_s40_box_*.png")):
        print(f.name, f.stat().st_size)


if __name__ == "__main__":
    main()
