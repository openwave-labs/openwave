"""M5.64 stage S: the words of the rows, the branch words, the threshold, the drafter's expectations XE1 to XE5, the
summary JSON and the plots (sections 5, 8 and 9 of m5_64_task_details.md, with amendments 1 and 2).

The word of a row is read by m5_64_reads.static_word on the row's history (the narrow slip signal of record, the
wide read beside). A row whose continuation ended in the band with the repeat test passed reads SETTLED only if
control C6 is met (on the first hard row, in the order H72, H96, whose end reads B = 1: amendment 2); otherwise its
end word is the band without SETTLED, and HELD, which needs CONVERGED or SETTLED, is not given.

    python m5_64_report.py      writes data/m5_64_stage_s.json and plots/m5_64_*.png
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_64_energy as EN  # noqa: E402
import m5_64_reads as RD  # noqa: E402
import m5_64_static as ST  # noqa: E402

RESEARCH = HERE.parent
WORK = RD.WORK
ROWS = list(ST.ROWS)
DATA = RESEARCH / "data" / "m5_64_stage_s.json"
PLOTS = RESEARCH / "plots"
GRID_COLORS = {48: "#257de0", 72: "#f47230", 96: "#00b894", 144: "#f2a600"}
INK = "#191919"
INK2 = "#666666"
C6_ORDER = ("H72", "H96")


def load_hist(name):
    return [json.loads(ln) for ln in (WORK / "rows" / name / "cont" / "history.jsonl").read_text().splitlines() if ln.strip()]


def c6_record():
    """C6 under amendment 2: the source row and its tries (first try on H48 kept as a deviation)."""
    h48 = json.loads((WORK / "controls" / "C6.json").read_text())
    src = None
    for r in C6_ORDER:
        e = json.loads((WORK / "rows" / f"{r}.end.json").read_text())
        er = e.get("end_read") or {}
        if er.get("B") == 1:
            src = r
            break
    tries = []
    if src:
        for k in (1, 2, 3):
            f = WORK / "controls" / f"C6_{src}_try{k}.json"
            if f.exists():
                tries.append(json.loads(f.read_text()))
    met = bool(tries and tries[-1].get("met"))
    return dict(first_try_H48=dict(met=h48.get("met")), source_row=src, tries=len(tries), met=met,
                last=tries[-1] if tries else None)


def row_words(c6_met):
    out = {}
    for name in ROWS:
        e = json.loads((WORK / "rows" / f"{name}.end.json").read_text())
        end = e["end"]
        H = load_hist(name) if end not in ("CUT", "CRASHED") or (WORK / "rows" / name / "cont" / "history.jsonl").exists() else []
        end_for_word = end
        if end == "SETTLED" and not c6_met:
            end_for_word = "SETTLED (not given: C6 not met)"
        cut = end in ("CUT", "CRASHED")
        wn = RD.static_word(H, end_for_word, cut, e.get("h", EN.grid(e["spec"]["N"])[1]), "narrow") if H else dict(word="CUT")
        ww = RD.static_word(H, end_for_word, cut, e.get("h", EN.grid(e["spec"]["N"])[1]), "wide") if H else dict(word="CUT")

        def it(k):
            return None if k is None else H[k]["iteration"]
        er = e.get("end_read") or {}
        tex = er.get("texture", {})
        rec = dict(row=name, kind=e["spec"]["kind"], K=e["spec"]["K"], N=e["spec"]["N"], end=end, end_for_word=end_for_word,
                   iteration=e.get("iteration"), gate=e.get("gate"), message=e.get("message"), restarts=e.get("restarts"),
                   E=e.get("E"), parts=e.get("parts"), B_end=er.get("B"), hopf_end=er.get("hopf"), h_min_end=tex.get("h_min"),
                   g23_min_end=tex.get("g23_min"), r_E_end=tex.get("r_E"), reads=len(H),
                   word=wn["word"], k_q=it(wn.get("k_q")), k_u=it(wn.get("k_u")), k_b=it(wn.get("k_b")), k_n=it(wn.get("k_n")),
                   rho_t_at_k_u=wn.get("rho_t_at_k_u"), rE_ratio=wn.get("rE_ratio"),
                   word_wide=ww["word"], k_q_wide=it(ww.get("k_q")),
                   print_only=wn["word"] in ("no label", "B NOT READ AT END", "CUT"))
        if wn.get("k_u") is not None:
            ru = H[wn["k_u"]]
            rec["at_k_u"] = dict(rho_t_spacings=ru.get("rho_t_spacings"), closure_point=ru.get("closure_point"),
                                 closure_point_h=ru.get("closure_point_h"), closed_set=ru.get("closed_set"),
                                 loop_radius=ru.get("loop_radius"), line_length=ru.get("line_length"),
                                 top_closed_nodes=ru.get("top_closed_nodes"), closure_plaquettes=ru.get("closure_plaquettes"),
                                 closure_robust=ru.get("closure_robust"), slip_narrow=ru.get("slip_narrow"), slip_wide=ru.get("slip_wide"),
                                 counts=ru.get("counts"), r_E=ru.get("texture", {}).get("r_E"),
                                 within_r_E=bool(ru.get("closed_set") and np.linalg.norm(np.array(ru["closed_set"]["centroid"])
                                                 - np.array(ru["texture"]["centroid"])) <= ru["texture"]["r_E"]))
        if wn.get("k_q") is not None:
            rq = H[wn["k_q"]]
            rec["at_k_q"] = dict(slip_narrow=rq["slip_narrow"], slip_wide=rq["slip_wide"], plaquettes=rq.get("slip_narrow_plaquettes"),
                                 links=rq.get("slip_narrow_links"), counts=rq.get("counts"), min_margin=rq.get("min_margin"),
                                 closure=rq["closure"], h_min=rq["texture"]["h_min"], g23_min=rq["texture"]["g23_min"], B=rq["B"])
        if e["spec"]["kind"] == "hard":
            rec["floor_broken_any"] = bool(any(r.get("floor_broken") for r in H))
            rec["nonidentity_plaquettes_any"] = bool(any(sum(r["counts"].values()) > 0 for r in H))
        if "repeat_test" in e:
            rt = e["repeat_test"]
            rec["repeat_test"] = {k: rt.get(k) for k in ("passed", "checks", "dE_rel", "B1", "B2", "dh_min", "d_centroid_spacings",
                                                         "new_kinds", "exempt_I", "second_end", "second_iteration")}
        out[name] = rec
    return out


def branch_words(rows):
    res = {}
    for K in (150, 300, 500, 1000):
        Ns = (72, 96) if K == 150 else (96, 144)
        ws = [rows[f"S{K}-{N}"]["word"] for N in Ns]
        if all(w == "HELD" for w in ws):
            b = "METASTABLE AT K"
        elif all(w.startswith("LOST") for w in ws):
            b = "NOT METASTABLE AT K"
        else:
            b = "no label"
        res[str(K)] = dict(grids=list(Ns), words=ws, branch=b)
    meta = [int(k) for k, v in res.items() if v["branch"] == "METASTABLE AT K"]
    notm = [int(k) for k, v in res.items() if v["branch"] == "NOT METASTABLE AT K"]
    if not meta:
        thr = dict(reported=False, sentence="no metastable B = 1 state was found at the K and grids of the plan and no barrier is measured")
    elif notm and max(notm) < min(meta):
        thr = dict(reported=True, interval=[max(notm), min(meta)])
    else:
        thr = dict(reported=False, sentence="NOT MONOTONE")
    return res, thr


def expectations(rows, br):
    xe = {}
    h = [rows[r] for r in ("H48", "H72", "H96")]
    ok1 = all(r["word"] == "HELD" and not r.get("nonidentity_plaquettes_any") for r in h)
    xe["XE1"] = dict(text="H48, H72 and H96 read HELD with no non-identity plaquette", confidence=85, met=ok1,
                     reads={r["row"]: r["word"] for r in h})
    E96 = rows["H96"]["E"]
    xe["XE2"] = dict(text="E of H96 between 1440 and 1500", confidence=70, met=bool(1440 <= E96 <= 1500), read=E96)
    xe["XE3"] = dict(text="NOT METASTABLE AT K = 150", confidence=80, met=br["150"]["branch"] == "NOT METASTABLE AT K", read=br["150"]["branch"])
    xe["XE4"] = dict(text="METASTABLE AT K = 500 and at K = 1000", confidence=65,
                     met=br["500"]["branch"] == "METASTABLE AT K" and br["1000"]["branch"] == "METASTABLE AT K",
                     read=[br["500"]["branch"], br["1000"]["branch"]])
    below = [f"S{K}-96" for K in (150, 300, 500, 1000) if br[str(K)]["branch"] == "NOT METASTABLE AT K"]
    ws = {r: rows[r]["word"] for r in below}
    xe["XE5"] = dict(text="the rows below the threshold lose B by LOST, UNRESOLVED CLOSURE rather than LOST, SLIP at N = 96", confidence=50,
                     met=bool(below) and all(w == "LOST, UNRESOLVED CLOSURE" for w in ws.values()), read=ws,
                     reading="no threshold interval is reported; the rows read are those at N = 96 of every K that reads NOT METASTABLE")
    return xe


def controls_summary():
    C = WORK / "controls"

    def met(f, key):
        d = json.loads((C / f).read_text())
        return d[key]["met"] if key in d else d.get("met")
    rs = json.loads((C / "R_try1.json").read_text())
    return dict(R1=dict(tries=1, met=rs["R1"]["met"], E=rs["R1"]["read"]["E"], rms=rs["R1"]["read"]["rms"]),
                R2=dict(tries=1, met=rs["R2"]["met"], floor=rs["R2"]["read"]["floor"]),
                R3=dict(tries=1, met=rs["R3"]["met"], rel_percent=[q["rel_percent"] for q in rs["R3"]["rows"]], E_ball=rs["R3"]["ball"]["E"]),
                C1=dict(tries=1, met=met("C1_C1b_C2_try1.json", "C1")), C1b=dict(tries=1, met=met("C1_C1b_C2_try1.json", "C1b")),
                C2=dict(tries=1, met=met("C1_C1b_C2_try1.json", "C2")), C3=dict(tries=1, met=met("C3_try1.json", "C3")),
                C4=dict(tries=1, met=met("C4_C5_C9_try1.json", "C4")), C5=dict(tries=2, met=met("C5_try2.json", "C5")),
                C7=dict(tries=2, met=met("C7_try2.json", "C7")), C7b=dict(tries=1, met=met("C7b_try1.json", "C7b")),
                C7c=dict(tries=2, met=met("C7c_try2.json", "C7c")), C8=dict(tries=2, met=met("C8_try2.json", "C8")),
                C9=dict(tries=1, met=met("C4_C5_C9_try1.json", "C9")),
                not_run_under_this_go=["P1", "P2", "P3", "P4", "P5", "history (3) of A2"])


# ----------------------------------------------------------------------------- plots

def lam_of(M):
    lam = np.empty(M.shape[:3] + (3,))
    F = np.empty(M.shape)
    EN.eig_field(np.ascontiguousarray(M), lam, F)
    return lam


def plot_sections(rows):
    """Cross-sections on the node plane nearest z = 0: the top gap h, the lower gap g23 and the energy density."""
    cases = []
    N = 144
    cases.append(("Seed, N 144 (start of S300-144)", EN.from6(EN.seed_m6(N)), 300.0))
    z = np.load(WORK / "rows" / "S300-144" / "cont" / "snap_first_closure.npz", allow_pickle=False)
    cases.append((f"S300-144, first closure read (it {int(z['iteration'])})", np.array(z["M"]), 300.0))
    for name, K in (("S300-144", 300.0), ("S1000-144", 1000.0), ("H96", None)):
        z = np.load(WORK / "rows" / name / "cont" / "end.npz", allow_pickle=False)
        w = rows[name]["word"]
        tag = "print, no label" if rows[name]["print_only"] else w
        if name == "H96":
            tag = w + ("" if rows[name]["end_for_word"] == "SETTLED" else ", print")
        cases.append((f"{name} end ({tag})", np.array(z["M"]), K))
    fig, axes = plt.subplots(len(cases), 3, figsize=(11, 3.3 * len(cases)), constrained_layout=True)
    for i, (title, M, K) in enumerate(cases):
        n = M.shape[0]
        x, h = EN.grid(n)
        k0 = int(np.argmin(np.abs(x - 0.0)))
        lam = lam_of(M[:, :, k0:k0 + 1])[:, :, 0]
        dens = EN.energy_density(M, K)[0][:, :, k0]
        ext = [x[0], x[-1], x[0], x[-1]]
        for j, (img, lab, vmax) in enumerate(((lam[..., 0] - lam[..., 1], "top gap h", 0.7), (lam[..., 1] - lam[..., 2], "lower gap g23", 0.5),
                                              (dens, "energy density", None))):
            ax = axes[i, j]
            im = ax.imshow(img.T, origin="lower", extent=ext, cmap="Blues_r" if j < 2 else "Blues", vmin=0, vmax=vmax)
            ax.set_title(f"{title}\n{lab}, z = {x[k0]:.3f}", fontsize=8, color=INK)
            ax.set_xlim(-4, 4)
            ax.set_ylim(-4, 4)
            ax.tick_params(labelsize=7, colors=INK2)
            fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(labelsize=7)
    fig.savefig(PLOTS / "m5_64_sections.png", dpi=80)
    plt.close(fig)


def plot_histories(rows):
    groups = [("Hard", [r for r in ROWS if r.startswith("H")])] + [(f"K = {K}", [r for r in ROWS if r.startswith(f"S{K}-")]) for K in (150, 300, 500, 1000)]
    fig, axes = plt.subplots(3, 5, figsize=(16, 9), constrained_layout=True, sharex="col")
    for j, (gname, names) in enumerate(groups):
        for name in names:
            H = load_hist(name)
            it = [r["iteration"] for r in H]
            N = rows[name]["N"]
            pr = rows[name]["print_only"]
            lab = f"N {N}: {rows[name]['word']}" + (" (print)" if pr else "")
            for i, key in enumerate(("E", "h_min", "r_E")):
                y = [r["texture"][key] for r in H]
                axes[i, j].plot(it, y, color=GRID_COLORS[N], lw=1.5, ls="--" if pr else "-", label=lab if i == 0 else None)
        axes[0, j].set_title(gname, fontsize=10, color=INK)
        axes[0, j].legend(fontsize=6.5, frameon=False)
        for i, key in enumerate(("E", "h_min", "r_E")):
            axes[i, j].set_ylabel(key if j == 0 else "", fontsize=9)
            axes[i, j].tick_params(labelsize=7, colors=INK2)
            axes[i, j].grid(alpha=0.25, lw=0.5)
        axes[0, j].set_yscale("symlog", linthresh=1.0)
        axes[1, j].set_ylim(0, 0.65)
        axes[2, j].set_xlabel("iteration", fontsize=9)
        axes[0, j].set_xscale("symlog", linthresh=100)
    fig.suptitle("Stage S histories (reads every 10 iterations; dashed = no word, a print)", fontsize=11, color=INK)
    fig.savefig(PLOTS / "m5_64_histories.png", dpi=80)
    plt.close(fig)


def plot_losses(rows):
    names = [r for r in ROWS if rows[r]["word"].startswith("LOST")]
    nc = 4
    nr = int(np.ceil(len(names) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(16, 2.9 * nr), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for a, name in enumerate(names):
        ax = axes[a // nc, a % nc]
        H = load_hist(name)
        rec = rows[name]
        last = max(v for v in (rec["k_b"], rec["k_q"], rec["k_u"]) if v is not None) * 1.6 + 50
        sel = [r for r in H if r["iteration"] <= last]
        it = [r["iteration"] for r in sel]
        ax.plot(it, [r["slip_narrow"] for r in sel], color="#257de0", lw=1.5, label="narrow slip count")
        ax.plot(it, [r["slip_wide"] for r in sel], color="#f47230", lw=1.2, ls=":", label="wide slip count")
        ax.plot(it, [(r["top_closed_nodes"] or 0) + (r["closure_plaquettes"] or 0) for r in sel], color="#00b894", lw=1.5,
                label="closure nodes + plaquettes")
        for k, lab, ls in ((rec["k_q"], "k_q", "-"), (rec["k_u"], "k_u", "--"), (rec["k_b"], "k_b", ":")):
            if k is not None:
                ax.axvline(k, color=INK2, ls=ls, lw=1)
                ax.text(k, ax.get_ylim()[1] * 0.92, " " + lab, fontsize=7, color=INK)
        ax.set_title(f"{name}: {rec['word']}", fontsize=8.5, color=INK)
        ax.tick_params(labelsize=7, colors=INK2)
        ax.grid(alpha=0.25, lw=0.5)
        if a == 0:
            ax.legend(fontsize=6.5, frameon=False)
    for b in range(len(names), nr * nc):
        axes[b // nc, b % nc].axis("off")
    fig.suptitle("The loss histories (narrow signal of record; k_q first narrow slip, k_u first top-gap closure, k_b first integer B other than 1)",
                 fontsize=10, color=INK)
    fig.savefig(PLOTS / "m5_64_losses.png", dpi=80)
    plt.close(fig)


def main():
    c6 = c6_record()
    rows = row_words(c6["met"])
    br, thr = branch_words(rows)
    xe = expectations(rows, br)
    out = dict(task="M5.64 stage S", controls=controls_summary(), C6=c6, rows=rows, branch_words=br, threshold=thr, expectations=xe,
               OW64_1="NOT SCORED, NOT RUN: a read of stage P, which did not run under this go",
               references=dict(radial_infinite=1457.674, ball_inscribed_6=1548.34, ball_circumscribed=1479.20, author_lattice_half_width_6=1466.2,
                               floor=EN.FLOOR))
    DATA.write_text(json.dumps(RD.jsonable(out), indent=1) + "\n")
    print("C6", c6["source_row"], "tries", c6["tries"], "met", c6["met"])
    for r in ROWS:
        q = rows[r]
        print(r, q["end"], "|", q["word"], "| wide", q["word_wide"], "| k_q", q["k_q"], "k_u", q["k_u"], "k_b", q["k_b"])
    print(json.dumps(br), json.dumps(thr))
    print({k: v["met"] for k, v in xe.items()})
    plot_sections(rows)
    plot_histories(rows)
    plot_losses(rows)


# ----------------------------------------------------------------------------- stage S2 (amendment 3): the print rows

S2_DATA = RESEARCH / "data" / "m5_64_stage_s2.json"
PRINT_ORDER = ("PA1000-96", "PA1000-144", "PB500-96", "PB500-144", "PB300-96", "PB300-144")
PRINT_K = {1000: ("PA1000-96", "PA1000-144"), 500: ("PB500-96", "PB500-144"), 300: ("PB300-96", "PB300-144")}


def s2_hist(rows_dir, name):
    f = rows_dir / name / "cont" / "history.jsonl"
    return [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()] if f.exists() else []


def print_words(rows_dir=None, names=PRINT_ORDER, by_k=None):
    """The words of the print rows (m5_64_reads.print_word on each row's own history, narrow of record, wide beside),
    checked against the word each row wrote at its end; HOLDS AT K per K; the K of the path rows (section III)."""
    rows_dir = Path(rows_dir) if rows_dir is not None else ST.S2_ROWS
    by_k = by_k if by_k is not None else PRINT_K
    out = {}
    for name in names:
        e = json.loads((rows_dir / f"{name}.end.json").read_text())
        H = s2_hist(rows_dir, name)
        end = e.get("end")
        rec = dict(cut=end == "CUT", not_run=end == "NOT RUN", end_word=end, h=e.get("h"), repeat=e.get("repeat_test"),
                   eps=(e.get("rest") or {}).get("eps"), G=e.get("G"))
        if end == "CRASHED":
            wn = ww = dict(word="no label", test=5, note="CRASHED")
        else:
            wn = RD.print_word(H, rec, "narrow")
            ww = RD.print_word(H, rec, "wide")

        def it(k):
            return None if k is None or not H else H[k]["iteration"]
        er = e.get("end_read") or {}
        tex = er.get("texture", {})
        rest = e.get("rest") or {}
        rest0 = e.get("rest_start") or {}
        c = e.get("continuation") or {}
        rt = e.get("repeat_test")
        rec_out = dict(row=name, K=e.get("K"), N=e.get("N"), print=(e.get("spec") or {}).get("print"), end=end, reason=e.get("reason"),
                       word=wn["word"], word_wide=ww["word"], word_in_row=e.get("word"), word_wide_in_row=e.get("word_wide"),
                       words_agree=bool(wn["word"] == e.get("word") and ww["word"] == e.get("word_wide")),
                       test=wn.get("test"), clauses=wn.get("clauses"), k_q=it(wn.get("k_q")), k_u=it(wn.get("k_u")), k_b=it(wn.get("k_b")),
                       k_n=it(wn.get("k_n")), k_q_wide=it(ww.get("k_q")), rho_t_at_k_u=wn.get("rho_t_at_k_u"), rE_ratio=wn.get("rE_ratio"),
                       E=e.get("E"), parts=e.get("parts"), G=e.get("G"), eps=rest.get("eps"), eps_rel=rest.get("eps_rel"), bar=rest.get("bar"),
                       eps_spectrum=rest.get("eps_spectrum"), eps_rotation=rest.get("eps_rotation"),
                       start=dict(E=rest0.get("E"), G=rest0.get("G"), eps_rel=rest0.get("eps_rel")),
                       continuation_end=c.get("end"), iteration=c.get("iteration"),
                       restarts=(len(c["segments"]) - 1) if c.get("segments") else None,
                       last_message=c["segments"][-1]["message"] if c.get("segments") else None,
                       B_end=er.get("B"), hopf_end=er.get("hopf"), degree_end=er.get("degree"), h_min_end=tex.get("h_min"),
                       g23_min_end=tex.get("g23_min"), r_E_end=tex.get("r_E"), slip_narrow_end=er.get("slip_narrow"), slip_wide_end=er.get("slip_wide"),
                       closure_end=er.get("closure"), exempt_I_end=er.get("exempt_I"), reads=len(H), gate=e.get("gate"),
                       print_only=wn["word"] != "HOLDS")
        if rt is not None:
            rec_out["repeat_test"] = {k: rt.get(k) for k in ("passed", "checks", "dE_rel", "E1", "E2", "B1", "B2", "dh_min",
                                                             "d_centroid_spacings", "new_kinds", "exempt_I", "second_end", "second_iteration")}
        if wn.get("k_u") is not None and H:
            ru = H[wn["k_u"]]
            rec_out["at_k_u"] = dict(rho_t_spacings=ru.get("rho_t_spacings"), closure_point=ru.get("closure_point"),
                                     closed_set=ru.get("closed_set"), top_closed_nodes=ru.get("top_closed_nodes"),
                                     closure_plaquettes=ru.get("closure_plaquettes"), slip_narrow=ru.get("slip_narrow"))
        if wn.get("k_q") is not None and H:
            rq = H[wn["k_q"]]
            rec_out["at_k_q"] = dict(slip_narrow=rq["slip_narrow"], slip_wide=rq["slip_wide"], counts=rq.get("counts"),
                                     min_margin=rq.get("min_margin"), closure=rq["closure"], B=rq["B"])
        out[name] = rec_out
    hk = {}
    for K, (a, b) in by_k.items():
        if a in out and b in out:
            hk[str(K)] = dict(rows=[a, b], words=[out[a]["word"], out[b]["word"]], word=RD.holds_at_k(out[a]["word"], out[b]["word"]))
    path_K = sorted(int(k) for k, v in hk.items() if v["word"] == "HOLDS AT K")
    path = dict(K=path_K, rule="print path rows at every K reading HOLDS AT K, N = 96 and 144, the lowest K first (amendment 3, section III)",
                result=("no K reads HOLDS AT K: no path row runs and the task ends at its static stage" if not path_K
                        else "path rows at K = " + ", ".join(str(k) for k in path_K) + " under a go of the path stage"))
    return out, hk, path


def s2_plot_histories(rows, rows_dir, path):
    names = [n for n in rows if rows[n]["print"] == "b"]
    fig, axes = plt.subplots(4, len(names), figsize=(4.2 * len(names), 11), constrained_layout=True, squeeze=False)
    for j, name in enumerate(names):
        H = s2_hist(rows_dir, name)
        rec = rows[name]
        pr = rec["print_only"]
        title = f"{name}: {rec['word']}" + (" (print)" if pr else "")
        axes[0, j].set_title(title, fontsize=9, color=INK)
        if not H:
            for i in range(4):
                axes[i, j].text(0.5, 0.5, rec["word"], ha="center", va="center", fontsize=9, color=INK2, transform=axes[i, j].transAxes)
            continue
        it = [r["iteration"] for r in H]
        col = GRID_COLORS.get(rec["N"], INK)
        ls = "--" if pr else "-"
        axes[0, j].plot(it, [r["texture"]["E"] for r in H], color=col, lw=1.5, ls=ls)
        axes[0, j].set_ylabel("E", fontsize=9)
        axes[1, j].plot(it, [r["texture"]["h_min"] for r in H], color=col, lw=1.5, ls=ls, label="h_min")
        axes[1, j].plot(it, [r["texture"]["g23_min"] for r in H], color=INK2, lw=1.0, ls=":", label="least g23")
        axes[1, j].set_ylim(0, 0.65)
        axes[1, j].legend(fontsize=7, frameon=False)
        hop = [r.get("hopf") if r.get("hopf") is not None else np.nan for r in H]
        axes[2, j].plot(it, hop, color=col, lw=1.5, ls=ls)
        axes[2, j].set_ylabel("Hopf read (gaps: not read)", fontsize=8)
        axes[2, j].ticklabel_format(axis="y", useOffset=False)
        axes[3, j].plot(it, [r["slip_narrow"] for r in H], color="#257de0", lw=1.4, label="narrow slip")
        axes[3, j].plot(it, [r["slip_wide"] for r in H], color="#f47230", lw=1.0, ls=":", label="wide slip")
        axes[3, j].plot(it, [(r.get("top_closed_nodes") or 0) + (r.get("closure_plaquettes") or 0) for r in H], color="#00b894", lw=1.4,
                        label="closure nodes + plaquettes")
        axes[3, j].set_xlabel("iteration", fontsize=9)
        axes[3, j].legend(fontsize=7, frameon=False)
        ax2 = axes[0, j].twinx()
        pts = [(0, rec["start"]["eps_rel"]), (it[-1], rec["eps_rel"])]
        ax2.semilogy([p[0] for p in pts], [p[1] for p in pts], "o", color=INK, ms=4)
        ax2.axhline(ST.REST_BAR, color=INK, lw=0.8, ls=":")
        ax2.set_ylabel("rest measure eps / max(|E|, 1) (dots; bar dotted)", fontsize=7)
        ax2.tick_params(labelsize=7)
        for i in range(4):
            axes[i, j].tick_params(labelsize=7, colors=INK2)
            axes[i, j].grid(alpha=0.25, lw=0.5)
    fig.suptitle("Stage S2: the descents of print (b) (reads every 10 iterations; dashed = no word, a print)", fontsize=11, color=INK)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def s2_start_M(name, rows_dir):
    spec = ST.PRINT_ROWS.get(name)
    if spec is None:
        return None
    try:
        z, _ = ST.s2_start_field(spec, rows_dir)
    except FileNotFoundError:
        return None
    row = ST.Row(spec)
    if spec["print"] == "b":
        z = row.perturbed(z, spec["seed"], ST.PRINT_AMP)
    return row.M_of(z)


def s2_plot_sections(rows, rows_dir, path):
    """The node plane nearest z = 0: the top gap h and the energy density of each start and each end."""
    cases = []
    for name in rows:
        rec = rows[name]
        tag = rec["word"] if not rec["print_only"] else f"{rec['word']}, print"
        Ms = s2_start_M(name, rows_dir) if rec["end"] not in ("NOT RUN",) else None
        f = rows_dir / name / "cont" / "end.npz"
        Me = np.array(np.load(f, allow_pickle=False)["M"]) if (f.exists() and rec["print"] == "b") else (Ms if rec["print"] == "a" else None)
        cases.append((name, rec["K"], Ms, Me, tag))
    fig, axes = plt.subplots(len(cases), 3, figsize=(11, 3.2 * len(cases)), constrained_layout=True, squeeze=False)
    for i, (name, K, Ms, Me, tag) in enumerate(cases):
        for j, (M, lab) in enumerate(((Ms, "start: top gap h (0.54 to 0.605)"), (Me, "end: top gap h (0.54 to 0.605)"), (Me, "end: energy density"))):
            ax = axes[i, j]
            if M is None:
                ax.text(0.5, 0.5, f"{name}: {tag}", ha="center", va="center", fontsize=9, color=INK2, transform=ax.transAxes)
                ax.axis("off")
                continue
            n = M.shape[0]
            x, h = EN.grid(n)
            k0 = int(np.argmin(np.abs(x - 0.0)))
            if j < 2:
                lam = lam_of(M[:, :, k0:k0 + 1])[:, :, 0]
                img, vmin, vmax, cmap = lam[..., 0] - lam[..., 1], 0.54, 0.605, "Blues_r"
            else:
                img, vmin, vmax, cmap = EN.energy_density(M, K)[0][:, :, k0], 0, None, "Blues"
            ext = [x[0], x[-1], x[0], x[-1]]
            im = ax.imshow(img.T, origin="lower", extent=ext, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{name} ({tag})\n{lab}, z = {x[k0]:.3f}", fontsize=8, color=INK)
            ax.set_xlim(-4, 4)
            ax.set_ylim(-4, 4)
            ax.tick_params(labelsize=7, colors=INK2)
            fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(labelsize=7)
    fig.savefig(path, dpi=72)
    plt.close(fig)


def s2_roughness(rows, rows_dir):
    """The added print of stage S2 (grid-scale roughness, m5_64_reads.roughness) on the start and the end of each print
    row (for the PA rows the stored end only), and per K the ratio of the ends at N = 144 and 96."""
    out = dict(ends={}, starts={}, ratio_144_96={}, h2_ratio=(EN.grid(144)[1] / EN.grid(96)[1]) ** 2)
    for name in rows:
        rec = rows[name]
        if rec["end"] in ("NOT RUN", "CUT", "CRASHED"):
            continue
        Ms = s2_start_M(name, rows_dir)
        if rec["print"] == "b":
            Me = np.array(np.load(rows_dir / name / "cont" / "end.npz", allow_pickle=False)["M"])
            out["starts"][name] = RD.roughness_reads(Ms)
        else:
            Me = Ms
        out["ends"][name] = RD.roughness_reads(Me)
    keys = ("M", "l1", "l2", "l3", "g12", "g23", "minor")
    for K, (a, b) in PRINT_K.items():
        if a in out["ends"] and b in out["ends"]:
            ra, rb = out["ends"][a], out["ends"][b]
            out["ratio_144_96"][str(K)] = {k: (rb[k]["rho"] / ra[k]["rho"] if (ra.get(k) and rb.get(k) and ra[k]["rho"]) else None) for k in keys}
    return out


def main_s2(rows_dir=None, data=None, plots=None, names=PRINT_ORDER, by_k=None):
    rows_dir = Path(rows_dir) if rows_dir is not None else ST.S2_ROWS
    data = Path(data) if data is not None else S2_DATA
    plots = Path(plots) if plots is not None else PLOTS
    rows, hk, path = print_words(rows_dir, names, by_k)
    c10 = json.loads(ST.C10_FILE.read_text()) if ST.C10_FILE.exists() else None
    rough = s2_roughness(rows, rows_dir)
    out = dict(task="M5.64 stage S2", rows=rows, holds_at_K=hk, path_rows=path,
               added_print_roughness=dict(
                   status="ADDED PRINT, not in the frozen plan: added after the author's post of 2026-12-03 19:04 UTC on discussion #186 and "
                          "after five of the six rows had ended, defined when all six had ended; no threshold, no word",
                   definition="rho_i = sum_n |f(n+e_i) - 2 f(n) + f(n-e_i)|^2 / sum_n |f(n+e_i) - f(n)|^2 over the nodes with both neighbors "
                              "along i inside the grid; rho = the same with both sums over the three directions; Frobenius norm for matrices",
                   fields="(a) M; (b) l1, l2, l3; (c) g12, g23; (d) the minor block M - l1 e1 e1^T",
                   note_starts="the start fields of the PB rows carry the seeded perturbation of the plan (1e-4), which raises their rho by construction",
                   **rough),
               energy_terms={n: rows[n]["parts"] for n in names},
               C10=None if c10 is None else dict(met=c10.get("met"), tag=c10.get("tag"), stored_ends=c10.get("stored_ends"), rows=c10.get("rows")),
               OW64_2="NOT SCORED, NOT RUN: read on path rows only, and no path row ran under the go of stage S2",
               OW64_1="withdrawn by its author (2026-12-03)", rest_bar=ST.REST_BAR)
    data.write_text(json.dumps(RD.jsonable(out), indent=1) + "\n")
    for n in names:
        q = rows[n]
        print(n, q["end"], "|", q["word"], "| wide", q["word_wide"], "| agrees with the row:", q["words_agree"], "| eps_rel", q["eps_rel"], "| B", q["B_end"])
    print(json.dumps(hk), json.dumps(path))
    s2_plot_histories(rows, rows_dir, plots / "m5_64_s2_histories.png")
    s2_plot_sections(rows, rows_dir, plots / "m5_64_s2_sections.png")


def main_regress(outdir):
    """The regression check of stage S2: the summary JSON and the plots of stage S regenerated from the run folder of
    stage S into outdir (the tracked files are not touched)."""
    global DATA, PLOTS
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    DATA = outdir / "m5_64_stage_s.json"
    PLOTS = outdir
    main()


if __name__ == "__main__":
    if "--regress" in sys.argv:
        main_regress(sys.argv[sys.argv.index("--regress") + 1])
    elif "--s2" in sys.argv:
        main_s2()
    else:
        main()
