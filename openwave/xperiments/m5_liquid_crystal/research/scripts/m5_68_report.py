"""M5.68 report: the tables of section 3.4 (part 0) from the end files of the rows; the tables of section 4.4 and
amendment 1 (part a) are added to this script with the words of part a.

Part 0 reads (m5_68_task_details.md, sections 3.3 to 3.5), per group (row set, delta) and per graft row:
    eps = |E_X - E_A| / E_A,  D = ||M_X - M_A|| / ||M_A - diag(1, delta, 0)|| over the free nodes,
    eps_AA, D_AA from the twin A2; f_eps = max(10 eps_AA, 1e-6), f_D = max(10 D_AA, 1e-3); control C2 met when
    eps_AA <= 1e-6 and D_AA <= 1e-2; the energy floor widened by (r_X + r_A) / E_A;
    the word by the first test of section 3.4 that holds (CUT, NOT CONVERGED, ONTO A, DISTINCT, HELD, DISTINCT, LEFT
    ON A KICK, or the descriptive word of test 6), with "(tail)" when a compared end is TAIL.
The rule is applied by m5_68_census.decide_graft (one code path for the rows and for this report).

EQUATION-TO-CODE MAP:
    the group table (A, A2, floors, C2, the continuation trigger)    group_table
    the word table per (term set, seed, R_g, delta, box)             graft_table
    the census's own-wall energies of M5.21.2b printed beside        census_record
    markdown and JSON output                                         part0_report

MODES (from this folder):
    python3 -I m5_68_report.py --part0 [--rows ../checkpoints/m5_68/rows] [--out-md FILE] [--out-json FILE] [--plots]
    (the record: --out-json ../data/m5_68_part0.json --plots, plots ../plots/m5_68_part0_*.png)
    python3 -I m5_68_report.py --selftest       (mock end files and toy fields under the run folder; no row is read)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_68_census as C  # noqa: E402

K_DIR = HERE.parent / "checkpoints" / "m5_68"
SET_LABEL = {"P0T1": "P0-T1", "P0T2": "P0-T2", "P0R": "P0-R", "P0L": "P0-L"}


def fmt(x, p=6):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if not math.isfinite(x):
        return "inf" if x > 0 else "nan"
    if x == 0:
        return "0"
    if abs(x) >= 1e-3 and abs(x) < 1e4:
        return f"{x:.{p}g}"
    return f"{x:.3e}"


def census_record(path=C.CENSUS_JSON):
    """the own-wall rows of M5.21.2b at N = 48: (term, seed letter, delta) -> (E_end, stop, tag)."""
    out = {}
    if not Path(path).exists():
        return out
    J = json.loads(Path(path).read_text())
    for tag, r in J.items():
        if r.get("n") == 48 and r.get("stencil") == "sym" and r.get("eps") == 0.0 and r.get("seed") in "ABC" \
                and r.get("bc") == "pinned" and tag.startswith("c48_"):
            out[(r["term"], r["seed"], float(r["delta"]))] = (r["E_end"], r["stop"], tag)
    return out


def end_or_none(rows, uid):
    e = C.read_end(rows, uid)
    return e or {}


def group_table(rows):
    out = []
    for s, S in C.SETS.items():
        for d in S["deltas"]:
            G = C.group_id(s, d)
            eA, eA2 = end_or_none(rows, f"{G}_A"), end_or_none(rows, f"{G}_A2")
            cA, cA2 = end_or_none(rows, f"{G}_A_cont"), end_or_none(rows, f"{G}_A2_cont")
            row = dict(group=G, set=SET_LABEL[s], term=S["term"], delta=d, N=S["N"], L=S["L"],
                       A_end=eA.get("end"), A_E=eA.get("E"), A_r=eA.get("r_proj"), A_xr=eA.get("xstencil_ratio"),
                       A2_end=eA2.get("end"), A2_E=eA2.get("E"), A_cont=cA.get("end"), A2_cont=cA2.get("end"),
                       A_cont_E=cA.get("E"), A2_cont_E=cA2.get("E"))
            dec = rows / f"{G}_A_cont" / "decision.json"
            if dec.exists():
                pl = json.loads(dec.read_text()).get("plan", {})
                row["below_at_base"] = pl.get("below")
            ia, ia2 = C.final_id(rows, f"{G}_A"), C.final_id(rows, f"{G}_A2")
            fa, fa2 = C.read_end(rows, ia), C.read_end(rows, ia2)
            if fa and fa2 and fa.get("end") in C.VALID_ENDS and fa2.get("end") in C.VALID_ENDS:
                u = C.UNITS[f"{G}_A"]
                free = C.free_of(u)
                MA, MA2 = C.load_field(rows, ia)[0], C.load_field(rows, ia2)[0]
                fl = C.floors_of(fa["E"], fa2["E"], C.dist(MA2, MA, MA, d, free))
                row.update(final_A=ia, final_A2=ia2, **fl)
                row["xr_flag"] = bool(fa.get("xstencil_ratio", 0) > 1.5)
            rec = census_record().get((S["term"], "A", float(d))) if S["N"] == 48 and S["L"] == 48.0 else None
            row["census_A_own_wall"] = (f"{rec[0]:.7g} ({rec[2]}, {rec[1]})" if rec else "not on record")
            out.append(row)
    return out


def row_table(rows):
    """the reads of section 3.3 per row (base rows and continuations that ran)."""
    out = []
    for uid, u in C.UNITS.items():
        if u["kind"] == "kick":
            continue
        e = C.read_end(rows, uid)
        if e is None or (u["kind"] == "cont" and not e.get("ran")):
            continue
        out.append(dict(id=uid, set=SET_LABEL[u["set"]], term=u["term"], delta=u["delta"], seed=u["tok"],
                        box=f"N {u['N']}, L {u['L']:g}", end=e.get("end"), iterations=e.get("iterations"),
                        stop=e.get("stop"), r=e.get("r_proj"), r_infinite=e.get("r_infinite"), E=e.get("E"),
                        E_u=e.get("E_u"), E_d=e.get("E_d"), E_v=e.get("E_v"), virial=e.get("virial_resid"),
                        xr=e.get("xstencil_ratio"), ret_own=(e.get("retention_own") or {}).get("mean"),
                        ret_A=(e.get("retention_A") or {}).get("mean"), r_half=e.get("r_half"),
                        min_gap=e.get("min_gap"), E_seed=e.get("E_seed"), evals=e.get("evals"),
                        peak_rss_gb=e.get("peak_rss_gb"),
                        fmax_last_logged=(e.get("hist_tail") or [{}])[-1].get("fmax"),
                        fmax_last_logged_note="the largest force at the last logged iteration (a multiple of 500), "
                                              "not at the end iteration of a row that stopped at f_tol"))
    return out


SECTION_3_5 = {
    "ONTO A": ("a core of the X seed of radius 7 does not hold inside this A exterior on OpenWave's instrument",
               "the same for a graft as large as the box allows",
               "that no X state exists in one exterior; anything about the author's own construction"),
    "descriptive": ("only the energy relation and the distance read", "the same",
                    "a basin, a distinct state, or anything about the statement"),
    "DISTINCT, HELD": ("a state other than A holds in one exterior from this graft", "the same",
                       "a refutation of the author's run; that the state is the census's B or C state"),
    "DISTINCT, LEFT ON A KICK": ("the graft stopped at a point a 2 percent kick leaves", "the same", "a minimum"),
}


def section_3_5(word, Rg):
    if word.startswith("ONTO A"):
        k = "ONTO A"
    elif word.startswith("DISTINCT, HELD"):
        k = "DISTINCT, HELD"
    elif word.startswith("DISTINCT, LEFT"):
        k = "DISTINCT, LEFT ON A KICK"
    elif word.split(",")[0] in ("BELOW THE A END", "LEVEL WITH THE A END", "ABOVE THE A END"):
        k = "descriptive"
    else:
        return ("section 3.5 has no row for this word: nothing about the statement is read", "")
    says = SECTION_3_5[k][0] if Rg == 7.0 else SECTION_3_5[k][1]
    return (says, SECTION_3_5[k][2])


def graft_table(rows, record):
    out = []
    for s, S in C.SETS.items():
        for d in S["deltas"]:
            G = C.group_id(s, d)
            for t in S["seeds"]:
                if t not in C.GRAFTS:
                    continue
                X, r_c, Rg = C.parse_token(t)
                res = C.decide_graft(rows, G, t)
                cmp = res["compare"]
                fid = cmp.get("ids", {}).get(t, f"{G}_{t}")
                eX = end_or_none(rows, fid)
                k = end_or_none(rows, f"{G}_{t}_kick")
                rec = record.get((S["term"], X, float(d))) if S["N"] == 48 and S["L"] == 48.0 else None
                out.append(dict(
                    group=G, set=SET_LABEL[s], term=S["term"], seed=X, R_g=Rg, delta=d,
                    box=f"N {S['N']}, L {S['L']:g}",
                    word=res["word"], test=res.get("test"), E_X=cmp.get("E_X"), E_A=cmp.get("E_A"),
                    signed=cmp.get("signed"), eps=cmp.get("eps"), D=cmp.get("D"),
                    f_eps_widened=cmp.get("f_eps_widened"), f_D=(cmp.get("floors") or {}).get("f_D"),
                    ends=cmp.get("ends"), final_ids=cmp.get("ids"), X_end=eX.get("end"), r_X=cmp.get("r_X"),
                    virial=eX.get("virial_resid"), xr=eX.get("xstencil_ratio"),
                    ret_own=(eX.get("retention_own") or {}).get("mean"),
                    ret_A=(eX.get("retention_A") or {}).get("mean"),
                    r_half=eX.get("r_half"), min_gap=eX.get("min_gap"),
                    kick_end=k.get("end"), kick_reason=k.get("reason"), kick_E_rel=k.get("kick_E_rel"),
                    kick_D=k.get("kick_D"), census_own_wall_E=(rec[0] if rec else None),
                    census_own_wall=(f"{rec[2]}, {rec[1]}" if rec else "not on record")))
    return out


def md_table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(lines)


def part0_report(rows, out_md=None, out_json=None):
    rows = Path(rows)
    record = census_record()
    gt = group_table(rows)
    wt = graft_table(rows, record)
    md = ["## Part 0, the groups (A row, twin, floors, control C2)", ""]
    md.append(md_table(
        ["Set", "Term Set", "Delta", "Box", "A End", "E_A", "A2 End", "E_A2", "A Continued", "eps_AA", "D_AA",
         "f_eps", "f_D", "C2 Met", "xstencil_ratio Of A"],
        [[g["set"], g["term"], fmt(g["delta"]), f"N {g['N']}, L {g['L']:g}", fmt(g["A_end"]), fmt(g["A_E"], 9),
          fmt(g["A2_end"]), fmt(g["A2_E"], 9), fmt(g.get("A_cont")), fmt(g.get("eps_AA")), fmt(g.get("D_AA")),
          fmt(g.get("f_eps")), fmt(g.get("f_D")), fmt(g.get("c2_met")), fmt(g.get("A_xr"), 4)] for g in gt]))
    md += ["", "## Part 0, the words per graft row", ""]
    md.append(md_table(
        ["Set", "Term Set", "Seed", "R_g", "Delta", "Box", "Word", "E_X", "E_A", "(E_X - E_A) / E_A", "D",
         "Kicked Arm", "Census Own Wall E"],
        [[w["set"], w["term"], w["seed"], fmt(w["R_g"]), fmt(w["delta"]), w["box"], w["word"],
          fmt(w["E_X"], 9),
          fmt(w["E_A"], 9), fmt(w["signed"]), fmt(w["D"]), fmt(w["kick_end"]),
          (fmt(w["census_own_wall_E"], 7) if w["census_own_wall_E"] is not None else "not on record")] for w in wt]))
    md += ["", "## Part 0, the reads per graft row", ""]
    md.append(md_table(
        ["Set", "Seed", "R_g", "Delta", "X End", "Virial", "xstencil_ratio", "Retention Own", "Retention A", "r_1/2",
         "Least Gap", "f_eps Widened", "f_D"],
        [[w["set"], w["seed"], fmt(w["R_g"]), fmt(w["delta"]), fmt(w["X_end"]), fmt(w["virial"], 4), fmt(w["xr"], 4),
          fmt(w["ret_own"], 4), fmt(w["ret_A"], 4), fmt(w["r_half"], 4), fmt(w["min_gap"]),
          fmt(w["f_eps_widened"]), fmt(w["f_D"])] for w in wt]))
    md += ["", "## Part 0, what each word says about the author's statement (section 3.5)", ""]
    md.append(md_table(
        ["Set", "Seed", "R_g", "Delta", "Word", "What It Says", "What It Does Not Say"],
        [[w["set"], w["seed"], fmt(w["R_g"]), fmt(w["delta"]), w["word"], *section_3_5(w["word"], w["R_g"])]
         for w in wt]))
    rt = row_table(rows)
    md += ["", "## Part 0, the reads of section 3.3 per row (prints: a read carries no word by itself)", ""]
    md.append(md_table(
        ["Row", "End", "Iterations", "r", "E", "E_u", "E_V", "Virial", "xstencil_ratio", "Retention Own",
         "Retention A", "r_1/2", "Least Gap"],
        [[r["id"], r["end"], fmt(r["iterations"]), ("inf" if r["r_infinite"] else fmt(r["r"])), fmt(r["E"], 9),
          fmt(r["E_u"], 7), fmt(r["E_v"], 7), fmt(r["virial"], 4), fmt(r["xr"], 4), fmt(r["ret_own"], 4),
          fmt(r["ret_A"], 4), fmt(r["r_half"], 4), fmt(r["min_gap"])] for r in rt]))
    counts = {}
    for uid in C.UNITS:
        e = C.read_end(rows, uid)
        k = (C.UNITS[uid]["kind"], (e or {}).get("end"))
        counts[f"{k[0]} {k[1]}"] = counts.get(f"{k[0]} {k[1]}", 0) + 1
    wcount = {}
    for w in wt:
        wcount[w["word"]] = wcount.get(w["word"], 0) + 1
    md += ["", "## Part 0, counts", "", md_table(["Unit Kind And End", "Count"], sorted(counts.items())), "",
           md_table(["Word", "Count"], sorted(wcount.items()))]
    text = "\n".join(md) + "\n"
    summary = dict(groups=gt, grafts=wt, rows=rt, end_counts=counts, word_counts=wcount)
    if out_md:
        Path(out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(out_md).write_text(text)
    if out_json:
        C.write_json(out_json, summary)
    return text, summary


# ----------------------------------------------------------------------------- plots
PLOTS = HERE.parent / "plots"
SEED_ORDER = ("A", "A2", "B7", "C7", "B19", "C19")
SEED_COLOR = dict(zip(SEED_ORDER, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")))
SEED_STYLE = dict(zip(SEED_ORDER, ("-", "--", "-", "-.", ":", (0, (5, 1, 1, 1)))))


def history(rows, uid):
    """the energy history of a row: the logged energies stored with its last checkpoint and its end file."""
    h = {}
    ck = Path(rows) / uid / "ckpt.npz"
    if ck.exists():
        c = np.load(ck, allow_pickle=False)
        for x in json.loads(str(c["hist"])):
            h[x["it"]] = x["E"]
    e = C.read_end(rows, uid) or {}
    for x in e.get("hist_tail") or []:
        h[x["it"]] = x["E"]
    its = sorted(h)
    return np.array(its, float), np.array([h[i] for i in its])


def word_lookup(wt):
    return {(w["group"], f"{w['seed']}{int(w['R_g'])}"): w["word"] for w in wt}


def plot_histories(rows, wt, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    words = word_lookup(wt)
    groups = [(s, d) for s, S in C.SETS.items() for d in S["deltas"]]
    fig, axs = plt.subplots(2, 4, figsize=(17, 8), sharex=False)
    for ax, (s, d) in zip(axs.ravel(), groups):
        G = C.group_id(s, d)
        eA = (C.read_end(rows, f"{G}_A") or {}).get("E")
        for t in C.SETS[s]["seeds"]:
            it, E = history(rows, f"{G}_{t}")
            if len(it) == 0 or eA is None:
                continue
            end = (C.read_end(rows, f"{G}_{t}") or {}).get("end")
            lab = f"{t}: {end}" + (f"; {words.get((G, t))}" if t in C.GRAFTS else "")
            ax.plot(it, (E - eA) / eA, color=SEED_COLOR[t], ls=SEED_STYLE[t], lw=1.6, label=lab)
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.axhline(0.0, color="#999999", lw=0.8)
        ax.set_title(f"{SET_LABEL[s]}, delta {d:g}, N {C.SETS[s]['N']}, L {C.SETS[s]['L']:g}", fontsize=10)
        ax.set_xlabel("FIRE iteration", fontsize=9)
        ax.set_ylabel("(E - E_A,end) / E_A,end", fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=6.5, loc="upper right", frameon=False)
    fig.suptitle("M5.68 part 0: energy of every row against its group's A end (logged every 500 iterations). "
                 "Words per section 3.4 in the legends; curves are prints.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=90)
    plt.close(fig)


def plot_fields(rows, G, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = G.split("_d")[0]
    seeds = C.SETS[s]["seeds"]
    fig, axs = plt.subplots(2, len(seeds), figsize=(3.0 * len(seeds) + 1.2, 6.4))
    imgs = []
    vals = []
    for t in seeds:
        u = C.UNITS[f"{G}_{t}"]
        cfg = C.cfg_of(u)
        M0, _ = C.graft_seed(u["N"], cfg["h"], u["delta"], t)
        e = C.read_end(rows, f"{G}_{t}") or {}
        M1 = C.load_field(rows, f"{G}_{t}")[0] if e.get("field") else None
        k = u["N"] // 2
        pair = []
        for M in (M0, M1):
            if M is None:
                pair.append(None)
                continue
            v = C.I0.v_density(M[:, :, k], cfg)
            pair.append(np.log10(v + 1e-12))
            vals.append(pair[-1])
        imgs.append((t, u, e, pair))
    allv = np.concatenate([v.ravel() for v in vals])
    lo, hi = np.percentile(allv, 2), np.percentile(allv, 99.9)
    im = None
    for j, (t, u, e, pair) in enumerate(imgs):
        half = u["L"] / 2
        for i, (lab, F) in enumerate((("seed", pair[0]), (f"end: {e.get('end')}", pair[1]))):
            ax = axs[i, j]
            if F is not None:
                im = ax.imshow(F.T, origin="lower", extent=(-half, half, -half, half), vmin=lo, vmax=hi,
                               cmap="viridis")
            ax.set_title(f"{t}, {lab}", fontsize=9)
            ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=axs, shrink=0.8, label="log10 of the potential density on the plane z = h/2")
    fig.suptitle(f"M5.68 part 0, {SET_LABEL[s]}, delta {C.UNITS[f'{G}_A']['delta']:g}: the plane through the core, "
                 "each seed (top) and its end (bottom); one colour scale (prints)", fontsize=10)
    fig.savefig(out, dpi=80)
    plt.close(fig)


def plot_eps_D(wt, gt, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    set_col = {"P0-T1": "#257de0", "P0-T2": "#f47230", "P0-R": "#00b894", "P0-L": "#6a4ce2"}
    seen = set()
    for w in wt:
        if w["signed"] is None or w["D"] is None:
            continue
        wd = w["word"]
        m = "x" if wd == "NOT CONVERGED" else ("s" if wd.startswith("no label") else "o")
        key = (w["set"], m)
        lab = None
        if key not in seen:
            seen.add(key)
            kind = {"x": "NOT CONVERGED (print)", "s": "no label, C2 not met (print)", "o": "a word of test 6"}[m]
            lab = f"{w['set']}: {kind}"
        ax.scatter(w["D"], w["signed"], marker=m, s=60, color=set_col[w["set"]], label=lab,
                   facecolors=(set_col[w["set"]] if m != "o" else "none"), linewidths=1.6)
        ax.annotate(f"{w['seed']}{int(w['R_g'])} d{w['delta']:g}", (w["D"], w["signed"]), fontsize=6,
                    xytext=(4, 3), textcoords="offset points", color="#444444")
    ax.axvline(0.10, color="#999999", lw=0.8, ls="--")
    for y in (1e-3, -1e-3):
        ax.axhline(y, color="#999999", lw=0.8, ls=":")
    ax.text(0.102, 0.3, "D = 0.10 (test 4, test 6)", fontsize=7, color="#666666")
    ax.text(0.0105, 1.25e-3, "+-1e-3 (test 4)", fontsize=7, color="#666666")
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.set_xlabel("D = |M_X - M_A| / |M_A - vac| over the free nodes", fontsize=9)
    ax.set_ylabel("(E_X - E_A) / E_A", fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.set_title("M5.68 part 0: every graft against its A end (section 3.4)\ncrosses and squares are prints "
                 "with no word past test 2; circles carry the descriptive word of test 6", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def part0_plots(rows, summary):
    PLOTS.mkdir(exist_ok=True)
    outs = [PLOTS / "m5_68_part0_histories.png", PLOTS / "m5_68_part0_eps_D.png"]
    plot_histories(Path(rows), summary["grafts"], outs[0])
    plot_eps_D(summary["grafts"], summary["groups"], outs[1])
    for G in ("P0T1_d0.3", "P0T1_d0.03", "P0T2_d0.03", "P0L_d0.3"):
        o = PLOTS / f"m5_68_part0_fields_{G.replace('.', 'p')}.png"
        plot_fields(Path(rows), G, o)
        outs.append(o)
    return outs


# ----------------------------------------------------------------------------- self-test on mock end files
def selftest():
    import tempfile
    ok = True
    n = 8
    rng = np.random.default_rng(9)
    base = np.zeros((n, n, n, 3, 3))
    base[:] = np.diag([1.0, 0.3, 0.0])
    base = base + 0.1 * rng.normal(size=base.shape)
    base = 0.5 * (base + base.swapaxes(-1, -2))
    saved = {k: dict(v) for k, v in C.UNITS.items()}
    G = "P0T1_d0.3"
    with tempfile.TemporaryDirectory(dir=str(K_DIR / "b0")) as td:
        rows = Path(td)
        try:
            for uid in list(C.UNITS):
                if C.UNITS[uid]["group"] == G:
                    C.UNITS[uid] = dict(C.UNITS[uid], N=n, L=8.0)

            def put(uid, E, end="F_TOL", M=None, ran=True, **kw):
                p = rows / uid
                p.mkdir(parents=True, exist_ok=True)
                C.write_json(p / "end.json", dict(id=uid, end=end, E=E, r_proj=0.0, r_infinite=False, ran=ran,
                                                  xstencil_ratio=1.1, virial_resid=-0.3, retention_own={"mean": 0.7},
                                                  retention_A={"mean": 0.7}, r_half=10.0, min_gap=1e-3, **kw))
                if M is not None:
                    C._save_npz(p / "end_state.npz", M=M, v=np.zeros_like(M), dt=0.02, alpha=0.1, n_up=0)
            put(f"{G}_A", 5.0, M=base)
            put(f"{G}_A2", 5.0 + 1e-7, M=base + 1e-6)
            put(f"{G}_B7", 5.0 + 2e-7, M=base + 2e-6)                      # ONTO A
            put(f"{G}_C7", 5.3, M=base + 0.5)                              # DISTINCT: the kick held
            put(f"{G}_C7_kick", 5.3 + 1e-6, kick_E=5.3 + 1e-6, kick_D=0.001, kick_E_rel=2e-7)
            put(f"{G}_B19", 5.2, end="TAIL", M=base + 0.005)               # descriptive, tail
            put(f"{G}_C19", None, end="CUT", ran=True)
            for t in ("A", "A2", "B7", "C7", "B19", "C19"):
                put(f"{G}_{t}_cont", None, end="NOT RUN", ran=False)
            text, summ = part0_report(rows, out_md=K_DIR / "b0" / "mock" / "report_part0_mock.md",
                                      out_json=K_DIR / "b0" / "mock" / "report_part0_mock.json")
            words = {(w["group"], w["seed"], w["R_g"]): w["word"] for w in summ["grafts"]}
            want = {(G, "B", 7.0): "ONTO A", (G, "C", 7.0): "DISTINCT, HELD, higher than A",
                    (G, "B", 19.0): "ABOVE THE A END, NEAR A (tail)", (G, "C", 19.0): "CUT"}
            bad = {k: (words.get(k), v) for k, v in want.items() if words.get(k) != v}
            others = [w["word"] for w in summ["grafts"] if w["group"] != G]
            ok = not bad and all(x == "CUT" for x in others) and len(summ["grafts"]) == 22 and \
                len(summ["groups"]) == 8 and "| Set |" in text
            bad_s = {str(k): v for k, v in bad.items()}
            print(("PASS" if ok else "FAIL"), "report_part0_mock", json.dumps(dict(bad=bad_s, n=len(summ["grafts"]))))
        finally:
            C.UNITS.clear()
            C.UNITS.update(saved)
    print("SELFTEST", "GREEN" if ok else "RED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part0", action="store_true")
    ap.add_argument("--rows", default=str(K_DIR / "rows"))
    ap.add_argument("--out-md", default=str(K_DIR / "b0" / "report_part0.md"))
    ap.add_argument("--out-json", default=str(K_DIR / "b0" / "report_part0.json"))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.part0:
        text, summ = part0_report(a.rows, a.out_md, a.out_json)
        print(text)
        if a.plots:
            for o in part0_plots(a.rows, summ):
                print("plot", o.name, o.stat().st_size)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
