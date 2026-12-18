"""M5.71.4, the report: the summary, the plot and the findings page's tables, read from the record (read 2).

A reader written after the words, outside the frozen set. It decides no word: every word and number it prints is
copied from the result files of the run folder, `read_2/items/*.json` and `read_2/words.json`. Two things are
computed here, both printed with no word: the spectra of (N5) drawn in panel (b) of the plot (from the functions of
`m5_71_4_stretch.py`, whose sha256 must equal the one the record names); the compare of the two reads over the
values both hold; the content of the wave found first at each channel of 6c, read again at its crossing, so that a
name decided by round-off (two equal shares) is marked; a recount of the incompressible medium at the zone's corner,
where the record's scan ends; the trends of 6c with a tolerance on equal k_*; the free member at C = L, a closed form
of (N3).

    python3 -I m5_71_4_report.py --summary ../data/m5_71_4_summary.json --plots ../plots \
        --tables <run folder>/m5_71_4_tables.md

The run folder defaults to ../checkpoints/m5_71_4/run beside this script (local, not tracked); --run names another.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import ast  # noqa: E402
import collections  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN_DEFAULT = HERE.parent / "checkpoints" / "m5_71_4" / "run"
SCRIPT = HERE / "m5_71_4_stretch.py"
BLUE, AQUA, YELLOW, VIOLET = "#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"
PLACES = ("along", "across", "face diagonal across", "face diagonal through e_L", "body diagonal", "zone", "all")
TIE = "equal shares of the body's turn and a stretch wave"
TIE_REL = 1e-9         # two shares within this (relative) are equal: the name is then decided by round-off
TREND_REL = 1e-9       # two k_* within this (relative) are equal, for the trends printed beside the record's
WAVE_SHORT = {TIE: "turn = stretch (equal shares)", "a stretch wave": "stretch", "the body's turn": "body's turn",
              "the longitudinal wave of the displacement": "longitudinal (displacement)",
              "a transverse wave of the displacement (the review's light)": "transverse (displacement)",
              "the body's change of size": "body's size"}


# ============================================================================ loading
def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(run):
    r2 = run / "read_2"
    items = {p.stem: json.loads(p.read_text()) for p in sorted((r2 / "items").glob("*.json"))}
    rec = dict(items=items, words=json.loads((r2 / "words.json").read_text()),
               summary=json.loads((r2 / "summary_run.json").read_text()),
               words_1=json.loads((run / "read_1" / "words.json").read_text()),
               summary_1=json.loads((run / "read_1" / "summary_run.json").read_text()),
               tries=json.loads((run / "check_tries.json").read_text()),
               try_changes=json.loads((run / "try_changes.json").read_text()),
               identity_2=sha256(run / "scripts_frozen" / "MANIFEST.txt"),
               identity_1=sha256(run / "scripts_frozen_prev1" / "MANIFEST.txt"),
               script_1=sha256(run / "scripts_frozen_prev1" / "m5_71_4_stretch.py"))
    return rec


def res(rec, name):
    return rec["items"][name]["result"]


def words(rec):
    return rec["words"]["words"]["words"]


def expected(rec):
    return {r["key"]: r["expected"] for r in rec["words"]["beside"]["rows"]}


def word_of(w):
    if "outcomes" in w:
        return " + ".join(w["outcomes"])
    return w.get("word")


def g(x, n=4):
    """a number as printed on the page"""
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if x == 0:
        return "0"
    a = abs(x)
    if 1e-3 <= a < 1e5:
        return f"{x:.{n}g}"
    return f"{x:.{max(n - 1, 1)}e}"


def cell(c):
    """a table cell: a literal pipe escaped; k_* in a code span, so the underscore and the star stay literal"""
    return str(c).replace("|", "\\|").replace("k_*", "`k_*`")


def md(rows, head):
    out = ["| " + " | ".join(cell(h) for h in head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for r in rows:
        out.append("| " + " | ".join(cell(c) for c in r) + " |")
    return "\n".join(out)


# ============================================================================ the compare of the two reads
def leaves(x, p=""):
    if isinstance(x, dict):
        for k in sorted(x):
            yield from leaves(x[k], f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{p}[{i}]")
    else:
        yield p, x


def compare_reads(run):
    out, tot, nd = {}, 0, 0
    for fa in sorted((run / "read_1" / "items").glob("*.json")):
        fb = run / "read_2" / "items" / fa.name
        a, b = dict(leaves(json.loads(fa.read_text()))), dict(leaves(json.loads(fb.read_text())))
        common = [k for k in a if k in b and k != "/read"]
        d = [k for k in common if a[k] != b[k]]
        tot += len(common)
        nd += len(d)
        out[fa.name] = dict(compared=len(common), differ=d, only_read_2=[k for k in b if k not in a],
                            only_read_1=[k for k in a if k not in b], bytes_equal=fa.read_bytes() == fb.read_bytes())
    return dict(compared=tot, differences=nd, files=out,
                note="the leaf /read (1 or 2) is left out of the compare; every file carries it")


# ============================================================================ the summary
def members_2d(rec):
    out = []
    for part in ("part_2", "part_3"):
        for m in res(rec, part)["members"]:
            w = words(rec)
            key = m["key"]
            row = dict(key=key, member=m["member"], law_f=m["law_f"], kappa_over_k=m["kappa_over_k"],
                       words={c: word_of(w[f"{key}|{c}"]) for c in ("B1", "B2", "B3", "B4", "law")},
                       expected={c: expected(rec).get(f"{key}|{c}") for c in ("B1", "B2", "B3", "B4", "law")},
                       law=dict(exponent=w[f"{key}|law"].get("exponent"),
                                rate_slope=w[f"{key}|law"].get("rate_slope"),
                                split_at_J_1e_3=m["law"]["splits"][-1], rate_at_J_1e_3=m["law"]["rates"][-1],
                                rate_at_J_1e_10=m["law"]["rates"][0], Js=m["law"]["Js"],
                                splits=m["law"]["splits"], rates=m["law"]["rates"]),
                       B2=w[f"{key}|B2"].get("difference") or dict(constant=w[f"{key}|B2"].get("constant")),
                       B3_curvature=m["B3"]["curvature"], I_eff_ends=m["printed"]["I_eff_ends"],
                       states=[dict(J=s["J"], E=s["least"]["E"], least_is_clock=s["least_is_clock"],
                                    n_converged=s["n_converged"]) for s in m["printed"]["states"]])
            if "zero_steps_closed" in m["law"]:
                row["law"]["zero_steps_closed"] = m["law"]["zero_steps_closed"]
                row["law"]["zero_worst_margin"] = min(z["worst_margin"] for z in m["law"]["zero_steps"])
            out.append(row)
    return out


def point_compact(p):
    def wc(w):
        d = dict(word=w["word"])
        if w["word"] != "NO CHANNEL":
            d.update(direction=w.get("direction"), k_star_a=w.get("k_star_a"), wave=w.get("wave"),
                     overlap=w.get("overlap"))
        if w.get("not_fed"):
            d["not_fed"] = sorted({x["wave"] if isinstance(x, dict) else x for x in w["not_fed"]})
        return d
    return dict(par={k: p["par"][k] for k in ("mu_c", "mu_m", "A", "m")}, omega0=p["omega0"],
                words={k: wc(v) for k, v in p["w"].items()},
                incompressible={k: p["incompressible"][k]["word"] for k in PLACES},
                crossings=p["crossings"], near_bar=p["near_bar"], kappa_per_body=p["kappa_per_body"],
                speeds=p["speeds"], D=p["D"])


def counts_6c(pts, key="w", ties=()):
    by_place = {pl: collections.Counter(p[key][pl]["word"] for p in pts) for pl in PLACES}
    by_par = {}
    for prm in ("mu_c", "mu_m", "A", "m"):
        c = collections.defaultdict(collections.Counter)
        for p in pts:
            c[p["par"][prm]][p[key]["all"]["word"]] += 1
        by_par[prm] = {f"{v:g}": dict(c[v]) for v in sorted(c)}
    waves = collections.Counter(TIE if i in ties else p[key]["all"].get("wave") for i, p in enumerate(pts)
                                if p[key]["all"]["word"] != "NO CHANNEL")
    dirs = collections.Counter(p[key]["all"].get("direction") for p in pts if p[key]["all"]["word"] != "NO CHANNEL")
    return dict(by_place={k: dict(v) for k, v in by_place.items()}, by_parameter=by_par, waves=dict(waves),
                first_direction=dict(dirs))


def speeds_summary(pts):
    rows = {}
    for p in pts:
        s = p["speeds"]
        ct = s["transverse"]
        near = min(abs(x / ct - 1) for x in s["stretch"])
        k = (p["par"]["mu_m"], p["par"]["A"], p["par"]["m"])
        rows[k] = dict(mu_m=k[0], A=k[1], m=k[2], transverse=ct, longitudinal=s["longitudinal"],
                       stretch=s["stretch"], nearest_stretch_to_transverse=near)
    return sorted(rows.values(), key=lambda r: (r["mu_m"], r["A"], r["m"]))


def stretch_closed(par):
    """the stretch waves' speeds at long wavelength from 6a's closed forms, c^2 = omega_0 D (sectors 0, 1, 1, 2, 2)"""
    D = {0: (par["A"] + 8 * par["mu_e"] ** 2 / (3 * par["rho"] * 2 * (par["mu_e"] + par["mu_m"]) / par["m"])),
         1: (par["A"] + 2 * par["mu_e"] ** 2 / (par["rho"] * 2 * (par["mu_e"] + par["mu_m"]) / par["m"])),
         2: par["A"]}
    return sorted(math.sqrt(D[s_] / par["m"]) for s_ in (2, 2, 1, 1, 0))


def speeds_check(pts):
    """the record's speeds against the closed forms: the stretch speeds from 6a, the displacement's from the
    stiffnesses in series"""
    worst = 0.0
    for p in pts:
        par = p["par"]
        cl = stretch_closed(par)
        rs = sorted(p["speeds"]["stretch"])
        worst = max(worst, max(abs(a - b) for a, b in zip(cl, rs)))
        mus = par["mu_e"] * par["mu_m"] / (par["mu_e"] + par["mu_m"])
        worst = max(worst, abs(p["speeds"]["transverse"] - math.sqrt(mus / par["rho"])))
    return worst


def first_find(S, p):
    """the crossing of the first find of the place "all" at one point of the record, and its wave's content read
    again there; the name the record gives it, and whether its two largest shares are equal to TIE_REL"""
    w = p["w"]["all"]
    par = p["par"]
    d = w["direction"]
    if d == "zone point":
        qs = [f["q_star"] for f in p["finds"]["zone"]["finds"]
              if any(abs(x[0] - w["k_star_a"]) <= 1e-12 * x[0] and x[1] == w["overlap"]
                     for x in f["k_star_a_and_overlap"])]
        q = qs[0]
    else:
        dv = np.array(dict(S.SCAN_H3)[d], float)
        q = float(np.linalg.norm(S.lattice_qvec(w["k_star"] * dv / np.linalg.norm(dv), par["a"])))
    cr = [c for c in p["crossings"] if abs(c["q_star"] - q) <= 1e-9 * q]
    c = cr[0]
    split = S.split_vectors(np.array([0.0, 0.0, 1.0]))
    circ = [(split[0] + 1j * split[1]) / math.sqrt(2)]
    _, _, name, content = S.overlap_at(par, np.array([0.0, 0.0, c["q_star"]]), c["sector"], c["branch"], circ)
    top = sorted(content.items(), key=lambda kv: -kv[1])
    tie = abs(top[0][1] - top[1][1]) <= TIE_REL * top[0][1]
    return dict(q_star=c["q_star"], sector=c["sector"], branch=c["branch"], content=content,
                name_read_again=name, name_record=w["wave"], tie=bool(tie),
                tie_shares=[top[0][0], top[1][0]] if tie else None)


def corner_recount(S, raw):
    """the incompressible medium at the zone's corner, |q| = 2 sqrt(3) / a, where the record's radial scan ends: a
    level other than the clock's own (at omega_0 at q = 0) that sits at omega_0 there to 1e-12, with its overlap with
    the turning split on the body diagonal; the record's root finder tests a sign change and misses a zero at the
    scan's last point by round-off"""
    out = []
    split = S.split_vectors(np.array([0.0, 0.0, 1.0]))
    circ = [(split[0] + 1j * split[1]) / math.sqrt(2)]
    for i, p in enumerate(raw):
        if p["incompressible"]["all"]["word"] != "NO CHANNEL":
            continue
        par = p["par"]
        w02 = S.omega0(par) ** 2
        qh = np.ones(3) / math.sqrt(3)
        qc = 2 * math.sqrt(3) / par["a"]
        secs = S.sectors(qh, S._basis(qh, True))
        found = {}
        for mv, Vm in secs.items():
            w0s, _ = S.spectrum_at(par, 0 * qh, Vm)
            w2, V = S.spectrum_at(par, qc * qh, Vm)
            for b in range(len(w2)):
                if abs(w0s[b] - w02) <= 1e-9 * w02 or abs(w2[b] - w02) > 1e-12 * w02:
                    continue
                ov = float(sum(abs(np.vdot(V[:, b], f)) ** 2 for f in circ))
                key = (abs(mv), b)
                found[key] = found.get(key, 0.0) + ov
        for (am, b), ov in found.items():
            if ov >= S.OVERLAP_BAR:
                out.append(dict(point=i, sector=am, branch=b, k_star_a=math.pi * math.sqrt(3), overlap=ov,
                                omega2_minus_omega02=None))
    return out


def trends_tol(raw):
    """the record's channel_trends with k_* equal to TREND_REL counted as unchanged"""
    out = {}
    import itertools
    for prm in ("mu_c", "mu_m", "A", "m"):
        up = down = same = 0
        for a_, b_ in itertools.combinations(raw, 2):
            pa, pb = a_["par"], b_["par"]
            if any(pa[o] != pb[o] for o in ("mu_c", "mu_m", "A", "m") if o != prm) or pa[prm] == pb[prm]:
                continue
            wa, wb = a_["w"]["all"], b_["w"]["all"]
            if wa["word"] != "CHANNEL AT k_*" or wb["word"] != "CHANNEL AT k_*" or wa["wave"] != wb["wave"]:
                continue
            lo, hi = (wa, wb) if pa[prm] < pb[prm] else (wb, wa)
            if abs(hi["k_star"] - lo["k_star"]) <= TREND_REL * lo["k_star"]:
                same += 1
            elif hi["k_star"] > lo["k_star"]:
                up += 1
            else:
                down += 1
        out[prm] = dict(raises_k_star=up, lowers_k_star=down, unchanged=same)
    return out


def build_summary(rec, run, S):
    w, E = words(rec), expected(rec)
    p5, p6, p7 = res(rec, "part_5"), res(rec, "part_6"), res(rec, "part_7")
    pts = p6["points"]
    firsts = {i: first_find(S, p) for i, p in enumerate(pts) if p["w"]["all"]["word"] != "NO CHANNEL"}
    ties = sorted(i for i, f in firsts.items() if f["tie"])
    corner = corner_recount(S, pts)
    groups = collections.OrderedDict()
    for k, v in w.items():
        grp = "6c" if k.startswith("6c|") else k.split("|")[0]
        d = groups.setdefault(grp, dict(entries=0, with_expected=0, as_expected=0, differ=0, no_expected=0))
        d["entries"] += 1
        if E.get(k) is None:
            d["no_expected"] += 1
        else:
            d["with_expected"] += 1
            d["as_expected" if word_of(v) == E[k] else "differ"] += 1
    w1 = rec["words_1"]["words"]["words"]
    withheld = [dict(key=k, read_1=word_of(w1[k]), read_2=word_of(v), expected=E.get(k)) for k, v in w.items()
                if word_of(w1[k]) != word_of(v)]
    checks = {}
    for cid in ("K-1", "K-2", "K-3", "K-4", "K-5", "K-6", "K-7", "K-8"):
        c = rec["items"]["check_" + cid]
        checks[cid] = dict(met=c["met"], known=c["known"], failing_input=c["failing_input"],
                           history=rec["tries"][cid]["history"])
    s = dict(
        task="M5.71.4", record="read 2", written_by="m5_71_4_report.py (a reader; it decides no word)",
        identity=dict(read_2=rec["identity_2"], read_1=rec["identity_1"],
                      note="sha256 of the frozen MANIFEST.txt (the sha256 of each frozen script)"),
        scripts=dict(rec["summary"]["scripts"], m5_71_4_stretch_read_1=rec["script_1"]),
        constants_hash=rec["summary"]["constants_hash"], try_changes=rec["try_changes"],
        checks=checks,
        words=dict(n=len(w), groups=groups, differ_from_expected=rec["summary"]["differ"],
                   expected_not_given=rec["words"]["beside"]["expected_not_given"],
                   all_but_6c=[dict(key=k, word=word_of(v), expected=E.get(k),
                                    numbers={a: b for a, b in v.items() if a not in ("word", "per_input",
                                                                                      "uniaxial_at", "branches")})
                               for k, v in w.items() if not k.startswith("6c|")]),
        read_1=dict(checks_met=rec["words_1"]["words"]["checks_met"], n_words=rec["summary_1"]["n_words"],
                    words_that_change_in_read_2=withheld,
                    n_no_word=sum(1 for x in withheld if x["read_1"] == "no word"),
                    n_not_decided=sum(1 for x in withheld if x["read_1"] == "NOT DECIDED"),
                    n_not_decided_with_expected=sum(1 for x in withheld if x["read_1"] == "NOT DECIDED" and
                                                    x["expected"] is not None)),
        compare_reads=compare_reads(run),
        part_1=res(rec, "part_1")["steps"],
        members_2d=members_2d(rec),
        part_3_options=res(rec, "part_3")["printed"],
        part_4=dict(steps=res(rec, "part_4")["steps"], signs=res(rec, "part_4")["signs"],
                    falls=res(rec, "part_4")["falls"]),
        part_5=dict(steps=p5["steps"], kappa_c=p5["kappa_c"], omega_c=p5["omega_c"], thresholds=p5["thresholds"],
                    printed=p5["printed"],
                    members=[dict(key=m["key"], lock=m["lock"], kappa_over_k=m["kappa_over_k"], law_f=m["law_f"],
                                  word=word_of(w[m["key"] + "|B5"]), expected=E.get(m["key"] + "|B5"),
                                  tilt_curvatures=m["B5"]["tilt_curvatures"], tilt_res=m["B5"]["tilt_res"],
                                  global_on_branch=m["B5"]["global_on_branch"],
                                  global_state=[{a: b for a, b in gs.items() if a != "lowest_energies"}
                                                for gs in m["B5"]["global_state"]],
                                  rests_on=m["printed"].get("rests_on"),
                                  global_reading=m["printed"].get("global_reading"),
                                  swing_profile=m["printed"].get("swing_profile")) for m in p5["members"]]),
        part_6=dict(steps=p6["steps"], words_6b=p6["words_6b"], across_printed=p6["across_printed"],
                    fed=p6["fed"], medium_quartic=p6["medium_quartic"], near_bar=p6["near_bar"],
                    trends=p6["trends"], n_points=p6["n_points"], amend=p6["amend"], printed=p6["printed"],
                    counts=counts_6c(pts, ties=ties), counts_incompressible=counts_6c(pts, "incompressible"),
                    first_finds={str(i): f for i, f in firsts.items()}, ties=ties,
                    names_read_again_differ=[i for i, f in firsts.items()
                                             if not f["tie"] and f["name_read_again"] != f["name_record"]],
                    incompressible_corner_recount=dict(
                        finds=corner, points=sorted({c["point"] for c in corner}),
                        note="the record prints the incompressible words; this recount is printed beside, no word"),
                    trends_with_tolerance=dict(per_parameter=trends_tol(pts), tolerance=TREND_REL),
                    speeds_worst_against_closed_forms=speeds_check(pts),
                    speeds=speeds_summary(pts), points=[point_compact(p) for p in pts]),
        part_7=dict(steps=p7["steps"], relations=p7["relations"], tallies=p7["tallies"],
                    outcomes={k: word_of(v) for k, v in w.items() if k.startswith("7|")},
                    per_input={k: {a: b["word"] for a, b in v["per_input"].items()} for k, v in w.items()
                               if k.startswith("7|")}),
    )
    return s


# ============================================================================ the plot
def load_stretch():
    spec = importlib.util.spec_from_file_location("m5_71_4_stretch", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ray_spectrum(S, par, d, n=161):
    """the waves of (N5) along the ray k = t d pi / a, per sector of the turn about q, with each wave's overlap with
    the turning split about e_L = e_z (the record's rule: sum over the split's circular vector of |<wave, f>|^2)"""
    a = par["a"]
    d = np.asarray(d, float)
    split = S.split_vectors(np.array([0.0, 0.0, 1.0]))
    circ = [(split[0] + 1j * split[1]) / math.sqrt(2)]
    ts = np.linspace(1e-3, 1.0, n)
    ks, om, fed = [], [], []
    for t in ts:
        kv = t * d * math.pi / a
        qv = S.lattice_qvec(kv, a)
        qh = qv / np.linalg.norm(qv)
        ws, fs = [], []
        for mv, Vm in S.sectors(qh).items():
            w2, V = S.spectrum_at(par, qv, Vm)
            for i in range(len(w2)):
                ws.append(math.sqrt(max(w2[i], 0.0)))
                fs.append(float(sum(abs(np.vdot(V[:, i], f)) ** 2 for f in circ)))
        order = np.argsort(ws)
        ks.append(float(np.linalg.norm(kv)) * a)
        om.append(np.array(ws)[order])
        fed.append(np.array(fs)[order])
    return np.array(ks), np.array(om), np.array(fed)


def plot(rec, s, path, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.34)
    # (a)
    ax = fig.add_subplot(gs[0, :2])
    styles = {"free": (BLUE, "o", "free"), "neighbor": (AQUA, "s", "neighbor-locked"),
              "locked": (YELLOW, "^", "displacement-locked"), "irrotational": (VIOLET, "D", "irrotational")}
    done = set()
    for m in s["members_2d"]:
        if m["law_f"] != "hooke":
            continue
        kind = m["member"]
        col, mk, lab = styles[kind]
        if kind == "locked":
            lab = f"displacement-locked, kappa/k = {m['kappa_over_k']:g}"
            mk = {0.01: "^", 1.0: "v", 100.0: ">"}[m["kappa_over_k"]]
        J = [x["J"] for x in m["states"]]
        Ev = [x["E"] for x in m["states"]]
        ms = 9 if kind in ("free", "irrotational") else 6
        ax.loglog(J, Ev, mk, color=col, ms=ms, mfc="none" if kind in ("neighbor", "irrotational") else col,
                  mew=1.4, ls="none", label=lab)
        done.add(kind)
    Jl = np.geomspace(1e-10, 1e-3, 50)
    Om = res(rec, "part_4")["falls"]["hooke"]["Omega0"]
    ax.loglog(Jl, Om * Jl, color=BLUE, lw=0.8, ls="--", label="the law: E = Omega_c J (slope 1)")
    ax.loglog(Jl, Jl ** 2 / 4, color=BLUE, lw=0.8, ls=":", label="the body turning whole: E = J^2 / 4m (slope 2)")
    ax.set_xlabel("charge J (L for the free and the neighbor-locked members)")
    ax.set_ylabel("least energy at fixed charge (k = m = 1)")
    ax.set_title("(a) the cross-section members, Hooke's law")
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    # (c)
    axc = fig.add_subplot(gs[0, 2:])
    pts = s["part_6"]["points"]
    grid = res(rec, "part_6")["points"][0]["par"]
    mu_cs, mu_ms, As, ms_ = (0.0, 0.3, 1.0, 3.0), (0.25, 1.0, 4.0), (0.0, 0.05, 0.2, 1.0), (0.08, 0.25, 1.0, 4.0)
    marks = {TIE: "X", "a stretch wave": "^", "the body's turn": "s", "the longitudinal wave of the displacement": "D",
             "a transverse wave of the displacement (the review's light)": "P"}
    seen = set()
    for p in pts:
        pr = p["par"]
        x = As.index(pr["A"]) * 4 + ms_.index(pr["m"])
        y = mu_cs.index(pr["mu_c"]) * 3 + mu_ms.index(pr["mu_m"])
        wd = p["words"]["all"]
        if wd["word"] == "NO CHANNEL":
            lab = None if "no" in seen else "NO CHANNEL"
            seen.add("no")
            axc.plot(x, y, "o", mfc="none", mec=BLUE, ms=6, mew=1.1, ls="none", label=lab)
        else:
            nm = TIE if pts.index(p) in s["part_6"]["ties"] else wd["wave"]
            lab = None if nm in seen else "CHANNEL: " + WAVE_SHORT[nm]
            seen.add(nm)
            axc.plot(x, y, marks[nm], color=AQUA, mec="black", mew=0.5, ms=7, ls="none", label=lab)
    for i in range(1, 4):
        axc.axvline(i * 4 - 0.5, color="0.6", lw=0.6)
        axc.axhline(i * 3 - 0.5, color="0.6", lw=0.6)
    axc.set_xticks(range(16))
    axc.set_xticklabels([f"{m_:g}" for _ in As for m_ in ms_], fontsize=7)
    axc.set_yticks(range(12))
    axc.set_yticklabels([f"{mm:g}" for _ in mu_cs for mm in mu_ms], fontsize=7)
    for i, A in enumerate(As):
        axc.text(i * 4 + 1.5, 12.0, f"A = {A:g}", ha="center", va="bottom", fontsize=8)
    for i, mc in enumerate(mu_cs):
        axc.text(16.0, i * 3 + 1, f"mu_c = {mc:g}", ha="left", va="center", fontsize=8)
    axc.set_xlim(-0.6, 15.6)
    axc.set_ylim(-0.6, 13.2)
    axc.set_xlabel("m (the body's second moment), in four blocks of A")
    axc.set_ylabel("mu_m = K_m, in four blocks of mu_c")
    axc.set_title("(c) 6c over the 192 points (mu_e = K_e = rho = a = 1)", pad=6)
    axc.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    assert grid["mu_e"] == 1.0
    # (b)
    ch = dict(mu_e=1.0, K_e=1.0, rho=1.0, a=1.0, mu_c=0.0, mu_m=0.25, K_m=0.25, A=0.2, m=1.0)
    no = dict(ch, A=0.0)
    for p in pts:
        pr = p["par"]
        if (pr["mu_c"], pr["mu_m"], pr["A"], pr["m"]) == (0.0, 0.25, 0.2, 1.0):
            assert p["words"]["all"]["word"] == "CHANNEL AT k_*"
            kst = p["words"]["body diagonal"]["k_star_a"]
        if (pr["mu_c"], pr["mu_m"], pr["A"], pr["m"]) == (0.0, 0.25, 0.0, 1.0):
            assert p["words"]["all"]["word"] == "NO CHANNEL"
    panels = [(ch, (0, 0, 1), "along e_L", "CHANNEL point"), (ch, (1, 1, 1), "body diagonal", "CHANNEL point"),
              (no, (0, 0, 1), "along e_L", "NO CHANNEL point"), (no, (1, 1, 1), "body diagonal", "NO CHANNEL point")]
    bar = S.OVERLAP_BAR
    for j, (par, d, dname, pname) in enumerate(panels):
        axb = fig.add_subplot(gs[1, j])
        ks, om, fed = ray_spectrum(S, par, d)
        for i in range(om.shape[1]):
            axb.plot(ks, om[:, i], color=BLUE, lw=0.7)
        sel = fed >= bar
        kk = np.repeat(ks[:, None], om.shape[1], axis=1)
        axb.plot(kk[sel][::2], om[sel][::2], "o", color=AQUA, ms=2.6, ls="none",
                 label="fed: overlap with the turning split at or above 1e-10")
        w0 = S.omega0(par)
        axb.axhline(w0, color=VIOLET, lw=1.0, ls="--", label="the clock's frequency omega_0")
        xa = ks[-1] * (0.55 if par["A"] == 0 else 0.02)
        axb.annotate("the clock's own levels: at omega_0\nat k = 0, left out of 6c" +
                     ("\n(flat at A = 0)" if par["A"] == 0 else ""), xy=(xa, w0), xytext=(ks[-1] * 0.3, 2.62),
                     fontsize=7, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", lw=0.5),
                     arrowprops=dict(arrowstyle="->", color="0.3", lw=0.7))
        if pname == "CHANNEL point" and dname == "body diagonal":
            axb.plot([kst], [w0], "*", color=YELLOW, mec="black", ms=13, ls="none",
                     label=f"the channel, k_* a = {kst:.3f}")
        axb.set_xlim(0, ks[-1])
        axb.set_ylim(0, 3.2)
        axb.set_xlabel("k a along the ray")
        if j == 0:
            axb.set_ylabel("omega")
        axb.set_title(f"(b) {pname}, {dname}\nmu_c = 0, mu_m = 0.25, m = 1, A = {par['A']:g}", fontsize=9)
        if j == 1:
            fig.legend(*axb.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3,
                       fontsize=8, frameon=False)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ============================================================================ the tables
MAP = [
    ("(N1), (N2), (N4) in the cross-section", ["_F2num", "_F2dot", "L_C_num"]),
    ("(N1) to (N4), the steps", ["steps_part1"]),
    ("the springs, cross-section", ["law_g", "W2"]),
    ("(N3), the members at fixed charge", ["Member2D.kinetic", "Member2D.energy", "Member2D.rate",
                                            "Member2D.t_min_unit"]),
    ("the global least, Newton", ["grad_tol", "newton", "global_least"]),
    ("B1 to B5, the law", ["law_rule", "read_B1", "read_B2", "read_B3", "read_B5"]),
    ("the members' records (parts 2, 3, 3a)", ["member2d_record", "free_zero_profile", "relaxed_in_S"]),
    ("parts 2, 3, 3a, the steps", ["steps_part2", "steps_part3"]),
    ("part 4, the relaxed quartic", ["per_angle_poly", "avg_taylor", "relaxed_quartic_from",
                                      "relaxed_quartic_claim", "steps_part4"]),
    ("the springs in three dimensions", ["sphere_nodes", "W3", "c3_closed", "omega_c3", "kappa_c_formula"]),
    ("the body in three dimensions, the locks", ["Body3D._ke_locked", "Body3D._ke_free", "Body3D._lock",
                                                  "Body3D.energy"]),
    ("part 5, B5 and the threshold", ["schur_tilts", "threshold_kappa", "thresholds_3d", "body3d_record",
                                       "steps_part5"]),
    ("5a, the cost", ["lock_energies", "steps_part5a"]),
    ("(N5), the stiffness on a plane wave", ["stiffness", "mass_half_inv", "lattice_q", "lattice_qvec", "omega0"]),
    ("K-8, the chain in real space", ["w_real", "chain_matrix", "formula_spectrum"]),
    ("6a, the bends", ["effective_matrix", "D_closed", "sym_effective", "bends_exact", "steps_part6"]),
    ("6b, the word and the medium quartic", ["read_6b", "round_body_quartic"]),
    ("6c, the sectors, the split, the crossings", ["sectors", "split_vectors", "content_name", "spectrum_at",
                                                    "radial_crossings", "overlap_at"]),
    ("6c, the directions, the zone, the word", ["zone_points", "channel_finds", "channel_word"]),
    ("the second harmonic's rule", ["second_harmonic_step"]),
    ("the speeds at long wavelength", ["long_wave_speeds"]),
    ("part 7, the count", ["count_relations", "count_tally", "steps_part7"]),
    ("the integrator (K-2, K-7)", ["integrate_2d", "min_det", "check_K2", "check_K7"]),
    ("the words", ["GUARDS", "words_from_files", "expected_words", "beside"]),
    ("the driver", ["freeze", "run_sequence"]),
]


def line_ranges(path):
    tree = ast.parse(Path(path).read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = (node.lineno, node.end_lineno)
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        out[f"{node.name}.{sub.name}"] = (sub.lineno, sub.end_lineno)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = (node.lineno, node.end_lineno)
    return out


def check_rows(s):
    c = s["checks"]
    k1, k2, k3, k4, k5, k6, k7, k8 = (c[f"K-{i}"] for i in range(1, 9))
    st = k1["known"]["steps"]
    r = []
    r.append(("K-1", "symbols reduce to zero on (N1), (N3), (N4); numerical side worst " +
              g(max(x["num_worst_rel"] for x in st), 3), "1e-10 relative, 200 points",
              f"U in place of (N4): symbols do not reduce, numerical side off by "
              f"{g(k1['failing_input']['num_worst_rel'], 3)}", g(k1["met"])))
    kn, fi = k2["known"], k2["failing_input"]["drifts"]
    r.append(("K-2", f"free body over 50 turns: L {g(kn['L'], 3)}, C {g(kn['C'], 3)}, E {g(kn['E'], 3)}; "
              f"smallest det F {g(kn['min_det_F'], 4)}", "1e-10 relative; det F above 0",
              f"lock on, start one fifth as strong: C drifts {g(fi['C'], 4)}, J {g(fi['J'], 3)}, "
              f"E {g(fi['E'], 3)}; smallest det F {g(fi['min_det_F'], 3)}", g(k2["met"])))
    kk = k3["known"]
    r.append(("K-3", "5 and 12 masses, both laws: gap worst " + g(max(x["gap"] for x in kk), 3) +
              ", third order worst " + g(max(x["third"] for x in kk), 3) + ", quartic worst " +
              g(max(x["quartic"] for x in kk), 3), "1e-8 relative",
              "4 masses: the gap " + ", ".join(g(x) for x in k3["failing_input"]["gaps"]) +
              " at three angles", g(k3["met"])))
    same = sum(1 for x in k4["known"] if x["same"])
    r.append(("K-4", f"{same} of {len(k4['known'])} synthetic records give the words of the pinned readers",
              "every word the same", "an inertia that does not vanish with the split reads " +
              k4["failing_input"]["word"] + ", not THE LAW", g(k4["met"])))
    r.append(("K-5", "the toy's lower state found (E " + g(k5["known"]["A"]["least_x"]["E"], 4) +
              ", converged); with the clock lowest, the clock; with no converged start, NOT SHOWN (" +
              k5["known"]["C"]["why"] + ")", "the word of the construction",
              "the clock left out, an unconverged start read as the least: E " +
              g(k5["failing_input"]["least_E"], 3) + ", above the clock", g(k5["met"])))
    v = k6["known"]["values"]
    fv = k6["failing_input"]["values"]
    r.append(("K-6", "(E1)'s tilt curvatures " + ", ".join(g(x, 5) for x in v["a"]) + " against " +
              g(v["known_a"]) + "; full lock at kappa = 0.1 k, stretch held, " +
              ", ".join(g(x, 5) for x in v["b"]) + " against " + g(v["known_b"], 5),
              "2 % (both)", "the inertia's change with the tilt left out: " +
              ", ".join(g(x, 3) for x in fv["a"]) + " and " + ", ".join(g(x, 3) for x in fv["b"]) +
              " (off by " + g(k6["failing_input"]["rel_a"], 3) + " and " + g(k6["failing_input"]["rel_b"], 3) +
              ")", g(k6["met"])))
    kn = k7["known"]
    r.append(("K-7", f"J = {g(kn['J'])}, kappa = k: the split keeps within {g(kn['split'], 3)}, the pattern's "
              f"angle within {g(kn['angle'], 3)} over 50 turns; smallest det F {g(kn['min_det_F'], 5)}",
              "1e-6", f"started with C = 0: split {g(k7['failing_input']['split'], 3)}, angle "
              f"{g(k7['failing_input']['angle'], 3)}", g(k7["met"])))
    kn, fi = k8["known"], k8["failing_input"]
    r.append(("K-8", "64 places, the matrix against the formula: " +
              ", ".join(f"{x['direction']} {g(x['rel'], 3)}" for x in kn["spectra"]) +
              f"; {kn['zero_waves']} waves at zero frequency; speeds " +
              ", ".join(g(x, 5) for x in kn["speeds"]) + " against " +
              ", ".join(g(x, 5) for x in kn["speeds_known"]), "1e-10",
              f"the continuum's k: off by {g(fi['continuum']['rel'], 3)}; the lock dropped at A = 0: "
              f"{fi['lock_dropped']['zero_waves']} waves at zero frequency", g(k8["met"])))
    return r


def tables(rec, s):
    T = []
    lr = line_ranges(SCRIPT)
    rows = []
    for what, names in MAP:
        links = ", ".join(f"[`{n}`](../scripts/m5_71_4_stretch.py#L{lr[n][0]}-L{lr[n][1]})" for n in names)
        rows.append((what, links))
    T.append("## the equation-to-code map\n\n" + md(rows, ["What", "Function And Lines"]))
    gr = s["words"]["groups"]
    rows = [(k, v["entries"], v["with_expected"], v["as_expected"], v["differ"], v["no_expected"]) for k, v in gr.items()]
    T.append("## words per part\n\n" + md(rows, ["Part", "Entries", "With An Expected Word", "As Expected",
                                                  "Differing", "No Expected Word"]))
    rows = []
    for m in s["members_2d"]:
        nums = (f"exponent {g(m['law']['exponent'], 12)}, rate slope {g(m['law']['rate_slope'], 3)}"
                if m["law"]["exponent"] else
                f"split 0 at all 17 charges (worst margin {g(m['law'].get('zero_worst_margin'), 3)})")
        b2 = m["B2"]
        b2s = (f"one constant {g(b2['constant'])} on 40 points" if "constant" in b2 else
               f"KE / (I W^2) from {g(b2['ratio_min'])} to {g(b2['ratio_max'])}")
        rows.append((m["key"].split("|", 1)[1].replace("|", ", "),
                     " / ".join(m["words"][c] for c in ("B1", "B2", "B3", "B4")), m["words"]["law"],
                     " / ".join(m["expected"][c] for c in ("B1", "B2", "B3", "B4")) + "; " + m["expected"]["law"],
                     f"{nums}; B2: {b2s}; B3 curvature {g(m['B3_curvature'])}"))
    T.append("## members 2, 3, 3a\n\n" + md(rows, ["Member, Law", "B1 / B2 / B3 / B4", "The Law",
                                                    "Expected", "Numbers"]))
    rows = []
    for o in s["part_3_options"]["options"]:
        rows.append((g(o["kappa_over_k"]), g(o["gap"]), g(o["gap_as_written"]), g(o["clock_rate"]), o["option"],
                     o["option_as_written"], g(o["mu_c_per_unit_a"])))
    T.append("## part 3 options\n\n" + md(rows, ["kappa / k", "Gap sqrt(kappa/m)", "Gap As First Written",
                                                  "Clock Rate", "Option", "Option As First Written",
                                                  "mu_c a^3"]))
    rows = []
    for m in s["part_5"]["members"]:
        gl = []
        for gs_ in m["global_state"]:
            if "why" in gs_:
                gl.append(f"J {g(gs_['J'])}: {gs_['why']}")
            else:
                gl.append(f"J {g(gs_['J'])}: least {'is' if gs_['least_is_clock'] else 'is not'} the clock, "
                          f"E {g(gs_['E_least'])} against {g(gs_['E_clock'])}, axis tilted "
                          f"{g(gs_['least_axis_tilt_deg'], 3)} deg")
        rows.append((m["key"].split("|", 1)[1].replace("|", ", "), m["word"], m["expected"],
                     g(min(m["tilt_curvatures"]), 5), m["rests_on"], "<br>".join(gl)))
    T.append("## part 5\n\n" + md(rows, ["Member, Law", "B5", "Expected", "Smallest Tilt Curvature",
                                          "Rests On", "Global Least (20 Converged Starts Needed)"]))
    rows = []
    for law, th in s["part_5"]["thresholds"].items():
        for t in th:
            rows.append((law, g(t["J"]), g(t["kappa_held"], 6), g(t["kappa_relaxed"], 6), g(t["kappa_c"], 6),
                         g(abs(t["kappa_c"] - t["kappa_held"]) / t["kappa_held"], 3),
                         g(abs(t["kappa_c"] - t["kappa_relaxed"]) / t["kappa_relaxed"], 3)))
    T.append("## part 5 thresholds\n\n" + md(rows, ["Law", "J", "Threshold, Stretch Held", "Threshold, Relaxed",
                                                     "kappa_c", "Off, Held", "Off, Relaxed"]))
    rows = []
    for m in s["part_5"]["members"]:
        if m["swing_profile"]:
            for sp_ in m["swing_profile"]:
                if "rows" not in sp_:
                    rows.append((m["key"].split("|", 1)[1], g(sp_["J"]), "skipped", "", ""))
                    continue
                e0 = sp_["rows"][0]["E"]
                inside = [r for r in sp_["rows"] if r["inside_domain"]]
                lo = min(inside, key=lambda r: r["E"])
                rows.append((m["key"].split("|", 1)[1].replace("|", ", "), g(sp_["J"]), g(e0),
                             f"{g(lo['E'])} at swing {g(lo['swing'])}", g(lo["E"] / e0, 4)))
    T.append("## part 5 twist swing profile\n\n" + md(rows, ["Member, Law", "J", "E At Swing 0 (The Clock)",
                                                              "Least Inside The Domain", "Ratio"]))
    p6 = s["part_6"]
    rows = [(k, v["word"], expected(rec).get("6b|" + k), ", ".join(f"m = {b['sector']} weight {g(b['weight'], 3)}"
                                                                    for b in v["branches"]))
            for k, v in p6["words_6b"].items()]
    T.append("## 6b\n\n" + md(rows, ["Law, Direction, A", "Word", "Expected", "Branches Fed"]))
    rows = []
    for k, v in p6["across_printed"].items():
        for b in v["branches"]:
            rows.append((k, b["sector"], g(b["weight"], 3), b["D"]))
    T.append("## 6b across, printed\n\n" + md(rows, ["Law, Direction, A", "m About k", "Weight", "D"]))
    mq = p6["medium_quartic"]
    rows = [(law, f"`{v['q4_of_r']}`", f"`{v['free']}`", ", ".join(g(x) for x in v["sign_turns_at_r"]) or "none",
             ", ".join(f"r = {a}: {b}" for a, b in v["grid_r_signs"].items())) for law, v in mq["laws"].items()]
    T.append("## medium quartic\n\n" + md(rows, ["Law", "q4(r)", "At r = 0", "Sign Turns At r", "On The Grid"]))
    c = p6["counts"]
    rc = set(p6["incompressible_corner_recount"]["points"])
    corner_places = ("body diagonal", "zone", "all")
    rows = []
    for pl in PLACES:
        ci = s["part_6"]["counts_incompressible"]["by_place"][pl].get("CHANNEL AT k_*", 0)
        rows.append((pl, c["by_place"][pl].get("NO CHANNEL", 0), c["by_place"][pl].get("CHANNEL AT k_*", 0), ci,
                     ci + (len(rc) if pl in corner_places else 0)))
    T.append("## 6c by place\n\n" + md(rows, ["Place", "NO CHANNEL", "CHANNEL AT k_*", "CHANNEL, Incompressible",
                                               "Incompressible, Recounted At The Corner"]))
    rows = []
    for prm, d in c["by_parameter"].items():
        for v, cc in d.items():
            ci = s["part_6"]["counts_incompressible"]["by_parameter"][prm][v].get("CHANNEL AT k_*", 0)
            extra = sum(1 for i in rc if f"{p6['points'][i]['par'][prm]:g}" == v)
            rows.append((prm, v, cc.get("NO CHANNEL", 0), cc.get("CHANNEL AT k_*", 0), ci, ci + extra))
    T.append("## 6c by parameter\n\n" + md(rows, ["Parameter", "Value", "NO CHANNEL", "CHANNEL AT k_*",
                                                   "CHANNEL, Incompressible", "Incompressible, Recounted"]))
    rows = [(f["point"], f["sector"], g(f["k_star_a"], 5), g(f["overlap"], 3))
            for f in p6["incompressible_corner_recount"]["finds"]]
    T.append("## corner recount\n\n" + md(rows, ["Point", "m About q", "k_* a (The Corner)",
                                                  "Overlap (Sum Over +m And -m)"]))
    rows = [(w_, n_) for w_, n_ in sorted(c["waves"].items(), key=lambda kv: -kv[1])]
    T.append("## 6c waves\n\n" + md([(WAVE_SHORT[a], b) for a, b in rows], ["Wave Found First", "Points"]))
    rows = []
    for i in p6["ties"]:
        f = p6["first_finds"][str(i)]
        rows.append((i, WAVE_SHORT[f["name_record"]], ", ".join(f"{k_} {g(v_, 17)}" for k_, v_ in
                                                                 sorted(f["content"].items(), key=lambda kv: -kv[1])[:3])))
    T.append("## 6c ties\n\n" + md(rows, ["Point", "Name In The Record", "Largest Shares, Read Again"]))
    rows = []
    for i, p in enumerate(p6["points"]):
        wd = p["words"]["all"]
        if wd["word"] == "NO CHANNEL":
            continue
        pr = p["par"]
        fed_dirs = [pl for pl in PLACES[:5] if p["words"][pl]["word"] != "NO CHANNEL"]
        rows.append((i, g(pr["mu_c"]), g(pr["mu_m"]), g(pr["A"]), g(pr["m"]), g(p["omega0"], 5), wd["direction"],
                     g(wd["k_star_a"], 5), WAVE_SHORT[TIE if i in p6["ties"] else wd["wave"]], g(wd["overlap"], 3),
                     ", ".join(fed_dirs), p["incompressible"]["all"]))
    T.append("## 6c channels\n\n" + md(rows, ["Point", "mu_c", "mu_m", "A", "m", "omega_0", "First Direction",
                                               "k_* a", "Wave", "Overlap", "Directions With A Find",
                                               "Incompressible"]))
    tt = p6["trends_with_tolerance"]["per_parameter"]
    rows = [(k, f"{v['raises_k_star']} / {v['lowers_k_star']} / {v['unchanged']}",
             f"{tt[k]['raises_k_star']} / {tt[k]['lowers_k_star']} / {tt[k]['unchanged']}")
            for k, v in p6["trends"]["per_parameter"].items()]
    T.append("## 6c trends\n\n" + md(rows, ["Parameter Raised", "Raises / Lowers / Unchanged k_*, The Record",
                                               "The Same, k_* Equal Within 1e-9"]))
    rows = []
    for r in p6["speeds"]:
        rows.append((g(r["mu_m"]), g(r["A"]), g(r["m"]), g(r["transverse"], 6), g(r["longitudinal"], 6),
                     ", ".join(g(x, 4) for x in r["stretch"]), g(r["nearest_stretch_to_transverse"], 3)))
    T.append("## speeds\n\n" + md(rows, ["mu_m", "A", "m", "Transverse", "Longitudinal", "Stretch (Five)",
                                          "Nearest Stretch / Transverse - 1"]))
    rows = []
    for k, v in s["part_7"]["outcomes"].items():
        pi = s["part_7"]["per_input"][k]
        rows.append((k[2:].replace("|", ", "), "; ".join(f"{a}: {b}" for a, b in pi.items()), v,
                     expected(rec).get(k) or "none in section 4"))
    T.append("## part 7\n\n" + md(rows, ["Member, Law", "Per Input", "Outcome", "Expected"]))
    T.append("## checks\n\n" + md(check_rows(s), ["Check", "Known Answer, Read 2", "Bar", "The Input That Fails It",
                                                       "Met"]))
    rows = []
    for mu_m in sorted({r["mu_m"] for r in p6["speeds"]}):
        r0 = [r for r in p6["speeds"] if r["mu_m"] == mu_m and r["A"] == 0][0]
        st0 = sorted(r0["stretch"])
        rows.append((g(mu_m), g(r0["transverse"], 6), g(r0["longitudinal"], 6),
                     ", ".join(g(x, 4) if x > 1e-6 else "0" for x in st0)))
    T.append("## speeds compact\n\n" + md(rows, ["mu_m = K_m", "Transverse", "Longitudinal",
                                                    "Stretch (Five) At A = 0"]))
    T.append(f"## speeds worst\n\nworst against the closed forms: {g(p6['speeds_worst_against_closed_forms'], 3)}")
    rows = []
    for m in s["members_2d"]:
        if m["member"] != "free":
            continue
        for J, sp_, rt in zip(m["law"]["Js"], m["law"]["splits"], m["law"]["rates"]):
            if J not in (1e-10, 1e-09, 1e-07, 1e-05, 0.001):
                continue
            Om = res(rec, "part_4")["falls"][m["law_f"]]["Omega0"]
            rows.append((m["law_f"], g(J), g(sp_, 3), g(rt, 4), g(math.sqrt(J / (2 * Om)), 4), g(Om, 4)))
    T.append("## free beside the law\n\n" + md(rows, ["Law", "L", "Split, The Free Member", "Rate, The Free Member",
                                                         "Split, The Law (sqrt(J / 2 m Omega_c))",
                                                         "Rate, The Law (Omega_c)"]))
    rows = []
    for part in ("part_1", "part_2", "part_3", "part_4", "part_5", "part_6", "part_7"):
        for st in res(rec, part)["steps"]["steps"]:
            rows.append((st["name"], st["kind"], g(st["sym_ok"]), g(st["num_worst_rel"], 3), g(st["ok"])))
    T.append("## steps\n\n" + md(rows, ["Step", "Kind", "Symbols Reduce To Zero", "Numerical Side, Worst Relative",
                                          "Checked"]))
    ks = [p["words"]["all"]["k_star_a"] for p in p6["points"] if p["words"]["all"]["word"] != "NO CHANNEL"]
    T.append("## names read again\n\nties " + ", ".join(str(i) for i in p6["ties"]) + "; other names that differ: " +
             (", ".join(str(i) for i in p6["names_read_again_differ"]) or "none"))
    T.append(f"## 6c k_* range\n\nk_* a from {g(min(ks), 5)} to {g(max(ks), 5)} over {len(ks)} channels; "
             f"near the bar: {p6['near_bar']}")
    r1 = s["read_1"]
    T.append(f"## read 1\n\nno word {r1['n_no_word']}, NOT DECIDED {r1['n_not_decided']} "
             f"(with an expected word {r1['n_not_decided_with_expected']}), checks met "
             f"{sum(r1['checks_met'].values())} of 8")
    cr = s["compare_reads"]
    rows = [(f, v["compared"], len(v["differ"]), ", ".join(v["differ"]), ", ".join(v["only_read_2"]),
             g(v["bytes_equal"])) for f, v in cr["files"].items()]
    T.append(f"## compare reads ({cr['compared']} values, {cr['differences']} differ)\n\n" +
             md(rows, ["File", "Values Compared", "Differ", "Which", "Only In Read 2", "Bytes Equal"]))
    return "\n\n".join(T) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN_DEFAULT))
    ap.add_argument("--summary")
    ap.add_argument("--plots")
    ap.add_argument("--tables")
    a = ap.parse_args()
    run = Path(a.run)
    rec = load(run)
    pin = rec["summary"]["scripts"]["m5_71_4_stretch.py"]
    if sha256(SCRIPT) != pin:
        sys.exit(f"the tracked script is not the frozen one of the record ({pin[:16]})")
    S = load_stretch()
    s = build_summary(rec, run, S)
    if a.summary:
        Path(a.summary).write_text(json.dumps(s, indent=1, default=str) + "\n")
    if a.tables:
        Path(a.tables).write_text(tables(rec, s))
    if a.plots:
        plot(rec, s, Path(a.plots) / "m5_71_4_clock_and_waves.png", S)


if __name__ == "__main__":
    main()
