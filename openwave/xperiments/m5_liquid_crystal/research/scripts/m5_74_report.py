"""M5.74, the report: a reader of the run's result files (written by the frozen copies of m5_74_kick.py and
m5_74_run.py). It decides no word and changes none, evaluates no energy, gradient or Hessian, and writes nothing into
the run folder except its matplotlib cache. It copies the words, the numbers and the prints into the tracked summary,
draws the two figures from the stored sections and energy trails, and prints the tables of the findings page.

EQUATIONS (the plan's numbering, m5_74_task_details.md; implemented in m5_74_kick.py, read here)
    (E1) E_PG = sum_{k,q,j} W_q L_k rho_kq (2 pi / N_phi) [ kappa ||[A_kj, B_kqj / rho_kq]||_F^2
              + K F_A2(Mt_kqj; A_kj, B_kqj / rho_kq) + H sum_a (lambda_(a)(Mt_kqj) - d_(a))^2 ]
    (E3) X_+-(s) = X_line +- a(s) Re[Z e^{i nu phi}] + n, a(s) = s b(rho*) / ||Z(rho*)||_inf, ||n||_G = 1e-6 a(s)
    (E4) R(a) = (dE(a) + dE(-a)) / (mu_g a^2)
    (E6) S_d, S_t (core averages of the spectator eigenvalues' change), P_3, P_4 (their largest change at a node),
         Sigma = max(|S_d|, |S_t|, P_3, P_4), A_ps = ||x_anti||_G / ||x_anti^start||_G
    (E7) d(x, y) = min_alpha ||R_alpha x - y||_G / ||y - x_line||_G (two turns of alpha, amendment 1)
The quantities this reader derives from the stored numbers (no field is evaluated):
    the drop at the stop, relative:  (E_line - E_stop) / E_line    (O1, from dE_end_vs_line, summed per sample)
    the step changes:                (E_{k+1} - E_k) / E_line over the stored energy at every step
    the angular flag's two parts:    max of the four number fractions of O6 against 1e-3, and the rotation
                                     diagnostic of O6 over the drop against 1e-2 (section 4 of the plan)

READ, NOT RECOMPUTED (equation-to-code map of the record: m5_74_kick.py)
    (E1) and its gradient  PG.energy         the counts at three shifts   endpoint_prints, count_rings
    (E6), O2 to O6, flags  readouts          O7, the sections             sections, read_runs
    the energy trail       energy_trail      the words of section 6       words, agree, against_expectation

MODES (the run folder defaults to ../checkpoints/m5_74/run, relative to this script)
    python3 -I -B m5_74_report.py --summary ../data/m5_74_summary.json
    python3 -I -B m5_74_report.py --figures ../plots
    python3 -I -B m5_74_report.py --tables OUT.md
    (any of them together; --kdir DIR names another run folder)
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KDEF = HERE.parent / "checkpoints" / "m5_74" / "run"
RES_ORDER = ("A24", "B24", "A48")
SHIFTS = ("-1e-06", "-1e-05", "-0.0001")
F_TOP, F_ROT = 1e-3, 1e-2
NO_TRACK = ("wall_s", "started_epoch", "ended_epoch", "epoch", "traceback", "source", "mem_rule_values", "cost")
THIN = {"A": 8, "B": 16}
KICK = {"dir": "pair-to-director", "time": "pair-to-time"}

# the plan-time numbers of the controls, as the plan's section 7 table prints them (copied)
PLAN_TIME = {
    "C-1": "IE-G within 1e-13 relative on the closed form on grids A and B at 24 and 48 angles (run on A at 8 and 16: "
           "3.9e-16)",
    "C-2": "central differences within 1e-6 of the largest gradient entry (run on a toy of 40 radii: 1e-9 to 1e-7 on "
           "entries above 1e-5)",
    "C-3": "within 1e-12 (a), 1e-6 (b), 1e-8 (c) of the largest entry, each entry above 1e-10 of the largest within "
           "1e-6 of itself (no plan-time number; derived)",
    "C-4": "(a) within 1e-6; (b) within 1e-10 relative at nu = 1/2, 3/2, 7/2 and n = 0, 1, 3 (derived)",
    "C-5": "(i) energies equal within 1e-9, distance at most 1e-4 (P5: to the bit, 2.1e-17); (ii) energies 8.4e-5 "
           "relative apart (P5); (iii) returns (P5: 13 exact steps); (iv) every outcome of the driver reads its word",
    "C-6": "(a) every iterate of the \u2212 sign the image by D of the + sign's, equal to the bit, the energies equal to the "
           "bit (P9: 200 damped steps on a toy, equal to the bit); (b) a print",
    "C-7": "RETURNS TO THE LINE and DOES NOT FALL at s = 1e-2 and s = 1, the endpoint within 1e-3 of the kick's size "
           "from the stored line",
    "C-8": "the count equals the known number at three shifts (dense rings, 24 and 48 angles); L5 on A24 and B24",
    "C-9": "(a) Sigma = 0, A_ps = 0; (b) within 1e-10 relative; (c) each fraction within 1e-10; (d) alpha within 1e-8 "
           "of a step, d below 1e-12 on a scan point, at most 1e-8 off it (amendment 1); (e) DIFFERENT",
    "C-10": "the two listings identical; caches in the run folder, no bytecode written",
}
FAILING = {
    "C-1": "D_phi without its (1/2) [J, .] term", "C-2": "the adjoint of D_phi without its [J, .] part",
    "C-3": "the weak-strong blocks of the derivative inputs left out",
    "C-4": "the antiperiodic rows of D_phi replaced by the periodic matrix",
    "C-5": "(i) to (iii) are each other's failing inputs; (iv) its own",
    "C-6": "a term breaking the director flip added to (E1), 1e-12 of the energy, linear in a13 at one node",
    "C-7": "the same start with the end test over all ten entries (the run C7F_A24_s2)",
    "C-8": "the count without the Schur update",
    "C-9": "the time and director columns swapped in the split's reader; the shift's sign reversed",
    "C-10": "one byte changed in a copied toy folder",
}
GUARDS = {"C-1": "L1, every energy", "C-2": "both paths", "C-3": "L2, L4, path I", "C-4": "L4, L5, path I",
          "C-5": "path I", "C-6": "(a) every word; (b) nothing", "C-7": "DOES NOT FALL, RETURNS",
          "C-8": "the end test's counts, L5", "C-9": "the readouts, every word", "C-10": "every word"}


def rj(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clean(x):
    """drop clock and cost fields (no wall time, clock time or memory number goes into the summary)"""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in NO_TRACK}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def fm(x, n=3):
    """a number as the page prints it: n significant digits, a typographic minus"""
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        s = str(x)
    else:
        if x == 0:
            return "0"
        s = f"{x:.{n}g}"
        if "e" in s:
            m, e = s.split("e")
            s = f"{m}e{e[0]}{e[1:].lstrip('0').rjust(2, '0')}"
    return s.replace("-", "−", 1) if s.startswith("-") else s


def run_label(rid):
    m = re.match(r"(I|II|C7|C7F)_(A24|B24|A48)_?(dir|time)?([+-])?_s(\d)(_n\d+)?", rid)
    path, res, vec, sg, s, extra = m.groups()
    return dict(path=path, res=res, vec=vec, sign=sg, s=("1e-2" if s == "2" else ("1e-1" if s == "1" else "1")),
                seed=("none (n = 0)" if extra == "_n0" else ("7475" if extra == "_n7475" else
                                                             ("7474" if vec else "none"))))


def load_state_json(p):
    import numpy as np
    z = np.load(p, allow_pickle=False)
    return json.loads(str(z["state_json"]))


# ----------------------------------------------------------------------------------------------- the record, read
def read_record(K):
    K = Path(K)
    w = rj(K / "items" / "words.json")
    rec = dict(words=w, K=K)
    rec["identity"] = (K / "scripts_frozen" / "IDENTITY.txt").read_text().strip()
    rec["hashes"] = rj(K / "scripts_frozen" / "hashes.json")["hashes"]
    rec["carry"] = {r: rj(K / "items" / f"carry_{r}.json") for r in RES_ORDER}
    rec["controls"] = {f.stem: rj(f) for f in sorted((K / "items" / "controls").glob("C-*.json"))}
    rec["tries"] = rj(K / "check_tries.json")
    rec["cut"] = rj(K / "cut.json")
    rec["c10"] = [rj(K / "items" / f"c10_listing_{i}.json") for i in (1, 2)]
    rec["c6_failing"] = rj(K / "items" / "c6_failing.json")
    rec["results"] = {}
    rec["states"] = {}
    for rid in w["runs"]:
        d = K / "items" / rid
        rec["results"][rid] = rj(d / "result.json")
        for tag in ("I", "II"):
            f = d / f"state_{tag}.npz"
            if f.exists():
                rec["states"][rid] = load_state_json(f)
        f = d / "lbfgs_done.json"
        if f.exists():
            rec["results"][rid]["lbfgs_done"] = rj(f)
    f = K / "after_words" / "angles.json"
    rec["angles"] = rj(f)["runs"] if f.exists() else None
    rec["angles_sha"] = sha(HERE / "m5_74_angles.py") if (HERE / "m5_74_angles.py").exists() else None
    rec["log_words"] = {}
    for ln in (K / "driver_log.txt").read_text().splitlines():
        m = re.search(r"end (\S+) rc (\d+) word (.+)$", ln)
        if m:
            rec["log_words"][m.group(1)] = m.group(3)
    return rec


def consistency(rec):
    """checks of the record against itself, the log and the frozen identity; each a fact, none decides a word"""
    K, w, out = rec["K"], rec["words"], []

    def add(what, ok, detail=""):
        out.append(dict(check=what, holds=bool(ok), detail=detail))
    ids = set()
    for f in sorted((K / "items").rglob("*.json")):
        d = rj(f)
        if isinstance(d, dict) and "identity" in d:
            ids.add(d["identity"])
    add("every record under items/ carries the frozen identity", ids == {rec["identity"]}, f"{len(ids)} identity")
    lines = "".join(f"{h}  {n}\n" for n, h in sorted(rec["hashes"].items()))
    add("the identity is the sha256 over the sorted per-file sha256 lines",
        hashlib.sha256(lines.encode()).hexdigest() == rec["identity"])
    diff = [n for n, h in rec["hashes"].items() if sha(HERE / n) != h]
    add("the tracked scripts equal their frozen copies", not diff, ", ".join(diff))
    bad = []
    for rid, r in rec["results"].items():
        wr = w["runs"][rid]
        for k, v in r.items():
            if k in ("lbfgs_done", "hashes"):
                continue
            if wr.get(k) != v:
                bad.append(f"{rid}.{k}")
    add("every run of words.json equals its result.json (the readouts added; the iterate hashes of the n = 0 runs "
        "kept in their result files only)", not bad, ", ".join(bad[:5]))
    hp = [(k_, hf) for (k_, h_, hf) in rec["results"]["I_A24_dir+_s2_n0"]["hashes"]]
    hm = [(k_, h_) for (k_, h_, hf) in rec["results"]["I_A24_dir-_s2_n0"]["hashes"]]
    add("C-6 (a) read again from the result files: every iterate hash of the - sign equals the director-flipped hash "
        "of the + sign's, and the energies at the stops are equal", hp == hm and len(hp) > 0 and
        rec["results"]["I_A24_dir+_s2_n0"]["E_end"] == rec["results"]["I_A24_dir-_s2_n0"]["E_end"],
        f"{len(hp)} iterates per sign")
    bad = [c for c, d in rec["controls"].items()
           if {k: v for k, v in w["controls"][c].items() if k != "identity"} !=
           {k: v for k, v in d.items() if k != "identity"}]
    add("every control of words.json equals its control file", not bad, ", ".join(bad))
    bad = [rid for rid, lw in rec["log_words"].items()
           if str(rec["results"][rid].get("word")) != lw]
    add("the driver log's word of every run equals its result", not bad and len(rec["log_words"]) == len(w["runs"]),
        f"{len(rec['log_words'])} ends logged")
    bad = []
    for rid, r in rec["results"].items():
        if "energy" not in r:
            continue
        E = r["energy"]["E_steps"]
        if E[-1] != r["E_end"]:
            bad.append(f"{rid}: the last step's energy")
        if r["spec"]["path"] == "I" and abs((E[0] - r["E_line"]) - r["dE_start"]) > 1e-9 * abs(r["dE_start"]):
            bad.append(f"{rid}: the first step's energy")
        c = [r["prints"]["counts"][s]["count"] for s in SHIFTS]
        if not c[0] >= c[1] >= c[2]:
            bad.append(f"{rid}: counts not ordered")
        st = rec["states"].get(rid)
        if st and (st["damped"] != r["state"]["damped"] or st["exact"] != r["state"]["exact"]):
            bad.append(f"{rid}: the saved state's counters")
    add("the energy trails, the counts and the saved counters agree with the results", not bad, ", ".join(bad))
    tr = rec["tries"]
    add("every control has one try, met", all(len(v) == 1 and v[0]["met"] for v in tr.values()) and len(tr) == 10,
        f"{len(tr)} controls")
    a, b = rec["c10"]
    add("C-10's two listings hold the same files and digest", a["digest"] == b["digest"] and a["files"] == b["files"],
        f"{a['files']} files")
    for vec in ("dir", "time"):
        ew = w["words"]["kicks"][vec]["endpoint"]["word"]
        nr = [res for res in RES_ORDER if rec["results"][f"I_{res}_{vec}+_s2"].get("word") is not None]
        add(f"the endpoint word of the {KICK[vec]} kick follows from its runs' ends",
            (ew == "NOT CONVERGED") == bool(nr), f"{ew}; runs without an endpoint: {', '.join(nr)}")
    return out


# ----------------------------------------------------------------------------------------------- per run facts
def run_facts(rec, rid):
    r = rec["results"][rid]
    w = rec["words"]["runs"][rid]
    lab = run_label(rid)
    f = dict(id=rid, **lab, word=r.get("word"), reason=r.get("reason"))
    if r["spec"]["path"] in ("C7", "C7F"):
        f.update(clean({k: r[k] for k in ("a", "dist_G", "dist_over_a", "E_line", "E_end", "dE", "phases",
                                           "full_space", "returns", "c7_word", "does_not_fall", "n_sector",
                                           "bump_node")}))
        return f
    EL = r["E_line"]
    E = r["energy"]["E_steps"]
    dE = [E[i + 1] - E[i] for i in range(len(E) - 1)]
    drop = -r["dE_end_vs_line"]
    st = rec["states"][rid]
    lam_steps = [h["lam"] for h in st["history"] if h["phase"] == "damped"]
    car = rec["carry"][lab["res"]]
    ro = w["readout"]
    nf = ro["number_fractions"]
    fr4 = {k: nf[k] for k in ("family_periodic", "family_anti", "top_periodic", "top_anti")}
    kmax = max(fr4, key=fr4.get)
    caps = dict(damped=200 if lab["path"] == "I" else 30, exact=30)
    f.update(
        spec=r["spec"], a=r["a"], n_norm=r["n_norm"], E_line=EL, E_start=EL + r["dE_start"], dE_start=r["dE_start"],
        start_drop_rel=-r["dE_start"] / EL, E_stop=r["E_end"], dE_stop_vs_line=r["dE_end_vs_line"],
        drop=drop, drop_rel=drop / EL, E_steps=E, n_steps=len(E) - 1,
        step_change_last_rel=dE[-1] / EL, step_change_mean10_rel=sum(dE[-10:]) / 10 / EL,
        last10_over_drop=-sum(dE[-10:]) / drop, last10_all_falling=all(x < 0 for x in dE[-10:]),
        steps_rising=sum(1 for x in dE if x > 0), largest_step_change_rel=min(dE) / EL,
        largest_step_at=1 + dE.index(min(dE)),
        caps=caps, damped=r["state"]["damped"], exact=r["state"]["exact"],
        evaluations=r["calls"]["ev"] + r["calls"]["evh"], calls=r["calls"],
        lam_steps=lam_steps, lam_last_step=lam_steps[-1] if lam_steps else None, lam_carried=r["state"]["lam"],
        rises=r["energy"]["rises"], energy_rose=r["energy"]["energy_rose"],
        rose_as_first_written=r["energy"]["rose_as_first_written"], rise_bound=r["energy"]["bound"],
        counts={s: r["prints"]["counts"][s]["count"] for s in SHIFTS},
        counts_singular={s: r["prints"]["counts"][s]["singular"] for s in SHIFTS},
        line_count_L5=car["checks"]["L5"]["count"], grad_max=r["prints"]["grad_max"],
        grad_scale=r["prints"]["grad_scale"], grad_ratio=r["prints"]["grad_ratio"],
        rotation_quotient=r["prints"]["rotation_quotient"],
        angular_fraction_max=fr4[kmax], angular_fraction_where=kmax,
        angular_fraction_over_bar=fr4[kmax] > F_TOP,
        rotation_over_drop=ro["rotation_diag"] / drop if drop > 0 else None,
        rotation_over_bar=(ro["rotation_diag"] > F_ROT * drop) if drop > 0 else ro["rotation_diag"] > 0,
        flags=ro["flags"], end_sha256=r["end_sha256"], lam_max=max(lam_steps) if lam_steps else None,
        e1_change_rel=-drop / EL, lab_change_rel=(ro["lab_energy"] - EL) / EL,
        norm_over_kick=math.sqrt(nf["total"]) / r["a"], top_periodic_share=nf["top_periodic"])
    if lab["path"] == "II":
        f["lbfgs"] = r["lbfgs"]
        f["E_after_lbfgs"] = E[0]
    ro2 = {k: v for k, v in ro.items() if k != "profiles"}
    prof = ro["profiles"]
    g = THIN[car["grid"]]
    idx = list(range(0, len(prof["r"]), g))
    if idx[-1] != len(prof["r"]) - 1:
        idx.append(len(prof["r"]) - 1)
    ro2["profiles_thinned"] = {k: [float(f"{prof[k][i]:.4g}") for i in idx] for k in prof}
    f["readout"] = ro2
    return f


# ----------------------------------------------------------------------------------------------- the summary
def summary(rec, me_sha):
    w = rec["words"]
    runs = {rid: run_facts(rec, rid) for rid in w["runs"]}
    controls = {}
    for c in ("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-7", "C-8", "C-9", "C-10"):
        controls[c] = dict(tries=[dict(try_n=i + 1, met=t["met"], change=t["change"], note=t["note"])
                                  for i, t in enumerate(rec["tries"][c])],
                           met=w["controls"][c]["met"], record=clean(w["controls"][c]),
                           plan_time=PLAN_TIME[c], failing_input=FAILING[c], guards=GUARDS[c])
    controls["C-6"]["failing_input_read"] = clean(rec["c6_failing"])
    controls["C-10"]["listings"] = [clean(x) for x in rec["c10"]]
    carries = {}
    for res, c in rec["carry"].items():
        carries[res] = clean({k: c[k] for k in ("grid", "nphi", "checks", "vectors", "profile", "profile_sha256",
                                                "profile_sha256_due", "hash_ok", "grid_r_equal", "n_unknowns",
                                                "bandwidth", "rho09", "E_line", "n_norm", "word", "missed")})
    datasets = {}
    K = rec["K"]
    for f in sorted(list((K / "items").rglob("*.npz")) + list((K / "carry").glob("*.npz"))):
        datasets[str(f.relative_to(K))] = sha(f)
    stops = {}
    for vec in ("dir", "time"):
        stops[vec] = {rid: dict(E_stop=runs[rid]["E_stop"], drop_rel=runs[rid]["drop_rel"])
                      for rid in (f"I_A24_{vec}+_s2", f"I_A24_{vec}+_s2_n7475", f"II_A24_{vec}+_s2",
                                  f"I_A24_{vec}+_s1")}
    for res in RES_ORDER:
        stops[f"signs_{res}"] = {rid: dict(E_stop=runs[rid]["E_stop"], drop_rel=runs[rid]["drop_rel"])
                                 for rid in (f"I_{res}_dir+_s2", f"I_{res}_dir-_s2")}
    stops["signs_A24_n0"] = {rid: dict(E_stop=runs[rid]["E_stop"], drop_rel=runs[rid]["drop_rel"])
                             for rid in ("I_A24_dir+_s2_n0", "I_A24_dir-_s2_n0")}
    import numpy as np
    mags = {}
    for rid in ("I_A24_dir+_s2", "I_A24_time+_s2"):
        z = np.load(K / "items" / rid / "sections.npz", allow_pickle=False)
        mags[rid] = {k: float(np.max(np.abs(z[f"start_{k}"]))) for k in ("l3", "l4", "halfgap", "w_dir", "w_time")}
    return dict(
        sections_start_largest=mags,
        task="M5.74", note="a reader's summary: every word copied from words.json, every number from the result files",
        identity=rec["identity"], scripts_sha256=rec["hashes"], report_script_sha256=me_sha,
        record=w["record"],
        amendment_1=dict(ENERGY_ROSE_BOUND=1e-12, C9D_D_BAR_OFF_SCAN=1e-8, E7_TURNS=2,
                         rules=["ENERGY ROSE when an exact step, or the end against its start, rises by more than "
                                "1e-12 |E_line|; every rise recorded and read against the rule as first written",
                                "C-9 (d): on a scan point alpha within 1e-8 of a step and d below 1e-12; off the scan "
                                "points alpha within 1e-8 of a step and d at most 1e-8",
                                "(E7) over two turns of alpha; the first turn printed beside"]),
        cut=dict(damp100=rec["cut"]["damp100"], cut_kinds=rec["cut"]["cut_kinds"],
                 second_sign_cut=rec["cut"]["second_sign_cut"], steps=rec["cut"]["steps"], go=rec["cut"]["go"]),
        words=dict(as_given=w["words"]), controls=controls, carries=carries, runs=runs,
        prints=dict(as_given=w["prints"], energies_at_the_stops=stops),
        consistency=consistency(rec), datasets_sha256=datasets,
        after_the_words=dict(
            note=("after the words: a read made after the words, outside the frozen set; no word rests on it. (E1) on "
                  "the run's own radial grid at N, 2N and 4N angles, the stored start and stop interpolated exactly "
                  "in angle; changes from the line summed per sample, over E_line; and the line's own lab-frame "
                  "energy on 96 lab angles"),
            script="m5_74_angles.py", script_sha256=rec["angles_sha"], runs=rec["angles"]),
        sign_pairs={res: dict(E_plus=runs[f"I_{res}_dir+_s2"]["E_stop"], E_minus=runs[f"I_{res}_dir-_s2"]["E_stop"],
                              rel_diff=abs(runs[f"I_{res}_dir+_s2"]["E_stop"] - runs[f"I_{res}_dir-_s2"]["E_stop"])
                              / runs[f"I_{res}_dir+_s2"]["E_line"]) for res in RES_ORDER},
        thinning=("the radial profiles of O2 at every 8th node of grid A and every 16th of grid B, the last node kept, "
                  "4 significant digits; every other number whole"))


# ----------------------------------------------------------------------------------------------- the figures
def figures(rec, out_dir):
    os.environ.setdefault("MPLCONFIGDIR", str(rec["K"] / "cache" / "mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    out_dir = Path(out_dir)
    K = rec["K"]
    col = {"dir+": "#257de0", "time+": "#f47230", "dir-": "#00b894"}
    # the descent
    panels = [("A24, path I, s = 1e-2", [("I_A24_dir+_s2", "dir+", "-"), ("I_A24_time+_s2", "time+", "-"),
                                         ("I_A24_dir-_s2", "dir-", "-"), ("I_A24_dir+_s2_n7475", "dir+", "--"),
                                         ("I_A24_time+_s2_n7475", "time+", "--"), ("I_A24_dir+_s2_n0", "dir+", ":"),
                                         ("I_A24_dir-_s2_n0", "dir-", ":")]),
              ("B24, path I, s = 1e-2", [("I_B24_dir+_s2", "dir+", "-"), ("I_B24_time+_s2", "time+", "-"),
                                         ("I_B24_dir-_s2", "dir-", "-")]),
              ("A48, path I, s = 1e-2", [("I_A48_dir+_s2", "dir+", "-"), ("I_A48_time+_s2", "time+", "-"),
                                         ("I_A48_dir-_s2", "dir-", "-")]),
              ("A24, path I, s = 1e-1", [("I_A24_dir+_s1", "dir+", "-"), ("I_A24_time+_s1", "time+", "-")]),
              ("A24, path II, s = 1e-2", [("II_A24_dir+_s2", "dir+", "-"), ("II_A24_time+_s2", "time+", "-")])]
    name = {"dir+": "pair-to-director +", "time+": "pair-to-time +", "dir-": "pair-to-director −"}
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, (title, series) in zip(axs.flat, panels):
        cap = 30 if "path II" in title else 200
        for rid, k, ls in series:
            r = rec["results"][rid]
            E = np.array(r["energy"]["E_steps"])
            y = (r["E_line"] - E) / r["E_line"]
            lab = name[k]
            if rid.endswith("_n7475"):
                lab += ", seed 7475"
            elif rid.endswith("_n0"):
                lab += ", n = 0"
            elif "s = 1e-2" in title and "path I," in title:
                lab += ", seed 7474"
            kw = dict(marker="o", markevery=(10 if k == "dir-" else 20), markersize=5) if rid.endswith("_n0") else {}
            ax.plot(np.arange(len(E)), y, ls, color=col[k], lw=2, label=lab, **kw)
        ax.axvline(cap, color="0.45", lw=1.2, ls="-.")
        ax.text(cap, 0.03, f" damped cap {cap}", transform=ax.get_xaxis_transform(), rotation=90, ha="left",
                va="bottom", fontsize=9)
        ax.set_yscale("log")
        ax.set_xlim(-0.03 * cap, 1.06 * cap)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("damped step after the L-BFGS-B part" if "path II" in title else "damped step")
        ax.set_ylabel(r"$(E_{\mathrm{line}} - E_k) / E_{\mathrm{line}}$")
        ax.grid(True, which="major", color="0.9", lw=0.6)
        ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    axs.flat[-1].axis("off")
    axs.flat[-1].text(0.02, 0.95, "No exact step ran in any run (exact cap 30).\nEvery run stopped at its damped cap.\n"
                      "Each curve ends at the stop, not at an endpoint.", va="top", fontsize=10,
                      transform=axs.flat[-1].transAxes)
    fig.tight_layout()
    fig.savefig(out_dir / "m5_74_descent.png", dpi=110)
    plt.close(fig)
    # the sections
    rows = []
    for vec in ("dir", "time"):
        rows.append((f"I_A24_{vec}+_s2", "start", f"{KICK[vec]} +, start (A24)"))
        for res in RES_ORDER:
            rows.append((f"I_{res}_{vec}+_s2", "end", f"{KICK[vec]} +, at the stop ({res})"))
    cols = [("l3", r"$\lambda_{(3)} - 1$", True), ("l4", r"$\lambda_{(4)} - g$", True),
            ("halfgap", "weak half-gap", False), ("w_dir", r"$|w|$ (pair-to-director)", False),
            ("w_time", r"$|w|$ (pair-to-time)", False)]
    fig = plt.figure(figsize=(17, 27))
    for i, (rid, when, rlab) in enumerate(rows):
        z = np.load(K / "items" / rid / "sections.npz", allow_pickle=False)
        r = z[f"{when}_r"]
        phi = z[f"{when}_phi"]
        N = len(phi)
        te = 2 * np.pi * (np.arange(N + 1) - 0.5) / N
        re_ = np.concatenate([[0.0], 0.5 * (r[1:] + r[:-1]), [0.5]])
        for j, (key, clab, signed) in enumerate(cols):
            ax = fig.add_subplot(len(rows), len(cols), i * len(cols) + j + 1, projection="polar")
            C = z[f"{when}_{key}"]
            if signed:
                v = float(np.max(np.abs(C))) or 1.0
                pm = ax.pcolormesh(te, re_, C, cmap="RdBu_r", vmin=-v, vmax=v, shading="flat")
            else:
                pm = ax.pcolormesh(te, re_, C, cmap="viridis", vmin=0.0, vmax=float(np.max(C)) or 1.0,
                                   shading="flat")
            ax.set_ylim(0, 0.5)
            ax.set_yticks([0.1, 0.3, 0.5])
            ax.set_yticklabels(["0.1", "0.3", "0.5"], fontsize=6)
            ax.set_xticks([])
            ax.grid(False)
            cb = fig.colorbar(pm, ax=ax, fraction=0.046, pad=0.06)
            cb.ax.tick_params(labelsize=7)
            cb.formatter.set_powerlimits((-2, 2))
            cb.update_ticks()
            cb.ax.yaxis.get_offset_text().set_fontsize(7)
            if i == 0:
                ax.set_title(clab, fontsize=11, pad=14)
            if j == 0:
                ax.text(-0.55, 0.5, rlab, transform=ax.transAxes, rotation=90, va="center", ha="center",
                        fontsize=10)
    fig.text(0.5, 0.004, "each disk: radius 0.5 around the axis, the lab angle around it; "
             "the colors scaled per panel", ha="center", fontsize=10)
    fig.tight_layout(rect=(0.02, 0.01, 1, 1))
    fig.savefig(out_dir / "m5_74_sections.png", dpi=90)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- the tables
GROUP = {"dir": "pair-to-director, A24", "time": "pair-to-time, A24", "signs_A24": "the two signs, A24",
         "signs_B24": "the two signs, B24", "signs_A48": "the two signs, A48",
         "signs_A24_n0": "the two signs, A24, n = 0"}


def tables(S):
    T = []
    R = S["runs"]
    W = S["words"]["as_given"]

    def tab(head, rows):
        T.append("| " + " | ".join(head) + " |")
        T.append("| " + " | ".join("---" for _ in head) + " |")
        for r_ in rows:
            T.append("| " + " | ".join(str(c) for c in r_) + " |")
        T.append("")
    T.append("## T1 the words")
    rows = []
    for vec in ("dir", "time"):
        k = W["kicks"][vec]
        rows.append([f"the {KICK[vec]} kick, the energy", k["energy"]["word"], "; ".join(k["energy"]["missing"])])
        rows.append([f"the {KICK[vec]} kick, the endpoint", k["endpoint"]["word"], "; ".join(k["endpoint"]["reasons"])])
    rows.append(["the two spectator choices", W["choices"]["word"], "; ".join(W["choices"]["notes"])])
    rows.append(["against the registered expectation", W["against"]["registered"], ""])
    rows.append(["against the dated opinion", W["against"]["dated_opinion"], ""])
    tab(["Item", "Word", "Inputs Of The Rule (words.json)"], rows)

    order = [rid for rid in R if R[rid]["path"] in ("I", "II")]
    T.append("## T2 how each descent ended")
    rows = []
    for rid in order:
        f = R[rid]
        steps = (f"{f['damped']}/{f['caps']['damped']} damped (raises: cap 30 per step, λ at most "
                 f"{fm(f['lam_max'])}), {f['exact']}/30 exact, {f['evaluations']} evaluations")
        if f["path"] == "II":
            steps = (f"L-BFGS-B {f['lbfgs']['evaluations']}/15000 evaluations ({f['lbfgs']['nit']} iterations); "
                     + steps)
        c = f["counts"]
        rows.append([f"`{rid}`", f["res"], KICK[f["vec"]] + " " + ("−" if f["sign"] == "-" else "+"), f["s"],
                     f["seed"], f["path"], f"{f['word']}: {f['reason']}", steps, fm(f["drop_rel"]),
                     fm(f["grad_ratio"]), f"{c[SHIFTS[0]]}, {c[SHIFTS[1]]}, {c[SHIFTS[2]]} ({f['line_count_L5']})",
                     fm(f["lam_last_step"]), fm(f["rotation_quotient"])])
    tab(["Run", "Res.", "Kick", "s", "Seed", "Path", "Reason", "Steps Against Caps",
         r"Drop At The Stop / $`E_{\mathrm{line}}`$", "Gradient Ratio",
         "Counts At $`-10^{-6}, -10^{-5}, -10^{-4}`$ (The Line's L5)", "λ, Last Step", "Rotation Quotient"], rows)

    T.append("## T3 the state at the stop")
    rows = []
    for rid in order:
        f = R[rid]
        ro = f["readout"]
        rows.append([f"`{rid}`", fm(f["start_drop_rel"]), fm(f["e1_change_rel"]), fm(f["lab_change_rel"]),
                     fm(f["norm_over_kick"]), fm(f["top_periodic_share"]), fm(f["step_change_last_rel"]),
                     fm(f["step_change_mean10_rel"]), fm(f["last10_over_drop"]),
                     "yes" if f["last10_all_falling"] else "no", f["steps_rising"],
                     (ro["sector"] or "no n") + (f" ({fm(ro['A_other'])})" if ro["A_other"] else ""),
                     fm(ro["A_ps"]), f"{fm(f['angular_fraction_max'])} ({f['angular_fraction_where'].replace('_', ' ')})",
                     fm(ro["rotation_diag"]), fm(f["rotation_over_drop"]), ", ".join(ro["flags"]) or "none"])
    tab(["Run", "Start Below The Line / $`E_{\\mathrm{line}}`$", "(E1) Change At The Stop, N Angles / $`E_{\\mathrm{line}}`$",
         "Lab-Frame Change At The Stop / $`E_{\\mathrm{line}}`$",
         "$`\\lVert x - x_{\\mathrm{line}} \\rVert_{\\mathsf G} / a`$", "Share At The Top Two Periodic Numbers",
         "Last Step's Change / $`E_{\\mathrm{line}}`$", "Mean Of The Last 10 / $`E_{\\mathrm{line}}`$",
         "Last 10 Steps / Drop", "Each Of The Last 10 Lowered E", "Steps That Rose", "Sector ($`A_{\\mathrm{other}}`$)",
         "$`A_{\\mathrm{ps}}`$", "Largest Number Fraction (Where)", "Rotation Diagnostic", "Over The Drop", "Flags"],
        rows)

    T.append("## T4 readouts O1 to O3 at the stop, record kicks")
    rec_ids = [f"I_{res}_{vec}+_s2" for vec in ("dir", "time") for res in RES_ORDER]
    rows = []
    for rid in rec_ids:
        f, ro = R[rid], R[rid]["readout"]
        rows.append([KICK[f["vec"]], f["res"], fm(f["drop"], 4), fm(ro["S_d"]), fm(ro["S_t"]), fm(ro["P_3"]),
                     fm(ro["P_4"]), fm(ro["Sigma"]), fm(ro["Sigma_start"]), ro["carrier"],
                     ", ".join(("+" if x_ > 0 else "\u2212") + "1" for x_ in ro["carrier_signs"]), fm(ro["gap_change"]),
                     fm(ro["A_other"]), ro["sector"]])
    tab(["Kick", "Res.", "O1 Drop", "O2 $`S_d`$", "$`S_t`$", "$`P_3`$", "$`P_4`$", "Σ", "Σ At The Start", "Carrier",
         "Its Signs", "Gap Change", "O3 $`A_{\\mathrm{other}}`$", "Sector"], rows)
    T.append("## T5 readouts O4 to O6 at the stop, record kicks")
    rows = []
    for rid in rec_ids:
        f, ro = R[rid], R[rid]["readout"]
        nf = ro["number_fractions"]
        rows.append([KICK[f["vec"]], f["res"], fm(ro["A_ps"]), fm(ro["A_ps_parts"]["dir"]),
                     fm(ro["A_ps_parts"]["time"]), fm(ro["tilt_max"]), fm(ro["zero_radius"]), fm(ro["wall_fraction"]),
                     f"{fm(nf['family_periodic'])}, {fm(nf['family_anti'])}",
                     f"{fm(nf['top_periodic'])}, {fm(nf['top_anti'])}", fm(ro["cut_fraction"]),
                     fm(ro["rotation_diag"]), fm(ro["lab_energy"], 8), fm(ro["E"], 8)])
    tab(["Kick", "Res.", "O4 $`A_{\\mathrm{ps}}`$", "Director Part", "Time Part", "O5 Largest Tilt",
         "Zero Radius", "O6 $`W`$", "Family Fractions (Periodic, Anti)", "Top-Number Fractions (Periodic, Anti)",
         "Inner-Cut Fraction", "Rotation Diagnostic", "Lab-Frame Energy (96 Angles)", "(E1) Energy"], rows)

    T.append("## T6 the controls")
    rows = []
    C = S["controls"]
    for c in ("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-7", "C-8", "C-9", "C-10"):
        d = C[c]["record"]
        if c == "C-1":
            rd = "; ".join(f"{x['grid']}{x['nphi']}: {fm(x['rel'], 2)}" for x in d["rows"])
            fl = "relative errors " + ", ".join(fm(x["fail_rel"], 2) for x in d["rows"])
        elif c == "C-2":
            rd = f"{fm(d['err'], 2)} of the largest entry, 60 entries, smallest gap {fm(d['min_gap'], 2)}"
            fl = f"{fm(d['failing_err'], 2)}"
        elif c == "C-3":
            p = d["parts"]
            rd = (f"(a) {fm(p['a']['abs_over_largest'], 2)}, per entry {fm(p['a']['per_entry'], 2)}; (b) at most "
                  f"{fm(max(x['abs_over_largest'] for x in p['b']), 2)}, per entry "
                  f"{fm(max(x['per_entry'] for x in p['b']), 2)}; (c) half-gap 1e-2 to 1e-10: at most "
                  f"{fm(max(x['abs_over_largest'] for x in p['c']), 2)}, per entry "
                  f"{fm(max(x['per_entry'] for x in p['c']), 2)}")
            fl = f"{fm(d['failing']['abs_over_largest'], 2)}, per entry {fm(d['failing']['per_entry'], 2)}: not met"
        elif c == "C-4":
            rd = (f"(a) {fm(max(d['a']), 2)}; (b) at most {fm(max(x['rel'] for x in d['b']), 2)}")
            fl = f"half-integer numbers off by {fm(min(d['failing'][i] for i in (0, 1, 2, 6, 7, 8)), 2)} to " \
                 f"{fm(max(d['failing']), 2)}; integer numbers unchanged"
        elif c == "C-5":
            p = d["problems"]
            rd = (f"(i) energies equal, mirror distance {fm(p['i']['mirror'], 2)}, {p['i']['steps'][0][0]} damped "
                  f"and {p['i']['steps'][0][1]} exact; (ii) {fm(p['ii']['dE_rel'], 3)} relative apart; (iii) returns "
                  f"in {p['iii']['steps'][0][1]} exact steps; (iv) seven outcomes: the met case no word, the six others NOT CONTINUED, each with its own reason; (v) the "
                  f"segmented path equal to the bit")
            fl = "each reads the other's rule as not met"
        elif c == "C-6":
            rd = (f"(a) {d['iterates']} iterates per sign equal to the bit under the director flip; the energies at "
                  f"the stops equal to the bit ({fm(d['E_plus'], 10)}); (b) not compared: no endpoint")
            fi = C["C-6"]["failing_input_read"]
            fl = f"the iterates part ({fi['iterates_plus']} iterates per sign, one damped step)"
        elif c == "C-7":
            rd = "; ".join(f"{k}: {v}" for k, v in d["runs"].items())
            fl = f"{d['failing_input']['run']}: {d['failing_input']['word']}, reads {d['failing_input']['c7_word']}"
        elif c == "C-8":
            rd = "; ".join(f"{x['block']} at {fm(x['shift'])}: {x['count']} ({x['known']})" for x in d["rows"][:3])
            rd += "; 474: 1433 (1433) at the three shifts; L5 met on A24 and B24"
            fl = "the counts differ from the known"
        elif c == "C-9":
            p = d["parts"]
            rows9 = p["d"]["rows"]
            rd = (f"(a) Σ = 0, A_ps = 0; (b) S_d {fm(p['b']['S_d'], 10)} against {fm(p['b']['S_d_known'], 10)}; "
                  f"(c) {fm(p['c']['top'], 10)}, {fm(p['c']['cut'], 10)}, {fm(p['c']['wall'], 10)}; (d) on the scan "
                  f"α {rows9[0]['alpha_steps']}, d {fm(rows9[0]['d'])}; off it α {rows9[1]['alpha_steps']:.11f}, d "
                  f"{fm(rows9[1]['d'], 2)}; (e) {p['e']['word']}")
            fl = f"(b) S_d reads {fm(p['b']['failing_S_d'])}; (d) α read {fm(p['d']['failing_alpha'])}"
        else:
            L = C["C-10"]["listings"]
            rd = f"{L[0]['files']} files, the two listings identical, {L[1]['n_differences']} differences"
            fl = "the listings differ"
        rows.append([c, len(C[c]["tries"]), "yes" if C[c]["met"] else "no", rd, C[c]["plan_time"],
                     f"{C[c]['failing_input']}: {fl}", C[c]["guards"]])
    tab(["Control", "Tries", "Met", "Read", "Plan Time", "Failing Input, As It Read", "Guards"], rows)

    T.append("## T7 the carries")
    rows = []
    for res in RES_ORDER:
        c = S["carries"][res]
        ch = c["checks"]
        rows.append([res, f"{fm(ch['L1']['E1'], 10)} ({fm(ch['L1']['rel'], 2)}; stored {fm(ch['L1']['E_continued_stored'], 10)})",
                     fm(ch["L2"]["over_E"], 2),
                     f"{fm(c['vectors']['dir']['L3']['met'])}, {fm(c['vectors']['time']['L3']['met'])}",
                     f"{fm(c['vectors']['dir']['L4']['rel'], 2)}, {fm(c['vectors']['time']['L4']['rel'], 2)}",
                     f"{ch['L5']['count']}" + (" (printed)" if ch["L5"]["expected"] is None else
                                               f" ({ch['L5']['expected']})"),
                     f"{fm(c['vectors']['dir']['mu'], 10)}, {fm(c['vectors']['time']['mu'], 10)}",
                     f"{fm(c['vectors']['dir']['other_pair_weight'], 2)}, "
                     f"{fm(c['vectors']['time']['other_pair_weight'], 2)}"])
    tab(["Res.", "L1 (E1) At The Line (Relative To IE-G; Stored E_continued)", "L2 Half Decrement / E", "L3 Met (Dir, Time)",
         "L4 Relative (Dir, Time)", "L5 Count (Due)", "Stored Values (Dir, Time)", "Other Pair's Weight"], rows)
    rows = []
    for res in RES_ORDER:
        for vec in ("dir", "time"):
            v = S["carries"][res]["vectors"][vec]
            rows.append([res, KICK[vec], fm(v["a"]["1e-2"], 4), ", ".join(fm(x["R"], 8) for x in v["pretest"]["rows"]),
                         v["pretest"]["word"], ", ".join(fm(x, 8) for x in v["pretest_lab"]["R"]),
                         v["pretest_lab"]["word"], ", ".join(fm(x["odd"]) for x in v["pretest"]["rows"])])
    tab(["Res.", "Vector", "a(1e-2)", "R At s = 1e-2, 1e-2.5, 1e-3 (E1)", "Word", "R By lab_change", "Word",
         "ΔE(a) − ΔE(−a)"], rows)

    T.append("## T8 the prints at the stops (no endpoint: not compared)")
    rows = []
    P = S["prints"]["as_given"]
    for key in ("seed_dir", "route_dir", "amp_dir", "seed_time", "route_time", "amp_time"):
        rows.append([key, P[key]["state"]])
    for res in RES_ORDER:
        rows.append([f"c6b {res}", P["c6b"][res]])
    tab(["Print", "As words.json Gives It"], rows)
    rows = []
    for grp, d in S["prints"]["energies_at_the_stops"].items():
        for rid, v in d.items():
            rows.append([GROUP.get(grp, grp), f"`{rid}`", fm(v["E_stop"], 10), fm(v["drop_rel"])])
    tab(["Group", "Run", "Energy At The Stop", "Drop / $`E_{\\mathrm{line}}`$"], rows)

    T.append("## T12 after the words: the same starts and stops on more angles")
    A = S["after_the_words"]["runs"] or {}
    rows = []
    for rid in order:
        a_ = A.get(rid)
        if not a_:
            continue
        ns = list(a_["stop"])
        rows.append([f"`{rid}`", a_["N"], ", ".join(fm(a_["start"][n]) for n in ns),
                     ", ".join(fm(a_["stop"][n], 4) for n in ns), fm(a_["lab_stop_rel"], 4), fm(a_["lab_line_rel"], 2),
                     "above" if a_["stop"][ns[1]] > 0 else "below"])
    tab(["Run", "N", "Start: (E1) Change On N, 2N, 4N / $`E_{\\mathrm{line}}`$",
         "Stop: (E1) Change On N, 2N, 4N / $`E_{\\mathrm{line}}`$", "Stop: Lab-Frame Change / $`E_{\\mathrm{line}}`$",
         "Line: Lab-Frame Change / $`E_{\\mathrm{line}}`$", "Stop On 2N Against The Line"], rows)
    T.append("## T13 the two signs of the pair-to-director kick at the stops")
    tab(["Res.", "Energy At The Stop, +", "Energy At The Stop, \u2212", "Difference / $`E_{\\mathrm{line}}`$"],
        [[res, fm(v["E_plus"], 12), fm(v["E_minus"], 12), fm(v["rel_diff"], 2)] for res, v in S["sign_pairs"].items()])
    T.append("## T14 the start panels of the sections figure: the largest value of each (A24)")
    tab(["Run", "λ(3) − 1", "λ(4) − g", "Weak Half-Gap", "w, Pair-To-Director", "w, Pair-To-Time"],
        [[f"`{rid}`"] + [fm(v[k], 2) for k in ("l3", "l4", "halfgap", "w_dir", "w_time")]
         for rid, v in S["sections_start_largest"].items()])
    T.append("## T9 consistency")
    tab(["Check", "Holds", "Detail"], [[c["check"], "yes" if c["holds"] else "NO", c["detail"]]
                                       for c in S["consistency"]])
    T.append("## T10 rises against both rules of amendment 1")
    rows = [[f"`{rid}`", len(R[rid]["rises"]), len(R[rid]["energy_rose"]), R[rid]["rose_as_first_written"],
             fm(R[rid]["rise_bound"], 3)] for rid in order]
    tab(["Run", "Rises Recorded", "ENERGY ROSE (Bound)", "As First Written", "Bound"], rows)
    T.append("## T11 C-7")
    rows = []
    for rid in ("C7_A24_s2", "C7_A24_s0", "C7F_A24_s2"):
        f = R[rid]
        rows.append([f"`{rid}`", f["s"], "all ten entries" if f["full_space"] else "the line's own sector",
                     f"{f['phases']['damped']} damped, {f['phases']['exact']} exact", fm(f["dist_over_a"], 2),
                     fm(f["dE"], 3), f["c7_word"], f["word"] or "endpoint"])
    tab(["Run", "s", "End Test Over", "Phases", "Distance / a", "E_end − E_line", "C-7 Word", "Driver"], rows)
    return "\n".join(T) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kdir", default=str(KDEF))
    ap.add_argument("--summary")
    ap.add_argument("--figures")
    ap.add_argument("--tables")
    a = ap.parse_args()
    K = Path(a.kdir)
    os.environ["MPLCONFIGDIR"] = str(K / "cache" / "mpl")
    rec = read_record(K)
    me = sha(Path(__file__).resolve())
    S = summary(rec, me)
    if a.summary:
        txt = json.dumps(S, indent=None, sort_keys=False, allow_nan=False)
        Path(a.summary).write_text(txt + "\n")
        print(f"summary {len(txt.encode())} bytes")
    if a.figures:
        figures(rec, a.figures)
    if a.tables:
        Path(a.tables).write_text(tables(S))
    print("report sha256", me)
    for c in S["consistency"]:
        print(("holds  " if c["holds"] else "FAILS  ") + c["check"], c["detail"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
