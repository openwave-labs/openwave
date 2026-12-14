"""M5.70, the report of the Hessian read IH2 (m5_70_amendment_2.md, sections V, VI, IX, XI): reads the end files of the
units and the backgrounds and the words file written by m5_70_hessian.py, and writes the summary JSON, the tables and
the plots. It decides no word: every word and every sentence is read from the words file, which one function of
m5_70_hessian.py wrote from the end files.

EQUATIONS FIRST
---------------
Nothing is computed here beyond tabulation. The quantities printed are those of m5_70_hessian.py: the counts N_g(sigma)
of (26) at the 25 rungs on the five grids, the words of (27), the band counts B_g(n) of (28) (readout 1), the values
and their numbering by (29) (readout 2), the wall words of readout 3, the first value above the band's upper edge (readout 4), the
continuation's record per background (section IV) and the controls' results (section VII).

EQUATION-TO-CODE MAP
--------------------
    the record of every unit (word, sentence, counts)     unit_rows
    the backgrounds (continuation, C-26, costs)          background_rows
    the controls                                         control_rows
    readouts 1 to 4                                      readout_rows
    the summary JSON (the distilled record)              distill (frozen_sets, controls_record, solves_record,
                                                         backgrounds_record, units_record, readouts_record)
    the findings' tables (markdown)                      draft_tables, tables_file
    the figures m5_70_h_*.png                            figures
    (the selftest's synthetic summary and tables)        summary, tables_md, plots

MODES
-----
    python3 -I m5_70_hessian_report.py --run ../checkpoints/m5_70/run_h --summary ../data/m5_70_hessian_summary.json
    python3 -I m5_70_hessian_report.py --run ../checkpoints/m5_70/run_h --tables FILE   (the findings' tables)
    python3 -I m5_70_hessian_report.py --run ../checkpoints/m5_70/run_h --plots ../plots   (m5_70_h_*.png)
    python3 -I m5_70_hessian_report.py --selftest
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

# caches, bytecode and temporary files under the run folder (never beside the tracked scripts or in the system temp)
_HERE0 = Path(__file__).resolve().parent
if _HERE0.parent.name == "scripts_frozen":
    _RUNDIR = _HERE0.parent.parent
elif _HERE0.name == "scripts_at_launch":
    _RUNDIR = _HERE0.parent
else:
    _RUNDIR = _HERE0.parent / "checkpoints" / "m5_70" / "run_h"
os.environ.setdefault("NUMBA_CACHE_DIR", str(_RUNDIR / "cache" / "numba"))
sys.pycache_prefix = str(_RUNDIR / "cache" / "pycache")
(_RUNDIR / "cache" / "tmp").mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(_RUNDIR / "cache" / "tmp")
tempfile.tempdir = str(_RUNDIR / "cache" / "tmp")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_70_hessian as HS  # noqa: E402


def _read(p):
    return json.loads(Path(p).read_text())


def load(run_dir):
    """the run's records: the words file, every end file, every control result"""
    run_dir = Path(run_dir)
    words = _read(run_dir / "words" / "words.json") if (run_dir / "words" / "words.json").exists() else None
    # the control results of the frozen set that wrote the words file (another identity counts as absent)
    ident = (words or {}).get("identity")
    return dict(words=words, ends=HS.load_ends(run_dir), controls=HS.load_controls(run_dir, identity=ident))


def unit_rows(rec):
    """one row per unit: key, label, block, number, word, the rung or bracket, the zero-coupling word beside"""
    rows = []
    w = rec["words"] or {}
    for lab, key, rd, ed, Kv, dl in HS.KEYS:
        for bid in HS.BLOCK_IDS:
            u = ((w.get("units") or {}).get(key) or {}).get(bid)
            if u is None:
                rows.append(dict(label=lab, key=key, block=bid, number=HS.number_str(bid), word="(no words file)",
                                 word_record="(no words file)", word_sread="(no words file)"))
                continue
            rows.append(dict(label=lab, key=key, block=bid, number=HS.number_str(bid), word=u["word"],
                             word_record=u.get("word_record", u["word"]), word_sread=u.get("word_sread"),
                             sentence_sread=u.get("sentence_sread"), reason_sread=u.get("reason_sread"),
                             bracket=u.get("bracket"), c=u.get("c"), c0=u.get("c0"), rung=u.get("rung"),
                             reason=u.get("reason"), zero_coupling_word=u.get("zero_coupling_word"),
                             printed_only=u.get("printed_only"), consistency_check=u.get("consistency_check"),
                             sentence=u.get("sentence")))
    return rows


def background_rows(rec):
    rows = []
    for iid, e in sorted(rec["ends"].items()):
        if not iid.startswith(("H_", "W_")):
            continue
        c = e.get("continuation") or {}
        c26 = e.get("c26") or {}
        rows.append(dict(id=iid, key=e.get("key"), grid=e.get("grid"), wall=e.get("wall"), word=e.get("word"),
                         reason=e.get("reason"), source=(e.get("source") or {}).get("row"),
                         sha256_end=(e.get("source") or {}).get("sha256_end"),
                         damped_steps=c.get("damped_steps"), exact_steps=c.get("exact_steps"),
                         dE_rel=c.get("dE_rel"), max_move_over_b0=c.get("max_move_over_b0"),
                         profile_sha256=c.get("profile_sha256"),
                         c26_a=(c26.get("a") or {}).get("met"), c26_b=(c26.get("b") or {}).get("met"),
                         c26_c=(c26.get("c") or {}).get("met"), cost=e.get("cost")))
    return rows


def control_rows(rec):
    rows = []
    for cid in ("C-21", "C-22", "C-23", "C-25", "S-25d", "C-27", "C-28", "C-22-disk"):
        c = rec["controls"].get(cid)
        rows.append(dict(id=cid, met=None if c is None else c.get("met"), try_n=None if c is None else c.get("try"),
                         fail_input_fails=None if c is None else c.get("fail_input_fails"),
                         fail_input_as_plan_says=None if c is None else c.get("fail_input_as_plan_says")))
    c24 = (rec["words"] or {}).get("c24") or {}
    for k0, v in c24.items():
        rows.append(dict(id=f"C-24 ({k0})", met=v.get("met"), fail_input_fails=v.get("fail_input_fails"),
                         fail_input_as_plan_says=v.get("fail_input_as_plan_says")))
    return rows


def readout_rows(rec):
    w = rec["words"] or {}
    return {f"readout{n}{t}": w.get(f"readout{n}{t}") for n in (1, 2, 3, 4) for t in ("", "_sread")}


def summary(rec):
    units = unit_rows(rec)
    tally = {"record": {}, "sread": {}}
    for u in units:
        for t, wk in (("record", "word_record"), ("sread", "word_sread")):
            base = str(u.get(wk)).split(" (")[0]
            if base.startswith("NO VALUE BELOW"):
                base = "NO VALUE BELOW"
            tally[t][base] = tally[t].get(base, 0) + 1
    w = rec["words"] or {}
    return dict(units=units, tally=tally, backgrounds=background_rows(rec), controls=control_rows(rec),
                readouts=readout_rows(rec), limits=HS.LIMITS, sread_clause=w.get("sread_clause"),
                sread_clause_readout2=w.get("sread_clause_readout2"),
                note="every word and sentence is read from the words file written by m5_70_hessian.py; the record "
                     "and the supplementary read (S-READ) are printed side by side, never one without the other")


def _cell(x):
    return "" if x is None else str(x).replace("|", "\\|")


def tables_md(summ):
    out = [f"S-READ: {summ.get('sread_clause')}", "",
           "| Unit | Number | Word (Record) | Word (S-READ) | Beside: Zero Coupling |", "| --- | --- | --- | --- | --- |"]
    for u in summ["units"]:
        out.append(f"| {_cell(u['label'])} | {_cell(u['number'])} | {_cell(u['word_record'])} | "
                   f"{_cell(u.get('word_sread'))} | {_cell(u.get('zero_coupling_word'))} |")
    out += ["", "| Background | Word | Damped | Exact | Change Of E | Largest Move / b0 | C-26 (a, b, c) |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for b in summ["backgrounds"]:
        out.append(f"| {_cell(b['id'])} | {_cell(b['word'] or 'read')} | {_cell(b['damped_steps'])} | "
                   f"{_cell(b['exact_steps'])} | {_cell(b['dE_rel'])} | {_cell(b['max_move_over_b0'])} | "
                   f"{_cell(b['c26_a'])}, {_cell(b['c26_b'])}, {_cell(b['c26_c'])} |")
    out += ["", "| Control | Met | Failing Input Fails | As The Plan Says |", "| --- | --- | --- | --- |"]
    for c in summ["controls"]:
        out.append(f"| {_cell(c['id'])} | {_cell(c['met'])} | {_cell(c['fail_input_fails'])} | "
                   f"{_cell(c['fail_input_as_plan_says'])} |")
    return "\n".join(out) + "\n"


def plots(rec, outdir):
    """per key: the counts at the negative rungs on the five grids, one panel per block (prints, no word)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    made = []
    for lab, key, rd, ed, Kv, dl in HS.KEYS:
        bgs = {g: rec["ends"].get(f"H_{key}_g{g}") for g in HS.GRID_ORDER}
        if not any(b and b.get("blocks") for b in bgs.values()):
            continue
        fig, axes = plt.subplots(4, 7, figsize=(21, 11), sharex=True)
        for ax, bid in zip(axes.ravel(), HS.BLOCK_IDS):
            for g in HS.GRID_ORDER:
                b = (bgs.get(g) or {}).get("blocks", {}).get(bid)
                if b:
                    ax.step(range(len(HS.NEG)), b["counts"][:len(HS.NEG)], where="mid", label=g)
            ax.set_title(f"{lab} {HS.number_str(bid)}" + (" (twist)" if bid == "n0v" else ""), fontsize=8)
            ax.set_yscale("symlog")
        for ax in axes.ravel()[len(HS.BLOCK_IDS):]:
            ax.axis("off")
        axes.ravel()[0].legend(fontsize=7)
        fig.suptitle(f"{lab} ({key}): counts below the negative rungs -1e3 ... -1e-6, five grids", fontsize=10)
        f = outdir / f"m5_70_h_counts_{lab.replace('-', '')}.png"
        fig.savefig(f, dpi=80)
        plt.close(fig)
        made.append(str(f.name))
    return made


# ============================================================================= the distilled record (the summary JSON)
def _ri(x, nd=10):
    """a float written to nd significant digits (the summary's size); integers, strings and None unchanged"""
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return str(x)
        return float(f"{x:.{nd}g}")
    if isinstance(x, dict):
        return {k: _ri(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_ri(v, nd) for v in x]
    return x


# the reason of each frozen set and of each stopped control, written in the summary as the fact it records (the
# run's own label is not carried); a set or control not listed keeps the run's text
FREEZE_REASON = {
    1: "the scripts of the run, frozen before the timing unit and the first tries of the controls",
    2: "C-25 (f)'s evaluation fixed; C-22-disk and the supplementary read added; a stricter test of C-21's parts for "
       "the supplementary read; a launcher command that marks a control as stopped",
}
STOP_FACT = {
    "C-21": "stopped after its first try: no defect of its script; a decision of the maintainers; NOT MET in the record",
    "C-22": "stopped after its first try: no defect of its script (its known answer is the plan's text); a decision "
            "of the maintainers; NOT MET in the record",
}


def _iso(ep):
    import datetime
    return None if ep is None else datetime.datetime.fromtimestamp(float(ep), datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def frozen_sets(run_dir):
    run_dir = Path(run_dir)
    out = []
    f = run_dir / "freezes.json"
    for fr in (_read(f) if f.exists() else []):
        hs = run_dir / "scripts_frozen" / str(fr["number"]) / "hashes.json"
        out.append(dict(number=fr["number"], identity=fr["identity"], frozen_utc=_iso(fr["epoch"]),
                        reason=FREEZE_REASON.get(fr["number"], fr["reason"]),
                        sha256=(_read(hs)["hashes"] if hs.exists() else None)))
    return out


def _distill_control(cid, r):
    """the numbers of one control result (nothing decided here)"""
    base = dict(met=r.get("met"), fail_input=r.get("fail_input"), fail_input_fails=r.get("fail_input_fails"),
                fail_input_as_plan_says=r.get("fail_input_as_plan_says"), label=r.get("label"),
                identity=r.get("identity"))
    if cid == "C-21":
        base["operators"] = [dict(name=x["name"], word=x["word"], expected=x["expected"], word_ok=x["word_ok"],
                                  jacobi_equals_unscaled=x["jacobi_equals_unscaled"], lowest=x["lowest"])
                             for x in r["reads"]]
        base["fail_reads"] = r.get("fail_reads")
        base["bar_rel"] = r.get("bar_rel")
    elif cid in ("C-22", "C-22-disk", "C-23", "C-27", "S-25d"):
        base["reads"] = r.get("reads")
        if cid in ("C-22", "C-22-disk"):
            base["fail_reads"] = [dict(name=x["name"]) for x in (r.get("fail_reads") or [])]
    elif cid == "C-25":
        base["parts"] = r.get("parts")
    elif cid == "C-28":
        base["reads"] = {k: v.get("ok") for k, v in (r.get("reads") or {}).items()}
        base["fail_reads"] = r.get("fail_reads")
    return base


def controls_record(run_dir):
    run_dir = Path(run_dir)
    out = {}
    for d in sorted((run_dir / "controls").glob("*")) if (run_dir / "controls").exists() else []:
        tf = d / "tries.json"
        tr = _read(tf) if tf.exists() else {}
        results = {}
        for f in sorted(d.glob("result_*.json")):
            lab = f.stem[len("result_"):]
            results[lab] = _distill_control(d.name, _read(f))
        out[d.name] = dict(counted_tries=tr.get("counted"), stopped=tr.get("stopped"),
                           stopped_reason=(STOP_FACT.get(d.name, tr.get("stopped_reason"))
                                           if tr.get("stopped") else tr.get("stopped_reason")),
                           history=[dict(label=h.get("label"), kind=h.get("kind"), counted=h.get("counted"),
                                         raised=h.get("raised"), frozen=h.get("frozen"), utc=_iso(h.get("epoch")),
                                         note=h.get("note"),
                                         reason=(STOP_FACT.get(d.name, h.get("reason")) if h.get("kind") == "stopped"
                                                 else h.get("reason")))
                                    for h in tr.get("history", [])],
                           results=results)
    return out


def solves_record(ends):
    return {iid: dict(end=e.get("end"), T=e.get("T"), nodes=e.get("nodes"), iterations=e.get("iterations"),
                      T_over_bound=e.get("T_over_bound"), relaunched=e.get("relaunched"))
            for iid, e in sorted(ends.items()) if iid.startswith("S_")}


def backgrounds_record(ends):
    out = {}
    for iid, e in sorted(ends.items()):
        if not iid.startswith(("H_", "W_")):
            continue
        c = e.get("continuation") or {}
        c26 = e.get("c26") or {}
        a, b, cc = c26.get("a") or {}, c26.get("b") or {}, c26.get("c") or {}
        out[iid] = dict(word=e.get("word"), reason=e.get("reason"), source=(e.get("source") or {}),
                        damped_steps=c.get("damped_steps"), exact_steps=c.get("exact_steps"),
                        end_test=c.get("end_test"), E_end=c.get("E_end"), E_continued=c.get("E_continued"),
                        dE_rel=c.get("dE_rel"), max_move_over_b0=c.get("max_move_over_b0"),
                        profile_sha256=c.get("profile_sha256"), rho_09=e.get("rho_0.9"),
                        c26=dict(met=c26.get("met"),
                                 a=dict(met=a.get("met"), rel=a.get("rel"), fail_rel=a.get("fail_rel"),
                                        fail_input_fails=a.get("fail_input_fails")),
                                 b=dict(met=b.get("met"), differences=len(b.get("differences") or []),
                                        step_t=b.get("step_t"), half_decrement=b.get("half_decrement"),
                                        fail_input_fails=b.get("fail_input_fails"), reason=b.get("reason")),
                                 c=dict(met=cc.get("met"), ratio=cc.get("ratio"), fail_ratio=cc.get("fail_ratio"),
                                        fail_input_fails=cc.get("fail_input_fails"))),
                        c24_fail_nodal_pin_n1=e.get("c24_fail_nodal_pin_n1"), relaunched=e.get("relaunched"),
                        identity=e.get("identity"))
    return out


def _rle(c):
    """counts at the 25 rungs as [value, repeat] pairs (expanded by unrle)"""
    out = []
    for x in c:
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return out


def unrle(r):
    return [v for v, n in r for _ in range(n)]


def units_record(words, ends):
    """per unit: both words, their reasons, the bracket, the counts at every rung on every grid, the zero-coupling
    words beside, printed_only (every field read from the words file; the counts from the end files)"""
    out = {}
    for lab, key, rd, ed, Kv, dl in HS.KEYS:
        ku = {}
        for bid in HS.BLOCK_IDS:
            u = words["units"][key][bid]
            cs = {}
            flags = {}
            for g in HS.GRID_ORDER:
                b = (ends.get(f"H_{key}_g{g}") or {}).get("blocks", {}).get(bid)
                if b:
                    cs[g] = _rle(b["counts"])
                    fl = [HS.LADDER[i] for i, f in enumerate(b["singular"]) if f]
                    if fl:
                        flags[g] = fl
            z = None if Kv == 0.0 else words["units"][HS.ZERO_KEYS[dl]][bid]
            ku[bid] = dict(word_record=u.get("word_record", u["word"]), reason_record=u.get("reason"),
                           word_sread=u.get("word_sread"), reason_sread=u.get("reason_sread"),
                           bracket_sread=None, printed_only=u.get("printed_only"),
                           consistency_check=u.get("consistency_check"),
                           zero_coupling_word_record=None if z is None else z.get("word_record", z["word"]),
                           zero_coupling_word_sread=None if z is None else z.get("word_sread"),
                           counts=cs, missing_rungs=flags or None)
        out[key] = ku
    return out


def _sread_unit_params(sr_units, key, bid):
    u = sr_units[key][bid]
    return dict(word=u["word"], bracket=u.get("bracket"), c=u.get("c"), c0=u.get("c0"), rung=u.get("rung"),
                reason=u.get("reason"))


F_E_SHORT = {"u (gap, radial)": "u", "v (twist)": "v", "s (trace)": "s", "slots (e0, e3)": "slots", "m03": "m03",
             "pair-director (a13, a23)": "a2", "pair-time (a01, a02)": "a3"}


def _nn(d):
    return {k: v for k, v in d.items() if v is not None}


def _content(c):
    """a vector's content (29), the entry groups by short names (legend in the summary); rounded at the end"""
    if not c:
        return None
    return dict(f_core=c.get("f_core"), mean_radius=c.get("mean_radius"),
                f_E={F_E_SHORT.get(k, k): v for k, v in (c.get("f_E") or {}).items()})


def _walls_read(ends, key):
    """the walls 8 to 471 of a key's wall readout (the wall 2 is printed only, section VI.3), from the end files"""
    ws = {8}
    for iid in ends:
        m = re.match(r"W_(.+)_R(\d+)_g", iid)
        if m and m.group(1) == key and int(m.group(2)) != 2:
            ws.add(int(m.group(2)))
    return sorted(ws)


def readouts_record(words, ends=None):
    """readouts 1 to 4 in both reads, distilled: band counts per grid; the numbered values with e and their contents on
    C, the number of values below the band per grid, the notes above it; the wall words with the printed values; the
    first value above the band's upper edge beside the slope. The record's wall word of a unit whose walls are not
    read is written as section VI.3 states it ("no label (walls not read: ...)"), the run's own string kept beside it
    in word_as_run; readout 4's field 'smallest' of the words file is written first_above_band_edge"""
    ends = ends or {}
    out = {}
    for t in ("", "_sread"):
        r1, r2, r3, r4 = (words.get(f"readout{n}{t}") or {} for n in (1, 2, 3, 4))
        d1, d2, d3, d4 = {}, {}, {}, {}
        for key, ku in r1.items():
            d1[key] = {bid: (dict(readout=v["readout"]) if "readout" in v else
                             {g: x.get("band") for g, x in v.items()})
                       for bid, v in ku.items()}
        for key, ku in r2.items():
            dk = {}
            for bid, v in ku.items():
                if v.get("readout"):
                    dk[bid] = dict(readout=v["readout"])
                    continue
                cont = {}
                vc = (v.get("values") or {}).get("C") or {}
                for side in ("below", "above"):
                    cont[side] = [_nn(dict(k=x.get("k"), note=x.get("note"), content=_content(x.get("content"))))
                                  for x in (vc.get(side) or [])]
                vals = v.get("values") or {}
                nb = {g: len(x.get("below") or []) for g, x in vals.items()}
                an = {g: (x.get("above") or [{}])[0].get("note") for g, x in vals.items()}
                an = {g: n for g, n in an.items() if n}
                num = lambda lst: [_nn(dict(k=x.get("k"), mu=x.get("mu"), e=x.get("e"), numbered=x.get("numbered"),  # noqa: E731
                                            B=x.get("B"), Cp=x.get("Cp"), reason=x.get("reason")))
                                   for x in (lst or [])] or None
                dk[bid] = _nn(dict(numbered_below=num(v.get("numbered_below")),
                                   numbered_above=num(v.get("numbered_above")),
                                   note=v.get("note"), on_C=cont, n_below_per_grid=nb,
                                   first_above_notes=an or None))
            d2[key] = dk
        for key, ku in r3.items():
            dk = {}
            for bid, v in ku.items():
                w = v.get("word")
                if t == "" and isinstance(w, str) and w.startswith("not read (") and w.endswith(")"):
                    walls = ", ".join(str(x) for x in _walls_read(ends, key))
                    dk[bid] = dict(v, word=f"no label (walls not read: {walls})", reason=w[len("not read ("):-1],
                                   word_as_run=w)
                else:
                    dk[bid] = v
            d3[key] = dk
        for key, v in r4.items():
            v = dict(v)
            if "smallest" in v:
                v["first_above_band_edge"] = v.pop("smallest")
            d4[key] = v
        out["record" if t == "" else "sread"] = dict(readout1=d1, readout2=d2, readout3=d3, readout4=d4)
    return out


def _round_summary(out):
    """the summary's precision: 10 digits; S-READ's readout-2 values 7 digits; the contents of the vectors 4 digits"""
    out = _ri(out)
    for t in ("record", "sread"):
        for key, ku in out["readouts"][t]["readout2"].items():
            for bid, v in ku.items():
                for side, lst in (v.get("on_C") or {}).items():
                    for x in lst:
                        if x.get("content"):
                            x["content"] = _ri(x["content"], 4)
    out["readouts"]["sread"]["readout2"] = _ri(out["readouts"]["sread"]["readout2"], 7)
    return out


def own_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def distill(run_dir, rounded=True):
    """the summary JSON of the Hessian read: every word, number and sentence read from the words file, the end files
    and the control results; nothing decided here. rounded=False keeps every number as the files hold it (the tables
    of the findings are formatted once, from these)"""
    run_dir = Path(run_dir)
    rec = load(run_dir)
    words = rec["words"]
    ends = rec["ends"]
    contradictions = []
    units = units_record(words, ends)
    for key, ku in units.items():
        for bid, u in ku.items():
            w = words["units"][key][bid]
            if w.get("word_sread") == "NEGATIVE":
                sg = {g: [(HS.LADDER[i] in ((u.get("missing_rungs") or {}).get(g) or [])) for i in range(len(HS.LADDER))]
                      for g in u["counts"]}
                r = _bracket_from_counts({g: unrle(c) for g, c in u["counts"].items()}, sg)
                u["bracket_sread"] = r
                if r is None or r.get("word") != "NEGATIVE":
                    contradictions.append(dict(key=key, block=bid, words_file=w.get("word_sread"), counts_give=r))
    first_end = min((e.get("ended_epoch") for e in ends.values() if e.get("ended_epoch")), default=None)
    launch = None
    rs = run_dir / "run_scripts.json"
    if rs.exists():
        launch = _read(rs).get("verified_epoch")
    summ = dict(
        what="M5.70, the Hessian read IH2 (amendment 2): the record and the supplementary read (S-READ) side by side",
        record_is="the plan's controls: every unit reads NOT READ (C-21 not met in its value-accuracy part)",
        report_script_sha256=own_sha256(),
        sread_is=words.get("sread_clause"), sread_readout2=words.get("sread_clause_readout2"),
        words_identity=words.get("identity"), words_script_sha256=words.get("script_sha256"),
        frozen_sets=frozen_sets(run_dir), launch_utc=_iso(launch), first_end_utc=_iso(first_end),
        templates=dict(bodies=HS.BODIES, limits=HS.LIMITS, half_note=HS.HALF_NOTE, rest_note=HS.REST_NOTE,
                       how="sentence = body(word, parameters); rest note for the number-0 rest unit; the limits; the "
                           "half-integer note; S-READ sentences open with sread_is"),
        controls=controls_record(run_dir), c24=words.get("c24"), solves=solves_record(ends),
        backgrounds=backgrounds_record(ends), units=units, readouts=readouts_record(words, ends),
        blocks=[dict(id=b[0], entries=[HS.ENT_NAMES[e] for e in b[1]], number=b[2], complex=b[3]) for b in HS.BLOCKS],
        ladder=HS.LADDER, grids={g: dict(radii=v[0], inner_cut=v[1]) for g, v in HS.GRIDS5.items()},
        keys=[dict(label=k[0], key=k[1], reading=k[2], eps_div=k[3], K=k[4], delta=k[5]) for k in HS.KEYS],
        contradictions=contradictions, reasons=None,
        legend=dict(f_E={v: k for k, v in F_E_SHORT.items()},
                    counts="N_g(sigma) in real directions at the 25 rungs of 'ladder' (19 negative, 6 positive), "
                           "written as [value, repeat] pairs",
                    readout1="the band count (28) per grid; the free nodes per grid are the radii of the grid less "
                             "the wall, the axis node counted where it has free combinations",
                    readout2="numbered_below/above: k, mu (= mu_C), e, numbered, the B and C' values; on_C: the "
                             "contents (29) of the vectors on grid C; n_below_per_grid: the values below the band "
                             "found per grid; first_above_notes: a note on the first value above the band",
                    readout3_record="word: section VI.3's wording for walls not read; reason: why; word_as_run: the "
                                    "string the run's files carry for the same withholding",
                    readout4="first_above_band_edge: the first value above the band's upper edge (1e-6) on C per "
                             "key, [number, value] (the words file's field 'smallest'); per_unit_on_C: the same per "
                             "unit; slope: a constant of the plan's text (question 4 of section XII), not a number "
                             "of the run",
                    record_readouts_1_2_4="a unit that reads NOT READ gives 'not read' in readouts 1, 2 and 4 of the "
                                          "record (a stricter reading than the plan's, which gives no rule there); "
                                          "its counts at every rung on every grid are in units[key][block].counts"))
    # the long reasons once, referenced by number (R1, R2, ...); a readout of the record that is the unit's reason
    # written out ("not read (...)") is referenced the same way
    reasons = {}

    def ref(text):
        if not isinstance(text, str):
            return text
        for prefix in ("not read (", ""):
            if text.startswith(prefix) and len(text) > 60:
                body = text[len(prefix):-1] if prefix else text
                if prefix and not text.endswith(")"):
                    continue
                if body not in reasons:
                    reasons[body] = f"R{len(reasons) + 1}"
                return f"{prefix}{{{reasons[body]}}}{')' if prefix else ''}"
        return text

    def walk(o):
        if isinstance(o, dict):
            return {k: (walk(v) if k not in ("bodies", "limits", "half_note", "rest_note", "how") else v)
                    for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v) for v in o]
        return ref(o) if isinstance(o, str) else o
    summ["units"] = walk(summ["units"])
    summ["readouts"] = walk(summ["readouts"])
    summ["reasons"] = {v: k for k, v in reasons.items()}
    summ["legend"]["reasons"] = "'{Rn}' in a word's reason or a readout stands for reasons[Rn], written once"
    out = HS.LT.jsonable(summ)
    return _round_summary(out) if rounded else out


def _bracket_from_counts(cs, sg):
    """the bracket of (27) beside S-READ's NEGATIVE: the frozen rule function (m5_70_hessian.rule27) on the end
    files' counts and flags, for the print only; a result that differs from the words file is listed as a
    contradiction, never used as a word"""
    if not cs or len(cs) < 5:
        return None
    return HS.rule27(cs, sg)


# ============================================================================= the printed tables (for the findings)
def _f(x, nd=3):
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if x == 0:
        return "0"
    return f"{x:.{nd}g}" if 1e-3 <= abs(x) < 1e4 else f"{x:.{nd}e}"


def _md(head, rows):
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for r in rows:
        out.append("| " + " | ".join(_cell(_f(c)) for c in r) + " |")
    return "\n".join(out)


def _short(word):
    if word is None:
        return ""
    w = str(word)
    if w.startswith("NO VALUE BELOW"):
        return "below " + w.split()[-1]
    return w


def _num_label(bid):
    n = HS.number_str(bid)
    return {"n0v": "0 (twist)", "n0r": "0 (rest)"}.get(bid, n)


# ---- pieces of the findings read from the summary (nothing decided here)
def _lowest_below(RS, key, bid):
    nb = ((RS["readout2"].get(key) or {}).get(bid) or {}).get("numbered_below") or []
    return nb[0].get("mu") if nb else None


def _rung_of(word):
    """the rung printed in a NO VALUE BELOW word of the words file (the words file's own text)"""
    try:
        return float(str(word).split()[-1])
    except (ValueError, IndexError):
        return None


def standin_rungs(plan_path=None):
    """the stand-in's NO VALUE BELOW rungs per number at zero coupling, read from the plan's table (P3)"""
    plan_path = Path(plan_path) if plan_path else HERE.parent / "tasks" / "m5_70_amendment_2.md"
    if not plan_path.exists():
        return {}
    txt = plan_path.read_text()
    m = re.search(r"the words are NO VALUE BELOW (.*?), the same at both", txt)
    if not m:
        return {}
    out = {}
    for val, spec in re.findall(r"([−-][0-9.e−-]+) \((?:number )?([^)]*)\)", m.group(1)):
        v = float(val.replace("−", "-"))
        spec = spec.strip()
        if " to " in spec:
            a, b = (int(x) for x in spec.split(" to "))
            ns = range(a, b + 1)
        else:
            ns = [int(x) for x in spec.split(",")]
        for n in ns:
            out[n] = v
    return out


def _n_at(counts_rle, sigma):
    return unrle(counts_rle)[HS.LADDER.index(sigma)]


def draft_tables(summ):
    """every table of the findings, printed from the summary (unrounded: each cell formatted once, from the file's
    value); nothing decided here"""
    T = {}
    U = summ["units"]
    keys = summ["keys"]
    lab = {k["key"]: k["label"] for k in keys}
    kk = {k["label"]: k for k in keys}
    LO, HI = -1e-6, 1e-6
    # the tally of both reads
    tally = {"record": {}, "sread": {}}
    for key, ku in U.items():
        for bid, u in ku.items():
            for t in ("record", "sread"):
                w = u[f"word_{t}"]
                if t == "sread" and u.get("printed_only"):
                    w = f"{w} (printed only: zero coupling, half-integer)"
                tally[t][w] = tally[t].get(w, 0) + 1
    T["tally_record"] = _md(["Word (Record)", "Units"], [[w, n] for w, n in sorted(tally["record"].items())])
    T["tally_sread"] = _md(["Word (S-READ, Supplementary Read)", "Units"],
                           [[w, n] for w, n in sorted(tally["sread"].items(), key=lambda x: -x[1])])
    # the grid of words
    head = ["Number", "Record (Every Key)"] + [lab[k["key"]] for k in keys]
    rows = []
    for bid in HS.BLOCK_IDS:
        rec_words = {U[k["key"]][bid]["word_record"] for k in keys}
        row = [_num_label(bid), " ".join(sorted(rec_words))]
        for k in keys:
            u = U[k["key"]][bid]
            w = _short(u["word_sread"])
            row.append(f"({w}, printed only)" if u.get("printed_only") else w)
        rows.append(row)
    T["word_grid"] = _md(head, rows)
    # NEGATIVE brackets with N(-1e-6) on the five grids
    rows, nlow = [], {}
    for k in keys:
        for bid in HS.BLOCK_IDS:
            u = U[k["key"]][bid]
            b = u.get("bracket_sread")
            if u["word_sread"] == "NEGATIVE" and b:
                nl = [_n_at(u["counts"][g], LO) for g in HS.GRID_ORDER if g in u["counts"]]
                nlow[(k["key"], bid)] = nl
                rows.append([lab[k["key"]], _num_label(bid), f"({_f(b['lo'], 2)}, {_f(b['hi'], 2)})", b["c"], b["c0"],
                             ", ".join(str(x) for x in nl), "printed only" if u.get("printed_only") else ""])
    T["negative_brackets"] = _md(["Key", "Number", "Bracket", "c", "c0", "N(-1e-6) (A, B, C, B', C')", "Note"], rows)
    dist = {}
    for nl in nlow.values():
        dist[nl[2]] = dist.get(nl[2], 0) + 1
    same = sum(1 for nl in nlow.values() if len(set(nl)) == 1)
    T["n_lower"] = _md(["N(-1e-6) On C", "NEGATIVE Units (Printed Included)"], sorted(dist.items()))
    T["n_lower_text"] = (f"N(-1e-6) is the same on the five grids in {same} of the {len(nlow)} units; the bracket's "
                         f"c is 4 in every one of them")
    # the lowest and the second-lowest vector of the NEGATIVE units, contents on C
    RS = summ["readouts"]["sread"]
    pairs = {}
    for (key, bid) in nlow:
        oc = ((RS["readout2"][key][bid].get("on_C") or {}).get("below") or [])
        doms = []
        for x in oc[:2]:
            fe = (x.get("content") or {}).get("f_E") or {}
            doms.append(max(fe.items(), key=lambda kv: kv[1]) if fe else ("", None))
        if len(doms) == 2:
            pk = (doms[0][0], doms[1][0])
            e = pairs.setdefault(pk, [0, 1.0, 1.0])
            e[0] += 1
            e[1] = min(e[1], doms[0][1])
            e[2] = min(e[2], doms[1][1])
    T["neg_vectors"] = _md(["Lowest Vector: Group", "Second: Group", "Units", "Lowest: Smallest Fraction",
                            "Second: Smallest Fraction"],
                           [[a, b, v[0], _f(v[1], 4), _f(v[2], 4)] for (a, b), v in sorted(pairs.items())])
    # the controls
    C = summ["controls"]
    rows = []
    for cid in ("C-21", "C-22", "C-22-disk", "C-23", "C-25", "S-25d", "C-27", "C-28"):
        c = C.get(cid) or {}
        tries = ", ".join(f"{h['label']} ({h['kind']}, freeze {h.get('frozen')})" for h in c.get("history", [])
                          if h.get("kind") in ("try", "rerun"))
        last = list((c.get("results") or {}).values())[-1] if c.get("results") else {}
        if cid == "C-25":
            rows.append([cid, tries, last.get("met"), "per part (the table of parts)", "per part", "per part", ""])
            continue
        note = "stopped after its first try: a decision of the maintainers" if c.get("stopped") else ""
        rows.append([cid, tries, last.get("met"), last.get("fail_input"), last.get("fail_input_fails"),
                     last.get("fail_input_as_plan_says"), note])
    T["controls"] = _md(["Control", "Tries", "Met (Last)", "Failing Input", "It Fails", "As The Plan Says",
                         "Note"], rows)
    B = summ["backgrounds"]
    rows = []
    for k, v in (summ.get("c24") or {}).items():
        npin = v.get("fail_input_nodal_pin") or {}
        ax = [str(((B.get(f"H_{k}_g{g}") or {}).get("c24_fail_nodal_pin_n1") or {}).get("axis_combinations"))
              for g in ("A", "B", "C")]
        run_c = npin.get("counts_below_minus_0p03") or {}
        pt = npin.get("plan_time") or {}
        rows.append([k, v.get("met"), ", ".join(str(run_c.get(g)) for g in ("A", "B", "C")),
                     ", ".join(str(pt.get(g)) for g in ("A", "B", "C")), ", ".join(ax),
                     ", ".join((v.get("fail_input_one_rung") or {}).get("negative_at") or []), v.get("fail_input_fails")])
    T["c24"] = _md(["Zero-Coupling Key", "C-24 Met", "Nodal Pin, Number 1: Counts Below -0.03 (A, B, C), Run",
                    "Plan Time (P3j)", "Axis Combinations In The Run's Block (A, B, C)", "One-Rung Rule: NEGATIVE At",
                    "Failing Inputs Fail"], rows)

    def first(cid, need):
        for v in ((C.get(cid) or {}).get("results") or {}).values():
            if need in v:
                return v
        return None
    c21 = first("C-21", "operators")
    if c21 is None:
        return T
    rows, above = [], []
    bar = c21.get("bar_rel") or 5e-10
    for op in c21["operators"]:
        lw = op["lowest"]
        ww = op["word"]
        wtxt = (f"NEGATIVE ({_f(ww.get('lo'), 2)}, {_f(ww.get('hi'), 2)})" if ww["word"] == "NEGATIVE" else
                f"NO VALUE BELOW {_f(ww.get('rung'), 2)}" if ww["word"] == "NO VALUE BELOW" else ww["word"])
        rows.append([op["name"], wtxt, op["word_ok"], op["jacobi_equals_unscaled"]]
                    + [_f((lw.get(g) or {}).get("rel"), 2) for g in HS.GRID_ORDER])
        for g in HS.GRID_ORDER:
            x = lw.get(g) or {}
            if isinstance(x.get("rel"), float) and x["rel"] > bar:
                above.append([op["name"], g.replace("p", "'"), _f(x["float64"], 10), _f(x["digits40"], 10),
                              _f(abs(x["float64"] - x["digits40"]), 2), _f(x["rel"], 3)])
    T["c21"] = _md(["Operator", "Word", "Word As P1", "Scalings Equal", "A", "B", "C", "B'", "C'"], rows)
    T["c21_count"] = str(len(c21["operators"]))
    T["c21_above"] = _md(["Operator", "Grid", "float64", "40 Digits", "Absolute Difference", "Relative"], above)
    T["c21_fail"] = json.dumps(c21.get("fail_reads"))
    T["c21_floor"] = _f((c21.get("fail_reads") or {}).get("floor"), 3)
    c22 = first("C-22", "reads")
    c22d = first("C-22-disk", "reads")
    if c22 is None or c22d is None:
        return T
    dmap = {r["name"]: r for r in c22d["reads"]}
    rows = []
    for r in c22["reads"]:
        d = dmap.get(r["name"], {})
        rows.append([r["name"], _f(r["known"], 6), d.get("disk_value", "")[:22], _f(r["mu"]["B"], 8),
                     _f(r["mu"]["C"], 8), _f(r["mu"]["Cp"], 8), _f(r["e"], 3), r["numbered"], r["known_inside"],
                     d.get("disk_inside")])
    T["c22"] = _md(["Operator", "Plane (Plan's)", "Disk, 40 Digits (First 20)", "mu B", "mu C", "mu C'", "e",
                    "Numbered", "Inside (C-22)", "Inside (C-22-disk)"], rows)
    s25 = first("S-25d", "reads")
    if s25 is None:
        return T
    per, move = {}, {}
    for r in s25["reads"]:
        key = (r["delta"], r["eps"])
        if "b" in r:
            per.setdefault(key, []).append(r)
        else:
            move[key] = r.get("print_reference_move_1e8_to_1e12_over_size")
    rows = []
    for key, rs in per.items():
        fin = [x["fail_rel_dev"] for x in rs if isinstance(x["fail_rel_dev"], (int, float))]
        rows.append([_f(key[0]), f"delta / {round(key[0] / key[1])}", _f(max(x["rel_dev"] for x in rs), 2),
                     all(x["ok"] for x in rs), f"{_f(min(fin), 2)} to {_f(max(fin), 2)}" if fin else "",
                     sum(1 for x in rs if not isinstance(x["fail_rel_dev"], (int, float))), _f(move.get(key), 2)])
    T["s25d"] = _md(["delta", "eps", "Largest Difference / Reference", "Met", "Failing Input (Finite)",
                     "Not Finite (Of 11)", "Reference Moves 1e-8 To 1e-12 (Print)"], rows)
    T["s25d_max"] = _f(max(x["rel_dev"] for rs in per.values() for x in rs), 2)
    # C-25 (d) at its one pair, S-25d's print at the pairs the units use
    p2 = C["C-25"]["results"]["try2"]["parts"]
    dd = p2["d"]
    used = sorted({(k["delta"], k["eps_div"]) for k in keys if k.get("eps_div")}, key=lambda x: (-x[0], x[1]))
    rows = []
    for dl, ed in used + [(0.003, 30)]:
        mv = next((v for (a, b), v in move.items() if abs(a - dl) < 1e-12 and round(a / b) == ed), None)
        rows.append([_f(dl), f"delta / {ed}", "yes" if (dl, ed) in used else "no", _f(mv, 2),
                     "yes" if (mv is not None and mv > 1e-6) else "no"])
    T["c25d_pairs"] = _md(["delta", "eps", "Used By The Units", "Move Of The Exact Hessian, 1e-8 To 1e-12 / Size",
                           "Above (d)'s Bar 1e-6"], rows)
    T["c25d_value"] = _f(dd.get("worst_move_over_size"), 2)
    rows = []
    for lab_t, r in C["C-25"]["results"].items():
        for p, v in r["parts"].items():
            rows.append([lab_t, p, v.get("met"), v.get("fail_input_fails"), v.get("fail_input_as_plan_says")])
    T["c25_parts"] = _md(["Try", "Part", "Met", "Failing Input Fails", "As The Plan Says"], rows)
    f1 = {x["number"]: x for x in C["C-25"]["results"]["try1"]["parts"]["f"]["reads"]}
    f2 = {x["number"]: x for x in p2["f"]["reads"]}
    rows = []
    for nu in sorted(f1, key=lambda z: (f1[z]["kind"], z)):
        a, b = f1[nu], f2.get(nu, {})
        rows.append([("nu " if a["kind"] == "h" else "n ") + _f(nu), _f(a["steps_agree"], 2), _f(a["rel_dev"], 2),
                     a["ok"], _f(b.get("steps_agree"), 2), _f(b.get("rel_dev"), 2), b.get("ok"),
                     _f(b.get("fail_rel_dev"), 3)])
    T["c25f"] = _md(["Number", "Try 1: Steps Agree", "Try 1: IH2", "Try 1 Met", "Try 2: Steps Agree", "Try 2: IH2",
                     "Try 2 Met", "Failing Input (Try 2)"], rows)
    T["c25f_background"] = str(p2["f"].get("background"))
    T["c25e"] = (f"the steps agree to {_f(p2['e'].get('steps_agree'), 2)} and IH2 to "
                 f"{_f(p2['e'].get('ih2_vs_differences'), 2)}; at the first node, the failing input, "
                 f"{_f(p2['e'].get('fail_steps_agree'), 2)} and {_f(p2['e'].get('fail_ih2'), 2)}")
    T["c25a"] = _md(["delta", "Grid", "Met", "Entries Outside", "Exact Zero Diagonals", "Failing Input: Outside"],
                    [[r["delta"], r["grid"], r["met"], r["entries_outside"], r["exact_zero_diagonals"],
                      r["fail_entries_outside"]] for r in p2["a"]["reads"]])
    T["c25b"] = _md(["Number", "Difference / Largest", "Without Co-Rotation", "Met"],
                    [[r["number"], _f(r["rel_diff"], 2), _f(r["fail_rel_diff"], 3), r["met"]] for r in p2["b"]["reads"]])
    c27 = first("C-27", "reads")
    if c27:
        fl = [r["grid"].replace("p", "'") for r in c27["reads"] if r["background"] != "closed form" and not r["equal"]]
        nf = [r["grid"].replace("p", "'") for r in c27["reads"] if r["background"] != "closed form" and r["equal"]]
        T["c27"] = (f"its failing input ({c27.get('fail_input')}) fails on {len(fl)} of the five grids "
                    f"({', '.join(fl)}) and not on {', '.join(nf)}")
    # backgrounds
    rows = []
    for iid, b in B.items():
        rows.append([iid.replace("_g", " ").replace("H_", "").replace("W_", "wall "), b["source"].get("kind"),
                     b.get("word") or "read", b.get("damped_steps"), b.get("exact_steps"), _f(b.get("dE_rel"), 2),
                     _f(b.get("max_move_over_b0"), 2), _f(b["c26"]["a"]["rel"], 2), b["c26"]["b"]["differences"],
                     _f(b["c26"]["c"]["ratio"], 2), b["c26"]["met"]])
    T["backgrounds"] = _md(["Background", "Source", "Word", "Damped", "Exact", "Energy Change (Relative)",
                            "Largest Move / b0", "C-26 (a)", "C-26 (b) Differences", "C-26 (c)", "C-26 Met"], rows)
    vals = lambda f: [f(b) for b in B.values() if f(b) is not None]  # noqa: E731
    a_rel = vals(lambda b: b["c26"]["a"]["rel"])
    T["background_ranges"] = (
        f"damped steps {min(vals(lambda b: b.get('damped_steps')))} to {max(vals(lambda b: b.get('damped_steps')))}, "
        f"exact steps {min(vals(lambda b: b.get('exact_steps')))} to {max(vals(lambda b: b.get('exact_steps')))}, "
        f"the relative energy change of the continuation from {_f(min(vals(lambda b: b.get('dE_rel'))), 3)} to "
        f"{_f(max(vals(lambda b: b.get('dE_rel'))), 3)}, the largest move of a profile entry from "
        f"{_f(min(vals(lambda b: b.get('max_move_over_b0'))), 3)} to {_f(max(vals(lambda b: b.get('max_move_over_b0'))), 3)}"
        f" of $`b_0`$; C-26 met on {sum(1 for b in B.values() if b['c26']['met'])} of {len(B)}: (a) the field "
        f"`c26.a.rel` from {_f(min(a_rel), 3)} to {_f(max(a_rel), 3)}, (b) "
        f"{sum(vals(lambda b: b['c26']['b']['differences']))} differing counts, (c) the field `c26.c.ratio` at most "
        f"{_f(max(vals(lambda b: b['c26']['c']['ratio'])), 3)}")
    nf = [(iid, b) for iid, b in B.items() if b["c26"]["b"].get("fail_input_fails") is False]
    T["c26b_fail"] = "; ".join(f"`{iid}` (source {b['source'].get('kind')}, {b.get('damped_steps')} damped and "
                               f"{b.get('exact_steps')} exact steps)" for iid, b in nf) or "none"
    T["c26b_fail_n"] = str(len(nf))
    S = summ["solves"]
    T["solves"] = _md(["Solve", "End", "T", "T / Bound", "Nodes", "Iterations"],
                      [[i[2:], s["end"], _f(s["T"], 8), _f(s["T_over_bound"], 7), s["nodes"], s["iterations"]]
                       for i, s in S.items()])
    T["solves_n"] = str(len(S))
    # readouts (S-READ): the keys shown, the summary holds all
    show = [k["key"] for k in keys[:6]]
    T["shown_keys"] = ", ".join(lab[k] for k in show)
    T["wall_keys"] = ", ".join(lab[k] for k in summ["readouts"]["sread"]["readout3"])
    rows = []
    for bid in HS.BLOCK_IDS:
        row = [_num_label(bid)]
        for key in show:
            v = RS["readout1"][key][bid]
            row.append(", ".join(_f(v.get(g)) for g in HS.GRID_ORDER) if "readout" not in v else v["readout"])
        rows.append(row)
    T["readout1"] = _md(["Number"] + [f"{lab[k]} (A, B, C, B', C')" for k in show], rows)
    rows = []
    for key in show:
        for bid in HS.BLOCK_IDS:
            v = RS["readout2"][key][bid]
            oc = v.get("on_C") or {}
            got = False
            for side, lst, cl in (("below", v.get("numbered_below") or [], oc.get("below") or []),
                                  ("above", v.get("numbered_above") or [], oc.get("above") or [])):
                if lst:
                    x = lst[0]
                    cont = (cl[0].get("content") if cl else None) or {}
                    fe = cont.get("f_E") or {}
                    dom = max(fe.items(), key=lambda kv: kv[1]) if fe else ("", None)
                    rows.append([lab[key], _num_label(bid), side, _f(x.get("mu"), 6), _f(x.get("e"), 2),
                                 x.get("numbered"), _f(cont.get("f_core"), 3), _f(cont.get("mean_radius"), 3),
                                 f"{dom[0]} {_f(dom[1], 3)}".strip()])
                    got = True
            notes = v.get("first_above_notes") or {}
            if not got and notes:
                rows.append([lab[key], _num_label(bid), "above",
                             f"{sorted(set(notes.values()))[0]} (grids {', '.join(g.replace('p', chr(39)) for g in notes)})",
                             "", "", "", "", ""])
    T["readout2"] = _md(["Key", "Number", "Side", "mu (C)", "e", "Numbered", "f_core", "Mean Radius",
                         "Largest Entry Group"], rows)
    rest_out = sum(1 for key in U for v in [RS["readout2"][key]["n0r"]]
                   if (v.get("first_above_notes") or {}) and len(v["first_above_notes"]) == len(HS.GRID_ORDER))
    T["rest_outside"] = (f"the number-0 rest block's first value above the band reads \"outside the ladder\" on every "
                         f"grid at {rest_out} of the {len(U)} keys")
    rows = []
    for bid in HS.BLOCK_IDS:
        rows.append([_num_label(bid)] + [_short(RS["readout3"][k][bid]["word"]) for k in show[:4]])
    T["readout3"] = _md(["Number"] + [lab[k] for k in show[:4]], rows)
    R3 = summ["readouts"]["record"]["readout3"]
    rw = {}
    for key, ku in R3.items():
        for bid, v in ku.items():
            rw[(v.get("word"), v.get("word_as_run"))] = rw.get((v.get("word"), v.get("word_as_run")), 0) + 1
    T["readout3_record"] = _md(["Wall Word (Record, Section VI.3's Wording)", "The Run's Files Carry", "Units"],
                               [[re.sub(r"\{(R\d+)\}", r"reasons.\1", str(a)),
                                 re.sub(r"\{(R\d+)\}", r"reasons.\1", b or ""), n] for (a, b), n in rw.items()])
    rows = []
    for k in keys:
        r4 = RS["readout4"].get(k["key"])
        if r4:
            sm = r4.get("first_above_band_edge")
            rows.append([k["label"], _f(k["K"]), _f(k["delta"]), f"delta / {k['eps_div']}",
                         _num_label(sm[0]) if isinstance(sm, list) else sm,
                         _f(sm[1], 7) if isinstance(sm, list) else "", "-0.074 (plan's text)"])
    T["readout4"] = _md(["Key", "Coupling", "delta", "eps", "Number",
                         "First Value Above The Band's Upper Edge (1e-6), Metric G_n",
                         "Slope (Question 4 Of Section XII)"], rows)
    T["readout4_missing"] = ", ".join(k["label"] for k in keys if not RS["readout4"].get(k["key"])) or "none"
    # the band: values inside (-1e-6, 1e-6) per unit and grid; the first value above the band at A2 integer numbers
    inb = [_n_at(u["counts"][g], HI) - _n_at(u["counts"][g], LO) for ku in U.values() for bid, u in ku.items()
           if not bid.startswith("h") for g in u["counts"]]
    inh = [_n_at(u["counts"][g], HI) - _n_at(u["counts"][g], LO) for ku in U.values() for bid, u in ku.items()
           if bid.startswith("h") for g in u["counts"]]
    ints = ["n0v"] + [f"n{i}" for i in range(1, 13)]
    fa = [v for k in keys if k["K"] for bid, v in (RS["readout4"][k["key"]].get("per_unit_on_C") or {}).items()
          if bid in ints and isinstance(v, float)]
    T["band"] = (f"at the integer numbers between {min(inb)} and {max(inb)} real directions per unit and grid lie "
                 f"inside the band $`(-10^{{-6}}, 10^{{-6}})`$, at the half-integer numbers between {min(inh)} and "
                 f"{max(inh)}")
    T["first_above_range"] = f"{_f(min(fa), 5)} to {_f(max(fa), 5)}"
    # the lowest value at half-integer numbers, every key, and the trend in eps and delta
    hb = [b for b in HS.BLOCK_IDS if b.startswith("h")]
    T["lowest_half"] = _md(["Key"] + [HS.number_str(b) for b in hb],
                           [[k["label"]] + [_f(_lowest_below(RS, k["key"], b), 4) for b in hb] for k in keys])
    pairs_eps = [("H-1", "H-5"), ("H-2", "H-6"), ("H-3", "H-7"), ("H-4", "H-8")]
    series = [("H-1", "H-3", "H-9"), ("H-2", "H-4", "H-10")]
    rows, txt = [], []
    for bid in ("h3", "h7", "h17", "h23"):
        lv = {L: _lowest_below(RS, kk[L]["key"], bid) for L in kk}
        row = [HS.number_str(bid)]
        row += [f"{_f(lv[a], 4)} / {_f(lv[b], 4)}" for a, b in pairs_eps]
        row += [", ".join(_f(lv[x], 4) for x in sr) for sr in series]
        rows.append(row)
        ne = sum(1 for a, b in pairs_eps if lv[b] < lv[a])
        mono = [all(lv[sr[i + 1]] < lv[sr[i]] for i in range(2)) for sr in series]
        txt.append(f"at nu = {HS.number_str(bid)}: eps = delta / 30 below delta / 10 at {ne} of 4 pairs; "
                   f"more negative as delta falls at coupling 0.0126: {'yes' if mono[0] else 'no'}, at 0.051: "
                   f"{'yes' if mono[1] else 'no'}")
    T["trend"] = _md(["nu", "H-1 / H-5", "H-2 / H-6", "H-3 / H-7", "H-4 / H-8",
                      "K 0.0126: delta 0.03, 0.01, 0.003", "K 0.051: delta 0.03, 0.01, 0.003"], rows)
    T["trend_text"] = "; ".join(txt)
    rows = []
    for k in keys:
        row = [k["label"]]
        for bid in ["n0v", "n1", "n2", "n6", "n12"]:
            v = RS["readout2"][k["key"]][bid]
            nb = (v.get("numbered_below") or [])
            na = (v.get("numbered_above") or [])
            row.append(_f(nb[0].get("mu"), 4) if nb and nb[0].get("mu") is not None else
                       ("above: " + _f(na[0]["mu"], 5) if na else ""))
        rows.append(row)
    T["lowest_int"] = _md(["Key", "0 (twist)", "1", "2", "6", "12"], rows)
    rows = []
    for k in keys:
        if k["K"]:
            continue
        v = RS["readout2"][k["key"]]["n6"]
        nb = v.get("n_below_per_grid") or {}
        miss = [x.get("reason") for x in (v.get("numbered_below") or []) if x.get("reason")]
        rows.append([k["label"]] + [nb.get(g) for g in HS.GRID_ORDER] + ["; ".join(miss)])
    T["zero_n6"] = _md(["Key (Zero Coupling, Number 6)", "Below The Band: A", "B", "C", "B'", "C'", "Flag"], rows)
    rows = []
    for k in keys:
        for bid in ("h3", "h23"):
            oc = (RS["readout2"][k["key"]][bid].get("on_C") or {}).get("below") or []
            if oc:
                c1 = oc[0].get("content") or {}
                c2 = (oc[1].get("content") if len(oc) > 1 else None) or {}
                g = lambda c: ", ".join(f"{a} {_f(b, 3)}" for a, b in sorted((c.get("f_E") or {}).items(),  # noqa: E731
                                                                              key=lambda kv: -kv[1])[:2])
                rows.append([k["label"], HS.number_str(bid), _f(c1.get("f_core"), 3), _f(c1.get("mean_radius"), 3),
                             g(c1), _f(c2.get("f_core"), 3), _f(c2.get("mean_radius"), 3), g(c2)])
    T["half_content"] = _md(["Key", "nu", "Lowest: f_core", "Lowest: Mean Radius", "Lowest: Groups",
                             "Second: f_core", "Second: Mean Radius", "Second: Groups"], rows)
    T["rho09"] = _md(["Background (C, Wall 8)", "rho_0.9"], [[i[2:], _f(b.get("rho_09"), 4)] for i, b in B.items()
                                                             if i.startswith("H_") and i.endswith("_gC")])
    # XH1: the rungs read at zero coupling against the stand-in's (the plan's P3)
    st = standin_rungs()
    rows = []
    for n in range(0, 13):
        bid = "n0v" if n == 0 else f"n{n}"
        rr = sorted({_rung_of(U[k["key"]][bid]["word_sread"]) for k in keys if not k["K"]} - {None})
        sv = st.get(n)
        if not rr or sv is None:
            rows.append([n, ", ".join(_f(x) for x in rr), _f(sv), "", ""])
            continue
        d = [abs(HS.LADDER.index(x) - HS.LADDER.index(sv)) for x in rr]
        rows.append([n, ", ".join(_f(x) for x in rr), _f(sv), max(d), "yes" if max(d) <= 1 else "no"])
    T["xh1"] = _md(["Number", "Rung Read (Zero Coupling, Every delta)", "Stand-In's Rung (P3)",
                    "Rungs Apart", "Within One Rung"], rows)
    T["xh1_count"] = f"{sum(1 for r in rows if r[4] == 'yes')} of {len(rows)}"
    return T


def tables_file(summ, path):
    T = draft_tables(summ)
    Path(path).write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in T.items()) + "\n")
    return T


# ============================================================================= the figures of the findings
OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]


def figures(summ, run_dir, outdir):
    """the four figures m5_70_h_words, _counts, _lowest, _backgrounds (the fifth, the radial weight of the lowest
    vectors, needs vectors the end files do not keep: not drawn)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    run_dir = Path(run_dir)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    U = summ["units"]
    keys = summ["keys"]
    made = []
    # 1. the grid of words
    cats = ["NOT READ", "NO VALUE BELOW -1e-06", "NO VALUE BELOW -3e-06", "NO VALUE BELOW -0.0003",
            "NO VALUE BELOW -0.001", "NO VALUE BELOW -0.003", "NEGATIVE", "printed only"]
    cols = ["#BBBBBB", "#56B4E9", "#0072B2", "#009E73", "#F0E442", "#E69F00", "#D55E00", "#CC79A7"]
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))
    for ax, t, title in ((axes[0], "record", "the record"), (axes[1], "sread", "supplementary read (S-READ)")):
        M = np.zeros((len(keys), len(HS.BLOCK_IDS)))
        for i, k in enumerate(keys):
            for j, bid in enumerate(HS.BLOCK_IDS):
                u = U[k["key"]][bid]
                w = u[f"word_{t}"]
                if t == "sread" and u.get("printed_only"):
                    w = "printed only"
                M[i, j] = cats.index(w) if w in cats else 0
        ax.imshow(M, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cats) - 0.5, aspect="auto")
        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels([f"{k['label']} ({'K ' + str(k['K']) if k['K'] else 'zero coupling'}, d {k['delta']}"
                            + (f", eps d/{k['eps_div']}" if k['eps_div'] else "") + ")" for k in keys], fontsize=7)
        ax.set_xticks(range(len(HS.BLOCK_IDS)))
        ax.set_xticklabels([_num_label(b).replace(" (twist)", "v").replace(" (rest)", "r") for b in HS.BLOCK_IDS],
                           fontsize=7, rotation=90)
        ax.set_xlabel("co-rotating number (0v: number 0, twist block; 0r: number 0, rest)")
        ax.set_title(title, fontsize=10)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(cols, cats)], loc="lower center", ncol=4, fontsize=8)
    fig.subplots_adjust(bottom=0.27, left=0.17, right=0.99, wspace=0.55)
    f = outdir / "m5_70_h_words.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    made.append(f.name)
    # 2. the counts against the rung for four units of H-2
    key = "E-A2-e10-K0.051-d0.03"
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, bid in zip(axes, ("n0v", "n1", "h1", "h3")):
        for g, c in zip(HS.GRID_ORDER, OKABE[1:]):
            cs = U[key][bid]["counts"].get(g)
            if cs:
                ax.step(HS.LADDER, unrle(cs), where="mid", color=c, label=g)
        ax.set_xscale("symlog", linthresh=1e-6)
        ax.set_yscale("symlog", linthresh=1)
        tk = [-1e3, -1.0, -1e-3, -1e-6, 1e-6, 1e-3, 1e-1]
        ax.set_xticks(tk)
        ax.set_xticklabels(["-1e3", "-1", "-1e-3", "-1e-6", "1e-6", "1e-3", "0.1"], fontsize=7)
        ax.set_xlabel("rung sigma (dimensionless, units kappa = H = 1)")
        ax.set_ylabel("count N(sigma), real directions")
        ax.set_title(f"H-2, number {_num_label(bid)}", fontsize=9)
    axes[0].legend(fontsize=8, title="grid")
    fig.tight_layout()
    f = outdir / "m5_70_h_counts.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    made.append(f.name)
    # 3. the lowest value on C at half-integer numbers, every key (S-READ values; zero coupling printed only)
    RS = summ["readouts"]["sread"]["readout2"]
    hb = [b for b in HS.BLOCK_IDS if b.startswith("h")]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    styles = ["-", "--", ":", "-."]
    for i, k in enumerate(keys):
        xs, ys = [], []
        for bid in hb:
            nb = (RS[k["key"]][bid].get("numbered_below") or [])
            if nb:
                xs.append(int(bid[1:]) / 2)
                ys.append(abs(nb[0]["mu"]))
        zero = k["K"] == 0.0
        ax.plot(xs, ys, styles[i % 4], color="#999999" if zero else OKABE[(i % 7) + 1], marker="o" if zero else ".",
                label=f"{k['label']} (" + ("zero coupling, printed only" if zero else
                                           f"K {k['K']}, d {k['delta']}, eps d/{k['eps_div']}") + ")")
    ax.set_yscale("log")
    ax.set_xlabel("half-integer number nu")
    ax.set_ylabel("|lowest value| on grid C (metric G_n, dimensionless)")
    ax.set_title("supplementary read: the lowest value below -1e-6 at half-integer numbers, grid C", fontsize=9)
    ax.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    f = outdir / "m5_70_h_lowest.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    made.append(f.name)
    # 4. the continued backgrounds on C with the stored ends
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    for i, k in enumerate(keys[:6]):
        iid = f"H_{k['key']}_gC"
        b = summ["backgrounds"].get(iid)
        pc = run_dir / "backgrounds" / iid / "profile_continued.npz"
        row = (b or {}).get("source", {}).get("row")
        src = (b or {}).get("source", {}).get("kind")
        ps = None if not row else ((run_dir.parent / "run" / "rows" / row / "profile.npz") if src == "stored"
                                   else (run_dir / "solves" / row / "profile.npz"))
        if not (b and pc.exists() and ps and ps.exists()):
            continue
        with np.load(pc, allow_pickle=False) as z:
            r, Xc = np.array(z["r"]), np.array(z["X"])
        with np.load(ps, allow_pickle=False) as z:
            Xs = np.array(z["X"])
        b0 = k["delta"] / 2
        c = OKABE[i + 1]
        lab_ = f"{k['label']} ({'K ' + str(k['K']) if k['K'] else 'zero coupling'}, d {k['delta']})"
        axes[0].plot(r[1:], Xc[1:, 1] / b0, "-", color=c, label=lab_ + ", continued")
        axes[0].plot(r[1:], Xs[1:, 1] / b0, ":", color="#444444", lw=0.8)
        axes[1].plot(r[1:], (Xc[1:, 0] - b0) / b0, "-", color=c)
        axes[1].plot(r[1:], (Xs[1:, 0] - b0) / b0, ":", color="#444444", lw=0.8)
        dv = np.abs(Xc[1:, :6] - Xs[1:, :6]).max(axis=1) / b0
        axes[2].plot(r[1:], np.maximum(dv, 1e-18), "-", color=c)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("rho (units kappa = H = 1)")
    axes[0].set_ylabel("half-gap b / b0")
    axes[1].set_ylabel("trace offset (s - b0) / b0")
    axes[2].set_ylabel("largest change of an entry / b0 (continued - stored)")
    axes[2].set_yscale("log")
    axes[0].legend(fontsize=6.5)
    axes[0].set_title("grid C, wall 8: continued (solid), stored end (dotted)", fontsize=9)
    fig.tight_layout()
    f = outdir / "m5_70_h_backgrounds.png"
    fig.savefig(f, dpi=110)
    plt.close(fig)
    made.append(f.name)
    return made


def selftest():
    import tempfile
    ok = True

    def chk(name, cond, val=None):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name}: {val}")
    tmp = Path(tempfile.mkdtemp(prefix="m570hr_"))
    keys = {k[1]: {} for k in HS.KEYS}
    keys["E-A2-e10-K0.051-d0.03"] = {"n2": {g: [-0.004] for g in HS.GRID_ORDER}}
    ends = HS.synthetic_ends(keys, bg_words={("E-A2-e30-K0.051-d0.01", "C"): ("NOT CONTINUED", "moved away from "
                                                                                              "the end")})
    for iid, e in ends.items():
        HS.LT.write_json(tmp / "backgrounds" / iid / "end.json", e)
    ctl = {c: dict(met=True) for c in ("C-21", "C-22", "C-23", "C-27", "C-28")}
    ctl["C-25"] = dict(met=True, parts={p: dict(met=True) for p in "abcdef"})
    ctl["S-25d"] = dict(met=True)
    led = {}
    for c, v in ctl.items():
        HS.LT.write_json(tmp / "controls" / c / "result.json", dict(v, identity="toy", via=HS.VIA_CONTROL))
        led[f"controls/{c}/result.json"] = HS.sha256_file(tmp / "controls" / c / "result.json")
    HS.LT.write_json(tmp / "ledger.json", led)
    w0 = HS.words_both(HS.load_ends(tmp), HS.load_controls(tmp, identity="toy"))
    w0["identity"] = "toy"
    HS.LT.write_json(tmp / "words" / "words.json", w0)
    rec = load(tmp)
    s = summary(rec)
    u = {(x["key"], x["block"]): x for x in s["units"]}
    chk("the report reads the words file's NEGATIVE", u[("E-A2-e10-K0.051-d0.03", "n2")]["word"] == "NEGATIVE",
        u[("E-A2-e10-K0.051-d0.03", "n2")]["word"])
    chk("the report reads NOT READ from a background's word", u[("E-A2-e30-K0.051-d0.01", "n1")]["word"] == "NOT READ")
    chk("the report decides no word (a words file absent: no word printed)",
        all(x["word"] == "(no words file)" for x in unit_rows(dict(words=None, ends={}, controls={}))))
    t = tables_md(s)
    chk("tables written, record and S-READ side by side", t.count("\n") > 300 and "| H-2 | 2 | NEGATIVE | NOT READ |" in t
        and "supplementary read, not the record" in t, None)
    made = plots(rec, tmp / "plots")
    chk("plots written per key", len(made) == len(HS.KEYS), len(made))
    js = json.dumps(HS.LT.jsonable(s))
    chk("the summary is JSON", len(js) > 1000)
    d = distill(tmp)
    u = d["units"]["E-A2-e10-K0.051-d0.03"]["n2"]
    chk("distill: both words of a unit, read from the words file", u["word_record"] == "NEGATIVE"
        and u["word_sread"] == "NOT READ" and unrle(u["counts"]["C"]) == HS.counts_from_values([-0.004]),
        (u["word_record"], u["word_sread"]))
    chk("distill: no contradiction between the words file and the counts", d["contradictions"] == [], None)
    T = draft_tables(d)
    chk("draft tables: the tallies of both reads and the grid of words", "tally_sread" in T and "word_grid" in T
        and "| 2 | NEGATIVE NOT READ" not in T["word_grid"], None)
    toy = dict(readout3={"K": {"n1": dict(word="not read (why)", printed={})}}, readout4={"K": dict(smallest=["n1", 2e-6])})
    rr = readouts_record(toy, {"W_K_R2_gB": {}, "W_K_R32_gC": {}, "W_K_R471_gB": {}})
    w3 = rr["record"]["readout3"]["K"]["n1"]
    chk("the record's wall word in the plan's wording, the run's string kept", w3["word"] ==
        "no label (walls not read: 8, 32, 471)" and w3["word_as_run"] == "not read (why)" and w3["reason"] == "why", w3)
    chk("readout 4's field named for what it holds", rr["record"]["readout4"]["K"].get("first_above_band_edge") ==
        ["n1", 2e-6] and "smallest" not in rr["record"]["readout4"]["K"], rr["record"]["readout4"]["K"])
    chk("the reasons of the frozen sets and stopped controls written as facts", set(FREEZE_REASON) == {1, 2}
        and set(STOP_FACT) == {"C-21", "C-22"}, None)
    st = standin_rungs()
    chk("the stand-in's rungs read from the plan's table", (not st) or (st.get(0) == -1e-6 and st.get(4) == -1e-3
                                                                       and st.get(12) == -1e-2 and len(st) == 13), st)
    made2 = figures(d, tmp, tmp / "plots2")
    chk("figures written", "m5_70_h_words.png" in made2 and "m5_70_h_counts.png" in made2, made2)
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--summary")
    ap.add_argument("--tables")
    ap.add_argument("--plots")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.summary:
        summ = distill(a.run)
        js = json.dumps(summ, separators=(",", ":"))
        Path(a.summary).write_text(js + "\n")
        print(f"summary: {Path(a.summary).stat().st_size} bytes; report script sha256 {summ['report_script_sha256']}")
    if a.tables or a.plots:
        full = distill(a.run, rounded=False)
        if a.tables:
            T = tables_file(full, a.tables)
            print(f"tables: {len(T)} sections")
        if a.plots:
            print(figures(full, a.run, a.plots))


if __name__ == "__main__":
    main()
