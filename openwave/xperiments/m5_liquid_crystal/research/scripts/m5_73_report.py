"""M5.73, the report: a pure reader of the run's result files and of its words file (written by m5_73_checks.py,
whose frozen copy ran the checks). It decides no word and changes none: it copies the words, the numbers and the
prints into the tracked summary, draws the figure of B (iii), and prints the tables of the findings page.

The equations are those of m5_73_checks.py ((E1) to (E6), (K1), (K2)); the quantities read here:
    R(a_j) = (dE(a_j) + dE(-a_j)) / (mu a_j^2 ||v||_G^2), j = 0 to 10, a_j ||Z(rho*)||_inf / b(rho*) = 10^(-2 - j/2)
    best adjacent pair = min_j max(|R_j - 1|, |R_j+1 - 1|)
    plateau width (decades) = (n - 1) / 2, n the longest run of consecutive amplitudes with |R - 1| <= 1e-4

MODES (the run folder defaults to ../checkpoints/m5_73/run, relative to this script)
    python3 -I -B m5_73_report.py --summary ../data/m5_73_summary.json
    python3 -I -B m5_73_report.py --figure ../plots/m5_73_energy_ratio.png
    python3 -I -B m5_73_report.py --tables OUT.md
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KDEF = HERE.parent / "checkpoints" / "m5_73" / "run"
BAR = 1e-4
LABELS = {"E-A2-e10-K0.0126-d0.03": "H-1", "E-A2-e10-K0.051-d0.03": "H-2", "E-A2-e10-K0.0126-d0.01": "H-3",
          "E-A2-e10-K0.051-d0.01": "H-4", "EC-d0.03": "H0-1", "EC-d0.01": "H0-2", "E-A2-e30-K0.0126-d0.03": "H-5",
          "E-A2-e30-K0.051-d0.03": "H-6", "E-A2-e30-K0.0126-d0.01": "H-7", "E-A2-e30-K0.051-d0.01": "H-8",
          "E-A2-e10-K0.0126-d0.003": "H-9", "E-A2-e10-K0.051-d0.003": "H-10", "EC-d0.003": "H0-3"}
ORDER = list(LABELS)
COUPLED = [k for k in ORDER if not k.startswith("EC")]
NO_TRACK = ("wall_s", "started_epoch", "ended_epoch", "epoch", "cost", "traceback", "seconds", "per_sample")

# the plan-time numbers of the controls, as the plan's section 8 and section 3 print them (strings, copied)
PLAN_TIME = {
    "C-1": "zeros by two derivations within 5e-51; F-A1: count 1 where 0; F-A2: counts 0 and 0",
    "C-2": "tridiagonal against scalar_blocks within 5e-12; spread 6e-5 to 7.7e-4 of the value, the exact value "
           "inside; l^2 -> (l + 1/2)^2: 7 to 71 percent off; co-rotation dropped: lowest value moved 7 to 71 percent, "
           "node blocks by 0.16 to 1.45 of their largest entry; axis held at 1/2: 7.6 percent",
    "C-3": "(a) within 4e-8 at 1e-3 and 1e-4, failing input R = 3.85 and 0.89; (b) 5e-15 at most, failing input 2.0; "
           "(c) correct block MET on the toy (P5); failing input on the toy a plateau at 0.6944; (d) at most 750 "
           "units at the absolute amplitudes, 36379 where the change is large, at most 197 on the ladder, w = 1 "
           "outside by 2053 units at the least; (e) best adjacent pairs within 2.5e-6, 1.2e-6, 1.6e-6, 2.5e-7, "
           "plateaus 1.5, 2.5, 1.5, 3.0 decades; reversed targets 0.077 to 6.2 away from 1",
    "C-4": "the four synthetic contents within 1e-12; the sign on the pair-to-director group reverses the three "
           "half-integer cases",
    "C-5": "axis_basis: two columns at 1/2, none at 3/2 to 23/2; with the co-rotation dropped, no column at 1/2",
    "C-6": "one byte changed in a file of a copied toy folder: the listings differ",
}


def rj(p):
    return json.loads(Path(p).read_text())


def sig(x, n=10):
    if isinstance(x, float):
        if not math.isfinite(x) or x == 0.0:
            return x
        return float(f"{x:.{n}g}")
    if isinstance(x, dict):
        return {k: sig(v, n) for k, v in x.items() if k not in NO_TRACK}
    if isinstance(x, list):
        return [sig(v, n) for v in x]
    return x


def best_pair(R):
    return min(max(abs(R[i] - 1), abs(R[i + 1] - 1)) for i in range(len(R) - 1))


def plateau(R):
    run = best = 0
    for x in R:
        run = run + 1 if abs(x - 1) <= BAR else 0
        best = max(best, run)
    return max(best - 1, 0) / 2.0


def frac(nu):
    return f"{int(round(2 * nu))}/2"


class Run:
    def __init__(self, k):
        self.K = Path(k)
        self.items = self.K / "items"
        self.words = rj(self.K / "words" / "words.json")
        self.W = self.words["words"]
        self.state = rj(self.K / "state.json")

    def ctl(self, cid):
        tries = sorted(self.items.joinpath(cid).glob("try_*/result.json"),
                       key=lambda p: int(p.parent.name.split("_")[1]))
        return [rj(t) for t in tries]

    def pool(self):
        out = []
        for key in ORDER:
            for g in ("C", "B", "Cp"):
                out.append(rj(self.items / f"Biii_{key}_g{g}" / "result.json"))
        return out

    def vectors(self):
        rows = []
        for it in self.pool():
            for v in it["vectors"]:
                R = v.get("R") or []
                c = v.get("content_stored") or v.get("content_recomputed") or {}
                rows.append(dict(key=it["key"], label=it["label"], grid=it["grid"], coupled=it["coupled"],
                                 number=v["number"], nu=v["nu"], k=v["k"], mu=v["mu"], word=v["word"],
                                 window=v.get("window"),
                                 content_test=("matched the stored content" if it["grid"] == "C" else
                                               "no stored content (recomputed, printed)"),
                                 content_stored=v.get("content_stored"),
                                 content_recomputed=None if it["grid"] == "C" else v.get("content_recomputed"),
                                 e5=v.get("e5_stored") or v.get("e5_recomputed"),
                                 e5_source="stored" if v.get("e5_stored") else "recomputed",
                                 R_minus_1=[x - 1 for x in R], best_adjacent_pair=best_pair(R) if R else None,
                                 plateau_decades=plateau(R) if R else None,
                                 ladder=v.get("ladder"),
                                 rayleigh_minus_value_rel=v.get("rayleigh_rel"),
                                 coupling_entry=(it["units"].get(v["number"]) or {}).get("coupling"),
                                 single_valued=v.get("single_valued"), mean_radius=c.get("mean_radius"),
                                 f_core=c.get("f_core")))
        return rows

    # ------------------------------------------------------------------ the summary
    def summary(self):
        fr = self.state["freezes"][-1]
        S = dict(task="M5.73", reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 frozen=dict(identity=fr["identity"], scripts=fr["hashes"]))
        C = {}
        for cid in ("C-1", "C-2", "C-3", "C-4", "C-5"):
            tr = self.ctl(cid)
            last = tr[-1]
            C[cid] = dict(tries=len(tr), met=last.get("met"), identity=last.get("identity"), plan_time=PLAN_TIME[cid],
                          result=sig(self._ctl_compact(cid, last["result"])))
        l1 = rj(self.items / "C-6" / "listing_1.json")
        l2 = rj(self.items / "C-6" / "listing_2.json")
        C["C-6"] = dict(met=self.W["controls"]["C-6"]["met"], plan_time=PLAN_TIME["C-6"], root=l1.get("root"),
                        listing_1=dict(files=l1["files"], digest=l1["digest"], cache=l1["cache"],
                                       failing_input=l1["failing_input"]),
                        listing_2=dict(files=l2["files"], digest=l2["digest"], cache=l2["cache"],
                                       identical=l2["identical"], differences=l2["differences"]))
        S["controls"] = C
        A = rj(self.items / "A" / "result.json")["result"]
        S["check_A"] = sig(A)
        Bi = rj(self.items / "Bi" / "result.json")["result"]
        S["check_B_i"] = sig(Bi)
        S["check_B_i_failing_inputs"] = sig(rj(self.items / "C-2" / "try_1" / "result.json")["result"]["bi_fails"])
        vec = self.vectors()
        for v in vec:
            v["R_minus_1"] = sig(v["R_minus_1"], 6)
        S["check_B_iii"] = dict(amplitudes="a_j = 10^(-2 - j/2) ladder.b / ladder.z_inf, j = 0 to 10 (ladder.node the "
                                           "node of the vector's largest entry); on C the recomputed content matched "
                                           "the stored content (the test of section 3) and is not repeated",
                                vectors=sig(vec, 9), items=[sig(dict(key=it["key"], label=it["label"], grid=it["grid"],
                                                                    background=it["background"], sha_ok=it["sha_ok"],
                                                                    units=it["units"], absent=it["absent"],
                                                                    n_vectors=len(it["vectors"])))
                                                            for it in self.pool()],
                                failing_input=sig(C["C-3"]["result"]["c"]))
        nr = rj(self.items / "norm" / "result.json")["result"]
        S["norm_print"] = dict(rows=[dict(label=r["label"], block=r["block"], side=r["side"], k=r["k"],
                                          value=sig(r["value"]),
                                          K2=sig(r["e5"]["K2"], 8) if r["e5"] else None,
                                          K1=sig(r["e5"]["K1"], 8) if r["e5"] else None,
                                          label_K2=r["e5"]["label"] if r["e5"] else None, note=r.get("note"))
                                     for r in nr["rows"]],
                               unbisected=nr["unbisected"], per_key=sig(nr["per_key"]), n_ratios=nr["n_ratios"],
                               note="a print with no word; its outcome was held by the stored contents before the run")
        W = self.W
        S["words"] = sig(dict(A=W["A"], B=W["B"], B_i=W["B_i"], negative_values=W["negative_values"],
                              controls=W["controls"], code_faults=W["code_faults"],
                              B_zero_coupling_notes=W["B_zero_coupling_notes"]))
        S["section5"] = sig(W["section5"])
        S["section7"] = sig(W["section7"])
        return S

    def _ctl_compact(self, cid, r):
        if cid == "C-2":
            f = r["bi_fails"]
            lr = [abs(v["corot_lowest_rel"]) for v in f.values() if v["corot_lowest_rel"] is not None]
            nd = [v["corot_node_dev"] for v in f.values()]
            ah = {k: v["axis_held_lowest_rel"] for k, v in f.items() if "axis_held_lowest_rel" in v}
            return dict(reference=r["reference"], reference_ok=r["reference_ok"],
                        reference_fail_fails=r["reference_fail_fails"], corot_fails_b_i_1=r["corot_fails_b_i_1"],
                        corot_fails_b_i_2=r["corot_fails_b_i_2"], axis_held_fails_b_i_1=r["axis_held_fails_b_i_1"],
                        corot_lowest_moved=[min(lr), max(lr)], corot_free_node_dev=[min(nd), max(nd)],
                        axis_held_lowest_rel=ah, met=r["met"])
        if cid == "C-3":
            out = dict(parts=r["parts"], met=r["met"])
            out["a"] = [dict(grid=x["grid"], nu=x["nu"], mu=x["mu"], R_minus_1=[y - 1 for y in x["R"]], word=x["word"],
                             fail_R_minus_1=[y - 1 for y in x["fail_R"]], fail_word=x["fail_word"])
                        for x in r["a"]["rows"]]
            out["b"] = r["b"]
            c = r["c"]
            out["c"] = dict(background=c.get("background"), met=c["met"], fail_fails=c["fail_fails"],
                            vectors=[dict(k=v["k"], value=v["value"], word=v["word"],
                                          R_minus_1=[y - 1 for y in v["R"]], ladder=v.get("ladder"))
                                     for v in c["vectors"]],
                            fail_input_correct_block_toy=dict(mu=c["fail_input_correct_block_toy"]["mu"],
                                                              word=c["fail_input_correct_block_toy"]["word"],
                                                              R_minus_1=[y - 1 for y in
                                                                         c["fail_input_correct_block_toy"]["R"]]))
            out["d"] = dict(rows=r["d"]["rows"], met=r["d"]["met"], fail_fails=r["d"]["fail_fails"],
                            worst_err_units=r["d"]["worst_err_units"], points=r["d"]["points"])
            out["e"] = [dict(grid=x["grid"], nu=x["nu"], quotient=x["quotient"], R_minus_1=[y - 1 for y in x["R"]],
                             word=x["word"], fail_R_minus_1=[y - 1 for y in x["fail_R"]], fail_word=x["fail_word"])
                        for x in r["e"]["rows"]]
            return out
        return r

    # ------------------------------------------------------------------ the tables of the findings page
    def tables(self):
        L = []
        P = L.append
        S = self.summary()
        vec = S["check_B_iii"]["vectors"]
        P("## controls")
        P("| Control | Tries | Met | Read |")
        P("| --- | --- | --- | --- |")
        c = S["controls"]
        r1 = c["C-1"]["result"]
        P(f"| C-1 | {c['C-1']['tries']} | {c['C-1']['met']} | zeros: largest difference "
          f"{max(v['diff'] for v in r1['zeros'].values()):.1e}; F-A1 fails A1 on every grid "
          f"{r1['F_A1_fails_every_grid']}; F-A2 {r1['F_A2_fails_every_grid']} |")
        r2 = c["C-2"]["result"]
        P(f"| C-2 | {c['C-2']['tries']} | {c['C-2']['met']} | tridiagonal vs scalar_blocks at most "
          f"{max(max(x['rel_vs_scalar_blocks'].values()) for x in r2['reference']):.1e}; e/value "
          f"{min(x['e_rel'] for x in r2['reference']):.1e} to {max(x['e_rel'] for x in r2['reference']):.1e}; "
          f"failing l: {min(abs(x['fail_rel']) for x in r2['reference']):.3f} to "
          f"{max(abs(x['fail_rel']) for x in r2['reference']):.3f}; co-rotation dropped: lowest moved "
          f"{r2['corot_lowest_moved'][0]:.3f} to {r2['corot_lowest_moved'][1]:.3f}, free node blocks "
          f"{r2['corot_free_node_dev'][0]:.2e} to {r2['corot_free_node_dev'][1]:.2e}; axis held "
          f"{min(r2['axis_held_lowest_rel'].values()):.4f} to {max(r2['axis_held_lowest_rel'].values()):.4f} |")
        r3 = c["C-3"]["result"]
        P(f"| C-3 | {c['C-3']['tries']} | {c['C-3']['met']} | parts {r3['parts']} |")
        for x in r3["a"]:
            P(f"| C-3 (a) {x['grid']} {frac(x['nu'])} | | | {x['word']}, best pair "
              f"{best_pair([1 + y for y in x['R_minus_1']]):.1e}; no lab rotation: {x['fail_word']}, "
              f"R at 1e-3 of b {1 + x['fail_R_minus_1'][2]:.3f} |")
        P(f"| C-3 (b) | | | {r3['b']['half']}; integer 2.0: {r3['b']['fail_integer']} |")
        for v in r3["c"]["vectors"]:
            P(f"| C-3 (c) value {v['k']} | | | {v['value']:.7g}: {v['word']}, R at the top five rungs "
              f"{[round(1 + y, 4) for y in v['R_minus_1'][:5]]} |")
        P(f"| C-3 (c) toy | | | correct block {r3['c']['fail_input_correct_block_toy']['mu']:.6f}: "
          f"{r3['c']['fail_input_correct_block_toy']['word']} |")
        d = r3["d"]
        ab = [x for x in d["rows"] if x["kind"] == "absolute"]
        ld = [x for x in d["rows"] if x["kind"] == "ladder"]
        P(f"| C-3 (d) | | | {d['points']} points within the bound: {d['met']}; worst {d['worst_err_units']:.0f} units; "
          f"absolute at most {max(x['err_units'] for x in ab):.0f}, ladder at most {max(x['err_units'] for x in ld):.0f}; "
          f"w = 1 outside at every absolute point with b <= 10 eps: {d['fail_fails']}, least "
          f"{min(x['fail_units'] for x in ab if x['b_le_10eps']):.0f} units |")
        for x in r3["e"]:
            P(f"| C-3 (e) {x['grid']} {frac(x['nu'])} | | | {x['word']}, best pair "
              f"{best_pair([1 + y for y in x['R_minus_1']]):.1e}, plateau {plateau([1 + y for y in x['R_minus_1']])} "
              f"decades; reversed targets {x['fail_word']}, best pair "
              f"{best_pair([1 + y for y in x['fail_R_minus_1']]):.3f} |")
        P(f"| C-4 | {c['C-4']['tries']} | {c['C-4']['met']} | "
          + "; ".join(f"{x['case']}: {x['K2']:.3g} (fail {x['fail_K2']:.3g})" for x in c['C-4']['result']['cases'])
          + " |")
        r5 = c["C-5"]["result"]
        P(f"| C-5 | {c['C-5']['tries']} | {c['C-5']['met']} | coefficients {r5['coefficients']}; entry map equal "
          f"{r5['entry_map_equal']}; axis columns at 1/2: {r5['axis_columns_half']} of the form (1, i) "
          f"{r5['axis_shape_1_i']}; at 3/2 to 23/2: {sorted(set(r5['axis_columns_3_2_to_23_2'].values()))}; "
          f"no co-rotation: {r5['fail_axis_columns_no_corotation']} |")
        c6 = c["C-6"]
        P(f"| C-6 | | {c6['met']} | {c6['listing_1']['files']} files, digests equal "
          f"{c6['listing_1']['digest'] == c6['listing_2']['digest']}, identical {c6['listing_2']['identical']}, "
          f"caches in the run {c6['listing_1']['cache']['ok']} and {c6['listing_2']['cache']['ok']}; failing input "
          f"{c6['listing_1']['failing_input']['fail_fails']} |")
        P("")
        P("## A")
        A = S["check_A"]
        P("| Order | k | Exact | Author | A | B | C | B' | C' | e / value | A2 inside | 40 digits |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for v in A["values"].values():
            g = v["grids"]
            P(f"| {frac(v['m'])} | {v['k']} | {v['exact']:.9f} | {v['author']} | " + " | ".join(
                f"{g[x]['rel']:.1e}" for x in ("A", "B", "C", "Bp", "Cp")) +
              f" | {v['a2']['e_rel']:.1e} | {v['a2']['inside']} | {v['mp40']['rel']:.1e} |")
        P("")
        P("| Grid | Counts at (1 - 1e-2) mu, (1 + 1e-2) mu for the four values | A1 |")
        P("| --- | --- | --- |")
        for g, x in A["counts"].items():
            P(f"| {g} | " + "; ".join(f"{frac(r['m'])}/{r['k']}: {r['below']['count']}, {r['above']['count']}"
                                       for r in x["rows"]) + f" | {x['a1']} |")
        P(f"\nA1 {A['A1']}, A2 {A['A2']}, word {A['word']}")
        P("")
        P("## B (i)")
        Bi = S["check_B_i"]
        u = list(Bi["units"].values())
        P(f"word {Bi['word']}; units {len(u)}; counts equal at every shift on every unit "
          f"{all(x['b_i_1']['counts_equal'] for x in u)}; shifts per unit {min(x['b_i_1']['n_shifts'] for x in u)} to "
          f"{max(x['b_i_1']['n_shifts'] for x in u)}; singular {any(x['b_i_1']['singular'] for x in u)}")
        P(f"values k = 1 to 5 worst {max(max(y['rel'] for y in x['b_i_1']['values']) for x in u):.1e}; subsets "
          f"1,2,3 all {all(x['b_i_1']['value_subsets']['k_1_2_3'] for x in u)}, 1,3,5 all "
          f"{all(x['b_i_1']['value_subsets']['k_1_3_5'] for x in u)}")
        P(f"free node blocks worst {max(x['b_i_2']['node_dev'] for x in u):.1e}; coupling blocks "
          f"{max(x['b_i_2']['coupling_dev'] for x in u):.1e}; reduced axis at 1/2 "
          f"{max(x['b_i_2']['axis_dev_reduced'] for x in u if x['nu'] == 0.5):.1e}; at 3/2 and above "
          f"{max(x['b_i_2']['axis_dev_reduced'] for x in u if x['nu'] > 0.5):.1e}; wall node (printed) "
          f"{min(x['b_i_2']['wall_dev_unreduced'] for x in u):.1e} to {max(x['b_i_2']['wall_dev_unreduced'] for x in u):.1e}; "
          f"pair-director/pair-time coupling {max(x['b_i_1']['coupling'] for x in u)}")
        P("| Number | Lowest on C | Continuum (nu - 1/2, nu + 1/2) | e / continuum | Inside |")
        P("| --- | --- | --- | --- | --- |")
        for nu, x in Bi["continuum"].items():
            P(f"| {nu} | {x['lowest']['C']:.8g} | " + ", ".join(f"{v:.8g}" for v in x["continuum"].values())
              + f" | {x['e_rel']:.1e} | {x['inside']} |")
        P("")
        P("## B (iii) counts")
        from collections import Counter
        cnt = Counter((("coupled" if v["coupled"] else "zero coupling"), v["grid"], v["word"]) for v in vec)
        P("| Keys | Grid | MET | NOT MET | NO PLATEAU | NOT REPRODUCED | CUT |")
        P("| --- | --- | --- | --- | --- | --- | --- |")
        for grp in ("coupled", "zero coupling"):
            for g in ("C", "B", "Cp"):
                P(f"| {grp} | {g} | " + " | ".join(str(cnt.get((grp, g, w), 0)) for w in
                                                    ("MET", "NOT MET", "NO PLATEAU", "NOT REPRODUCED", "CUT")) + " |")
        P("")
        P("## B (iii) per coupled key at 3/2 and 23/2 on C")
        P("| Key | Number | Value 1 | Word | Best Pair | Plateau | Value 2 | Word | Best Pair | Plateau |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for key in COUPLED:
            for nu in ("3/2", "23/2"):
                vs = sorted([v for v in vec if v["key"] == key and v["grid"] == "C" and v["number"] == nu],
                            key=lambda z: z["k"])[:2]
                P(f"| {LABELS[key]} | {nu} | " + " | ".join(
                    f"{v['mu']:.7g} | {v['word']} | {v['best_adjacent_pair']:.1e} | {v['plateau_decades']}" for v in vs)
                  + " |")
        pl = [v["plateau_decades"] for v in vec]
        P(f"\nplateau widths: {min(pl)} to {max(pl)} decades; best pairs {min(v['best_adjacent_pair'] for v in vec):.1e} "
          f"to {max(v['best_adjacent_pair'] for v in vec):.1e}")
        top = max(z["plateau_decades"] for z in vec)
        ties = [z for z in vec if z["plateau_decades"] == top]
        P(f"widest plateau {top} decades at {len(ties)} vectors: " + "; ".join(
            f"{z['label']} {z['grid']} {z['number']} k={z['k']} {z['mu']:.7g}" for z in ties))
        for tag, v in (("narrowest", min(vec, key=lambda z: z["plateau_decades"])),
                       ("most negative", min(vec, key=lambda z: z["mu"])),
                       ("smallest mean radius", min([z for z in vec if z["mean_radius"]], key=lambda z: z["mean_radius"]))):
            P(f"{tag}: {v['label']} {v['grid']} {v['number']} k={v['k']} value {v['mu']:.7g} word {v['word']} best "
              f"{v['best_adjacent_pair']:.1e} plateau {v['plateau_decades']} mean radius {v['mean_radius']:.3g} "
              f"R-1 {[f'{y:.1e}' for y in v['R_minus_1']]}")
        rq = [abs(v["rayleigh_minus_value_rel"]) for v in vec]
        sv = [v["single_valued"] for v in vec]
        cp = [v["coupling_entry"] for v in vec]
        wd = [v["window"]["diff"] for v in vec]
        P(f"Rayleigh vs value: at most {max(rq):.1e}; single-valued at most {max(sv):.1e}; coupling entry at most "
          f"{max(cp)}; window differences {sorted(set(wd))}")
        P("")
        P("## the norm print per coupled key")
        npk = S["norm_print"]["per_key"]
        rows = S["norm_print"]["rows"]
        P("| Key | Lowest: Number, Value | K2 | Label | POSITIVE Lowest: Number, Value | K2 | Ladder Rungs Of M5.70 Around The Value |")
        P("| --- | --- | --- | --- | --- | --- | --- |")
        for key in COUPLED:
            lab = LABELS[key]
            half = [r for r in rows if r["label"] == lab and r["side"] == "below" and r["block"].startswith("h")
                    and r["block"] != "h1" and r["value"] is not None]
            lo = min(half, key=lambda r: r["value"])
            pk = npk[key]["positive_lowest"]
            P(f"| {lab} | {frac(int(lo['block'][1:]) / 2)}, {lo['value']:.7g} | {lo['K2']:.6f} | {lo['label_K2']} | "
              f"{pk['number']}, {pk['value']:.7g} | {pk['e5']['K2']:.6f} | ({pk['rung_bracket'][0]:g}, "
              f"{pk['rung_bracket'][1]:g}) |")
        k1 = [r["K1"] for r in rows if r["K1"] is not None]
        nov = [(r["label"], r["block"], r["side"], r.get("note")) for r in rows if r["K2"] is None]
        mix = [(r["label"], r["block"], r["side"], r["k"], r["K2"]) for r in rows if r["label_K2"] == "MIXED"]
        P(f"\nno value or content: {len(nov)} rows {sorted(set((x[1], x[2], x[3]) for x in nov))}; MIXED: {mix}")
        P(f"unbisected units by values missing: {dict(Counter(u['values_below'] - u['stored'] for u in S['norm_print']['unbisected']))}")
        P(f"\nratios {S['norm_print']['n_ratios']}; K1 from {min(k1)} to {max(k1)}; units with values not bisected "
          f"{len(S['norm_print']['unbisected'])}; labels under K2 at half-integer numbers below: " + str(dict(Counter(
              (r['k'], r['label_K2']) for r in rows if r['block'].startswith('h') and r['side'] == 'below'
              and r['label_K2']))))
        P("")
        P("## section 7")
        P("| Number | Key | k | Value | -(2 nu - 1)^2 / 8 nu^2 | Difference | K2 | Word | Best Pair |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for nu, x in S["section7"].items():
            for v in x["values"]:
                P(f"| {nu} | {v['label']} | {v['k']} | {v['value']:.7g} | {v['description']:.7g} | "
                  f"{v['value_minus_description']:.2e} | {v['e5_K2']:.3f} | {v['word']} | {best_pair(v['R']):.1e} |")
        P("")
        P("| Number | Lowest of B (i) on C | Continuum, nu - 1/2 and nu + 1/2 |")
        P("| --- | --- | --- |")
        for nu, x in S["section7"].items():
            a = x.get("axis") or {}
            P(f"| {nu} | {a['lowest']['C']:.8g} | " + ", ".join(f"{v:.8g}" for v in a["continuum"].values()) + " |")
        P("")
        P("## words")
        P(json.dumps(S["words"]["negative_values"], indent=1))
        P(json.dumps(dict(A=S["words"]["A"], B=S["words"]["B"], B_i=S["words"]["B_i"]), indent=1))
        P(json.dumps(dict(section5=dict(confirmed=S["section5"]["confirmed"], note=S["section5"]["note"])), indent=1))
        return "\n".join(L)

    # ------------------------------------------------------------------ the figure
    def figure(self, out):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        vec = self.vectors()
        c3 = self.ctl("C-3")[-1]["result"]["c"]
        x = [10.0 ** (-2.0 - j / 2.0) for j in range(11)]
        groups = [("coupled keys, grid C", [v for v in vec if v["coupled"] and v["grid"] == "C"], "#0072B2"),
                  ("zero coupling, grid C", [v for v in vec if not v["coupled"] and v["grid"] == "C"], "#009E73"),
                  ("grids B and C'", [v for v in vec if v["grid"] != "C"], "#CC79A7")]
        fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), sharex=True)
        for ax, (title, vs, col) in zip(axs[:3], groups):
            for v in vs:
                ax.loglog(x, [max(abs(y), 1e-12) for y in v["R_minus_1"]], color=col, lw=0.5, alpha=0.5)
            ax.axhline(BAR, color="black", lw=1.0, ls="--", label="bar 1e-4")
            ax.set_title(f"{title} ({len(vs)} vectors)", fontsize=10)
            ax.set_xlabel(r"$a \, \Vert Z(\rho_*) \Vert_\infty / b(\rho_*)$")
            ax.set_ylim(1e-12, 10)
        axs[0].set_ylabel(r"$|R(a) - 1|$")
        axs[0].legend(loc="upper left", fontsize=8)
        ax = axs[3]
        for v in c3["vectors"]:
            ax.loglog(x, [max(abs(y - 1), 1e-12) for y in v["R"]], color="#D55E00", lw=1.2, marker="o", ms=3,
                      label=f"co-rotation dropped, value {v['k']}")
        ax.axhline(BAR, color="black", lw=1.0, ls="--")
        ax.set_ylim(1e-12, 10)
        ax.set_title("failing input: H-2, 3/2, grid C", fontsize=10)
        ax.set_xlabel(r"$a \, \Vert Z(\rho_*) \Vert_\infty / b(\rho_*)$")
        ax.legend(loc="lower left", fontsize=8)
        fig.tight_layout()
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kdir", default=str(KDEF))
    ap.add_argument("--summary")
    ap.add_argument("--figure")
    ap.add_argument("--tables")
    a = ap.parse_args()
    R = Run(a.kdir)
    if a.summary:
        Path(a.summary).write_text(json.dumps(R.summary(), separators=(",", ":")) + "\n")
    if a.figure:
        R.figure(a.figure)
    if a.tables:
        Path(a.tables).write_text(R.tables() + "\n")


if __name__ == "__main__":
    main()
