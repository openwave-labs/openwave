"""M5.62 part E: the summary, the controls that are read from the rows (C, M, B, D, T), the words of E.9 as they stand,
the score of E.10 and the expectations of E.11, and the plots.

Inputs (local): the control JSONs, the end files and the reads of the rows under checkpoints/m5_62/e/. Output: the
summary data/m5_62_e_summary.json and the plots plots/m5_62_e_*.png.

Usage:  python m5_62_e_report.py            (summary and plots)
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
import m5_62_e_reads as RD  # noqa: E402
import m5_62_e_run as RN  # noqa: E402
import m5_62_e_seeds as SD  # noqa: E402

WORK = RN.WORK
CDIR = WORK / "controls"
DATA = HERE.parent / "data"
PLOTS = HERE.parent / "plots"
CROSS = ("X1", "X2", "X0", "Q1", "Q2", "S1", "S2")


def latest(prefix):
    fs = sorted(CDIR.glob(prefix + "_try*.json"))
    return (json.loads(fs[-1].read_text()), fs[-1].name) if fs else (None, None)


def end(name):
    return RN.read_end(name)


def read(name):
    f = RN.READS_DIR / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def controls_block():
    out = {}
    st, f = latest("selftest")
    out["readers"] = dict(file=f, summary=st["summary"] if st else None, details=reader_details(st) if st else None)
    kf = CDIR / "k_failing_input.json"
    vf = CDIR / "v_failing_input.json"
    out["K_failing_input"] = json.loads(kf.read_text()) if kf.exists() else None
    out["V_failing_input"] = json.loads(vf.read_text()) if vf.exists() else None
    # the defect search of K4 and K5 (outside the plan): the control path on the E1 of record of M5.47, and the prints
    rf = CDIR / "k_e1_of_record.json"
    if rf.exists():
        r = json.loads(rf.read_text())
        out["K_defect_search_E1_of_record"] = dict(K4=r["K4"], K5=r["K5"], of_record=r["of_record"],
                                                   E1={k: {q: v[q] for q in ("drift_over_T0", "return_over_turn", "T0", "U0", "not_positive")} for k, v in r["E1"].items()})
    for d in ("32", "50"):
        f = CDIR / f"k_diag_{d}.json"
        out[f"K_prints_outside_the_plan_{d}"] = json.loads(f.read_text()) if f.exists() else None
    for d in ("32", "50"):
        k, fk = latest(f"k_{d}")
        v, fv = latest(f"v_{d}")
        out[f"K_{d}"] = dict(file=fk, passed=k["passed"] if k else None, all_passed=k["all_passed"] if k else None,
                             K4=k["K4"] if k else None, K5=k["K5"] if k else None,
                             E1={s: {q: k["E1"][s][q] for q in ("drift_over_T0", "return_over_turn", "displacement_at_the_turn", "T0", "U0", "not_positive")}
                                 for s in k["E1"]} if k else None)
        out[f"V_{d}"] = dict(file=fv, passed=v["passed"] if v else None, worst_rel=v["worst_rel"] if v else None,
                             worst_per_direction=v["worst_rel_per_direction"] if v else None, masses=v["masses"] if v else None,
                             read_masses=v["read_masses"] if v else None)
    return out


def reader_details(st):
    """The deciding numbers of the reader controls, compact."""
    d = {}
    d["H1"] = [dict(h=c["h"], cls=c["cls"], around=c["around"]["cls"], beside=c["beside"]["cls"], gap=c["around"]["least_gap"],
                    step=c["around"]["step"]) for c in st["H1"]["cases"]]
    d["H1_failing"] = [dict(h=c["h"], cls=c["cls"], read=c["around_without_sign_choice"]["cls"], step=c["around_without_sign_choice"]["step"])
                       for c in st["H1"]["failing"]]
    d["H2"] = [dict(h=c["h"], axis=c["axis"], lifted=c["lifted"]["cls"], so3=c["so3_reader"]["cls"]) for c in st["H2"]["cases"]]
    d["H3"] = [{k: (v["cls"] if isinstance(v, dict) else v) for k, v in c.items()} for c in st["H3"]["cases"]]
    d["H3_failing"] = {k: (v["cls"] if isinstance(v, dict) else v) for k, v in st["H3"]["failing"].items()}
    d["H4"] = st["H4"]["cases"]
    d["H5"] = [dict(h=c["h"], read=c["read"]["cls"], gap=c["read"]["least_gap"], without_bound=c["without_gap_bound"]["cls"]) for c in st["H5"]["cases"]]
    d["H6"] = [{k: c[k] for k in ("delta", "pair", "h", "orders_max_difference", "jump_pair", "jump_one_line", "A_x0", "A_x4", "B_y0", "B_ym4", "horizontal_z15")}
               for c in st["H6"]["cases"]]
    d["H6_failing"] = st["H6"]["failing"]
    d["H7"] = [dict(h=c["h"], case=c["case"], reads=[q["cls"] for q in c["reads"]], piercings=c.get("piercings"), strands=c.get("strand_classes"))
               for c in st["H7"]["cases"]]
    d["H7_least_gap"] = st["H7"]["least_gap"]
    d["H7_failing"] = st["H7"]["failing"]["read"]["cls"]
    d["H8"] = [dict(delta=c["delta"], h=c["h"], s=c.get("separation"), around_both=(c.get("around_both") or {}).get("cls"),
                    r075=[q["cls"] for q in c.get("circles", []) if q["radius"] == 0.75]) for c in st["H8"]["cases"] if "separation" in c]
    d["H8_single"] = [dict(delta=c["delta"], h=c["h"], clusters=len(c["single_J_line"]["clusters"]), hol=c["single_J_line"]["clusters"][0]["holonomy"])
                      for c in st["H8"]["cases"] if "single_J_line" in c]
    d["H8_failing"] = {k: (v["cls"] if isinstance(v, dict) else v) for k, v in st["H8"]["failing"].items()}
    d["P1"] = {k: {q: v.get(q) for q in ("components", "junction_pairing", "m")} for k, v in st["P1"]["shapes"].items()}
    d["W1"] = {k: dict(word=v["word"], want=v["want"], d_min=v["d_min"], first_draft=v["first_draft_rule"]) for k, v in st["W1"]["sequences"].items()}
    d["W2"] = [dict(h=c["h"], pair=c.get("pair"), d=c.get("d"), largest_error=c.get("largest_error")) for c in st["W2"]["cases"]]
    d["W2_failing"] = st["W2"]["failing"]
    d["S"] = dict(lines=st["S"]["lines"], pulses=st["S"]["pulses"])
    return d


def stepper_met(ctl):
    return all(ctl[f"K_{d}"]["all_passed"] is True and ctl[f"V_{d}"]["passed"] is True for d in ("32", "50"))


def tension_per_length(name, spec):
    """U of the slab |x| <= 6 per unit length: the trapezoid over the planes of the slab (end planes at half weight),
    over 12. The plan's value (U of the slab over 12, every plane at full weight) is `tension`."""
    f = RN.ROWS_DIR / name / "end.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    x, m = np.asarray(z["x"], float), np.asarray(z["m6"], float)
    F = RN.E.Field(len(x), spec["H"], delta=spec["delta"], L1=RN.L1)
    u = np.zeros(m.shape[:3])
    RN.udens(m, F.wts, F.h, F.L1, F.kappa, F.v, F.ck[0], F.ck[1], F.ck[2], RN.Q.IDX, u)
    per = u.sum((1, 2)) * F.h ** 3
    sel = np.abs(x) <= 6.0 + 1e-9
    w = np.ones(int(sel.sum()))
    w[0] = w[-1] = 0.5
    return float((per[sel] * w).sum() / 12.0)


def rows_R():
    out = {}
    for name, spec in RN.ROWS.items():
        if spec["kind"] != "R":
            continue
        e = end(name)
        if e is None:
            out[name] = dict(end="not run")
            continue
        c = e.get("calibration") or {}
        pj = c.get("pieces_j") or {}
        out[name] = dict(end=e["end"], optimizer_message=e.get("message"), iteration=e.get("iteration"), gate=e.get("gate"),
                         tension=e.get("tension"), tension_per_length=tension_per_length(name, spec), r_c=e.get("r_c"),
                         word=c.get("word"), components_in_slab=c.get("components_in_slab"),
                         planes_one_cluster_near_track=sum(1 for q in c.get("planes", []) if q["near_track"] == 1),
                         planes_two_clusters_within_5=sum(1 for q in c.get("planes", []) if q["within5"] == 2), planes=len(c.get("planes", [])),
                         classes_f={k: v["cls"] for k, v in (c.get("classes_f") or {}).items()}, split_products=c.get("split_products"),
                         pieces_j={k: dict(clusters=[dict(centroid=q["centroid"], label_h=q.get("label_h"), holonomy=q["holonomy"]) for q in v.get("clusters", [])],
                                           farther_out=v.get("farther_out"), distances=v.get("distances"),
                                           whole=(v.get("whole") or {}).get("cls")) for k, v in pj.items()})
    return out


def branches(name):
    """A print outside the plan (added at the review of the record): along the rays +y and +z from the axis in the
    plane x = 0 of the end field of a row R, the three eigenvalue branches followed by continuity (node to node, the
    eigenvector of largest absolute overlap with the previous node's), in the order they have at the center, with their
    ranks (0 lowest)."""
    f = RN.ROWS_DIR / name / "end.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    x, m = np.asarray(z["x"], float), np.asarray(z["m6"], float)
    i0 = len(x) // 2
    out = {}
    for ray, sl in (("+y", lambda k: m[i0, i0 + k, i0]), ("+z", lambda k: m[i0, i0, i0 + k])):
        lam0, vec0 = np.linalg.eigh(SD.from6(sl(0)))
        prev = vec0
        rows = []
        for k in range(0, len(x) - i0):
            lam, vec = np.linalg.eigh(SD.from6(sl(k)))
            ov = np.abs(prev.T @ vec)
            perm = [int(np.argmax(ov[b])) for b in range(3)]
            if len(set(perm)) < 3:
                used, perm = set(), []
                for b in np.argsort(-ov.max(1)):
                    c = [q for q in np.argsort(-ov[b]) if q not in used][0]
                    used.add(c)
                    perm.append((b, c))
                perm = [c for b, c in sorted(perm)]
            vals = [float(lam[c]) for c in perm]
            ranks = [int(c) for c in perm]
            prev = vec[:, perm]
            rows.append(dict(r=float(x[i0 + k]), branches=vals, ranks=ranks))
        out[ray] = rows
    return out


def report():
    ctl = controls_block()
    smet = stepper_met(ctl)
    summary = dict(part="E", controls=ctl, stepper_controls_met=smet, rows_R=rows_R())
    summary["branches_R_outside_the_plan"] = {n: branches(n) for n, sp in RN.ROWS.items() if sp["kind"] == "R" and sp["cls"] in "JK"}
    summary["rows_dynamics"] = {}
    for name, spec in RN.ROWS.items():
        if spec["kind"] == "R":
            continue
        e = end(name)
        summary["rows_dynamics"][name] = dict(end=e["end"] if e else ("not run" if not smet else "not run (gated)"),
                                              drift=e.get("drift") if e else None, T0=e.get("T0") if e else None)
    # the words of the crossing rows
    words = {}
    for b in CROSS:
        reasons = []
        if not smet:
            reasons.append("no label: K0 to K5 or V not met (no read from the stepper); the row was not run")
        words[b] = dict(word=None, why=reasons)
    summary["words"] = words
    summary["OW62_E1"] = dict(score="not scored", why="RECONNECT does not stand for S1 or S2 and neither PASS, REBOUND nor HANG stands"
                              if not smet else None)
    # the expectations of E.11
    R = summary["rows_R"]
    j32 = [R[n]["word"] for n in ("R-J32-050", "R-J32-0375") if n in R]
    # one rule for all seven: the letter of each row of E.11 (its statement and its contradiction clause)
    xe = [dict(id="XE1", expectation="R reads SPLIT for J at delta 0.32 on at least one spacing", reads=j32,
               outcome="not met: no label at both spacings; its contradiction clause (INTACT on both) did not occur"),
          dict(id="XE2", expectation="control C met with the speed of P within 0.01 of 1",
               outcome="not scored: no row ran (no speed of P exists for the statement or its contradiction clause)"),
          dict(id="XE3", expectation="X1 and X2 end with a word other than BRIDGE (no label included)",
               outcome="holds by its letter only: no row ran (X1 and X2 read no label)"),
          dict(id="XE4", expectation="no row reads PASS for J / K", outcome="holds by its letter only: no row ran"),
          dict(id="XE5", expectation="OW62-E1 is met",
               outcome="not met; contradicted by its letter (not scored counts as contradicted): no row ran"),
          dict(id="XE6", expectation="every crossing row ends COMPLETE at both spacings",
               outcome="not met by its letter only: no row ran; its contradiction clause (any DRIFT or NON-FINITE) did not occur"),
          dict(id="XE7", expectation="X1 or X2 reads CLASS LOST BEFORE CONTACT",
               outcome="not scored: no row ran (the precondition of its contradiction clause was never read)")]
    summary["expectations"] = xe
    DATA.mkdir(exist_ok=True)
    f = DATA / "m5_62_e_summary.json"
    f.write_text(json.dumps(RD.jsonable(summary), indent=1) + "\n")
    print("summary", f, f.stat().st_size, "bytes")
    plots(summary)
    return summary


# ----------------------------------------------------------------------------- plots

def plots(summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS.mkdir(exist_ok=True)
    # rows R: field cross-sections of the start (the analytic seed) and of the end (the plane x = 0): the least gap
    # and the largest eigenvector's tilt, for the six lines at each spacing
    for hhs in ("050", "0375"):
        fig, axes = plt.subplots(4, 6, figsize=(17, 11.5))
        for col, (d, c) in enumerate([(d, c) for d in ("32", "50") for c in "IJK"]):
            name = f"R-{c}{d}-{hhs}"
            delta = 0.32 if d == "32" else 0.5
            f = RN.ROWS_DIR / name / "end.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=False)
            x = np.asarray(z["x"], float)
            m_end = np.asarray(z["m6"], float)
            m_seed = SD.grid_m6(x, lambda X, Y, Z: SD.calib_line_M(X, Y, Z, delta, c, RN.RS))
            i0 = len(x) // 2
            sel = np.abs(x) <= 6.0 + 1e-9
            ext = [x[sel][0], x[sel][-1], x[sel][0], x[sel][-1]]
            for row, (tag, mm) in enumerate((("seed", m_seed), ("end", m_end))):
                g, lam = RD.gaps_of(mm[i0][np.ix_(sel, sel)])
                ax = axes[2 * row, col]
                im = ax.imshow(g.T, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=max(0.5, float(g.max())))
                ax.contour(x[sel], x[sel], g.T, levels=[RD.gstar(delta)], colors="w", linewidths=1.0)
                ax.set_title(f"{c}, delta {delta}, {tag}: least gap", fontsize=9)
                ax.set_xlabel("y")
                ax.set_ylabel("z")
                plt.colorbar(im, ax=ax, fraction=0.046)
                ax = axes[2 * row + 1, col]
                lamv = np.linalg.eigh(SD.from6(mm[i0][np.ix_(sel, sel)]))[0]
                im = ax.imshow(lamv[..., 1].T, origin="lower", extent=ext, cmap="magma")
                ax.set_title(f"{tag}: middle eigenvalue", fontsize=9)
                ax.set_xlabel("y")
                ax.set_ylabel("z")
                plt.colorbar(im, ax=ax, fraction=0.046)
        e = summary["rows_R"]
        fig.suptitle(f"Rows R at spacing {0.5 if hhs == '050' else 0.375}: the plane x = 0, the seed and the end (white: the core threshold g*); "
                     + ", ".join(f"{n.split('-')[1]}: {e[n]['end']}, {e[n]['word'] or 'no label'}" for n in e if n.endswith(hhs)), fontsize=9)
        fig.tight_layout()
        fig.savefig(PLOTS / f"m5_62_e_rows_R_{hhs}.png", dpi=80)
        plt.close(fig)
    # rows R: the azimuthal mean of the least gap against the radius
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k, d in enumerate(("32", "50")):
        ax = axes[k]
        for c, col in zip("IJK", ("C0", "C1", "C2")):
            for hhs, ls in (("050", "-"), ("0375", "--")):
                e = RN.read_end(f"R-{c}{d}-{hhs}")
                if e is None or e.get("gap_profile") is None:
                    continue
                r = np.arange(0.0, 6.0 + 1e-9, 0.02)[::5][:len(e["gap_profile"])]
                ax.plot(r, e["gap_profile"], ls, color=col, label=f"{c}, h = {0.5 if hhs == '050' else 0.375}")
        delta = 0.32 if d == "32" else 0.5
        ax.axhline(RD.gstar(delta), color="k", lw=0.8)
        ax.set_xlabel("radius from the axis (plane x = 0)")
        ax.set_ylabel("azimuthal mean of the least gap")
        ax.set_title(f"delta {delta}: relaxed lines (g* black)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / "m5_62_e_rows_R_gap_profiles.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    report()
