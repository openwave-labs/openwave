"""M5.63 stage S at delta = 0.4: the readers added to those of stage S, and the controls of S40.5 under --selftest
(plan sections S40.2, S40.3, S40.5, S40.6, S40.8 of m5_63_task_details.md).

The readers of stage S (m5_63_s_reads.py) are used unchanged. In this process only, the module tables of stage S
take the delta = 0.4 entries of S40.8: m5_63_s_reads.COMBOS = ((0.4, 0.3), (0.4, 0.25)), the window of reader (k) at
delta 0.4 (2.5 to 9.0), and the H10 blends at delta 0.4 (K 0.85, I 1.25). No stage S file is edited.

Added here:
  the reads at a segment's stop: reader (k) on the five planes (pieces per plane, their classes, the core cluster's
  centroid); RESTART MOVED: the pieces per plane or their classes differ from those at the stop before, or the core
  cluster's centroid moved by more than 0.5 in any plane;
  the reference twin (S40.2): its end CONVERGED or LOOSE, no flag RESTART MOVED, zero pieces in every one of the five
  planes, e_sym at most 0.0060 (one tenth of the seed's at eps 0.1);
  RES at delta 0.4 (S40.2): read by (l) about the box axis on the reference twin and on the K line, met if r_c >= h on
  both; read only on ends CONVERGED or LOOSE; not read with a K line flagged RESTART MOVED, a cut row, or with the core
  cluster of (k) in the plane x = 0 of the twin or the K line more than 0.5 from the box axis (CORE OFF AXIS).
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_42_eq42 as Q  # noqa: E402
import m5_63_s40_seeds as S40  # noqa: E402
import m5_63_s_reads as RD3  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

# ----------------------------------------------------------------------------- the delta = 0.4 entries (S40.8)
DELTA = 0.4
SPACINGS = (0.3, 0.25)
RD3.COMBOS = ((0.4, 0.3), (0.4, 0.25))
RD3.WINDOW[0.4] = (2.5, 9.0)
S.BLEND_K[0.4] = 0.85
S.BLEND_I[0.4] = 1.25
CORE_OFF = 0.5
MOVED = 0.5
TWIN_BAR = 0.0060  # S40.2: "at most 0.0060 (one tenth of the seed's at eps 0.1: 0.00603 at both spacings)"
ENDS_READ = ("CONVERGED", "LOOSE")


# ----------------------------------------------------------------------------- the reads at a stop, RESTART MOVED

def stop_reads(m6, x, delta, wdelta=None):
    planes = RD3.read_planes(m6, x, delta, wdelta)
    out = []
    for p in planes:
        core = p.get("core")
        out.append(dict(plane=p["plane"], pieces=int(p["pieces"]),
                        classes=sorted(c["cls"] for c in p.get("candidates", []) if c["piece"]),
                        core=(core["centroid"] if core else None)))
    return out


def restart_moved(prev, cur):
    for a, b in zip(prev, cur):
        if a["pieces"] != b["pieces"] or a["classes"] != b["classes"]:
            return True
        if (a["core"] is None) != (b["core"] is None):
            return True
        if a["core"] is not None and float(np.linalg.norm(np.subtract(a["core"], b["core"]))) > MOVED:
            return True
    return False


# ----------------------------------------------------------------------------- the reference twin, RES

def twin_test(end, flagged, planes, esym_end, bar=TWIN_BAR):
    """The test of S40.2 on a twin. planes: reader (k) on the five planes."""
    why = []
    if end not in ENDS_READ:
        why.append(f"end {end}")
    if flagged:
        why.append("RESTART MOVED")
    pp = [int(p["pieces"]) for p in planes]
    if any(n != 0 for n in pp):
        why.append(f"pieces per plane {pp}")
    if not (esym_end <= bar):
        why.append(f"e_sym {esym_end:.4g} above {bar}")
    return dict(passed=not why, reasons=why, pieces=pp, esym=esym_end, bar=bar)


def core_distance(planes):
    """The distance of the core cluster of (k) in the plane x = 0 (the first plane) from the box axis."""
    c = planes[0].get("core")
    return None if c is None else float(c["distance_from_axis"])


def res40(twin, kline, h, core_rule=True):
    """RES at one spacing (S40.2). twin, kline: dict(name, end, flagged, planes, r_c) or None for twin (no
    reference). core_rule=False is the failing input of S40.6 (the rule CORE OFF AXIS removed)."""
    if twin is None:
        return dict(state="not read", reason="TWIN NOT SYMMETRIC")
    for who, r in (("twin", twin), ("K line", kline)):
        if r["end"] == "CUT":
            return dict(state="not read", reason=f"{who} CUT (cap)")
        if r["end"] not in ENDS_READ:
            return dict(state="not read", reason=f"{who} ended {r['end']}")
    if kline.get("flagged"):
        return dict(state="not read", reason="K line flagged RESTART MOVED")
    dt, dk = core_distance(twin["planes"]), core_distance(kline["planes"])
    out = dict(core_twin=dt, core_K=dk, r_c_twin=twin["r_c"], r_c_K=kline["r_c"], h=h, twin_end=twin["end"], K_end=kline["end"])
    if core_rule and ((dt is not None and dt > CORE_OFF) or (dk is not None and dk > CORE_OFF)):
        return dict(out, state="not read", reason="UNRESOLVED: CORE OFF AXIS")
    met = RD3.res_met(twin["r_c"], kline["r_c"], h)
    return dict(out, state="met" if met else "not met", reason=None if met else "UNRESOLVED (RES)")


# ============================================================================= the controls of S40.5 (--selftest)

def ctxs():
    return [RD3.Ctx(DELTA, h) for h in SPACINGS]


def c_h1():
    r = RD3.c_h1(False)
    exp = []
    for f in r["failing"]:
        want = ("I", True) if (f["h"] == 0.3 and f["cls"] == "K") else ("INVALID", False)
        q = f["around_without_sign_choice"]
        exp.append(q["cls"] == want[0] and bool(q["valid"]) == want[1])
    r["failing_input_fails"] = bool(all(f["fails"] for f in r["failing"]))
    r["failing_way_as_expected"] = bool(all(exp))
    r["expected_way"] = "INVALID in five of six cases; at spacing 0.3 the K line reads I, valid"
    r["least_gaps"] = [c["around"]["least_gap"] for c in r["cases"]] + [c["beside"]["least_gap"] for c in r["cases"]]
    return r


def c_h5():
    r = RD3.c_h5(False)
    r["failing_way_as_expected"] = bool(all(c["without_gap_bound"]["cls"] == "J" for c in r["cases"]))
    r["expected_way"] = "J"
    return r


def c_h8():
    r = RD3.c_h8(False)
    fl = []
    for c in ctxs():
        pI, pK = c.p(-0.5, 0.0), c.p(0.5, 0.0)
        p6 = c.field(lambda X, Y, Z: S.two_lines_x(X, Y, Z, c.delta, [dict(pos=pI, cls="I", rs=0.6), dict(pos=pK, cls="K", rs=0.6)]))
        f = RD3.short(RD3.hol_plane(S.plane_cube(p6), c.x, 0.0, pI, 1.5, c.delta))
        fl.append(dict(c.tag(), input="pair 1.0 apart, radius 1.5 about the I piece", read=f, fails=bool(not (f["valid"] and f["cls"] == "I"))))
    r["failing"] = fl
    r["failing_input_fails"] = bool(all(q["fails"] for q in fl))
    r["failing_way_as_expected"] = bool(all(q["read"]["valid"] and q["read"]["cls"] == "J" for q in fl))
    r["expected_way"] = "J, valid"
    return r


def c_h9():
    r = RD3.c_h9(False)
    # the answer at delta 0.4 (S40.5): K at radius 0.5 to 1.5, INVALID 2.0 to 3.5, J from 4.0
    table = []
    for case in r["cases"]:
        good = True
        for q in case["profile"]:
            want = "K" if q["r"] <= 1.5 + 1e-9 else ("INVALID" if q["r"] <= 3.5 + 1e-9 else "J")
            good &= q["cls"] == want
        table.append(bool(good))
    r["table_as_stated"] = table
    r["passed"] = bool(r["passed"] and all(table))
    way = []
    for f in r["failing"]:
        good = True
        for q in f["profile"]:
            if q["r"] < 2.572:
                want = "INVALID" if q["r"] <= 0.5 + 1e-9 else "J"
                good &= q["cls"] == want
        way.append(bool(good))
    r["failing_way_as_expected"] = bool(all(way))
    r["expected_way"] = "the plain analytic J line: INVALID at 0.5, J from 1.0 (inside the crossing radius 2.572)"
    return r


def h10_cases(c, d):
    rsK, rsI = S.BLEND_K[d], S.BLEND_I[d]
    out = [("(1) the field of H9", c.field(lambda X, Y, Z: S.h9_M(X, Y, Z, d)), ("SYMMETRIC HELD", None, [])),
           ("(2) K at (0, 0), I at (0, 3)", c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, 0), (0, 3), rsK, rsI)), ("PIECE LEFT", "I", [])),
           ("(3) the J line with a tube at (0, 3)", c.field(lambda X, Y, Z: S.tube_M(X, Y, Z, d)), (None, None, ["ASYMMETRIC, NO PIECE"]))]
    for eps in (0.1, 0.3):
        out.append((f"(4) the field of H9 turned, eps {eps}", c.field(lambda X, Y, Z: S.h9_turned_M(X, Y, Z, d, eps)), (None, None, ["ASYMMETRIC, NO PIECE"])))
    out.append(("(5) the field of H9 with its core at (0, 1.0)", c.field(lambda X, Y, Z: S.h9_M(X, Y, Z, d, core=(0.0, 1.0))), (None, None, ["ASYMMETRIC, NO PIECE"])))
    return out


def c_h10():
    out = dict(cases=[], failing=[])
    ok, fails, way = True, True, True
    for c in ctxs():
        d = c.delta
        rsK, rsI = S.BLEND_K[d], S.BLEND_I[d]
        eseed = RD3.seed_esym(c)
        out.setdefault("esym_seed", []).append(dict(c.tag(), esym_seed_eps01=eseed, esym_seed_eps03=RD3.seed_esym(c, 0.3)))
        for name, p6, (ww, wc, wr) in h10_cases(c, d):
            r = RD3.h10_read(c, p6, eseed)
            g = r["word"] == ww and (wc is None or r["piece_class"] == wc) and (ww is not None or r["reasons"] == wr)
            ok &= g
            out["cases"].append(dict(c.tag(), input=name, want=[ww, wc, wr], passed=bool(g), **RD3.compact(r)))
        tw = RD3.reader_l(c.field(lambda X, Y, Z: S.line_x(X, Y, Z, d, "K", rsK)), c.x, d, (0.0, 0.0))
        resm = tw["r_c"] is not None and tw["r_c"] >= c.h
        six = [((0, -0.6), (0, 2.4)), ((0, -1.5), (0, 1.0))]
        for k6, (pk, pi) in enumerate(six):
            p6 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, pk, pi, rsK, rsI))
            r = RD3.h10_read(c, p6, eseed, res=resm)
            g = r["word"] == "PIECE LEFT" and r["piece_class"] == "I" and resm
            ok &= g
            out["cases"].append(dict(c.tag(), input=f"(6) K at {pk}, I at {pi}", twin_r_c=tw["r_c"], res_met=bool(resm), want=["PIECE LEFT", "I"],
                                     passed=bool(g), **RD3.compact(r)))
            if k6 == 1:
                rf = RD3.h10_read(c, p6, eseed, res=resm, core_by="axis")
                fl = not (rf["word"] == "PIECE LEFT" and rf["piece_class"] == "I")
                fails &= fl
                way &= rf["word"] == "PIECE LEFT" and rf["piece_class"] == "K"
                out["failing"].append(dict(c.tag(), input=f"(6) K at {pk}, I at {pi}, the core cluster nearest the axis", fails=bool(fl), **RD3.compact(rf)))
            rr = RD3.reader_l(p6, c.x, d, (0.0, 0.0))
            fl = not (rr["r_c"] is not None and rr["r_c"] >= c.h)
            fails &= fl
            way &= fl
            out["failing"].append(dict(c.tag(), input=f"(6) K at {pk}, I at {pi}, RES read on the row about the box axis", r_c=rr["r_c"],
                                       res="met" if not fl else "UNRESOLVED", fails=bool(fl)))
        p6 = c.field(lambda X, Y, Z: S.tube_M(X, Y, Z, d))
        rf = RD3.h10_read(c, p6, eseed, require_class=False)
        fl = rf["word"] is not None
        fails &= fl
        way &= rf["word"] == "PIECE LEFT" and rf["piece_class"] == "1"
        out["failing"].append(dict(c.tag(), input="(3) with a piece counted on its offset alone", fails=bool(fl), **RD3.compact(rf)))
        p6 = c.field(lambda X, Y, Z: S.h9_M(X, Y, Z, d, core=(0.0, 1.0)))
        rf = RD3.h10_read(c, p6, eseed, core_by="axis", enclosure=False)
        fl = rf["word"] is not None
        fails &= fl
        way &= rf["word"] == "PIECE LEFT" and rf["piece_class"] == "K"
        out["failing"].append(dict(c.tag(), input="(5) with the core cluster nearest the axis and no enclosure test", fails=bool(fl), **RD3.compact(rf)))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(way),
               expected_way="(3) PIECE LEFT, class 1; (5) PIECE LEFT, K; (6) PIECE LEFT, K and UNRESOLVED")
    return out


WINDOW_BLENDS = ((0.6, (2.0, 9.0)), (0.85, (2.5, 9.0)), (1.24, (2.5, 9.0)))


def c_h10w():
    """H10 (7) at three K radii, and its failing input (the whole read with no face margin, s = 9.5)."""
    out = dict(cases=[], failing=[])
    ok, fails, way = True, False, True
    for c in ctxs():
        d = c.delta
        rsI = S.BLEND_I[d]
        eseed = RD3.seed_esym(c)
        for rsK, (lo, hi) in WINDOW_BLENDS:
            for s in np.arange(1.0, 10.5 + 1e-9, 0.5):
                p6 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, 0), (0, s), rsK, rsI))
                r = RD3.h10_read(c, p6, eseed)
                inside = lo - 1e-9 <= s <= hi + 1e-9
                g = (r["word"] == "PIECE LEFT" and r["piece_class"] == "I") if inside else (r["word"] is None)
                if abs(s - 9.5) < 1e-9:
                    g = g and "WHOLE NOT READ" in r["reasons"]
                    wr = [p["whole"] for p in r["planes"]]
                    old = RD3.FACE_MARGIN
                    try:
                        RD3.FACE_MARGIN = 0.0
                        rf = RD3.h10_read(c, p6, eseed)
                    finally:
                        RD3.FACE_MARGIN = old
                    fl = not (rf["word"] is None)
                    fails |= fl
                    way &= rf["word"] == "PIECE LEFT" and rf["piece_class"] == "I"
                    out["failing"].append(dict(c.tag(), K_blend=rsK, s=9.5, input="the whole read with no face margin", fails=bool(fl), **RD3.compact(rf)))
                    reach = [float(np.max(np.abs(w["center"])) + w["radius"]) for w in wr if "center" in w]
                else:
                    reach = None
                ok &= g
                out["cases"].append(dict(c.tag(), K_blend=rsK, s=float(s), want="PIECE LEFT, I" if inside else "no label", passed=bool(g),
                                         whole_reach=reach, **RD3.compact(r)))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(way), expected_way="PIECE LEFT, I at s = 9.5")
    return out


def c_rc():
    r = RD3.c_rc(False)
    r["expected_way"] = "off by 57 and 31 percent (K), 20 percent (I at 0.3); I at 0.25 off by 0.1 percent; fails if any checked case is off by more than 8 percent"
    r["failing_way_as_expected"] = bool(r["failing_input_fails"])
    return r


def c_sy():
    """SY: on the untilted J seed at delta 0.4, one evaluation: e_sym of the step direction mapped back to M, in
    isometric components (the map of m5_63_s40_run.py) and in the six stored components (the failing input)."""
    import m5_63_s40_run as RUN40
    out = dict(cases=[])
    ok, fails = True, True
    for h in SPACINGS:
        x = S.grid(h)
        mod = Q.Model(len(x), float(x[-1]), delta=DELTA, L1=RUN40.L1)
        seed = S.row_seed(x, DELTA, "J", 0.0)
        z = seed * RUN40.SCALE
        p = mod.evaluate(z / RUN40.SCALE, 0.0, need_grad=True, need_I=False)
        g6 = p["grad"]
        gu = g6 / RUN40.SCALE  # the gradient in u
        step_iso = -gu / RUN40.SCALE  # a step -gu in u, mapped back to the six stored components
        step_six = -g6
        gm = Q.to6(mod.gU * mod.mask[..., None, None])
        e_iso, e_six, e_mat = RD3.esym(step_iso), RD3.esym(step_six), RD3.esym(gm)
        ok &= e_iso <= 1e-12
        fails &= e_six > 1e-3
        out["cases"].append(dict(h=h, seed_esym=RD3.esym(seed), esym_isometric_step=e_iso, esym_six_component_step=e_six, esym_matrix_gradient=e_mat,
                                 six_component_step_max=float(np.abs(step_six).max()), isometric_equals_matrix_gradient=bool(np.array_equal(-step_iso, gm))))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(fails), expected_way="the six-component step: above 1e-3")
    return out


def twin_from_field(c, p6):
    cube = S.plane_cube(p6)
    planes = RD3.read_planes(cube, c.x, c.delta, DELTA)
    e = RD3.esym(p6)
    l = RD3.reader_l(p6, c.x, c.delta, (0.0, 0.0))
    return planes, e, l


def c_tw():
    out = dict(cases=[], failing=[])
    ok, fails, way = True, True, True
    for c in ctxs():
        d = c.delta
        rsK, rsI = S.BLEND_K[d], S.BLEND_I[d]
        kl = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, d, "K", rsK))
        kp, _, kl_l = twin_from_field(c, kl)
        kline = dict(end="CONVERGED", flagged=False, planes=kp, r_c=kl_l["r_c"])
        inputs = [("the analytic J line", c.field(lambda X, Y, Z: S.line_x(X, Y, Z, d, "J", 0.6)), True),
                  ("the field of H9", c.field(lambda X, Y, Z: S.h9_M(X, Y, Z, d)), True),
                  ("K at (0, -0.1), I at (0, 5.6)", c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, -0.1), (0, 5.6), rsK, rsI)), False)]
        for name, p6, want in inputs:
            planes, e, l = twin_from_field(c, p6)
            t = twin_test("CONVERGED", False, planes, e)
            g = t["passed"] == want
            ok &= g
            out["cases"].append(dict(c.tag(), input=name, want_pass=want, passed=bool(g), test=t, core_from_axis=[(p["core"] or {}).get("distance_from_axis") for p in planes]))
            if not want:
                # the failing input: CORE OFF AXIS alone (no twin test): the twin passes, RES about the axis is read
                dist = core_distance(planes)
                alone_pass = dist is not None and dist <= CORE_OFF
                tw = dict(end="CONVERGED", flagged=False, planes=planes, r_c=l["r_c"])
                rs = res40(tw, kline, c.h)
                fl = alone_pass
                fails &= fl
                way &= alone_pass and rs["state"] == "met"
                out["failing"].append(dict(c.tag(), input="CORE OFF AXIS alone on " + name, passes=bool(alone_pass), fails=bool(fl),
                                           core_from_axis=[(p["core"] or {}).get("distance_from_axis") for p in planes], res=rs))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(way),
               expected_way="the third passes (core 0.09 and 0.10 from the axis), RES about the axis met")
    return out


def only_nearest(planes):
    """The failing input of SEVERAL PIECES: only the piece nearest the core counted, per plane."""
    out = []
    for p in planes:
        q = dict(p)
        cands = [dict(cc) for cc in p.get("candidates", [])]
        ps = [cc for cc in cands if cc["piece"]]
        if len(ps) > 1:
            keep = min(ps, key=lambda cc: cc["distance_from_core"])
            for cc in ps:
                if cc is not keep:
                    cc["piece"] = False
        q["candidates"] = cands
        q["pieces"] = sum(1 for cc in cands if cc["piece"])
        out.append(q)
    return out


def word_of(planes, e, eseed):
    w, why, pc = RD3.word_T(planes, e, eseed, "CONVERGED", True)
    return dict(word=w, piece_class=pc, reasons=why, pieces=[p["pieces"] for p in planes], whole=[p["whole"]["cls"] for p in planes])


def c_rw():
    """The reads of S40.6 (each word or reason reachable at delta 0.4) and their failing inputs."""
    out = dict(cases=[])
    ok, fails, way = True, True, True

    def add(rec, good, fl=None, w=None):
        nonlocal ok, fails, way
        ok &= bool(good)
        rec["passed"] = bool(good)
        if fl is not None:
            fails &= bool(fl)
            rec["failing_fails"] = bool(fl)
        if w is not None:
            way &= bool(w)
            rec["failing_way_as_expected"] = bool(w)
        out["cases"].append(rec)

    for c in ctxs():
        d = c.delta
        rsK, rsI = S.BLEND_K[d], S.BLEND_I[d]
        eseed = RD3.seed_esym(c)
        idx = RD3.plane_indices(c.x)
        kI3 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, 0), (0, 3), rsK, rsI))
        h9 = c.field(lambda X, Y, Z: S.h9_M(X, Y, Z, d))
        # PIECE IN SOME PLANES
        cube = S40.mixed_cube(c.x, idx[:3], kI3, h9)
        planes = RD3.read_planes(cube, c.x, d, DELTA)
        r = word_of(planes, RD3.esym(cube), eseed)
        rf = word_of([planes[0]], RD3.esym(cube), eseed)
        add(dict(c.tag(), word="PIECE IN SOME PLANES", read=r, failing=dict(input="the plane x = 0 read alone", read=rf)),
            r["word"] is None and "PIECE IN SOME PLANES" in r["reasons"] and r["pieces"] == [1, 1, 1, 0, 0],
            rf["word"] is not None, rf["word"] == "PIECE LEFT" and rf["piece_class"] == "I")
        # SEVERAL PIECES: three lines
        threes = [("J (blend 0.4) at (0, 4), K at (0, 0), K at (0, -4)", 4.0, [dict(cls="J", rs=0.4), dict(cls="K", rs=rsK), dict(cls="K", rs=rsK)], "J"),
                  ("K at (0, 4), K at (0, 0), J (blend 0.4) at (0, -4)", 4.0, [dict(cls="K", rs=rsK), dict(cls="K", rs=rsK), dict(cls="J", rs=0.4)], "J"),
                  ("I, K, I at (0, 3), (0, 0), (0, -3)", 3.0, [dict(cls="I", rs=rsI), dict(cls="K", rs=rsK), dict(cls="I", rs=rsI)], "K"),
                  ("I, K, I at (0, 4), (0, 0), (0, -4)", 4.0, [dict(cls="I", rs=rsI), dict(cls="K", rs=rsK), dict(cls="I", rs=rsI)], "K")]
        for k3, (name, s, lines, whole) in enumerate(threes):
            p6 = c.field(lambda X, Y, Z: S40.three_lines_x(X, Y, Z, d, s, lines))
            cube = S.plane_cube(p6)
            planes = RD3.read_planes(cube, c.x, d, DELTA)
            e = RD3.esym(p6)
            r = word_of(planes, e, eseed)
            rf = word_of(only_nearest(planes), e, eseed)
            mid = RD3.short(RD3.hol_plane(cube, c.x, 0.0, (0.0, 0.0), 1.0, d))
            allr = RD3.short(RD3.hol_plane(cube, c.x, 0.0, (0.0, 0.0), 6.0, d))
            good = r["word"] is None and "SEVERAL PIECES" in r["reasons"] and r["pieces"] == [2] * 5 and all(w == whole for w in r["whole"])
            if k3 == 2:
                good = good and mid["cls"] == "K" and allr["cls"] == "K"
            fl = rf["word"] is not None if k3 < 2 else None
            w = (rf["word"] == "PIECE LEFT") if k3 < 2 else None
            add(dict(c.tag(), word="SEVERAL PIECES", input=name, read=r, middle_radius_1=mid, all_three_radius_6=allr,
                     failing=dict(input="only the piece nearest the core counted", read=rf)), good, fl, w)
        # WHOLE NOT J
        kk = c.field(lambda X, Y, Z: S.two_lines_x(X, Y, Z, d, [dict(pos=(0, 0), cls="K", rs=rsK), dict(pos=(0, 3), cls="K", rs=rsK)]))
        kj = c.field(lambda X, Y, Z: S.two_lines_x(X, Y, Z, d, [dict(pos=(0, 0), cls="K", rs=rsK), dict(pos=(0, 3), cls="J", rs=0.6)]))
        for name, p6, wh in (("K at (0, 0) with K at (0, 3)", kk, "-1"), ("K at (0, 0) with J (blend 0.6) at (0, 3)", kj, "I")):
            planes = RD3.read_planes(S.plane_cube(p6), c.x, d, DELTA)
            e = RD3.esym(p6)
            r = word_of(planes, e, eseed)
            fp = [dict(p, whole=dict(p["whole"], cls="J", valid=True)) for p in planes]
            rf = word_of(fp, e, eseed)
            add(dict(c.tag(), word="WHOLE NOT J", input=name, read=r, failing=dict(input="the whole taken as J unread", read=rf)),
                r["word"] is None and "WHOLE NOT J" in r["reasons"] and all(w == wh for w in r["whole"]),
                rf["word"] is not None, rf["word"] == "PIECE LEFT" and rf["piece_class"] == "K")
        # PIECE CLASSES DIFFER
        cube = S40.mixed_cube(c.x, idx[:3], kI3, kj)
        planes = RD3.read_planes(cube, c.x, d, DELTA)
        r = word_of(planes, RD3.esym(cube), eseed)
        add(dict(c.tag(), word="PIECE CLASSES DIFFER", read=r),
            r["word"] is None and "PIECE CLASSES DIFFER" in r["reasons"] and "WHOLE NOT J" in r["reasons"] and r["pieces"] == [1] * 5)
        # WHOLE NOT READ: H10 (7) at s = 9.5
        p6 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, 0), (0, 9.5), rsK, rsI))
        planes = RD3.read_planes(S.plane_cube(p6), c.x, d, DELTA)
        r = word_of(planes, RD3.esym(p6), eseed)
        old = RD3.FACE_MARGIN
        try:
            RD3.FACE_MARGIN = 0.0
            rf = word_of(RD3.read_planes(S.plane_cube(p6), c.x, d, DELTA), RD3.esym(p6), eseed)
        finally:
            RD3.FACE_MARGIN = old
        add(dict(c.tag(), word="WHOLE NOT READ", read=r, failing=dict(input="no face margin", read=rf)),
            r["word"] is None and "WHOLE NOT READ" in r["reasons"], rf["word"] is not None, rf["word"] == "PIECE LEFT" and rf["piece_class"] == "I")
        # UNRESOLVED (RES): K lines with blends 0.3, 0.4, 0.5 as the twin and the K line
        for bl, want in ((0.3, "not met"), (0.4, "not met"), (0.5, "met")):
            p6 = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, d, "K", bl))
            planes, e, l = twin_from_field(c, p6)
            rec = dict(end="CONVERGED", flagged=False, planes=planes, r_c=l["r_c"])
            rs = res40(rec, rec, c.h)
            fl = fw = None
            if bl == 0.4:
                half = l["r_c"] is not None and l["r_c"] >= c.h / 2
                fl, fw = half, half
            add(dict(c.tag(), word="UNRESOLVED (RES)", K_blend=bl, r_c=l["r_c"], res=rs,
                     failing=(dict(input="RES at r_c >= h/2", met=bool(fl)) if bl == 0.4 else None)), rs["state"] == want, fl, fw)
        # UNRESOLVED (CORE OFF AXIS)
        kline_p6 = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, d, "K", rsK))
        kp, _, kl_l = twin_from_field(c, kline_p6)
        kline = dict(end="CONVERGED", flagged=False, planes=kp, r_c=kl_l["r_c"])
        p6 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, -0.6), (0, 2.4), rsK, rsI))
        planes, e, l = twin_from_field(c, p6)
        tw = dict(end="CONVERGED", flagged=False, planes=planes, r_c=l["r_c"])
        rs = res40(tw, kline, c.h)
        rsf = res40(tw, kline, c.h, core_rule=False)
        add(dict(c.tag(), word="UNRESOLVED (CORE OFF AXIS)", core_from_axis=core_distance(planes), res=rs, failing=dict(input="the rule removed", res=rsf)),
            rs["state"] == "not read" and rs["reason"] == "UNRESOLVED: CORE OFF AXIS", rsf["state"] != "not read",
            rsf["state"] == "not met" and (rsf["r_c_twin"] or 0.0) < c.h)
        # TWIN NOT SYMMETRIC
        p6 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, -0.1), (0, 5.6), rsK, rsI))
        planes, e, l = twin_from_field(c, p6)
        t = twin_test("CONVERGED", False, planes, e)
        rs = res40(None if not t["passed"] else dict(end="CONVERGED", flagged=False, planes=planes, r_c=l["r_c"]), kline, c.h)
        add(dict(c.tag(), word="TWIN NOT SYMMETRIC", twin_test=t, res=rs), (not t["passed"]) and rs["state"] == "not read" and rs["reason"] == "TWIN NOT SYMMETRIC")
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(way),
               expected_way="as the table of S40.6; PIECE LEFT, I; SYMMETRIC HELD; ASYMMETRIC, NO PIECE are shown by H10 and H10 (7); the end words by CR")
    return out


def c_esym_line():
    out = dict(cases=[])
    for c in ctxs():
        p6 = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, c.delta, "J", 0.6))
        out["cases"].append(dict(c.tag(), J_line_minus=RD3.esym(p6, -1.0), J_line_plus=RD3.esym(p6, 1.0),
                                 closed_rc_K=RD3.closed_rc(DELTA, "K"), closed_rc_I=RD3.closed_rc(DELTA, "I")))
    return out


CONTROLS = dict(H1=c_h1, H5=c_h5, H8=c_h8, H9=c_h9, H10=c_h10, H10W=c_h10w, RC=c_rc, SY=c_sy, TW=c_tw, RW=c_rw, ESYM=c_esym_line)


def selftest(a):
    names = a.only or list(CONTROLS)
    res = {}
    for n in names:
        t0 = time.time()
        r = CONTROLS[n]()
        res[n] = r
        print(n, "met" if r.get("passed") else ("print" if "passed" not in r else "NOT MET"), "| failing input fails:", r.get("failing_input_fails"),
              "| as expected:", r.get("failing_way_as_expected"), "| %.1f s" % (time.time() - t0), flush=True)
    res["summary"] = {n: dict(passed=res[n].get("passed"), failing_input_fails=res[n].get("failing_input_fails"),
                              failing_way_as_expected=res[n].get("failing_way_as_expected")) for n in names}
    if a.out:
        Path(a.out).write_text(json.dumps(RD3.jsonable(res), indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="the readers on constructed fields at delta 0.2 (smoke only, output discarded)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        selftest(a)
    elif a.smoke:
        smoke(a)
    else:
        ap.print_help()


def smoke(a):
    """Smoke of the new reader code on constructed fields at delta 0.2 (S40.8 allows it; nothing of it is a control)."""
    d, h = 0.2, 0.5
    x = S.grid(h)
    c = RD3.Ctx(d, h)
    p6 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, 0), (0, 3), 0.8, 1.2))
    sr = stop_reads(S.plane_cube(p6), x, d, 0.4)
    p6b = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, (0, -0.8), (0, 3), 0.8, 1.2))
    sr2 = stop_reads(S.plane_cube(p6b), x, d, 0.4)
    t3 = c.field(lambda X, Y, Z: S40.three_lines_x(X, Y, Z, d, 4.0, [dict(cls="I", rs=1.0), dict(cls="K", rs=0.8), dict(cls="I", rs=1.0)]))
    cube = S.plane_cube(t3)
    out = dict(stop_reads=sr, moved_same=restart_moved(sr, sr), moved_other=restart_moved(sr, sr2),
               three_mid=RD3.short(RD3.hol_plane(cube, x, 0.0, (0.0, 0.0), 1.0, d)),
               three_all=RD3.short(RD3.hol_plane(cube, x, 0.0, (0.0, 0.0), 6.0, d)),
               three_planes=[p["pieces"] for p in RD3.read_planes(cube, x, d, 0.4)])
    print(json.dumps(RD3.jsonable(out), indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(RD3.jsonable(out), indent=1) + "\n")


if __name__ == "__main__":
    main()
