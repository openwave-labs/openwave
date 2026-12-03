"""M5.63 S40.13, the print of the box: the piece without a candidate radius, the prints of distance and energy, and
control BX under --selftest (plan section S40.13 of m5_63_task_details.md). Imports the stage S and S40 scripts
unchanged; in this process only, reader (k) reads with the window each box measured (keys of the stage S table
WINDOW named by the half-width) and, for the piece without radius, with the candidate radius taken as infinite.

The planes of the reading: the grid planes nearest x = k H / 6, k = 0, +-1, +-2, by index without repeats; the bow
adds k = +-3, +-4, +-5. Per plane: the core cluster (most K-kind nodes, as (k)) and each piece (a cluster other than
the core cluster, not enclosed, at least 1.0 from the core cluster's centroid, a class I, J or K on its circles):

    d = || c_piece - c_core ||,   a = || c ||,   f = H - max(|c_y|, |c_z|)

d_H, f_H, q_H: the means of d, of the piece's f, and of the core cluster's a over the planes of the reading.

The energy per unit length on the middle half |x| <= H/2: the per-plane energy (h^3 times the sum of the density),
the trapezoid over the planes of the middle half (end planes at half weight), divided by H; on the slab |x| <= 6
(S.11), divided by 12.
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
import m5_62_e_run as RUN  # noqa: E402
import m5_63_s40_reads as R40  # noqa: E402
import m5_63_s_reads as RD3  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

DELTA = 0.4
H_SPACING = 0.3
BOXES = (9.0, 12.0, 18.0)
L1 = 0.03
# the window of reader (k) each box measured (S40.13), under its own key of the stage S table
WINDOW_BOX = {9.0: (2.5, 6.0), 12.0: (2.5, 9.0), 18.0: (2.5, 9.5)}
for _H, _w in WINDOW_BOX.items():
    RD3.WINDOW[f"box{int(_H)}"] = _w
K_READING = (0, 1, -1, 2, -2)
K_BOW = (3, -3, 4, -4, 5, -5)
BLEND_K, BLEND_I = 0.85, 1.25
TOL_D = 0.05
TOL_E = 1e-4
FACE_NEAR_CLUSTER = 2.0  # "within about 1.5 of a lateral face": a cluster with no class whose centroid lies within 2.0 of a face
ENERGY_PLAN = {9.0: 2.5110, 12.0: 2.5381, 18.0: 2.5763}


def wkey(H):
    return f"box{int(H)}"


def plane_idx(x, H, ks):
    out = []
    for k in ks:
        i = int(np.argmin(np.abs(x - k * H / 6.0)))
        if i not in out:
            out.append(i)
    return out


def pieces_no_radius(p6, x, xc, delta=DELTA):
    """Reader (k) on one plane with the candidate radius taken as infinite: the core cluster and every piece."""
    old = RD3.CAND_RADIUS
    try:
        RD3.CAND_RADIUS = np.inf
        r = RD3.reader_k(np.asarray(p6, float), x, xc, delta, DELTA)
    finally:
        RD3.CAND_RADIUS = old
    return r


def plane_print(p6, x, xc, H, from_axis=False):
    """The prints of one plane. from_axis: the failing input of BX (d measured from the box axis)."""
    r = pieces_no_radius(p6, x, xc)
    core = r.get("core")
    out = dict(x=float(xc), core=None, pieces=[])
    if core is None:
        return out
    cc = np.array(core["centroid"])
    out["core"] = dict(centroid=core["centroid"], a=float(np.linalg.norm(cc)), K_kind_nodes=core["K_kind_nodes"], nodes=core["nodes"])
    out["at_face"] = []
    for c in r["candidates"]:
        p = np.array(c["centroid"])
        d = float(np.linalg.norm(p)) if from_axis else float(np.linalg.norm(p - cc))
        rec = dict(centroid=c["centroid"], d=d, a=float(np.linalg.norm(p)), f=float(H - np.max(np.abs(p))), cls=c["cls"], nodes=c["nodes"])
        if c["piece"]:
            out["pieces"].append(rec)
        elif c["cls"] == "NOT READ" and not c["enclosed"] and rec["f"] <= FACE_NEAR_CLUSTER:
            out["at_face"].append(rec)  # "cluster at a face, no class"
    return out


def box_prints(m6, x, H, from_axis=False, planes=None):
    """The prints of a cube (N, N, N, 6) at half-width H: the planes of the reading and of the bow."""
    ir = plane_idx(x, H, K_READING)
    ib = [i for i in plane_idx(x, H, K_READING + K_BOW) if i not in ir]
    get = (lambda i: m6[i]) if planes is None else (lambda i: planes[i])
    rd = [plane_print(get(i), x, float(x[i]), H, from_axis) for i in ir]
    bow = [plane_print(get(i), x, float(x[i]), H, from_axis) for i in ib]
    one = [len(p["pieces"]) == 1 for p in rd]
    face_only = [len(p["pieces"]) == 0 and len(p["at_face"]) > 0 for p in rd]
    ds = [p["pieces"][0]["d"] for p in rd if len(p["pieces"]) == 1]
    fs = [p["pieces"][0]["f"] for p in rd if len(p["pieces"]) == 1]
    qs = [p["core"]["a"] for p in rd if p["core"] is not None]
    out = dict(H=H, planes_reading=[float(x[i]) for i in ir], planes_bow=[float(x[i]) for i in ib], reading=rd, bow=bow,
               pieces_per_plane=[len(p["pieces"]) for p in rd], one_piece_every_plane=bool(all(one)),
               clusters_at_face_per_plane=[len(p["at_face"]) for p in rd], cluster_at_face_no_piece=bool(any(face_only)),
               d_H=float(np.mean(ds)) if ds and all(one) else None, f_H=float(np.mean(fs)) if fs and all(one) else None,
               q_H=float(np.mean(qs)) if len(qs) == len(rd) else None)
    if all(one):
        out["plateau"] = bool(all(abs(p["pieces"][0]["d"] - out["d_H"]) <= 0.3 for p in rd))
    return out


def energy_mid(mod, m6, H):
    u = np.zeros(m6.shape[:3])
    RUN.udens(np.ascontiguousarray(m6), mod.wts, mod.h, mod.L1, mod.kappa, mod.v, mod.ck[0], mod.ck[1], mod.ck[2], Q.IDX, u)
    per = u.sum((1, 2)) * mod.h ** 3

    def trap(lim, div):
        sl = np.abs(mod.x) <= lim + 1e-9
        w = np.where(sl, 1.0, 0.0)
        e = np.where(sl)[0][[0, -1]]
        w[e] = 0.5
        return float((w * per).sum() / div)
    return dict(U=float(per.sum()), mid_per_length=trap(H / 2.0, H), slab6_per_length=trap(6.0, 12.0), mid_per_length_over_2H=trap(H / 2.0, 2 * H))


def beside_k(m6, x, H):
    """Reader (k) on its five planes (pieces, classes, the whole) with the window this box measured."""
    planes = RD3.read_planes(m6, x, DELTA, wkey(H))
    return [dict(plane=p["plane"], pieces=p["pieces"], whole=p["whole"]["cls"], classes=[c["cls"] for c in p.get("candidates", []) if c["piece"]],
                 in_window=[c["in_window"] for c in p.get("candidates", []) if c["piece"]]) for p in planes]


# ============================================================================= control BX

def grid(H):
    return S.grid(H_SPACING, H)


def bx_distances():
    out = dict(cases=[], failing=[])
    ok, fails = True, True
    for H in BOXES:
        x = grid(H)
        for s in list(np.arange(2.0, H - 1.5 + 1e-9, 0.5)) + [H - 1.0]:
            p6 = S.plane_m6(x, lambda X, Y, Z: S.k_and_i(X, Y, Z, DELTA, (0, -1.5), (0, s), BLEND_K, BLEND_I))
            pp = plane_print(p6, x, 0.0, H)
            if s <= H - 1.5 + 1e-9:
                g = len(pp["pieces"]) == 1 and abs(pp["pieces"][0]["d"] - (s + 1.5)) <= TOL_D and abs(pp["pieces"][0]["a"] - s) <= TOL_D \
                    and abs(pp["pieces"][0]["f"] - (H - s)) <= TOL_D
                want = "one piece, d = s + 1.5, a = s, f = H - s"
            else:
                g = len(pp["pieces"]) == 0 and len(pp["at_face"]) == 1 and abs(pp["at_face"][0]["a"] - s) <= TOL_D
                want = "no piece; a cluster at a face, centroid within 0.05 of s"
            ok &= g
            rec = dict(H=H, s=float(s), want=want, passed=bool(g), pieces=[(q["d"], q["a"], q["f"], q["cls"]) for q in pp["pieces"]],
                       at_face=[(q["d"], q["a"], q["f"], q["centroid"]) for q in pp["at_face"]])
            out["cases"].append(rec)
            if abs(s - 4.0) < 1e-9 or abs(s - (H - 1.5)) < 1e-9:
                pf = plane_print(p6, x, 0.0, H, from_axis=True)
                fl = not (len(pf["pieces"]) == 1 and abs(pf["pieces"][0]["d"] - (s + 1.5)) <= TOL_D)
                fails &= fl
                out["failing"].append(dict(H=H, s=float(s), d_from_axis=[q["d"] for q in pf["pieces"]], fails=bool(fl)))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), expected_way="off by 1.5")
    out["largest_error"] = float(max(max(abs(q[0] - (c["s"] + 1.5)), abs(q[1] - c["s"]), abs(q[2] - (c["H"] - c["s"]))) for c in out["cases"] for q in c["pieces"][:1]))
    return out


def bx_planes():
    out = dict(cases=[])
    ok, fails = True, True
    for H in BOXES:
        x = grid(H)
        ir = plane_idx(x, H, K_READING)
        planes = {}
        for i in plane_idx(x, H, K_READING + K_BOW):
            pos = 3.0 + 2.0 * np.cos(np.pi * x[i] / (2 * H)) ** 2
            planes[i] = S.plane_m6(x, lambda X, Y, Z: S.k_and_i(X, Y, Z, DELTA, (0, 0), (0, pos), BLEND_K, BLEND_I))
        bp = box_prints(None, x, H, planes=planes)
        want = float(np.mean([3.0 + 2.0 * np.cos(np.pi * x[i] / (2 * H)) ** 2 for i in ir]))
        g = bp["d_H"] is not None and abs(bp["d_H"] - want) <= TOL_D
        ok &= g
        d0 = bp["reading"][0]["pieces"][0]["d"] if bp["reading"][0]["pieces"] else None
        fl = d0 is None or abs(d0 - want) > TOL_D
        fails &= fl
        out["cases"].append(dict(H=H, planes=bp["planes_reading"], d_H=bp["d_H"], want=want, passed=bool(g), plane_x0_alone=d0, failing_fails=bool(fl),
                                 per_plane=[p["pieces"][0]["d"] if p["pieces"] else None for p in bp["reading"]]))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), expected_way="the plane x = 0 alone: 4.9976")
    return out


def bx_energy():
    out = dict(cases=[])
    ok, fails = True, True
    for H in BOXES:
        x = grid(H)
        mod = Q.Model(len(x), H, delta=DELTA, L1=L1)
        seed = S.row_seed(x, DELTA, "J", 0.0)
        e = energy_mid(mod, seed, H)
        g = abs(e["mid_per_length"] - ENERGY_PLAN[H]) <= TOL_E * ENERGY_PLAN[H]
        fl = abs(e["mid_per_length_over_2H"] - ENERGY_PLAN[H]) > TOL_E * ENERGY_PLAN[H]
        ok &= g
        fails &= fl
        out["cases"].append(dict(H=H, N=len(x), **e, plan=ENERGY_PLAN[H], rel=(e["mid_per_length"] - ENERGY_PLAN[H]) / ENERGY_PLAN[H], passed=bool(g),
                                 failing_fails=bool(fl), seed_esym_eps01=RD3.esym(S.row_seed(x, DELTA, "J", 0.1))))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), expected_way="divided by 2H: half")
    return out


def bx_window():
    out = dict(cases=[], failing=[])
    ok, fails = True, True
    for H in BOXES:
        x = grid(H)
        lo, hi = WINDOW_BOX[H]
        cube_x = x
        for s in np.arange(1.0, H - 1.5 + 1e-9, 0.5):
            p6 = S.plane_m6(x, lambda X, Y, Z: S.k_and_i(X, Y, Z, DELTA, (0, 0), (0, s), BLEND_K, BLEND_I))
            cube = S.plane_cube(p6)
            planes = RD3.read_planes(cube, cube_x, DELTA, wkey(H))
            w, why, pc = RD3.word_T(planes, RD3.esym(p6), 0.0603, "CONVERGED", True)
            inside = lo - 1e-9 <= s <= hi + 1e-9
            g = (w == "PIECE LEFT" and pc == "I") if inside else (w is None)
            ok &= g
            out["cases"].append(dict(H=H, s=float(s), word=w, piece_class=pc, reasons=why, want="PIECE LEFT, I" if inside else "no label", passed=bool(g)))
            if abs(s - (hi + 0.5)) < 1e-9:
                name, attr, val = ("the whole read with no face margin", "FACE_MARGIN", 0.0) if H < 18.0 else ("the candidate radius removed", "CAND_RADIUS", np.inf)
                old = getattr(RD3, attr)
                try:
                    setattr(RD3, attr, val)
                    pf = RD3.read_planes(cube, cube_x, DELTA, wkey(H))
                finally:
                    setattr(RD3, attr, old)
                wf, whyf, pcf = RD3.word_T(pf, RD3.esym(p6), 0.0603, "CONVERGED", True)
                out["failing"].append(dict(H=H, s=float(s), input=name, word=wf, piece_class=pcf, reasons=whyf, fails=bool(wf is not None)))
    fails = all(f["fails"] for f in out["failing"])
    out.update(passed=bool(ok), failing_input_fails=bool(fails),
               expected_way="a word just past the upper edge: no face margin at 9 and 12, the candidate radius removed at 18")
    return out


CONTROLS = dict(DIST=bx_distances, PLANES=bx_planes, ENERGY=bx_energy, WINDOW=bx_window)


def selftest(a):
    res = {}
    for n in (a.only or list(CONTROLS)):
        t0 = time.time()
        res[n] = CONTROLS[n]()
        print(n, "met" if res[n]["passed"] else "NOT MET", "| failing input fails:", res[n].get("failing_input_fails"), "| %.1f s" % (time.time() - t0), flush=True)
    res["summary"] = {n: dict(passed=res[n]["passed"], failing_input_fails=res[n].get("failing_input_fails")) for n in res if n != "summary"}
    if a.out:
        Path(a.out).write_text(json.dumps(RD3.jsonable(res), indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        selftest(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
