"""M5.63 stage S: the readers of the static rows (plan section S.3 of m5_63_task_details.md), RES, the words of S.7,
and the controls of S.5 under --selftest.

(a) The class reader of part E (m5_62_e_reads.holonomy), unchanged: on a closed circle of 720 points the eigenframe
lift through Q8, the conjugacy class of h = q_0^-1 q_N; INVALID if the least gap on the circle is below
g* = min(delta, 1 - delta) / 2 or a step between neighboring points exceeds 30 degrees.

The planes: the five grid planes nearest x = 0, +-1, +-2. Every read in a plane uses that plane's nodes only: the
plane is repeated along x into a cube (m5_63_s_seeds.plane_cube) so that the trilinear interpolation of (a) and (l)
never mixes two planes.

A core node has least gap (the smaller of lambda_2 - lambda_1 and lambda_3 - lambda_2) below g*; it is of K kind if
its upper gap lambda_3 - lambda_2 is below g*. Clusters: the 8-connected sets of core nodes of a plane; the centroid
of a cluster is weighted by g* minus the node's least gap.

(j) Print of the pieces: per cluster, its centroid and the classes on circles of radius 0.75, 1.0, 1.5 about it,
each drawn only if its radius is below the least distance from the centroid to a core node of another cluster.

(k) The reader of the static row. Clusters with centroid within 10 of the box axis. The core cluster holds the most
K-kind nodes (else the one nearest the axis). A candidate is a piece if (1) the node nearest its centroid lies in no
other cluster filled with its holes (scipy.ndimage.binary_fill_holes), (2) its centroid lies at least 1.0 from the
core cluster's centroid, (3) its class on the smallest valid circle of radius 0.75, 1.0, 1.5 below the least
distance from its centroid to a core node of another cluster is I, J or K. The whole: the class on the circle about
the plain mean of the clusters' centroids, of radius the largest distance of their core nodes from it plus 1.0;
NOT READ if that circle comes within 0.5 of the box's faces. The window of a readable piece (a distance from the
core cluster's centroid of 2.0 to 9.0 at delta 0.32, 2.5 to 9.0 at delta 0.5, measured by H10 (7)) and, with a ring
present (another cluster in whose filled holes the core cluster's centroid lies), its clearance of 1.5 from the
ring's nodes are printed for every piece; they are properties of the reader, not extra filters of the word (the
failing input of H10 (5) needs a piece 1.0 to 1.5 from the core to read PIECE LEFT, K).

The symmetry defect: e_sym = max_n || F M(R x_n) F^T - M(x_n) ||_F, R the quarter turn (y, z) -> (-z, y) of the
cross-section, F = exp(-pi/4 G_2), the eighth turn of the frame that the analytic J line carries.

(l) The core radius about a center in the plane x = 0: the azimuthal mean of the least gap on circles of radius 0 to
6 in steps of 0.02, 72 azimuths; r_c where it first reaches g* (linear between the bracketing radii); a band is any
further interval where the mean is below g*, with edges R_in, R_out (R_out = r_c without a band).

RES at a delta and spacing: r_c >= h on the untilted twin and on the K line about the box axis.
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
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_e_reads as RD  # noqa: E402
import m5_62_e_seeds as SD  # noqa: E402
import m5_63_s_seeds as S  # noqa: E402

PLANE_TARGETS = (0.0, 1.0, -1.0, 2.0, -2.0)
CAND_RADIUS = 10.0
PIECE_MIN = 1.0
PIECE_RADII = (0.75, 1.0, 1.5)
WHOLE_PAD = 1.0
FACE_MARGIN = 0.5
WINDOW = {0.32: (2.0, 9.0), 0.5: (2.5, 9.0)}
RING_CLEAR = 1.5
FSIGN = -1.0  # F = exp(FSIGN pi/4 G_2): fixed by the analytic J line (e_sym at rounding level, --selftest prints it)
RC_RADII = np.arange(0.0, 6.0 + 1e-9, 0.02)
RC_AZ = 72
COMBOS = ((0.5, 0.5), (0.5, 0.375), (0.32, 0.3), (0.32, 0.25))
gstar = RD.gstar
jsonable = RD.jsonable


# ----------------------------------------------------------------------------- planes and clusters

def plane_indices(x):
    return [int(np.argmin(np.abs(x - c))) for c in PLANE_TARGETS]


def node_gaps(p6):
    lam = np.linalg.eigvalsh(SD.from6(np.asarray(p6, float)))
    lower, upper = lam[..., 1] - lam[..., 0], lam[..., 2] - lam[..., 1]
    return np.minimum(lower, upper), upper, lam


def clusters(p6, x, delta):
    """The 8-connected clusters of core nodes of a cross-section p6 (N, N, 6) indexed [y, z]."""
    gs = gstar(delta)
    least, upper, _ = node_gaps(p6)
    core = least < gs
    kk = core & (upper < gs)
    lab, n = ndimage.label(core, structure=RD.STRUCT8)
    Yg, Zg = np.meshgrid(x, x, indexing="ij")
    out = []
    for k in range(1, n + 1):
        s = lab == k
        w = gs - least[s]
        out.append(dict(mask=s, n=int(s.sum()), nK=int((kk & s).sum()), yz=np.stack([Yg[s], Zg[s]], -1),
                        centroid=np.array([float((Yg[s] * w).sum() / w.sum()), float((Zg[s] * w).sum() / w.sum())])))
    return out, least, upper


def nearest_node(x, p):
    h = x[1] - x[0]
    return tuple(int(np.clip(np.rint((q - x[0]) / h), 0, len(x) - 1)) for q in p)


def hol_plane(cube, x, xc, yz, r, delta, **kw):
    return RD.holonomy(cube, x, (xc, float(yz[0]), float(yz[1])), (1.0, 0.0, 0.0), r, delta, **kw)


def short(q):
    return dict(cls=q["cls"], element=q.get("element"), valid=q["valid"], least_gap=q.get("least_gap"),
                step=q.get("max_step_deg"), radius=q.get("radius"), reason=q.get("reason"))


# ----------------------------------------------------------------------------- (j) the print of the pieces

def reader_j(p6, x, xc, delta):
    cl, _, _ = clusters(p6, x, delta)
    cube = S.plane_cube(p6)
    out = []
    for c in cl:
        others = [o["yz"] for o in cl if o is not c]
        dmin = float(min(np.min(np.linalg.norm(o - c["centroid"], axis=1)) for o in others)) if others else float("inf")
        circ = []
        for r in PIECE_RADII:
            if r >= dmin:
                circ.append(dict(radius=r, drawn=False))
                continue
            circ.append(dict(drawn=True, **short(hol_plane(cube, x, xc, c["centroid"], r, delta))))
        first = next((q for q in circ if q.get("drawn") and q["valid"]), None)
        out.append(dict(centroid=c["centroid"].tolist(), nodes=c["n"], K_kind_nodes=c["nK"], nearest_other=dmin, circles=circ,
                        holonomy=(dict(element=first["element"], cls=first["cls"], radius=first["radius"]) if first else "NOT RESOLVED")))
    return dict(plane=float(xc), clusters=out)


# ----------------------------------------------------------------------------- (k) the reader of the static row

def reader_k(p6, x, xc, delta, wdelta=None, core_by="kind", enclosure=True, require_class=True):
    """One plane. wdelta: the delta whose window applies (the row's delta). The keyword options are the failing
    inputs of H10: core_by='axis' (the core cluster nearest the axis), enclosure=False, require_class=False."""
    wdelta = delta if wdelta is None else wdelta
    lo, hi = WINDOW[wdelta]
    H = float(x[-1])
    cl, _, _ = clusters(p6, x, delta)
    cube = S.plane_cube(p6)
    cons = [c for c in cl if np.linalg.norm(c["centroid"]) <= CAND_RADIUS]
    res = dict(plane=float(xc), clusters_in_plane=len(cl), clusters_considered=len(cons))
    if not cons:
        res.update(core=None, candidates=[], pieces=0, whole=dict(cls="NOT READ", reason="no cluster"))
        return res
    if core_by == "kind" and max(c["nK"] for c in cons) > 0:
        mk = max(c["nK"] for c in cons)
        tied = [c for c in cons if c["nK"] == mk]
        core = min(tied, key=lambda c: np.linalg.norm(c["centroid"]))
        res["core_rule"] = "most K-kind nodes" + (" (tie broken by the distance to the axis)" if len(tied) > 1 else "")
    else:
        core = min(cons, key=lambda c: np.linalg.norm(c["centroid"]))
        res["core_rule"] = "nearest the axis"
    filled = [ndimage.binary_fill_holes(c["mask"]) for c in cl]
    idx_of = {id(c): k for k, c in enumerate(cl)}
    cnode = nearest_node(x, core["centroid"])
    rings = [c for c in cl if c is not core and filled[idx_of[id(c)]][cnode]]
    res["core"] = dict(centroid=core["centroid"].tolist(), distance_from_axis=float(np.linalg.norm(core["centroid"])),
                       moved=bool(np.linalg.norm(core["centroid"]) > 0.5), nodes=core["n"], K_kind_nodes=core["nK"])
    res["rings"] = [dict(centroid=r["centroid"].tolist(), nodes=r["n"]) for r in rings]
    cands = []
    npieces = 0
    for c in cons:
        if c is core:
            continue
        node = nearest_node(x, c["centroid"])
        enc = any(filled[k][node] for k, o in enumerate(cl) if o is not c)
        dist = float(np.linalg.norm(c["centroid"] - core["centroid"]))
        others = [o["yz"] for o in cl if o is not c]
        dmin = float(min(np.min(np.linalg.norm(o - c["centroid"], axis=1)) for o in others)) if others else float("inf")
        got, circ = None, []
        for r in PIECE_RADII:
            if r >= dmin:
                circ.append(dict(radius=r, drawn=False))
                continue
            q = hol_plane(cube, x, xc, c["centroid"], r, delta)
            circ.append(dict(drawn=True, **short(q)))
            if q["valid"]:
                got = q
                break
        cls = got["cls"] if got else "NOT READ"
        is_piece = (not (enclosure and enc)) and dist >= PIECE_MIN and (cls in ("I", "J", "K") or not require_class)
        ring_d = [float(np.min(np.linalg.norm(c["yz"][:, None, :] - r["yz"][None, :, :], axis=-1))) for r in rings]
        in_window = lo <= dist <= hi
        clear = all(d >= RING_CLEAR for d in ring_d)
        cands.append(dict(centroid=c["centroid"].tolist(), nodes=c["n"], K_kind_nodes=c["nK"], distance_from_core=dist,
                          enclosed=bool(enc), nearest_other=dmin, cls=cls, circles=circ, piece=bool(is_piece),
                          in_window=bool(in_window), ring_distance=ring_d, ring_clear=bool(clear),
                          readable=bool(is_piece and in_window and clear)))
        npieces += int(is_piece)
    res["candidates"] = cands
    res["pieces"] = npieces
    # the whole
    cc = np.mean([c["centroid"] for c in cons], axis=0)
    R = max(float(np.max(np.linalg.norm(c["yz"] - cc, axis=1))) for c in cons) + WHOLE_PAD
    if np.max(np.abs(cc)) + R >= H - FACE_MARGIN:  # "within 0.5" of a face, inclusive (fixed after try 1)
        res["whole"] = dict(center=cc.tolist(), radius=R, cls="NOT READ", reason="circle within 0.5 of the faces")
    else:
        q = hol_plane(cube, x, xc, cc, R, delta)
        res["whole"] = dict(center=cc.tolist(), radius=R, **{k: v for k, v in short(q).items() if k != "radius"})
    return res


def read_planes(m6, x, delta, wdelta=None, **kw):
    """reader (k) on the five planes of a cube (N, N, N, 6)."""
    return [reader_k(np.asarray(m6[i], float), x, float(x[i]), delta, wdelta, **kw) for i in plane_indices(x)]


def word_T(planes, esym_end, esym_seed, end_word="CONVERGED", res_met=True):
    """The word of one row T (S.7): PIECE LEFT, SYMMETRIC HELD, or None (no label) with the reasons."""
    reasons = []
    if end_word != "CONVERGED":
        reasons.append(end_word)
    if not res_met:
        reasons.append("UNRESOLVED")
    np_ = [p["pieces"] for p in planes]
    pieces = [[c for c in p.get("candidates", []) if c["piece"]] for p in planes]
    one = all(n == 1 for n in np_)
    classes = sorted({ps[0]["cls"] for ps in pieces if len(ps) == 1})
    wholes = [p["whole"] for p in planes]
    if any(n >= 2 for n in np_):
        reasons.append("SEVERAL PIECES")
    if any(n == 0 for n in np_) and any(n > 0 for n in np_):
        reasons.append("PIECE IN SOME PLANES")
    if all(n == 0 for n in np_) and not (esym_end <= 0.1 * esym_seed):
        reasons.append("ASYMMETRIC, NO PIECE")
    if one and len(classes) > 1:
        reasons.append("PIECE CLASSES DIFFER")
    if any(n > 0 for n in np_):
        if any(w["cls"] == "NOT READ" for w in wholes):
            reasons.append("WHOLE NOT READ")
        elif not all(w["cls"] == "J" and w.get("valid") for w in wholes):
            reasons.append("WHOLE NOT J")
    if reasons:
        return None, reasons, None
    if one and len(classes) == 1:
        return "PIECE LEFT", [], classes[0]
    if all(n == 0 for n in np_):
        return "SYMMETRIC HELD", [], None
    return None, ["UNCLASSIFIED"], None


# ----------------------------------------------------------------------------- the symmetry defect

def frame_F():
    return SD.rot(1, FSIGN * np.pi / 4)


def esym(m6, sign=None):
    """e_sym over every node of a cube (N, N, N, 6) or a cross-section (N, N, 6); y, z are the axes -3, -2."""
    F = SD.rot(1, (FSIGN if sign is None else sign) * np.pi / 4)
    m6 = np.asarray(m6, float)
    mr = np.swapaxes(np.flip(m6, axis=-3), -3, -2)
    best = 0.0
    n0 = m6.shape[0] if m6.ndim == 4 else 1
    for i in range(n0):
        A = SD.from6(mr[i] if m6.ndim == 4 else mr)
        B = SD.from6(m6[i] if m6.ndim == 4 else m6)
        D = np.einsum("ik,...kl,jl->...ij", F, A, F) - B
        best = max(best, float(np.sqrt((D * D).sum((-1, -2))).max()))
    return best


# ----------------------------------------------------------------------------- (l) the core radius, the band, RES

def gap_profile(p6, x, delta, center=(0.0, 0.0)):
    cube = S.plane_cube(np.asarray(p6, float))
    ph = 2 * np.pi * np.arange(RC_AZ) / RC_AZ
    rr = np.repeat(RC_RADII, RC_AZ)
    pp = np.tile(ph, len(RC_RADII))
    P = np.stack([np.zeros_like(rr), center[0] + rr * np.cos(pp), center[1] + rr * np.sin(pp)], -1)
    v = RD.interp(cube, x, P)
    ok = np.isfinite(v).all(-1)
    g = np.full(len(v), np.nan)
    g[ok], _ = RD.gaps_of(v[ok])
    return g.reshape(len(RC_RADII), RC_AZ).mean(1)  # NaN at a radius whose circle leaves the grid


def _cross(means, k, gs):
    return float(RC_RADII[k - 1] + (gs - means[k - 1]) / (means[k] - means[k - 1]) * (RC_RADII[k] - RC_RADII[k - 1]))


def reader_l(p6, x, delta, center=(0.0, 0.0)):
    gs = gstar(delta)
    means = gap_profile(p6, x, delta, center)
    bad = np.where(~np.isfinite(means))[0]
    if len(bad):
        means = means[:bad[0]]  # the profile ends where a circle leaves the grid
    above = means >= gs
    if not above.any():
        return dict(r_c=None, R_in=None, R_out=None, bands=[], profile=means[::5].tolist())
    k = int(np.argmax(above))
    rc = 0.0 if k == 0 else _cross(means, k, gs)
    bands = []
    j = k
    while True:
        below = np.where(~above[j:])[0]
        if not len(below):
            break
        a = j + int(below[0])
        rin = _cross(means, a, gs)
        back = np.where(above[a:])[0]
        if not len(back):
            bands.append([rin, None])
            break
        b = a + int(back[0])
        bands.append([rin, _cross(means, b, gs)])
        j = b
    R_in = bands[0][0] if bands else None
    R_out = bands[-1][1] if bands else rc
    return dict(r_c=rc, R_in=R_in, R_out=R_out, bands=bands, profile=means[::5].tolist())


def res_met(rc_twin, rc_k, h):
    return bool(rc_twin is not None and rc_k is not None and rc_twin >= h and rc_k >= h)


# ============================================================================= the controls of S.5 (--selftest)

class Ctx:
    """The inputs of a control at one delta and spacing; with dev, the development inputs (delta 0.4, every
    position shifted by 0.13 in y and z), on which the readers were developed."""

    def __init__(self, delta, h, dev=False):
        self.rdelta, self.h, self.dev = delta, h, dev
        self.delta = 0.4 if dev else delta
        self.sh = 0.13 if dev else 0.0
        self.x = S.grid(h)
        self.xc = 0.0

    def p(self, y, z):
        return (y + self.sh, z + self.sh)

    def field(self, fn):
        return S.plane_m6(self.x, fn)

    def tag(self):
        return dict(delta=self.delta, h=self.h, dev=self.dev)


def combos(dev):
    return [Ctx(d, h, dev) for d, h in COMBOS]


def c_h1(dev):
    out = dict(cases=[], failing=[])
    ok, fails, way = True, False, True
    for c in combos(dev):
        for cls in "IJK":
            p6 = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, c.delta, cls, 0.8, c.p(0, 0)))
            cube = S.plane_cube(p6)
            a = short(hol_plane(cube, c.x, 0.0, c.p(0, 0), 3.0, c.delta))
            b = short(hol_plane(cube, c.x, 0.0, c.p(3.0, 0), 1.5, c.delta))
            good = a["valid"] and a["cls"] == cls and b["valid"] and b["cls"] == "1"
            ok &= good
            out["cases"].append(dict(c.tag(), cls=cls, around=a, beside=b, passed=bool(good)))
            f = short(hol_plane(cube, c.x, 0.0, c.p(0, 0), 3.0, c.delta, sign_choice=False))
            ff = not (f["valid"] and f["cls"] == cls)
            fails |= ff
            way &= f["cls"] == "INVALID"
            out["failing"].append(dict(c.tag(), cls=cls, around_without_sign_choice=f, fails=bool(ff)))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(way),
               expected_way="INVALID")
    return out


def c_h5(dev):
    out = dict(cases=[])
    ok, fails, way = True, True, True
    for c in combos(dev):
        p6 = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, c.delta, "J", 0.6, c.p(0, 0)))
        cube = S.plane_cube(p6)
        a = short(hol_plane(cube, c.x, 0.0, c.p(0, 0), 0.3, c.delta))
        f = short(hol_plane(cube, c.x, 0.0, c.p(0, 0), 0.3, c.delta, gap_bound=False))
        ok &= not a["valid"]
        fails &= f["valid"]
        way &= f["valid"] and f["cls"] != "INVALID"
        out["cases"].append(dict(c.tag(), read=a, without_gap_bound=f))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(way),
               expected_way="a class is returned")
    return out


def c_h8(dev):
    out = dict(cases=[])
    ok = True
    for c in combos(dev):
        for s in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            pI, pK = c.p(-s / 2, 0.0), c.p(s / 2, 0.0)
            p6 = c.field(lambda X, Y, Z: S.two_lines_x(X, Y, Z, c.delta, [dict(pos=pI, cls="I", rs=0.6), dict(pos=pK, cls="K", rs=0.6)]))
            cube = S.plane_cube(p6)
            rec = dict(c.tag(), separation=s, circles=[])
            good = True
            for pos, cls in ((pI, "I"), (pK, "K")):
                for r in PIECE_RADII:
                    if r >= s:
                        continue
                    q = short(hol_plane(cube, c.x, 0.0, pos, r, c.delta))
                    rec["circles"].append(dict(piece=cls, **q))
                    if q["cls"] not in (cls, "INVALID"):
                        good = False
                    if s >= 1.5 and r == 0.75 and not (q["valid"] and q["cls"] == cls):
                        good = False
            both = short(hol_plane(cube, c.x, 0.0, c.p(0, 0), s / 2 + 1.5, c.delta))
            rec["around_both"] = both
            if s >= 1.5 and not (both["valid"] and both["cls"] == "J"):
                good = False
            rec["print_j"] = reader_j(p6, c.x, 0.0, c.delta)
            rec["passed"] = bool(good)
            ok &= good
            out["cases"].append(rec)
        p6 = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, c.delta, "J", 0.6, c.p(0, 0)))
        pj = reader_j(p6, c.x, 0.0, c.delta)
        good = len(pj["clusters"]) == 1 and isinstance(pj["clusters"][0]["holonomy"], dict) and pj["clusters"][0]["holonomy"]["cls"] == "J"
        ok &= good
        out["cases"].append(dict(c.tag(), single_J_line=pj, passed=bool(good)))
    fl = []
    for c in combos(dev):
        if c.rdelta != 0.32:
            continue
        pI, pK = c.p(-0.5, 0.0), c.p(0.5, 0.0)
        p6 = c.field(lambda X, Y, Z: S.two_lines_x(X, Y, Z, c.delta, [dict(pos=pI, cls="I", rs=0.6), dict(pos=pK, cls="K", rs=0.6)]))
        f = short(hol_plane(S.plane_cube(p6), c.x, 0.0, pI, 1.5, c.delta))
        fl.append(dict(c.tag(), input="pair 1.0 apart, radius 1.5 about the I piece", read=f, fails=bool(not (f["valid"] and f["cls"] == "I"))))
    out["failing"] = fl
    out.update(passed=bool(ok), failing_input_fails=bool(all(q["fails"] for q in fl)),
               failing_way_as_expected=bool(all(q["read"]["valid"] and q["read"]["cls"] == "J" for q in fl)), expected_way="J, valid")
    return out


H9_RADII = tuple(np.arange(0.5, 6.0 + 1e-9, 0.5))


def h9_profile(cube, c):
    return [dict(r=float(r), **short(hol_plane(cube, c.x, 0.0, c.p(0, 0), r, c.delta))) for r in H9_RADII]


def h9_ok(prof, rstar):
    good = True
    nK = nJ = 0
    for q in prof:
        if not q["valid"]:
            continue
        want = "K" if q["r"] < rstar else "J"
        good &= q["cls"] == want
        nK += q["cls"] == "K"
        nJ += q["cls"] == "J"
    return bool(good and nK > 0 and nJ > 0)


def c_h9(dev):
    out = dict(cases=[], failing=[])
    ok, fails, way = True, True, True
    for c in combos(dev):
        rstar = S.h9_crossing_radius(c.delta)
        p6 = c.field(lambda X, Y, Z: S.h9_M(X, Y - c.sh, Z - c.sh, c.delta))
        prof = h9_profile(S.plane_cube(p6), c)
        g = h9_ok(prof, rstar[0])
        ok &= g
        out["cases"].append(dict(c.tag(), crossing_radius=rstar, profile=prof, reader_k=reader_k(p6, c.x, 0.0, c.delta, c.rdelta), passed=g))
        p6f = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, c.delta, "J", 0.6, c.p(0, 0)))
        prof_f = h9_profile(S.plane_cube(p6f), c)
        gf = h9_ok(prof_f, rstar[0])
        inside = [q["cls"] for q in prof_f if q["r"] < rstar[0] and q["valid"]]
        fails &= not gf
        way &= bool(inside) and all(q == "J" for q in inside)
        out["failing"].append(dict(c.tag(), input="the plain analytic J line", profile=prof_f, fails=bool(not gf)))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(way), expected_way="J inside")
    return out


def seed_esym(c, eps=0.1):
    """e_sym of the tilted seed of S.4 at this delta and spacing (the seed the H10 inputs are read against)."""
    return esym(S.row_seed(c.x, c.delta, "J", eps))


def h10_read(c, p6, eseed, res=True, **kw):
    planes = read_planes(S.plane_cube(p6), c.x, c.delta, c.rdelta, **kw)
    e = esym(p6)
    w, why, pc = word_T(planes, e, eseed, "CONVERGED", res)
    return dict(word=w, piece_class=pc, reasons=why, esym=e, esym_seed=eseed, planes=planes)


def compact(r):
    return dict(word=r["word"], piece_class=r["piece_class"], reasons=r["reasons"], esym=r["esym"],
                pieces=[p["pieces"] for p in r["planes"]], whole=[p["whole"]["cls"] for p in r["planes"]],
                core=[p["core"]["centroid"] if p.get("core") else None for p in r["planes"]],
                candidates=[[(round(q["distance_from_core"], 3), q["cls"], q["enclosed"], q["piece"], q["readable"]) for q in p.get("candidates", [])] for p in r["planes"]])


def c_h10(dev, full=False):
    out = dict(cases=[], failing=[])
    ok, fails, way = True, True, True
    for c in combos(dev):
        d, rd = c.delta, c.rdelta
        rsK, rsI = S.BLEND_K[rd], S.BLEND_I[rd]
        eseed = seed_esym(c)
        out.setdefault("esym_seed", []).append(dict(c.tag(), esym_seed=eseed))
        cases = []
        cases.append(("(1) the field of H9", c.field(lambda X, Y, Z: S.h9_M(X, Y - c.sh, Z - c.sh, d)), ("SYMMETRIC HELD", None)))
        cases.append(("(2) K at (0, 0), I at (0, 3)", c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, c.p(0, 0), c.p(0, 3), rsK, rsI)), ("PIECE LEFT", "I")))
        cases.append(("(3) the J line with a tube at (0, 3)", c.field(lambda X, Y, Z: S.tube_M(X, Y - c.sh, Z - c.sh, d)), (None, None)))
        for eps in (0.1, 0.3):
            cases.append((f"(4) the field of H9 turned, eps {eps}", c.field(lambda X, Y, Z: S.h9_turned_M(X, Y - c.sh, Z - c.sh, d, eps)), (None, None)))
        s5 = 1.5 if rd == 0.32 else 1.0
        cases.append((f"(5) the field of H9 with its core at (0, {s5})", c.field(lambda X, Y, Z: S.h9_M(X, Y - c.sh, Z - c.sh, d, core=(0.0, s5))), (None, None)))
        for name, p6, (ww, wc) in cases:
            r = h10_read(c, p6, eseed)
            g = r["word"] == ww and (wc is None or r["piece_class"] == wc)
            ok &= g
            out["cases"].append(dict(c.tag(), input=name, want=[ww, wc], passed=bool(g), **(r if full else compact(r))))
        # (6) moved cores, read with RES applied, the twin the K line of (2) alone on the axis
        tw = reader_l(c.field(lambda X, Y, Z: S.line_x(X, Y, Z, d, "K", rsK, c.p(0, 0))), c.x, d, c.p(0, 0))
        resm = tw["r_c"] is not None and tw["r_c"] >= c.h
        six = [((0, -0.6), (0, 2.4)), ((0, -1.2), (0, 1.0))] if rd == 0.32 else [((0, -1.6), (0, 1.0))]
        for k6, (pk, pi) in enumerate(six):
            p6 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, c.p(*pk), c.p(*pi), rsK, rsI))
            r = h10_read(c, p6, eseed, res=resm)
            g = r["word"] == "PIECE LEFT" and r["piece_class"] == "I" and resm
            ok &= g
            out["cases"].append(dict(c.tag(), input=f"(6) K at {pk}, I at {pi}", twin_r_c=tw["r_c"], res_met=bool(resm), want=["PIECE LEFT", "I"],
                                     passed=bool(g), **(r if full else compact(r))))
            if (rd == 0.32 and k6 == 1) or rd == 0.5:
                rf = h10_read(c, p6, eseed, res=resm, core_by="axis")
                fl = not (rf["word"] == "PIECE LEFT" and rf["piece_class"] == "I")
                fails &= fl
                way &= rf["word"] == "PIECE LEFT" and rf["piece_class"] == "K"
                out["failing"].append(dict(c.tag(), input=f"(6) K at {pk}, I at {pi}, the core cluster nearest the axis", fails=bool(fl), **compact(rf)))
            if rd == 0.32:
                rr = reader_l(p6, c.x, d, (0.0, 0.0))
                fl = not (rr["r_c"] is not None and rr["r_c"] >= c.h)
                fails &= fl
                way &= fl
                out["failing"].append(dict(c.tag(), input=f"(6) K at {pk}, I at {pi}, RES read on the row about the box axis", r_c=rr["r_c"],
                                           res="met" if not fl else "UNRESOLVED", fails=bool(fl)))
        # failing inputs of (3) and (5)
        p6 = c.field(lambda X, Y, Z: S.tube_M(X, Y - c.sh, Z - c.sh, d))
        rf = h10_read(c, p6, eseed, require_class=False)
        fl = rf["word"] is not None
        fails &= fl
        way &= rf["word"] == "PIECE LEFT"
        out["failing"].append(dict(c.tag(), input="(3) with a piece counted on its offset alone", fails=bool(fl), **compact(rf)))
        p6 = c.field(lambda X, Y, Z: S.h9_M(X, Y - c.sh, Z - c.sh, d, core=(0.0, s5)))
        rf = h10_read(c, p6, eseed, core_by="axis", enclosure=False)
        fl = rf["word"] is not None
        fails &= fl
        way &= rf["word"] == "PIECE LEFT" and rf["piece_class"] == "K"
        out["failing"].append(dict(c.tag(), input="(5) with the core cluster nearest the axis and no enclosure test", fails=bool(fl), **compact(rf)))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(way),
               expected_way="(3) PIECE LEFT; (5) PIECE LEFT, K; (6) PIECE LEFT, K and UNRESOLVED")
    return out


def c_h10w(dev):
    out = dict(cases=[])
    ok = True
    for c in combos(dev):
        d, rd = c.delta, c.rdelta
        rsK, rsI = S.BLEND_K[rd], S.BLEND_I[rd]
        eseed = seed_esym(c)
        lo, hi = WINDOW[rd]
        for s in np.arange(1.0, 10.5 + 1e-9, 0.5):
            p6 = c.field(lambda X, Y, Z: S.k_and_i(X, Y, Z, d, c.p(0, 0), c.p(0, s), rsK, rsI))
            r = h10_read(c, p6, eseed)
            inside = lo - 1e-9 <= s <= hi + 1e-9
            g = (r["word"] == "PIECE LEFT" and r["piece_class"] == "I") if inside else (r["word"] is None)
            ok &= g
            out["cases"].append(dict(c.tag(), s=float(s), want="PIECE LEFT, I" if inside else "no label", passed=bool(g), **compact(r)))
    out.update(passed=bool(ok), failing_input_fails=None, failing_way_as_expected=None, expected_way="(the plan names no failing input)")
    return out


def closed_rc(delta, cls, rs=0.6):
    """The radius at which the least gap of the analytic line reaches g* (the continuum field)."""
    r = np.linspace(0.0, 6.0, 600001)
    lam = np.sort(SD.blend(delta, SD.AXIS[cls], SD.weight(r, rs)), -1)
    g = np.minimum(lam[:, 1] - lam[:, 0], lam[:, 2] - lam[:, 1])
    k = int(np.argmax(g >= gstar(delta)))
    return float(r[k])


def c_rc(dev):
    out = dict(cases=[], failing=[])
    ok, fails = True, False
    for c in combos(dev):
        for cls in "IK":
            p6 = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, c.delta, cls, 0.6, c.p(0, 0)))
            rl = reader_l(p6, c.x, c.delta, c.p(0, 0))
            cf = closed_rc(c.delta, cls)
            checked = cf >= c.h
            err = (rl["r_c"] - cf) / cf if rl["r_c"] is not None else None
            g = (not checked) or (err is not None and abs(err) <= 0.08)
            ok &= g
            out["cases"].append(dict(c.tag(), cls=cls, r_c=rl["r_c"], closed_form=cf, rel_error=err, checked=bool(checked), passed=bool(g)))
            least, _, _ = node_gaps(p6)
            j0 = int(np.argmin(np.abs(c.x - c.p(0, 0)[0])))
            k0 = int(np.argmin(np.abs(c.x - c.p(0, 0)[1])))
            row = least[j0:, k0]
            jj = int(np.argmax(row >= gstar(c.delta)))
            rn = float(c.x[j0 + jj] - c.x[j0])
            ef = (rn - cf) / cf
            ff = checked and abs(ef) > 0.08
            fails |= ff
            out["failing"].append(dict(c.tag(), cls=cls, first_node_radius=rn, closed_form=cf, rel_error=ef, checked=bool(checked), fails=bool(ff)))
    out.update(passed=bool(ok), failing_input_fails=bool(fails), failing_way_as_expected=bool(fails), expected_way="off by up to 60 percent")
    return out


def c_esym_line(dev):
    """A print, not a control of the plan: e_sym of the analytic J line (both signs of F) and of the tilted seeds."""
    out = dict(cases=[])
    for c in combos(dev):
        p6 = c.field(lambda X, Y, Z: S.line_x(X, Y, Z, c.delta, "J", 0.6))
        out["cases"].append(dict(c.tag(), J_line_minus=esym(p6, -1.0), J_line_plus=esym(p6, 1.0)))
    return out


CONTROLS = dict(H1=c_h1, H5=c_h5, H8=c_h8, H9=c_h9, H10=c_h10, H10W=c_h10w, RC=c_rc, ESYM=c_esym_line)


def selftest(a):
    names = a.only or [k for k in CONTROLS]
    res = {}
    for n in names:
        t0 = time.time()
        r = CONTROLS[n](a.dev)
        res[n] = r
        print(n, "met" if r.get("passed") else ("print" if "passed" not in r else "NOT MET"), "| failing input fails:", r.get("failing_input_fails"),
              "| as expected:", r.get("failing_way_as_expected"), "| %.1f s" % (time.time() - t0), flush=True)
    res["summary"] = {n: dict(passed=res[n].get("passed"), failing_input_fails=res[n].get("failing_input_fails"),
                              failing_way_as_expected=res[n].get("failing_way_as_expected")) for n in names}
    res["dev"] = bool(a.dev)
    if a.out:
        Path(a.out).write_text(json.dumps(jsonable(res), indent=1) + "\n")


# ============================================================================= the reads of a row

def read_row_end(m6, x, delta, wdelta=None):
    """The reads of one ended row: reader (k) on the five planes, (l) about the axis and about the core cluster's
    centroid in the plane x = 0, print (j) on the planes nearest +-2, e_sym."""
    i0 = int(np.argmin(np.abs(x)))
    out = dict(planes=[float(x[i]) for i in plane_indices(x)])
    out["reader_k"] = read_planes(m6, x, delta, wdelta)
    out["esym"] = esym(m6)
    out["l_axis"] = reader_l(m6[i0], x, delta, (0.0, 0.0))
    core0 = out["reader_k"][0].get("core")
    if core0 is not None:
        out["l_core"] = dict(center=core0["centroid"], **reader_l(m6[i0], x, delta, tuple(core0["centroid"])))
    out["print_j"] = [reader_j(np.asarray(m6[plane_indices(x)[k]], float), x, out["planes"][k], delta) for k in (3, 4)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dev", action="store_true", help="the development inputs (delta 0.4, positions shifted by 0.13)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        selftest(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
