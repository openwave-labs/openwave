"""M5.61 (part A of M5.62): object charges of the instrument of record on stored states.

Plan: tasks/m5_61_task_details.md (§§ 1 to 8, frozen). Fixed fields only: no relaxation.

THE INSTRUMENT (plan § 1). lambda_1 >= lambda_2 >= lambda_3 the eigenvalues of M at a node,
g12 = lambda_1 - lambda_2, n its unit eigenvector (sign-free). The dual curvature of the
oriented long axis and a charge (equation (1)):
    E_k = 1/2 eps_kij n . (d_i n x d_j n),      Q[S] = (1/4 pi) closed-surface flux of E
THE EXACT LATTICE DEGREE (primary, equation (2)): each lattice face split into two triangles
along one fixed diagonal, shared by the two cells on either side:
    Omega(a, b, c) = 2 atan2(a . (b x c), 1 + a.b + b.c + c.a),   Q_h[S] = (1/4 pi) sum Omega
    (face_fluxes, cell_degree, box_degree). It telescopes: the degree of a cell union's
    boundary is the sum of its cells' degrees.
THE OBJECTS (object_read): low-gap set g12 < 0.2 on the inner nodes (two layers in from each
face), 26-components of at least 4 nodes; boxes: (i) extent dilated by ceil(2/h), dropped if
reaching the two outer layers; (ii) merge until separated by at least one node; (iii) cut at
every node plane (z, then x, then y) whose cross-section has g12 >= 0.2 everywhere; a piece
with no low-gap node strictly inside is dropped; (iv) point objects: exterior cells with a
nonzero exact degree; a point cell touching a box grows that box (at most three passes).
THE LIFT AND THE ANCHOR (lift_prim, anchor): maximum spanning tree on |n_i . n_j| over
exterior links (Prim's order) from the top-face node nearest the axis; A_top: the mean n_z of
the four top-face nodes nearest the axis is positive; A_bot: the same on the bottom face.
sigma = sign of (top-pole mean n) . (bottom-pole mean n).
THE READS (equation (3)):
    M2 = sum_i q_i <r^2>_i,   S = sum_i |q_i| <r^2>_i,   p_z = sum_i q_i <z>_i
    rho(r): each q_i spread evenly over its low-gap nodes, radial bins of width h (radial_profile)
THE SYMMETRY IDENTITY (equation (4); read by inv_dev (V2) and by the object map of object_read (V4)):
    M(-x) = M(x) and n(-x) = sigma n(x)  =>  rho(-x) = -sigma rho(x)

Printed beside (never a word): the per-cell degree with the lift extended into the boxes;
the record's readers on orient_v1 (mermin_B of m5_21_4_a_pair.py, the census cube profile,
inversion-symmetric cubes, the volume moment); every read at g12 < 0.1.

Modes:
  --selftest [--try N]   the controls C1 to C9 on synthetic fields (no stored file opened)
  --read [--try N]       V1 to V7 and R1 to R6 on the twelve stored states (needs C1 to C9 met)
  --summary              the words, the score, the summary JSON and the plots
Out: ../checkpoints/m5_62/a/ (controls, per-state reads, end files; local),
     ../data/m5_61_summary.json, ../plots/m5_61_*.png (tracked).
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import glob  # noqa: E402
import heapq  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
DATA = os.path.join(RES, "data")
PLOTS = os.path.join(RES, "plots")
KDIR = os.path.join(RES, "checkpoints", "m5_62", "a")


def _load(name, fname):
    sp = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


INS = _load("ins", "m5_21_2b_a_instrument.py")
PAIR = _load("pair", "m5_21_4_a_pair.py")
SEEDS = _load("seeds", "m5_22_a_seeds.py")
CENSUS = _load("census", "m5_22_b_census.py")

THR = 0.2            # the low-gap threshold of § 1
THR_LOW = 0.1        # R6, printed beside
MIN_COMP = 4         # the record's component filter
BAND = 0.01          # ZERO when |M2| <= BAND * S (the plan's choice, § 3)
INT_TOL = 1e-6       # V6: every degree within 1e-6 of an integer
V1_TOL = 1e-6        # V1, the shell
V2_TOL = 1e-4        # V2, inversion
NZ_CELL = 1e-6       # a cell degree is nonzero above this
DELTA = 0.3
L_BOX = 48.0
FOURPI = 4.0 * math.pi

# The twelve stored states of § 3, in the order of the table.
STATES = [
    dict(tag="P-1_plane_sc6_n48_pinned_d0.3", kind="census", role="neutral", use="word"),
    dict(tag="P-1_plane_sc6_n32_pinned_d0.3", kind="census", role="neutral", use="word"),
    dict(tag="P-1_plane_sc6_n32_pinned_d0.2", kind="census", role="neutral", use="printed: the delta trend"),
    dict(tag="P-1_plane_sc6_n32_pinned_d0.1", kind="census", role="neutral", use="printed: the delta trend"),
    dict(tag="P-1_plane_sc6_n32_pinned_d0.3_prt", kind="census", role="neutral", use="printed: the returned state"),
    dict(tag="P-0.5_plane_sc6_n48_pinned_d0.3_ext", kind="census", role="charged", use="word"),
    dict(tag="P-0.5_plane_sc6_n48_pinned_d0.3", kind="census", role="charged", use="printed beside"),
    dict(tag="P-0.5_plane_sc6_n32_pinned_d0.3", kind="census", role="charged", use="word"),
    dict(tag="t11lad_A_n48_d0.3", kind="ladder", role="lepton", use="word: the known-answer control"),
    dict(tag="t11lad_A_n32_d0.3", kind="ladder", role="lepton", use="word: the known-answer control"),
    dict(tag="E-0.5_plane_sc6_n48_pinned_d0.3", kind="census", role="lepton", use="printed beside"),
    dict(tag="E-0.5_plane_sc6_n32_pinned_d0.3", kind="census", role="lepton", use="printed beside"),
]
SEED_SIGMA = {"neutral": 1, "charged": -1, "lepton": -1}


# ================= grid, eigen-field =================
def node_coords(n, h):
    return (np.arange(n) - (n - 1) / 2.0) * h


def eig_field(M):
    lam, vec = np.linalg.eigh(np.asarray(M, dtype=np.float64))
    return lam[..., 2] - lam[..., 1], vec[..., :, 2].copy()


# ================= the exact lattice degree (equation (2)) =================
def _omega(a, b, c):
    num = np.einsum("...i,...i->...", a, np.cross(b, c))
    den = (1.0 + np.einsum("...i,...i->...", a, b) + np.einsum("...i,...i->...", b, c)
           + np.einsum("...i,...i->...", c, a))
    return 2.0 * np.arctan2(num, den)


def face_fluxes(V):
    """solid angle of every lattice face, oriented along +x, +y, +z; the diagonal p00-p11 of
    each face is fixed, so both cells beside a face use the same two triangles."""
    # x-faces at plane i, local (u, v) = (y, z)
    p00, p10, p11, p01 = V[:, :-1, :-1], V[:, 1:, :-1], V[:, 1:, 1:], V[:, :-1, 1:]
    Fx = _omega(p00, p10, p11) + _omega(p00, p11, p01)
    # y-faces at plane j, local (u, v) = (z, x)
    p00, p10, p11, p01 = V[:-1, :, :-1], V[:-1, :, 1:], V[1:, :, 1:], V[1:, :, :-1]
    Fy = _omega(p00, p10, p11) + _omega(p00, p11, p01)
    # z-faces at plane k, local (u, v) = (x, y)
    p00, p10, p11, p01 = V[:-1, :-1, :], V[1:, :-1, :], V[1:, 1:, :], V[:-1, 1:, :]
    Fz = _omega(p00, p10, p11) + _omega(p00, p11, p01)
    return Fx, Fy, Fz


def cell_degree(F):
    Fx, Fy, Fz = F
    D = (Fx[1:] - Fx[:-1]) + (Fy[:, 1:] - Fy[:, :-1]) + (Fz[:, :, 1:] - Fz[:, :, :-1])
    return D / FOURPI


def box_degree(F, b):
    """Q_h on the boundary of the node box b = (x0, x1, y0, y1, z0, z1), inclusive."""
    Fx, Fy, Fz = F
    x0, x1, y0, y1, z0, z1 = b
    s = Fx[x1, y0:y1, z0:z1].sum() - Fx[x0, y0:y1, z0:z1].sum()
    s += Fy[x0:x1, y1, z0:z1].sum() - Fy[x0:x1, y0, z0:z1].sum()
    s += Fz[x0:x1, y0:y1, z1].sum() - Fz[x0:x1, y0:y1, z0].sum()
    return float(s / FOURPI)


# ================= the lift (maximum spanning tree, Prim's order) =================
def lift_prim(nh, allowed, root=None, tree_mask=None, sgn_init=None):
    """signs s with s_v = s_u sgn(n_u . n_v) along a maximum spanning tree on |n_u . n_v| over
    links whose two nodes are allowed. Start: one root (sign +1), or a given tree with signs."""
    n = nh.shape[0]
    N = n ** 3
    f = nh.reshape(N, 3)
    strides = (n * n, n, 1)
    dots = []
    for s in strides:
        d = np.zeros(N)
        d[:N - s] = np.einsum("ij,ij->i", f[:N - s], f[s:])
        dots.append(d.tolist())
    al = allowed.reshape(N).tolist()
    intree = bytearray(N)
    sgn = [0] * N
    heap = []
    nn = n * n

    def push(u):
        i, rem = divmod(u, nn)
        j, k = divmod(rem, n)
        cs = (i, j, k)
        for ax in range(3):
            st = strides[ax]
            c = cs[ax]
            if c + 1 < n:
                v = u + st
                if al[v] and not intree[v]:
                    d = dots[ax][u]
                    heapq.heappush(heap, (-abs(d), v, u, d))
            if c > 0:
                v = u - st
                if al[v] and not intree[v]:
                    d = dots[ax][v]
                    heapq.heappush(heap, (-abs(d), v, u, d))

    if tree_mask is None:
        intree[root] = 1
        sgn[root] = 1
        push(root)
    else:
        tm = tree_mask.reshape(N)
        si = sgn_init.reshape(N)
        for u in np.flatnonzero(tm).tolist():
            intree[u] = 1
            sgn[u] = int(si[u])
        for u in np.flatnonzero(tm).tolist():
            push(u)
    while heap:
        _, v, u, d = heapq.heappop(heap)
        if intree[v]:
            continue
        intree[v] = 1
        sgn[v] = sgn[u] * (1 if d >= 0.0 else -1)
        push(v)
    return (np.array(sgn, dtype=np.int8).reshape(n, n, n),
            np.frombuffer(bytes(intree), dtype=np.uint8).astype(bool).reshape(n, n, n))


def pole_nodes(n, top):
    a, b = n // 2 - 1, n // 2
    k = n - 1 if top else 0
    return [(a, a, k), (a, b, k), (b, a, k), (b, b, k)]


def pole_mean(V, n, top):
    return np.mean([V[p] for p in pole_nodes(n, top)], axis=0)


def anchor_sign(V, n, top=True):
    """+1 or -1: the global sign that makes the pole mean of n_z positive."""
    return 1 if pole_mean(V, n, top)[2] > 0.0 else -1


# ================= boxes (§ 1 steps (i) to (iii)) =================
def _reaches_outer(b, n):
    return min(b[0], b[2], b[4]) < 2 or max(b[1], b[3], b[5]) > n - 3


def _separated(a, b):
    for ax in range(3):
        if b[2 * ax] >= a[2 * ax + 1] + 2 or a[2 * ax] >= b[2 * ax + 1] + 2:
            return True
    return False


def _bbox(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]),
            min(a[4], b[4]), max(a[5], b[5]))


def merge_boxes(boxes, n, grown=None):
    """step (ii). With `grown` given (the redo after a point cell grew a box), only pairs that
    involve a grown box (or a box merged from one) are merged; pieces that share a cut plane
    are not merged again."""
    boxes = sorted(set(boxes))
    g = None if grown is None else set(grown)
    while True:
        hit = None
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if g is not None and boxes[i] not in g and boxes[j] not in g:
                    continue
                if not _separated(boxes[i], boxes[j]):
                    hit = (i, j)
                    break
            if hit:
                break
        if hit is None:
            return boxes
        i, j = hit
        m = _bbox(boxes[i], boxes[j])
        rest = [b for t, b in enumerate(boxes) if t not in (i, j)]
        if not _reaches_outer(m, n):
            rest.append(m)
            if g is not None:
                g.add(m)
        boxes = sorted(set(rest))


def _has_low_strict(b, low):
    return bool(low[b[0] + 1:b[1], b[2] + 1:b[3], b[4] + 1:b[5]].any())


def cut_boxes(boxes, g, thr, low):
    """step (iii): cut at every node plane perpendicular to z whose cross-section has
    g12 >= thr on every node, then each piece along x, then along y."""
    pieces = list(boxes)
    for ax in (2, 0, 1):
        new = []
        for b in pieces:
            sub = g[b[0]:b[1] + 1, b[2]:b[3] + 1, b[4]:b[5] + 1] >= thr
            other = tuple(a for a in range(3) if a != ax)
            ok = sub.all(axis=other)
            lo, hi = b[2 * ax], b[2 * ax + 1]
            cuts = sorted({lo, hi} | {lo + t for t in np.flatnonzero(ok).tolist()})
            for a_, b_ in zip(cuts[:-1], cuts[1:]):
                p = list(b)
                p[2 * ax], p[2 * ax + 1] = a_, b_
                p = tuple(p)
                if _has_low_strict(p, low):
                    new.append(p)
        pieces = new
    return sorted(set(pieces))


def strict_mask(boxes, n):
    m = np.zeros((n, n, n), dtype=bool)
    for b in boxes:
        m[b[0] + 1:b[1], b[2] + 1:b[3], b[4] + 1:b[5]] = True
    return m


def cells_in_boxes(boxes, n):
    m = np.zeros((n - 1,) * 3, dtype=bool)
    for b in boxes:
        m[b[0]:b[1], b[2]:b[3], b[4]:b[5]] = True
    return m


def _cell_touches(c, b):
    for ax in range(3):
        if c[ax] + 1 < b[2 * ax] or c[ax] > b[2 * ax + 1]:
            return False
    return True


# ================= V5, the holonomy (lift-free) =================
def _square_loop(c1, c2, d):
    """node index pairs of a square loop of half-side d (an integer + 0.5) about the cell
    center (c1, c2) (half-integers), in order around the loop."""
    lo1, hi1 = int(round(c1 - d)), int(round(c1 + d))
    lo2, hi2 = int(round(c2 - d)), int(round(c2 + d))
    pts = [(a, lo2) for a in range(lo1, hi1)]
    pts += [(hi1, b) for b in range(lo2, hi2)]
    pts += [(a, hi2) for a in range(hi1, lo1, -1)]
    pts += [(lo1, b) for b in range(hi2, lo2, -1)]
    return pts


def _loop_read(nh, nodes):
    prod, mind = 1, 2.0
    for t in range(len(nodes)):
        a, b = nodes[t], nodes[(t + 1) % len(nodes)]
        d = float(np.dot(nh[a], nh[b]))
        mind = min(mind, abs(d))
        prod *= 1 if d >= 0.0 else -1
    return prod, mind


def _nearest_centers(v):
    """the cell centers (half-integers) nearest the index coordinate v; a tie gives both."""
    f = math.floor(v)
    if abs(v - f) < 1e-9:
        return [f - 0.5, f + 0.5]
    return [f + 0.5]


def _axis_loops(nh, n, z0, z1):
    """loops centered on the axis in x-y node planes at three heights of the z-index range
    [z0, z1] (the node planes nearest 1/4, 1/2 and 3/4 of it)."""
    heights = sorted({int(round(z0 + f * (z1 - z0))) for f in (0.25, 0.5, 0.75)})
    cc = (n - 1) / 2.0
    loops = []
    for k in heights:
        for d in (1.5, 2.5):
            pts = _square_loop(cc, cc, d)
            if min(min(p) for p in pts) < 0 or max(max(p) for p in pts) > n - 1:
                continue
            nodes = [(p[0], p[1], k) for p in pts]
            pr, md = _loop_read(nh, nodes)
            loops.append(dict(kind="axis", plane_z=k, center=[cc, cc], half_side=d, holonomy=pr, min_dot=md))
    return loops


def _classify(loops):
    if not loops or min(lp["min_dot"] for lp in loops) < 0.5:
        return "unread"
    if all(lp["holonomy"] == 1 for lp in loops):
        return "INTEGER"
    if all(lp["holonomy"] == -1 for lp in loops):
        return "HALF"
    return "MIXED"


def axis_segment_holonomy(nh, n, tilt=0.1):
    """the holonomy about the seeds' axis segment (C8), where no low-gap component marks it:
    the segment is the z range of the inner nodes on the four axis-nearest node columns where
    n tilts from the z axis by more than `tilt` (the length of its x-y part); loops as for an
    axis component."""
    a, b = n // 2 - 1, n // 2 + 1
    t = np.sqrt(nh[a:b, a:b, :, 0] ** 2 + nh[a:b, a:b, :, 1] ** 2).max(axis=(0, 1))
    ks = np.flatnonzero(t[2:n - 2] > tilt) + 2
    if len(ks) == 0:
        return dict(cls="no segment", loops=[], z_range=None)
    z0, z1 = int(ks.min()), int(ks.max())
    loops = _axis_loops(nh, n, z0, z1)
    return dict(cls=_classify(loops), loops=loops, z_range=[z0, z1],
                min_dot=(min(lp["min_dot"] for lp in loops) if loops else None))


def holonomy(nh, comp, n):
    """§ 2 V5. comp: (k, 3) node indices of one component."""
    axis_cols = {n // 2 - 1, n // 2}
    on_axis = bool(np.any(np.isin(comp[:, 0], list(axis_cols)) & np.isin(comp[:, 1], list(axis_cols))))
    loops = []
    if on_axis:
        z0, z1 = int(comp[:, 2].min()), int(comp[:, 2].max())
        loops = _axis_loops(nh, n, z0, z1)
    else:
        for j in (n // 2 - 1, n // 2):
            sel = comp[comp[:, 1] == j]
            for side in (1, -1):
                ss = sel[(sel[:, 0] - (n - 1) / 2.0) * side > 0]
                if len(ss) == 0:
                    continue
                mx, mz = float(ss[:, 0].mean()), float(ss[:, 2].mean())
                for cx in _nearest_centers(mx):
                    for cz in _nearest_centers(mz):
                        for d in (1.5, 2.5):
                            pts = _square_loop(cx, cz, d)
                            if min(min(p) for p in pts) < 0 or max(max(p) for p in pts) > n - 1:
                                continue
                            nodes = [(p[0], j, p[1]) for p in pts]
                            pr, md = _loop_read(nh, nodes)
                            loops.append(dict(kind="in-plane", plane_y=j, center=[cx, cz], half_side=d,
                                              holonomy=pr, min_dot=md))
    cls = _classify(loops)
    return dict(on_axis=on_axis, cls=cls, n_loops=len(loops),
                min_dot=(min(lp["min_dot"] for lp in loops) if loops else None), loops=loops)


# ================= the object reader (§ 1) =================
def _cell_r(c, n, h):
    x = node_coords(n, h)
    cc = [(x[c[a]] + x[c[a] + 1]) / 2.0 for a in range(3)]
    return cc


def object_read(M=None, h=1.0, thr=THR, point_objects=True, cut=True, flip_before_anchor=False,
                anchor=True, eig=None, want_full=True):
    """the reads of § 1 and the validity reads V4 to V6 on one fixed field.
    Returns charges under A_top (q) with the factor to A_bot (bot_factor)."""
    g, nh = eig if eig is not None else eig_field(M)
    n = g.shape[0]
    assert n % 2 == 0
    x = node_coords(n, h)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R2 = X * X + Y * Y + Z * Z
    RHO = np.sqrt(X * X + Y * Y)
    inner = np.zeros((n, n, n), dtype=bool)
    inner[2:n - 2, 2:n - 2, 2:n - 2] = True
    low = (g < thr) & inner
    lab, nlab = ndimage.label(low, structure=np.ones((3, 3, 3), int))
    comps = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        idx = np.argwhere(lab[sl] == k) + np.array([s.start for s in sl])
        if len(idx) >= MIN_COMP:
            comps.append(idx)
    comps.sort(key=lambda c: tuple(c.min(axis=0)))
    dil = int(math.ceil(2.0 / h))
    steps = {}
    # (i)
    b_i, dropped_i = [], []
    for c in comps:
        lo, hi = c.min(axis=0) - dil, c.max(axis=0) + dil
        b = (int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))
        (dropped_i if _reaches_outer(b, n) else b_i).append(b)
    steps["i"] = sorted(set(b_i))
    steps["i_dropped"] = dropped_i
    # (ii)
    b_ii = merge_boxes(b_i, n)
    steps["ii"] = b_ii
    # (iii)
    boxes = cut_boxes(b_ii, g, thr, low) if cut else list(b_ii)
    steps["iii"] = boxes
    # (iv) with the lift
    passes = []
    no_valid = False
    root_node = (n // 2 - 1, n // 2 - 1, n - 1)
    for p in range(1, 4):
        ext = ~strict_mask(boxes, n)
        root = int(np.ravel_multi_index(root_node, (n, n, n)))
        sgn, reached = lift_prim(nh, ext, root=root)
        V = nh * sgn[..., None]
        unreached = int((ext & ~reached).sum())
        if flip_before_anchor:
            V = -V
        raw_factor = 1
        if anchor:
            raw_factor = anchor_sign(V, n, top=True)
            V = V * raw_factor
        F = face_fluxes(V)
        D = cell_degree(F)
        ecell = np.zeros((n - 1,) * 3, dtype=bool)
        ecell[2:n - 3, 2:n - 3, 2:n - 3] = True
        ecell &= ~cells_in_boxes(boxes, n)
        pts = [tuple(int(t) for t in c) for c in np.argwhere(ecell & (np.abs(D) > NZ_CELL))]
        touch = [(c, b) for c in pts for b in boxes if _cell_touches(c, b)]
        passes.append(dict(boxes=list(boxes), points=pts, touching=len(touch)))
        if not touch or not point_objects:
            break
        if p == 3:
            no_valid = True
            break
        grown = set()
        nb = list(boxes)
        for c, b in touch:
            cb = (c[0], c[0] + 1, c[1], c[1] + 1, c[2], c[2] + 1)
            if b in nb:
                nb.remove(b)
                grown.discard(b)
            nbb = _bbox(b, cb)
            # a box touched twice keeps growing
            for q in list(nb):
                if q in grown and _cell_touches(c, q):
                    nb.remove(q)
                    grown.discard(q)
                    nbb = _bbox(nbb, q)
            nb.append(nbb)
            grown.add(nbb)
        boxes = merge_boxes(nb, n, grown=grown)
    steps["iv"] = list(boxes)
    if not point_objects:
        pts = []
    # objects
    objs = []
    for b in boxes:
        sel = np.zeros((n, n, n), dtype=bool)
        sel[b[0]:b[1] + 1, b[2]:b[3] + 1, b[4]:b[5] + 1] = True
        sel &= (g < thr)
        q = box_degree(F, b)
        r2 = R2[sel]
        objs.append(dict(kind="box", box=list(b), q=q, n_low=int(sel.sum()),
                         r2=float(r2.mean()) if r2.size else None, z=float(Z[sel].mean()) if r2.size else None,
                         r2_min=float(r2.min()) if r2.size else None, r2_max=float(r2.max()) if r2.size else None))
    for c in pts:
        cc = _cell_r(c, n, h)
        rr = cc[0] ** 2 + cc[1] ** 2 + cc[2] ** 2
        objs.append(dict(kind="point", cell=list(c), q=float(D[c]), n_low=0, r2=rr, z=cc[2], r2_min=rr, r2_max=rr))
    q_tot = box_degree(F, (2, n - 3, 2, n - 3, 2, n - 3))
    q_sum = float(sum(o["q"] for o in objs))
    q_rest = q_tot - q_sum
    # sigma and the anchor factor
    mt, mb = pole_mean(V, n, True), pole_mean(V, n, False)
    sigma = 1 if float(np.dot(mt, mb)) > 0.0 else -1
    bot_factor = 1 if mb[2] > 0.0 else -1
    # V6: conflicts, surface gaps, face distance, integers
    conflicts = 0
    for ax in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, n - 1)
        sl1[ax] = slice(1, n)
        sl0, sl1 = tuple(sl0), tuple(sl1)
        both = ext[sl0] & ext[sl1] & (g[sl0] >= thr) & (g[sl1] >= thr)
        dd = np.einsum("...a,...a->...", V[sl0], V[sl1])
        conflicts += int((both & (dd < 0.0)).sum())
    surf_gaps = []
    for o in objs:
        if o["kind"] == "box":
            b = o["box"]
        else:
            c = o["cell"]
            b = [c[0], c[0] + 1, c[1], c[1] + 1, c[2], c[2] + 1]
        sub = g[b[0]:b[1] + 1, b[2]:b[3] + 1, b[4]:b[5] + 1]
        shell = np.ones(sub.shape, dtype=bool)
        if min(sub.shape) > 2:
            shell[1:-1, 1:-1, 1:-1] = False
        surf_gaps.append(float(sub[shell].min()))
    face_dist = min([min(o["box"][0], o["box"][2], o["box"][4], n - 1 - o["box"][1], n - 1 - o["box"][3],
                         n - 1 - o["box"][5]) for o in objs if o["kind"] == "box"] or [None]) \
        if any(o["kind"] == "box" for o in objs) else None
    int_dist = max([abs(v - round(v)) for v in [q_tot] + [o["q"] for o in objs]])
    v6 = dict(conflicts=conflicts, unreached=unreached, min_surface_gap=(min(surf_gaps) if surf_gaps else None),
              min_face_distance=face_dist, max_int_distance=int_dist, q_rest=q_rest, no_valid_surfaces=no_valid)
    v6["pass"] = bool(conflicts == 0 and unreached == 0 and (not surf_gaps or min(surf_gaps) >= thr)
                      and (face_dist is None or face_dist >= 2) and int_dist <= INT_TOL
                      and abs(q_rest) <= INT_TOL and not no_valid)
    # Q_h is an integer on a closed surface: the charges entering (3) are the nearest integers
    # of the exact degrees when they lie within INT_TOL of one (raw values kept as q_raw)
    for o in objs:
        o["q_raw"] = o["q"]
        if abs(o["q"] - round(o["q"])) <= INT_TOL:
            o["q"] = float(int(round(o["q"])))
    q_tot_raw = q_tot
    if abs(q_tot - round(q_tot)) <= INT_TOL:
        q_tot = float(int(round(q_tot)))
    # equation (3)
    M2 = float(sum(o["q"] * o["r2"] for o in objs))
    S = float(sum(abs(o["q"]) * o["r2"] for o in objs))
    pz = float(sum(o["q"] * o["z"] for o in objs))
    # V4: inversion maps the objects to themselves
    bset = {tuple(o["box"]) for o in objs if o["kind"] == "box"}
    pset = {tuple(o["cell"]) for o in objs if o["kind"] == "point"}
    inv_b = {(n - 1 - b[1], n - 1 - b[0], n - 1 - b[3], n - 1 - b[2], n - 1 - b[5], n - 1 - b[4]) for b in bset}
    inv_p = {(n - 2 - c[0], n - 2 - c[1], n - 2 - c[2]) for c in pset}
    v4_inv = bool(inv_b == bset and inv_p == pset)
    # V5 per component, and whether it is left in the exterior
    smask = strict_mask(boxes, n)
    comp_info = []
    for c in comps:
        ci = tuple(c.T)
        hol = holonomy(nh, c, n)
        comp_info.append(dict(
            n_nodes=int(len(c)), r2=float(R2[ci].mean()), z=float(Z[ci].mean()),
            rho_min=float(RHO[ci].min()), rho_max=float(RHO[ci].max()),
            z_min=float(Z[ci].min()), z_max=float(Z[ci].max()), min_gap=float(g[ci].min()),
            boxed=bool(smask[ci].all()), holonomy=hol["cls"], holonomy_min_dot=hol["min_dot"],
            holonomy_on_axis=hol["on_axis"], holonomy_loops=hol["loops"]))
    v5_block = any((not ci["boxed"]) and ci["holonomy"] in ("HALF", "MIXED") for ci in comp_info)
    out = dict(n=n, h=h, thr=thr, n_components=len(comps), components=comp_info, steps=steps, passes=passes,
               objects=objs, n_box=len(bset), n_point=len(pset), q_tot=q_tot, q_tot_raw=q_tot_raw, q_rest=q_rest,
               M2=M2, S=S, pz=pz, sigma=sigma, bot_factor=bot_factor, raw_factor=raw_factor,
               top_mean=mt.tolist(), bot_mean=mb.tolist(), v4_inversion_maps_objects=v4_inv,
               v5_half_or_mixed_in_exterior=v5_block, v6=v6, min_gap_inner=float(g[inner].min()))
    out["rho"] = radial_profile(objs, g, thr, n, h)
    if want_full:
        out["r4"] = full_cell_read(nh, ext, sgn, V, n, h, anchor_factor=raw_factor, flipped=flip_before_anchor,
                                   boxes=boxes)
    out["_V"] = V
    out["_ext"] = ext
    return out


def radial_profile(objs, g, thr, n, h):
    """rho(r): each object charge spread evenly over its low-gap nodes, bins of width h."""
    x = node_coords(n, h)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    nb = int(math.ceil(R.max() / h)) + 1
    hist = np.zeros(nb)
    for o in objs:
        if o["kind"] == "box":
            b = o["box"]
            sel = np.zeros((n, n, n), dtype=bool)
            sel[b[0]:b[1] + 1, b[2]:b[3] + 1, b[4]:b[5] + 1] = True
            sel &= (g < thr)
            r = R[sel]
            if r.size == 0:
                continue
            np.add.at(hist, (r / h).astype(int), o["q"] / r.size)
        else:
            hist[int(math.sqrt(o["r2"]) / h)] += o["q"]
    last = int(np.max(np.nonzero(np.abs(hist) > 0)[0])) + 2 if np.any(np.abs(hist) > 0) else 2
    hist = hist[:max(last, 2)]
    return dict(bin_width=h, edges=[float(i * h) for i in range(len(hist) + 1)], rho=hist.tolist(),
                Q_below=np.cumsum(hist).tolist())


def full_cell_read(nh, ext, sgn, V, n, h, anchor_factor, flipped, boxes):
    """R4: the exact per-cell degree, the lift extended from the exterior into the boxes."""
    sgn_full, _ = lift_prim(nh, np.ones((n, n, n), dtype=bool), tree_mask=ext, sgn_init=sgn)
    W = nh * sgn_full[..., None] * (-1 if flipped else 1) * anchor_factor
    D = cell_degree(face_fluxes(W))
    inner_cells = np.zeros((n - 1,) * 3, dtype=bool)
    inner_cells[2:n - 3, 2:n - 3, 2:n - 3] = True
    Di = np.where(inner_cells, D, 0.0)
    nz = np.argwhere(np.abs(Di) > NZ_CELL)
    x = node_coords(n, h)
    xc = (x[:-1] + x[1:]) / 2.0
    XC, YC, ZC = np.meshgrid(xc, xc, xc, indexing="ij")
    r2c = XC ** 2 + YC ** 2 + ZC ** 2
    inbox = cells_in_boxes(boxes, n)
    ext_nz = int(((np.abs(Di) > NZ_CELL) & ~inbox).sum())
    lst = [dict(cell=[int(t) for t in c], D=float(D[tuple(c)]), r2=float(r2c[tuple(c)]), z=float(ZC[tuple(c)]))
           for c in nz[:200]]
    return dict(sum=float(Di.sum()), n_nonzero=int(len(nz)), M2_cells=float((Di * r2c).sum()),
                pz_cells=float((Di * ZC).sum()), n_nonzero_outside_boxes=ext_nz, cells=lst,
                listed=len(lst), _W=W)


def strip(d):
    """drop the arrays kept for internal use."""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not k.startswith("_")}
    if isinstance(d, list):
        return [strip(v) for v in d]
    if isinstance(d, tuple):
        return [strip(v) for v in d]
    if isinstance(d, (np.floating,)):
        return float(d)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, np.bool_):
        return bool(d)
    return d


# ================= the words (§ 3) =================
def word_neutral_one(r, validity_ok, validity_reasons):
    """the word of a neutral state at one spacing."""
    if not validity_ok:
        return dict(word="NO WORD", reason="; ".join(validity_reasons))
    n_obj = len(r["objects"])
    if n_obj < 2:
        return dict(word="NOT RESOLVED", reason=f"{n_obj} object(s)")
    if abs(r["M2"]) <= BAND * r["S"]:
        if r["S"] == 0.0:
            return dict(word="ZERO", printed="ZERO, NO CHARGED OBJECT", reason="S = 0")
        return dict(word="ZERO", reason=f"|M2| = {abs(r['M2']):.3e} <= {BAND} S = {BAND * r['S']:.3e}")
    s_top = "positive" if r["M2"] > 0 else "negative"
    s_bot = "positive" if r["M2"] * r["bot_factor"] > 0 else "negative"
    return dict(word="NONZERO", sign_A_top=s_top, sign_A_bot=s_bot,
                reason=f"|M2| = {abs(r['M2']):.4g} > {BAND} S = {BAND * r['S']:.4g}")


def word_charged_one(r, validity_ok, validity_reasons):
    if not validity_ok:
        return dict(word="NO WORD", reason="; ".join(validity_reasons))
    qt = round(r["q_tot"])
    if abs(qt) == 1:
        return dict(word="MET", reason=f"q_tot = {r['q_tot']:.9f}")
    return dict(word="NOT MET", reason=f"q_tot = {r['q_tot']:.9f}")


def synth_validity(r):
    """V4 to V6 on a synthetic field (V1 to V3 need a stored state and its seed)."""
    reasons = []
    if not r["v6"]["pass"]:
        reasons.append("V6: NO VALID SURFACES " + json.dumps(strip({k: r["v6"][k] for k in r["v6"]})))
    if r["v5_half_or_mixed_in_exterior"]:
        reasons.append("V5: a HALF or MIXED component left in the exterior")
    return (not reasons), reasons


# ================= the record's readers (printed beside) =================
def cube_flux_idx(B, h, i0, i1, z0, z1):
    n = B.shape[0]
    if min(i0, z0) < 1 or max(i1, z1) > n - 2:
        return float("nan")
    s = B[i1, i0:i1 + 1, z0:z1 + 1, 0].sum() - B[i0, i0:i1 + 1, z0:z1 + 1, 0].sum()
    s += B[i0:i1 + 1, i1, z0:z1 + 1, 1].sum() - B[i0:i1 + 1, i0, z0:z1 + 1, 1].sum()
    s += B[i0:i1 + 1, i0:i1 + 1, z1, 2].sum() - B[i0:i1 + 1, i0:i1 + 1, z0, 2].sum()
    return float(s * h * h / FOURPI)


def record_readers(M, h, anchor_V=None):
    """R5: the census cube profile on orient_v1 (the record's center), the same with
    inversion-symmetric cubes, and the volume moment with central differences."""
    n = M.shape[0]
    cfg = dict(n=n, h=h, L=n * h, delta=DELTA)
    prof = CENSUS.charge_profile(np.asarray(M, dtype=np.float64), cfg)
    vo, ncf = PAIR.orient_v1(np.asarray(M, dtype=np.float64))
    B = PAIR.mermin_B(vo, h)
    c = (n - 1) / 2.0
    sym = []
    m = 0.5
    while c - m >= 1:
        i0, i1 = int(round(c - m)), int(round(c + m))
        sym.append([float(m * h), cube_flux_idx(B, h, i0, i1, i0, i1)])
        m += 1.0
    div = sum(PAIR._central(B[..., ax], ax, h) for ax in range(3))
    x = node_coords(n, h)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r2 = X * X + Y * Y + Z * Z
    dens = div / FOURPI * h ** 3
    vol = dict(total=float(dens.sum()), M2=float((dens * r2).sum()), pz=float((dens * Z).sum()))
    a_top = anchor_sign(vo, n, True)
    vol_anch = dict(factor=a_top, M2=vol["M2"] * a_top, total=vol["total"] * a_top)
    return dict(profile=prof["profile"], q_far=prof["q_far"], n_conflicts=prof["n_conflicts"],
                sym_profile=sym, volume=vol, volume_A_top=vol_anch, _vo=vo, _B=B)


def orient_v1_conflict_share(vo, g, thr=THR):
    """V7: the conflicting links of orient_v1 and the share of their nodes with g12 < thr."""
    n = vo.shape[0]
    nodes = np.zeros((n, n, n), dtype=bool)
    ncf = 0
    for ax in range(3):
        dd = np.einsum("...a,...a->...", np.roll(vo, 1, ax), vo)
        sl = [slice(None)] * 3
        sl[ax] = slice(1, None)
        bad = np.zeros((n, n, n), dtype=bool)
        bad[tuple(sl)] = dd[tuple(sl)] < 0
        ncf += int(bad.sum())
        nodes |= bad
        nodes |= np.roll(bad, -1, ax)
    k = int(nodes.sum())
    return dict(n_conflicts=ncf, n_conflict_nodes=k,
                share_low_gap=(float((nodes & (g < thr)).sum()) / k if k else None))


# ================= synthetic fields of the controls (§ 4) =================
def f_hedgehog(n, h, blend):
    r, rhat, phihat, _ = INS.frame(n, h)
    S = rhat[..., :, None] * rhat[..., None, :] + DELTA * phihat[..., :, None] * phihat[..., None, :]
    if not blend:
        return S
    a = (1.0 + DELTA) / 3.0
    w = (1.0 - np.exp(-((r / 2.0) ** 2)))[..., None, None]
    return w * S + (1.0 - w) * (a * np.eye(3))


def f_pair(n, h, zt, zb):
    """the record's angle-additive ansatz: +1 at zt, -1 at zb (upper reads +1 under A_top)."""
    X, Y, Z = INS.coords(n, h)
    rho = np.sqrt(X * X + Y * Y)
    alpha = np.arctan2(rho, Z - zt) + np.pi - np.arctan2(rho, Z - zb)
    nh = PAIR._nhat_from_alpha(n, h, alpha)
    return PAIR._tensor_from_nhat(n, h, DELTA, nh, [zt, zb], r_c=2.0)


def f_rings(n, h, rings, s=-0.5, r_c=2.0, column=()):
    """charged rings of the census's lepton seed formula (the E family, plane convention),
    the same s term at each (radius, height); `column`: axis segments (z_lo, z_hi) with an
    isotropic blend of radius r_c."""
    X, Y, Z = INS.coords(n, h)
    rho = np.sqrt(X * X + Y * Y)
    rhos = np.where(rho < 1e-12, 1e-12, rho)
    rhohat = np.stack([X / rhos, Y / rhos, np.zeros_like(Z)], axis=-1)
    near = rho < 1e-9
    if np.any(near):
        rhohat[near] = np.array([1.0, 0.0, 0.0])
    zhat = np.zeros_like(rhohat)
    zhat[..., 2] = 1.0
    ang = np.zeros_like(Z)
    w = np.ones_like(Z)
    for (Rr, zk) in rings:
        ang = ang - s * (np.arctan2(-(Z - zk), Rr - rho) - np.arctan2(-(Z - zk), Rr))
        d = np.sqrt((rho - Rr) ** 2 + (Z - zk) ** 2)
        w = w * (1.0 - np.exp(-((d / r_c) ** 2)))
    ca, sa = np.cos(ang), np.sin(ang)
    w = w * (1.0 - sa * sa * np.exp(-((rho / r_c) ** 2)))
    for (zl, zh) in column:
        dz = Z - np.clip(Z, zl, zh)
        d = np.sqrt(rho * rho + dz * dz)
        w = w * (1.0 - np.exp(-((d / r_c) ** 2)))
    n1 = ca[..., None] * zhat + sa[..., None] * rhohat
    n2 = -sa[..., None] * zhat + ca[..., None] * rhohat
    S = n1[..., :, None] * n1[..., None, :] + DELTA * n2[..., :, None] * n2[..., None, :]
    a = (1.0 + DELTA) / 3.0
    return w[..., None, None] * S + (1.0 - w[..., None, None]) * (a * np.eye(3))


def seed_census(fam, s, n, h, delta=DELTA):
    return SEEDS.seed_3d(fam, s, dict(n=n, h=h, delta=delta), conv="plane", scale=6.0, r_c=2.0)


def seed_ladder_A(n, h, delta=DELTA):
    return INS.seed3(n, h, delta, "A")


def inv_dev(M):
    d = M[::-1, ::-1, ::-1] - M
    return float(np.abs(d).max()), float(np.sqrt(np.mean(d ** 2)))


def zmirror_dev(M):
    P = np.diag([1.0, 1.0, -1.0])
    Mm = np.einsum("ab,...bc,cd->...ad", P, M[:, :, ::-1], P)
    return float(np.abs(Mm - M).max())


SPACINGS = ((48, 1.0), (32, 1.5))


def _brief(r):
    return dict(n_components=r["n_components"], n_box=r["n_box"], n_point=r["n_point"],
                objects=[{k: o[k] for k in o} for o in r["objects"]], q_tot=r["q_tot"], q_rest=r["q_rest"],
                M2=r["M2"], S=r["S"], pz=r["pz"], sigma=r["sigma"], bot_factor=r["bot_factor"],
                v6=r["v6"], v4_inversion_maps_objects=r["v4_inversion_maps_objects"],
                components=[{k: c[k] for k in c if k != "holonomy_loops"} for c in r["components"]],
                steps=r["steps"])


def _volume_M2(M, h):
    rr = record_readers(M, h)
    return rr["volume_A_top"]["M2"], rr


# ================= the controls (§ 4) =================
def c1():
    out, ok = {}, True
    for n, h in SPACINGS:
        for case, blend in (("vector", False), ("tensor", True)):
            M = f_hedgehog(n, h, blend)
            r = object_read(M, h)
            rf = object_read(M, h, flip_before_anchor=True, want_full=False)
            g, _ = eig_field(M)
            chk = dict(q_tot_1=abs(r["q_tot"] - 1.0) <= 1e-6, q_rest_0=abs(r["q_rest"]) <= 1e-6)
            if case == "tensor" and n == 48:
                ob = r["objects"]
                chk["one_box_8_nodes"] = (r["n_box"] == 1 and r["n_point"] == 0 and ob[0]["n_low"] == 8)
                chk["M2_0.75"] = abs(r["M2"] - 0.75) <= 1e-9
            else:
                cen = (n // 2 - 1,) * 3
                chk["one_point_at_center"] = (r["n_box"] == 0 and r["n_point"] == 1
                                              and r["objects"][0]["cell"] == list(cen))
                chk["M2_0"] = abs(r["M2"]) <= 1e-9
            chk["flip_M2_unchanged"] = abs(rf["M2"] - r["M2"]) <= 1e-9
            r4 = r["r4"]
            chk["cells_sum_1_one_cell"] = abs(r4["sum"] - 1.0) <= 1e-6 and r4["n_nonzero"] == 1
            chk["cells_M2_below_1e-12"] = abs(r4["M2_cells"]) < 1e-12
            # E . rhat r^2 on the extended lift, 4 < r < 16
            E = PAIR.mermin_B(r["r4"]["_W"], h)
            rr, rhat, _, _ = INS.frame(n, h)
            er = np.einsum("...a,...a->...", E, rhat) * rr ** 2
            sel = (rr > 4.0) & (rr < 16.0)
            dev = np.abs(er[sel] - 1.0)
            chk["E_r2_median_1pct"] = float(np.median(dev)) <= 0.01
            rec = record_readers(M, h)
            # failing inputs: no point objects; the volume read
            rn = object_read(M, h, point_objects=False, want_full=False)
            fail_np = not (abs(rn["q_rest"]) <= 1e-6)
            fail_vol = abs(rec["volume_A_top"]["M2"]) > 1e-9
            key = f"{case}_n{n}"
            out[key] = dict(checks=chk, met=all(chk.values()), min_gap_inner=float(g[2:n - 2, 2:n - 2, 2:n - 2].min()),
                            read=_brief(r), M2_flipped=rf["M2"],
                            cells=dict(sum=r4["sum"], n_nonzero=r4["n_nonzero"], M2=r4["M2_cells"]),
                            E_r2=dict(median_rel_dev=float(np.median(dev)), p90=float(np.percentile(dev, 90))),
                            record_far_cube=rec["q_far"],
                            failing=dict(no_point_objects=dict(n_box=rn["n_box"], n_point=rn["n_point"],
                                                               q_rest=rn["q_rest"], fails=fail_np),
                                         volume_read=dict(M2=rec["volume_A_top"]["M2"], fails=fail_vol)))
            # the failing input of the plan is at 32^3 (nothing boxed); the volume read at both
            need_np = (n == 32)
            ok &= out[key]["met"] and fail_vol and (fail_np if need_np else True)
    return ok, out


def c2():
    out, ok = {}, True
    for n, h in SPACINGS:
        for a in ((12.0, 10.0) if n == 48 else (12.0, 9.0)):
            for order, (zt, zb, exp) in (("above", (a, 0.0, a * a)), ("below", (0.0, -a, -a * a))):
                M = f_pair(n, h, zt, zb)
                r = object_read(M, h)
                vol, _ = _volume_M2(M, h)
                met = abs(r["M2"] - exp) <= 1e-6
                fails = abs(vol - exp) > 1e-6
                ok &= met and fails
                out[f"n{n}_a{a:g}_{order}"] = dict(expected=exp, M2=r["M2"], met=met, read=_brief(r),
                                                   cells_M2=r["r4"]["M2_cells"],
                                                   failing=dict(volume_read_M2=vol, fails=fails))
    return ok, out


def c3():
    out, ok = {}, True
    cases = []
    for n, h in SPACINGS:
        cases.append((f"n{n}_pair_above", n, h, lambda n=n, h=h: f_pair(n, h, 12.0, 0.0)))
        cases.append((f"n{n}_pair_below", n, h, lambda n=n, h=h: f_pair(n, h, 0.0, -12.0)))
        cases.append((f"n{n}_rings_-10.5", n, h, lambda n=n, h=h: f_rings(n, h, [(10.0, 12.0), (10.0, -10.5)])))
        cases.append((f"n{n}_rings_-11.5", n, h, lambda n=n, h=h: f_rings(n, h, [(10.0, 12.0), (10.0, -11.5)])))
    for key, n, h, fn in cases:
        M = fn()
        eig = eig_field(M)
        r = object_read(h=h, eig=eig, want_full=False)
        rf = object_read(h=h, eig=eig, flip_before_anchor=True, want_full=False)
        rn = object_read(h=h, eig=eig, anchor=False, want_full=False)
        rnf = object_read(h=h, eig=eig, anchor=False, flip_before_anchor=True, want_full=False)
        met = abs(rf["M2"] - r["M2"]) <= 1e-9 and abs(r["M2"]) > 1e-6
        fails = abs(rnf["M2"] - rn["M2"]) > 1e-9 and abs(rnf["M2"] + rn["M2"]) <= 1e-9
        ok &= met and fails
        out[key] = dict(M2=r["M2"], M2_flip_then_anchor=rf["M2"], met=met,
                        failing=dict(M2_no_anchor=rn["M2"], M2_no_anchor_flipped=rnf["M2"], fails=fails))
    return ok, out


def c4():
    out, ok = {}, True
    for n, h in SPACINGS:
        M = seed_census("E", -0.5, n, h)
        r = object_read(M, h)
        comps = r["components"]
        chk = dict(
            holonomy_half_every_loop=bool(comps) and all(
                c["holonomy"] == "HALF" and all(lp["holonomy"] == -1 for lp in c["holonomy_loops"]) for c in comps),
            one_box=(r["n_box"] == 1 and r["n_point"] == 0),
            q_plus1=(r["n_box"] == 1 and abs(r["objects"][0]["q"] - 1.0) <= 1e-6),
            q_rest_0=abs(r["q_rest"]) <= 1e-6,
            M2_within_2pct=abs(r["M2"] / 144.0 - 1.0) <= 0.02)
        rec = record_readers(M, h)
        sel = {f"{hv:g}": q for hv, q in rec["profile"] if any(abs(hv - t) < 1e-9 for t in (9.0, 10.5, 12.0))}
        res = dict(checks=chk, met=all(chk.values()), read=_brief(r),
                   loops=[dict(holonomy=lp["holonomy"], min_dot=lp["min_dot"], center=lp["center"],
                               half_side=lp["half_side"]) for c in comps for lp in c["holonomy_loops"]],
                   record_profile_at_9_10p5_12=sel)
        ok &= res["met"]
        if n == 32:
            rl = object_read(M, h, thr=THR_LOW, want_full=False)
            vok, why = synth_validity(rl)
            fails = not vok
            res["failing"] = dict(threshold=THR_LOW, n_components=rl["n_components"], n_box=rl["n_box"],
                                  n_point=rl["n_point"], conflicts=rl["v6"]["conflicts"], v6_pass=rl["v6"]["pass"],
                                  v5_block=rl["v5_half_or_mixed_in_exterior"], fails=fails)
            ok &= fails
        out[f"n{n}"] = res
    return ok, out


def c5():
    out, ok = {}, True
    for n, h in SPACINGS:
        M = f_rings(n, h, [(10.0, 12.0), (10.0, -12.0)])
        r = object_read(M, h)
        ob = sorted(r["objects"], key=lambda o: -o["z"])
        rec = record_readers(M, h)
        symv = [q for _, q in rec["sym_profile"] if np.isfinite(q)]
        chk = dict(
            two_objects=len(ob) == 2,
            q_upper_plus1=len(ob) == 2 and abs(ob[0]["q"] - 1.0) <= 1e-6,
            q_lower_minus1=len(ob) == 2 and abs(ob[1]["q"] + 1.0) <= 1e-6,
            holonomy_half_both=len(r["components"]) == 2 and all(c["holonomy"] == "HALF" for c in r["components"]),
            M2_le_1e9th_S=abs(r["M2"]) <= 1e-9 * r["S"],
            pz_24=abs(r["pz"] - 24.0) <= 0.5,
            conflicts_0=r["v6"]["conflicts"] == 0,
            sym_cubes_0=max(abs(v) for v in symv) <= 5e-4)
        rec_hw12 = [q for hv, q in rec["profile"] if abs(hv - 12.0) < 1e-9]
        fails = bool(rec_hw12) and abs(rec_hw12[0]) > 5e-4
        res = dict(checks=chk, met=all(chk.values()), read=_brief(r), sym_profile_max_abs=max(abs(v) for v in symv),
                   record_profile=rec["profile"], failing=dict(record_cube_hw12=rec_hw12, fails=fails))
        ok &= res["met"] and fails
        out[f"n{n}"] = res
    return ok, out


def c6():
    out, ok = {}, True
    for n, h in SPACINGS:
        for zl in (-10.5, -11.5):
            M = f_rings(n, h, [(10.0, 12.0), (10.0, zl)])
            r = object_read(M, h)
            vok, why = synth_validity(r)
            w = word_neutral_one(r, vok, why)
            ratio = r["M2"] / r["S"] if r["S"] else None
            chk = dict(nonzero_positive=(w["word"] == "NONZERO" and w.get("sign_A_top") == "positive"),
                       ratio_ge_0p02=(ratio is not None and ratio >= 0.02))
            if zl == -10.5:
                chk["M2_within_10pct_of_33.75"] = abs(r["M2"] / 33.75 - 1.0) <= 0.10
            rec = record_readers(M, h)
            res = dict(checks=chk, met=all(chk.values()), word=w, M2=r["M2"], S=r["S"], ratio=ratio, read=_brief(r),
                       record_profile=rec["profile"])
            ok &= res["met"]
            if n == 32 and zl == -10.5:
                vals = [abs(q) for _, q in rec["profile"] if np.isfinite(q)]
                fails = max(vals) <= 1e-3
                res["failing"] = dict(record_profile_max_abs=max(vals), fails=fails)
                ok &= fails
            out[f"n{n}_z{zl:g}"] = res
    return ok, out


def c7():
    out, ok = {}, True
    for n, h in SPACINGS:
        Ma = f_rings(n, h, [(10.0, 12.0), (10.0, -12.0)], column=((6.0, 18.0), (-18.0, -6.0)))
        ra = object_read(Ma, h)
        oa = sorted(ra["objects"], key=lambda o: -o["z"])
        chk_a = dict(two_boxes=(ra["n_box"] == 2 and ra["n_point"] == 0),
                     q_pm1=(len(oa) == 2 and abs(oa[0]["q"] - 1.0) <= 1e-6 and abs(oa[1]["q"] + 1.0) <= 1e-6),
                     M2_0=abs(ra["M2"]) <= 1e-9 * max(ra["S"], 1.0))
        Mb = f_rings(n, h, [(10.0, 12.0), (10.0, -12.0)], column=((-18.0, 18.0),))
        rb = object_read(Mb, h)
        vok, why = synth_validity(rb)
        wb = word_neutral_one(rb, vok, why)
        chk_b = dict(one_box=(rb["n_box"] == 1 and rb["n_point"] == 0),
                     q_0=(rb["n_box"] == 1 and abs(rb["objects"][0]["q"]) <= 1e-6),
                     not_resolved=wb["word"] == "NOT RESOLVED")
        # the failing input: (b) scored by the ZERO rule without the two-object clause
        zero_rule = abs(rb["M2"]) <= BAND * rb["S"]
        fails = bool(zero_rule)
        res = dict(a=dict(checks=chk_a, read=_brief(ra)), b=dict(checks=chk_b, word=wb, read=_brief(rb)),
                   met=all(chk_a.values()) and all(chk_b.values()),
                   failing=dict(b_scored_by_zero_rule="ZERO, NO CHARGED OBJECT" if (zero_rule and rb["S"] == 0) else
                                ("ZERO" if zero_rule else "NONZERO"), fails=fails))
        ok &= res["met"] and fails
        out[f"n{n}"] = res
    return ok, out


def c8(census):
    out, ok = {}, True
    for n, h in SPACINGS:
        res = {}
        for lab, fam, s, row in (("neutral", "P", -1.0, f"P-1_plane_sc6_n{n}_pinned_d0.3"),
                                 ("charged", "P", -0.5, f"P-0.5_plane_sc6_n{n}_pinned_d0.3"),
                                 ("lepton", "E", -0.5, f"E-0.5_plane_sc6_n{n}_pinned_d0.3")):
            M = seed_census(fam, s, n, h)
            r = object_read(M, h)
            idv, _ = inv_dev(M)
            zdv = zmirror_dev(M)
            chk = dict(inversion_lt_1e14th=idv < 1e-14, zmirror_lt_1e14th=zdv < 1e-14)
            hol = [(c["holonomy"], c["holonomy_on_axis"], c["holonomy_min_dot"]) for c in r["components"]]
            rings = [c for c in r["components"] if not c["holonomy_on_axis"]]
            axes = [c for c in r["components"] if c["holonomy_on_axis"]]
            if lab == "neutral":
                chk["sigma_plus1"] = r["sigma"] == 1
                if n == 48:
                    chk["ring_integer"] = bool(rings) and all(c["holonomy"] == "INTEGER" for c in rings)
                else:
                    chk["ring_unread"] = bool(rings) and all(c["holonomy"] == "unread" for c in rings)
                seg = axis_segment_holonomy(eig_field(M)[1], n)
                chk["axis_integer"] = seg["cls"] == "INTEGER" and all(c["holonomy"] == "INTEGER" for c in axes)
                hol.append(("axis segment " + seg["cls"], True, seg.get("min_dot"), seg["z_range"]))
            else:
                chk["ring_half"] = bool(rings) and all(c["holonomy"] == "HALF" for c in rings)
                chk["q_top_plus1"] = abs(r["q_tot"] - 1.0) <= 1e-6
                if lab == "charged":
                    chk["sigma_minus1"] = r["sigma"] == -1
                    chk["q_bot_minus1"] = abs(r["q_tot"] * r["bot_factor"] + 1.0) <= 1e-6
            rec = record_readers(M, h)
            crow = census[row]["charge_seed"]
            diffs = []
            for (hv, q), (hv2, q2) in zip(rec["profile"], crow["profile"]):
                if np.isfinite(q) or np.isfinite(q2):
                    diffs.append(abs(q - q2) if (np.isfinite(q) and np.isfinite(q2)) else float("inf"))
            same_len = len(rec["profile"]) == len(crow["profile"])
            chk["record_profile_reproduced"] = same_len and max(diffs) <= 1e-3
            chk["record_conflicts_equal"] = rec["n_conflicts"] == crow["n_conflicts"]
            item = dict(checks=chk, met=all(chk.values()), inversion_dev=idv, zmirror_dev=zdv, holonomy=hol,
                        read=_brief(r), record=dict(profile=rec["profile"], q_far=rec["q_far"],
                                                    n_conflicts=rec["n_conflicts"]),
                        census_seed_row=dict(row=row, q_far=crow["q_far"], n_conflicts=crow["n_conflicts"]),
                        record_profile_max_diff=max(diffs))
            if lab == "charged":
                Dv = cell_degree(face_fluxes(rec["_vo"]))
                tot = float(Dv.sum())
                fails = abs(tot - 1.0) > 1e-6
                item["failing"] = dict(orient_v1_cell_sum=tot, fails=fails)
                ok &= fails
            ok &= item["met"]
            res[lab] = item
        M = seed_ladder_A(n, h)
        r = object_read(M, h)
        idv, _ = inv_dev(M)
        axes = [c for c in r["components"] if c["holonomy_on_axis"]]
        exp = 3.32 if n == 48 else 1.69
        chk = dict(inversion_0=idv == 0.0, sigma_minus1=r["sigma"] == -1,
                   axis_integer=bool(axes) and all(c["holonomy"] == "INTEGER" for c in axes),
                   one_box_q_plus1=(r["n_box"] == 1 and r["n_point"] == 0 and abs(r["objects"][0]["q"] - 1.0) <= 1e-6),
                   M2=abs(r["M2"] - exp) <= 0.005)
        res["seed_A"] = dict(checks=chk, met=all(chk.values()), inversion_dev=idv, read=_brief(r),
                             holonomy=[(c["holonomy"], c["holonomy_on_axis"], c["holonomy_min_dot"])
                                       for c in r["components"]])
        ok &= res["seed_A"]["met"]
        out[f"n{n}"] = res
    return ok, out


def c9():
    out, ok = {}, True
    for n, h in SPACINGS:
        z0 = 2.5 if n == 48 else 3.0
        zs = -3.5 if n == 48 else -4.5
        M = f_rings(n, h, [(10.0, z0), (10.0, -z0)])
        r = object_read(M, h)
        ob = sorted(r["objects"], key=lambda o: -o["z"])
        chk = dict(two_components=r["n_components"] == 2, one_box_after_ii=len(r["steps"]["ii"]) == 1,
                   two_boxes_after_iii=len(r["steps"]["iii"]) == 2,
                   q_pm1=(len(ob) == 2 and abs(ob[0]["q"] - 1.0) <= 1e-6 and abs(ob[1]["q"] + 1.0) <= 1e-6),
                   M2_0=abs(r["M2"]) <= 1e-9 * max(r["S"], 1.0), inversion_maps_boxes=r["v4_inversion_maps_objects"])
        Ms = f_rings(n, h, [(10.0, z0), (10.0, zs)])
        rs = object_read(Ms, h)
        exp = z0 * z0 - zs * zs
        chk["shifted_M2"] = abs(rs["M2"] - exp) <= 1e-6
        rn = object_read(M, h, cut=False, want_full=False)
        vok, why = synth_validity(rn)
        wn = word_neutral_one(rn, vok, why)
        fails = (rn["n_box"] == 1 and wn["word"] == "NOT RESOLVED")
        res = dict(checks=chk, met=all(chk.values()), read=_brief(r), shifted=dict(expected=exp, M2=rs["M2"],
                                                                                  read=_brief(rs)),
                   failing=dict(no_step_iii=dict(n_box=rn["n_box"], q=[o["q"] for o in rn["objects"]],
                                                 word=wn["word"]), fails=fails))
        ok &= res["met"] and fails
        out[f"n{n}"] = res
    return ok, out


CONTROLS = (("C1", c1), ("C2", c2), ("C3", c3), ("C4", c4), ("C5", c5), ("C6", c6), ("C7", c7), ("C8", c8),
            ("C9", c9))


def _dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(strip(obj), f, indent=1, default=lambda v: None if v is None else str(v))
    os.replace(tmp, path)


def selftest(try_n, only=None):
    os.makedirs(KDIR, exist_ok=True)
    census = json.load(open(os.path.join(DATA, "m5_22_census.json")))
    allres = {}
    path = os.path.join(KDIR, f"controls_try{try_n}.json")
    if os.path.exists(path):
        allres = json.load(open(path))
    for name, fn in CONTROLS:
        if only and name not in only:
            continue
        if name in allres and allres[name].get("done"):
            print(f"{name}: already in {os.path.basename(path)}, met={allres[name]['met']}", flush=True)
            continue
        t0 = time.time()
        okc, res = fn(census) if name == "C8" else fn()
        allres[name] = dict(met=bool(okc), done=True, result=res, ended=time.strftime("%Y-%m-%d %H:%M:%S"))
        _dump(allres, path)
        print(f"{name}: met={okc} ({time.time() - t0:.0f} s)", flush=True)
    allres["all_met"] = all(allres.get(nm, {}).get("met", False) for nm, _ in CONTROLS)
    _dump(allres, path)
    print("ALL MET" if allres["all_met"] else "NOT ALL MET", flush=True)
    return allres["all_met"]


# ================= the reads of the stored states (§§ 2 and 3) =================
def controls_met():
    """the latest controls file and whether every control is met there."""
    files = sorted(glob.glob(os.path.join(KDIR, "controls_try*.json")),
                   key=lambda p: int(os.path.basename(p)[len("controls_try"):-len(".json")]))
    if not files:
        return None, False
    d = json.load(open(files[-1]))
    return files[-1], bool(d.get("all_met"))


def state_path(st):
    pre = "m5_22_end_" if st["kind"] == "census" else "m5_21_11_end_"
    return os.path.join(DATA, pre + st["tag"] + ".npz")


def _brief_read(r):
    b = _brief(r)
    b["components"] = [{k: c[k] for k in c if k != "holonomy_loops"} for c in r["components"]]
    b["holonomy_loops"] = [[dict(holonomy=lp["holonomy"], min_dot=lp["min_dot"], center=lp["center"],
                                 half_side=lp["half_side"], plane=lp.get("plane_y", lp.get("plane_z")),
                                 kind=lp["kind"]) for lp in c["holonomy_loops"]] for c in r["components"]]
    b["rho"] = r["rho"]
    b["passes"] = r["passes"]
    b["top_mean"], b["bot_mean"] = r["top_mean"], r["bot_mean"]
    b["q_tot_raw"] = r["q_tot_raw"]
    if "r4" in r:
        b["r4"] = {k: v for k, v in r["r4"].items() if not k.startswith("_")}
    return b


def read_state(st, census):
    """V1 to V7 and R1 to R6 of one stored state."""
    z = np.load(state_path(st), allow_pickle=False)
    M = z["M"].astype(np.float64)
    n, h, delta = int(z["n"]), float(z["h"]), float(z["delta"])
    out = dict(tag=st["tag"], role=st["role"], use=st["use"], n=n, h=h, delta=delta,
               stored_dtype=str(z["M"].dtype))
    # V1, the shell
    if st["kind"] == "census":
        row = census[st["tag"]]
        fam, s, conv, scale = str(z["fam"]), float(z["s"]), str(z["conv"]), float(z["scale"])
        r_c = float(row.get("r_c", 2.0))
        Ms = SEEDS.seed_3d(fam, s, dict(n=n, h=h, delta=delta), conv=conv, scale=scale, r_c=r_c)
        out["seed"] = dict(formula="m5_22_a_seeds.seed_3d", fam=fam, s=s, conv=conv, scale=scale, r_c=r_c)
    else:
        Ms = INS.seed3(n, h, delta, "A")
        out["seed"] = dict(formula="m5_21_2b_a_instrument.seed3 A", r_c=4.0, delta=delta)
    shell = np.ones((n, n, n), dtype=bool)
    shell[2:n - 2, 2:n - 2, 2:n - 2] = False
    v1 = float(np.abs(M - Ms)[shell].max())
    out["V1"] = dict(max_shell_dev=v1, pass_=v1 <= V1_TOL)
    if st["kind"] == "census" and "M0" in z.files:
        if st["tag"].endswith("_ext") or st["tag"].endswith("_prt"):
            out["V1"]["M0"] = "the parent end state; not compared"
        else:
            out["V1"]["M0_vs_seed_max"] = float(np.abs(z["M0"].astype(np.float64) - Ms).max())
    # V2, inversion
    imax, irms = inv_dev(M)
    out["V2"] = dict(max=imax, rms=irms, pass_=imax <= V2_TOL)
    # R1 to R4 with V3 to V6
    eig = eig_field(M)
    g = eig[0]
    r = object_read(h=h, eig=eig)
    seed_sigma = SEED_SIGMA[st["role"]]
    out["V3"] = dict(sigma=r["sigma"], seed_sigma=seed_sigma, pass_=r["sigma"] == seed_sigma)
    out["V4"] = dict(inversion_maps_objects=r["v4_inversion_maps_objects"], steps=r["steps"],
                     components=[{k: c[k] for k in c if k != "holonomy_loops"} for c in r["components"]])
    out["V5"] = dict(classes=[c["holonomy"] for c in r["components"]],
                     half_or_mixed_in_exterior=r["v5_half_or_mixed_in_exterior"])
    out["V6"] = r["v6"]
    out["read"] = _brief_read(r)
    # the validity of a word
    reasons = []
    if not out["V1"]["pass_"]:
        reasons.append(f"V1: shell deviation {v1:.3e} > {V1_TOL:g}")
    if not out["V3"]["pass_"]:
        reasons.append(f"V3: sigma {r['sigma']} against the seed's {seed_sigma}")
    if out["V2"]["pass_"] and not r["v4_inversion_maps_objects"]:
        reasons.append("V4: V2 passes and inversion does not map the objects to themselves")
    if r["v5_half_or_mixed_in_exterior"]:
        reasons.append("V5: a HALF or MIXED component left in the exterior")
    if not r["v6"]["pass"]:
        reasons.append("V6: NO VALID SURFACES")
    ok = not reasons
    out["validity"] = dict(ok=ok, reasons=reasons)
    if st["role"] == "neutral":
        out["word"] = word_neutral_one(r, ok, reasons)
    else:
        out["word"] = word_charged_one(r, ok, reasons)
    out["anchors"] = dict(A_top=dict(q=[o["q"] for o in r["objects"]], q_tot=r["q_tot"], M2=r["M2"], pz=r["pz"]),
                          A_bot=dict(q=[o["q"] * r["bot_factor"] for o in r["objects"]],
                                     q_tot=r["q_tot"] * r["bot_factor"], M2=r["M2"] * r["bot_factor"],
                                     pz=r["pz"] * r["bot_factor"]),
                          S=r["S"], M2_over_qtot=(r["M2"] / r["q_tot"] if r["q_tot"] else None))
    # R5, the record's readers on orient_v1
    rec = record_readers(M, h)
    r5 = dict(profile=rec["profile"], q_far=rec["q_far"], n_conflicts=rec["n_conflicts"],
              sym_profile=rec["sym_profile"], volume=rec["volume"], volume_A_top=rec["volume_A_top"])
    if st["kind"] == "census":
        cp = census[st["tag"]]["charge"]
        diffs = []
        for (hv, q), (hv2, q2) in zip(rec["profile"], cp["profile"]):
            if np.isfinite(q) or (q2 is not None and np.isfinite(q2)):
                diffs.append(abs(q - q2) if (np.isfinite(q) and q2 is not None and np.isfinite(q2))
                             else float("inf"))
        mx = max(diffs) if diffs else None
        r5["census_profile"] = cp["profile"]
        r5["census_n_conflicts"] = cp["n_conflicts"]
        r5["max_diff"] = mx
        r5["reproduced"] = bool(len(rec["profile"]) == len(cp["profile"]) and mx is not None and mx <= 1e-3)
    out["R5"] = r5
    # V7, where the record's conflicts sit
    out["V7"] = orient_v1_conflict_share(rec["_vo"], g)
    out["V7"]["census_n_conflicts"] = census[st["tag"]]["charge"]["n_conflicts"] if st["kind"] == "census" \
        else None
    # R6, every read at g12 < 0.1
    r6 = object_read(h=h, eig=eig, thr=THR_LOW, want_full=False)
    r6_reasons = []
    if r6["v5_half_or_mixed_in_exterior"]:
        r6_reasons.append("V5")
    if not r6["v6"]["pass"]:
        r6_reasons.append("V6")
    if out["V2"]["pass_"] and not r6["v4_inversion_maps_objects"]:
        r6_reasons.append("V4")
    ok6 = (not r6_reasons) and out["V1"]["pass_"] and r6["sigma"] == seed_sigma
    w6 = word_neutral_one(r6, ok6, r6_reasons) if st["role"] == "neutral" else word_charged_one(r6, ok6, r6_reasons)
    out["R6"] = dict(read=_brief(r6), word_printed=w6, sigma=r6["sigma"], rho=r6["rho"])
    out["min_gap_inner"] = r["min_gap_inner"]
    return out


def _power_guard():
    try:
        sys.path.insert(0, os.path.expanduser("~/Library/Application Support/UPSSentinel"))
        import ups_guard
        ups_guard.register()
        return ups_guard
    except Exception as e:  # noqa: BLE001
        print(f"no power guard: {e}", flush=True)
        return None


def read_all(try_n):
    cpath, met = controls_met()
    if not met:
        raise SystemExit(f"controls not all met ({cpath}): no stored file is opened")
    census = json.load(open(os.path.join(DATA, "m5_22_census.json")))
    rdir = os.path.join(KDIR, "reads")
    os.makedirs(rdir, exist_ok=True)
    guard = _power_guard()
    flag = os.environ.get("M5_62_STOP_FLAG")
    done = []
    for st in STATES:
        p = os.path.join(rdir, f"{st['tag']}_try{try_n}.json")
        if os.path.exists(p):
            done.append(st["tag"])
            print(f"{st['tag']}: already read", flush=True)
            continue
        if flag and os.path.exists(flag):
            _dump(dict(finished=False, end="CUT (stop flag)", done=done), os.path.join(KDIR, f"end_read_try{try_n}.json"))
            print("stop flag: exit", flush=True)
            return
        if guard is not None:
            try:
                if guard.wrap_up():
                    _dump(dict(finished=False, end="power warning", done=done),
                          os.path.join(KDIR, f"end_read_try{try_n}.json"))
                    sys.exit(75)
            except SystemExit:
                raise
            except Exception:  # noqa: BLE001
                pass
        t0 = time.time()
        res = read_state(st, census)
        res["controls_file"] = os.path.basename(cpath)
        _dump(res, p)
        done.append(st["tag"])
        print(f"{st['tag']}: {res['word']['word']} V1 {res['V1']['pass_']} V2 {res['V2']['pass_']} "
              f"sigma {res['V3']['sigma']} objects {len(res['read']['objects'])} q_tot {res['read']['q_tot']} "
              f"M2 {res['read']['M2']:.6g} ({time.time() - t0:.0f} s)", flush=True)
    _dump(dict(finished=True, end="ALL READ", done=done, ended=time.strftime("%Y-%m-%d %H:%M:%S")),
          os.path.join(KDIR, f"end_read_try{try_n}.json"))
    print("ALL READ", flush=True)


# ================= the summary: words, score, expectations, plots =================
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")   # fixed categorical order
INK, INK2 = "#191919", "#666666"


def _v2_diag(M, g, h):
    """printed beside V2 (not a read of the plan): where the inversion deviation sits, and
    the deviation from the z mirror M'(x, y, z) = P M(x, y, -z) P, P = diag(1, 1, -1)."""
    d = np.abs(M[::-1, ::-1, ::-1] - M).max(axis=(-1, -2))
    n = M.shape[0]
    i = np.unravel_index(int(np.argmax(d)), d.shape)
    x = node_coords(n, h)
    lam, vec = np.linalg.eigh(M)
    nh = vec[..., :, 2]
    P = nh[..., :, None] * nh[..., None, :]
    dP = np.abs(P[::-1, ::-1, ::-1] - P).max(axis=(-1, -2))
    hi = (g >= THR) & (g[::-1, ::-1, ::-1] >= THR)
    return dict(share_nodes_over_tol=float((d > V2_TOL).mean()), max_at=[float(x[i[0]]), float(x[i[1]]),
                float(x[i[2]])], g12_at_max=float(g[i]), zmirror_max=zmirror_dev(M),
                eigenvalues_max=float(np.abs(lam[::-1, ::-1, ::-1] - lam).max()),
                g12_max=float(np.abs(g[::-1, ::-1, ::-1] - g).max()),
                long_axis_projector_max=float(dP.max()), long_axis_projector_max_gap_ge_thr=float(dP[hi].max()))


HALFTURN = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def _halfturn(M):
    """the proper half-turn about the in-plane diagonal x = -y: r -> (-y, -x, -z), the tensor
    transformed as R M(R^-1 r) R^T (node (i, j, k) -> (n-1-j, n-1-i, n-1-k))."""
    A = np.swapaxes(M, 0, 1)[::-1, ::-1, ::-1]
    return np.einsum("ab,...bc,dc->...ad", HALFTURN, A, HALFTURN)


def halfturn_read(M, g, objs, rho, M0=None):
    """printed beside the plan's reads (not a read of the plan, added after the audit of
    2026-11-30): the half-turn deviation of the stored field, whether it maps the low-gap set
    (g12 < THR on the inner nodes) onto itself and each box onto a box, and the largest bin of rho."""
    n = M.shape[0]
    low = g < THR
    inner = np.zeros_like(low)
    inner[2:n - 2, 2:n - 2, 2:n - 2] = True
    low &= inner
    boxes = [(o["box"], o["q"]) for o in objs if o["kind"] == "box"]

    def img(b):
        return [n - 1 - b[3], n - 1 - b[2], n - 1 - b[1], n - 1 - b[0], n - 1 - b[5], n - 1 - b[4]]
    out = dict(field_max=float(np.abs(_halfturn(M) - M).max()),
               low_set_maps_to_itself=bool((np.swapaxes(low, 0, 1)[::-1, ::-1, ::-1] == low).all()),
               box_images=[dict(box=b, q=q, image=img(b), image_is_a_box_with_q=[q2 for b2, q2 in boxes
                                                                                 if b2 == img(b)])
                           for b, q in boxes],
               rho_largest_bin=float(max(abs(v) for v in rho["rho"])))
    if M0 is not None:
        out["stored_start_M0_max"] = float(np.abs(_halfturn(M0) - M0).max())
    return out


def _obj_row(o, bf):
    row = dict(kind=o["kind"], q_A_top=o["q"], q_A_bot=o["q"] * bf, q_raw=o.get("q_raw"), r2=o["r2"], z=o["z"],
               n_low=o["n_low"], r2_min=o["r2_min"], r2_max=o["r2_max"])
    row["box" if o["kind"] == "box" else "cell"] = o.get("box", o.get("cell"))
    return row


def neutral_word(w48, w32, v2_48, v2_32):
    a, b = w48["word"], w32["word"]
    if a == "ZERO" and b == "ZERO":
        if v2_48 and v2_32:
            return "ZERO BY SYMMETRY", "both spacings read ZERO and V2 passes at both"
        return "BELOW THE BAND", "both spacings read ZERO and V2 fails at " + \
            ", ".join(s for s, ok in (("48^3", v2_48), ("32^3", v2_32)) if not ok)
    if a == "NONZERO" and b == "NONZERO":
        return "NONZERO, NO SIGN", "both spacings read NONZERO and no sign rule was fixed (the author, 2026-11-29)"
    return "no label", f"48^3 reads {a}, 32^3 reads {b}"


def summary(try_n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    cpath, met = controls_met()
    ctl = json.load(open(cpath))
    reads = {}
    for st in STATES:
        reads[st["tag"]] = json.load(open(os.path.join(KDIR, "reads", f"{st['tag']}_try{try_n}.json")))
    tries = {}
    for p in sorted(glob.glob(os.path.join(KDIR, "controls_try*.json"))):
        t = int(os.path.basename(p)[len("controls_try"):-len(".json")])
        d = json.load(open(p))
        for nm, _ in CONTROLS:
            if nm in d:
                tries.setdefault(nm, []).append(dict(try_=t, met=d[nm]["met"]))
    S = dict(task="M5.62 part A (plan: M5.61)", script="m5_61_reads.py", controls_file=os.path.basename(cpath),
             all_controls_met=met, controls={nm: dict(met=ctl[nm]["met"], tries=tries.get(nm)) for nm, _ in CONTROLS},
             band=BAND, low_gap_threshold=THR, states={})
    fields = {}
    for st in STATES:
        r = reads[st["tag"]]
        rd = r["read"]
        bf = rd["bot_factor"]
        z = np.load(state_path(st), allow_pickle=False)
        M = z["M"].astype(np.float64)
        g, _ = eig_field(M)
        fields[st["tag"]] = g
        S["states"][st["tag"]] = dict(
            role=r["role"], use=r["use"], n=r["n"], h=r["h"], delta=r["delta"],
            V1=r["V1"], V2=r["V2"], V2_printed_beside=_v2_diag(M, g, r["h"]),
            halfturn_printed_beside=halfturn_read(
                M, g, rd["objects"], rd["rho"],
                M0=(z["M0"].astype(np.float64) if st["tag"].endswith("_prt") else None)),
            V3=r["V3"],
            V4=dict(inversion_maps_objects=r["V4"]["inversion_maps_objects"], boxes_after_steps=r["V4"]["steps"],
                    components=r["V4"]["components"]),
            V5=r["V5"], V6=r["V6"], V7=r["V7"],
            objects=[_obj_row(o, bf) for o in rd["objects"]],
            q_tot_A_top=rd["q_tot"], q_tot_A_bot=rd["q_tot"] * bf, q_tot_raw=rd["q_tot_raw"], q_rest=rd["q_rest"],
            M2_A_top=rd["M2"], M2_A_bot=rd["M2"] * bf, S=rd["S"], pz_A_top=rd["pz"], pz_A_bot=rd["pz"] * bf,
            M2_over_S=(rd["M2"] / rd["S"] if rd["S"] else None),
            M2_over_qtot=(rd["M2"] / rd["q_tot"] if rd["q_tot"] else None), sigma=rd["sigma"],
            rho=rd["rho"], R4={k: v for k, v in rd["r4"].items() if k != "cells"},
            R5=dict(reproduced=r["R5"].get("reproduced"), max_diff=r["R5"].get("max_diff"),
                    q_far=r["R5"]["q_far"], profile=r["R5"]["profile"], census_profile=r["R5"].get("census_profile"),
                    sym_profile=r["R5"]["sym_profile"],
                    sym_max_abs=max(abs(q) for _, q in r["R5"]["sym_profile"] if q == q),
                    volume=r["R5"]["volume"], volume_A_top=r["R5"]["volume_A_top"]),
            R6=dict(n_objects=len(r["R6"]["read"]["objects"]), q=[o["q"] for o in r["R6"]["read"]["objects"]],
                    q_tot=r["R6"]["read"]["q_tot"], M2=r["R6"]["read"]["M2"], S=r["R6"]["read"]["S"],
                    v6_pass=r["R6"]["read"]["v6"]["pass"], conflicts=r["R6"]["read"]["v6"]["conflicts"],
                    word_printed=r["R6"]["word_printed"]),
            validity=r["validity"], word=r["word"])
    T = S["states"]
    n48, n32 = "P-1_plane_sc6_n48_pinned_d0.3", "P-1_plane_sc6_n32_pinned_d0.3"
    w, why = neutral_word(T[n48]["word"], T[n32]["word"], T[n48]["V2"]["pass_"], T[n32]["V2"]["pass_"])
    S["neutral_word"] = dict(word=w, rule=why, M2_A_top=[T[n48]["M2_A_top"], T[n32]["M2_A_top"]],
                             M2_A_bot=[T[n48]["M2_A_bot"], T[n32]["M2_A_bot"]])
    score = {"ZERO BY SYMMETRY": "not met", "POSITIVE": "not met", "NEGATIVE": "met"}.get(w, "not scored")
    S["OW61_1"] = dict(word=w, score=score, rule="§ 5: met on NEGATIVE; not met on ZERO BY SYMMETRY or POSITIVE; "
                                               "not scored on BELOW THE BAND, NONZERO, NO SIGN, no label")
    wd = {t: T[t]["word"]["word"] for t in T}

    def ring_boxes_pm1(t):
        ob = T[t]["objects"]
        comps = T[t]["V4"]["components"]
        return (len(ob) == 2 and all(o["kind"] == "box" for o in ob)
                and sorted(o["q_A_top"] for o in ob) == [-1.0, 1.0] and not any(c["holonomy_on_axis"] for c in comps))

    def rings_half(t):
        rings = [c for c in T[t]["V4"]["components"] if not c["holonomy_on_axis"]]
        return bool(rings) and all(c["holonomy"] == "HALF" for c in rings)
    x5 = ["P-0.5_plane_sc6_n48_pinned_d0.3_ext", "P-0.5_plane_sc6_n32_pinned_d0.3", "t11lad_A_n48_d0.3",
          "t11lad_A_n32_d0.3", "E-0.5_plane_sc6_n48_pinned_d0.3", "E-0.5_plane_sc6_n32_pinned_d0.3"]
    ex = [
        ("X1", "V1 and V2 pass on both neutral states at delta = 0.3", 85,
         all(T[t]["V1"]["pass_"] and T[t]["V2"]["pass_"] for t in (n48, n32))),
        ("X2", "the neutral state reads ZERO BY SYMMETRY", 80, w == "ZERO BY SYMMETRY"),
        ("X3", "each neutral state resolves two ring boxes with charges +1 and -1", 70,
         ring_boxes_pm1(n48) and ring_boxes_pm1(n32)),
        ("X4", "V5 reads HALF around each ring of the neutral state", 55, rings_half(n48) and rings_half(n32)),
        ("X5", "the charged and both lepton states read MET at both spacings", 75, all(wd[t] == "MET" for t in x5)),
        ("X6", "the record's cube profile on the neutral state at 48^3 is reproduced (R5) and its peak at "
               "half-width 12 vanishes on symmetric cubes", 70,
         bool(T[n48]["R5"]["reproduced"]) and T[n48]["R5"]["sym_max_abs"] <= 0.05),
        ("X7", "the neutral state at 32^3 reads a word other than NOT RESOLVED and NO WORD", 60,
         wd[n32] not in ("NOT RESOLVED", "NO WORD"))]
    S["expectations"] = [dict(id=i, text=tx, confidence=c, outcome="right" if ok else "wrong") for i, tx, c, ok in ex]
    S["x5_states"] = {t: wd[t] for t in x5}
    os.makedirs(DATA, exist_ok=True)
    out = os.path.join(DATA, "m5_61_summary.json")
    _dump(S, out)
    print(f"summary -> {out} ({os.path.getsize(out)} bytes); neutral word {w}; OW61-1 {score}", flush=True)
    for e in S["expectations"]:
        print(e["id"], e["outcome"], flush=True)

    # ---- plot 1: the gap on the node plane y = +h/2 with the objects ----
    os.makedirs(PLOTS, exist_ok=True)
    panels = [("neutral seed, 48^3", "seed:P:-1:48"), ("neutral, 48^3", n48), ("neutral, 32^3", n32),
              ("lepton control (ladder A), 48^3", "t11lad_A_n48_d0.3"),
              ("charged seed, 48^3", "seed:P:-0.5:48"), ("charged (ext), 48^3", x5[0]), ("charged, 32^3", x5[1]),
              ("lepton control (ladder A), 32^3", "t11lad_A_n32_d0.3")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    for ax, (title, key) in zip(axes.ravel(), panels):
        if key.startswith("seed:"):
            _, fam, s, nn = key.split(":")
            nn = int(nn)
            hh = L_BOX / nn
            Mseed = seed_census(fam, float(s), nn, hh)
            gg = eig_field(Mseed)[0]
            rr = object_read(Mseed, hh, want_full=False)
            objs = [_obj_row(o, rr["bot_factor"]) for o in rr["objects"]]
        else:
            gg = fields[key]
            nn, hh = T[key]["n"], T[key]["h"]
            objs = T[key]["objects"]
        x = node_coords(nn, hh)
        j = nn // 2
        im = ax.imshow(gg[:, j, :].T, origin="lower", cmap="Blues_r", vmin=0.0, vmax=0.75,
                       extent=[x[0] - hh / 2, x[-1] + hh / 2, x[0] - hh / 2, x[-1] + hh / 2])
        ax.contour(x, x, gg[:, j, :].T, levels=[THR], colors=[SERIES[3]], linewidths=1.0)
        for o in objs:
            if o["kind"] == "box":
                b = o["box"]
                if not (b[2] <= j <= b[3]):
                    continue
                x0, x1, z0, z1 = x[b[0]], x[b[1]], x[b[4]], x[b[5]]
            else:
                c = o["cell"]
                x0, x1, z0, z1 = x[c[0]], x[c[0] + 1], x[c[2]], x[c[2] + 1]
            col = SERIES[0] if o["q_A_top"] > 0 else (SERIES[1] if o["q_A_top"] < 0 else INK2)
            ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, ec=col, lw=2.0))
            ax.text(x1, z1 + 0.6, f"q = {o['q_A_top']:+.0f}", color=INK, fontsize=9, ha="right", va="bottom")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("x", color=INK2)
        ax.set_ylabel("z", color=INK2)
        ax.tick_params(colors=INK2, labelsize=8)
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, pad=0.01)
    cb.set_label("gap $g_{12} = \\lambda_1 - \\lambda_2$ on the node plane y = +h/2", color=INK2)
    fig.suptitle("Objects of the reader on the plane y = +h/2: boxes (blue q = +1, orange q = -1, under "
                 "$A_{\\mathrm{top}}$), yellow line $g_{12}$ = 0.2", fontsize=11, color=INK)
    fig.savefig(os.path.join(PLOTS, "m5_61_objects.png"), dpi=90)
    plt.close(fig)

    # ---- plot 2: rho(r) and Q(<r) ----
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax_, t, lab in ((a0, n48, "neutral, 48^3"), (a1, n32, "neutral, 32^3")):
        nn, hh = T[t]["n"], T[t]["h"]
        gg = fields[t]
        rho = T[t]["rho"]
        e = np.array(rho["edges"])
        for k, sgn in ((0, 1.0), (1, -1.0)):
            part = [o for o in T[t]["objects"] if o["q_A_top"] * sgn > 0]
            hpart = radial_profile([dict(kind=o["kind"], q=o["q_A_top"], box=o.get("box"), r2=o["r2"])
                                    for o in part], gg, THR, nn, hh)["rho"]
            hpart = (hpart + [0.0] * len(rho["rho"]))[:len(rho["rho"])]
            ax_.step(e[:-1], hpart, where="post", color=SERIES[k], lw=2.0,
                     label=f"the object of charge {sgn:+.0f} alone")
        ax_.step(e[:-1], rho["rho"], where="post", color=INK, lw=1.2, ls="--", label=r"$\rho(r)$, all objects")
        ax_.axhline(0.0, color=INK2, lw=0.6)
        ax_.set_xlabel("r", color=INK2)
        ax_.set_ylabel("charge per radial bin of width h (under $A_{\\mathrm{top}}$)", color=INK2)
        ax_.set_title(lab + ": charges spread over their low-gap nodes", fontsize=10, color=INK)
        ax_.legend(fontsize=8, frameon=False, loc="lower left")
    for k, (t, lab) in enumerate(((x5[0], "charged (ext), 48^3"), (x5[1], "charged, 32^3"),
                                  ("t11lad_A_n48_d0.3", "lepton ladder A, 48^3"),
                                  ("t11lad_A_n32_d0.3", "lepton ladder A, 32^3"))):
        rho = T[t]["rho"]
        e = np.array(rho["edges"])
        a2.step(e[:-1], rho["Q_below"], where="post", color=SERIES[k], lw=2.0, label=lab)
    a2.set_xlabel("r", color=INK2)
    a2.set_ylabel(r"$Q(< r)$, under $A_{\mathrm{top}}$", color=INK2)
    a2.set_title("The charged and lepton states", fontsize=10, color=INK)
    a2.legend(fontsize=8, frameon=False)
    for a in (a0, a1, a2):
        a.tick_params(colors=INK2, labelsize=8)
        a.grid(color="#e6e6e6", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "m5_61_rho.png"), dpi=90)
    plt.close(fig)

    # ---- plot 3: the record's cube profile, reproduced, and on symmetric cubes ----
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for a, t, lab in ((axs[0], n48, "neutral, 48^3"), (axs[1], n32, "neutral, 32^3")):
        R5 = T[t]["R5"]
        pr = np.array([[hv, q] for hv, q in R5["profile"] if q == q])
        cp = np.array([[hv, q] for hv, q in R5["census_profile"] if q is not None and q == q])
        sp = np.array([[hv, q] for hv, q in R5["sym_profile"] if q == q])
        a.plot(cp[:, 0], cp[:, 1], "o", ms=9, mfc="none", mec=INK2, label="census record (m5_22_census.json)")
        a.plot(pr[:, 0], pr[:, 1], "-", color=SERIES[0], lw=2.0, marker="o", ms=4,
               label="record's cube center, recomputed from the stored field")
        a.plot(sp[:, 0], sp[:, 1], "-", color=SERIES[1], lw=2.0, marker="s", ms=4,
               label="inversion-symmetric cubes")
        a.axhline(0.0, color=INK2, lw=0.6)
        a.set_title(lab + ": centered-cube flux of the oriented Mermin-Ho field (orient_v1)", fontsize=9, color=INK)
        a.set_xlabel("cube half-width", color=INK2)
        a.tick_params(colors=INK2, labelsize=8)
        a.grid(color="#e6e6e6", lw=0.6)
    axs[0].set_ylabel("flux / 4 pi", color=INK2)
    hnd, lab_ = axs[0].get_legend_handles_labels()
    fig.legend(hnd, lab_, fontsize=8, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(PLOTS, "m5_61_cubes.png"), dpi=90)
    plt.close(fig)
    for f in ("m5_61_objects.png", "m5_61_rho.png", "m5_61_cubes.png"):
        print(f, os.path.getsize(os.path.join(PLOTS, f)), "bytes", flush=True)


if __name__ == "__main__":
    ARGV = sys.argv[1:]
    tryn = int(ARGV[ARGV.index("--try") + 1]) if "--try" in ARGV else 1
    if "--selftest" in ARGV:
        only = ARGV[ARGV.index("--only") + 1].split(",") if "--only" in ARGV else None
        selftest(tryn, only)
    elif "--read" in ARGV:
        read_all(tryn)
    elif "--summary" in ARGV:
        summary(tryn)
    else:
        print(__doc__)
