"""M5.62 part E: the readers of the line crossing (plan section E.4 of m5_62_task_details.md), the configurations
and the words of E.9 read from the history of the snapshots, and the reader controls of E.7 (H1 to H8, P1, W1,
W2, S) under --selftest.

(a) The class reader, a lift-free holonomy. On a circle of 720 points, M by trilinear interpolation; at each
point the eigenframe F (columns in ascending eigenvalue, the first flipped if det F < 0) gives a unit quaternion
q(F), defined up to right multiplication by Q8. The lift is carried along the circle,

    q_{n+1} = argmax_{g in Q8} < q_n , q(F_{n+1}) g >,        h = q_0^{-1} q_N in Q8

and the class of h is returned up to conjugacy: 1, -1, I, J, K. The body axes are the columns of F in ascending
eigenvalue: column 0 is e3 (eigenvalue 0, class K), column 1 is e2 (delta, J), column 2 is e1 (1, I). A read is
valid only if the least adjacent eigen-gap on the circle is at least g* = min(delta, 1 - delta) / 2 and the
largest rotation between neighboring points is at most 30 degrees.

(b) The core set: nodes whose least adjacent eigen-gap is below g* (the criterion of m5_23_2_tracer.py with both
splits; its 26-connected assembly). The read region at time t is the causal ball about the box center of
radius rho(t) = H - 3 - t. Ports: 26-connected clusters of core nodes within 1.5 h of the ball's surface, each
named by the dominant one of its x and y coordinates (x+, x-: line A; y+, y-: line B). A component is a
26-connected set of core nodes in the ball that holds a port. The lines touch at the first snapshot at which one
component holds a port of each line.

(c) The pairing: with one component holding all four ports, geodesic distances inside the core set between
ports (26-neighbor graph, step lengths); the three pairings' sums s1 <= s2 <= s3; m = (s2 - s1) / 2.

(d) The separating-plane reads; (e) the tracks, the distance d(t) and the order; (f) the classes of the seeded
lines; (g) the speed estimators; (h) the labels by the non-degenerate eigenvalue; (j) the pieces of a line
(amendment E.16).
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
from numba import njit  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_23_2_tracer as TR  # noqa: E402
import m5_62_e_seeds as SD  # noqa: E402

NPTS = 720
MAX_STEP_DEG = 30.0
Q8 = np.array([[1, 0, 0, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, -1, 0], [0, 0, 0, 1], [0, 0, 0, -1]], float)
TRACK_PLANES = (0.0, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0)
HEIGHT_PLANES = (2.0, -2.0, 3.0, -3.0, 4.0, -4.0)
CLASS_PLANES = (2.0, -2.0)
WINDOW = 7  # W = 1.5 at snapshots every 0.25
OVERLAP = 1.0  # the tolerance of the overlap of two geodesics (the radius of the tracker of (e))
STRUCT8 = np.ones((3, 3), bool)


def gstar(delta):
    return 0.5 * min(delta, 1.0 - delta)


# ----------------------------------------------------------------------------- quaternions

def qmul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qconj(a):
    return a * np.array([1.0, -1.0, -1.0, -1.0])


def quat(R):
    """Unit quaternion (w, x, y, z) of rotation matrices R (..., 3, 3), R v = q v q*."""
    R = np.asarray(R, float)
    t = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    d = np.stack([t, R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]], -1)
    k = np.argmax(d, -1)
    q = np.zeros(R.shape[:-2] + (4,))
    s = np.sqrt(np.maximum(1.0 + 2 * np.take_along_axis(d, k[..., None], -1)[..., 0] - t, 1e-300)) * 2
    c0 = k == 0
    q[..., 0] = np.where(c0, 0.25 * s, 0)
    q[..., 1] = np.where(c0, (R[..., 2, 1] - R[..., 1, 2]) / s, 0)
    q[..., 2] = np.where(c0, (R[..., 0, 2] - R[..., 2, 0]) / s, 0)
    q[..., 3] = np.where(c0, (R[..., 1, 0] - R[..., 0, 1]) / s, 0)
    c1 = k == 1
    q[..., 0] += np.where(c1, (R[..., 2, 1] - R[..., 1, 2]) / s, 0)
    q[..., 1] += np.where(c1, 0.25 * s, 0)
    q[..., 2] += np.where(c1, (R[..., 0, 1] + R[..., 1, 0]) / s, 0)
    q[..., 3] += np.where(c1, (R[..., 0, 2] + R[..., 2, 0]) / s, 0)
    c2 = k == 2
    q[..., 0] += np.where(c2, (R[..., 0, 2] - R[..., 2, 0]) / s, 0)
    q[..., 1] += np.where(c2, (R[..., 0, 1] + R[..., 1, 0]) / s, 0)
    q[..., 2] += np.where(c2, 0.25 * s, 0)
    q[..., 3] += np.where(c2, (R[..., 1, 2] + R[..., 2, 1]) / s, 0)
    c3 = k == 3
    q[..., 0] += np.where(c3, (R[..., 1, 0] - R[..., 0, 1]) / s, 0)
    q[..., 1] += np.where(c3, (R[..., 0, 2] + R[..., 2, 0]) / s, 0)
    q[..., 2] += np.where(c3, (R[..., 1, 2] + R[..., 2, 1]) / s, 0)
    q[..., 3] += np.where(c3, 0.25 * s, 0)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


@njit(cache=True)
def _lift(qs, q8):
    """Carries the lift along the closed circle. Returns (h, largest step in radians)."""
    n = qs.shape[0]
    cur = qs[0].copy()
    big = 0.0
    best_c = np.zeros(4)
    for k in range(1, n + 1):
        src = qs[k % n]
        best = -10.0
        for g in range(8):
            b = q8[g]
            c0 = src[0] * b[0] - src[1] * b[1] - src[2] * b[2] - src[3] * b[3]
            c1 = src[0] * b[1] + src[1] * b[0] + src[2] * b[3] - src[3] * b[2]
            c2 = src[0] * b[2] - src[1] * b[3] + src[2] * b[0] + src[3] * b[1]
            c3 = src[0] * b[3] + src[1] * b[2] - src[2] * b[1] + src[3] * b[0]
            d = cur[0] * c0 + cur[1] * c1 + cur[2] * c2 + cur[3] * c3
            if d > best:
                best = d
                best_c[0] = c0
                best_c[1] = c1
                best_c[2] = c2
                best_c[3] = c3
        ang = 2.0 * np.arccos(min(1.0, best))
        if ang > big:
            big = ang
        for i in range(4):
            cur[i] = best_c[i]
    q0 = qs[0]
    # h = q0^-1 cur
    h = np.zeros(4)
    a0, a1, a2, a3 = q0[0], -q0[1], -q0[2], -q0[3]
    h[0] = a0 * cur[0] - a1 * cur[1] - a2 * cur[2] - a3 * cur[3]
    h[1] = a0 * cur[1] + a1 * cur[0] + a2 * cur[3] - a3 * cur[2]
    h[2] = a0 * cur[2] - a1 * cur[3] + a2 * cur[0] + a3 * cur[1]
    h[3] = a0 * cur[3] + a1 * cur[2] - a2 * cur[1] + a3 * cur[0]
    return h, big


def element_name(h):
    k = int(np.argmax(np.abs(h)))
    s = "+" if h[k] > 0 else "-"
    return ("1" if s == "+" else "-1") if k == 0 else s + "KJI"[k - 1]


def class_of(h):
    k = int(np.argmax(np.abs(h)))
    if k == 0:
        return "1" if h[0] > 0 else "-1"
    return "KJI"[k - 1]


ELEMENT = {"1": Q8[0], "-1": Q8[1], "+K": Q8[2], "-K": Q8[3], "+J": Q8[4], "-J": Q8[5], "+I": Q8[6], "-I": Q8[7]}


def class_product(e1, e2):
    """The class of the product of two elements given by name."""
    return class_of(qmul(ELEMENT[e1], ELEMENT[e2]))


# ----------------------------------------------------------------------------- interpolation and the circle

def interp(cube, x, P):
    """Trilinear interpolation of cube (N, N, N, C) on the axis x (the same on the three axes) at points P (n, 3);
    NaN outside."""
    h = x[1] - x[0]
    N = len(x)
    f = (np.asarray(P, float) - x[0]) / h
    i0 = np.floor(f).astype(int)
    out_of = np.any((f < -1e-9) | (f > N - 1 + 1e-9), axis=-1)
    i0 = np.clip(i0, 0, N - 2)
    fr = np.clip(f - i0, 0.0, 1.0)
    C = cube.shape[-1]
    res = np.zeros((len(f), C))
    for dx in (0, 1):
        wx = fr[:, 0] if dx else 1 - fr[:, 0]
        for dy in (0, 1):
            wy = fr[:, 1] if dy else 1 - fr[:, 1]
            for dz in (0, 1):
                wz = fr[:, 2] if dz else 1 - fr[:, 2]
                res += (wx * wy * wz)[:, None] * cube[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz].astype(float)
    res[out_of] = np.nan
    return res


def basis(normal):
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def circle_points(center, normal, radius, n=NPTS):
    e1, e2 = basis(normal)
    ph = 2 * np.pi * np.arange(n) / n
    return np.asarray(center, float) + radius * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)


def least_gap_of(lam):
    return np.minimum(lam[..., 1] - lam[..., 0], lam[..., 2] - lam[..., 1])


def holonomy(m6, x, center, normal, radius, delta, sign_choice=True, gap_bound=True, so3=False, n=NPTS):
    """The class read of (a) on one circle. Returns a dict with cls, element, valid, least_gap, max_step_deg,
    dist_q8 (a print) and the reason of an INVALID."""
    P = circle_points(center, normal, radius, n)
    v = interp(m6, x, P)
    out = dict(center=[float(c) for c in center], radius=float(radius))
    if np.isnan(v).any():
        out.update(cls="INVALID", element=None, valid=False, reason="outside the grid", least_gap=None, max_step_deg=None)
        return out
    lam, F = np.linalg.eigh(SD.from6(v))
    g = float(least_gap_of(lam).min())
    det = np.linalg.det(F)
    if sign_choice:
        F[det < 0, :, 0] *= -1.0
    # without sign_choice (the failing input of H1) the improper frames enter the quaternion as they come
    if so3:
        # the failing input of H2: the holonomy in SO(3), no lift: the product of the steps' rotations
        Rtot = np.eye(3)
        big = 0.0
        for k in range(n):
            A, B = F[k], F[(k + 1) % n]
            # the nearest proper sign change of B to A
            best = None
            for s in ([1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]):
                Bs = B * np.array(s, float)
                Rk = Bs @ A.T
                tr = np.trace(Rk)
                if best is None or tr > best[0]:
                    best = (tr, Bs)
            F[(k + 1) % n] = best[1] if k + 1 < n else F[0]
            big = max(big, np.degrees(np.arccos(np.clip((best[0] - 1) / 2, -1, 1))))
        Rf = best[1]
        Rel = F[0].T @ Rf
        ang = np.degrees(np.arccos(np.clip((np.trace(Rel) - 1) / 2, -1, 1)))
        cls = "1" if ang < 90 else "pi"
        out.update(cls=cls, element=cls, valid=bool(g >= gstar(delta) and big <= MAX_STEP_DEG), least_gap=g, max_step_deg=big,
                   reason="SO(3) reader")
        return out
    q = quat(F)
    h, big = _lift(q, Q8)
    big = float(np.degrees(big))
    dq8 = float(np.min(np.linalg.norm(Q8 - h, axis=1)))
    valid = bool(big <= MAX_STEP_DEG and (g >= gstar(delta) or not gap_bound))
    reason = None
    if not valid:
        reason = "least gap %.4f below g* %.4f" % (g, gstar(delta)) if g < gstar(delta) else "step %.2f degrees above 30" % big
    out.update(cls=class_of(h) if valid else "INVALID", element=element_name(h) if valid else None, raw_class=class_of(h),
               valid=valid, least_gap=g, max_step_deg=big, dist_q8=dq8, reason=reason)
    return out


# ----------------------------------------------------------------------------- the gap field, planes, clusters

def gaps_of(m6):
    lam = np.linalg.eigvalsh(SD.from6(np.asarray(m6, float)))
    return least_gap_of(lam), lam


def plane_axis_grid(x, axis_dir, c, m6=None, gap=None, lam_out=False):
    """The plane x_axis = c sampled at the in-plane grid nodes (linear interpolation along the normal axis).
    Returns (u, v, G) with u, v the in-plane coordinates of the two other axes in increasing axis order, and G the
    least gap (and the eigenvalues with lam_out)."""
    h = x[1] - x[0]
    f = (c - x[0]) / h
    i = int(np.floor(f + 1e-9))
    i = min(max(i, 0), len(x) - 2)
    fr = f - i
    if abs(fr) < 1e-9:
        fr = 0.0
    sl = [slice(None)] * 3
    sl2 = [slice(None)] * 3
    sl[axis_dir] = i
    sl2[axis_dir] = i + 1
    if m6 is not None:
        A = np.asarray(m6[tuple(sl)], float)
        mm = A if fr == 0.0 else (1 - fr) * A + fr * np.asarray(m6[tuple(sl2)], float)
        lam = np.linalg.eigvalsh(SD.from6(mm))
        G = least_gap_of(lam)
    else:
        A = np.asarray(gap[tuple(sl)], float)
        G = A if fr == 0.0 else (1 - fr) * A + fr * np.asarray(gap[tuple(sl2)], float)
        lam = None
    return (x, x, G, lam) if lam_out else (x, x, G)


def plane_points(axis_dir, c, u, v):
    """3D coordinates of the in-plane grid points (u along the lower of the two other axes)."""
    others = [a for a in range(3) if a != axis_dir]
    U, V = np.meshgrid(u, v, indexing="ij")
    P = np.zeros(U.shape + (3,))
    P[..., axis_dir] = c
    P[..., others[0]] = U
    P[..., others[1]] = V
    return P


def track_point(u, v, G, prev, gc, rad=1.0):
    """(e): the centroid of the core nodes of the plane within rad of prev, weighted by gc - g. None if empty."""
    U, V = np.meshgrid(u, v, indexing="ij")
    sel = (G < gc) & ((U - prev[0]) ** 2 + (V - prev[1]) ** 2 <= rad * rad)
    if not sel.any():
        return None
    w = gc - G[sel]
    return np.array([float((U[sel] * w).sum() / w.sum()), float((V[sel] * w).sum() / w.sum())])


def plane_clusters(u, v, G, gc, region=None):
    """2D 8-connected clusters of the core points of a plane; each with its weighted centroid and nodes."""
    mask = G < gc
    if region is not None:
        mask &= region
    lab, n = ndimage.label(mask, structure=STRUCT8)
    U, V = np.meshgrid(u, v, indexing="ij")
    out = []
    for k in range(1, n + 1):
        s = lab == k
        w = gc - G[s]
        out.append(dict(centroid=np.array([float((U[s] * w).sum() / w.sum()), float((V[s] * w).sum() / w.sum())]),
                        n=int(s.sum()), uv=np.stack([U[s], V[s]], -1)))
    return out


def label_h(lam, delta):
    """(h): the label of a point by its non-degenerate eigenvalue (the one not in the closest pair)."""
    l1, l2, l3 = lam
    nd = l3 if (l2 - l1) < (l3 - l2) else l1
    g2 = gstar(delta) / 2
    for name, val in (("I", 1.0), ("J", delta), ("K", 0.0)):
        if abs(nd - val) <= g2:
            return name
    return "unlabelled"


def to3(axis_dir, c, uv):
    others = [a for a in range(3) if a != axis_dir]
    p = np.zeros(3)
    p[axis_dir] = c
    p[others[0]], p[others[1]] = uv[0], uv[1]
    return p


# ----------------------------------------------------------------------------- the snapshot

class Snap:
    """One snapshot: the cube (m6, or a gap field for the synthetic controls), its axis, time and ball radius."""

    def __init__(self, x, t, rho, delta, m6=None, gap=None, gc=None, center=(0.0, 0.0, 0.0), plane_class=None):
        self.x, self.t, self.rho, self.delta = np.asarray(x, float), float(t), float(rho), delta
        self.h = float(self.x[1] - self.x[0])
        self.m6 = m6
        self.gs = gstar(delta)
        self.gc = self.gs if gc is None else gc
        self.center = np.asarray(center, float)
        if m6 is not None and gap is not None:
            self.gap = np.asarray(gap, float)
        elif m6 is not None:
            self.gap, _ = gaps_of(m6)
        else:
            self.gap = np.asarray(gap, float)
        self.plane_class = plane_class
        X = self.x
        self.R = np.sqrt((X[:, None, None] - self.center[0]) ** 2 + (X[None, :, None] - self.center[1]) ** 2 + (X[None, None, :] - self.center[2]) ** 2)
        self.ball = self.R <= self.rho + 1e-9
        self.core = (self.gap < self.gc) & self.ball

    def plane(self, axis_dir, c):
        if self.m6 is not None:
            return plane_axis_grid(self.x, axis_dir, c, m6=self.m6)
        return plane_axis_grid(self.x, axis_dir, c, gap=self.gap)

    def hol(self, center, normal, radius, **kw):
        if self.m6 is None:
            return dict(cls="INVALID", valid=False, reason="no field (synthetic gap)")
        return holonomy(self.m6, self.x, center, normal, radius, self.delta, **kw)


# ----------------------------------------------------------------------------- (e) tracks, (f) classes, (h), (j)

def line_dir(line):
    return 0 if line == "A" else 1


def track_line(snap, line, prev, planes=TRACK_PLANES):
    """Tracked points of a line in its planes. prev: dict c -> previous point (y, z) for A, (x, z) for B."""
    ax = line_dir(line)
    out = {}
    for c in planes:
        if abs(c) > snap.rho:
            continue
        u, v, G = snap.plane(ax, c)
        p = prev.get(c)
        if p is None:
            out[c] = None
            continue
        out[c] = track_point(u, v, G, p, snap.gc)
    return out


def height(track, planes=HEIGHT_PLANES):
    """The mean off-center height over the planes that hold a tracked point (a plane with no core node within 1.0
    of the previous point has none at that snapshot); None if no plane holds one."""
    zs = [track[c][1] for c in planes if track.get(c) is not None]
    return float(np.mean(zs)) if zs else None


def classes_f(snap, line, track):
    """(f): in the planes +-2 of the line, the number of core clusters within 1.5 of the tracked point and the
    class on the smallest valid circle of radius 1.0 or 1.5 about it."""
    ax = line_dir(line)
    out = {}
    for c in CLASS_PLANES:
        p = track.get(c)
        if p is None:
            out[c] = dict(clusters=0, cls="NO TRACK", reads=[])
            continue
        u, v, G = snap.plane(ax, c)
        cl = plane_clusters(u, v, G, snap.gc)
        near = [q for q in cl if np.min(np.linalg.norm(q["uv"] - p, axis=1)) <= 1.5]
        normal = np.eye(3)[ax]
        reads, cls = [], "NOT RESOLVED"
        for r in (1.0, 1.5):
            hr = snap.hol(to3(ax, c, p), normal, r)
            reads.append(dict(radius=r, cls=hr["cls"], element=hr.get("element"), least_gap=hr.get("least_gap"), step=hr.get("max_step_deg")))
            if hr["valid"]:
                cls = hr["cls"]
                break
        out[c] = dict(clusters=len(near), cls=cls, point=[float(q) for q in p], reads=reads)
    return out


def classes_kept(cf, seeded):
    """One core cluster near the track and the seeded class on all planes of (f)."""
    return all(v["clusters"] == 1 and v["cls"] == seeded for v in cf.values())


def pieces_j(snap, line, track, planes=CLASS_PLANES):
    """(j), amendment E.16: the pieces of a line in each plane of (f). line is 'A' (along x), 'B' (along y) or an
    axis index (0, 1, 2) for a line along that axis."""
    ax = line if isinstance(line, int) else line_dir(line)
    normal = np.eye(3)[ax]
    out = {}
    for c in planes:
        p = track.get(c) if track is not None else None
        if p is None:
            out[c] = dict(tracked=False)
            continue
        u, v, G, lam = plane_axis_grid(snap.x, ax, c, m6=snap.m6, lam_out=True) if snap.m6 is not None else (*snap.plane(ax, c), None)
        cl = plane_clusters(u, v, G, snap.gc, region=None)
        inside, far = [], 0
        for q in cl:
            if np.linalg.norm(q["centroid"] - p) <= 5.0:
                inside.append(q)
            else:
                far += 1
        recs = []
        for q in inside:
            others = [np.linalg.norm(q["centroid"] - o["centroid"]) for o in cl if o is not q]
            dn = min(others) if others else np.inf
            res = dict(centroid=[float(z) for z in q["centroid"]], nodes=q["n"], circles=[])
            if snap.m6 is not None:
                lp = np.linalg.eigvalsh(SD.from6(interp(snap.m6, snap.x, to3(ax, c, q["centroid"])[None])[0]))
                res["label_h"] = label_h(lp, snap.delta)
            got = None
            for r in (0.75, 1.0, 1.5):
                if r >= dn:
                    res["circles"].append(dict(radius=r, skipped="radius not below the distance to the nearest other cluster"))
                    continue
                hr = snap.hol(to3(ax, c, q["centroid"]), normal, r)
                res["circles"].append(dict(radius=r, cls=hr["cls"], element=hr.get("element"), least_gap=hr.get("least_gap"),
                                           step=hr.get("max_step_deg"), valid=hr["valid"]))
                if hr["valid"]:
                    got = hr
                    break
            res["holonomy"] = dict(element=got["element"], cls=got["cls"], radius=got["radius"]) if got else "NOT RESOLVED"
            recs.append(res)
        pair_d = [[float(np.linalg.norm(np.asarray(a["centroid"]) - np.asarray(b["centroid"]))) for b in recs] for a in recs]
        whole = None
        if recs:
            cc = np.mean([r["centroid"] for r in recs], axis=0)
            R = max(float(np.linalg.norm(np.asarray(r["centroid"]) - cc)) for r in recs) + 1.5
            hw = snap.hol(to3(ax, c, cc), normal, R)
            whole = dict(center=[float(z) for z in cc], radius=R, cls=hw["cls"], element=hw.get("element"), least_gap=hw.get("least_gap"))
        out[c] = dict(tracked=True, clusters=recs, farther_out=far, distances=pair_d, whole=whole)
    return out


# ----------------------------------------------------------------------------- (b) ports, components, (c) pairing

def ports_and_components(snap):
    core = snap.core
    shell = core & (snap.R > snap.rho - 1.5 * snap.h)
    plab, npt = ndimage.label(shell, structure=TR.STRUCT26)
    ports = []
    X = snap.x
    for k in range(1, npt + 1):
        idx = np.argwhere(plab == k)
        cx, cy = float(X[idx[:, 0]].mean()), float(X[idx[:, 1]].mean())
        name = ("x+" if cx > 0 else "x-") if abs(cx) >= abs(cy) else ("y+" if cy > 0 else "y-")
        ports.append(dict(name=name, nodes=idx, centroid=[cx, cy, float(X[idx[:, 2]].mean())]))
    clab, ncomp = ndimage.label(core, structure=TR.STRUCT26)
    comps = {}
    for p in ports:
        lid = int(clab[tuple(p["nodes"][0])])
        p["component"] = lid
        comps.setdefault(lid, []).append(p)
    return ports, comps, clab


def geodesics(snap, clab, lid, ports):
    """Shortest paths inside one core component between its ports (26-neighbor graph, step lengths)."""
    idx = np.argwhere(clab == lid)
    n = len(idx)
    where = -np.ones(clab.shape, np.int64)
    where[tuple(idx.T)] = np.arange(n)
    rows, cols, w = [], [], []
    N = clab.shape[0]
    for d in [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]:
        nb = idx + np.array(d)
        ok = np.all((nb >= 0) & (nb < N), axis=1)
        j = -np.ones(n, np.int64)
        j[ok] = where[tuple(nb[ok].T)]
        good = j >= 0
        rows.append(np.arange(n)[good])
        cols.append(j[good])
        w.append(np.full(good.sum(), snap.h * np.linalg.norm(d)))
    rows, cols, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    Gm = coo_matrix((np.concatenate([w, w]), (np.concatenate([rows, cols]), np.concatenate([cols, rows]))), shape=(n, n)).tocsr()
    pidx = [where[tuple(p["nodes"].T)] for p in ports]
    dist, pred, src = {}, {}, {}
    for a, p in enumerate(ports):
        D, P, S = dijkstra(Gm, indices=pidx[a], min_only=True, return_predecessors=True)
        dist[a], pred[a], src[a] = D, P, S
    return idx, pidx, dist, pred


def _path(pred, start_nodes_d, target_nodes):
    D, P = start_nodes_d
    t = target_nodes[np.argmin(D[target_nodes])]
    path = [t]
    while P[path[-1]] >= 0:
        path.append(P[path[-1]])
    return path[::-1]


def pairing(snap, clab, lid, ports):
    """(c): with four ports in one component: the sums of the three pairings, the junction pairing, m, the middle."""
    names = [p["name"] for p in ports]
    idx, pidx, dist, pred = geodesics(snap, clab, lid, ports)
    pi = {nm: names.index(nm) for nm in names}

    def dd(a, b):
        return float(np.min(dist[pi[a]][pidx[pi[b]]]))

    pairs = {"same": (("x+", "x-"), ("y+", "y-")), "cross1": (("x+", "y+"), ("x-", "y-")), "cross2": (("x+", "y-"), ("x-", "y+"))}
    sums = {k: dd(*v[0]) + dd(*v[1]) for k, v in pairs.items()}
    order = sorted(sums, key=lambda k: sums[k])
    s1, s2 = sums[order[0]], sums[order[1]]
    m = 0.5 * (s2 - s1)
    out = dict(sums=sums, junction_pairing=order[0], cross=order[0] != "same", m=m)
    # the middle: the overlap of the two geodesics of the second pairing
    p2 = pairs[order[1]]
    paths = []
    for a, b in p2:
        ia, ib = pi[a], pi[b]
        paths.append(_path(pred[ia], (dist[ia], pred[ia]), pidx[ib]))
    # the overlap of the two geodesics: the longest run of nodes of the first that lie within 1.0 of the second (two
    # shortest paths through a core tube several nodes wide need not share nodes: they hug opposite walls)
    P0, P1 = snap.x[idx[paths[0]]], snap.x[idx[paths[1]]]
    near = np.array([np.min(np.linalg.norm(P1 - q, axis=1)) <= OVERLAP + 1e-9 for q in P0])
    best, cur = (0, -1), None
    for k, f in enumerate(near):
        if f and cur is None:
            cur = k
        if (not f or k == len(near) - 1) and cur is not None:
            e = k if f else k - 1
            if e - cur > best[1] - best[0]:
                best = (cur, e)
            cur = None
    ov = list(range(best[0], best[1] + 1)) if best[1] >= best[0] else []
    if ov:
        pts = P0[ov]
        out["middle"] = dict(nodes=len(ov), ends=[pts[0].tolist(), pts[-1].tolist()], midpoint=pts[len(pts) // 2].tolist(),
                             length=float(np.linalg.norm(pts[-1] - pts[0])))
    else:
        out["middle"] = None
    return out


def two_port_path(snap, clab, lid, ports):
    idx, pidx, dist, pred = geodesics(snap, clab, lid, ports)
    path = _path(pred[0], (dist[0], pred[0]), pidx[1])
    pts = snap.x[idx[path]]
    return pts


# ----------------------------------------------------------------------------- (d) the separating plane

def plane_read(snap, center, normal, kind):
    """(d): circles of radius 2, 3, 4, 5 (capped at rho - 1) in the plane; the class on the largest valid one;
    the strands on the disk and their classes on circles of radius 1.0."""
    if snap.plane_class is not None:
        return snap.plane_class(snap, kind)
    radii = [r for r in (2.0, 3.0, 4.0, 5.0) if r <= snap.rho - 1.0]
    reads = []
    best = None
    for r in radii:
        hr = snap.hol(center, normal, r)
        reads.append(dict(radius=r, cls=hr["cls"], element=hr.get("element"), least_gap=hr.get("least_gap"), step=hr.get("max_step_deg")))
        if hr["valid"]:
            best = (r, hr)
    out = dict(kind=kind, center=[float(c) for c in center], normal=[float(c) for c in normal], reads=reads,
               cls=best[1]["cls"] if best else "INVALID", radius=best[0] if best else None, valid=best is not None)
    # strands on the disk
    R = best[0] if best else (radii[-1] if radii else 2.0)
    e1, e2 = basis(normal)
    a = np.arange(-R, R + 1e-9, snap.h)
    A, B = np.meshgrid(a, a, indexing="ij")
    P = np.asarray(center) + A[..., None] * e1 + B[..., None] * e2
    v = interp(snap.m6, snap.x, P.reshape(-1, 3))
    ok = ~np.isnan(v).any(1)
    G = np.full(len(v), np.inf)
    if ok.any():
        G[ok] = least_gap_of(np.linalg.eigvalsh(SD.from6(v[ok])))
    G = G.reshape(A.shape)
    cl = plane_clusters(a, a, G, snap.gc, region=(A ** 2 + B ** 2 <= R * R))
    strands = []
    for q in cl:
        cpt = np.asarray(center) + q["centroid"][0] * e1 + q["centroid"][1] * e2
        hr = snap.hol(cpt, normal, 1.0)
        strands.append(dict(point=cpt.tolist(), cls=hr["cls"], element=hr.get("element")))
    out["strands"] = strands
    return out


# ----------------------------------------------------------------------------- the configuration of a snapshot

def configuration(snap, zA, zB):
    """The configurations of E.9 that hold at a snapshot (a set), and what decided them."""
    ports, comps, clab = ports_and_components(snap)
    info = dict(ports=[dict(name=p["name"], component=p["component"], centroid=p["centroid"]) for p in ports])
    labels = set()
    holders = {lid: sorted(p["name"] for p in ps) for lid, ps in comps.items()}
    info["components"] = list(holders.values())
    xs = lambda L: [n for n in L if n[0] == "x"]  # noqa: E731
    ys = lambda L: [n for n in L if n[0] == "y"]  # noqa: E731
    touch = any(xs(L) and ys(L) for L in holders.values())
    info["touch"] = bool(touch)
    order = None if (zA is None or zB is None) else (1 if zA > zB else -1)
    info["order"] = order
    all4 = [lid for lid, L in holders.items() if sorted(L) == ["x+", "x-", "y+", "y-"]]
    if len(holders) == 1 and all4:
        lid = all4[0]
        pr = pairing(snap, clab, lid, comps[lid])
        info["pairing"] = dict(sums=pr["sums"], junction=pr["junction_pairing"], m=pr["m"], middle=pr["middle"])
        if pr["cross"] and pr["m"] >= 0.5 and pr["middle"] is not None:
            e = np.asarray(pr["middle"]["ends"])
            nrm = e[1] - e[0]
            if np.linalg.norm(nrm) > 0:
                pl = plane_read(snap, pr["middle"]["midpoint"], nrm, "bridge")
                info["bridge_plane"] = pl
                if pl["valid"] and pl["cls"] == "I":
                    labels.add("BRIDGE")
        if order == -1 and zA is not None:
            zm = 0.5 * (zA + zB)
            pl = plane_read(snap, (snap.center[0], snap.center[1], zm), (0, 0, 1), "tether")
            info["tether_plane"] = pl
            if pl["valid"] and pl["cls"] == "-1":
                labels.add("TETHER")
    if len(holders) == 1:
        lid = list(holders)[0]
        if len(holders[lid]) == 2:
            pts = two_port_path(snap, clab, lid, comps[lid])
            nrm = np.asarray(comps[lid][1]["centroid"]) - np.asarray(comps[lid][0]["centroid"])
            mid = pts[len(pts) // 2]
            pl = plane_read(snap, mid, nrm, "bridge_continued")
            info["bridge_continued_plane"] = pl
            if pl["valid"] and pl["cls"] == "I":
                labels.add("BRIDGE, CONTINUED")
    if holders and all(len(xs(L)) == 1 and len(ys(L)) == 1 and len(L) == 2 for L in holders.values()):
        labels.add("RECONNECT")
    if all(len(xs(L)) <= 1 and len(ys(L)) <= 1 for L in holders.values()):
        labels.add("RECONNECT, CONTINUED")
    if len(holders) == 2 and sorted(holders.values()) == [["x+", "x-"], ["y+", "y-"]]:
        if order == 1:
            labels.add("APART, KEPT")
        elif order == -1:
            labels.add("APART, REVERSED")
    return labels, info


# ----------------------------------------------------------------------------- the words from the history

CONT = {"BRIDGE": ("BRIDGE", {"BRIDGE", "BRIDGE, CONTINUED"}), "RECONNECT": ("RECONNECT", {"RECONNECT", "RECONNECT, CONTINUED"}),
        "REBOUND": ("APART, KEPT", {"APART, KEPT"}), "TETHER": ("TETHER", {"TETHER"}), "PASS": ("APART, REVERSED", {"APART, REVERSED"})}


def history_word(times, labels, touch, d, t_end, same_class=False):
    """The word of E.9 from the history. labels: list of sets; touch: list of bools; d: list (None after the touch).
    Returns dict(word, why, ...)."""
    n = len(times)
    it = next((i for i in range(n) if touch[i]), None)
    out = dict(touch_index=it, touch_time=(times[it] if it is not None else None))
    if it is None:
        dv = [(times[i], d[i]) for i in range(n) if d[i] is not None]
        if not dv:
            out.update(word=None, why="no distance read")
            return out
        tmin, dmin = min(dv, key=lambda q: q[1])
        out.update(d_min=dmin, t_dmin=tmin)
        if not all("APART, KEPT" in labels[i] for i in range(n)):
            bad = [times[i] for i in range(n) if "APART, KEPT" not in labels[i]]
            out.update(word=None, why="no label: never touched, but not APART, KEPT at every snapshot (first at t = %g)" % bad[0])
            return out
        if tmin >= t_end - 2 - 1e-9:
            out.update(word=None, why="no label: APPROACHING (the least d in the last 2)")
            return out
        out.update(word="HANG", why="never touched; APART, KEPT at every snapshot; least d before t_end - 2")
        return out
    dv = [(times[i], d[i]) for i in range(it + 1) if d[i] is not None]
    if dv:
        tmin, dmin = min(dv, key=lambda q: q[1])
        out.update(d_min=dmin, t_dmin=tmin)
    for s in range(it, n - WINDOW + 1):
        hits = []
        for word, (start, cont) in CONT.items():
            if start in labels[s] and all(labels[k] & cont for k in range(s, s + WINDOW)):
                if word == "REBOUND" and not all("APART, KEPT" in labels[k] for k in range(s, s + WINDOW)):
                    continue
                hits.append(word)
        if hits:
            out["window_start"] = times[s]
            if len(hits) > 1:
                out.update(word=None, why="no label: two words at the first window (%s)" % ", ".join(hits))
                return out
            w = hits[0]
            cont = CONT[w][1]
            later = [k for k in range(s + WINDOW, n) if not (labels[k] & cont)]
            if later:
                out.update(word=None, why="no label: UNSETTLED (%s window at t = %g, then %s at t = %g)" % (w, times[s], sorted(labels[later[0]]) or "no configuration", times[later[0]]),
                           first_window_word=w)
                return out
            if w == "PASS" and not same_class:
                out.update(word=None, why="no label: PASS for a J / K pair, flagged as a fault of the reader or the seed", first_window_word=w)
                return out
            out.update(word=w, why="first window after the touch at t = %g, the same later" % times[s])
            return out
    out.update(word=None, why="no label: NOT SETTLED (no window after the touch)")
    return out


def first_draft_word(labels, touch):
    """The failing input of W1: one window at the end of the read, no continuations, no REBOUND."""
    last = labels[-WINDOW:]
    for w, need in (("HANG", "APART, KEPT"), ("BRIDGE", "BRIDGE"), ("TETHER", "TETHER"), ("RECONNECT", "RECONNECT"), ("PASS", "APART, REVERSED")):
        if all(need in L for L in last):
            if w == "HANG" and any(touch):
                return None
            return w
    return None


# ----------------------------------------------------------------------------- the reading of a run (one row)

def read_history(snaps_iter, delta, seeded, lines=("A", "B"), d0=3.0, gc=None, t_end=19.0, pieces=True, same_class=False):
    """Reads a sequence of snapshots (Snap objects or callables returning one, in time order). Tracks, d, order,
    configurations, the word, and the precondition. Returns a dict."""
    prev = {"A": {c: np.array([0.0, d0]) for c in TRACK_PLANES}, "B": {c: np.array([0.0, -d0]) for c in TRACK_PLANES}}
    rec = []
    touched = False
    for sn in snaps_iter:
        tr = {}
        for L in lines:
            tr[L] = track_line(sn, L, prev[L])
            for c, p in tr[L].items():
                if p is not None:
                    prev[L][c] = p
        zA = height(tr["A"]) if "A" in lines else None
        zB = height(tr["B"]) if "B" in lines else None
        r = dict(t=sn.t, rho=sn.rho, zA=zA, zB=zB)
        pa = tr["A"].get(0.0) if "A" in lines else None
        pb = tr["B"].get(0.0) if "B" in lines else None
        if len(lines) == 2:
            labels, info = configuration(sn, zA, zB)
            r["labels"] = sorted(labels)
            r["info"] = info
            touched = touched or info["touch"]
            r["touch"] = bool(info["touch"])
            if not touched and pa is not None and pb is not None:
                r["d"] = float(np.linalg.norm(np.array([0.0, pa[0], pa[1]]) - np.array([pb[0], 0.0, pb[1]])))
            else:
                r["d"] = None
        r["tracks"] = {L: {str(c): (None if p is None else [float(q) for q in p]) for c, p in tr[L].items()} for L in lines}
        if sn.m6 is not None:
            r["classes_f"] = {L: classes_f(sn, L, tr[L]) for L in lines}
            r["labels_h"] = {}
            for L in lines:
                lab = {}
                for c, p in tr[L].items():
                    if p is None:
                        continue
                    lp = np.linalg.eigvalsh(SD.from6(interp(sn.m6, sn.x, to3(line_dir(L), c, p)[None])[0]))
                    lab[str(c)] = label_h(lp, delta)
                r["labels_h"][L] = lab
            r["_tracks_raw"] = tr
        rec.append(r)
    return rec


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, set):
        return sorted(o)
    return o


# ----------------------------------------------------------------------------- (g) the speed estimators

def lsq_slope(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    A = np.stack([t, np.ones_like(t)], 1)
    return float(np.linalg.lstsq(A, y, rcond=None)[0][0])


def pulse_position(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    w = ys * ys
    return float((xs * w).sum() / w.sum()) if w.sum() > 0 else np.nan


# ============================================================================= the reader controls (--selftest)

SPACINGS = (0.5, 0.375)


def cube(half, h):
    return SD.axis(half, h)


def snap_of(fn, half, h, delta, rho=None, t=0.0, dtype=float):
    x = cube(half, h)
    m6 = SD.grid_m6(x, fn, dtype=dtype)
    return Snap(x, t, half - 0.5 if rho is None else rho, delta, m6=m6)


def h_one(sn, center, normal, r, **kw):
    q = sn.hol(center, normal, r, **kw)
    return dict(cls=q["cls"], raw=q.get("raw_class"), valid=q["valid"], least_gap=q.get("least_gap"), step=q.get("max_step_deg"),
                dist_q8=q.get("dist_q8"), reason=q.get("reason"))


def control_h1(delta=0.32):
    out = dict(cases=[], failing=[])
    ok = True
    for h in SPACINGS:
        for cls in "IJK":
            sn = snap_of(lambda X, Y, Z: SD.line_M(X, Y, Z, delta, cls, 0.8), 6.0, h, delta)
            a = h_one(sn, (0, 0, 0), (0, 0, 1), 3.0)
            b = h_one(sn, (4.0, 0, 0), (0, 0, 1), 1.5)
            good = a["valid"] and a["cls"] == cls and b["valid"] and b["cls"] == "1"
            ok &= good
            out["cases"].append(dict(h=h, cls=cls, around=a, beside=b, passed=bool(good)))
            f = h_one(sn, (0, 0, 0), (0, 0, 1), 3.0, sign_choice=False)
            out["failing"].append(dict(h=h, cls=cls, around_without_sign_choice=f, fails=bool(not (f["valid"] and f["cls"] == cls))))
    out["passed"] = bool(ok)
    out["failing_input_fails"] = bool(any(q["fails"] for q in out["failing"]))
    return out


def control_h2(delta=0.32):
    out = dict(cases=[])
    ok, fail = True, True
    for h in SPACINGS:
        for cls in "IK":
            sn = snap_of(lambda X, Y, Z: SD.line_M(X, Y, Z, delta, cls, 0.8, turn=1.0), 6.0, h, delta)
            a = h_one(sn, (0, 0, 0), (0, 0, 1), 3.0)
            f = h_one(sn, (0, 0, 0), (0, 0, 1), 3.0, so3=True)
            ok &= a["valid"] and a["cls"] == "-1"
            fail &= f["cls"] == "1"
            out["cases"].append(dict(h=h, axis=cls, lifted=a, so3_reader=f))
    out["passed"] = bool(ok)
    out["failing_input_fails"] = bool(fail)
    return out


def control_h3(delta=0.32):
    out = dict(cases=[])
    ok = True
    p1, p2 = (-2.0, 0.0), (2.0, 0.0)
    for h in SPACINGS:
        sn = snap_of(lambda X, Y, Z: SD.strands_M(X, Y, Z, delta, [dict(pos=p1, cls="J"), dict(pos=p2, cls="K")], 0.6), 6.0, h, delta)
        a, b, c = h_one(sn, (*p1, 0), (0, 0, 1), 1.5), h_one(sn, (*p2, 0), (0, 0, 1), 1.5), h_one(sn, (0, 0, 0), (0, 0, 1), 4.0)
        g = a["cls"] == "J" and b["cls"] == "K" and c["cls"] == "I" and a["valid"] and b["valid"] and c["valid"]
        out["cases"].append(dict(h=h, pair="J, K", around_J=a, around_K=b, around_both=c, passed=bool(g)))
        ok &= g
        for sense, want in ((1.0, "-1"), (-1.0, "1")):
            sn = snap_of(lambda X, Y, Z: SD.strands_M(X, Y, Z, delta, [dict(pos=p1, cls="K"), dict(pos=p2, cls="K", sense=sense)], 0.6), 6.0, h, delta)
            c = h_one(sn, (0, 0, 0), (0, 0, 1), 4.0)
            g = c["valid"] and c["cls"] == want
            out["cases"].append(dict(h=h, pair="K, K", sense="same" if sense > 0 else "opposite", around_both=c, want=want, passed=bool(g)))
            ok &= g
    # failing input: the two lines in one support (no half-spaces, no core blend)

    def one_support(X, Y, Z):
        t1 = 0.5 * np.arctan2(Y - p1[1], X - p1[0])
        t2 = 0.5 * np.arctan2(Y - p2[1], X - p2[0])
        return SD.compose(SD.rot(SD.AXIS["K"], t2), np.broadcast_to(SD.dvals(delta), X.shape + (3,)), SD.rot(SD.AXIS["J"], t1))
    p1, p2 = (0.0, -2.0), (0.0, 2.0)  # the branch cut of the outer line (along -x) then crosses the circle off the axis of the pair
    sn = snap_of(one_support, 6.0, 0.5, delta)
    f = h_one(sn, (0, 0, 0), (0, 0, 1), 4.0)
    fa, fb = h_one(sn, (*p1, 0), (0, 0, 1), 1.5), h_one(sn, (*p2, 0), (0, 0, 1), 1.5)
    met = fa["valid"] and fb["valid"] and f["valid"] and fa["cls"] == "J" and fb["cls"] == "K" and f["cls"] == "I"
    out["failing"] = dict(input="the two lines in one support", around_J=fa, around_K=fb, around_both=f, largest_jump=largest_jump(sn.m6),
                          fails=bool(not met))
    out["passed"] = bool(ok)
    out["failing_input_fails"] = out["failing"]["fails"]
    return out


def pair_fn(delta, ca, cb, d0=3.0, rs=0.6, u=0.0, t=0.0, A_on=True, B_on=True, order="AB"):
    return lambda X, Y, Z: SD.pair_M(X, Y, Z, delta, ca, cb, d0, rs, u, t, A_on, B_on, order)


def control_h4(delta=0.32):
    out = dict(cases=[])
    same = True
    for cls in "IJK":
        x = cube(6.0, 0.5)
        m6 = SD.grid_m6(x, lambda X, Y, Z: SD.line_M(X, Y, Z, delta, cls, 0.8))
        a = holonomy(m6, x, (0, 0, 0), (0, 0, 1), 3.0, delta)
        b = holonomy(m6.astype(np.float32), x, (0, 0, 0), (0, 0, 1), 3.0, delta)
        same &= a["cls"] == b["cls"]
        out["cases"].append(dict(field="line " + cls, float64=a["cls"], float32=b["cls"]))
    x = cube(6.0, 0.5)
    m6 = SD.grid_m6(x, pair_fn(delta, "J", "K"))
    for nm, (c, nrm) in dict(A=((0, 0, 3), (1, 0, 0)), B=((0, 0, -3), (0, 1, 0))).items():
        a = holonomy(m6, x, c, nrm, 2.0, delta)
        b = holonomy(m6.astype(np.float32), x, c, nrm, 2.0, delta)
        same &= a["cls"] == b["cls"]
        out["cases"].append(dict(field="pair seed, line " + nm, float64=a["cls"], float32=b["cls"]))
    out["same_classes"] = bool(same)
    out["print"] = True
    return out


def control_h5(delta=0.32):
    out = dict(cases=[])
    ok, fail = True, True
    for h in SPACINGS:
        sn = snap_of(lambda X, Y, Z: SD.line_M(X, Y, Z, delta, "J", 0.8), 6.0, h, delta)
        a = h_one(sn, (0, 0, 0), (0, 0, 1), 0.3)
        f = h_one(sn, (0, 0, 0), (0, 0, 1), 0.3, gap_bound=False)
        ok &= not a["valid"]
        fail &= f["valid"] and f["cls"] != "INVALID"
        out["cases"].append(dict(h=h, read=a, without_gap_bound=f))
    out["passed"] = bool(ok)
    out["failing_input_fails"] = bool(fail)
    return out


def largest_jump(m6):
    M = SD.from6(m6)
    j = 0.0
    for ax in range(3):
        d = np.diff(M, axis=ax)
        j = max(j, float(np.sqrt((d ** 2).sum((-1, -2))).max()))
    return j


def control_h6():
    out = dict(cases=[])
    ok = True
    for delta, ca, cb in ((0.32, "J", "K"), (0.32, "K", "K"), (0.5, "J", "K")):
        for h in SPACINGS:
            x = cube(6.0, h)
            m6 = SD.grid_m6(x, pair_fn(delta, ca, cb))
            m6b = SD.grid_m6(x, pair_fn(delta, ca, cb, order="BA"))
            jA = largest_jump(SD.grid_m6(x, pair_fn(delta, ca, cb, B_on=False)))
            jB = largest_jump(SD.grid_m6(x, pair_fn(delta, ca, cb, A_on=False)))
            jp = largest_jump(m6)
            r = dict(delta=delta, pair=ca + "/" + cb, h=h, orders_max_difference=float(np.abs(m6 - m6b).max()), jump_pair=jp,
                     jump_one_line=max(jA, jB), jump_A_alone=jA, jump_B_alone=jB)
            r["A_x0"] = holonomy(m6, x, (0, 0, 3), (1, 0, 0), 2.0, delta)["cls"]
            r["A_x4"] = holonomy(m6, x, (4, 0, 3), (1, 0, 0), 2.0, delta)["cls"]
            r["B_y0"] = holonomy(m6, x, (0, 0, -3), (0, 1, 0), 2.0, delta)["cls"]
            r["B_ym4"] = holonomy(m6, x, (0, -4, -3), (0, 1, 0), 2.0, delta)["cls"]
            r["horizontal_z15"] = holonomy(m6, x, (0, 0, 1.5), (0, 0, 1), 4.0, delta)["cls"]
            g = (r["A_x0"] == ca and r["A_x4"] == ca and r["B_y0"] == cb and r["B_ym4"] == cb and r["horizontal_z15"] == "1"
                 and r["orders_max_difference"] == 0.0 and abs(jp - max(jA, jB)) <= 1e-9 * max(jA, jB))
            r["passed"] = bool(g)
            ok &= g
            out["cases"].append(r)
    x = cube(6.0, 0.5)
    m6 = SD.grid_m6(x, lambda X, Y, Z: SD.harmonic_product_M(X, Y, Z, 0.32, "J", "K", 3.0))
    hA = holonomy(m6, x, (0, 0, 3), (1, 0, 0), 2.0, 0.32)
    out["failing"] = dict(input="the harmonic product", jump=largest_jump(m6), A_x0=hA["cls"], A_x0_step=hA.get("max_step_deg"),
                          fails=bool(largest_jump(m6) > 2 * out["cases"][0]["jump_one_line"] and not hA["valid"]))
    out["passed"] = bool(ok)
    out["failing_input_fails"] = out["failing"]["fails"]
    return out


def control_h7(delta=0.32):
    out = dict(cases=[])
    ok = True
    S = lambda pos, cls, sense=1.0, turn=0.5: dict(pos=pos, cls=cls, sense=sense, turn=turn)  # noqa: E731
    cases = [("one -1 line", [S((0, 0), "I", turn=1.0)], "-1", 1), ("rung of two I", [S((-1.5, 0), "I"), S((1.5, 0), "I")], "-1", 2),
             ("rung of two J", [S((-1.5, 0), "J"), S((1.5, 0), "J")], "-1", 2), ("rung of two K", [S((-1.5, 0), "K"), S((1.5, 0), "K")], "-1", 2),
             ("one I line", [S((0, 0), "I")], "I", 1), ("a J and a K strand", [S((-1.5, 0), "J"), S((1.5, 0), "K")], "I", 2),
             ("two I of opposite senses", [S((-1.5, 0), "I"), S((1.5, 0), "I", -1.0)], "1", 2)]
    for h in SPACINGS:
        for name, strands, want, npierce in cases:
            sn = snap_of(lambda X, Y, Z: SD.strands_M(X, Y, Z, delta, strands, 0.6), 6.0, h, delta, rho=6.0)
            reads = [h_one(sn, (0, 0, 0), (0, 0, 1), r) for r in (3.0, 5.0)]
            pl = plane_read(sn, (0, 0, 0), (0, 0, 1), "test")
            g = all(q["valid"] and q["cls"] == want for q in reads) and len(pl["strands"]) == npierce
            ok &= g
            out["cases"].append(dict(h=h, case=name, want=want, reads=reads, piercings=len(pl["strands"]),
                                     strand_classes=[q["cls"] for q in pl["strands"]], passed=bool(g)))
        sn = snap_of(lambda X, Y, Z: SD.line_M(Y, Z + 1.5, X, delta, "J", 0.6), 6.0, h, delta, rho=6.0)
        a = h_one(sn, (0, 0, 0), (0, 0, 1), 3.0)
        g = a["valid"] and a["cls"] == "1"
        ok &= g
        out["cases"].append(dict(h=h, case="a J line along x 1.5 below", want="1", reads=[a], passed=bool(g)))
    sn = snap_of(lambda X, Y, Z: SD.strands_M(X, Y, Z, delta, [S((-1.5, 0), "I"), S((1.5, 0), "I")], 0.6), 6.0, 0.5, delta)
    f = h_one(sn, (-1.5, 0, 0), (0, 0, 1), 1.0)
    out["failing"] = dict(input="a circle around one strand of a rung", read=f, fails=bool(f["cls"] != "-1"))
    gaps = [q["least_gap"] for c in out["cases"] for q in c["reads"] if q["least_gap"] is not None]
    out["least_gap"] = float(min(gaps))
    out["passed"] = bool(ok)
    out["failing_input_fails"] = out["failing"]["fails"]
    return out


def control_h8():
    out = dict(cases=[])
    ok = True
    for delta in (0.32, 0.5):
        for h in SPACINGS:
            for s in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
                p1, p2 = (-s / 2, 0.0), (s / 2, 0.0)
                sn = snap_of(lambda X, Y, Z: SD.strands_M(X, Y, Z, delta, [dict(pos=p1, cls="I"), dict(pos=p2, cls="K")], 0.6), 6.0, h, delta)
                rec = dict(delta=delta, h=h, separation=s, circles=[])
                good = True
                for pos, cls in ((p1, "I"), (p2, "K")):
                    for r in (0.75, 1.0, 1.5):
                        if r >= s:
                            continue
                        q = h_one(sn, (*pos, 0), (0, 0, 1), r)
                        rec["circles"].append(dict(piece=cls, radius=r, **q))
                        if q["cls"] not in (cls, "INVALID"):
                            good = False
                        if s >= 1.5 and r == 0.75 and not (q["valid"] and q["cls"] == cls):
                            good = False
                both = h_one(sn, (0, 0, 0), (0, 0, 1), s / 2 + 1.5)
                rec["around_both"] = both
                if s >= 1.5 and not (both["valid"] and both["cls"] == "J"):
                    good = False
                rec["pieces_print"] = pieces_j(sn, 2, {0.0: np.array([0.0, 0.0])}, planes=(0.0,))
                rec["passed"] = bool(good)
                ok &= good
                out["cases"].append(rec)
            sn = snap_of(lambda X, Y, Z: SD.line_M(X, Y, Z, delta, "J", 0.6), 6.0, h, delta)
            pj = pieces_j(sn, 2, {0.0: np.array([0.0, 0.0])}, planes=(0.0,))[0.0]
            good = len(pj["clusters"]) == 1 and isinstance(pj["clusters"][0]["holonomy"], dict) and pj["clusters"][0]["holonomy"]["cls"] == "J" \
                and pj["clusters"][0]["holonomy"]["radius"] == 0.75
            ok &= good
            out["cases"].append(dict(delta=delta, h=h, single_J_line=pj, passed=bool(good)))
    sn = snap_of(lambda X, Y, Z: SD.strands_M(X, Y, Z, 0.32, [dict(pos=(-0.5, 0), cls="I"), dict(pos=(0.5, 0), cls="K")], 0.6), 6.0, 0.5, 0.32)
    f1 = h_one(sn, (-0.5, 0, 0), (0, 0, 1), 1.5)
    f2 = h_one(sn, (-0.5, 0, 0), (0, 0, 1), 1.0)
    out["failing"] = dict(input="pair 1.0 apart at delta 0.32: radius 1.5 about one piece; radius 1.0 across the other", r15=f1, r10=f2,
                          fails=bool(f1["valid"] and f1["cls"] == "J" and not f2["valid"]))
    out["passed"] = bool(ok)
    out["failing_input_fails"] = out["failing"]["fails"]
    return out


# ----------------------------------------------------------------------------- synthetic gap fields (P1, W1)

def seg_dist(P, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-300), 0, 1)
    return np.linalg.norm(P - (a + t[..., None] * ab), axis=-1)


def poly_gap(x, segs, mode, gfar=0.32, rc=0.6):
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    P = np.stack([X, Y, Z], -1)
    d = np.full(X.shape, np.inf)
    for a, b in segs:
        d = np.minimum(d, seg_dist(P, a, b))
    if mode == "tube":
        return np.where(d <= rc, 0.0, gfar)
    return gfar * (1.0 - np.exp(-(d / rc) ** 2))


def lineA(z, L=9.0):
    return [((-L, 0, z), (L, 0, z))]


def lineB(z, L=9.0):
    return [((0, -L, z), (0, L, z))]


def control_p1():
    x = cube(6.0, 0.25)
    j = 2.1 / np.sqrt(2)
    shapes = dict(
        H_bridge=[((j, j, 0), (9, 0, 0)), ((j, j, 0), (0, 9, 0)), ((-j, -j, 0), (-9, 0, 0)), ((-j, -j, 0), (0, -9, 0)), ((-j, -j, 0), (j, j, 0))],
        H_tether=lineA(1.5) + lineB(-1.5) + [((0, 0, 1.5), (0, 0, -1.5))],
        X=lineA(0.0) + lineB(0.0),
        two_lines=lineA(3.0) + lineB(-3.0),
        two_L=[((9, 0, 0), (1.5, 0, 0)), ((1.5, 0, 0), (0, 1.5, 0)), ((0, 1.5, 0), (0, 9, 0)),
               ((-9, 0, 0), (-1.5, 0, 0)), ((-1.5, 0, 0), (0, -1.5, 0)), ((0, -1.5, 0), (0, -9, 0))],
        failing_tether_16=lineA(0.8) + lineB(-0.8) + [((0, 0, 0.8), (0, 0, -0.8))])
    out = {}
    for name, segs in shapes.items():
        sn = Snap(x, 0.0, 6.0, 0.32, gap=poly_gap(x, segs, "tube", rc=0.8))
        ports, comps, clab = ports_and_components(sn)
        rec = dict(components=[sorted(p["name"] for p in ps) for ps in comps.values()])
        if len(comps) == 1 and len(ports) == 4:
            lid = list(comps)[0]
            pr = pairing(sn, clab, lid, comps[lid])
            rec.update(junction_pairing=pr["junction_pairing"], cross=pr["cross"], m=pr["m"], sums=pr["sums"])
        out[name] = rec
    ok = (out["H_bridge"].get("cross") is True and out["H_bridge"]["m"] >= 0.5
          and out["H_tether"].get("junction_pairing") == "same" and out["X"].get("m", 9) < 0.5
          and sorted(out["two_lines"]["components"]) == [["x+", "x-"], ["y+", "y-"]]
          and len(out["two_L"]["components"]) == 2 and all(sorted(n[0] for n in c) == ["x", "y"] for c in out["two_L"]["components"]))
    return dict(shapes=out, passed=bool(ok), failing_input_fails=bool(out["failing_tether_16"].get("m", 0) < 0.5))


def w1_sequences():
    """name -> (t_end, function t -> (segments, middle class dict for the plane reads), expected word, same_class)."""
    def approach(t, rate=2.0):
        s = 6 - rate * t
        return lineA(s / 2) + lineB(-s / 2)

    def hang(t):
        s = 6 - 0.6 * t if t <= 4 else 3.6 + 0.35 * (t - 4)
        return lineA(s / 2) + lineB(-s / 2), {}

    def approaching(t):
        s = 6 - 0.4 * t
        return lineA(s / 2) + lineB(-s / 2), {}

    def rebound(t):
        s = 6 - 1.5 * t if t <= 3.6 else min(4.0, 0.6 + 1.0 * (t - 3.6))
        return lineA(s / 2) + lineB(-s / 2), {}

    def bridge_at(L):
        j = L / np.sqrt(2)
        return [((j, j, 0), (9, 0, 0)), ((j, j, 0), (0, 9, 0)), ((-j, -j, 0), (-9, 0, 0)), ((-j, -j, 0), (0, -9, 0)), ((-j, -j, 0), (j, j, 0))]

    def recon_at(c):
        return [((9, 0, 0), (c, 0, 0)), ((c, 0, 0), (0, c, 0)), ((0, c, 0), (0, 9, 0)),
                ((-9, 0, 0), (-c, 0, 0)), ((-c, 0, 0), (0, -c, 0)), ((0, -c, 0), (0, -9, 0))]

    def bridge(t):
        if t <= 3:
            return approach(t), {}
        return bridge_at(t - 3), {"bridge": "I", "bridge_continued": "I"}

    def recon(t):
        if t <= 3:
            return approach(t), {}
        return recon_at(1.5 * (t - 3)), {}

    def tether(t, rung=False):
        s = max(-4.0, 6 - 2 * t)
        segs = lineA(s / 2) + lineB(-s / 2)
        if t > 3:
            if rung:
                segs += [((1.5, 0, s / 2), (0, 1.5, -s / 2)), ((-1.5, 0, s / 2), (0, -1.5, -s / 2))]
            else:
                segs += [((0, 0, s / 2), (0, 0, -s / 2))]
            return segs, {"tether": "-1"}
        return segs, {}

    def passing(t):
        s = max(-4.0, 6 - 2 * t)
        return lineA(s / 2) + lineB(-s / 2), {}

    def bridge_then(t):
        if t <= 3:
            return approach(t), {}
        if t <= 6:
            return bridge_at(t - 3), {"bridge": "I", "bridge_continued": "I"}
        return recon_at(1.5 * (t - 6) + 1.0), {}

    return dict(hang=(10.0, hang, "HANG", False), approaching=(10.0, approaching, None, False), rebound=(12.0, rebound, "REBOUND", False),
                bridge=(13.0, bridge, "BRIDGE", False), reconnect=(12.0, recon, "RECONNECT", False),
                tether_one=(12.0, lambda t: tether(t), "TETHER", False), tether_rung=(12.0, lambda t: tether(t, True), "TETHER", False),
                passing=(12.0, passing, "PASS", True), bridge_then_reconnect=(12.0, bridge_then, None, False))


def control_w1():
    x = cube(6.0, 0.25)
    out = {}
    ok, fail = True, True
    want_why = dict(approaching="APPROACHING", bridge_then_reconnect="UNSETTLED")
    for name, (t_end, fn, want, same) in w1_sequences().items():
        times = np.arange(0.0, t_end + 1e-9, 0.25)

        def snaps():
            for t in times:
                segs, mid = fn(t)
                pc = lambda sn, kind, mid=mid: dict(kind=kind, valid=True, cls=mid.get(kind, "1"), strands=[])  # noqa: E731
                yield Snap(x, t, 6.0, 0.32, gap=poly_gap(x, segs, "smooth"), plane_class=pc)
        rec = read_history(snaps(), 0.32, None, t_end=t_end)
        labels = [set(r["labels"]) for r in rec]
        word = history_word([r["t"] for r in rec], labels, [r["touch"] for r in rec], [r["d"] for r in rec], t_end, same_class=same)
        fd = first_draft_word(labels, [r["touch"] for r in rec])
        good = word["word"] == want and (want is not None or want_why[name] in word["why"])
        ok &= good
        out[name] = dict(word=word["word"], why=word["why"], d_min=word.get("d_min"), touch_time=word.get("touch_time"),
                         window_start=word.get("window_start"), first_draft_rule=fd, want=want or want_why[name], passed=bool(good),
                         configurations=[[r["t"], r["labels"]] for r in rec])
    fail = all(out[n]["first_draft_rule"] is None for n in ("bridge", "reconnect", "rebound"))
    return dict(sequences=out, passed=bool(ok), failing_input_fails=bool(fail))


# ----------------------------------------------------------------------------- W2, S

def slab_reader(sn, line):
    """The failing input of W2: the nodes of least gap in the plane x = 0 (A) or y = 0 (B), every core node of the
    plane eligible (the slab holds the other line)."""
    u, v, G = sn.plane(line_dir(line), 0.0)
    U, V = np.meshgrid(u, v, indexing="ij")
    g0 = G.min()
    tie = G <= g0 + 1e-12
    return dict(tied_nodes=int(tie.sum()), least_gap=float(g0), z=float(V[tie].mean()))


def control_w2():
    out = dict(cases=[])
    ok = True
    for h in SPACINGS:
        x = cube(6.0, h)
        for ca, cb in (("J", "K"), ("K", "K")):
            sn = Snap(x, 0.0, 6.0, 0.32, m6=SD.grid_m6(x, pair_fn(0.32, ca, cb)))
            rec = read_history([sn], 0.32, None)[0]
            g = rec["d"] is not None and abs(rec["d"] - 6.0) <= 1e-4 and rec["zA"] > rec["zB"]
            ok &= g
            out["cases"].append(dict(h=h, pair=ca + "/" + cb, d=rec["d"], zA=rec["zA"], zB=rec["zB"], passed=bool(g)))
            if ca == "J":
                sa, sb = slab_reader(sn, "A"), slab_reader(sn, "B")
                out.setdefault("failing", []).append(dict(h=h, slab_A=sa, slab_B=sb, order_read_reversed=bool(sa["z"] < sb["z"])))
        seps = [6.0 - 0.3 * k for k in range(14)]

        def snaps():
            for s in seps:
                yield Snap(x, 0.0, 6.0, 0.32, m6=SD.grid_m6(x, pair_fn(0.32, "J", "K", d0=s / 2)))
        rec = read_history(snaps(), 0.32, None)
        errs = [abs(r["d"] - s) if r["d"] is not None else np.inf for r, s in zip(rec, seps)]
        kept = all(r["zA"] is not None and r["zB"] is not None and r["zA"] > r["zB"] for r in rec)
        g = max(errs) <= 0.15 and kept
        ok &= g
        out["cases"].append(dict(h=h, approach=[dict(true=s, d=r["d"]) for r, s in zip(rec, seps)], largest_error=float(max(errs)),
                                 order_kept=bool(kept), passed=bool(g)))
    out["passed"] = bool(ok)
    out["failing_input_fails"] = bool(all(q["order_read_reversed"] for q in out["failing"]))
    return out


def moving_heights(snaps, line, d0):
    """(g): off-center heights of one line alone (planes 0, +-1, +-2) at each snapshot; and the node-located
    height in the plane 0 (the failing input of S)."""
    prev = {c: np.array([0.0, d0 if line == "A" else -d0]) for c in TRACK_PLANES}
    ts, zs, zn = [], [], []
    for sn in snaps:
        tr = track_line(sn, line, prev, planes=(0.0, 1.0, -1.0, 2.0, -2.0))
        for c, p in tr.items():
            if p is not None:
                prev[c] = p
        z = height(tr, planes=(0.0, 1.0, -1.0, 2.0, -2.0))
        ts.append(sn.t)
        zs.append(np.nan if z is None else z)
        u, v, G = sn.plane(line_dir(line), 0.0)
        U, V = np.meshgrid(u, v, indexing="ij")
        near = (U - prev[0.0][0]) ** 2 + (V - prev[0.0][1]) ** 2 <= 1.0
        Gm = np.where(near, G, np.inf)
        k = np.unravel_index(np.argmin(Gm), G.shape)
        zn.append(float(V[k]))
    return np.array(ts), np.array(zs), np.array(zn)


def line_speed(ts, zs, u):
    w = (ts >= 0.5 - 1e-9) & (ts <= 2.5 / u + 1e-9) & np.isfinite(zs)
    return abs(lsq_slope(ts[w], zs[w]))


def pulse_tracks(snaps, half_read=10.0):
    """The tracked displacement y_c(x) of a line along x in every grid plane |x| <= half_read, per snapshot; and the
    node-located displacement (the failing input)."""
    prev = None
    out = []
    for sn in snaps:
        cs = [c for c in sn.x if abs(c) <= half_read + 1e-9]
        if prev is None:
            prev = {float(c): np.array([0.0, 0.0]) for c in cs}
        ys, yn = [], []
        for c in cs:
            u, v, G = sn.plane(0, float(c))
            p = track_point(u, v, G, prev[float(c)], sn.gc)
            if p is not None:
                prev[float(c)] = p
            ys.append(prev[float(c)][0])
            U, V = np.meshgrid(u, v, indexing="ij")
            near = (U - prev[float(c)][0]) ** 2 + (V - prev[float(c)][1]) ** 2 <= 1.0
            k = np.unravel_index(np.argmin(np.where(near, G, np.inf)), G.shape)
            yn.append(float(U[k]))
        out.append((sn.t, np.array(cs, float), np.array(ys), np.array(yn)))
    return out


def pulse_speed(tracks, base=None, t0=1.0, t1=7.0):
    ts, pos, posn = [], [], []
    for t, cs, ys, yn in tracks:
        if t0 - 1e-9 <= t <= t1 + 1e-9:
            b = 0.0 if base is None else base
            ts.append(t)
            pos.append(pulse_position(cs, ys - b))
            posn.append(pulse_position(cs, yn - (0.0 if base is None else base)))
    ts = np.array(ts)
    return lsq_slope(ts, pos), (posn[-1] - posn[0]) / (ts[-1] - ts[0]), dict(t=ts.tolist(), position=pos)


def pulse_f(x):
    return np.exp(-(x + 4.0) ** 2 / 4.5)


def control_s():
    out = dict(lines=[], pulses=[])
    ok = True
    for h in SPACINGS:
        x = cube(6.0, h)
        for u in (0.3, 0.6):
            for line, cls in (("A", "J"), ("B", "K")):
                times = np.arange(0.0, 2.5 / u + 0.5 + 1e-9, 0.25)
                A_on, B_on = line == "A", line == "B"
                snaps = (Snap(x, t, 6.0, 0.32, m6=SD.grid_m6(x, pair_fn(0.32, "J", "K", u=u, t=t, A_on=A_on, B_on=B_on))) for t in times)
                ts, zs, zn = moving_heights(snaps, line, 3.0)
                v = line_speed(ts, zs, u)
                w = (ts >= 0.5 - 1e-9) & (ts <= 2.5 / u + 1e-9)
                tw, znw = ts[w], zn[w]
                vn = abs((znw[-1] - znw[0]) / (tw[-1] - tw[0]))
                g = abs(v - u) / u <= 0.03
                ok &= g
                out["lines"].append(dict(h=h, u=u, line=line, cls=cls, speed=v, error=abs(v - u) / u, node_two_point=vn,
                                         node_error=abs(vn - u) / u, passed=bool(g)))
        xp = cube(12.0, h)
        for vel in (1.0, 1.1):
            times = np.arange(1.0, 7.0 + 1e-9, 0.25)
            snaps = (Snap(xp, t, 11.5, 0.32, m6=SD.grid_m6(xp, lambda X, Y, Z, t=t: SD.line_M(Y - pulse_f(X - vel * t), Z, X, 0.32, "K", 0.6))) for t in times)
            tr = pulse_tracks(snaps)
            v, vn, ser = pulse_speed(tr)
            g = abs(v - vel) <= 0.005
            ok &= g
            out["pulses"].append(dict(h=h, v=vel, speed=v, error=abs(v - vel), node_two_point=vn, node_error=abs(vn - vel), passed=bool(g)))
    out["passed"] = bool(ok)
    worst_node = max([q["node_error"] for q in out["lines"]])
    worst_pulse_node = max([q["node_error"] for q in out["pulses"]])
    out["failing_input_fails"] = bool(worst_node > 0.03 or worst_pulse_node > 0.005)
    out["failing_worst"] = dict(line=worst_node, pulse=worst_pulse_node)
    return out


CONTROLS = dict(H1=control_h1, H2=control_h2, H3=control_h3, H4=control_h4, H5=control_h5, H6=control_h6, H7=control_h7, H8=control_h8,
                P1=control_p1, W1=control_w1, W2=control_w2, S=control_s)


def selftest(a):
    names = a.only or list(CONTROLS)
    res = {}
    for n in names:
        t0 = time.time()
        r = CONTROLS[n]()
        res[n] = r
        print(n, "passed" if r.get("passed", r.get("same_classes")) else "NOT MET", "| failing input fails:", r.get("failing_input_fails"),
              "| %.1f s" % (time.time() - t0), flush=True)
    res["summary"] = {n: dict(passed=res[n].get("passed", res[n].get("same_classes")), failing_input_fails=res[n].get("failing_input_fails")) for n in names}
    if a.out:
        Path(a.out).write_text(json.dumps(jsonable(res), indent=1) + "\n")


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
