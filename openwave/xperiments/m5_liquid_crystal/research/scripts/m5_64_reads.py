"""M5.64: the readers of section 3 of m5_64_task_details.md (as amended by A2), the word of a static row (section 5),
and the reader controls C1, C1b, C2, C3, C7 (with histories (1), (2) and the static part of (4) of A2), C7b, C7c and
C8 under --selftest.

Frames from M: at each node the eigenvectors in descending eigenvalue are the columns (e1, e2, e3), the third flipped
if the determinant is negative; the unit quaternion of the frame is defined up to Q8. A half turn about e1, e2, e3 is
class I, J, K; the components x, y, z of a link or plaquette element are turns about e1, e2, e3.

(a) nodes: top-closed h < 0.06 (h = l1 - l2), top-open h >= 0.3; lower-closed g23 < 0.04, lower-open g23 >= 0.2;
    the robustness read repeats the closure reads at 0.03 and 0.02.
(b) links: q_n^* q_m assigned its nearest element of Q8 (largest absolute component); margin = largest absolute
    component minus the second; ambiguous below 0.1. Plaquettes: the ordered product of the four links.
(c) B: (i) the Hopf charge of e1, the sign of e1 carried along the lattice (x on the first row, then y, then z),
    read only if no plaquette is of class J or K and no link is ambiguous between elements that act differently on e1
    (an ambiguous link whose two largest absolute components are (scalar, x) or (y, z) does not stop it); flux per
    plaquette = the signed solid angle of its four directors (two triangles); A from curl A = B in the divergence-free
    gauge by FFT on a box padded to twice its width; H = int A . B / (16 pi^2). (ii) the degree of the lifted frame
    (every plaquette the identity, no ambiguous link): the signed count of the tetrahedra (six per cube on one main
    diagonal) whose four corner quaternions hold a fixed point of S^3 in their positive cone, at two points that must
    agree. Integer tolerance 0.15.
(d) the slip signals: WIDE = every non-identity plaquette and every ambiguous link, except a plaquette with a corner,
    or a link with an end, that is not top-open; NARROW = WIDE minus (i) class I plaquettes with a corner that is not
    lower-open and (ii) ambiguous links with an end that is not lower-open whose two largest absolute components are
    (scalar, x) or (y, z).
(e) top-gap closure: a top-closed node, or a plaquette of class J or K with a corner that is not top-open. The closure
    point: the top-closed node of least h, else the node of least h among the corners of those plaquettes. Lower-gap
    closure (printed apart): a lower-closed node, or a class I plaquette with a corner that is not lower-open.
(f) the order of first signals, and the word of a static row (section 5, with A2's repairs of the order rule).
(g) the transverse radius rho_t: about the closure point a cube of half-width 6 h, M interpolated trilinearly on a
    sub-grid of spacing h / 4, Sigma the sub-points with h < s12 / 2 connected (26 neighbors) to the closure point,
    rho_t = max over Sigma of the distance to the nearest sub-point outside Sigma, minus h / 8; beside it the extent
    of the top-closed set, the loop radius and the line length L = sum over the resolved J and K plaquettes of
    h / (|t_x| + |t_y| + |t_z|), t the unit tangent fitted to the plaquette centres within 2 h.
(h) the texture: energy and parts, the energy centroid and rms radius r_E, h_min and the least g23 with positions.

    --selftest NAME[,NAME] --out FILE     NAME among C1, C1b, C2, C3, C7, C7b, C7c, C8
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
import scipy.fft as sfft  # noqa: E402
from numba import njit  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_e_reads as E62  # noqa: E402
import m5_64_energy as EN  # noqa: E402
import m5_64_refs as RF  # noqa: E402

S12, S23 = EN.S12, EN.S23
H_TH = 0.1 * S12
H_OPEN = 0.5 * S12
G_TH = 0.1 * S23
G_OPEN = 0.5 * S23
H_TH_ROB = 0.05 * S12
G_TH_ROB = 0.05 * S23
MARGIN = 0.1
INT_TOL = 0.15
GATE_RHO = 1.25
Q8 = np.array([[1, 0, 0, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, -1, 0, 0], [0, 0, 1, 0], [0, 0, -1, 0], [0, 0, 0, 1],
               [0, 0, 0, -1]], float)
CLS = np.array([0, 1, 2, 2, 3, 3, 4, 4])  # 1, -1, I, J, K
CLASS_NAME = ("1", "-1", "I", "J", "K")
FLIPS_E1 = np.array([False, False, False, False, True, True, True, True])
PROD = np.zeros((8, 8), np.int64)
for _i in range(8):
    for _j in range(8):
        PROD[_i, _j] = int(np.argmax(EN.qmul(Q8[_i], Q8[_j]) @ Q8.T))
INV = np.array([int(np.argmax(EN.qconj(Q8[_i]) @ Q8.T)) for _i in range(8)])
PAIRS = ((0, 1), (0, 2), (1, 2))
HOPF_SIGN = 1.0  # fixed so that the kit's seed reads +1 (control C1)
DEG_SIGN = -1.0  # fixed so that the kit's seed reads +1 (control C1)
DEG_POINTS = np.array([[0.31, -0.52, 0.66, 0.44], [-0.58, 0.23, 0.37, -0.69]])
DEG_POINTS = DEG_POINTS / np.linalg.norm(DEG_POINTS, axis=1, keepdims=True)
WORK = RF.WORK


# ----------------------------------------------------------------------------- frames, links, plaquettes

def frames(M):
    N0, N1, N2 = M.shape[:3]
    lam = np.empty((N0, N1, N2, 3))
    F = np.empty((N0, N1, N2, 3, 3))
    EN.eig_field(np.ascontiguousarray(M), lam, F)
    neg = np.linalg.det(F) < 0
    F[neg, :, 2] *= -1.0
    return lam, F


def quats(F):
    return E62.quat(F)


def links_of(q):
    """Per axis: element index (0..7), margin, and whether the two largest absolute components are (scalar, x) or
    (y, z) (a turn about e1 up to Q8)."""
    out = []
    for ax in range(3):
        n = q.shape[ax]
        a = np.take(q, np.arange(n - 1), axis=ax)
        b = np.take(q, np.arange(1, n), axis=ax)
        rel = EN.qmul(EN.qconj(a), b)
        del a, b
        ab = np.abs(rel)
        order = np.argsort(ab, axis=-1)
        top = order[..., 3]
        sec = order[..., 2]
        best = np.take_along_axis(rel, top[..., None], -1)[..., 0]
        margin = np.take_along_axis(ab, top[..., None], -1)[..., 0] - np.take_along_axis(ab, sec[..., None], -1)[..., 0]
        lo = np.minimum(top, sec)
        hi = np.maximum(top, sec)
        e1pair = ((lo == 0) & (hi == 1)) | ((lo == 2) & (hi == 3))
        elem = (2 * top + (best < 0)).astype(np.int64)
        out.append(dict(elem=elem, margin=margin, e1pair=e1pair))
    return out


def plaquettes_of(L):
    res = {}
    for i, j in PAIRS:
        li, lj = L[i]["elem"], L[j]["elem"]
        a = np.take(li, np.arange(li.shape[j] - 1), axis=j)
        b = np.take(lj, np.arange(1, lj.shape[i]), axis=i)
        c = INV[np.take(li, np.arange(1, li.shape[j]), axis=j)]
        d = INV[np.take(lj, np.arange(lj.shape[i] - 1), axis=i)]
        res[(i, j)] = PROD[PROD[PROD[a, b], c], d]
    return res


def corners_any(mask, i, j):
    n = mask.shape[0]
    a0 = np.take(mask, np.arange(n - 1), axis=i)
    a1 = np.take(mask, np.arange(1, n), axis=i)
    out = np.zeros(np.take(a0, np.arange(n - 1), axis=j).shape, bool)
    for a in (a0, a1):
        out |= np.take(a, np.arange(n - 1), axis=j)
        out |= np.take(a, np.arange(1, n), axis=j)
    return out


def ends_any(mask, ax):
    n = mask.shape[ax]
    return np.take(mask, np.arange(n - 1), axis=ax) | np.take(mask, np.arange(1, n), axis=ax)


def plaquette_centres(idx, i, j, x0, h):
    c = idx.astype(float)
    c[:, i] += 0.5
    c[:, j] += 0.5
    return x0 + c * h


# ----------------------------------------------------------------------------- B: the Hopf reader and the degree

def e1_signs(L, shape):
    f = [np.where(FLIPS_E1[L[ax]["elem"]], -1.0, 1.0) for ax in range(3)]
    s = np.ones(shape)
    s[1:, 0, 0] = np.cumprod(f[0][:, 0, 0])
    s[:, 1:, 0] = s[:, :1, 0] * np.cumprod(f[1][:, :, 0], axis=1)
    s[:, :, 1:] = s[:, :, :1] * np.cumprod(f[2], axis=2)
    return s


def solid_angle(a, b, c):
    num = (a * np.cross(b, c)).sum(-1)
    den = 1 + (a * b).sum(-1) + (b * c).sum(-1) + (c * a).sum(-1)
    return 2 * np.arctan2(num, den)


def hopf(n, h):
    N = n.shape[0]

    def flux_x(nn):
        a = nn[:, :-1, :-1]
        b = nn[:, 1:, :-1]
        c = nn[:, 1:, 1:]
        d = nn[:, :-1, 1:]
        return solid_angle(a, b, c) + solid_angle(a, c, d)
    fx = flux_x(n)
    fy = np.transpose(flux_x(np.transpose(n, (1, 2, 0, 3))), (2, 0, 1))
    fz = np.transpose(flux_x(np.transpose(n, (2, 0, 1, 3))), (1, 2, 0))
    M = N - 1
    P = 2 * M
    Bp = np.zeros((3, P, P, P))
    Bp[0, :M, :M, :M] = 0.5 * (fx[:-1] + fx[1:]) / (h * h)
    Bp[1, :M, :M, :M] = 0.5 * (fy[:, :-1] + fy[:, 1:]) / (h * h)
    Bp[2, :M, :M, :M] = 0.5 * (fz[:, :, :-1] + fz[:, :, 1:]) / (h * h)
    del fx, fy, fz
    k = 2 * np.pi * sfft.fftfreq(P, d=h)
    kz = 2 * np.pi * sfft.rfftfreq(P, d=h)
    KX = k[:, None, None]
    KY = k[None, :, None]
    KZ = kz[None, None, :]
    K2 = KX ** 2 + KY ** 2 + KZ ** 2
    K2[0, 0, 0] = 1.0
    Bk = [sfft.rfftn(Bp[c], workers=1) for c in range(3)]
    Ak = [1j * (KY * Bk[2] - KZ * Bk[1]) / K2, 1j * (KZ * Bk[0] - KX * Bk[2]) / K2, 1j * (KX * Bk[1] - KY * Bk[0]) / K2]
    del Bk
    H = 0.0
    for c in range(3):
        A = sfft.irfftn(Ak[c], s=(P, P, P), workers=1)
        H += float((A * Bp[c]).sum())
        del A
    return HOPF_SIGN * H * h ** 3 / (16 * np.pi ** 2)


def lift_of(q, L):
    """The lift (every plaquette the identity, no ambiguous link): q_l = q g with g in Q8 carried along x on the first
    row, then y, then z."""
    shape = q.shape[:3]
    G = np.zeros(shape, np.int64)
    ex, ey, ez = L[0]["elem"], L[1]["elem"], L[2]["elem"]
    for i in range(1, shape[0]):
        G[i, 0, 0] = PROD[INV[ex[i - 1, 0, 0]], G[i - 1, 0, 0]]
    for j in range(1, shape[1]):
        G[:, j, 0] = PROD[INV[ey[:, j - 1, 0]], G[:, j - 1, 0]]
    for k in range(1, shape[2]):
        G[:, :, k] = PROD[INV[ez[:, :, k - 1]], G[:, :, k - 1]]
    return EN.qmul(q, Q8[G])


KUHN = np.array([(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)], np.int64)
KUHN_ORIENT = np.array([np.sign(np.linalg.det(np.array([[(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1] for c in t[1:]], float)
                                              - np.array([(t[0] >> 0) & 1, (t[0] >> 1) & 1, (t[0] >> 2) & 1], float)))
                        for t in KUHN])


@njit(cache=True, inline="always")
def _det4(a0, a1, a2, a3):
    """det of the 4 x 4 matrix with columns a0..a3."""
    m00, m10, m20, m30 = a0[0], a0[1], a0[2], a0[3]
    m01, m11, m21, m31 = a1[0], a1[1], a1[2], a1[3]
    m02, m12, m22, m32 = a2[0], a2[1], a2[2], a2[3]
    m03, m13, m23, m33 = a3[0], a3[1], a3[2], a3[3]
    s0 = m00 * m11 - m10 * m01
    s1 = m00 * m12 - m10 * m02
    s2 = m00 * m13 - m10 * m03
    s3 = m01 * m12 - m11 * m02
    s4 = m01 * m13 - m11 * m03
    s5 = m02 * m13 - m12 * m03
    c5 = m22 * m33 - m32 * m23
    c4 = m21 * m33 - m31 * m23
    c3 = m21 * m32 - m31 * m22
    c2 = m20 * m33 - m30 * m23
    c1 = m20 * m32 - m30 * m22
    c0 = m20 * m31 - m30 * m21
    return s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0


@njit(cache=True)
def _degree(ql, p, kuhn, orient):
    N = ql.shape[0]
    total = 0
    cq = np.zeros((8, 4))
    for i in range(N - 1):
        for j in range(N - 1):
            for k in range(N - 1):
                for c in range(8):
                    dx = c & 1
                    dy = (c >> 1) & 1
                    dz = (c >> 2) & 1
                    for m in range(4):
                        cq[c, m] = ql[i + dx, j + dy, k + dz, m]
                for t in range(6):
                    a = cq[kuhn[t, 0]]
                    b = cq[kuhn[t, 1]]
                    c_ = cq[kuhn[t, 2]]
                    d = cq[kuhn[t, 3]]
                    dq = _det4(a, b, c_, d)
                    if dq == 0.0:
                        continue
                    sg = 1.0 if dq > 0 else -1.0
                    if _det4(p, b, c_, d) * sg <= 0.0:
                        continue
                    if _det4(a, p, c_, d) * sg <= 0.0:
                        continue
                    if _det4(a, b, p, d) * sg <= 0.0:
                        continue
                    if _det4(a, b, c_, p) * sg <= 0.0:
                        continue
                    total += int(orient[t] * sg)
    return total


def degree_of(ql):
    return [int(DEG_SIGN * _degree(np.ascontiguousarray(ql), p, KUHN, KUHN_ORIENT)) for p in DEG_POINTS]


def int_read(H):
    n = int(np.round(H))
    return n if abs(H - n) <= INT_TOL else None


# ----------------------------------------------------------------------------- closure size and the texture

def transverse_radius(M, x, h, node, sub=4, half=6):
    N = len(x)
    lo = [max(0, c - half) for c in node]
    hi = [min(N - 1, c + half) for c in node]
    loc = M[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
    m6 = EN.to6(loc)
    sh = [(hi[a] - lo[a]) * sub + 1 for a in range(3)]
    coords = np.meshgrid(*[np.arange(sh[a]) / sub for a in range(3)], indexing="ij")
    comp = np.stack([ndimage.map_coordinates(m6[..., c], coords, order=1, mode="nearest") for c in range(6)], -1)
    Ms = EN.from6(comp)
    lam = np.empty(Ms.shape[:3] + (3,))
    Fs = np.empty(Ms.shape)
    EN.eig_field(np.ascontiguousarray(Ms), lam, Fs)
    hs = lam[..., 0] - lam[..., 1]
    mask = hs < H_OPEN
    c0 = tuple((node[a] - lo[a]) * sub for a in range(3))
    if not mask[c0]:
        return dict(rho_t=0.0, rho_t_spacings=0.0, note="closure point not in the half-gap set")
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    sig = lab == lab[c0]
    # every point outside the local cube lies outside Sigma: one layer of the sub-grid around it carries that
    dist = ndimage.distance_transform_edt(np.pad(sig, 1), sampling=h / sub)
    rho = float(dist.max()) - h / (2 * sub)
    return dict(rho_t=rho, rho_t_spacings=rho / h, sigma_points=int(sig.sum()))


def tangent_length(cents, normals, h):
    if len(cents) == 0:
        return 0.0
    tree = cKDTree(cents)
    L = 0.0
    for a, c in enumerate(cents):
        nb = tree.query_ball_point(c, 2.0 * h + 1e-9)
        if len(nb) >= 2:
            P = cents[nb] - cents[nb].mean(0)
            w, V = np.linalg.eigh(P.T @ P)
            t = V[:, -1]
        else:
            t = np.zeros(3)
            t[normals[a]] = 1.0
        L += h / np.abs(t).sum()
    return float(L)


def texture(M, x, h, K, lam):
    dens, o2, o4, ow = EN.energy_density(M, K)
    h3 = h ** 3
    X = x[:, None, None]
    Y = x[None, :, None]
    Z = x[None, None, :]
    tot = dens.sum()
    if tot > 0:
        c = np.array([(dens * X).sum(), (dens * Y).sum(), (dens * Z).sum()]) / tot
        r2 = (dens * ((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2)).sum() / tot
    else:
        c, r2 = np.zeros(3), 0.0
    hg = lam[..., 0] - lam[..., 1]
    lg = lam[..., 1] - lam[..., 2]
    ih = np.unravel_index(np.argmin(hg), hg.shape)
    il = np.unravel_index(np.argmin(lg), lg.shape)
    out = dict(E=float(h3 * tot), U2=float(h3 * o2.sum()), U4=float(h3 * o4.sum()), W=float(h3 * ow.sum()),
               centroid=c.tolist(), r_E=float(np.sqrt(r2)), h_min=float(hg[ih]), h_min_at=[float(x[i]) for i in ih],
               g23_min=float(lg[il]), g23_min_at=[float(x[i]) for i in il])
    if K is not None:
        W12, W23, WP = EN.wpot(np.ascontiguousarray(M), float(K), EN.W_PIN, False, np.zeros((1, 1, 1, 3, 3)), True,
                               np.zeros((1, 1, 1)))
        out.update(W12=float(h3 * W12), W23=float(h3 * W23), Wpin=float(h3 * WP))
    return out


# ----------------------------------------------------------------------------- the read of a state

def read_state(M, x, K=None, hopf_read=True, degree_read=True, texture_read=True, rho_read=True, strict_hopf=False,
               no_margin=False, carry_sign=True, keep_field=False):
    """Every read of section 3 on one state M (N, N, N, 3, 3). The options other than the defaults are the failing
    inputs of the controls (strict_hopf: B NOT READ on any ambiguous link; no_margin: no margin bound and no
    plaquette read before B; carry_sign False: the sign of e1 as the eigen-solver returns it)."""
    h = x[1] - x[0]
    lam, F = frames(M)
    q = quats(F)
    hg = lam[..., 0] - lam[..., 1]
    lg = lam[..., 1] - lam[..., 2]
    top_open = hg >= H_OPEN
    low_open = lg >= G_OPEN
    L = links_of(q)
    PL = plaquettes_of(L)
    r = dict(N=int(len(x)), h=float(h))
    counts = dict(minus1=0, I=0, J=0, K=0)
    wide = narrow = 0
    wide_pl = narrow_pl = 0
    exempt_I = 0
    closure_pl = 0
    lower_pl = 0
    jk_any = 0
    res_cents = []
    res_normals = []
    res_corner_nodes = []
    for (i, j), p in PL.items():
        c = CLS[p]
        counts["minus1"] += int((c == 1).sum())
        counts["I"] += int((c == 2).sum())
        counts["J"] += int((c == 3).sum())
        counts["K"] += int((c == 4).sum())
        nt_top = corners_any(~top_open, i, j)
        nt_low = corners_any(~low_open, i, j)
        nonid = c != 0
        w_ = nonid & ~nt_top
        ex = w_ & (c == 2) & nt_low
        n_ = w_ & ~ex
        wide_pl += int(w_.sum())
        narrow_pl += int(n_.sum())
        exempt_I += int(ex.sum())
        jk = (c == 3) | (c == 4)
        jk_any += int(jk.sum())
        res = jk & nt_top
        closure_pl += int(res.sum())
        lower_pl += int(((c == 2) & nt_low).sum())
        if res.any():
            idx = np.argwhere(res)
            res_cents.append(plaquette_centres(idx, i, j, x[0], h))
            res_normals.append(np.full(len(idx), 3 - i - j))
            res_corner_nodes.append((idx, i, j))
    amb_other = 0
    amb_e1 = 0
    wide_ln = narrow_ln = 0
    min_margin = 1.0
    for ax in range(3):
        m = L[ax]["margin"]
        min_margin = min(min_margin, float(m.min()))
        amb = m < MARGIN
        e1p = L[ax]["e1pair"]
        amb_e1 += int((amb & e1p).sum())
        amb_other += int((amb & ~e1p).sum())
        w_ = amb & ~ends_any(~top_open, ax)
        n_ = w_ & ~(e1p & ends_any(~low_open, ax))
        wide_ln += int(w_.sum())
        narrow_ln += int(n_.sum())
    wide = wide_pl + wide_ln
    narrow = narrow_pl + narrow_ln
    top_closed = hg < H_TH
    n_top_closed = int(top_closed.sum())
    closure = n_top_closed > 0 or closure_pl > 0
    closure_rob = int((hg < H_TH_ROB).sum()) > 0 or closure_pl > 0
    lower_closed_n = int((lg < G_TH).sum())
    lower = lower_closed_n > 0 or lower_pl > 0
    lower_rob = int((lg < G_TH_ROB).sum()) > 0 or lower_pl > 0
    r.update(counts=counts, slip_wide=wide, slip_narrow=narrow, slip_wide_plaquettes=wide_pl, slip_narrow_plaquettes=narrow_pl,
             slip_wide_links=wide_ln, slip_narrow_links=narrow_ln, exempt_I=exempt_I, amb_e1=amb_e1, amb_other=amb_other,
             min_margin=min_margin, closure=bool(closure), closure_robust=bool(closure_rob), top_closed_nodes=n_top_closed,
             closure_plaquettes=closure_pl, lower_closure=bool(lower), lower_closure_robust=bool(lower_rob),
             lower_closed_nodes=lower_closed_n, lower_closure_plaquettes=lower_pl, jk_plaquettes=jk_any)
    # the closure point and its size
    if closure:
        if n_top_closed:
            hh = np.where(top_closed, hg, np.inf)
            node = np.unravel_index(np.argmin(hh), hg.shape)
        else:
            best = None
            for idx, i, j in res_corner_nodes:
                for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    nd = idx.copy()
                    nd[:, i] += di
                    nd[:, j] += dj
                    vals = hg[nd[:, 0], nd[:, 1], nd[:, 2]]
                    a = int(np.argmin(vals))
                    if best is None or vals[a] < best[0]:
                        best = (float(vals[a]), tuple(int(v) for v in nd[a]))
            node = best[1]
        node = tuple(int(v) for v in node)
        r["closure_point"] = [float(x[v]) for v in node]
        r["closure_point_index"] = list(node)
        r["closure_point_h"] = float(hg[node])
        if rho_read:
            r.update(transverse_radius(M, x, h, node))
        pts = []
        if n_top_closed:
            pts.append(np.stack([x[a] for a in np.nonzero(top_closed)], -1))
        cents = np.concatenate(res_cents) if res_cents else np.zeros((0, 3))
        if len(cents):
            pts.append(cents)
        pts = np.concatenate(pts) if pts else np.zeros((0, 3))
        cg = pts.mean(0)
        r["closed_set"] = dict(count=int(len(pts)), centroid=cg.tolist(), extent=float(np.linalg.norm(pts - cg, axis=1).max()))
        if len(cents):
            cc = cents.mean(0)
            r["loop_radius"] = float(np.linalg.norm(cents - cc, axis=1).mean())
            r["line_length"] = tangent_length(cents, np.concatenate(res_normals), h)
    # B
    hopf_ok = jk_any == 0 and amb_other == 0
    if strict_hopf:
        hopf_ok = jk_any == 0 and amb_other == 0 and amb_e1 == 0
    if no_margin:
        hopf_ok = True
    r["hopf_valid"] = bool(hopf_ok)
    if hopf_read and hopf_ok:
        if carry_sign:
            s = e1_signs(L, hg.shape)
            e1 = F[..., :, 0] * s[..., None]
        else:
            e1 = F[..., :, 0]
        H = hopf(e1, h)
        r["hopf"] = H
        r["hopf_int"] = int_read(H)
    else:
        r["hopf"] = None
        r["hopf_int"] = None
    deg_ok = (counts["minus1"] + counts["I"] + counts["J"] + counts["K"]) == 0 and (amb_e1 + amb_other) == 0
    r["degree_valid"] = bool(deg_ok)
    if degree_read and deg_ok:
        d = degree_of(lift_of(q, L))
        r["degree"] = d
        r["degree_int"] = d[0] if d[0] == d[1] else None
    else:
        r["degree"] = None
        r["degree_int"] = None
    if not r["hopf_valid"]:
        B = "NOT READ"
    elif r["hopf_int"] is None:
        B = "NOT INTEGER"
    elif r["degree_valid"] and degree_read and r["degree_int"] is None:
        B = "NOT READ"
    elif r["degree_valid"] and degree_read and r["degree_int"] != r["hopf_int"]:
        B = "NOT READ"
    else:
        B = r["hopf_int"]
    r["B"] = B
    if texture_read:
        r["texture"] = texture(M, x, h, K, lam)
    else:
        r["h_min"] = float(hg.min())
        r["g23_min"] = float(lg.min())
    if keep_field:
        r["_lam"] = lam
    return r


# ----------------------------------------------------------------------------- the word of a static row

def first(reads, key):
    for k, r in enumerate(reads):
        if key(r):
            return k
    return None


def static_word(reads, end_word, cut, h, signal="narrow", order_rule="first", not_read_is_loss=False):
    """Section 5 with A2: the first test that holds. reads: the history (dicts of read_state). Returns a dict."""
    sk = "slip_narrow" if signal == "narrow" else "slip_wide"
    k_u = first(reads, lambda r: r["closure"])
    k_q = first(reads, lambda r: r[sk] > 0)
    k_b = first(reads, lambda r: isinstance(r["B"], int) and r["B"] != 1)
    k_n = first(reads, lambda r: r["B"] != 1)
    out = dict(k_u=k_u, k_q=k_q, k_b=k_b, k_n=k_n, signal=signal, end_word=end_word)
    if cut:
        out["word"] = "CUT"
        return out
    end = reads[-1]
    Bend = end["B"]
    if not isinstance(Bend, int) and not not_read_is_loss:
        out["word"] = "B NOT READ AT END"
        out["last_integer_B"] = next((r["B"] for r in reversed(reads) if isinstance(r["B"], int)), None)
        return out
    if Bend != 1:
        if not isinstance(Bend, int):
            k_b = k_n
            out["k_b"] = k_b
        if order_rule == "last":
            ku_l = max([k for k, r in enumerate(reads) if r["closure"]], default=None)
            kq_l = max([k for k, r in enumerate(reads) if r[sk] > 0], default=None)
            if kq_l is None and ku_l is None:
                out["word"] = "LOST, NO SIGNAL"
            elif ku_l is None or (kq_l is not None and kq_l > ku_l):
                out["word"] = "LOST, SLIP"
            else:
                out["word"] = "LOST, CLOSURE"
            return out
        if k_q is not None and k_u is not None and k_q == k_u:
            out["word"] = "LOST, ORDER NOT READ"
            return out
        sig = [k for k in (k_q, k_u) if k is not None and (k_b is None or k <= k_b)]
        if not sig:
            out["word"] = "LOST, NO SIGNAL"
            return out
        if k_q is not None and (k_u is None or k_q < k_u):
            out["word"] = "LOST, SLIP"
            r0 = reads[0].get("texture", {}).get("r_E")
            rq = reads[k_q].get("texture", {}).get("r_E")
            if r0 and rq:
                out["rE_ratio"] = rq / r0
                if rq / r0 < 0.5:
                    out["print"] = "SHRANK, THEN SLIPPED"
            return out
        rho = reads[k_u].get("rho_t")
        out["rho_t_at_k_u"] = rho
        out["word"] = "LOST, CLOSURE" if (rho is not None and rho >= GATE_RHO * h) else "LOST, UNRESOLVED CLOSURE"
        return out
    if end_word in ("CONVERGED", "SETTLED") and end[sk] == 0 and not end["closure"]:
        out["word"] = "HELD"
        return out
    out["word"] = "no label"
    return out


# ----------------------------------------------------------------------------- the word of a print row (amendment 3)

def print_word(reads, rec, signal="narrow"):
    """Amendment 3, section II: the word of a print row (stage S2), by the first test that holds.

    reads: the row's own history from its start (dicts of read_state). rec, the end record: cut (bool), not_run (bool),
    end_word (AT REST, NOT AT REST, CAPPED, CUT), h, repeat (the repeat test's dict with "passed", or None when it did
    not run), eps, G (printed).
        1  cut before its end                                                     CUT
        2  not run by the rule of section II                                      NOT RUN, START NOT HELD
        3  tests 2 and 3 of section 5 (A2) on the row's own history                B NOT READ AT END, or the LOST word
        4  B = 1 at the end, AT REST, no narrow slip signal and no top-gap
           closure at the end, the repeat test passed                             HOLDS
        5  any other case                                                         no label (with the prints)
    Test 3 is static_word itself (unchanged); its test 4 (HELD) is replaced by test 4 above."""
    sk = "slip_narrow" if signal == "narrow" else "slip_wide"
    rt = rec.get("repeat")
    prints = dict(end_word=rec.get("end_word"), eps=rec.get("eps"), G=rec.get("G"),
                  repeat=None if rt is None else dict(passed=rt.get("passed"), checks=rt.get("checks")))
    if rec.get("cut"):
        return dict(word="CUT", test=1, signal=signal, prints=prints)
    if rec.get("not_run"):
        return dict(word="NOT RUN, START NOT HELD", test=2, signal=signal, prints=prints)
    if not reads:
        return dict(word="no label", test=5, signal=signal, prints=prints, note="no read in the history")
    w = static_word(reads, rec.get("end_word"), False, rec["h"], signal)
    if w["word"] == "B NOT READ AT END" or w["word"].startswith("LOST"):
        w.update(test=3, prints=prints)
        return w
    end = reads[-1]
    B_end = end["B"]
    out = dict(k_u=w.get("k_u"), k_q=w.get("k_q"), k_b=w.get("k_b"), k_n=w.get("k_n"), signal=signal,
               end_word=rec.get("end_word"), prints=prints)
    clauses = dict(B_is_1=isinstance(B_end, int) and not isinstance(B_end, bool) and B_end == 1,
                   at_rest=rec.get("end_word") == "AT REST", no_slip_at_end=end[sk] == 0, no_closure_at_end=not end["closure"],
                   repeat_passed=bool(rt is not None and rt.get("passed") is True))
    out["clauses"] = clauses
    if all(clauses.values()):
        out.update(word="HOLDS", test=4)
        return out
    out.update(word="no label", test=5, last_B=B_end)
    return out


def holds_at_k(w96, w144):
    """Amendment 3, section II: HOLDS AT K if both grids read HOLDS; otherwise no label."""
    return "HOLDS AT K" if (w96 == "HOLDS" and w144 == "HOLDS") else "no label"


def _syn_read(B=1, closure=False, narrow=0, wide=None, rho=None, r_E=2.0):
    """A synthetic read: only the keys the word tables use."""
    return dict(B=B, closure=bool(closure), slip_narrow=int(narrow), slip_wide=int(narrow if wide is None else wide),
                rho_t=rho, texture=dict(r_E=r_E))


def print_word_check():
    """The word-table check of print_word (a script check of the code, not a control of the plan): synthetic histories
    and end records; each of the five tests reached, and for each test one input that must not reach it."""
    h = 0.1
    rest_ok = dict(passed=True, checks=dict(energy=True))
    rest_bad = dict(passed=False, checks=dict(energy=False))
    held = [_syn_read(), _syn_read(), _syn_read()]

    def rec(**kw):
        base = dict(cut=False, not_run=False, end_word="AT REST", h=h, repeat=rest_ok, eps=1e-11, G=1e-2)
        base.update(kw)
        return base
    lost_slip = [_syn_read(), _syn_read(narrow=5), _syn_read(B=0)]
    lost_closure = [_syn_read(), _syn_read(closure=True, rho=0.2), _syn_read(B=0)]
    lost_unres = [_syn_read(), _syn_read(closure=True, rho=0.05), _syn_read(B=0)]
    lost_order = [_syn_read(), _syn_read(closure=True, narrow=3, rho=0.2), _syn_read(B=0)]
    lost_nosig = [_syn_read(), _syn_read(), _syn_read(B=0)]
    notread = [_syn_read(), _syn_read(B="NOT READ")]
    cases = [
        # (name, reads, record, signal, word that must be given, word that must not be given)
        ("1 reached: cut", held, rec(cut=True, end_word="CUT", repeat=None), "narrow", "CUT", None),
        ("1 not reached: the same history, not cut", held, rec(), "narrow", "HOLDS", "CUT"),
        ("2 reached: not run", [], rec(not_run=True, end_word=None, repeat=None), "narrow", "NOT RUN, START NOT HELD", None),
        ("2 not reached: run, held", held, rec(), "narrow", "HOLDS", "NOT RUN, START NOT HELD"),
        ("2 below 1: cut wins over not run", [], rec(cut=True, not_run=True, end_word="CUT", repeat=None), "narrow", "CUT", None),
        ("3 reached: B NOT READ AT END", notread, rec(), "narrow", "B NOT READ AT END", None),
        ("3 reached: LOST, SLIP", lost_slip, rec(), "narrow", "LOST, SLIP", None),
        ("3 reached: LOST, CLOSURE", lost_closure, rec(), "narrow", "LOST, CLOSURE", None),
        ("3 reached: LOST, UNRESOLVED CLOSURE", lost_unres, rec(), "narrow", "LOST, UNRESOLVED CLOSURE", None),
        ("3 reached: LOST, ORDER NOT READ", lost_order, rec(), "narrow", "LOST, ORDER NOT READ", None),
        ("3 reached: LOST, NO SIGNAL", lost_nosig, rec(), "narrow", "LOST, NO SIGNAL", None),
        ("3 reached with a failed repeat test and NOT AT REST: the LOST word stands", lost_slip,
         rec(end_word="NOT AT REST", repeat=rest_bad), "narrow", "LOST, SLIP", None),
        ("3 not reached: B lost on the way and back to 1 at the end", [_syn_read(), _syn_read(B=0), _syn_read()], rec(), "narrow",
         "HOLDS", "LOST"),
        ("4 reached: HOLDS", held, rec(), "narrow", "HOLDS", None),
        ("4 not reached: repeat test failed", held, rec(repeat=rest_bad), "narrow", "no label", "HOLDS"),
        ("4 not reached: repeat test not run", held, rec(repeat=None), "narrow", "no label", "HOLDS"),
        ("4 not reached: NOT AT REST", held, rec(end_word="NOT AT REST"), "narrow", "no label", "HOLDS"),
        ("4 not reached: CAPPED", held, rec(end_word="CAPPED"), "narrow", "no label", "HOLDS"),
        ("4 not reached: a narrow slip signal at the end", held[:-1] + [_syn_read(narrow=2)], rec(), "narrow", "no label", "HOLDS"),
        ("4 not reached: a top-gap closure at the end", held[:-1] + [_syn_read(closure=True, rho=0.2)], rec(), "narrow", "no label",
         "HOLDS"),
        ("4 narrow against wide: an exempt signal at the end holds narrow", held[:-1] + [_syn_read(narrow=0, wide=4)], rec(), "narrow",
         "HOLDS", None),
        ("4 narrow against wide: the same reads no label wide", held[:-1] + [_syn_read(narrow=0, wide=4)], rec(), "wide", "no label",
         "HOLDS"),
        ("5 reached: AT REST, B = 1, repeat failed", held, rec(repeat=rest_bad), "narrow", "no label", None),
        ("5 not reached: HOLDS input", held, rec(), "narrow", "HOLDS", "no label"),
    ]
    rows = []
    ok = True
    for name, reads, r, sig, want, must_not in cases:
        w = print_word(reads, r, sig)
        good = w["word"] == want and (must_not is None or not w["word"].startswith(must_not))
        ok &= bool(good)
        rows.append(dict(case=name, word=w["word"], test=w.get("test"), want=want, must_not=must_not, good=bool(good)))
        print("print_word check:", name, "->", w["word"], "(test %s)" % w.get("test"), "ok" if good else "NO", flush=True)
    hk = [holds_at_k("HOLDS", "HOLDS"), holds_at_k("HOLDS", "no label"), holds_at_k("LOST, SLIP", "HOLDS"), holds_at_k("CUT", "CUT")]
    hk_ok = hk == ["HOLDS AT K", "no label", "no label", "no label"]
    ok &= hk_ok
    print("HOLDS AT K check:", hk, "ok" if hk_ok else "NO", flush=True)
    tests_reached = sorted({q["test"] for q in rows if q["good"]})
    return dict(rows=rows, holds_at_k=hk, tests_reached=tests_reached, met=bool(ok and tests_reached == [1, 2, 3, 4, 5]))


# ----------------------------------------------------------------------------- an added print of stage S2: roughness

def roughness(f):
    """The grid-scale roughness of a field f on the grid (a scalar per node, shape (N, N, N), or a matrix per node,
    shape (N, N, N, 3, 3), Frobenius norm). For each lattice direction i, over the nodes n whose two neighbors along i
    are both inside the grid (both sums over the same nodes):
        rho_i = sum_n |f(n + e_i) - 2 f(n) + f(n - e_i)|^2 / sum_n |f(n + e_i) - f(n)|^2
    and rho the same ratio with numerator and denominator summed over the three directions. A field smooth on a length L
    reads about (h / L)^2; a node-to-node alternation reads 4; white noise reads 3. A print with no bar."""
    f = np.asarray(f, float)
    num = []
    den = []
    for ax in range(3):
        n = f.shape[ax]
        a = np.take(f, np.arange(2, n), axis=ax)
        b = np.take(f, np.arange(1, n - 1), axis=ax)
        c = np.take(f, np.arange(0, n - 2), axis=ax)
        num.append(float(((a - 2 * b + c) ** 2).sum()))
        den.append(float(((a - b) ** 2).sum()))
    per = [num[i] / den[i] if den[i] > 0 else None for i in range(3)]
    tot = sum(num) / sum(den) if sum(den) > 0 else None
    return dict(rho=tot, rho_dir=per, num=sum(num), den=sum(den))


def roughness_reads(M):
    """The roughness print on one state M (N, N, N, 3, 3): (a) M; (b) the sorted eigenvalues l1 >= l2 >= l3; (c) the
    gaps g12 and g23; (d) the minor block M - l1 e1 e1^T (skipped where the top gap closes at a node, h < 0.06)."""
    lam, F = frames(M)
    hg = lam[..., 0] - lam[..., 1]
    out = dict(M=roughness(M), l1=roughness(lam[..., 0]), l2=roughness(lam[..., 1]), l3=roughness(lam[..., 2]),
               g12=roughness(hg), g23=roughness(lam[..., 1] - lam[..., 2]), h_min=float(hg.min()))
    if float(hg.min()) >= H_TH:
        e1 = F[..., :, 0]
        Nb = M - lam[..., 0][..., None, None] * np.einsum("...i,...j->...ij", e1, e1)
        out["minor"] = roughness(Nb)
    else:
        out["minor"] = None
        out["minor_skipped"] = "the top gap closes at a node (h < 0.06)"
    return out


def roughness_check():
    """A script check of roughness on synthetic fields at N = 24 and 48: a smooth Gaussian (rho falling as h^2), the
    seed's matrix field, the Gaussian plus a checkerboard of growing amplitude (rho rising toward 4), white noise (3)."""
    out = dict(rows=[])
    sm = {}
    for N in (24, 48):
        x, h, X, Y, Z = EN.mesh(N)
        g = np.exp(-(X * X + Y * Y + Z * Z) / (2 * 1.5 ** 2))
        cb = (-1.0) ** (np.arange(N)[:, None, None] + np.arange(N)[None, :, None] + np.arange(N)[None, None, :])
        rg = roughness(g)["rho"]
        rs = roughness(EN.field_of_q(EN.tex_q(X, Y, Z)))["rho"]
        sm[N] = dict(h=h, gauss=rg, seed=rs)
        out["rows"].append(dict(N=N, h=h, field="Gaussian, width 1.5", rho=rg))
        out["rows"].append(dict(N=N, h=h, field="the seed's matrix field (noise-free)", rho=rs))
        for amp in (1e-3, 1e-2, 1e-1, 1.0):
            out["rows"].append(dict(N=N, h=h, field=f"Gaussian + checkerboard {amp:g}", rho=roughness(g + amp * cb)["rho"]))
        out["rows"].append(dict(N=N, h=h, field="checkerboard alone", rho=roughness(cb)["rho"]))
        rng = np.random.default_rng(6409)
        out["rows"].append(dict(N=N, h=h, field="white noise", rho=roughness(rng.standard_normal((N, N, N)))["rho"]))
    hr = (sm[48]["h"] / sm[24]["h"]) ** 2
    out["ratio_48_24"] = dict(gauss=sm[48]["gauss"] / sm[24]["gauss"], seed=sm[48]["seed"] / sm[24]["seed"], h2=hr)
    for r in out["rows"]:
        print("roughness check: N %d %-40s rho %.5g" % (r["N"], r["field"], r["rho"]), flush=True)
    print("roughness check: rho(48) / rho(24): Gaussian %.4f, seed %.4f; (h48 / h24)^2 = %.4f" % (
        out["ratio_48_24"]["gauss"], out["ratio_48_24"]["seed"], hr), flush=True)
    return out


def main_s2():
    """Stage S2 modes (amendment 3): --print-word-check --out FILE."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-word-check", action="store_true")
    ap.add_argument("--roughness-check", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.roughness_check:
        res = roughness_check()
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(jsonable(res), indent=1) + "\n")
        return
    if a.print_word_check:
        res = print_word_check()
        print("print_word check", "passed" if res["met"] else "FAILED", "tests reached", res["tests_reached"], flush=True)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(jsonable(res), indent=1) + "\n")


# ----------------------------------------------------------------------------- synthetic fields of the controls

def profile(kind, r_true, K=300.0, rs=None):
    """The closing gap g(d) in [0, s12]: 'fact8' = the line core of equation (5) at K rescaled to a half-gap radius
    r_true; 'gauss' = s12 (1 - exp(-(d / rs)^2)), rs = r_true / sqrt(ln 2) unless given."""
    if kind == "fact8":
        r_, g_, rh = RF.line_core(K)
        sc = rh / r_true
        return lambda d: np.interp(d * sc, r_, g_, right=S12)
    if rs is None:
        rs = r_true / np.sqrt(np.log(2.0))
    return lambda d: S12 * (1 - np.exp(-(d / rs) ** 2))


def rot_axis(axis, t):
    c, s = np.cos(t), np.sin(t)
    R = np.zeros(np.shape(t) + (3, 3))
    a, b = [(1, 2), (2, 0), (0, 1)][axis]
    R[..., axis, axis] = 1.0
    R[..., a, a] = c
    R[..., a, b] = -s
    R[..., b, a] = s
    R[..., b, b] = c
    return R


def tilt_x(X, tilt):
    if not tilt:
        return X
    c, s = np.cos(tilt), np.sin(tilt)
    return np.stack([X[..., 0], c * X[..., 1] - s * X[..., 2], s * X[..., 1] + c * X[..., 2]], -1)


def geom(P, kind, a=0.0, centre=(0.0, 0.0, 0.0), tilt=0.0):
    """Distance d to the core and half the angle around it. kind: ring (radius a, normal z after the tilt about x),
    point, linez, linex, lined (body diagonal)."""
    X = tilt_x(P - np.asarray(centre, float), tilt)
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    if kind == "ring":
        rho = np.sqrt(x * x + y * y)
        return np.sqrt((rho - a) ** 2 + z * z), 0.5 * np.arctan2(z, rho - a)
    if kind == "point":
        return np.sqrt(x * x + y * y + z * z), np.zeros_like(x)
    if kind == "linez":
        return np.sqrt(x * x + y * y), 0.5 * np.arctan2(y, x)
    if kind == "linex":
        return np.sqrt(y * y + z * z), 0.5 * np.arctan2(z, y)
    u = np.array([1, 1, 1.0]) / np.sqrt(3)
    t = X @ u
    perp = X - t[..., None] * u
    e1 = np.array([1, -1, 0.0]) / np.sqrt(2)
    e2 = np.cross(u, e1)
    return np.linalg.norm(perp, axis=-1), 0.5 * np.arctan2(perp @ e2, perp @ e1)


def k_core(P, kind, prof, a=0.0, centre=(0.0, 0.0, 0.0), tilt=0.0, Rbase=None):
    """A top-gap (class K) core: l = (0.4 + g, 0.4, 0), the frame turned by half the angle about e3."""
    d, th = geom(P, kind, a, centre, tilt)
    g = prof(d)
    lam = np.stack([0.4 + g, np.full_like(g, 0.4), np.zeros_like(g)], -1)
    R = rot_axis(2, th)
    if Rbase is not None:
        R = np.einsum("...ij,...jk->...ik", Rbase, R)
    return EN.field_of_R(R, lam)


def i_core(P, kind, prof, a=0.0, centre=(0.0, 0.0, 0.0), tilt=0.0, Rbase=None):
    """A lower-gap (class I) core: g23 = (s23 / s12) g, l = (1, g23, 0), the frame turned by half the angle about e1."""
    d, th = geom(P, kind, a, centre, tilt)
    g23 = (S23 / S12) * prof(d)
    lam = np.stack([np.ones_like(g23), g23, np.zeros_like(g23)], -1)
    R = rot_axis(0, th)
    if Rbase is not None:
        R = np.einsum("...ij,...jk->...ik", Rbase, R)
    return EN.field_of_R(R, lam)


def j_core(P, kind, prof, a=0.0, centre=(0.0, 0.0, 0.0), tilt=0.0):
    """A class J core: every gap times g / s12 (the spectrum m (1, 0.4, 0)), the frame turned by half the angle about
    e2 (a J line needs l1 = l3 on its core, hence all three equal)."""
    d, th = geom(P, kind, a, centre, tilt)
    m = prof(d) / S12
    lam = np.stack([m, 0.4 * m, np.zeros_like(m)], -1)
    return EN.field_of_R(rot_axis(1, th), lam)


def grid_P(N):
    x, h, X, Y, Z = EN.mesh(N)
    return x, h, np.stack([X, Y, Z], -1)


def node_plane(x, v=0.0):
    return float(x[np.argmin(np.abs(x - v))])


# ----------------------------------------------------------------------------- the controls

def lean(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def control_C1(fail=False):
    out = dict(rows=[])
    ok = True
    for N in (48, 72, 96, 97):
        x, h, X, Y, Z = EN.mesh(N)
        cases = dict(seed=(EN.tex_q(X, Y, Z, 1), 1), charge2=(EN.tex_q(X, Y, Z, 2), 2),
                     reversed=(EN.qconj(EN.tex_q(X, Y, Z, 1)), -1),
                     pair=(EN.qmul(EN.tex_q(X, Y, Z, 1, 2.4, (-2.5, 0, 0)), EN.qconj(EN.tex_q(X, Y, Z, 1, 2.4, (2.5, 0, 0)))), 0))
        for name, (q, want) in cases.items():
            M = EN.field_of_q(q)
            r = read_state(M, x, texture_read=False, rho_read=False, carry_sign=not fail)
            required = not (name == "charge2" and N == 48)
            good = (r["hopf_int"] == want and r["degree"] is not None and r["degree"][0] == want and r["degree"][1] == want)
            if required:
                ok &= bool(good)
            out["rows"].append(dict(N=N, case=name, want=want, hopf=r["hopf"], hopf_int=r["hopf_int"], degree=r["degree"],
                                    B=r["B"], min_margin=r["min_margin"], counts=r["counts"], required=required, good=bool(good)))
            print("C1%s" % (" failing" if fail else ""), N, name, "H %.5f" % r["hopf"] if r["hopf"] is not None else None,
                  "deg", r["degree"], "B", r["B"], "margin %.3f" % r["min_margin"], "ok" if good else "NO", flush=True)
    out["met"] = bool(ok)
    return out


def seed_R(X, Y, Z, Rc=4.0):
    return EN.rot_of_q(EN.tex_q(X, Y, Z, 1, Rc))


def control_C1b(strict=False):
    N = 96
    x, h, P = grid_P(N)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    Rs = seed_R(X, Y, Z)
    r0 = read_state(EN.field_of_R(Rs), x, texture_read=False, rho_read=False, degree_read=False)
    out = dict(seed_hopf=r0["hopf"], rows=[])
    ok = r0["hopf"] is not None
    for a in (0.6, 1.0, 2.0):
        for want in (1.5, 2.0):
            M = i_core(P, "ring", profile("fact8", want * h), a=a, Rbase=Rs)
            r = read_state(M, x, texture_read=False, rho_read=False, degree_read=False, strict_hopf=strict)
            dH = None if r["hopf"] is None else abs(r["hopf"] - r0["hopf"])
            good = dH is not None and dH <= 1e-12 and r["slip_narrow"] == 0
            ok &= bool(good)
            out["rows"].append(dict(ring_radius=a, true_half_gap_spacings=want, hopf=r["hopf"], dH=dH, slip_narrow=r["slip_narrow"],
                                    slip_wide=r["slip_wide"], amb_e1=r["amb_e1"], amb_other=r["amb_other"], B=r["B"], good=bool(good)))
            print("C1b%s" % (" strict" if strict else ""), a, want, "H", r["hopf"], "dH", dH, "narrow", r["slip_narrow"],
                  "wide", r["slip_wide"], "amb e1", r["amb_e1"], "ok" if good else "NO", flush=True)
    out["met"] = bool(ok)
    return out


def control_C2(fail=False):
    out = dict(rows=[])
    ok = True
    for N, Rc, kind in ((48, 1.4, "under"), (96, 0.8, "under"), (97, 0.8, "under"), (96, 1.0, "resolved"), (97, 1.0, "resolved")):
        x, h, X, Y, Z = EN.mesh(N)
        M = EN.field_of_q(EN.tex_q(X, Y, Z, 1, Rc))
        r = read_state(M, x, texture_read=False, rho_read=False, no_margin=fail)
        if kind == "under":
            good = r["slip_narrow"] > 0 and r["B"] == "NOT READ"
        else:
            good = r["B"] == 1 and (r["amb_e1"] + r["amb_other"]) == 0
        ok &= bool(good)
        out["rows"].append(dict(N=N, compact_radius=Rc, kind=kind, slip_narrow=r["slip_narrow"], slip_wide=r["slip_wide"], counts=r["counts"],
                                min_margin=r["min_margin"], hopf=r["hopf"], B=r["B"], closure=r["closure"], good=bool(good)))
        print("C2%s" % (" failing" if fail else ""), N, Rc, "narrow", r["slip_narrow"], "B", r["B"], "H", r["hopf"],
              "margin %.3f" % r["min_margin"], "closure", r["closure"], "ok" if good else "NO", flush=True)
    out["met"] = bool(ok)
    return out


def control_C3(node_only=False, class_m562=False):
    out = dict(rows=[])
    ok = True
    for N in (96, 97):
        x, h, P = grid_P(N)
        z_on = node_plane(x, 0.0)
        profs = [("fact8 1.5h", profile("fact8", 1.5 * h)), ("fact8 2.0h", profile("fact8", 2.0 * h)),
                 ("gauss 0.3", profile("gauss", None, rs=0.3)), ("gauss 0.15", profile("gauss", None, rs=0.15))]
        for pname, prof in profs:
            for a in (2.0, 1.0, 0.5, 0.25):
                for tilt in (0.0, np.pi / 6):
                    for off in (0.0, 0.06):
                        cen = (0.0, 0.0, z_on + off) if tilt == 0.0 else (0.0, z_on + off, z_on + off)
                        M = k_core(P, "ring", prof, a=a, centre=cen, tilt=tilt)
                        r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False, rho_read=False)
                        clos = r["closure"] if not node_only else r["top_closed_nodes"] > 0
                        rad = r.get("loop_radius")
                        Ll = r.get("line_length")
                        Ltrue = 2 * np.pi * a
                        good = bool(clos and (r["counts"]["J"] + r["counts"]["K"]) > 0 and rad is not None and abs(rad - a) <= 0.05)
                        Lok = Ll is not None and abs(Ll / Ltrue - 1) <= 0.10
                        if a >= 1.0:
                            good = good and Lok
                        ok &= good
                        out["rows"].append(dict(N=N, profile=pname, kind="K ring", radius=a, tilt_deg=round(np.degrees(tilt)), off=off, closure=bool(clos),
                                                counts=r["counts"], loop_radius=rad, line_length=Ll, L_true=Ltrue, good=good))
                        if not good:
                            print("C3", N, pname, "ring", a, round(np.degrees(tilt)), off, "closure", clos, "radius", rad, "L", Ll, Ltrue, "NO", flush=True)
            for kind, Ltrue in (("linez", 12.0), ("lined", None)):
                for cls in ("I", "J", "K"):
                    fn = dict(I=i_core, J=j_core, K=k_core)[cls]
                    M = fn(P, kind, prof)
                    r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False, rho_read=False)
                    cnt = r["counts"]
                    seen = max(("I", "J", "K"), key=lambda c: cnt[c])
                    if class_m562:
                        seen = {"I": "K", "J": "J", "K": "I"}[seen]
                    good = seen == cls
                    if cls in ("J", "K"):
                        clos = r["closure"] if not node_only else r["top_closed_nodes"] > 0
                        Ll = r.get("line_length")
                        good = good and clos
                        if kind == "linez":
                            good = good and Ll is not None and abs(Ll / 12.0 - 1) <= 0.10
                    else:
                        Ll = None
                        good = good and r["lower_closure"] and not r["closure"]
                    ok &= bool(good)
                    out["rows"].append(dict(N=N, profile=pname, kind=f"{cls} {kind}", counts=cnt, class_read=seen, closure=r["closure"],
                                            lower_closure=r["lower_closure"], line_length=Ll, good=bool(good)))
                    if not good:
                        print("C3", N, pname, cls, kind, cnt, "class", seen, "closure", r["closure"], "L", Ll, "NO", flush=True)
            # the line along the body diagonal: its length inside the box is printed with the class rows; the 10 percent
            # bar on L is read on the K line along the diagonal against the chord inside the region of resolved plaquettes
            M = k_core(P, "lined", prof)
            r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False, rho_read=False)
            Ld = r.get("line_length")
            good = Ld is not None and abs(Ld / (12.0 * np.sqrt(3)) - 1) <= 0.10
            ok &= bool(good)
            out["rows"].append(dict(N=N, profile=pname, kind="K lined length", line_length=Ld, L_true=12 * np.sqrt(3), good=bool(good)))
            print("C3", N, pname, "done; K diagonal L", Ld, flush=True)
    out["met"] = bool(ok)
    return out


# ---- C7: the reachability of the static words

def history_fields(name, N, prof_kind):
    """Lists of fields M for the histories of C7 (and A2's (1), (2), (4))."""
    x, h, P = grid_P(N)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    Lam = EN.LAM

    def tex(Rc=4.0, f0=np.pi, centre=(0.0, 0.0, 0.0)):
        q = EN.tex_q(X, Y, Z, 1, Rc, centre)
        if f0 != np.pi:
            ff = np.arccos(np.clip(q[..., 0], -1, 1))  # f in [0, pi]
            sf = np.sin(ff)
            u = np.where(sf[..., None] > 1e-300, q[..., 1:] / np.maximum(sf, 1e-300)[..., None], 0.0)
            f2 = ff * f0 / np.pi
            q = np.concatenate([np.cos(f2)[..., None], np.sin(f2)[..., None] * u], -1)
        return q

    def melt(r_true):
        pr = profile(prof_kind, r_true)
        d = np.sqrt(X * X + Y * Y + Z * Z)
        m = pr(d) / S12
        return np.stack([m * Lam[0], m * Lam[1], m * Lam[2]], -1)

    seeds = []
    if name == "HELD":
        q = tex()
        return [EN.field_of_q(q)] * 3
    if name == "SLIP":
        for Rc in (4.0, 3.0, 2.0, 1.4, 1.0, 0.8, 0.6):
            seeds.append(EN.field_of_q(tex(Rc)))
        seeds.append(EN.field_of_q(np.broadcast_to(np.array([1.0, 0, 0, 0]), X.shape + (4,))))
        return seeds
    if name in ("CLOSURE", "UNRESOLVED"):
        rt = (2.5 if name == "CLOSURE" else 1.0) * h
        lam = melt(rt)
        seeds.append(EN.field_of_q(tex()))
        for f0 in np.linspace(np.pi, 0.0, 6):
            seeds.append(EN.field_of_R(EN.rot_of_q(tex(f0=f0)), lam))
        return seeds
    if name == "ORDER":
        lam = melt(2.5 * h)
        seeds.append(EN.field_of_q(tex()))
        q = EN.qmul(tex(f0=0.5 * np.pi), EN.tex_q(X, Y, Z, 1, 0.8, (3.0, 0.0, 0.0)))
        seeds.append(EN.field_of_R(EN.rot_of_q(q), lam))
        seeds.append(EN.field_of_R(EN.rot_of_q(tex(f0=0.0)), lam))
        return seeds
    if name == "NO SIGNAL":
        return [EN.field_of_q(tex()), EN.field_of_q(np.broadcast_to(np.array([1.0, 0, 0, 0]), X.shape + (4,)))]
    if name == "KEPT LOOP":
        Rs = EN.rot_of_q(tex())
        seeds.append(EN.field_of_R(Rs))
        Mk = k_core(P, "ring", profile(prof_kind, 1.5 * h), a=0.5, Rbase=Rs)
        return seeds + [Mk, Mk]
    if name.startswith("A2-"):
        thin = name.endswith("thin")
        rt = (0.25 if thin else 2.0) * h
        prof = profile(prof_kind, rt)
        Rs = EN.rot_of_q(tex())
        seeds.append(EN.field_of_R(Rs))
        for a in (0.05, 0.2, 0.4, 0.6):
            seeds.append(i_core(P, "ring", prof, a=a, Rbase=Rs))
        seeds.append(seeds[-1])
        if name.startswith("A2-2"):
            mt = melt(2.5 * h)
            for f0 in np.linspace(np.pi, 0.0, 6):
                Rf = EN.rot_of_q(tex(f0=f0))
                d, th = geom(P, "ring", 0.6)
                g23 = (S23 / S12) * prof(d)
                lam_r = np.stack([np.ones_like(g23), g23, np.zeros_like(g23)], -1)
                m = mt[..., 0]
                lam = lam_r * m[..., None]
                R = np.einsum("...ij,...jk->...ik", Rf, rot_axis(0, th))
                seeds.append(EN.field_of_R(R, lam))
        return seeds
    raise ValueError(name)


C7_HISTORIES = [("HELD", "HELD", "HELD"), ("SLIP", "LOST, SLIP", "LOST, SLIP"), ("CLOSURE", "LOST, CLOSURE", "LOST, CLOSURE"),
                ("UNRESOLVED", "LOST, UNRESOLVED CLOSURE", "LOST, UNRESOLVED CLOSURE"), ("ORDER", "LOST, ORDER NOT READ", None),
                ("NO SIGNAL", "LOST, NO SIGNAL", "LOST, NO SIGNAL"), ("KEPT LOOP", "B NOT READ AT END", "B NOT READ AT END"),
                ("A2-1", "HELD", "no label"), ("A2-2", "LOST, CLOSURE", "LOST, SLIP"),
                ("A2-1 thin", "no label", "no label"), ("A2-2 thin", "LOST, SLIP", "LOST, SLIP")]


def control_C7(N=96):
    out = dict(rows=[])
    ok = True
    failing = dict(last_signal=[], not_read_loss=[])
    for name, want_n, want_w in C7_HISTORIES:
        for pk in ("fact8", "gauss"):
            Ms = history_fields(name, N, pk)
            x, h = EN.grid(N)
            reads = [read_state(M, x, K=None) for M in Ms]
            wn = static_word(reads, "CONVERGED", False, h, "narrow")
            ww = static_word(reads, "CONVERGED", False, h, "wide")
            good = wn["word"] == want_n and (want_w is None or ww["word"] == want_w)
            ok &= bool(good)
            fl = static_word(reads, "CONVERGED", False, h, "narrow", order_rule="last")
            fr = static_word(reads, "CONVERGED", False, h, "narrow", not_read_is_loss=True)
            failing["last_signal"].append(dict(history=name, profile=pk, word=fl["word"], record=wn["word"]))
            failing["not_read_loss"].append(dict(history=name, profile=pk, word=fr["word"], record=wn["word"]))
            seq = [dict(B=r["B"], hopf=None if r["hopf"] is None else round(r["hopf"], 5), closure=r["closure"], narrow=r["slip_narrow"],
                        wide=r["slip_wide"], rho_t_spacings=r.get("rho_t_spacings"), counts=r["counts"]) for r in reads]
            out["rows"].append(dict(history=name, profile=pk, want_narrow=want_n, want_wide=want_w, narrow=wn, wide=ww, good=bool(good), reads=seq))
            print("C7", name, pk, "narrow:", wn["word"], "| wide:", ww["word"], "| want", want_n, "/", want_w, "ok" if good else "NO",
                  "| last-signal:", fl["word"], "| not-read-loss:", fr["word"], flush=True)
            for k, s in enumerate(seq):
                print("     read", k, s, flush=True)
    out["failing"] = failing
    out["met"] = bool(ok)
    return out


def control_C7b(N=96, exempt_top_closed_only=False, counts_only=False):
    """C7b at N = 96. counts_only (part (d) of C7c, at N = 96 and 97): the threshold is C7b's slip counts (the narrow
    signal silent at the closure read on at least 38 of 40 phases at each radius; the thin K lines and the texture
    read a narrow signal equal to the wide one, and no closure); the closure count of the ring births is printed."""
    x, h, P = grid_P(N)
    rng = np.random.default_rng(13)
    out = dict(rows=[])
    ok = True
    for want in (1.5, 2.0):
        prof = profile("fact8", want * h)
        ncl = nsl = nslw = 0
        for ph in range(40):
            a = 0.05 + 0.95 * ph / 39
            cen = rng.uniform(-0.5, 0.5, 3) * h
            tilt = rng.uniform(0, np.pi / 2)
            M = k_core(P, "ring", prof, a=a, centre=cen, tilt=tilt)
            r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False, rho_read=False, keep_field=exempt_top_closed_only)
            sl = r["slip_narrow"]
            if exempt_top_closed_only:
                sl = slip_exempt_top_closed(M, x)
            ncl += r["closure"]
            nsl += sl > 0
            nslw += r["slip_wide"] > 0
        good = (40 - nsl) >= 38 if counts_only else (ncl == 40 and (40 - nsl) >= 38)
        ok &= bool(good)
        out["rows"].append(dict(true_half_gap_spacings=want, closure=ncl, narrow_slip_at_closure=nsl, wide_slip=nslw, good=bool(good)))
        print("C7b%s" % (" failing" if exempt_top_closed_only else ""), N, want, "closure", ncl, "/40 narrow slip", nsl, "/40 wide", nslw, "ok" if good else "NO", flush=True)
    for want in (0.25, 0.40):
        cen = (0.5 * h + node_plane(x, 0.0), 0.5 * h + node_plane(x, 0.0), 0.0) if N % 2 else (0.0, 0.0, 0.0)
        M = k_core(P, "linez", profile("fact8", want * h), centre=cen)
        r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False, rho_read=False)
        sl = r["slip_narrow"] if not exempt_top_closed_only else slip_exempt_top_closed(M, x)
        good = sl > 0 and not r["closure"] and (sl == r["slip_wide"] or not counts_only)
        ok &= bool(good)
        out["rows"].append(dict(case=f"thin K line {want} h midway", slip_narrow=sl, slip_wide=r["slip_wide"], closure=r["closure"], good=bool(good)))
        print("C7b thin K line", want, "narrow", sl, "wide", r["slip_wide"], "closure", r["closure"], "ok" if good else "NO", flush=True)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    M = EN.field_of_q(EN.tex_q(X, Y, Z, 1, 0.8))
    r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False, rho_read=False)
    sl = r["slip_narrow"] if not exempt_top_closed_only else slip_exempt_top_closed(M, x)
    good = sl > 0 and not r["closure"] and (sl == r["slip_wide"] or not counts_only)
    ok &= bool(good)
    out["rows"].append(dict(case="texture compact radius 0.8", slip_narrow=sl, slip_wide=r["slip_wide"], closure=r["closure"], good=bool(good)))
    print("C7b texture 0.8 narrow", sl, "wide", r["slip_wide"], "closure", r["closure"], "ok" if good else "NO", flush=True)
    out["met"] = bool(ok)
    return out


def slip_exempt_top_closed(M, x):
    """The failing input of C7b: the exemption only at top-closed ends and corners (the narrow rule otherwise)."""
    lam, F = frames(M)
    q = quats(F)
    hg = lam[..., 0] - lam[..., 1]
    lg = lam[..., 1] - lam[..., 2]
    closed = hg < H_TH
    low_open = lg >= G_OPEN
    L = links_of(q)
    PL = plaquettes_of(L)
    n = 0
    for (i, j), p in PL.items():
        c = CLS[p]
        w_ = (c != 0) & ~corners_any(closed, i, j)
        n_ = w_ & ~((c == 2) & corners_any(~low_open, i, j))
        n += int(n_.sum())
    for ax in range(3):
        amb = L[ax]["margin"] < MARGIN
        w_ = amb & ~ends_any(closed, ax)
        n_ = w_ & ~(L[ax]["e1pair"] & ends_any(~low_open, ax))
        n += int(n_.sum())
    return n


def control_C7c(no_lower_open=False):
    out = dict(rows=[])
    ok = True
    for N, sd in ((96, 110), (97, 111)):
        x, h, P = grid_P(N)
        rng = np.random.default_rng(sd)
        for want in (1.5, 2.0):
            for pk in ("fact8", "gauss"):
                prof = profile(pk, want * h)
                nw = nn = 0
                for ph in range(40):
                    a = 0.05 + 0.95 * ph / 39
                    cen = rng.uniform(-0.5, 0.5, 3) * h
                    tilt = rng.uniform(0, np.pi / 2)
                    M = i_core(P, "ring", prof, a=a, centre=cen, tilt=tilt)
                    r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False, rho_read=False)
                    sn = r["slip_narrow"] if not no_lower_open else narrow_without_lower_open(M, x)
                    nw += r["slip_wide"] > 0
                    nn += sn > 0
                good = (40 - nn) >= 38 and nw >= 30
                ok &= bool(good)
                out["rows"].append(dict(part="a", N=N, true_half_gap_spacings=want, profile=pk, narrow=nn, wide=nw, good=bool(good)))
                print("C7c(a)", N, want, pk, "narrow", nn, "/40 wide", nw, "/40", "ok" if good else "NO", flush=True)
        mid = (0.5 * h, 0.5 * h, 0.0)
        if N % 2 == 0:
            mid = (node_plane(x, 0.0) + 0.5 * h, node_plane(x, 0.0) + 0.5 * h, 0.0)
        for want in (1.5, 2.0, 0.25, 0.40):
            for kind in ("linez", "linex", "lined"):
                for cname, cen in (("centre", (0.0, 0.0, 0.0)), ("offset", (0.24 * h, 0.40 * h, 0.16 * h)), ("half", (0.5 * h, 0.5 * h, 0.0))):
                    M = i_core(P, kind, profile("fact8", want * h), centre=cen)
                    r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False, rho_read=False, keep_field=True)
                    sn = r["slip_narrow"] if not no_lower_open else narrow_without_lower_open(M, x)
                    lg = r["_lam"][..., 1] - r["_lam"][..., 2]
                    all_open = bool((lg >= G_OPEN).all())
                    if want >= 1.5:
                        good = sn == 0
                        part = "b"
                    else:
                        part = "c"
                        good = (sn == r["slip_wide"] and sn > 0) if all_open else True
                    ok &= bool(good)
                    out["rows"].append(dict(part=part, N=N, line=kind, placement=cname, true_half_gap_spacings=want, narrow=sn,
                                            wide=r["slip_wide"], all_nodes_lower_open=all_open, lower_closure=r["lower_closure"], good=bool(good)))
                    print("C7c(%s)" % part, N, kind, cname, want, "narrow", sn, "wide", r["slip_wide"], "all lower-open", all_open, "ok" if good else "NO", flush=True)
        r7b = control_C7b(N, counts_only=True)
        ok &= r7b["met"]
        out["rows"].append(dict(part="d", N=N, C7b=r7b))
    out["met"] = bool(ok)
    return out


def narrow_without_lower_open(M, x):
    """The failing input of C7c: the narrow rule applied without the lower-open condition."""
    lam, F = frames(M)
    q = quats(F)
    hg = lam[..., 0] - lam[..., 1]
    top_open = hg >= H_OPEN
    L = links_of(q)
    PL = plaquettes_of(L)
    n = 0
    for (i, j), p in PL.items():
        c = CLS[p]
        w_ = (c != 0) & ~corners_any(~top_open, i, j)
        n += int((w_ & (c != 2)).sum())
    for ax in range(3):
        amb = L[ax]["margin"] < MARGIN
        w_ = amb & ~ends_any(~top_open, ax)
        n += int((w_ & ~L[ax]["e1pair"]).sum())
    return n


def equal_volume_radius(M, x):
    """The failing input of C8: the radius of the sphere of the volume of the half-gap set (sub-grid of h / 4)."""
    h = x[1] - x[0]
    lam, F = frames(M)
    hg = lam[..., 0] - lam[..., 1]
    node = np.unravel_index(np.argmin(hg), hg.shape)
    N = len(x)
    lo = [max(0, c - 6) for c in node]
    hi = [min(N - 1, c + 6) for c in node]
    m6 = EN.to6(M[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1])
    sh = [(hi[a] - lo[a]) * 4 + 1 for a in range(3)]
    coords = np.meshgrid(*[np.arange(sh[a]) / 4 for a in range(3)], indexing="ij")
    comp = np.stack([ndimage.map_coordinates(m6[..., c], coords, order=1, mode="nearest") for c in range(6)], -1)
    Ms = EN.from6(comp)
    ls = np.empty(Ms.shape[:3] + (3,))
    Fs = np.empty(Ms.shape)
    EN.eig_field(np.ascontiguousarray(Ms), ls, Fs)
    mask = (ls[..., 0] - ls[..., 1]) < H_OPEN
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    c0 = tuple((node[a] - lo[a]) * 4 for a in range(3))
    vol = (lab == lab[c0]).sum() * (h / 4) ** 3
    return float((3 * vol / (4 * np.pi)) ** (1 / 3))


def control_C8(Ns=(96, 97, 144), equal_volume=False):
    out = dict(rows=[])
    ok = True
    widths = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
    for N in Ns:
        x, h, P = grid_P(N)
        K = 300.0 if N < 144 else 1000.0
        z0 = node_plane(x, 0.0)
        geoms = [("ring 0.3", dict(kind="ring", a=0.3, centre=(0, 0, 0), tilt=0.0)),
                 ("ring 0.6 tilted", dict(kind="ring", a=0.6, centre=(0, 0, 0), tilt=np.pi / 6)),
                 ("ring 1.0 off 0.31", dict(kind="ring", a=1.0, centre=(0, 0, z0 + 0.31), tilt=0.0)),
                 ("ring 2.0 tilted", dict(kind="ring", a=2.0, centre=(0, 0, 0), tilt=np.pi / 5)),
                 ("line z", dict(kind="linez", a=0.0, centre=(0, 0, 0), tilt=0.0)),
                 ("line diagonal", dict(kind="lined", a=0.0, centre=(0, 0, 0), tilt=0.0))]
        table = {}
        for wv in widths:
            prof = profile("fact8", wv * h, K=K)
            for gname, gk in geoms:
                M = k_core(P, gk["kind"], prof, a=gk["a"], centre=gk["centre"], tilt=gk["tilt"])
                if equal_volume:
                    rv = equal_volume_radius(M, x) / h
                else:
                    r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False)
                    rv = r.get("rho_t_spacings")
                table[(wv, gname)] = rv
            # points: constant frame, and a frame turning over two and over six core radii
            for fname, nturn in (("point constant frame", None), ("point frame over 2 radii", 2.0), ("point frame over 6 radii", 6.0)):
                d, _ = geom(P, "point")
                g = prof(d)
                lam = np.stack([0.4 + g, np.full_like(g, 0.4), np.zeros_like(g)], -1)
                if nturn is None:
                    M = EN.field_of_R(np.broadcast_to(np.eye(3), g.shape + (3, 3)), lam)
                else:
                    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
                    M = EN.field_of_R(EN.rot_of_q(EN.tex_q(X, Y, Z, 1, nturn * wv * h)), lam)
                r = read_state(M, x, hopf_read=False, degree_read=False, texture_read=False)
                table[(wv, fname)] = r.get("rho_t_spacings")
        for wv in widths:
            line_reads = [table[(wv, g)] for g, _ in geoms]
            within = all(v is not None and -0.25 <= v - wv <= 0.05 for v in line_reads)
            spread = (max(line_reads) - min(line_reads)) if all(v is not None for v in line_reads) else None
            row = dict(N=N, true=wv, reads={g: table[(wv, g)] for g, _ in geoms}, points={p: table[(wv, p)] for p in
                       ("point constant frame", "point frame over 2 radii", "point frame over 6 radii")}, within=bool(within), spread=spread)
            if not equal_volume:
                ok &= bool(within and spread is not None and spread <= 0.2)
            out["rows"].append(row)
            print("C8%s" % (" equal-volume" if equal_volume else ""), N, wv, {k: (None if v is None else round(v, 3)) for k, v in row["reads"].items()},
                  {k: (None if v is None else round(v, 3)) for k, v in row["points"].items()}, "within" if within else "OUT", flush=True)
        for g, _ in geoms:
            seq = [table[(wv, g)] for wv in widths]
            mono = all(seq[i + 1] > seq[i] for i in range(len(seq) - 1))
            if not equal_volume:
                ok &= bool(mono)
            gate15 = table[(1.5, g)] is not None and table[(1.5, g)] >= GATE_RHO
            gate10 = table[(1.0, g)] is not None and table[(1.0, g)] >= GATE_RHO
            if not equal_volume:
                ok &= bool(gate15 and not gate10)
            out["rows"].append(dict(N=N, geometry=g, monotone=bool(mono), true15_passes=bool(gate15), true10_passes=bool(gate10)))
    if equal_volume:
        # the plan's failing input: rings of radius 0.15 to 1.0 at a true half-gap radius of 0.77 spacings
        N = 96
        x, h, P = grid_P(N)
        prof = profile("fact8", 0.77 * h)
        passes = []
        for a in (0.15, 0.3, 0.5, 0.75, 1.0):
            M = k_core(P, "ring", prof, a=a)
            rv = equal_volume_radius(M, x) / h
            passes.append(dict(radius=a, read=rv, passes=bool(rv >= GATE_RHO)))
            print("C8 equal-volume ring", a, "at true 0.77 h reads", round(rv, 3), "passes" if rv >= GATE_RHO else "fails", flush=True)
        out["thin_rings"] = passes
    out["met"] = bool(ok)
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def selftest(names, out):
    res = {}
    t0 = time.time()
    for n in names:
        t = time.time()
        if n == "C1":
            res["C1"] = control_C1()
            res["C1_failing"] = control_C1(fail=True)
        elif n == "C1b":
            res["C1b"] = control_C1b()
            res["C1b_failing"] = control_C1b(strict=True)
        elif n == "C2":
            res["C2"] = control_C2()
            res["C2_failing"] = control_C2(fail=True)
        elif n == "C3":
            res["C3"] = control_C3()
            res["C3_failing_node_only"] = control_C3(node_only=True)
            res["C3_failing_class_m562"] = control_C3(class_m562=True)
        elif n == "C7":
            res["C7"] = control_C7()
        elif n == "C7b":
            res["C7b"] = control_C7b()
            res["C7b_failing"] = control_C7b(exempt_top_closed_only=True)
        elif n == "C7c":
            res["C7c"] = control_C7c()
            res["C7c_failing"] = control_C7c(no_lower_open=True)
        elif n == "C8":
            res["C8"] = control_C8()
            res["C8_failing"] = control_C8(Ns=(), equal_volume=True)
        print(n, "met" if res[n]["met"] else "NOT MET", "(%.0f s)" % (time.time() - t), flush=True)
        Path(out).write_text(json.dumps(jsonable(res), indent=1) + "\n")
    print("selftest done %.0f s" % (time.time() - t0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        selftest(a.selftest.split(","), a.out)
        return
    ap.print_help()


def closed_set_shape(M, x):
    """The top-closed set of section 3 (g) (the top-closed nodes and the centres of the resolved J and K plaquettes,
    as read_state builds it) and its size: the largest distance from its centroid (the extent of read_state) and the
    largest distance between two of its members. Path stage (section 6 (e): a point is one node or one plaquette
    cluster within 2 h)."""
    h = x[1] - x[0]
    lam, F = frames(M)
    q = quats(F)
    hg = lam[..., 0] - lam[..., 1]
    top_open = hg >= H_OPEN
    PL = plaquettes_of(links_of(q))
    pts = []
    tc = hg < H_TH
    if tc.any():
        pts.append(np.stack([x[a] for a in np.nonzero(tc)], -1))
    for (i, j), p in PL.items():
        c = CLS[p]
        res = ((c == 3) | (c == 4)) & corners_any(~top_open, i, j)
        if res.any():
            pts.append(plaquette_centres(np.argwhere(res), i, j, x[0], h))
    if not pts:
        return dict(count=0, extent=None, largest_pair=None)
    P = np.concatenate(pts)
    ext = float(np.linalg.norm(P - P.mean(0), axis=1).max())
    if len(P) > 4000:
        from scipy.spatial import ConvexHull
        try:
            P = P[ConvexHull(P).vertices]
        except Exception:  # noqa: BLE001  (a flat set: every member kept)
            pass
    from scipy.spatial.distance import pdist
    pair = float(pdist(P).max()) if len(P) > 1 else 0.0
    return dict(count=int(len(np.concatenate(pts))), extent=ext, largest_pair=pair)


if __name__ == "__main__":
    if "--print-word-check" in sys.argv or "--roughness-check" in sys.argv:
        main_s2()
    else:
        main()
