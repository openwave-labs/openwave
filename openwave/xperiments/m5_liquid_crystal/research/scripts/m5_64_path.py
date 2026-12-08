"""M5.64, the path stage: amendments 4 to 6 of m5_64_path_stage.md with section 6 of m5_64_task_details.md.

Method 1 of section 6 (b) with rows 2 and 3 of amendment 6 section III, the refinement of section 6 (d), the action of
section 6 (a), the records of section 6 (e) with the prints of amendment A3, the words of section 6 (f) (amendment 5:
method 1 only; amendment 6: the mode of 12 images without refinement), OW64-2 parts a (amendment 4 section I, reading
(ii)) and b, the subsample print, the two timing units, and controls P1 (a), P1 (a12), P2, P4, P5, history (3) of A2
and C9. The field, the energy (equations (1) and (2)), the readers (section 3) and the kernels are those of
m5_64_energy.py, m5_64_reads.py, m5_42_eq42.py and m5_47_evolve.py, imported unchanged.

The metric (section 2, the time part of m5_47_evolve with L1 -> c2, kappa -> c4):

    2T(d) = 2 h^3 sum_n [ c2 w_n |d|^2 + c4 sum_{i,s} w_d |[d, d_i^s M]|^2 ],     dl^2 = 2T(dM),  M_eff(s) = 2T(dM/ds)

The action and the Euclidean time (section 6 (a)), on the piecewise-linear path through the images, s = k + t on
segment k, each segment subdivided in 4 and 8 (rows at 96) or 8 and 16 (the row of 12 images):

    S = int_0^{s_x} ds sqrt(2 M_eff(s) (E(s) - E_0)),     dtau = dl / sqrt(2 (E - E_0))

s_x the first point after the highest image where E returns to E_0 (linear interpolation of E between sub-points); a
dip below E_0 before the highest image counts 0 up to 1e-8 |E_0| and gives START NOT AT MINIMUM beyond it.

Method 1 (section 6 (b), amendment 4 section III (10), amendment 6 section III rows 2 and 3):

    u = t / |t|, t the upwinded difference of the neighbors (the tangent of section 6 (b))
    F = -g + (g . u) u;  on the climbing image (the highest movable image, from iteration 500)  F = -g + 2 (g . u) u
    FIRE over the movable images of a string (N_min 5, f_inc 1.1, f_dec 0.5, alpha 0.1, f_alpha 0.99), the largest
        step 1 / sqrt(lam_max), lam_max the 30-step Euclidean power estimate on image 0 (generator 6411), the first
        step a tenth of it; a negative power P = F . v resets (v = 0, step halved, alpha restored), P = 0 changes nothing
    then the reset to equal arc in dl^2 = 2T_{(x_k + x_{k+1}) / 2}(x_{k+1} - x_k); from the climb on the climbing
        image is held and each side of it is spaced apart
    CONVERGED: on every movable image the rms of the perpendicular force per free component <= 1e-4 h^3, the
        climbing image's largest component <= 1e-4 h^3, and the barrier dE = E_max - E_0 within 1e-6 of itself
        over the last 200 iterations (all from iteration 700); CAPPED 4000; STALLED (step below 1e-3 of its largest
        for 200 iterations); ABNORMAL (a non-finite value, or a worker without a result); CUT (the wall cap)

Refinement (section 6 (d), rows at 96 after CONVERGED): sub-strings of 6 interior images on the segments of (i) and
(ii), relaxed by the perpendicular force and the reset (no climbing image), CONVERGED at the bound of method 1 or
discarded at 2000 iterations; at most two rounds.

Equation-to-code map:

| Term or rule | Function |
| --- | --- |
| equations (1), (2) and their gradient (the kernels of m5_42_eq42 and m5_64_energy.wpot as they are) | LatticePhys.energy_grad, LatticePhys.energy |
| 2T of a segment at a point of it | _metric_planes, LatticePhys.seg_metric |
| the upwinded tangent; F and its perpendicular part | upwind, _tan_norm2, _tan_dots, _force_write, Core.op_force |
| FIRE and the end tests | Engine.iterate, Engine.end_tests, _fire_step |
| the reset to equal arc, the climbing image held | reset_targets, Engine.seglens, Core.op_interp |
| the power estimate (amendment 4 section III (10)) | m5_64_hessian.power_estimate, LatticePhys.lambda_max |
| S, the exit, the dips, l, tau | action_on, action_from_low, arc_lengths, tau_between, action_record |
| the words of section 6 (f) | path_word, signals, b_change_pairs |
| the refinement triggers (i), (ii) | refine_segments, PathRun.refinement |
| the records of section 6 (e), A3, the sheet | assemble, LatticePhys.pin_prints |
| OW64-2 part a, part b | part_a, part_b |
| equation (13), the memory rule | reads_at_once, mem_peak |
| the controls | control_P1, control_P2, control_P4, control_P5, control_A2H3, control_C9 |

The coordinator holds scalars only; every operation on a field runs in the worker that holds the image (images in
shared memory, at most r reads at once by equation (13)).

Commands (from this folder, python -I):

    m5_64_path.py --selftest [--out FILE]             checks of the code on toy grids and toys (not controls)
    m5_64_path.py --list-rows                         the queue's rows as one JSON list
    m5_64_path.py --row ID --out DIR                  a path row (PATH300-96, PATH300-144-12, PATH500-96, PATH1000-96)
                                                      or SUBSAMPLE300; resumes from its checkpoint; writes DIR/end.json
    m5_64_path.py --timing a|b --out FILE             a timing unit (wall times and counts only)
    m5_64_path.py --control ID --out DIR              P1a, P1a12, P2, P4, P5, A2-H3, C9; writes DIR/result.json
    m5_64_path.py --check-ends                        the stored ends against their recorded energies
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_42_eq42 as Q  # noqa: E402
import m5_47_evolve as E47  # noqa: E402
import m5_64_energy as EN  # noqa: E402
import m5_64_reads as RD  # noqa: E402
import m5_64_static as ST  # noqa: E402

# ----------------------------------------------------------------------------- folders and the files of the go

STAGE = HERE.parent / "checkpoints" / "m5_64"
PDIR = STAGE / "p"
S_ROWS = STAGE / "s" / "rows"
S2_ROWS = STAGE / "s2" / "rows"
GO_FILE = STAGE / "p_go_epoch.txt"
CAP_FILE = STAGE / "p_cap_epoch.txt"
MEM_FILE = STAGE / "p_mem_ceiling_bytes.txt"
CONTROLS = PDIR / "controls"
ROWS_OUT = PDIR / "rows"
TIMING = PDIR / "timing"

# ----------------------------------------------------------------------------- the rules of the plan

CAP_M1 = 4000                 # section 6 (b)
CLIMB_FROM = 500              # the highest image climbs after 500 iterations
CONV_F = 1e-4                 # rms of the perpendicular force per free component, and the climbing image's largest
                              # component, over h^3
CONV_DE = 1e-6                # the barrier changing by at most 1e-6 of itself
CONV_WINDOW = 200             # over the last 200 iterations
STALL_FRAC = 1e-3             # the FIRE step below a thousandth of its largest ...
STALL_ITERS = 200             # ... for 200 iterations
FIRE_NMIN, FIRE_FINC, FIRE_FDEC, FIRE_ASTART, FIRE_FALPHA = 5, 1.1, 0.5, 0.1, 0.99
FIRE_DT0 = 0.1                # the first step, a tenth of the largest (the standard ratio of FIRE)
SUB_IMAGES = 6                # section 6 (d): sub-strings of 6 interior images
SUB_CAP = 2000
ROUNDS = 2
INTERVAL_MIN = 5              # a closure interval of fewer than 5 images is refined
READ_EVERY = 10
DIP_TOL = 1e-8                # section 6 (a)
QUAD_TOL = 1e-3
GATE_RHO = RD.GATE_RHO        # 1.25 spacings
PART_A_FLOOR = 0.2            # amendment 3 section IV, test 3
SUM_TOL = 1e-10               # amendment 3 section IV, test 4
PART_B_LOW, PART_B_HIGH = 0.05, 0.25   # the band of C8 (amendment 3 section IV, part b)
POWER_STEPS, POWER_SEED, POWER_DELTA = 30, 6411, 1e-6
MEM_READ = 1152               # bytes per node of one read (section 12)
UNTESTED_96 = "the prediction of a K^{-1/4} ratio is untested on this grid (N = 96)"
UNTESTED_144 = "the prediction of a K^{-1/4} ratio is untested at N = 144 (one K)"

# the rows of the queue (amendment 5 section I, amendment 6 section II)
ROWS = {
    "PATH300-96": dict(K=300.0, N=96, images=24, refine=True, subdiv=(4, 8), image0=("s2", "PB300-96"), he="HE300-96",
                       place=3, fallback_place=3, workers=11),
    "PATH300-144-12": dict(K=300.0, N=144, images=12, refine=False, subdiv=(8, 16), image0=("s2", "PB300-144"),
                           h3_control="H3-PB300-144", place=4, fallback_place=None, workers=10),
    "PATH500-96": dict(K=500.0, N=96, images=24, refine=True, subdiv=(4, 8), image0=("s2", "PB500-96"), he="HE500-96",
                       place=5, fallback_place=4, workers=11),
    "PATH1000-96": dict(K=1000.0, N=96, images=24, refine=True, subdiv=(4, 8), image0=("s", "S1000-96"), he="HE1000-96",
                        place=None, fallback_place=5, workers=11),
}
SUBSAMPLE = "SUBSAMPLE300"
SUBSAMPLE_IDX = [int(round(23 * j / 11)) for j in range(12)]   # 0, 2, 4, 6, 8, 10, 13, 15, 17, 19, 21, 23
TIMING_UNITS = dict(a="PATH300-96", b="PATH300-144-12")
CONTROL_IDS = ("P1a", "P1a12", "P2", "P4", "P5", "A2-H3", "C9")


def now():
    return time.time()


def write_json(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(RD.jsonable(d), indent=1) + "\n")
    os.replace(tmp, path)


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def cap_epoch():
    return float(CAP_FILE.read_text().split()[0])


def go_epoch():
    return float(GO_FILE.read_text().split()[0])


def mem_ceiling():
    return float(MEM_FILE.read_text().split()[0])


# ----------------------------------------------------------------------------- equation (13): reads at once

def mem_peak(N, P, w, r):
    """The memory rule of amendment 6 section V: 8 * 6 N^3 (3 P + 2 w) + 1152 r N^3 bytes."""
    return 8.0 * 6.0 * N ** 3 * (3 * P + 2 * w) + MEM_READ * r * N ** 3


def reads_at_once(N, P, w, C):
    """Equation (13): r = min(w, floor((C - 8 * 6 N^3 (3 P + 2 w)) / (1152 N^3)))."""
    return int(min(w, math.floor((C - 8.0 * 6.0 * N ** 3 * (3 * P + 2 * w)) / (MEM_READ * N ** 3))))


def row_parts(spec):
    """(P, w) of method 1 and, for a row at 96, of its refinement with every image of two rounds held (84 images)."""
    w = spec["workers"]
    parts = dict(method1=(spec["images"], w))
    if spec["refine"]:
        parts["refinement"] = (spec["images"] + ROUNDS * 5 * SUB_IMAGES, w)
    return parts


def row_reads(spec, C):
    return {k: reads_at_once(spec["N"], P, w, C) for k, (P, w) in row_parts(spec).items()}


# ----------------------------------------------------------------------------- compiled kernels

@njit(cache=True)
def _metric_planes(m_at, xa, xb, h, c2, c4, comm, i0, i1, wts, IDX):
    """2T at the state m_at (six components) of the displacement d = xb - xa, over the nodes with i0 <= i < i1:
    2 h^3 sum_n [ c2 w_n |d|^2 + c4 sum_{i,s} w_d |[d, d_i^s M]|^2 ] (section 2; the weights and differences of
    m5_47_evolve, the commutator part dropped when comm is False)."""
    N = m_at.shape[0]
    val = np.zeros((3, 2), dtype=np.bool_)
    wdv = np.zeros((3, 2))
    Mn = np.zeros((3, 3))
    D = np.zeros((3, 2, 3, 3))
    R = np.zeros((3, 3))
    C = np.zeros((3, 3))
    T = np.zeros((3, 3))
    acc = 0.0
    for i in range(i0, i1):
        for j in range(N):
            for k in range(N):
                wn = E47._weights(i, j, k, N, wts, val, wdv)
                s2 = 0.0
                for a in range(3):
                    for b in range(3):
                        v = xb[i, j, k, IDX[a, b]] - xa[i, j, k, IDX[a, b]]
                        R[a, b] = v
                        s2 += v * v
                e = c2 * wn * s2
                if comm and s2 > 0.0:
                    E47._differences(m_at, i, j, k, h, val, IDX, Mn, D)
                    for ax in range(3):
                        for s in range(2):
                            wd = wdv[ax, s]
                            if wd > 0.0:
                                E47._comm(R, D[ax, s], T, C)
                                c = 0.0
                                for a in range(3):
                                    for b in range(3):
                                        c += C[a, b] * C[a, b]
                                e += c4 * wd * c
                acc += e
    return 2.0 * h * h * h * acc


@njit(cache=True)
def _tan_norm2(xp, xc, xn, al, be):
    """t . t with t = al (xn - xc) + be (xc - xp) (flat arrays)."""
    tt = 0.0
    for n in range(xc.size):
        t = al * (xn[n] - xc[n]) + be * (xc[n] - xp[n])
        tt += t * t
    return tt


@njit(cache=True)
def _tan_dots(g, xp, xc, xn, al, be, nrm):
    """g . u and g . g with the unit tangent u = t / |t| (nrm = |t|; a division, as the tangent is normalized)."""
    gu = 0.0
    gg = 0.0
    for n in range(g.size):
        u = (al * (xn[n] - xc[n]) + be * (xc[n] - xp[n])) / nrm
        gu += g[n] * u
        gg += g[n] * g[n]
    return gu, gg


@njit(cache=True)
def _force_write(g, xp, xc, xn, al, be, nrm, c, v):
    """g <- F = -g + c u in place (u the unit tangent); returns (F . v, F . F, v . v, max |F|, finite)."""
    fv = 0.0
    ff = 0.0
    vv = 0.0
    mx = 0.0
    fin = True
    for n in range(g.size):
        u = (al * (xn[n] - xc[n]) + be * (xc[n] - xp[n])) / nrm
        f = -g[n] + c * u
        g[n] = f
        fv += f * v[n]
        ff += f * f
        vv += v[n] * v[n]
        a = abs(f)
        if a > mx:
            mx = a
        if not (f == f) or a == np.inf:
            fin = False
    return fv, ff, vv, mx, fin


@njit(cache=True)
def _fire_step(x, v, f, a1, a2, dt):
    """v <- a1 v + a2 f; v <- v + dt f; x <- x + dt v. Returns finite."""
    fin = True
    for n in range(x.size):
        vn = a1 * v[n] + a2 * f[n]
        vn += dt * f[n]
        v[n] = vn
        xn = x[n] + dt * vn
        x[n] = xn
        if not (xn == xn) or abs(xn) == np.inf:
            fin = False
    return fin


@njit(cache=True)
def _all_finite(a):
    for n in range(a.size):
        v = a[n]
        if not (v == v) or abs(v) == np.inf:
            return False
    return True


# ----------------------------------------------------------------------------- the physics a worker holds

PAIRS6 = [(int(Q.IU0[c]), int(Q.IU1[c])) for c in range(6)]
IDXF = Q.IDX.reshape(-1)


class LatticePhys:
    """Equations (1) and (2) on N^3, the metric of section 2 and the reads of section 3, with preallocated buffers.
    energy_grad gives the energy of m5_64_energy.Soft.evaluate (the same kernels, called as they are) and its gradient
    to rounding (the selftest compares the two)."""

    kind = "lattice"

    def __init__(self, N, K, w=EN.W_PIN):
        self.N, self.K, self.w = int(N), float(K), float(w)
        self.x, self.h = EN.grid(self.N)
        self.h3 = self.h ** 3
        self.size = 6 * self.N ** 3
        self.nfree = 6 * (self.N - 2) ** 3
        self.shape6 = (self.N,) * 3 + (6,)
        self.M = np.zeros((self.N,) * 3 + (3, 3))
        self.G0 = np.broadcast_to(np.zeros((1, 1, 1, 3, 3)), (self.N,) * 3 + (3, 3))
        self.gI = np.zeros((1, 1, 1, 3, 3))
        self.ra = np.zeros((1, 1, 1))
        self._buf = None
        self._idn = None

    # buffers that a read does not need are dropped before it and made again after it
    def bufs(self):
        if self._buf is None:
            self._buf = np.zeros((self.N,) * 3 + (3, 3))
            self._idn = np.zeros((self.N,) * 3)
        return self._buf, self._idn

    def drop_bufs(self):
        self._buf = None
        self._idn = None

    def m6(self, x):
        return x.reshape(self.shape6)

    def to_M(self, x):
        np.take(self.m6(x), IDXF, axis=3, out=self.M.reshape(self.shape6[:3] + (9,)), mode="clip")
        return self.M

    def _parts(self, U2, U4, W12, W23, WP):
        h3 = self.h3
        out = dict(U2=U2, U4=U4, W12=h3 * W12, W23=h3 * W23, Wpin=h3 * WP)
        out["E"] = U2 + U4 + out["W12"] + out["W23"] + out["Wpin"]
        return out

    def energy(self, x):
        M = self.to_M(x)
        buf, idn = self.bufs()
        U2, U4, _, _, _ = Q.kernel(M, self.G0, Q.AVERAGED, self.h, EN.C2, EN.C4, 0.0, 0.0, 0.0, 0.0, False, False,
                                   0.0, 0.0, 0.0, buf, self.gI, idn)
        W12, W23, WP = EN.wpot(M, self.K, self.w, False, buf, True, self.ra)
        p = self._parts(U2, U4, W12, W23, WP)
        return p["E"], p

    def energy_grad(self, x, gout):
        M = self.to_M(x)
        buf, idn = self.bufs()
        U2, U4, _, _, _ = Q.kernel(M, self.G0, Q.AVERAGED, self.h, EN.C2, EN.C4, 0.0, 0.0, 0.0, 0.0, True, False,
                                   0.0, 0.0, 0.0, buf, self.gI, idn)
        g6 = gout.reshape(self.shape6)
        for c, (a, b) in enumerate(PAIRS6):
            np.copyto(g6[..., c], buf[..., a, b])
            if a != b:
                g6[..., c] += buf[..., b, a]
        W12, W23, WP = EN.wpot(M, self.K, self.w, True, buf, True, self.ra)
        for c, (a, b) in enumerate(PAIRS6):
            np.multiply(buf[..., a, b], self.h3, out=idn)
            g6[..., c] += idn
            if a != b:
                np.multiply(buf[..., b, a], self.h3, out=idn)
                g6[..., c] += idn
        g6[0] = 0.0
        g6[-1] = 0.0
        g6[:, 0] = 0.0
        g6[:, -1] = 0.0
        g6[:, :, 0] = 0.0
        g6[:, :, -1] = 0.0
        p = self._parts(U2, U4, W12, W23, WP)
        return p["E"], p

    def metric(self, m_at, xa, xb, i0, i1, comm=True):
        return float(_metric_planes(self.m6(m_at), self.m6(xa), self.m6(xb), self.h, EN.C2, EN.C4, comm, int(i0), int(i1),
                                    Q.AVERAGED, Q.IDX))

    def scratch6(self):
        """A six-component view on the gradient buffer (free while no gradient is taken)."""
        buf, _ = self.bufs()
        return buf.reshape(-1)[: self.size]

    def seg_metric(self, xa, xb, t, i0, i1):
        """2T at (1 - t) xa + t xb of xb - xa over the planes i0 <= i < i1 (the evaluation point is made on the planes
        that the differences need)."""
        N = self.N
        sc = self.m6(self.scratch6())
        a6, b6 = self.m6(xa), self.m6(xb)
        lo, hi = max(i0 - 1, 0), min(i1 + 1, N)
        if t == 0.5:
            np.add(a6[lo:hi], b6[lo:hi], out=sc[lo:hi])
            sc[lo:hi] *= 0.5
        else:
            np.subtract(b6[lo:hi], a6[lo:hi], out=sc[lo:hi])
            sc[lo:hi] *= t
            sc[lo:hi] += a6[lo:hi]
        return self.metric(sc.reshape(-1), xa, xb, i0, i1)

    def read(self, x):
        self.drop_bufs()
        M = self.to_M(x)
        r = RD.read_state(M, self.x, K=self.K)
        out = ST.lean_read(r)
        if r["closure"]:
            out["closed_set_shape"] = RD.closed_set_shape(M, self.x)
        return out

    def vacuum(self, out):
        o = self.m6(out)
        o[...] = EN.to6(np.diag(EN.LAM))

    def pin_prints(self, x, node=None):
        """The prints of amendment A3 on one image: E_pin, the reference pin E_ref, the trace sector's energy (the
        bracket of identity (A1)); at the closure point the eigenvalues and t; the largest |t - 1.4| over the top-closed
        nodes and over the nodes with h < s12 / 2 in the cube of half-width 6 h about the closure point."""
        self.drop_bufs()
        M = self.to_M(x)
        h3 = self.h3
        t = M[..., 0, 0] + M[..., 1, 1] + M[..., 2, 2]
        lam = np.empty(M.shape[:3] + (3,))
        F = np.empty(M.shape)
        EN.eig_field(np.ascontiguousarray(M), lam, F)
        g12 = lam[..., 0] - lam[..., 1]
        E_pin = h3 * float((self.w * (t / 3.0 - EN.TRACE0 / 3.0) ** 2).sum())
        E_ref = (self.w / 9.0) * h3 * float(((g12 - EN.S12) ** 2).sum())
        Mt = (t / 3.0)[..., None, None] * np.eye(3)
        Gz = np.zeros_like(Mt)
        gU = np.zeros_like(Mt)
        U2t, _, _, _, _ = Q.kernel(np.ascontiguousarray(Mt), Gz, Q.AVERAGED, self.h, EN.C2, EN.C4, 0.0, 0.0, 0.0, 0.0,
                                   False, False, 0.0, 0.0, 0.0, gU, self.gI, np.zeros(M.shape[:3]))
        out = dict(E_pin=E_pin, E_ref=E_ref, trace_sector=float(U2t) + E_pin)
        if node is not None:
            node = tuple(int(v) for v in node)
            out["closure_point_eigenvalues"] = lam[node].tolist()
            out["closure_point_trace"] = float(t[node])
            tc = g12 < RD.H_TH
            out["max_dt_top_closed"] = float(np.abs(t[tc] - EN.TRACE0).max()) if tc.any() else None
            lo = [max(0, c - 6) for c in node]
            hi = [min(self.N - 1, c + 6) + 1 for c in node]
            sl = tuple(slice(lo[a], hi[a]) for a in range(3))
            half = g12[sl] < RD.H_OPEN
            out["max_dt_half_gap_cube"] = float(np.abs(t[sl][half] - EN.TRACE0).max()) if half.any() else None
        return out

    def lambda_max(self, x, seed=POWER_SEED):
        import m5_64_hessian as HS
        r = HS.power_estimate(EN.Soft(self.N, self.K), np.ascontiguousarray(self.m6(x)), steps=HS.POWER_STEPS,
                              seed=HS.POWER_SEED, delta=HS.DELTA)
        return dict(lam_max=r.get("lam_max"), finite=bool(r.get("finite")), products=int(r.get("products", 0)),
                    node_evals=int(r.get("node_evals", 0)), wall_s=float(r.get("wall_s", 0.0)))


class ToyPhys:
    """The two-dimensional potential of control P1 (section 7) and its constant metric dx^2 + mu dy^2:
    V = r^2 - 2 r^3 + a4 r^4 + eps y^2."""

    kind = "toy"

    def __init__(self, eps=0.2, a4=0.8, mu=0.1):
        self.eps, self.a4, self.mu = float(eps), float(a4), float(mu)
        self.N, self.size, self.nfree, self.h3 = 1, 2, 2, 1.0

    def V(self, p):
        r = math.hypot(p[0], p[1])
        return r * r - 2 * r ** 3 + self.a4 * r ** 4 + self.eps * p[1] ** 2

    def energy(self, x):
        E = self.V(x)
        return E, dict(E=E)

    def energy_grad(self, x, gout):
        r = math.hypot(x[0], x[1])
        c = 2 - 6 * r + 4 * self.a4 * r * r
        gout[0] = c * x[0]
        gout[1] = c * x[1] + 2 * self.eps * x[1]
        E = self.V(x)
        return E, dict(E=E)

    def seg_metric(self, xa, xb, t, i0, i1):
        d0 = xb[0] - xa[0]
        d1 = xb[1] - xa[1]
        return d0 * d0 + self.mu * d1 * d1

    def read(self, x):
        return dict(B=None)

    def drop_bufs(self):
        pass

    def lambda_max(self, x, seed=POWER_SEED):
        """The 30-step Euclidean power estimate of section 6 (b) on the toy, from central gradient differences."""
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(2)
        v /= np.linalg.norm(v)
        gp, gm = np.zeros(2), np.zeros(2)
        th = None
        for _ in range(POWER_STEPS):
            e = POWER_DELTA / np.abs(v).max()
            self.energy_grad(x + e * v, gp)
            self.energy_grad(x - e * v, gm)
            w = (gp - gm) / (2 * e)
            th = float(v @ w)
            v = w / np.linalg.norm(w)
        return dict(lam_max=th, finite=bool(np.isfinite(th)), products=POWER_STEPS, node_evals=2 * POWER_STEPS, wall_s=0.0)

    def saddle(self):
        """The saddle on the x axis, its V, and the second minimum (closed forms of section 7)."""
        a4 = self.a4
        disc = 36 - 32 * a4
        rs = (6 - math.sqrt(disc)) / (8 * a4)
        rmin = (3 + math.sqrt(9 - 8 * a4)) / (4 * a4)
        rx = (1 - math.sqrt(1 - a4)) / a4
        return rs, self.V(np.array([rs, 0.0])), rmin, rx


def make_phys(spec):
    if spec[0] == "lattice":
        return LatticePhys(spec[1], spec[2])
    return ToyPhys(*spec[1:])


# ----------------------------------------------------------------------------- slot stores and the worker side

class LocalStore:
    def __init__(self):
        self.a = {}

    def get(self, sid):
        return self.a[sid]

    def create(self, sid, n):
        self.a[sid] = np.zeros(n)

    def drop(self, sid):
        self.a.pop(sid, None)


class ShmStore:
    def __init__(self):
        self.a = {}

    def attach(self, sid, name, n):
        from multiprocessing import shared_memory
        if sid in self.a:
            return
        s = shared_memory.SharedMemory(name=name)
        self.a[sid] = (s, np.ndarray((n,), np.float64, buffer=s.buf))

    def get(self, sid):
        return self.a[sid][1]

    def drop(self, sid):
        e = self.a.pop(sid, None)
        if e is not None:
            s, arr = e
            del arr
            try:
                s.close()
            except BufferError:
                pass


class Core:
    """The operations that touch fields. Each takes a list of jobs and returns one result per job, in order."""

    def __init__(self, phys, store, sem=None):
        self.ph = phys
        self.st = store
        self.sem = sem

    def A(self, sid):
        return self.st.get(sid)

    def op_grad(self, jobs):
        out = []
        for img, xs, gs in jobs:
            g = self.A(gs)
            E, p = self.ph.energy_grad(self.A(xs), g)
            out.append((img, float(E), {k: float(v) for k, v in p.items()}, bool(np.isfinite(E) and _all_finite(g))))
        return out

    def op_energy(self, jobs):
        out = []
        for key, xs in jobs:
            E, p = self.ph.energy(self.A(xs))
            out.append((key, float(E), {k: float(v) for k, v in p.items()}))
        return out

    def op_force(self, jobs):
        """The force of section 6 (b): F = -g + (g . u) u, or -g + 2 (g . u) u on the climbing image, u the unit
        upwinded tangent; the perpendicular part's square |g|^2 - (g . u)^2 for the end test."""
        out = []
        for img, xp, xc, xn, gs, vs, al, be, climb in jobs:
            g = self.A(gs)
            a_p, a_c, a_n = self.A(xp), self.A(xc), self.A(xn)
            tt = _tan_norm2(a_p, a_c, a_n, al, be)
            nrm = math.sqrt(tt) if tt > 0.0 else 1.0
            if tt == 0.0:
                al = be = 0.0
            gu, gg = _tan_dots(g, a_p, a_c, a_n, al, be, nrm)
            c = (2.0 if climb else 1.0) * gu
            perp = max(gg - gu * gu, 0.0)
            fv, ff, vv, mx, fin = _force_write(g, a_p, a_c, a_n, al, be, nrm, c, self.A(vs))
            out.append((img, dict(perp_sq=perp, maxabs=mx, fv=fv, ff=ff, vv=vv, gu=gu, tt=tt, gg=gg,
                                  finite=bool(fin and math.isfinite(perp)))))
        return out

    def op_step(self, jobs):
        out = []
        for img, xs, vs, fs, a1, a2, dt in jobs:
            out.append((img, bool(_fire_step(self.A(xs), self.A(vs), self.A(fs), a1, a2, dt))))
        return out

    def op_seglen(self, jobs):
        out = []
        for key, xa, xb, i0, i1 in jobs:
            out.append((key, float(self.ph.seg_metric(self.A(xa), self.A(xb), 0.5, i0, i1))))
        return out

    def op_interp(self, jobs):
        for img, os_, xa, xb, w in jobs:
            o, a, b = self.A(os_), self.A(xa), self.A(xb)
            if w == 0.0:
                np.copyto(o, a)
            else:
                np.subtract(b, a, out=o)
                o *= w
                o += a
        return [None] * len(jobs)

    def op_zero(self, jobs):
        for sid in jobs:
            self.A(sid)[:] = 0.0
        return [None] * len(jobs)

    def op_read(self, jobs):
        out = []
        for img, xs in jobs:
            if self.sem is not None:
                self.sem.acquire()
            try:
                r = self.ph.read(self.A(xs))
            finally:
                if self.sem is not None:
                    self.sem.release()
            out.append((img, r))
        return out

    def op_point(self, jobs):
        """Sub-points of the action: E at (1 - t) xa + t xb (when asked) and M_eff = 2T there of xb - xa."""
        out = []
        for key, xa, xb, t, need_E in jobs:
            a, b = self.A(xa), self.A(xb)
            if self.ph.kind == "toy":
                p = (1 - t) * a + t * b
                E = self.ph.V(p) if need_E else None
                meff = self.ph.seg_metric(a, b, t, 0, 1)
                out.append((key, E, None, meff))
                continue
            sc = self.ph.scratch6()
            np.subtract(b, a, out=sc)
            sc *= t
            sc += a
            meff = self.ph.metric(sc, a, b, 0, self.ph.N)
            E, parts = (None, None)
            if need_E:
                E, parts = self.ph.energy(sc)
                E = float(E)
                parts = {k: float(v) for k, v in parts.items()}
            out.append((key, E, parts, float(meff)))
        return out

    def op_pin(self, jobs):
        out = []
        for img, xs, node in jobs:
            out.append((img, self.ph.pin_prints(self.A(xs), node)))
        return out

    def op_power(self, jobs):
        out = []
        for key, xs in jobs:
            out.append((key, self.ph.lambda_max(self.A(xs))))
        return out

    def op_fill(self, jobs):
        """Image 0 from a stored end (z of an npz), the vacuum, or the toy points."""
        out = []
        for sid, what, arg in jobs:
            a = self.A(sid)
            if what == "npz":
                z = np.load(arg, allow_pickle=False)["z"]
                a[:] = np.asarray(z, float).reshape(-1)
            elif what == "vacuum":
                self.ph.vacuum(a)
            elif what == "values":
                a[:] = np.asarray(arg, float)
            elif what == "npy":
                a[:] = np.load(arg, allow_pickle=False)
            out.append(bool(_all_finite(a)))
        return out

    def op_save(self, jobs):
        for sid, path in jobs:
            path = Path(path)
            tmp = path.with_name(path.name + ".part.npy")
            np.save(tmp, self.A(sid))
            os.replace(tmp, path)
        return [None] * len(jobs)

    def op_drop_bufs(self, jobs):
        self.ph.drop_bufs()
        return [None]


class WorkerLost(Exception):
    def __init__(self, wid, op):
        super().__init__(f"worker {wid} ended without a result during {op}")
        self.wid, self.op = wid, op


class WorkerError(Exception):
    pass


class LocalPool:
    """Every job in this process (the controls, the toy and the checks); the same operations as ProcPool."""

    def __init__(self, phys_spec, nworkers):
        self.n = int(nworkers)
        self.dead = set()
        self.store = LocalStore()
        self.core = Core(make_phys(phys_spec), self.store)
        self.size = self.core.ph.size
        self._next = 0
        self.evals = dict(grad=0, energy=0, metric_nodes=0, read=0)

    def alloc(self):
        sid = self._next
        self._next += 1
        self.store.create(sid, self.size)
        return sid

    def alloc_many(self, n):
        return [self.alloc() for _ in range(n)]

    def free(self, sids):
        for s in sids:
            self.store.drop(s)

    def local_core(self, phys_spec):
        return self.core

    def run(self, op, per_worker, **kw):
        res = []
        for jobs in per_worker:
            res.append(getattr(self.core, "op_" + op)(jobs, **kw) if jobs else [])
        return res

    def close(self):
        pass


def _orphan_watch(parent):
    """A worker ends by itself when its coordinator is gone (so a relaunched coordinator never overlaps it)."""
    import threading

    def run():
        while True:
            time.sleep(2.0)
            if os.getppid() != parent:
                os._exit(0)
    threading.Thread(target=run, daemon=True).start()


def _worker_main(wid, conn, phys_spec, sem):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    _orphan_watch(os.getppid())
    store = ShmStore()
    core = Core(make_phys(phys_spec), store, sem)
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        op, jobs, kw = msg
        if op == "stop":
            break
        try:
            if op == "attach":
                for sid, name, n in jobs:
                    store.attach(sid, name, n)
                res = None
            elif op == "detach":
                for sid in jobs:
                    store.drop(sid)
                res = None
            else:
                res = getattr(core, "op_" + op)(jobs, **kw)
            conn.send(("ok", res))
        except Exception:  # noqa: BLE001
            conn.send(("error", traceback.format_exc()))
    for sid in list(store.a):
        store.drop(sid)


class ProcPool:
    """Persistent worker processes (one thread each); the images live in shared memory, so no field is sent through a
    pipe; at most r reads run at once (a semaphore shared by the workers)."""

    def __init__(self, phys_spec, nworkers, reads_at_once):
        import multiprocessing as mp
        from multiprocessing import shared_memory
        self._shm = shared_memory
        ctx = mp.get_context("spawn")
        self.n = int(nworkers)
        self.size = make_phys(phys_spec).size if phys_spec[0] == "toy" else 6 * int(phys_spec[1]) ** 3
        self.sem = ctx.Semaphore(max(1, int(reads_at_once)))
        self.conns, self.procs = [], []
        for w in range(self.n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker_main, args=(w, b, phys_spec, self.sem), daemon=True)
            p.start()
            b.close()
            self.conns.append(a)
            self.procs.append(p)
        self.blocks = {}
        self.dead = set()
        self._next = 0

    def alloc(self):
        return self.alloc_many(1)[0]

    def alloc_many(self, n):
        out = []
        for _ in range(n):
            sid = self._next
            self._next += 1
            s = self._shm.SharedMemory(create=True, size=self.size * 8)
            self.blocks[sid] = s
            out.append(sid)
        self._bcast("attach", [(sid, self.blocks[sid].name, self.size) for sid in out])
        return out

    def free(self, sids):
        sids = [s for s in sids if s in self.blocks]
        if not sids:
            return
        self._bcast("detach", sids)
        for s in sids:
            b = self.blocks.pop(s)
            b.close()
            b.unlink()

    def _bcast(self, op, jobs):
        self.run(op, [jobs if w not in self.dead else [] for w in range(self.n)])

    def _recv(self, w, op):
        """('ok', result), ('lost', None) or ('error', text)."""
        c, p = self.conns[w], self.procs[w]
        while True:
            if c.poll(1.0):
                try:
                    return c.recv()
                except (EOFError, OSError):
                    return ("lost", None)
            if not p.is_alive():
                return ("lost", None)

    def run(self, op, per_worker, **kw):
        """Every worker with jobs gets them; every reply is collected (so no reply is left in a pipe), then a lost
        worker raises WorkerLost with the results of the others, and a failed operation raises WorkerError."""
        sent, lost, err = [], [], []
        for w, jobs in enumerate(per_worker):
            if w in self.dead:
                if jobs and op not in ("attach", "detach"):
                    lost.append(w)
                continue
            if jobs or op in ("attach", "detach"):
                try:
                    self.conns[w].send((op, jobs, kw))
                    sent.append(w)
                except (BrokenPipeError, OSError):
                    lost.append(w)
        res = [[] for _ in per_worker]
        for w in sent:
            st, r = self._recv(w, op)
            if st == "ok":
                res[w] = r if r is not None else []
            elif st == "lost":
                lost.append(w)
            else:
                err.append(f"worker {w} {op}: {r}")
        if lost:
            self.dead.update(lost)
            e = WorkerLost(lost[0], op)
            e.lost, e.partial = sorted(set(lost)), res
            raise e
        if err:
            raise WorkerError("\n".join(err))
        return res

    def pids(self):
        return [p.pid for p in self.procs]

    def local_core(self, phys_spec):
        """A core in the coordinator on the same shared blocks (only to redo the reads of a lost worker after method 1,
        amendment 6 section V)."""
        st = LocalStore()
        for sid, b in self.blocks.items():
            st.a[sid] = np.ndarray((self.size,), np.float64, buffer=b.buf)
        return Core(make_phys(phys_spec), st)

    def close(self):
        for c in self.conns:
            try:
                c.send(("stop", None, {}))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()
        for s in list(self.blocks):
            b = self.blocks.pop(s)
            try:
                b.close()
                b.unlink()
            except FileNotFoundError:
                pass

# ----------------------------------------------------------------------------- the coordinator: strings and FIRE

def upwind(Em, E0, Ep):
    """The upwinded tangent of section 6 (b) as weights (al, be) of t = al (x_{i+1} - x_i) + be (x_i - x_{i-1})."""
    if Ep > E0 > Em:
        return 1.0, 0.0
    if Ep < E0 < Em:
        return 0.0, 1.0
    dp, dm = abs(Ep - E0), abs(Em - E0)
    dmax, dmin = max(dp, dm), min(dp, dm)
    if dmax == 0.0:
        return 1.0, 1.0
    return (dmax, dmin) if Ep > Em else (dmin, dmax)


class Str:
    """One string: its images in order (the first and the last fixed), its FIRE state and its end."""

    def __init__(self, imgs, dtmax, climb, label, window=True):
        self.imgs = list(imgs)
        self.mov = self.imgs[1:-1]
        self.dtmax = float(dtmax)
        self.dt = FIRE_DT0 * self.dtmax
        self.a = FIRE_ASTART
        self.npos = 0
        self.stall = 0
        self.climb = bool(climb)
        self.window = bool(window)
        self.label = label
        self.dE = []
        self.ci = None
        self.end = None
        self.end_it = None
        self.last = {}

    def state(self):
        return dict(imgs=self.imgs, dtmax=self.dtmax, dt=self.dt, a=self.a, npos=self.npos, stall=self.stall,
                    climb=self.climb, window=self.window, label=self.label, dE=self.dE[-(CONV_WINDOW + 1):], ci=self.ci,
                    end=self.end, end_it=self.end_it)

    @classmethod
    def from_state(cls, d):
        s = cls(d["imgs"], d["dtmax"], d["climb"], d["label"], d["window"])
        for k in ("dt", "a", "npos", "stall", "dE", "ci", "end", "end_it"):
            setattr(s, k, d[k])
        return s


class Engine:
    """The coordinator of the images of one path: an image table (slots, owner, energy), the per-iteration commands to
    the workers, and the scalar decisions (tangent weights, FIRE, the end tests, the equal-arc reset). Nothing here
    touches a field."""

    def __init__(self, pool, h3, nfree, N, log=print):
        self.pool = pool
        self.h3, self.nfree, self.N = float(h3), int(nfree), int(N)
        self.I = {}
        self.dead = set()
        self.counts = dict(grad=0, metric_segments=0, read=0, point_E=0, point_M=0, energy=0)
        self.log = log
        self.local_core = None
        self.zero_resets = False      # the failing input of P1 (a12): the standard reset at a power of zero
        self.hold_ci = True           # the failing input of P1 (a12): the reset that moves the climbing image

    # ---- the image table
    def add_image(self, img, owner=None, movable=True, sids=None):
        if sids is None:
            n = 3 if movable else 1
            sids = self.pool.alloc_many(n) if hasattr(self.pool, "alloc_many") else [self.pool.alloc() for _ in range(n)]
        d = dict(x=sids[0], f=sids[1] if movable else None, v=sids[2] if movable else None, w=owner, E=None, parts=None)
        self.I[img] = d
        return d

    def drop_image(self, img, keep_x=False):
        d = self.I.pop(img)
        sids = [d["f"], d["v"]] + ([] if keep_x else [d["x"]])
        self.pool.free([s for s in sids if s is not None])
        if keep_x:
            self.I[img] = dict(x=d["x"], f=None, v=None, w=d["w"], E=d["E"], parts=d["parts"])

    def alive(self):
        return [w for w in range(self.pool.n) if w not in self.dead]

    def per_worker(self, pairs):
        jobs = [[] for _ in range(self.pool.n)]
        for w, j in pairs:
            jobs[w].append(j)
        return jobs

    def spread(self, items):
        """Round-robin over the live workers."""
        al = self.alive()
        if not al:
            return []
        return [(al[i % len(al)], it) for i, it in enumerate(items)]

    def run(self, op, pairs, **kw):
        res = self.pool.run(op, self.per_worker(pairs), **kw)
        return [r for wl in res for r in wl]

    # ---- the operations
    def grad(self, imgs):
        res = self.run("grad", [(self.I[i]["w"], (i, self.I[i]["x"], self.I[i]["f"])) for i in imgs])
        self.counts["grad"] += len(imgs)
        bad = []
        for img, E, p, fin in res:
            self.I[img]["E"], self.I[img]["parts"] = E, p
            if not fin:
                bad.append(img)
        return bad

    def read(self, imgs):
        own = []
        rest = []
        for i in imgs:
            w = self.I[i]["w"]
            if w is not None and w not in self.dead:
                own.append((w, (i, self.I[i]["x"])))
            else:
                rest.append((i, self.I[i]["x"]))
        own += self.spread(rest)
        res = self.run("read", own)
        self.counts["read"] += len(imgs)
        return {img: r for img, r in res}

    def seglens(self, segs):
        """dl^2 of each segment (a, b): 2T at its midpoint of x_b - x_a, the planes of all segments split evenly over the
        live workers (the partial sums added in plane order)."""
        al = self.alive()
        N = self.N
        total = len(segs) * N
        q = -(-total // len(al))
        pairs = []
        u = 0
        for si, (a, b) in enumerate(segs):
            i = 0
            while i < N:
                w = al[min(u // q, len(al) - 1)]
                take = min(N - i, q - (u % q))
                pairs.append((w, ((si, i), self.I[a]["x"], self.I[b]["x"], i, i + take)))
                i += take
                u += take
        res = self.run("seglen", pairs)
        self.counts["metric_segments"] += len(segs)
        acc = [dict() for _ in segs]
        for (si, i0), v in res:
            acc[si][i0] = v
        out = []
        for d in acc:
            s = 0.0
            for i0 in sorted(d):
                s += d[i0]
            out.append(s)
        return out

    def end_tests(self, s, it, fres):
        """The end tests of section 6 (b) at iteration it (before the step). Returns the end word or None."""
        bound = CONV_F * self.h3
        rms = {img: math.sqrt(fres[img]["perp_sq"] / self.nfree) for img in s.mov}
        s.last = dict(rms_max=max(rms.values()) / self.h3, ci=s.ci,
                      ci_max=(fres[s.imgs[s.ci]]["maxabs"] / self.h3) if s.ci is not None else None)
        if not all(v <= bound for v in rms.values()):
            return None
        if s.climb:
            if s.ci is None or fres[s.imgs[s.ci]]["maxabs"] > bound:
                return None
            if it < CLIMB_FROM + CONV_WINDOW or len(s.dE) < CONV_WINDOW + 1:
                return None
            win = s.dE[-(CONV_WINDOW + 1):]
            if max(win) - min(win) > CONV_DE * abs(s.dE[-1]):
                return None
        return "CONVERGED"

    def iterate(self, strs, it, read_now=False, on_read=None):
        """One iteration of section 6 (b) on every string that has not ended (they share the workers): gradients,
        reads (when due), tangents and forces, the end tests, FIRE, the step, the segment lengths, the reset."""
        act = [s for s in strs if s.end is None]
        if not act:
            return
        movs = [i for s in act for i in s.mov]
        bad = set(self.grad(movs))
        for s in act:
            if bad.intersection(s.mov):
                s.end, s.end_it = "ABNORMAL", it
        act = [s for s in act if s.end is None]
        if read_now and on_read is not None:
            on_read(it, [i for s in act for i in s.mov])
        pairs = []
        for s in act:
            E = [self.I[i]["E"] for i in s.imgs]
            s.ci = (1 + int(np.argmax(E[1:-1]))) if (s.climb and it >= CLIMB_FROM) else None
            s.dE.append(max(E) - E[0])
            if len(s.dE) > 2 * (CONV_WINDOW + 1):
                del s.dE[: len(s.dE) - (CONV_WINDOW + 1)]
            for j in range(1, len(s.imgs) - 1):
                al, be = upwind(E[j - 1], E[j], E[j + 1])
                im = s.imgs[j]
                d = self.I[im]
                pairs.append((d["w"], (im, self.I[s.imgs[j - 1]]["x"], d["x"], self.I[s.imgs[j + 1]]["x"], d["f"], d["v"],
                                       al, be, j == s.ci)))
        fres = dict(self.run("force", pairs))
        steps = []
        for s in act:
            if not all(fres[i]["finite"] for i in s.mov):
                s.end, s.end_it = "ABNORMAL", it
                continue
            w = self.end_tests(s, it, fres)
            if w is not None:
                s.end, s.end_it = w, it
                continue
            if s.stall >= STALL_ITERS:
                s.end, s.end_it = "STALLED", it
                continue
            P = sum(fres[i]["fv"] for i in s.mov)
            FF = sum(fres[i]["ff"] for i in s.mov)
            VV = sum(fres[i]["vv"] for i in s.mov)
            if P > 0.0:
                a1, a2 = (1.0 - s.a, s.a * math.sqrt(VV) / math.sqrt(FF)) if FF > 0.0 else (1.0, 0.0)
                s.npos += 1
                if s.npos > FIRE_NMIN:
                    s.dt = min(s.dt * FIRE_FINC, s.dtmax)
                    s.a *= FIRE_FALPHA
            elif P < 0.0 or (self.zero_resets and P == 0.0):
                s.npos = 0
                s.dt *= FIRE_FDEC
                s.a = FIRE_ASTART
                a1, a2 = 0.0, 0.0
            else:
                a1, a2 = 1.0, 0.0
            s.stall = s.stall + 1 if s.dt < STALL_FRAC * s.dtmax else 0
            for im in s.mov:
                d = self.I[im]
                steps.append((d["w"], (im, d["x"], d["v"], d["f"], a1, a2, s.dt)))
        if not steps:
            return
        fin = dict(self.run("step", steps))
        moved = [s for s in act if s.end is None]
        for s in moved:
            if not all(fin[i] for i in s.mov):
                s.end, s.end_it = "ABNORMAL", it
        moved = [s for s in moved if s.end is None]
        segs = [(s.imgs[k], s.imgs[k + 1]) for s in moved for k in range(len(s.imgs) - 1)]
        dl2 = self.seglens(segs) if segs else []
        u = 0
        ijobs = []
        for s in moved:
            n = len(s.imgs)
            d = np.sqrt(np.maximum(np.array(dl2[u:u + n - 1]), 0.0))
            u += n - 1
            for j, k, w in reset_targets(d, s.ci if (s.climb and self.hold_ci) else None):
                im = s.imgs[j]
                ijobs.append((self.I[im]["w"], (im, self.I[im]["f"], self.I[s.imgs[k]]["x"], self.I[s.imgs[k + 1]]["x"], w)))
        self.run("interp", ijobs)
        for _, (im, *_r) in ijobs:
            d = self.I[im]
            d["x"], d["f"] = d["f"], d["x"]


def reset_targets(d, ci=None):
    """The equal-arc reset of section 6 (b) with row 2 of amendment 6 section III. d: the lengths of the n - 1 segments.
    Returns (j, k, w) for each movable image j to be moved: x_j <- x_k + w (x_{k+1} - x_k). With ci (from the climb
    on) the climbing image is held and each side of it is spaced apart."""
    n = len(d) + 1
    s = np.concatenate([[0.0], np.cumsum(d)])
    tg = {}
    if ci is None:
        for j in range(1, n - 1):
            tg[j] = s[-1] * j / (n - 1)
    else:
        for j in range(1, ci):
            tg[j] = s[ci] * j / ci
        for j in range(ci + 1, n - 1):
            tg[j] = s[ci] + (s[-1] - s[ci]) * (j - ci) / (n - 1 - ci)
    out = []
    for j, t in tg.items():
        k = int(np.searchsorted(s, t, side="right")) - 1
        k = min(max(k, 0), n - 2)
        w = (t - s[k]) / d[k] if d[k] > 0.0 else 0.0
        out.append((j, k, float(min(max(w, 0.0), 1.0))))
    return out


# ----------------------------------------------------------------------------- the action of section 6 (a)

def action_on(segE, segM, E0, kh, n, factor=2.0):
    """S of the piecewise-linear path at subdivision n. segE, segM: (segments, nf + 1) arrays of E and M_eff = 2T(dx/ds)
    at t = j / nf on each segment (s = k + t); n divides nf. kh: the index of the highest image. Returns a dict:
    S, the exit s_x (the first point after the highest image where E returns to E0, by linear interpolation of E
    between sub-points), the deepest dip below E0 before the highest image, and whether it passes 1e-8 |E0|."""
    nseg, nf1 = segE.shape
    st = (nf1 - 1) // n
    pts = []
    for k in range(nseg):
        for j in range(0, nf1, st):
            pts.append((k + j / (nf1 - 1), segE[k, j], segM[k, j], k, j))
    dip = 0.0
    dip_at = None
    for s, E, M, k, j in pts:
        if s < kh and E < E0 and E0 - E > dip:
            dip, dip_at = E0 - E, s
    start_not_min = dip > DIP_TOL * abs(E0)
    S = 0.0
    sx = None
    for k in range(nseg):
        idx = list(range(0, nf1, st))
        for a, b in zip(idx[:-1], idx[1:]):
            sa, sb = k + a / (nf1 - 1), k + b / (nf1 - 1)
            Ea, Eb = segE[k, a], segE[k, b]
            fa = math.sqrt(factor * segM[k, a] * max(Ea - E0, 0.0))
            fb = math.sqrt(factor * segM[k, b] * max(Eb - E0, 0.0))
            if sb > kh and Eb <= E0 and (sa >= kh or Ea > E0):
                if Ea > E0:
                    w = (Ea - E0) / (Ea - Eb)
                    S += 0.5 * fa * w * (sb - sa)
                    sx = sa + w * (sb - sa)
                else:
                    sx = sa
                break
            S += 0.5 * (fa + fb) * (sb - sa)
        if sx is not None:
            break
    return dict(S=S, s_exit=sx, dip=dip, dip_at=dip_at, start_not_at_minimum=bool(start_not_min))


def action_from_low(segE, segM, kh, n, factor=2.0):
    """START NOT AT MINIMUM (section 6 (a)): the action computed from the lowest point before the highest image."""
    nseg, nf1 = segE.shape
    st = (nf1 - 1) // n
    best = None
    for k in range(nseg):
        for j in range(0, nf1, st):
            s = k + j / (nf1 - 1)
            if s < kh and (best is None or segE[k, j] < best[0]):
                best = (segE[k, j], k, j)
    if best is None:
        return None
    E0, k0, j0 = best
    sub = segE.copy()
    for k in range(nseg):
        for j in range(nf1):
            if k < k0 or (k == k0 and j < j0):
                sub[k, j] = E0
    r = action_on(sub, segM, E0, kh, n, factor)
    r.update(from_s=k0 + j0 / (nf1 - 1), E_low=float(E0))
    return r


def arc_lengths(segM):
    """l at every sub-point (finest subdivision), by the trapezoid of sqrt(M_eff) in s."""
    nseg, nf1 = segM.shape
    ell = np.zeros((nseg, nf1))
    base = 0.0
    for k in range(nseg):
        r = np.sqrt(np.maximum(segM[k], 0.0))
        ds = 1.0 / (nf1 - 1)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * ds)])
        ell[k] = base + c
        base = ell[k, -1]
    return ell


def ell_at(ell, s):
    nseg, nf1 = ell.shape
    k = min(int(math.floor(s)), nseg - 1)
    u = (s - k) * (nf1 - 1)
    j = min(int(math.floor(u)), nf1 - 2)
    w = u - j
    return float(ell[k, j] + w * (ell[k, j + 1] - ell[k, j]))


def tau_between(segE, segM, E0, s_from, s_to):
    """Euclidean time int dl / sqrt(2 (E - E0)) from s_from to s_to (trapezoid on the sub-points between them; None
    where E <= E0 at one of them). Negative when s_to < s_from."""
    nseg, nf1 = segE.shape
    sgn = 1.0
    if s_to < s_from:
        s_from, s_to, sgn = s_to, s_from, -1.0
    pts = []
    for k in range(nseg):
        for j in range(nf1):
            s = k + j / (nf1 - 1)
            if s_from - 1e-12 <= s <= s_to + 1e-12 and not (j == nf1 - 1 and k < nseg - 1):
                pts.append((s, segE[k, j], segM[k, j] if j < nf1 - 1 else segM[k, j]))
    if len(pts) < 2:
        return 0.0
    tot = 0.0
    for (sa, Ea, Ma), (sb, Eb, Mb) in zip(pts[:-1], pts[1:]):
        if Ea <= E0 or Eb <= E0:
            return None
        ga = math.sqrt(max(Ma, 0.0)) / math.sqrt(2 * (Ea - E0))
        gb = math.sqrt(max(Mb, 0.0)) / math.sqrt(2 * (Eb - E0))
        tot += 0.5 * (ga + gb) * (sb - sa)
    return sgn * tot


def action_record(segE, segM, E_img, subdivs, ci=None, factor=2.0):
    """Section 6 (a) on one path: S at the two subdivisions (the finer reported), the quadrature difference, the
    exit, the dip, START NOT AT MINIMUM with the action from the lowest point, M_eff per segment, l per image."""
    E0 = float(E_img[0])
    kh = int(np.argmax(E_img))
    nf = segE.shape[1] - 1
    lo, hi = subdivs
    a_hi = action_on(segE, segM, E0, kh, hi, factor)
    a_lo = action_on(segE, segM, E0, kh, lo, factor)
    ell = arc_lengths(segM)
    out = dict(E0=E0, highest_image=kh, dE_highest=float(E_img[kh] - E0), subdivisions=[lo, hi], nf=nf,
               S=a_hi["S"], S_coarse=a_lo["S"], quad_diff_rel=abs(a_hi["S"] - a_lo["S"]) / max(abs(a_hi["S"]), 1e-300),
               s_exit=a_hi["s_exit"], dip=a_hi["dip"], dip_at=a_hi["dip_at"],
               start_not_at_minimum=a_hi["start_not_at_minimum"],
               ell_images=[float(ell[k, 0]) for k in range(len(E_img) - 1)] + [float(ell[-1, -1])],
               L=float(ell[-1, -1]),
               M_eff_segments=[dict(mean=float(np.mean(segM[k])), points=[float(v) for v in segM[k]]) for k in range(segM.shape[0])])
    out["quadrature_not_settled"] = bool(out["quad_diff_rel"] > QUAD_TOL)
    out["ell_exit"] = ell_at(ell, a_hi["s_exit"]) if a_hi["s_exit"] is not None else None
    if a_hi["start_not_at_minimum"]:
        out["S"] = None
        out["action_from_lowest_point"] = action_from_low(segE, segM, kh, hi, factor)
    if ci is not None:
        out["climbing_image"] = int(ci)
    return out, ell


# ----------------------------------------------------------------------------- the words of section 6 (f)

CLOSURE_WORDS = ("GAP CLOSURE, PRINT", "UNRESOLVED CLOSURE, PRINT")


def is_int(B):
    return isinstance(B, (int, np.integer)) and not isinstance(B, bool)


def first_k(reads, key):
    for k, r in enumerate(reads):
        if r is not None and key(r):
            return k
    return None


def signals(reads, signal="narrow"):
    sk = "slip_narrow" if signal == "narrow" else "slip_wide"
    k_u = first_k(reads, lambda r: r["closure"])
    k_q = first_k(reads, lambda r: r[sk] > 0)
    k_b = first_k(reads, lambda r: is_int(r["B"]) and r["B"] != 1)
    k_n = first_k(reads, lambda r: r["B"] != 1)
    k_last = None
    for k, r in enumerate(reads):
        if r is not None and r["closure"]:
            k_last = k
    k_rob = first_k(reads, lambda r: r.get("closure_robust", r["closure"]))
    return dict(k_u=k_u, k_q=k_q, k_b=k_b, k_n=k_n, k_last=k_last, k_u_robust=k_rob, signal=signal)


def b_change_pairs(reads, signal="narrow"):
    """Refinement (i) of section 6 (d) and test 5 of section 6 (f): B reads 1 on an image and 0 on the next image with
    a B read (images without an integer read skipped), with no slip signal and no top-gap closure on any image."""
    sk = "slip_narrow" if signal == "narrow" else "slip_wide"
    if any(r is None or r["closure"] or r[sk] > 0 for r in reads):
        return []
    seq = [(k, r["B"]) for k, r in enumerate(reads) if is_int(r["B"])]
    return [(p, q) for (p, bp), (q, bq) in zip(seq[:-1], seq[1:]) if bp == 1 and bq == 0]


def refine_segments(reads, signal="narrow"):
    """The segments that refinement (i) and (ii) of section 6 (d) replace: (i) every segment between the bracketing pair;
    (ii) where the top-gap closure interval (from the first to the last image with a closure) holds fewer than 5
    images, every segment from the last image before it to the first image after it."""
    n = len(reads)
    segs = set()
    trig = dict(i=[], ii=None)
    for p, q in b_change_pairs(reads, signal):
        trig["i"].append([p, q])
        segs.update(range(p, q))
    sg = signals(reads, signal)
    if sg["k_u"] is not None:
        cnt = sg["k_last"] - sg["k_u"] + 1
        trig["ii"] = dict(k_u=sg["k_u"], k_last=sg["k_last"], images=cnt, under=bool(cnt < INTERVAL_MIN))
        if cnt < INTERVAL_MIN:
            segs.update(range(max(sg["k_u"] - 1, 0), min(sg["k_last"] + 1, n - 1)))
    return sorted(segs), trig


def path_word(rec, signal="narrow", refine_mode="rounds", order="forward", gate="rho", rho_alt=None):
    """Section 6 (f) on method 1's final path, by the first test that holds (amendment 5: method 1 only; amendment 6
    section III row 5: test 5 on a row without refinement). rec: cut, end_word, reads (per image, in path order),
    sub-point exit s_exit and START NOT AT MINIMUM from the action, h. The other arguments are the failing inputs of
    P5 and of history (3) (order "rule_reversed": the order rule of section 3 (f) taken the other way, the comparison
    of k_q and k_u in tests 7 and 10 reversed; gate "volume": the gate read on rho_alt, the radius of the sphere of equal
    volume)."""
    reads = list(rec["reads"])
    s_exit = rec.get("s_exit")
    rev = order == "rule_reversed"
    out = dict(signal=signal)
    if rec.get("cut") or rec.get("not_run"):
        out.update(word="CUT", test=1)
        return out
    if rec["end_word"] != "CONVERGED":
        out.update(word="NOT CONVERGED, PRINT", test=2)
        out.update(signals(reads, signal))
        return out
    if rec.get("action_missing"):
        out.update(word="no label", test=11, note="the action's sub-points are missing (not read, worker lost): tests 4 and 8 cannot be read")
        return out
    if rec.get("start_not_at_minimum"):
        out.update(word="START NOT AT MINIMUM, PRINT", test=4)
        return out
    if any(r is None for r in reads):
        out.update(word="no label", test=11, note="a read of the final path is missing (not read, worker lost)")
        return out
    sg = signals(reads, signal)
    out.update(sg)
    pairs = b_change_pairs(reads, signal)
    if pairs:
        out["b_change_pairs"] = pairs
        if refine_mode == "none":
            out.update(word="B CHANGE BETWEEN IMAGES, NOT REFINED, PRINT", test=5)
        else:
            out.update(word="B CHANGE UNRESOLVED, PRINT", test=5)
        return out
    k_u, k_q = sg["k_u"], sg["k_q"]
    if k_u is not None and k_q is not None and k_u == k_q:
        out.update(word="ORDER NOT READ, PRINT", test=6)
        return out
    if k_q is not None and (k_u is None or (k_q > k_u if rev else k_q < k_u)):
        out.update(word="LATTICE SLIP, PRINT", test=7)
        return out
    if k_u is None:
        out.update(word="no label", test=11)
        return out
    if s_exit is not None and k_u > s_exit:
        out.update(word="CLOSURE AFTER EXIT, PRINT", test=8)
        return out
    h = rec["h"]
    rho = reads[k_u].get("rho_t") if gate == "rho" else (rho_alt[k_u] if rho_alt is not None else None)
    out["rho_t_at_k_u"] = rho
    if rho is None or rho < GATE_RHO * h:
        out.update(word="UNRESOLVED CLOSURE, PRINT", test=9)
        return out
    before = [r["B"] for r in reads[:k_u] if is_int(r["B"])]
    after = [r["B"] for r in reads[sg["k_last"] + 1:] if is_int(r["B"])]
    c_before = bool(before and before[-1] == 1)
    c_after = bool(after and after[0] == 0)
    kr = sg["k_u_robust"]
    c_rob = kr is not None and abs(kr - k_u) <= 1 and (k_q is None or (k_q < kr if rev else k_q > kr))
    out["test10"] = dict(B_1_before=c_before, B_0_after=c_after, robust_k_u=kr, robust_same=bool(c_rob))
    if c_before and c_after and c_rob:
        out.update(word="GAP CLOSURE, PRINT", test=10)
        return out
    out.update(word="no label", test=11)
    return out


def part_a(word, parts, k_u, ran=True, cut=False, E_indep=None):
    """OW64-2 part a (amendment 3 section IV with amendment 4 section I): read on reading (ii) at k_u. Test 4 compares
    the sum of the five changes with E(k_u) - E_0 from an independent total, the energy density of the readers
    (m5_64_energy.energy_density summed with h^3, read at images 0 and k_u: E_indep); without it the total of the
    energy code, which holds by construction."""
    if not ran or cut or word == "CUT":
        return dict(word="NOT SCORED, NOT RUN", test=1)
    out = dict()
    names = ("U2", "U4", "W12", "W23", "Wpin")
    if k_u is not None and parts and parts[0] and parts[k_u]:
        ch = {t: parts[k_u][t] - parts[0][t] for t in names}
        dE = parts[k_u]["E"] - parts[0]["E"]
        out.update(changes=ch, dE_k_u=dE, largest=max(names, key=lambda t: ch[t]))
        m = max(ch["U2"], ch["U4"])
        out["rho_ii"] = (ch["W12"] / m) if m > 0 else None
        out["larger_gradient_term"] = "U2" if ch["U2"] >= ch["U4"] else "U4"
        s = ch["U2"] + ch["U4"]
        out["reading_i"] = bool(ch["W12"] > s)
        out["rho_i"] = (ch["W12"] / s) if s != 0 else None
    if word not in CLOSURE_WORDS:
        out.update(word="NOT SCORED", test=2)
        return out
    if out["dE_k_u"] < PART_A_FLOOR:
        out.update(word="NOT SCORED, BARRIER BELOW FLOOR", test=3)
        return out
    tot = sum(out["changes"].values())
    if E_indep is not None:
        ref = E_indep[1] - E_indep[0]
        out["sum_check"] = dict(total="energy density of the readers", dE_independent=ref)
    else:
        ref = out["dE_k_u"]
        out["sum_check"] = dict(total="the energy code (holds by construction)", dE_independent=None)
    out["sum_residual"] = abs(tot - ref)
    if out["sum_residual"] > SUM_TOL * abs(ref):
        out.update(word="no label, SCRIPT FAULT", test=4)
        return out
    ch = out["changes"]
    if ch["W12"] > max(ch["U2"], ch["U4"]) and ch["W12"] > 0:
        out.update(word="MET", test=5)
    else:
        out.update(word="NOT MET", test=6)
    return out


def part_b(r1, r2):
    """OW64-2 part b on one pair of K (amendment 3 section IV, amendment 5 rows 27 to 29, amendment 6 row 17).
    r: None (no path row at that K) or dict(K, word, rho_t (lattice units), h, point). r1 the lower K."""
    if r1 is None and r2 is None:
        return dict(word="NOT SCORED, NOT RUN", test=1)
    if r1 is None or r2 is None:
        return dict(word="NOT SCORED, ONE K", test=2)
    if r1["word"] not in CLOSURE_WORDS or r2["word"] not in CLOSURE_WORDS:
        return dict(word="NOT SCORED", test=3)
    s1, s2 = r1["rho_t"] / r1["h"], r2["rho_t"] / r2["h"]
    out = dict(read_spacings=[s1, s2], predicted=(r1["K"] / r2["K"]) ** 0.25)
    if s1 < 1.0 or s2 < 1.0:
        out.update(word="LATTICE-LIMITED", test=4, note=UNTESTED_96)
        return out
    if r1.get("point") or r2.get("point"):
        out.update(word="NOT RESOLVED, POINT CORE", test=5, note=UNTESTED_96)
        return out
    lo1, hi1 = r1["rho_t"] - PART_B_LOW * r1["h"], r1["rho_t"] + PART_B_HIGH * r1["h"]
    lo2, hi2 = r2["rho_t"] - PART_B_LOW * r2["h"], r2["rho_t"] + PART_B_HIGH * r2["h"]
    band = (lo2 / hi1, hi2 / lo1)
    p = out["predicted"]
    hp, h1 = band[0] <= p <= band[1], band[0] <= 1.0 <= band[1]
    out["band"] = list(band)
    if hp and not h1:
        out.update(word="MET", test=6)
    elif not hp:
        out.update(word="NOT MET", test=7)
    else:
        out.update(word="NOT RESOLVED", test=8, note=UNTESTED_96)
    return out


# ----------------------------------------------------------------------------- one path: method 1, refinement, action

class RowCut(Exception):
    pass


class PowerExit(Exception):
    pass


class PathRun:
    """Method 1 on P images from a fixed image 0 to a fixed last image, then (on a row at 96 that CONVERGED) the
    refinement, then the action and the records. The same code runs the rows (ProcPool), the timing units, the toy of
    P1 and the checks (LocalPool). out: the row folder (None: nothing is written, no checkpoint)."""

    def __init__(self, pool, phys_spec, P, image0, image_last, out=None, refine=False, subdivs=(4, 8), log=None,
                 deadline=None, guard=None, read=True, ckpt_seconds=1200.0, timing_iters=None, factor=2.0,
                 dtmax=None, ckpt_every=None, stop_at=None, cap=None):
        self.pool, self.spec, self.P = pool, phys_spec, int(P)
        self.stop_at, self.cap = stop_at, cap
        self.toy = phys_spec[0] == "toy"
        ph = make_phys(phys_spec) if self.toy else None
        if self.toy:
            h3, nfree, N = ph.h3, ph.nfree, 1
        else:
            N = int(phys_spec[1])
            x, h = EN.grid(N)
            h3, nfree = h ** 3, 6 * (N - 2) ** 3
            self.h = h
        self.N = N
        self.eng = Engine(pool, h3, nfree, N)
        self.image0, self.image_last = image0, image_last
        self.out = Path(out) if out is not None else None
        self.refine_on = bool(refine)
        self.subdivs = tuple(subdivs)
        self.log = log or (lambda m: None)
        self.deadline = deadline
        self.guard = guard
        self.read_on = bool(read) and not self.toy
        self.ckpt_seconds = ckpt_seconds
        self.ckpt_every = ckpt_every
        self.timing_iters = timing_iters
        self.factor = factor
        self.dtmax_given = dtmax
        self.losses = 0
        self.lost_note = None
        self.ended_by_loss = False
        self._lc = None
        self.reads = {}
        self.fixed_read = False
        self.wall = {}
        self.power = None

    # ---- files
    def f(self, name):
        return self.out / name

    def hist(self, phase, it, res):
        if self.out is None:
            return
        with open(self.f("history.jsonl"), "a") as fh:
            for img in sorted(res):
                d = dict(phase=phase, iteration=int(it), image=int(img), wall=now())
                d.update(res[img])
                fh.write(json.dumps(RD.jsonable(d)) + "\n")

    def history_lines(self):
        """The parsed lines of history.jsonl; a torn line (a process killed while writing it) is dropped and logged."""
        hf = self.f("history.jsonl")
        if not hf.exists():
            return []
        out = []
        for ln in hf.read_text().splitlines():
            if not ln.strip():
                continue
            try:
                out.append((ln, json.loads(ln)))
            except json.JSONDecodeError:
                self.log(f"history.jsonl: a torn line dropped ({len(ln)} characters)")
        return out

    def truncate_history(self, keep):
        hf = self.f("history.jsonl")
        if hf.exists():
            kept = [ln for ln, d in self.history_lines() if keep(d)]
            hf.write_text("".join(ln + "\n" for ln in kept))

    # ---- set-up
    def setup(self):
        n = self.pool.n
        P = self.P
        for j in range(P):
            mov = 0 < j < P - 1
            self.eng.add_image(j, owner=((j - 1) % n) if mov else None, movable=mov)
        I = self.eng.I
        self.eng.run("fill", [(0, (I[0]["x"],) + tuple(self.image0)), (min(1, n - 1), (I[P - 1]["x"],) + tuple(self.image_last))])
        res = {k: (E, p) for k, E, p in self.eng.run("energy", self.eng.spread([(0, I[0]["x"]), (P - 1, I[P - 1]["x"])]))}
        for k in (0, P - 1):
            I[k]["E"], I[k]["parts"] = res[k][0], res[k][1]
        self.eng.counts["energy"] += 2

    def linear(self):
        I, P = self.eng.I, self.P
        self.eng.run("interp", [(I[j]["w"], (j, I[j]["x"], I[0]["x"], I[P - 1]["x"], j / (P - 1))) for j in range(1, P - 1)])
        self.eng.run("zero", [(I[j]["w"], I[j]["v"]) for j in range(1, P - 1)])

    def lam_max(self):
        if self.dtmax_given is not None:
            return dict(lam_max=1.0 / self.dtmax_given ** 2, finite=True, products=0, node_evals=0, wall_s=0.0, given=True)
        t = now()
        r = self.eng.run("power", [(self.eng.alive()[0], (0, self.eng.I[0]["x"]))])[0][1]
        r["wall_total_s"] = now() - t
        return r

    # ---- checkpoints of method 1
    def ck_save(self, s, it):
        if self.out is None:
            return
        cur = read_json(self.f("ckpt.json"))
        d = self.f(f"ckpt_{0 if (cur is None or cur['dir'] == 'ckpt_1') else 1}")
        d.mkdir(parents=True, exist_ok=True)
        I = self.eng.I
        pairs = []
        for j in s.mov:
            pairs.append((I[j]["w"], (I[j]["x"], str(d / f"x_{j}.npy"))))
            pairs.append((I[j]["w"], (I[j]["v"], str(d / f"v_{j}.npy"))))
        self.eng.run("save", pairs)
        write_json(self.f("ckpt.json"), dict(dir=d.name, iteration=int(it), string=s.state(), power=self.power,
                                             counts=self.eng.counts, E_fixed=[I[0]["E"], I[self.P - 1]["E"]],
                                             parts_fixed=[I[0]["parts"], I[self.P - 1]["parts"]], reads_fixed=self.fixed_read,
                                             saved=now()))
        self.last_ck = now()

    def ck_load(self):
        ck = read_json(self.f("ckpt.json"))
        d = self.f(ck["dir"])
        I = self.eng.I
        pairs = []
        for j in range(1, self.P - 1):
            pairs.append((I[j]["w"], (I[j]["x"], "npy", str(d / f"x_{j}.npy"))))
            pairs.append((I[j]["w"], (I[j]["v"], "npy", str(d / f"v_{j}.npy"))))
        self.eng.run("fill", pairs)
        s = Str.from_state(ck["string"])
        self.power = ck["power"]
        self.eng.counts.update(ck["counts"])
        self.fixed_read = ck["reads_fixed"]
        return s, int(ck["iteration"])

    def boundary(self, s, it):
        """At an iteration boundary of method 1: the wall cap (CUT, the state saved), the power warning (state saved,
        exit 75), the periodic checkpoint."""
        if self.deadline is not None and now() >= self.deadline:
            self.ck_save(s, it)
            raise RowCut(f"the wall cap passed at iteration {it} of method 1 (state saved)")
        if self.guard is not None:
            try:
                if self.guard.wrap_up():
                    self.ck_save(s, it)
                    raise PowerExit()
            except PowerExit:
                raise
            except Exception:  # noqa: BLE001
                pass
        due = (self.ckpt_every is not None and it > 0 and it % self.ckpt_every == 0) or \
              (self.out is not None and now() - getattr(self, "last_ck", 0.0) >= self.ckpt_seconds)
        if due and self.out is not None and it > 0:
            self.ck_save(s, it)

    # ---- method 1
    def on_read_m1(self, it, imgs):
        if not self.read_on:
            return
        if not self.fixed_read:
            imgs = [0] + list(imgs) + [self.P - 1]
        res = self.eng.read(imgs)
        if not self.fixed_read:
            self.reads[0], self.reads[self.P - 1] = res[0], res[self.P - 1]
            self.fixed_read = True
            if self.out is not None:
                write_json(self.f("fixed_reads.json"), {"0": res[0], str(self.P - 1): res[self.P - 1]})
        self.hist("m1", it, res)

    def method1(self):
        """Returns the string after method 1 (its end word set, or None after timing_iters iterations)."""
        resumed = self.out is not None and self.f("ckpt.json").exists()
        if resumed:
            s, it0 = self.ck_load()
            if self.read_on and self.fixed_read:
                fr = read_json(self.f("fixed_reads.json"))
                self.reads[0], self.reads[self.P - 1] = fr["0"], fr[str(self.P - 1)]
            self.truncate_history(lambda d: d["phase"] == "m1" and d["iteration"] < it0)
            self.log(f"resumes method 1 at iteration {it0}")
        else:
            self.linear()
            t = now()
            self.power = self.lam_max()
            self.wall["power_s"] = now() - t
            lm = self.power.get("lam_max")
            if not self.power.get("finite") or lm is None or not (lm > 0):
                s = Str(range(self.P), 1.0, True, "method 1")
                s.end, s.end_it = "ABNORMAL", 0
                self.power_failed = True
                return s, 0
            s = Str(range(self.P), 1.0 / math.sqrt(lm), True, "method 1")
            it0 = 0
            if self.out is not None:
                self.truncate_history(lambda d: False)
        self.last_ck = now()
        self.cur_string = s
        cap = self.cap or CAP_M1
        if self.timing_iters is not None:
            cap = min(cap, self.timing_iters)
        t = now()
        it = it0
        while it < cap:
            if self.timing_iters is None:
                self.boundary(s, it)
                if self.stop_at is not None and it == self.stop_at:
                    self.ck_save(s, it)
                    raise RowCut(f"stopped at iteration {it} (a check of the resume)")
            self.eng.iterate([s], it, read_now=(it % READ_EVERY == 0), on_read=self.on_read_m1)
            if s.end is not None:
                break
            it += 1
            if self.timing_iters is None and it % 100 == 0:
                self.log(f"it {it} rms {s.last.get('rms_max'):.3e} ci {s.ci} dt/dtmax {s.dt / s.dtmax:.3e}")
        self.wall["method1_s"] = now() - t
        self.iterations = it if s.end is None else s.end_it
        if s.end is None and self.timing_iters is None:
            s.end, s.end_it = "CAPPED", cap
            bad = self.eng.grad(s.mov)
            if bad:
                s.end = "ABNORMAL"
        return s, it0

    # ---- after method 1
    def robust(self, op, pairs):
        """An operation after method 1 (amendment 6 section V): a lost worker's jobs are redone once by the
        coordinator; at a second loss the row ends there: the results already in hand are returned, the missing ones
        are absent (marked "not read, worker lost" by the records), and every later operation returns nothing."""
        if self.ended_by_loss or not self.eng.alive():
            self.ended_by_loss = True
            return []
        try:
            return self.eng.run(op, pairs)
        except WorkerLost as e:
            self.losses += 1
            self.eng.dead.update(e.lost)
            done = [r for wl in e.partial for r in wl]
            if self.losses > 1:
                self.ended_by_loss = True
                self.lost_note = (self.lost_note or "") + f"; a second loss (worker(s) {e.lost} during {op}): the row ended there"
                return done
            self.lost_note = f"worker(s) {e.lost} lost during {op} after method 1, its jobs redone by the coordinator"
            redo = [j for w, j in pairs if w in e.lost]
            if self._lc is None:
                self._lc = self.pool.local_core(self.spec)
            else:
                for sid, b in getattr(self.pool, "blocks", {}).items():
                    if sid not in self._lc.st.a:
                        self._lc.st.a[sid] = np.ndarray((self.pool.size,), np.float64, buffer=b.buf)
            return done + getattr(self._lc, "op_" + op)(redo)

    def final_reads(self, imgs):
        if not self.read_on:
            return {i: None for i in imgs}
        own = []
        for i in imgs:
            w = self.eng.I[i]["w"]
            own.append((w if (w is not None and w not in self.eng.dead) else None, (i, self.eng.I[i]["x"])))
        pairs = [(w, j) for w, j in own if w is not None] + self.eng.spread([j for w, j in own if w is None])
        res = dict(self.robust("read", pairs))
        self.eng.counts["read"] += len(imgs)
        return res

    def save_images(self, imgs, folder):
        if self.out is None:
            return
        d = self.f(folder)
        d.mkdir(parents=True, exist_ok=True)
        I = self.eng.I
        pairs = [((I[i]["w"] if I[i]["w"] is not None and I[i]["w"] not in self.eng.dead else None), (I[i]["x"], str(d / f"x_{i}.npy")))
                 for i in imgs]
        pairs = [(w, j) for w, j in pairs if w is not None] + self.eng.spread([j for w, j in pairs if w is None])
        self.robust("save", pairs)

    def image_record(self, imgs):
        I = self.eng.I
        return {str(i): dict(E=I[i]["E"], parts=I[i]["parts"]) for i in imgs}

    # ---- refinement (section 6 (d))
    def refinement(self, path, reads):
        """At most two rounds. Returns the refined path, the reads of every image, and the record of the rounds."""
        rounds = []
        done = read_json(self.f("refine.json")) if self.out is not None else None
        if done:
            for rd in done["rounds"]:
                for seg in rd["kept"]:
                    for i in seg["images"]:
                        self.eng.add_image(i, movable=False)
                        self.eng.run("fill", self.eng.spread([(self.eng.I[i]["x"], "npy", str(self.f("final") / f"x_{i}.npy"))]))
                        self.eng.I[i]["E"], self.eng.I[i]["parts"] = seg["E"][str(i)], seg["parts"][str(i)]
                        reads[i] = seg["reads"][str(i)]
                path = list(done["path"])
                rounds = done["rounds"]
                self.log(f"refinement: {len(rounds)} round(s) loaded from refine.json")
        self.truncate_history(lambda d: d["phase"] == "m1" or int(d["phase"][1:]) <= len(rounds)) if self.out is not None else None
        for rnd in range(len(rounds) + 1, ROUNDS + 1):
            segs, trig = refine_segments([reads.get(i) for i in path], "narrow")
            if not segs:
                break
            alive = self.eng.alive()
            strs = []
            u = 0
            q = -(-(len(segs) * SUB_IMAGES) // len(alive))   # contiguous blocks: a worker holds images of at most two sub-strings
            for si, k in enumerate(segs):
                a, b = path[k], path[k + 1]
                new = [100000 * rnd + 100 * si + j for j in range(1, SUB_IMAGES + 1)]
                for i in new:
                    self.eng.add_image(i, owner=alive[min(u // q, len(alive) - 1)], movable=True)
                    u += 1
                I = self.eng.I
                self.eng.run("interp", [(I[i]["w"], (i, I[i]["x"], I[a]["x"], I[b]["x"], (j + 1) / (SUB_IMAGES + 1)))
                                        for j, i in enumerate(new)])
                self.eng.run("zero", [(I[i]["w"], I[i]["v"]) for i in new])
                strs.append(Str([a] + new + [b], self.dtmax, False, f"round {rnd} segment {k}", window=False))
            self.log(f"refinement round {rnd}: segments {segs} triggers {json.dumps(RD.jsonable(trig))}")
            lost_strings = []
            it = 0
            while it < SUB_CAP and any(s.end is None for s in strs):
                if self.deadline is not None and now() >= self.deadline:
                    for s in strs:
                        for i in s.mov:
                            self.eng.drop_image(i)
                    raise RowCut(f"the wall cap passed in refinement round {rnd} (the round discarded)")
                if self.guard is not None:
                    try:
                        if self.guard.wrap_up():
                            raise PowerExit()
                    except PowerExit:
                        raise
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    self.eng.iterate(strs, it, read_now=(it % READ_EVERY == 0),
                                     on_read=(lambda i_, im_: self.hist(f"r{rnd}", i_, self.eng.read(im_))) if self.read_on else None)
                except WorkerLost as e:
                    self.lost_in_round(strs, e, it, rnd, lost_strings)
                    if not self.eng.alive():
                        break
                    continue
                it += 1
            for s in strs:
                if s.end is None:
                    s.end, s.end_it = "CAPPED", SUB_CAP
            while True:
                kept = [s for s in strs if s.end == "CONVERGED"]
                kimgs = [i for s in kept for i in s.mov]
                try:
                    kreads = self.eng.read(kimgs) if kimgs else {}
                    if self.out is not None and kimgs:
                        d = self.f("final")
                        d.mkdir(parents=True, exist_ok=True)
                        self.eng.run("save", [(self.eng.I[i]["w"], (self.eng.I[i]["x"], str(d / f"x_{i}.npy"))) for i in kimgs])
                    break
                except WorkerLost as e:
                    self.lost_in_round(strs, e, SUB_CAP, rnd, lost_strings)
                    if not self.eng.alive():
                        for s in strs:
                            if s.end == "CONVERGED":
                                s.end = "WORKER LOST"
                        kreads = {}
                        break
            rec = dict(round=rnd, segments=segs, triggers=trig,
                       strings=[dict(label=s.label, end=s.end, iterations=s.end_it, ends=[s.imgs[0], s.imgs[-1]]) for s in strs],
                       kept=[])
            for s in strs:
                if s.end == "CONVERGED":
                    rec["kept"].append(dict(ends=[s.imgs[0], s.imgs[-1]], images=s.mov,
                                            E={str(i): self.eng.I[i]["E"] for i in s.mov},
                                            parts={str(i): self.eng.I[i]["parts"] for i in s.mov},
                                            reads={str(i): kreads.get(i) for i in s.mov}))
                    for i in s.mov:
                        self.eng.drop_image(i, keep_x=True)
                        reads[i] = kreads.get(i)
                else:
                    for i in s.mov:
                        self.eng.drop_image(i)
            newpath = []
            for k, i in enumerate(path):
                newpath.append(i)
                for s in kept:
                    if s.imgs[0] == i and k + 1 < len(path) and s.imgs[-1] == path[k + 1]:
                        newpath.extend(s.mov)
            path = newpath
            rounds.append(rec)
            if self.out is not None:
                write_json(self.f("refine.json"), dict(path=path, rounds=rounds))
        segs, trig = refine_segments([reads.get(i) for i in path], "narrow")
        return path, reads, dict(rounds=rounds, after=dict(segments=segs, triggers=trig))

    def lost_in_round(self, strs, e, it, rnd, lost_strings):
        """A worker lost during refinement (amendment 6 section III row 22 and section V): every sub-string of which
        it held images is discarded, whatever its state (a converged one included), and counts in its round."""
        self.eng.dead.update(e.lost)
        for s in strs:
            if s.end != "WORKER LOST" and any(self.eng.I[i]["w"] in e.lost for i in s.mov):
                s.end, s.end_it = "WORKER LOST", it
                lost_strings.append(s.label)
        self.log(f"worker(s) {e.lost} lost in round {rnd} during {e.op}: sub-strings discarded {lost_strings}")

    # ---- the action on the final path
    def action(self, path, nf):
        I = self.eng.I
        nseg = len(path) - 1
        jobs = []
        for k in range(nseg):
            for j in range(nf + 1):
                jobs.append(((k, j), I[path[k]]["x"], I[path[k + 1]]["x"], j / nf, 0 < j < nf))
        res = self.robust("point", self.eng.spread(jobs))
        segE = np.full((nseg, nf + 1), np.nan)
        segM = np.full((nseg, nf + 1), np.nan)
        parts = {}
        for (k, j), E, p, meff in res:
            segM[k, j] = meff
            if E is not None:
                segE[k, j] = E
                parts[(k, j)] = p
        for k in range(nseg):
            segE[k, 0] = I[path[k]]["E"]
            segE[k, nf] = I[path[k + 1]]["E"]
        self.eng.counts["point_E"] += sum(1 for r in res if r[1] is not None)
        self.eng.counts["point_M"] += len(res)
        return segE, segM

    def pins(self, path, reads):
        I = self.eng.I
        jobs = []
        for i in path:
            r = reads.get(i)
            node = None
            if r is not None and r.get("closure") and r.get("closure_point") is not None:
                node = [int(round((c + EN.HALF) / self.h)) for c in r["closure_point"]]
            jobs.append((i, I[i]["x"], node))
        res = dict(self.robust("pin", self.eng.spread(jobs)))
        return res

    def evals(self):
        c = self.eng.counts
        n3 = self.N ** 3
        prod = (self.power or {}).get("products", 0) or 0
        return float((c["grad"] + c["metric_segments"] + c["read"] + c["point_E"] + c["point_M"] + c["energy"] + 2 * prod) * n3)


    # ---- the whole path
    def full(self, row_mode="rounds"):
        """setup, method 1 (or its saved end), final reads, refinement, action, the prints; returns the record."""
        self.setup()
        P = self.P
        I = self.eng.I
        m1 = read_json(self.f("m1.json")) if self.out is not None else None
        if m1 is not None:
            for j in range(1, P - 1):
                self.eng.run("fill", [(I[j]["w"], (I[j]["x"], "npy", str(self.f("final") / f"x_{j}.npy")))])
            for j in range(P):
                I[j]["E"], I[j]["parts"] = m1["images"][str(j)]["E"], m1["images"][str(j)]["parts"]
            reads = {int(k): v for k, v in m1["reads"].items()}
            s = Str.from_state(m1["string"])
            self.power, self.iterations = m1["power"], m1["iterations"]
            self.eng.counts.update(m1["counts"])
            self.log("method 1 loaded from m1.json")
        else:
            try:
                s, _ = self.method1()
            except WorkerLost as e:
                return self.lost_in_method1(e)
            if getattr(self, "power_failed", False):
                return dict(end_word="ABNORMAL", reason="the power estimate on image 0 gave a non-finite value",
                            power=self.power, iterations=0)
            if s.end == "ABNORMAL":
                return self.abnormal_record(s)
            if self.timing_iters is not None:
                return dict(timing=True, iterations=self.iterations)
            self.save_images(list(range(P)), "final")
            reads = dict(self.reads)
            reads.update(self.final_reads(list(range(1, P - 1))))
            if not self.read_on:
                reads = {j: None for j in range(P)}
            if self.out is not None:
                write_json(self.f("m1.json"), dict(string=s.state(), power=self.power, iterations=self.iterations,
                                                   counts=self.eng.counts, images=self.image_record(range(P)),
                                                   reads={str(k): v for k, v in reads.items()}, wall=self.wall))
        self.dtmax = s.dtmax
        self.m1_string = s
        path = list(range(P))
        rinfo = None
        cut_note = None
        if self.refine_on and s.end == "CONVERGED" and self.read_on and not self.ended_by_loss:
            try:
                path, reads, rinfo = self.refinement(path, reads)
            except RowCut as e:
                cut_note = str(e)
                rf = read_json(self.f("refine.json")) if self.out is not None else None
                if rf:
                    path = rf["path"]
                rinfo = dict(rounds=(rf or {}).get("rounds", []), cut=cut_note)
        elif not self.refine_on and self.read_on:
            segs, trig = refine_segments([reads.get(i) for i in path], "narrow")
            rinfo = dict(rounds=[], not_refined=True, after=dict(segments=segs, triggers=trig))
        nf = self.subdivs[1]
        segE, segM = self.action(path, nf)
        pins = self.pins(path, reads) if self.read_on else {}
        ci_pos = path.index(s.imgs[s.ci]) if s.ci is not None else None
        rec = assemble(path, [I[i]["E"] for i in path], [I[i]["parts"] for i in path], [reads.get(i) for i in path],
                       segE, segM, self.subdivs, s.end, ci_pos, self.h if not self.toy else 1.0, self.factor,
                       refine_mode=("rounds" if self.refine_on else "none"), rinfo=rinfo, pins=[pins.get(i) for i in path],
                       cut_note=cut_note)
        rec.update(iterations=self.iterations, power=self.power, dtmax=self.dtmax, losses=self.losses, lost_note=self.lost_note,
                   counts=dict(self.eng.counts), wall=self.wall, string=s.state(), ended_by_worker_loss=self.ended_by_loss)
        return rec

    def lost_in_method1(self, e):
        """A worker ended without its result during method 1: the row ends ABNORMAL, no relaunch; the last complete
        iteration is saved when the lost operation had not yet changed the positions or the velocities."""
        self.eng.dead.update(e.lost)
        intact = e.op in ("grad", "read", "force")
        note = f"worker(s) {e.lost} ended without a result during '{e.op}' of method 1"
        saved = None
        if intact and self.out is not None and self.eng.alive():
            try:
                I = self.eng.I
                d = self.f("last_complete")
                d.mkdir(parents=True, exist_ok=True)
                jobs = []
                for j in range(1, self.P - 1):
                    jobs.append((I[j]["x"], str(d / f"x_{j}.npy")))
                    jobs.append((I[j]["v"], str(d / f"v_{j}.npy")))
                self.eng.run("save", self.eng.spread(jobs))
                saved = "last_complete/"
            except Exception as ex:  # noqa: BLE001
                saved = f"not saved: {ex}"
        if saved is None:
            saved = "the last complete iteration was not recoverable; the last checkpoint (ckpt.json) is the saved state"
        out = dict(end_word="ABNORMAL", reason=note, saved_state=saved, iterations=getattr(self, "iterations", None),
                   last_reads=self.last_reads_record())
        # dE and S of the last complete iteration (NOT CONVERGED prints them): its positions are intact
        s = getattr(self, "cur_string", None)
        if intact and s is not None:
            try:
                P = self.P
                I = self.eng.I
                pairs = [(w, j) for w, j in self.eng.spread([(k, I[k]["x"]) for k in range(1, P - 1)])]
                try:
                    res = self.eng.run("energy", pairs)
                except WorkerLost as e2:
                    self.eng.dead.update(e2.lost)
                    if self._lc is None:
                        self._lc = self.pool.local_core(self.spec)
                    res = [r for wl in e2.partial for r in wl] + self._lc.op_energy([j for w, j in pairs if w in e2.lost])
                for k, E, p in res:
                    I[k]["E"], I[k]["parts"] = E, p
                E = [I[k]["E"] for k in range(P)]
                ci = s.ci
                out["dE"] = (E[ci] - E[0]) if ci is not None else (max(E) - E[0])
                out["dE_at"] = "the climbing image" if ci is not None else "the highest image (no climbing image yet)"
                segE, segM = self.action(list(range(P)), self.subdivs[1])
                if np.isfinite(segE).all() and np.isfinite(segM).all():
                    act, _ = action_record(segE, segM, np.array(E), self.subdivs, ci, self.factor)
                    out["S"] = act["S"]
                    out["action"] = act
                else:
                    out["S"] = "not read, worker lost"
                out["dE_S_from"] = "the last complete iteration (its positions intact)"
            except Exception as ex:  # noqa: BLE001
                out["dE"] = out["S"] = "not read, worker lost"
                out["dE_S_error"] = str(ex)
        else:
            out["dE"] = out["S"] = "not read, worker lost"
        return out

    def last_reads_record(self):
        if self.out is None or not self.f("history.jsonl").exists():
            return None
        lines = [d for _, d in self.history_lines() if d["phase"] == "m1"]
        if not lines:
            return None
        last = max(d["iteration"] for d in lines)
        rd = {d["image"]: d for d in lines if d["iteration"] == last}
        rd.update({k: v for k, v in self.reads.items() if k not in rd})
        reads = [rd.get(j) for j in range(self.P)]
        if any(r is None for r in reads):
            return dict(iteration=last, note="incomplete")
        sg = signals(reads, "narrow")
        return dict(iteration=last, k_q=sg["k_q"], k_u=sg["k_u"], B=[r["B"] for r in reads], signals=sg)

    def abnormal_record(self, s):
        E = [self.eng.I[i]["E"] for i in s.imgs]
        dE = (max(E) - E[0]) if all(v is not None and math.isfinite(v) for v in E) else None
        return dict(end_word="ABNORMAL", reason="a non-finite value in method 1", iterations=s.end_it,
                    dE_last_finite=(s.dE[-1] if s.dE else None), dE=dE, string=s.state(),
                    last_reads=self.last_reads_record(), power=self.power)


def _sub(a, b):
    return None if (a is None or b is None) else a - b


def missing_action(E_img, ci=None):
    """The action record where a sub-point is missing (a second worker loss after method 1)."""
    E_img = np.asarray(E_img, float)
    kh = int(np.argmax(E_img))
    n = len(E_img)
    return dict(E0=float(E_img[0]), highest_image=kh, dE_highest=float(E_img[kh] - E_img[0]), S=None, S_coarse=None,
                quad_diff_rel=None, quadrature_not_settled=None, s_exit=None, dip=None, dip_at=None,
                start_not_at_minimum=None, ell_images=[None] * n, L=None, ell_exit=None, M_eff_segments=None,
                climbing_image=ci, note="not read, worker lost")


def assemble(path, E_img, parts, reads, segE, segM, subdivs, end_word, ci_pos, h, factor=2.0, refine_mode="rounds",
             rinfo=None, pins=None, cut_note=None):
    """The records of section 6 (e) (with A3 and OW64-2 part a), the words narrow and wide, on one final path. A
    missing read or sub-point (a second worker loss) is marked "not read, worker lost"; everything else is kept."""
    n = len(path)
    E_img = [float(v) for v in E_img]
    act_ok = bool(np.isfinite(segE).all() and np.isfinite(segM).all())
    if act_ok:
        act, ell = action_record(segE, segM, np.array(E_img), subdivs, ci_pos, factor)
    else:
        act = missing_action(E_img, ci_pos)
    rec = dict(images=n, path=path, end_word=end_word, action=act, h=h)
    rec["E"] = E_img
    rec["ell"] = act["ell_images"]
    # dE at the climbing image (section 6 (b), (e)); the highest image of the final path beside it
    kh = act["highest_image"]
    rec["dE_highest"] = dict(value=E_img[kh] - E_img[0], image=kh)
    if ci_pos is not None:
        rec["dE"] = E_img[ci_pos] - E_img[0]
        rec["dE_at"] = dict(image=ci_pos, of="the climbing image")
        if kh != ci_pos:
            rec["dE_note"] = (f"the highest image of the final path ({kh}) is not the climbing image ({ci_pos}); "
                              "dE is read at the climbing image, the highest beside it")
    else:
        rec["dE"] = rec["dE_highest"]["value"]
        rec["dE_at"] = dict(image=kh, of="the highest image (no climbing image)")
    rec["climbing_image"] = ci_pos
    if reads is None:
        reads = [None] * n
    rec["reads_complete"] = all(r is not None for r in reads)
    if not rec["reads_complete"]:
        rec["missing_reads"] = [k for k in range(n) if reads[k] is None]
        rec["missing_reads_note"] = "not read, worker lost"
    base = dict(end_word=end_word, reads=reads, s_exit=act["s_exit"], start_not_at_minimum=act["start_not_at_minimum"],
                h=h, cut=bool(cut_note), action_missing=not act_ok)
    if all(r is None for r in reads):
        return rec
    ellv = act["ell_images"]
    rec["per_image"] = []
    for k in range(n):
        r = reads[k] or {}
        tx = r.get("texture", {})
        rec["per_image"].append(dict(k=k, img=path[k], ell=ellv[k], E=E_img[k], parts=parts[k],
                                     B=r.get("B", "not read, worker lost" if reads[k] is None else None),
                                     hopf=r.get("hopf"), h_min=tx.get("h_min"), g23_min=tx.get("g23_min"),
                                     closure=r.get("closure"), slip_narrow=r.get("slip_narrow"), slip_wide=r.get("slip_wide"),
                                     pin=(pins[k] if (pins and pins[k] is not None) else "not read, worker lost" if pins else None)))
    words = {}
    for sig in ("narrow", "wide"):
        words[sig] = path_word(base, sig, refine_mode)
        for p, q in words[sig].get("b_change_pairs", []):
            words[sig].setdefault("b_change_prints", []).append(
                dict(images=[p, q], ell=[ellv[p], ellv[q]],
                     h_min=[(reads[p].get("texture") or {}).get("h_min"), (reads[q].get("texture") or {}).get("h_min")]))
    rec["word"] = words["narrow"]["word"] if not cut_note else "CUT"
    rec["word_detail"] = words["narrow"]
    rec["word_wide"] = words["wide"]["word"] if not cut_note else "CUT"
    rec["word_wide_detail"] = words["wide"]
    if cut_note:
        rec["cut"] = cut_note
        rec["cut_records_note"] = "cut in refinement: the records are those of method 1's converged path with the complete rounds"
    sg = signals(reads, "narrow")
    rec["signals_narrow"], rec["signals_wide"] = sg, signals(reads, "wide")
    k_u, k_q = sg["k_u"], sg["k_q"]
    sx = act["s_exit"]
    if k_u is not None:
        r = reads[k_u]
        c0 = ((reads[0] or {}).get("texture") or {}).get("centroid")
        cp = r.get("closure_point")
        cs = r.get("closed_set") or {}
        shp = r.get("closed_set_shape") or {}
        pair = shp.get("largest_pair")
        tau = tau_between(segE, segM, E_img[0], ci_pos, k_u) if (ci_pos is not None and act_ok) else None
        rec["k_u_record"] = dict(k_u=k_u, ell=ellv[k_u], tau_from_climbing_image=tau, closure_point=cp,
                                 distance_from_centroid_0=(float(np.linalg.norm(np.array(cp) - np.array(c0))) if (cp and c0) else None),
                                 shape=(None if pair is None else ("point" if pair <= 2 * h else "line")),
                                 shape_rule="a point: the largest distance between two members of the closed set at most 2 h",
                                 closed_set=cs, extent=cs.get("extent"), largest_pair=pair,
                                 rho_t=r.get("rho_t"), rho_t_spacings=r.get("rho_t_spacings"), loop_radius=r.get("loop_radius"),
                                 line_length=r.get("line_length"), h_min=(r.get("texture") or {}).get("h_min"))
        if k_u > 0:
            d_ell = _sub(ellv[k_u], ellv[k_u - 1])
            rec["k_u_record"]["ell_from_previous_over_L"] = (d_ell / act["L"]) if (d_ell is not None and act["L"]) else None
            rec["k_u_record"]["h_min_previous"] = ((reads[k_u - 1] or {}).get("texture") or {}).get("h_min")
        kl = sg["k_last"]
        cnt = kl - k_u + 1
        sheet = dict(k_u=k_u, k_last=kl, images=cnt, images_with_closure=[k for k in range(n) if reads[k] and reads[k]["closure"]])
        if not act_ok:
            sheet.update(duration="not read, worker lost", area="not read, worker lost")
        elif sx is not None and k_u > sx:
            sheet.update(word="CLOSURE AFTER EXIT", ell_beyond_exit=ellv[k_u] - act["ell_exit"], duration=None, area=None)
        else:
            ks = [k for k in range(k_u, kl + 1) if sx is None or k < sx]
            D = A = 0.0
            for a, b in zip(ks[:-1], ks[1:]):
                va = math.sqrt(2 * (E_img[a] - E_img[0])) if E_img[a] > E_img[0] else None
                vb = math.sqrt(2 * (E_img[b] - E_img[0])) if E_img[b] > E_img[0] else None
                if va is None or vb is None or reads[a] is None or reads[b] is None:
                    D = A = None
                    break
                dl = ellv[b] - ellv[a]
                La, Lb = reads[a].get("line_length") or 0.0, reads[b].get("line_length") or 0.0
                D += 0.5 * (1 / va + 1 / vb) * dl
                A += 0.5 * (La / va + Lb / vb) * dl
            sheet.update(duration=D, area=A)
            if sx is not None and kl > sx:
                sheet.update(partial=True, ell_after_exit=ellv[kl] - act["ell_exit"])
        if cnt < INTERVAL_MIN:
            if refine_mode == "none":
                sheet["under_sampled"] = f"UNDER-SAMPLED, NOT REFINED ({cnt} images)"
            elif rinfo is not None and (rinfo.get("after", {}).get("triggers", {}).get("ii") or {}).get("under") \
                    and len(rinfo.get("rounds", [])) >= ROUNDS:
                sheet["under_sampled"] = f"UNDER-SAMPLED ({cnt} images)"
        rec["sheet"] = sheet
        ks = [k for k in range(k_u, kl + 1) if (sx is None or k < sx) and reads[k] and reads[k]["closure"]]
        if ks:
            kmin = min(ks, key=lambda k: (reads[k].get("texture") or {}).get("h_min", 1e9))
            rec["part_b_read"] = dict(rho_t=r.get("rho_t"), rho_t_spacings=r.get("rho_t_spacings"),
                                      point=rec["k_u_record"]["shape"] == "point", least_h_image=kmin,
                                      rho_t_least_h=reads[kmin].get("rho_t"), rho_t_least_h_spacings=reads[kmin].get("rho_t_spacings"),
                                      lattice_limited_below_one=bool((r.get("rho_t_spacings") or 0.0) < 1.0))
    if k_q is not None:
        rec["k_q_record"] = dict(k_q=k_q, ell=ellv[k_q], slip_narrow=reads[k_q]["slip_narrow"],
                                 slip_wide=reads[k_q]["slip_wide"], k_q_wide=rec["signals_wide"]["k_q"])
    names = ("U2", "U4", "W12", "W23", "Wpin")
    rec["budget"] = dict(highest_image=kh, at_highest={t: parts[kh][t] - parts[0][t] for t in names})
    if k_u is not None:
        rec["budget"]["at_k_u"] = {t: parts[k_u][t] - parts[0][t] for t in names}
    e_ind = None
    if k_u is not None and reads[0] is not None and (reads[0].get("texture") or {}).get("E") is not None \
            and (reads[k_u].get("texture") or {}).get("E") is not None:
        e_ind = (reads[0]["texture"]["E"], reads[k_u]["texture"]["E"])
    rec["ow64_2_part_a"] = part_a(rec["word"], parts, k_u, ran=True, cut=bool(cut_note), E_indep=e_ind)
    # A3: the pin prints (dE of A3 is max_k E(k) - E_0 over the images of the final path, as A3 defines it)
    if pins and pins[0] is not None:
        dEh = rec["dE_highest"]["value"]
        a3 = dict(E_pin_0=pins[0]["E_pin"], dE_A3=dEh, dE_A3_rule="max over the images of the final path, minus E_0 (A3)")
        if k_u is not None and pins[k_u] is not None:
            pk = pins[k_u]
            a3.update(E_pin_k_u=pk["E_pin"], trace_sector_k_u=pk["trace_sector"],
                      closure_point_eigenvalues=pk.get("closure_point_eigenvalues"), closure_point_trace=pk.get("closure_point_trace"),
                      max_dt_top_closed=pk.get("max_dt_top_closed"), max_dt_half_gap_cube=pk.get("max_dt_half_gap_cube"))
            if dEh > 0:
                a3.update(rho_tot=pk["E_pin"] / dEh, rho_chg=(pk["E_pin"] - pins[0]["E_pin"]) / dEh,
                          rho_tot_ref=pk["E_ref"] / dEh, rho_chg_ref=(pk["E_ref"] - pins[0]["E_ref"]) / dEh)
        elif k_u is not None:
            a3["k_u"] = "not read, worker lost"
        a3["references"] = dict(fixed_trace=dict(eigenvalues=[0.6, 0.6, 0.2], max_dt=0.0), held=dict(eigenvalues=[0.4, 0.4, 0.0], max_dt=0.6))
        rec["a3"] = a3
    rec["refinement"] = rinfo
    return rec


# ----------------------------------------------------------------------------- the stored ends

def stored_end_file(src):
    kind, name = src
    if kind == "s2":
        return S2_ROWS / name / "cont" / "end.npz", S2_ROWS / f"{name}.end.json"
    return S_ROWS / name / "cont" / "end.npz", S_ROWS / f"{name}.end.json"


def check_stored_end(src, K, N):
    """The energy of a stored end at its own K through m5_64_energy.Soft.evaluate against the E of its end file, to the
    printed digits (three decimals in the findings of stages S and S2)."""
    fz, fe = stored_end_file(src)
    z = np.asarray(np.load(fz, allow_pickle=False)["z"], float).reshape(-1)
    E = float(EN.Soft(N, K).evaluate(z, False)["E"])
    Ef = float(json.loads(fe.read_text())["E"])
    return dict(source=f"{src[0]}:{src[1]}", K=K, N=N, E_code=E, E_end_file=Ef, abs_diff=abs(E - Ef),
                equal_to_printed_digits=f"{E:.3f}" == f"{Ef:.3f}")


def check_all_stored_ends():
    out = {}
    for rid in ("PATH300-96", "PATH500-96", "PATH1000-96", "PATH300-144-12"):
        sp = ROWS[rid]
        out[rid] = check_stored_end(sp["image0"], sp["K"], sp["N"])
        print("stored end", rid, json.dumps(out[rid]), flush=True)
    out["met"] = all(v["equal_to_printed_digits"] for v in out.values())
    return out


# ----------------------------------------------------------------------------- the guards a row reads when it starts

def control_met(cid):
    r = read_json(CONTROLS / cid / "result.json")
    return None if r is None else bool(r.get("met"))


def row_guards(rid):
    """The plan's rules on failed controls (amendment 5 section II, amendment 6 section III row 22 and section V), read
    when the row starts. A control without a result file counts as not met (the stricter reading)."""
    spec = ROWS[rid]
    g = dict(controls={c: control_met(c) for c in CONTROL_IDS}, notes=[])
    c = g["controls"]
    if not c["P1a"] or not c["P2"]:
        g["not_run"] = "CUT, not run: P1 (a) or P2 not met (amendment 5 section II)"
    if rid == "PATH300-144-12":
        if not c["P1a12"]:
            g["not_run"] = "CUT, not run: P1 (a12) not met"
        tb = read_json(TIMING / "b.json")
        if tb is None or tb.get("failed"):
            g["not_run"] = "CUT, timing unit failed"
        h3 = read_json(CONTROLS / spec["h3_control"] / "result.json")
        if not (h3 and h3.get("met") is True):
            g["notes"].append("step from products not controlled")
    else:
        he = read_json(ROWS_OUT / spec["he"] / "end.json")
        h3 = (he or {}).get("H3") or {}
        if h3.get("met") is not True:
            g["notes"].append("step from products not controlled")
    g["withhold_words"] = not (c["P5"] and c["A2-H3"])
    g["withhold_pin"] = not c["C9"]
    return g


def apply_guards(rec, g):
    if g["withhold_words"]:
        rec["word_by_rule"], rec["word_wide_by_rule"] = rec.get("word"), rec.get("word_wide")
        rec["word"] = rec["word_wide"] = "no label"
        rec["withheld"] = ("P5 or history (3) of A2 not met: the words of section 6 (f) are withheld, the records printed "
                           f"(P5 {g['controls'].get('P5')}, A2-H3 {g['controls'].get('A2-H3')})")
        if "ow64_2_part_a" in rec:
            rec["ow64_2_part_a"] = part_a("no label", None, None)
    if g["withhold_pin"]:
        W = "withheld: C9 not met"
        if "a3" in rec:
            rec["a3"] = dict(withheld=W)
        for pi in rec.get("per_image", []):
            pi["pin"] = W
    rec["guards"] = g
    return rec


# ----------------------------------------------------------------------------- one process per row

def pid_command(pid):
    import subprocess
    try:
        r = subprocess.run(["ps", "-p", str(int(pid)), "-o", "command="], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:  # noqa: BLE001
        return ""


def pid_alive(pid, marker):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return marker in pid_command(pid)


class RowBusy(Exception):
    pass


def take_lock(path, marker="m5_64_path.py"):
    """A lock file holding this process's pid. A lock held by a live process with the marker in its command raises
    RowBusy; a stale one is taken over."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as fh:
                fh.write(json.dumps(dict(pid=os.getpid(), taken=now())))
            return path
        except FileExistsError:
            try:
                d = json.loads(path.read_text())
            except Exception:  # noqa: BLE001
                d = {}
            if pid_alive(d.get("pid"), marker):
                raise RowBusy(f"{path.parent.name} is running in process {d.get('pid')}")
            path.unlink(missing_ok=True)
    raise RowBusy(f"the lock {path} could not be taken")


def release_lock(path):
    try:
        d = json.loads(Path(path).read_text())
        if d.get("pid") == os.getpid():
            Path(path).unlink()
    except Exception:  # noqa: BLE001
        pass


def wait_old_workers(out, log, limit=900.0):
    """A relaunched coordinator waits until the workers of the earlier one are gone (they end by themselves)."""
    wf = Path(out) / "workers.json"
    d = read_json(wf)
    if not d:
        return
    t = now()
    while now() - t < limit:
        alive = [p for p in d.get("pids", []) if pid_alive(p, "multiprocessing")]
        if not alive:
            return
        log(f"waiting for the earlier workers {alive} to end")
        time.sleep(5.0)
    log("DEVIATION: earlier workers still alive after the wait")


# ----------------------------------------------------------------------------- a path row

def end_file(out, d):
    write_json(Path(out) / "end.json", d)


def do_row(rid, out, pool_kind="proc", workers=None, deadline=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        lk = take_lock(out / "row.lock")
    except RowBusy as e:
        print(str(e))
        sys.exit(73)
    try:
        return _do_row(rid, out, pool_kind, workers, deadline)
    finally:
        release_lock(lk)


def _do_row(rid, out, pool_kind="proc", workers=None, deadline=None):
    spec = ROWS[rid]
    if (out / "end.json").exists():
        print("already ended:", read_json(out / "end.json").get("end"))
        return
    log = ST.make_logger(out / "log.txt")
    deadline = cap_epoch() if deadline is None else deadline
    base = dict(id=rid, K=spec["K"], N=spec["N"], images=spec["images"], evals=0.0)
    started = (out / "started.json").exists()
    if now() >= deadline and not started:
        end_file(out, dict(base, end="CUT", reason="not started before the wall cap", word="CUT", word_wide="CUT",
                           ow64_2_part_a=part_a("CUT", None, None, ran=False)))
        return
    g = row_guards(rid)
    if g.get("not_run"):
        end_file(out, dict(base, end="CUT", reason=g["not_run"], word="CUT", word_wide="CUT", guards=g,
                           ow64_2_part_a=part_a("CUT", None, None, ran=False)))
        log(f"END {g['not_run']}")
        return
    C = mem_ceiling()
    rr = row_reads(spec, C)
    r = min(rr.values())
    if r < 1:
        end_file(out, dict(base, end="CUT", reason="does not fit the memory ceiling", reads_at_once=rr, word="CUT",
                           word_wide="CUT", ow64_2_part_a=part_a("CUT", None, None, ran=False)))
        return
    if not started:
        write_json(out / "started.json", dict(started=now(), reads_at_once=rr))
    chk = check_stored_end(spec["image0"], spec["K"], spec["N"])
    log(f"starts {rid}; reads at once {rr}; stored end check {json.dumps(chk)}")
    if not chk["equal_to_printed_digits"]:
        end_file(out, dict(base, end="ABNORMAL", reason="the stored end does not reproduce its recorded energy", check=chk,
                           word="NOT CONVERGED, PRINT", word_wide="NOT CONVERGED, PRINT"))
        return
    guard = ST.power_guard(log)
    w = workers or spec["workers"]
    wait_old_workers(out, log)
    pool = ProcPool(("lattice", spec["N"], spec["K"]), w, r) if pool_kind == "proc" else LocalPool(("lattice", spec["N"], spec["K"]), w)
    if hasattr(pool, "pids"):
        write_json(out / "workers.json", dict(coordinator=os.getpid(), pids=pool.pids(), at=now()))
    fz, _ = stored_end_file(spec["image0"])
    pr = PathRun(pool, ("lattice", spec["N"], spec["K"]), spec["images"], ("npz", str(fz)), ("vacuum", None), out=out,
                 refine=spec["refine"], subdivs=spec["subdiv"], log=log, deadline=deadline, guard=guard)
    d = dict(base, stored_end_check=chk, reads_at_once=rr, workers=w)
    try:
        rec = pr.full()
        if "word" in rec:
            d.update(rec)
            d["end"] = rec["word"] if not rec.get("cut") else "CUT"
        else:
            d.update(rec)
            d["end"] = "NOT CONVERGED, PRINT"
            d["word"] = d["word_wide"] = "NOT CONVERGED, PRINT"
            d["ow64_2_part_a"] = part_a("NOT CONVERGED, PRINT", None, None)
        d["end_word_method1"] = rec.get("end_word")
        if spec["N"] == 144:
            pbr = d.get("part_b_read") or {}
            sp = pbr.get("rho_t_spacings")
            d["ow64_2_part_b"] = dict(word="NOT SCORED, ONE K", rho_t=pbr.get("rho_t"), rho_t_spacings=sp,
                                      print=("LATTICE-LIMITED" if (sp is not None and sp < 1.0) else None), note=UNTESTED_144)
        apply_guards(d, g)
        if g["withhold_words"] and d["end"] != "CUT":
            d["end"] = "no label"
    except RowCut as e:
        d.update(end="CUT", reason=str(e), word="CUT", word_wide="CUT", ow64_2_part_a=part_a("CUT", None, None),
                 end_word_method1="CUT", iterations=getattr(pr, "iterations", None))
    except PowerExit:
        log("power warning: state saved, exit 75 (no end file: the row resumes from its checkpoint)")
        pool.close()
        sys.exit(75)
    except WorkerLost as e:
        d.update(end="NOT CONVERGED, PRINT", end_word_method1="ABNORMAL", reason=f"a worker ended without a result before method 1: {e}",
                 word="NOT CONVERGED, PRINT", word_wide="NOT CONVERGED, PRINT", ow64_2_part_a=part_a("NOT CONVERGED, PRINT", None, None))
    except Exception:  # noqa: BLE001
        d.update(end="ABNORMAL", reason="script error", traceback=traceback.format_exc(), word="no label", word_wide="no label")
        log(traceback.format_exc())
    finally:
        try:
            d["evals"] = pr.evals()
            d["evals_note"] = ("node-evaluations of the path's work as counted by the row (the counts saved at each checkpoint "
                               "carried across a resume); work redone after a crash between two checkpoints is not counted twice")
        except Exception:  # noqa: BLE001
            pass
        pool.close()
    d["finished"] = now()
    end_file(out, d)
    log(f"END {d.get('end')} (wide {d.get('word_wide')}) method 1 {d.get('end_word_method1')}")


# ----------------------------------------------------------------------------- the subsample print (amendment 6 section III)

def do_subsample(out, deadline=None, pool_kind="local"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        lk = take_lock(out / "row.lock")
    except RowBusy as e:
        print(str(e))
        sys.exit(73)
    try:
        return _do_subsample(out, deadline)
    finally:
        release_lock(lk)


def _do_subsample(out, deadline=None):
    if (out / "end.json").exists():
        print("already ended")
        return
    deadline = cap_epoch() if deadline is None else deadline
    base = dict(id=SUBSAMPLE, indices=SUBSAMPLE_IDX, evals=0.0)
    src = ROWS_OUT / "PATH300-96"
    m1 = read_json(src / "m1.json")
    ef = read_json(src / "end.json")
    if now() >= deadline:
        end_file(out, dict(base, end="CUT", reason="not started before the wall cap"))
        return
    if m1 is None or ef is None:
        end_file(out, dict(base, end="NOT COMPUTED", reason="PATH300-96 holds no method 1 path"))
        return
    spec = ROWS["PATH300-96"]
    N, K = spec["N"], spec["K"]
    pool = LocalPool(("lattice", N, K), 1)
    eng = Engine(pool, EN.grid(N)[1] ** 3, 6 * (N - 2) ** 3, N)
    idx = SUBSAMPLE_IDX
    try:
        for j in idx:
            eng.add_image(j, owner=0, movable=False)
            eng.run("fill", [(0, (eng.I[j]["x"], "npy", str(src / "final" / f"x_{j}.npy")))])
            eng.I[j]["E"], eng.I[j]["parts"] = m1["images"][str(j)]["E"], m1["images"][str(j)]["parts"]
        pr = PathRun.__new__(PathRun)
        pr.eng, pr.pool, pr.spec, pr.losses, pr.ended_by_loss, pr._lc, pr.lost_note = eng, pool, ("lattice", N, K), 0, False, None, None
        segE, segM = PathRun.action(pr, idx, 16)
        act, _ = action_record(segE, segM, np.array([eng.I[j]["E"] for j in idx]), (8, 16), None)
        reads = [m1["reads"].get(str(j)) for j in idx]
        parts = [eng.I[j]["parts"] for j in idx]
        sg = signals(reads, "narrow")
        k_u = sg["k_u"]
        d = dict(base, end="DONE", source_end_word_method1=(m1.get("string") or {}).get("end"), action=act,
                 highest_image_note="the subsample need not hold the climbing image: its highest image is printed as such, not as a barrier",
                 images_with_closure=sum(1 for r in reads if r and r["closure"]), first_with_closure=(idx[k_u] if k_u is not None else None))
        if k_u is not None:
            pa = part_a("UNRESOLVED CLOSURE, PRINT", parts, k_u)
            d.update(changes=pa.get("changes"), rho_ii=pa.get("rho_ii"), rho_t=reads[k_u].get("rho_t"),
                     rho_t_spacings=reads[k_u].get("rho_t_spacings"), largest=pa.get("largest"))
        d["evals"] = float((eng.counts["point_E"] + eng.counts["point_M"]) * N ** 3)
        d["word"] = "no word (a print)"
    except Exception:  # noqa: BLE001
        d = dict(base, end="ABNORMAL", reason="script error", traceback=traceback.format_exc())
    finally:
        pool.close()
    end_file(out, d)


# ----------------------------------------------------------------------------- the timing units (amendment 5 and 6, section II)

def do_timing(unit, out_file):
    """The power estimate on image 0 in one process, then 20 iterations of method 1 from the initial path in the row's
    own parallel shape and count of reads at once, the two reads included. Wall times and counts only: no energy,
    force, eigenvalue estimate or read is printed or stored, and the state is discarded."""
    rid = TIMING_UNITS[unit]
    spec = ROWS[rid]
    C = mem_ceiling()
    r = row_reads(spec, C)["method1"]
    res = dict(unit=unit, row=rid, N=spec["N"], images=spec["images"], workers=spec["workers"], reads_at_once=r,
               products=0, wall_power_s=None, iterations=0, evals=0.0, wall_iter_s=None, failed=False, failure=None,
               started=now())
    if r < 1:
        res.update(failed=True, failure="the memory ceiling does not admit the start")
        write_json(out_file, res)
        return res
    pool = None
    try:
        pool = ProcPool(("lattice", spec["N"], spec["K"]), spec["workers"], r)
        fz, _ = stored_end_file(spec["image0"])
        pr = PathRun(pool, ("lattice", spec["N"], spec["K"]), spec["images"], ("npz", str(fz)), ("vacuum", None),
                     out=None, refine=False, timing_iters=20)
        pr.setup()
        s, _ = pr.method1()
        res["products"] = int((pr.power or {}).get("products", 0))
        res["wall_power_s"] = float((pr.power or {}).get("wall_s") or pr.wall.get("power_s") or 0.0)
        res["wall_power_total_s"] = pr.wall.get("power_s")
        if getattr(pr, "power_failed", False):
            res.update(failed=True, failure="a non-finite value in the power estimate")
        elif s.end == "ABNORMAL":
            res.update(failed=True, failure="a non-finite value in the 20 iterations", iterations=int(s.end_it or 0))
        else:
            res["iterations"] = int(pr.iterations)
            res["wall_iter_s"] = float(pr.wall["method1_s"])
            nm = spec["images"] - 2
            reads = pr.eng.counts["read"]
            res["reads_done"] = int(reads)
            res["evals"] = float((2 * nm * res["iterations"] + reads) * spec["N"] ** 3)
            res["evals_actual"] = float((pr.eng.counts["grad"] + pr.eng.counts["metric_segments"] + reads) * spec["N"] ** 3)
    except WorkerLost as e:
        res.update(failed=True, failure=f"a worker ended without a result ({e})")
    except Exception:  # noqa: BLE001
        res.update(failed=True, failure="script error: " + traceback.format_exc().splitlines()[-1])
    finally:
        if pool is not None:
            pool.close()
    res["finished"] = now()
    write_json(out_file, res)
    return res


# ----------------------------------------------------------------------------- the controls

def toy_saddle_and_action(ph):
    from scipy.integrate import quad
    rs, Vs, rmin, rx = ph.saddle()
    a4 = ph.a4
    Sx = quad(lambda r: math.sqrt(max(2 * (r * r - 2 * r ** 3 + a4 * r ** 4), 0.0)), 0, rx, epsabs=1e-13, epsrel=1e-13)[0]
    return rs, Vs, rmin, rx, Sx


TOY = (0.2, 0.8, 0.1)   # the toy of P1 (section 7): eps, a4, mu


def run_toy(n, subdivs, eps=None, a4=None, mu=None, zero_resets=False, hold_ci=True):
    """Method 1 on the toy at n images (section 6 (b) with rows 2 and 3 of amendment 6), and its action."""
    eps = TOY[0] if eps is None else eps
    a4 = TOY[1] if a4 is None else a4
    mu = TOY[2] if mu is None else mu
    spec = ("toy", eps, a4, mu)
    ph = ToyPhys(eps, a4, mu)
    rs, Vs, rmin, rx, Sx = toy_saddle_and_action(ph)
    pool = LocalPool(spec, 1)
    pr = PathRun(pool, spec, n, ("values", [0.0, 0.0]), ("values", [rmin, 0.0]), out=None, subdivs=subdivs)
    pr.eng.zero_resets = zero_resets
    pr.eng.hold_ci = hold_ci
    pr.setup()
    s, _ = pr.method1()
    path = list(range(n))
    E = np.array([pr.eng.I[i]["E"] for i in path])
    d = np.sqrt(np.maximum(np.array(pr.eng.seglens([(path[k], path[k + 1]) for k in range(n - 1)])), 0.0))
    segE, segM = pr.action(path, subdivs[1])
    out = dict(images=n, end=s.end, iterations=s.end_it, ci=s.ci)
    kmax = s.ci if s.ci is not None else int(np.argmax(E))
    pts = {i: pool.store.get(pr.eng.I[i]["x"]).copy() for i in path}
    out["dE"] = float(E[kmax] - E[0])
    out["dE_rel"] = float(out["dE"] / Vs - 1)
    out["highest_r"] = float(np.hypot(*pts[path[kmax]]))
    out["saddle_r"] = rs
    out["max_abs_y"] = float(max(abs(p[1]) for p in pts.values()))
    out["least_sep_over_mean"] = float(d.min() / d.mean())
    if s.ci is not None:
        out["sides"] = [float(d[: s.ci].mean()), float(d[s.ci:].mean())]
    kh = int(np.argmax(E))
    for k in subdivs:
        out[f"S{k}"] = action_on(segE, segM, E[0], kh, k, 2.0)["S"]
        out[f"S{k}_no_factor_2"] = action_on(segE, segM, E[0], kh, k, 1.0)["S"]
    out["Sx"], out["Vs"] = Sx, Vs
    return out


def run_toy_variant(n, subdivs, variant, **kw):
    if variant == "no climbing image":
        spec = ("toy",) + tuple(TOY)
        ph = ToyPhys(*TOY)
        rs, Vs, rmin, rx, Sx = toy_saddle_and_action(ph)
        pool = LocalPool(spec, 1)
        pr = PathRun(pool, spec, n, ("values", [0.0, 0.0]), ("values", [rmin, 0.0]), out=None, subdivs=subdivs)
        pr.setup()
        pr.linear()
        lm = pr.lam_max()["lam_max"]
        s = Str(range(n), 1.0 / math.sqrt(lm), False, "no climb", window=False)
        it = 0
        while it < CAP_M1 and s.end is None:
            pr.eng.iterate([s], it)
            if s.end is None:
                it += 1
        if s.end is None:
            s.end = "CAPPED"
            pr.eng.grad(s.mov)
        E = np.array([pr.eng.I[i]["E"] for i in range(n)])
        kmax = int(np.argmax(E))
        p = pool.store.get(pr.eng.I[kmax]["x"])
        return dict(variant=variant, end=s.end, dE_rel=float((E[kmax] - E[0]) / Vs - 1), highest_r=float(np.hypot(*p)))
    if variant == "standard reset":
        return dict(variant=variant, **run_toy(n, subdivs, zero_resets=True))
    if variant == "reset moves the climbing image":
        return dict(variant=variant, **run_toy(n, subdivs, hold_ci=False))
    raise ValueError(variant)


def control_P1a(images=(24, 32), subdivs=(4, 8), s_bar=1e-3, tag="P1a"):
    rows = []
    ok = True
    for n in images:
        r = run_toy(n, subdivs)
        Sk = r[f"S{subdivs[1]}"]
        good = dict(converged=r["end"] == "CONVERGED", dE=abs(r["dE_rel"]) <= 1e-6, separation=r["least_sep_over_mean"] >= 0.5,
                    S=abs(Sk / r["Sx"] - 1) <= s_bar)
        if tag == "P1a12":
            good["climbing_image_r"] = abs(r["highest_r"] - r["saddle_r"]) <= 1e-4
            r["S8_vs_S16_rel"] = abs(r["S8"] - r["S16"]) / r["S16"]
        r["good"] = good
        ok &= all(good.values())
        rows.append(r)
        print(tag, n, json.dumps(RD.jsonable(r)), flush=True)
    return dict(id=tag, met=bool(ok), rows=rows)


def control_P1(tag):
    if tag == "P1a":
        res = control_P1a((24, 32), (4, 8), 1e-3, "P1a")
        plan = dict(S_rel_24=-2.0e-4, S_rel_32=-8.8e-5, dE_rel=2e-16, sep_24=0.988, sep_32=0.985, fail_factor2=0.1124)
        fails = []
        for r in res["rows"]:
            Sf = r["S8_no_factor_2"]
            fails.append(dict(images=r["images"], S_no_factor_2=Sf, fails=abs(Sf / r["Sx"] - 1) > 1e-3))
        fold = run_toy_variant(32, (4, 8), "reset moves the climbing image")
        res.update(plan_time=plan, failing_input=dict(name="the factor 2 removed from the action", rows=fails),
                   print_fold_32=dict(end=fold["end"], least_sep_over_mean=fold["least_sep_over_mean"]))
        res["fail_input_fails"] = all(f["fails"] for f in fails)
        res["fail_input_as_plan_says"] = all(abs(f["S_no_factor_2"] - 0.1124) < 5e-4 for f in fails)
        return res
    res = control_P1a((12,), (8, 16), 2e-3, "P1a12")
    plan = dict(dE_rel=2e-16, ci_r=0.43361, sep=0.961, S16=0.158841, S8=0.158720, diff=7.6e-4)
    r = res["rows"][0]
    v_nc = run_toy_variant(12, (8, 16), "no climbing image")
    v_sr = run_toy_variant(12, (8, 16), "standard reset")
    v_mv = run_toy_variant(12, (8, 16), "reset moves the climbing image")
    f2 = r["S16_no_factor_2"]
    fl = [dict(name="no climbing image", end=v_nc["end"], dE_rel=v_nc["dE_rel"], highest_r=v_nc["highest_r"],
               fails=abs(v_nc["dE_rel"]) > 1e-6, as_plan=abs(v_nc["dE_rel"] + 2.1e-2) < 2e-3),
          dict(name="the standard reset at a power of zero", end=v_sr["end"], dE_rel=v_sr["dE_rel"],
               fails=v_sr["end"] != "CONVERGED" or abs(v_sr["dE_rel"]) > 1e-6, as_plan=v_sr["end"] == "CAPPED"),
          dict(name="the reset that moves the climbing image", end=v_mv["end"], least_sep_over_mean=v_mv["least_sep_over_mean"],
               fails=v_mv["least_sep_over_mean"] < 0.5 or v_mv["end"] != "CONVERGED", as_plan=v_mv["least_sep_over_mean"] < 0.1),
          dict(name="the factor 2 removed", S16=f2, fails=abs(f2 / r["Sx"] - 1) > 2e-3, as_plan=abs(f2 - 0.1123) < 5e-4)]
    res.update(plan_time=plan, failing_inputs=fl, fail_input_fails=all(f["fails"] for f in fl),
               fail_input_as_plan_says=all(f["as_plan"] for f in fl))
    return res


def twist_state(N=48):
    model = Q.Model(N, EN.HALF, delta=E47.DELTA, L1=EN.C2, kappa=EN.C4)
    m6 = model.seed6()
    I = model.evaluate(m6, 0.0, need_grad=False, need_I=True)["I"]
    return model, m6, I


def control_P2():
    """T on the twist of M5.47 K1 at c2 = 1, c4 = 4, N = 48: T = I Omega^2 / 2 with I of m5_42_eq42.kernel, through
    the metric of the path (2T at the midpoint of xa = M - R / 2, xb = M + R / 2 is 2T_M(R))."""
    N = 48
    model, m6, I = twist_state(N)
    om = 0.37
    R = om * E47.twist_rate(model, m6)
    xa = (m6 - 0.5 * R).reshape(-1)
    xb = (m6 + 0.5 * R).reshape(-1)
    ph = LatticePhys(N, 300.0)
    T = 0.5 * ph.seg_metric(xa, xb, 0.5, 0, N)
    ref = 0.5 * I * om * om
    rel = abs(T - ref) / ref
    sc = ph.m6(ph.scratch6())
    np.add(xa.reshape(ph.shape6), xb.reshape(ph.shape6), out=sc)
    sc *= 0.5
    Tf = 0.5 * ph.metric(sc.reshape(-1), xa, xb, 0, N, comm=False)
    relf = abs(Tf - ref) / ref
    res = dict(id="P2", met=bool(rel <= 1e-12), T=T, half_I_Omega2=ref, rel=rel, plan_time=dict(rel_bar=1e-12),
               failing_input=dict(name="the commutator part of T dropped", T=Tf, rel=relf), fail_input_fails=bool(relf > 1e-12),
               fail_input_as_plan_says=bool(relf > 1e-12))
    print("P2", json.dumps(RD.jsonable(res)), flush=True)
    return res


def control_P4(N=48):
    """The action of the linear path from the seed to the vacuum (N = 48, 6 images, K = 300) at subdivisions 4, 8,
    16; 4 against 8 within 1e-3 (a print of the rule of section 6 (a); the plan gives it no failing input)."""
    K, P = 300.0, 6
    pool = LocalPool(("lattice", N, K), 1)
    pr = PathRun(pool, ("lattice", N, K), P, ("values", EN.seed_m6(N).reshape(-1)), ("vacuum", None), out=None, read=False)
    pr.setup()
    pr.linear()
    for j in range(1, P - 1):
        E, p = pr.eng.run("energy", [(0, (j, pr.eng.I[j]["x"]))])[0][1:]
        pr.eng.I[j]["E"], pr.eng.I[j]["parts"] = E, p
    path = list(range(P))
    segE, segM = pr.action(path, 16)
    E = np.array([pr.eng.I[i]["E"] for i in path])
    kh = int(np.argmax(E))
    S = {k: action_on(segE, segM, E[0], kh, k)["S"] for k in (4, 8, 16)}
    rel48 = abs(S[4] - S[8]) / abs(S[8]) if S[8] else None
    res = dict(id="P4", met=bool(rel48 is not None and rel48 <= QUAD_TOL), S4=S[4], S8=S[8], S16=S[16], rel_4_8=rel48,
               rel_8_16=abs(S[8] - S[16]) / abs(S[16]) if S[16] else None, E_images=E.tolist(), highest_image=kh,
               failing_input="none: P4 is a print of the rule of section 6 (a) (amendment 5 section II)",
               fail_input_fails=None, fail_input_as_plan_says=None)
    print("P4", json.dumps(RD.jsonable(res)), flush=True)
    return res


def vacuum_M(N):
    return np.broadcast_to(np.diag(EN.LAM), (N, N, N, 3, 3)).copy()


def synth_rec(reads, E, end_word="CONVERGED", h=None, refine_mode="rounds"):
    """A synthetic path record (P5, history (3) of A2): the images' reads and energies; sub-points = images."""
    E = np.asarray(E, float)
    segE = np.stack([E[:-1], E[1:]], -1)
    segM = np.ones_like(segE)
    a = action_on(segE, segM, E[0], int(np.argmax(E)), 1)
    return dict(end_word=end_word, reads=reads, s_exit=a["s_exit"], start_not_at_minimum=a["start_not_at_minimum"], h=h,
                cut=False)


def bump(n, E0=10.0, top=6.0):
    """Energies rising from E0 to E0 + top and back above E0 on the interior, the last image at 0 (exit before it)."""
    E = [E0] + [E0 + 1.0 + top * math.sin(math.pi * k / (n - 1)) for k in range(1, n - 1)] + [0.0]
    return E


def tex_f0(X, Y, Z, f0):
    """The kit's seed with its profile scaled so that f(0) = f0 (the unwinding of the histories of C7)."""
    q = EN.tex_q(X, Y, Z, 1, 4.0)
    if f0 != np.pi:
        ff = np.arccos(np.clip(q[..., 0], -1, 1))
        sf = np.sin(ff)
        u = np.where(sf[..., None] > 1e-300, q[..., 1:] / np.maximum(sf, 1e-300)[..., None], 0.0)
        f2 = ff * f0 / np.pi
        q = np.concatenate([np.cos(f2)[..., None], np.sin(f2)[..., None] * u], -1)
    return q


def ring_gap_fields(N, pk, thin):
    """History (3) of A2 (and the path part of (4)): P5's GAP CLOSURE sequence with the lower-gap ring (radius 0.6,
    true half-gap radius 2.0 h, or 0.25 h for the thin ring, centred between the nodes) present from image 1 on."""
    x, h, P = RD.grid_P(N)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    prof = RD.profile(pk, (0.25 if thin else 2.0) * h)
    d, th = RD.geom(P, "ring", 0.6)
    g23 = (EN.S23 / EN.S12) * prof(d)
    lam_r = np.stack([np.ones_like(g23), g23, np.zeros_like(g23)], -1)
    Rr = RD.rot_axis(0, th)
    m = RD.profile(pk, 2.5 * h)(np.sqrt(X * X + Y * Y + Z * Z)) / EN.S12
    Rs = EN.rot_of_q(EN.tex_q(X, Y, Z))
    out = [EN.field_of_R(Rs), EN.field_of_R(np.einsum("...ij,...jk->...ik", Rs, Rr), lam_r)]
    for f0 in np.linspace(np.pi, 0.0, 6):
        R = np.einsum("...ij,...jk->...ik", EN.rot_of_q(tex_f0(X, Y, Z, f0)), Rr)
        out.append(EN.field_of_R(R, lam_r * m[..., None]))
    out.append(EN.field_of_R(Rr, lam_r))
    return out


def p5_fields(N, pk, seq):
    """The synthetic image sequences of P5 (with the vacuum appended where a word needs an image after the closure
    interval). GAP and UNRESOLVED hold the unmelted seed on images 0 and 1 and melt from image 2."""
    if seq in ("GAP", "UNRESOLVED"):
        Ms = RD.history_fields("CLOSURE" if seq == "GAP" else "UNRESOLVED", N, pk)
        return [Ms[0], Ms[0]] + list(Ms[1:]) + [vacuum_M(N)]
    if seq == "SLIP":
        return list(RD.history_fields("SLIP", N, pk))
    if seq == "NO SIGNAL":
        return list(RD.history_fields("NO SIGNAL", N, pk))
    if seq == "ORDER":
        return list(RD.history_fields("ORDER", N, pk)) + [vacuum_M(N)]
    if seq in ("A2-3", "A2-3 thin"):
        return ring_gap_fields(N, pk, seq.endswith("thin"))
    raise ValueError(seq)


def read_fields(Ms, N, volume=False):
    x, h = EN.grid(N)
    reads, rv = [], []
    for M in Ms:
        M = np.ascontiguousarray(M)
        r = RD.read_state(M, x, K=None)
        reads.append(ST.lean_read(r))
        rv.append(RD.equal_volume_radius(M, x) if (volume and r["closure"]) else None)
    return reads, rv, h


def p5_reads(N, pk, seq):
    return read_fields(p5_fields(N, pk, seq), N, volume=seq == "UNRESOLVED")


def interpolated_rounds(N, pk):
    """The print beside P5's B CHANGE UNRESOLVED input (no effect on P5's met): two rounds of six images linearly
    interpolated in the six components between the two bracketing fields, on the segments refinement (i) and (ii)
    name, read through the readers; the word that sequence gives."""
    Ms = list(RD.history_fields("NO SIGNAL", N, pk))
    F = [EN.to6(np.ascontiguousarray(M)) for M in Ms]
    reads = read_fields(Ms, N)[0]
    h = EN.grid(N)[1]
    rounds = []
    for rnd in (1, 2):
        segs, trig = refine_segments(reads, "narrow")
        if not segs:
            break
        nF, nR = [], []
        for k in range(len(F)):
            nF.append(F[k])
            nR.append(reads[k])
            if k in segs:
                add = [F[k] + (j / (SUB_IMAGES + 1)) * (F[k + 1] - F[k]) for j in range(1, SUB_IMAGES + 1)]
                nF.extend(add)
                nR.extend(read_fields([EN.from6(a) for a in add], N)[0])
        F, reads = nF, nR
        rounds.append(dict(round=rnd, segments=segs, triggers=trig))
    rec = synth_rec(reads, bump(len(reads)), h=h)
    return dict(rounds=rounds, images=len(reads), word=path_word(rec, "narrow", "rounds")["word"],
                word_wide=path_word(rec, "wide", "rounds")["word"],
                reads=[dict(B=r["B"], closure=r["closure"], narrow=r["slip_narrow"], wide=r["slip_wide"]) for r in reads],
                limit="the control's own input adds copies of the two bracketing reads: it shows the word rule on reads, "
                      "not what fields a refinement would produce; this print reads interpolated fields")


# amendment 7 section III: the corrected known answers on the Gaussian core (no label by test 11, every clause pinned)
A7_PINNED = {"P5 GAP CLOSURE": 0.0479, "A2 (3) narrow": 0.0497}
A7_GAP_BAR = 1e-3


def read_summary(r):
    """The read of one image as stored by the second try (amendment 7 section III): closure at the threshold 0.06 and
    at the robustness threshold 0.03, each with its source (closed nodes, or plaquettes of class J or K), the least top
    gap at a node, B, the narrow and the wide slip counts, rho_t."""
    hm = (r.get("texture") or {}).get("h_min", r.get("h_min"))
    pl = (r.get("closure_plaquettes") or 0) > 0
    return dict(B=r["B"], closure=r["closure"], closure_by_nodes=(r.get("top_closed_nodes") or 0) > 0, closure_by_plaquettes=pl,
                closure_robust=r.get("closure_robust"), robust_by_nodes=bool(hm is not None and hm < RD.H_TH_ROB),
                robust_by_plaquettes=pl, least_node_gap=hm, slip_narrow=r["slip_narrow"], slip_wide=r["slip_wide"],
                rho_t=r.get("rho_t"), rho_t_spacings=r.get("rho_t_spacings"))


def word_summary(d):
    t10 = d.get("test10") or {}
    return dict(word=d["word"], test=d.get("test"), k_u=d.get("k_u"), k_q=d.get("k_q"), first_robust_image=d.get("k_u_robust"),
                test10=dict(B_1_before=t10.get("B_1_before"), B_0_after=t10.get("B_0_after"), robust_same_k_u=t10.get("robust_same")))


def a7_known_answer(detail, reads, pinned):
    """The corrected known answer of amendment 7 section III, every clause: no label by test 11 reached after tests 1 to
    9 (test 10 was read); both B clauses of test 10 met; k_u = 2 by closed nodes at 0.06; the first image with a robust
    closure 4; the least top gap at a node on image 2 within 1e-3 of the pinned value."""
    t10 = detail.get("test10")
    hm = (reads[2].get("texture") or {}).get("h_min") if len(reads) > 2 else None
    c = dict(word_no_label_test_11=detail["word"] == "no label" and detail.get("test") == 11,
             tests_1_to_9_not_met=t10 is not None,
             B_1_before=bool(t10 and t10.get("B_1_before")), B_0_after=bool(t10 and t10.get("B_0_after")),
             k_u_2=detail.get("k_u") == 2,
             k_u_by_closed_nodes=bool(len(reads) > 2 and (reads[2].get("top_closed_nodes") or 0) > 0 and hm is not None and hm < RD.H_TH),
             first_robust_image_4=detail.get("k_u_robust") == 4,
             least_node_gap_in_bar=bool(hm is not None and abs(hm - pinned) <= A7_GAP_BAR))
    return dict(clauses=c, least_node_gap_image_2=hm, pinned=pinned, bar=A7_GAP_BAR, met=all(c.values()))


def word_pair(rec, mode="rounds", **kw):
    return path_word(rec, "narrow", mode, **kw)["word"], path_word(rec, "wide", mode, **kw)["word"]


def control_P5(N=96):
    """Reachability of the path words (section 6 (f), amendments 1, 5 and 6) on synthetic image sequences through the
    readers, each with the core profile of fact 8 and, beside, a Gaussian; synthetic energies. Failing inputs: the
    order rule of section 3 (f) reversed (on every sequence), the gate on the equal-volume radius, and the B change read
    with refinement taken as run on the row without refinement."""
    rows = []
    ok = True
    fails = dict(order_rule_reversed=[], equal_volume_gate=[], refinement_taken_as_run=[])
    prints = {}
    stored = {}
    for pk in ("fact8", "gauss"):
        R = {}
        for seq in ("GAP", "UNRESOLVED", "SLIP", "NO SIGNAL", "ORDER"):
            R[seq] = p5_reads(N, pk, seq)
            print("P5 reads", pk, seq, [(r["B"], r["closure"], r["slip_narrow"]) for r in R[seq][0]], flush=True)
        g, _, h = R["GAP"]
        u, uv, _ = R["UNRESOLVED"]
        sl, _, _ = R["SLIP"]
        ns, _, _ = R["NO SIGNAL"]
        o, _, _ = R["ORDER"]
        Eex = [10.0, 12.0, 5.0] + [4.0 - 3.0 * k / max(len(g) - 4, 1) for k in range(len(g) - 4)] + [0.0]
        Est = bump(len(g))
        Est[1] = 10.0 - 1.0
        Est[2] = max(Est[2:-1]) + 1.0
        refined = [ns[0]] + [ns[0]] * 3 + [ns[0]] * 3 + [ns[1]] * 3 + [ns[1]] * 3 + [ns[1]]
        cases = [("GAP CLOSURE", synth_rec(g, bump(len(g)), h=h), "GAP CLOSURE, PRINT"),
                 ("UNRESOLVED CLOSURE", synth_rec(u, bump(len(u)), h=h), "UNRESOLVED CLOSURE, PRINT"),
                 ("LATTICE SLIP", synth_rec(sl, bump(len(sl)), h=h), "LATTICE SLIP, PRINT"),
                 ("CLOSURE AFTER EXIT", synth_rec(g, Eex, h=h), "CLOSURE AFTER EXIT, PRINT"),
                 ("START NOT AT MINIMUM", synth_rec(g, Est, h=h), "START NOT AT MINIMUM, PRINT"),
                 ("B CHANGE UNRESOLVED", synth_rec(refined, bump(len(refined)), h=h), "B CHANGE UNRESOLVED, PRINT"),
                 ("NOT CONVERGED", synth_rec(g, bump(len(g)), end_word="CAPPED", h=h), "NOT CONVERGED, PRINT"),
                 ("ORDER NOT READ (added)", synth_rec(o, bump(len(o)), h=h), "ORDER NOT READ, PRINT")]
        stored[pk] = {seq: [read_summary(r) for r in R[seq][0]] for seq in R}
        for name, rec, want in cases:
            wn, ww = word_pair(rec)
            dn, dw = path_word(rec, "narrow", "rounds"), path_word(rec, "wide", "rounds")
            a7 = None
            if pk == "gauss" and name == "GAP CLOSURE":
                a7 = a7_known_answer(dn, g, A7_PINNED["P5 GAP CLOSURE"])
                want = "no label (test 11, amendment 7 section III)"
                good = a7["met"]
            else:
                good = wn == want
            if not name.endswith("(added)"):
                ok &= bool(good)
            rn, rw = word_pair(rec, order="rule_reversed")
            fails["order_rule_reversed"].append(dict(profile=pk, case=name, narrow=rn, wide=rw, narrow_changed=rn != wn,
                                                     wide_changed=rw != ww))
            rows.append(dict(profile=pk, case=name, want=want, narrow=wn, wide=ww, good=bool(good), s_exit=rec["s_exit"],
                             narrow_detail=word_summary(dn), wide_detail=word_summary(dw), amendment7=a7))
            print("P5", pk, name, "narrow:", wn, "| wide:", ww, "| want", want, "ok" if good else "NO",
                  "| order rule reversed:", rn, "/", rw, flush=True)
        nb = synth_rec([ns[0], ns[1]], [10.0, 0.0], h=h)
        nb["s_exit"] = 1.0
        w12 = path_word(nb, "narrow", "none")["word"]
        g12 = w12 == "B CHANGE BETWEEN IMAGES, NOT REFINED, PRINT"
        ok &= bool(g12)
        rows.append(dict(profile=pk, case="B CHANGE BETWEEN IMAGES, NOT REFINED (amendment 6 row 12)", narrow=w12, good=bool(g12)))
        wr = path_word(nb, "narrow", "rounds")["word"]
        fails["refinement_taken_as_run"].append(dict(profile=pk, word=wr, fails=wr != "B CHANGE BETWEEN IMAGES, NOT REFINED, PRINT"))
        wv = path_word(synth_rec(u, bump(len(u)), h=h), "narrow", "rounds", gate="volume", rho_alt=uv)["word"]
        fails["equal_volume_gate"].append(dict(profile=pk, sequence="UNRESOLVED", word=wv, fails=wv != "UNRESOLVED CLOSURE, PRINT",
                                               as_plan=wv == "GAP CLOSURE, PRINT"))
        prints[pk] = interpolated_rounds(N, pk)
        print("P5 print, interpolated rounds", pk, prints[pk]["word"], "/", prints[pk]["word_wide"], flush=True)
    res = dict(id="P5", met=bool(ok), rows=rows, failing_inputs=fails, print_interpolated_rounds=prints, reads=stored,
               known_answers="section 7 with amendment 7 section III (the GAP CLOSURE sequence on the Gaussian corrected)")
    ch = [f for f in fails["order_rule_reversed"] if f["narrow_changed"] or f["wide_changed"]]
    res["order_rule_reversed_changes"] = ch
    res["fail_input_fails"] = bool(ch) and all(f["fails"] for f in fails["equal_volume_gate"]) and \
        all(f["fails"] for f in fails["refinement_taken_as_run"])
    res["fail_input_as_plan_says"] = all(f.get("as_plan", True) for f in fails["equal_volume_gate"])
    if not ch:
        res["note"] = "the order rule reversed changes no word of P5's own sequences (see history (3), control A2-H3)"
    return res


def control_A2H3(N=96):
    """History (3) of A2 and the path part of (4): P5's GAP CLOSURE sequence with the resolved lower-gap ring present
    from image 1 on (GAP CLOSURE narrow, LATTICE SLIP wide), and the same with the ring at true 0.25 h between the nodes
    (the slip words under both). The failing input: the order rule of section 3 (f) reversed."""
    rows = []
    ok = True
    changed = []
    for pk in ("fact8", "gauss"):
        for seq, wn_want, ww_want in (("A2-3", "GAP CLOSURE, PRINT", "LATTICE SLIP, PRINT"),
                                      ("A2-3 thin", "LATTICE SLIP, PRINT", "LATTICE SLIP, PRINT")):
            reads, _, h = p5_reads(N, pk, seq)
            rec = synth_rec(reads, bump(len(reads)), h=h)
            wn, ww = word_pair(rec)
            rn, rw = word_pair(rec, order="rule_reversed")
            dn, dw = path_word(rec, "narrow", "rounds"), path_word(rec, "wide", "rounds")
            a7 = None
            if pk == "gauss" and seq == "A2-3":
                a7 = a7_known_answer(dn, reads, A7_PINNED["A2 (3) narrow"])
                wn_want = "no label (test 11, amendment 7 section III)"
                good = a7["met"] and ww == ww_want
            else:
                good = wn == wn_want and ww == ww_want
            ok &= bool(good)
            if rn != wn or rw != ww:
                changed.append(dict(profile=pk, history=seq, narrow=[wn, rn], wide=[ww, rw]))
            rows.append(dict(profile=pk, history="(3)" if seq == "A2-3" else "(4), path part", narrow=wn, wide=ww,
                             want=[wn_want, ww_want], good=bool(good), order_rule_reversed=[rn, rw],
                             narrow_detail=word_summary(dn), wide_detail=word_summary(dw), amendment7=a7,
                             reads=[read_summary(r) for r in reads]))
            print("A2-H3", pk, seq, "narrow:", wn, "| wide:", ww, "ok" if good else "NO", "| order rule reversed:", rn, "/", rw, flush=True)
    return dict(id="A2-H3", met=bool(ok), rows=rows, failing_input="the order rule of section 3 (f) reversed",
                changes=changed, fail_input_fails=bool(changed), fail_input_as_plan_says=bool(changed))


def control_C9():
    r = ST.control_C9()
    fi = r["failing_inputs"]
    res = dict(id="C9", met=bool(r["met"]), identity_worst_rel=r["identity_A1"]["worst_rel"], rings=r["rings"],
               plan_time=dict(identity="to rounding", fixed_ring=1.2e-28, held_ring_96=0.225494, held_ring_97=0.221090,
                              stage_s=dict(held_ring_96=0.224347, held_ring_97=0.223481)),
               failing_inputs=fi)
    res["fail_input_fails"] = bool(all(v > 1e-6 for v in fi["mean_gap_pin_on_fixed_trace"]) and
                                   all(abs(v - 1) > 1e-6 for v in fi["no_third_over_closed_form"]))
    res["fail_input_as_plan_says"] = bool(all(abs(v - 0.507) < 0.01 for v in fi["mean_gap_pin_on_fixed_trace"]) and
                                          all(abs(v - 9.0) < 0.01 for v in fi["no_third_over_closed_form"]))
    return res


def do_control(cid, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prev = sorted(out.glob("try*.json"))
    tr = len(prev) + 1
    t = now()
    fn = dict(P1a=lambda: control_P1("P1a"), P1a12=lambda: control_P1("P1a12"), P2=control_P2, P4=control_P4, P5=control_P5,
              **{"A2-H3": control_A2H3}, C9=control_C9)[cid]
    try:
        res = fn()
    except Exception:  # noqa: BLE001
        res = dict(id=cid, met=False, error=traceback.format_exc())
    res.update(id=cid, started=t, finished=now(), **{"try": tr})
    write_json(out / f"try{tr}.json", res)
    write_json(out / "result.json", res)
    print(cid, "met" if res.get("met") else "NOT MET", "try", tr, flush=True)
    return res


# ----------------------------------------------------------------------------- the list of rows (the contract)

def cap_evals(spec):
    """Node-evaluations at the caps (the units of section 12; a read counts one; amendment 5 section I, amendment 6
    section II)."""
    N, P = spec["N"], spec["images"]
    nm = P - 2
    m1 = 2 * nm * CAP_M1
    reads_m1 = P * (CAP_M1 // READ_EVERY)
    if spec["refine"]:
        ref = ROUNDS * 5 * SUB_IMAGES * SUB_CAP * 2
        reads_ref = ROUNDS * 5 * SUB_IMAGES * (SUB_CAP // READ_EVERY)
    else:
        ref = reads_ref = 0
    lo, hi = spec["subdiv"]
    nseg = (P - 1) + (ROUNDS * 5 * SUB_IMAGES if spec["refine"] else 0)
    action = nseg * (hi - 1) + nseg * (hi + 1)
    final_reads = P + (ROUNDS * 5 * SUB_IMAGES if spec["refine"] else 0)
    power = 2 * POWER_STEPS
    per_node = m1 + reads_m1 + ref + reads_ref + action + final_reads + power
    return float(per_node * N ** 3), dict(method1=m1, reads_method1=reads_m1, refinement=ref, reads_refinement=reads_ref,
                                          action=action, final_reads=final_reads, power=power, per_node=per_node)


def list_rows():
    C = mem_ceiling()
    out = []
    for rid in ("PATH300-96", "PATH300-144-12", "PATH500-96", "PATH1000-96"):
        sp = ROWS[rid]
        ce, br = cap_evals(sp)
        rr = row_reads(sp, C)
        peaks = {k: mem_peak(sp["N"], P, w, rr[k]) / 1e9 for k, (P, w) in row_parts(sp).items()}
        deps = dict(**{"PATH300-96": ["HE300-96", "HE500-96", "HE1000-96"], "PATH300-144-12": [SUBSAMPLE],
                       "PATH500-96": ["PATH300-144-12"], "PATH1000-96": ["PATH500-96"]})[rid]
        out.append(dict(id=rid, place=sp["place"] if sp["place"] is not None else sp["fallback_place"],
                        fallback_place=sp["fallback_place"], cap_evals=ce, mem_gb=max(peaks.values()),
                        deps_note="informative: the launcher takes the order from its own queue (projection.json)",
                        procs=sp["workers"] + 1, deps=deps, argv=["--row", rid, "--out", str(ROWS_OUT / rid)],
                        reads_at_once=rr, mem_gb_parts=peaks, cap_evals_per_node=br))
        if rid == "PATH300-96":
            sp96 = ROWS["PATH300-96"]
            nsub = 11 * 15 + 11 * 17
            out.append(dict(id=SUBSAMPLE, place=3, fallback_place=None, cap_evals=float(nsub * sp96["N"] ** 3),
                            mem_gb=mem_peak(sp96["N"], 12, 1, 1) / 1e9, procs=1, deps=["PATH300-96"],
                            argv=["--row", SUBSAMPLE, "--out", str(ROWS_OUT / SUBSAMPLE)], reads_at_once={"print": 0}))
    return out


# ----------------------------------------------------------------------------- the self-test (checks of the code on toys)

def syn(B=1, closure=False, narrow=0, wide=None, rho=None, robust=None, h_min=0.5, extent=1.0, line=0.0):
    """A synthetic read with the keys the words use."""
    return dict(B=B, closure=bool(closure), closure_robust=bool(closure if robust is None else robust), slip_narrow=int(narrow),
                slip_wide=int(narrow if wide is None else wide), rho_t=rho, rho_t_spacings=None if rho is None else rho / 0.1,
                texture=dict(h_min=h_min, centroid=[0.0, 0.0, 0.0]), closed_set=dict(extent=extent), line_length=line,
                closure_point=[0.0, 0.0, 0.0])


def check_words():
    """Each test of section 6 (f), of part a and of part b reached on synthetic records, with one input beside each
    that must not reach it."""
    h = 0.1
    E = [10, 12, 14, 16, 14, 12, 0]
    gap = [syn(1), syn(1), syn("NOT READ", True, rho=0.2), syn("NOT READ", True, rho=0.2), syn(0), syn(0), syn(0)]

    def rec(reads, E=E, end="CONVERGED", **kw):
        r = synth_rec(reads, E, end_word=end, h=h)
        r.update(kw)
        return r

    cases = [
        ("1 CUT", rec(gap, cut=True), "rounds", "CUT"),
        ("1 not reached", rec(gap), "rounds", "GAP CLOSURE, PRINT"),
        ("2 NOT CONVERGED", rec(gap, end="STALLED"), "rounds", "NOT CONVERGED, PRINT"),
        ("4 START NOT AT MINIMUM", rec(gap, E=[10, 9.9, 14, 16, 14, 12, 0]), "rounds", "START NOT AT MINIMUM, PRINT"),
        ("4 not reached (dip within 1e-8 |E0|)", rec(gap, E=[10, 10 - 5e-8, 14, 16, 14, 12, 0]), "rounds", "GAP CLOSURE, PRINT"),
        ("5 B CHANGE UNRESOLVED", rec([syn(1), syn(1), syn(1), syn(0), syn(0), syn(0), syn(0)]), "rounds", "B CHANGE UNRESOLVED, PRINT"),
        ("5 the same, no refinement", rec([syn(1), syn(1), syn(1), syn(0), syn(0), syn(0), syn(0)]), "none",
         "B CHANGE BETWEEN IMAGES, NOT REFINED, PRINT"),
        ("5 not reached (a signal on one image)", rec([syn(1), syn(1, narrow=2), syn(1), syn(0), syn(0), syn(0), syn(0)]), "rounds",
         "LATTICE SLIP, PRINT"),
        ("6 ORDER NOT READ", rec([syn(1), syn(1), syn("NOT READ", True, narrow=3, rho=0.2), syn(0), syn(0), syn(0), syn(0)]), "rounds",
         "ORDER NOT READ, PRINT"),
        ("7 LATTICE SLIP (slip first)", rec([syn(1), syn(1, narrow=1), syn("NOT READ", True, rho=0.2), syn(0), syn(0), syn(0), syn(0)]),
         "rounds", "LATTICE SLIP, PRINT"),
        ("7 LATTICE SLIP (slip, no closure)", rec([syn(1), syn(1, narrow=1), syn(1), syn(0), syn(0), syn(0), syn(0)]), "rounds",
         "LATTICE SLIP, PRINT"),
        ("8 CLOSURE AFTER EXIT", rec(gap, E=[10, 12, 5, 4, 3, 2, 0]), "rounds", "CLOSURE AFTER EXIT, PRINT"),
        ("9 UNRESOLVED CLOSURE", rec([syn(1), syn(1), syn("NOT READ", True, rho=0.12), syn(0), syn(0), syn(0), syn(0)]), "rounds",
         "UNRESOLVED CLOSURE, PRINT"),
        ("9 not reached (rho at the gate)", rec([syn(1), syn(1), syn("NOT READ", True, rho=0.125), syn(0), syn(0), syn(0), syn(0)]),
         "rounds", "GAP CLOSURE, PRINT"),
        ("10 GAP CLOSURE", rec(gap), "rounds", "GAP CLOSURE, PRINT"),
        ("11 no label (robust k_u two images late)", rec([syn(1), syn(1), syn("NOT READ", True, rho=0.2, robust=False),
                                                         syn("NOT READ", True, rho=0.2, robust=False), syn(1, True, rho=0.2), syn(0), syn(0)],
                                                        E=[10, 12, 14, 16, 14, 12, 0]), "rounds", "no label"),
        ("11 no label (B = 1 after the interval)", rec([syn(1), syn(1), syn("NOT READ", True, rho=0.2), syn(1), syn(1), syn(1), syn(1)]),
         "rounds", "no label"),
        ("11 no label (no signal, no B change)", rec([syn(1)] * 7), "rounds", "no label"),
    ]
    rows = []
    ok = True
    for name, r, mode, want in cases:
        w = path_word(r, "narrow", mode)["word"]
        good = w == want
        ok &= good
        rows.append(dict(case=name, word=w, want=want, good=good))
    # the wide signal changes test 7 where only the wide read has a signal
    rw = rec([syn(1), syn(1, narrow=0, wide=4), syn("NOT READ", True, rho=0.2), syn(0), syn(0), syn(0), syn(0)])
    w1, w2 = path_word(rw, "narrow")["word"], path_word(rw, "wide")["word"]
    ok &= (w1 == "GAP CLOSURE, PRINT" and w2 == "LATTICE SLIP, PRINT")
    rows.append(dict(case="narrow against wide", narrow=w1, wide=w2, good=w1 == "GAP CLOSURE, PRINT" and w2 == "LATTICE SLIP, PRINT"))
    # part a
    p0 = dict(E=100.0, U2=50.0, U4=40.0, W12=6.0, W23=4.0, Wpin=0.0)

    def pk(dU2, dU4, dW12, dW23=0.0, dWpin=0.0, fault=0.0):
        p = dict(U2=50 + dU2, U4=40 + dU4, W12=6 + dW12, W23=4 + dW23, Wpin=dWpin)
        p["E"] = sum(p.values()) + fault
        return p

    pa = [("1 NOT RUN", part_a("CUT", None, None, ran=False), "NOT SCORED, NOT RUN"),
          ("2 NOT SCORED", part_a("LATTICE SLIP, PRINT", [p0, pk(1, 1, 3)], 1), "NOT SCORED"),
          ("3 BELOW FLOOR", part_a("GAP CLOSURE, PRINT", [p0, pk(0.05, 0.05, 0.05)], 1), "NOT SCORED, BARRIER BELOW FLOOR"),
          ("4 SCRIPT FAULT", part_a("GAP CLOSURE, PRINT", [p0, pk(1, 1, 3, fault=1e-6)], 1), "no label, SCRIPT FAULT"),
          ("5 MET (ii) holds, (i) fails", part_a("GAP CLOSURE, PRINT", [p0, pk(2, 3, 4)], 1), "MET"),
          ("6 NOT MET (W12 below U4)", part_a("UNRESOLVED CLOSURE, PRINT", [p0, pk(2, 5, 4)], 1), "NOT MET"),
          ("6 NOT MET (W12 not positive)", part_a("GAP CLOSURE, PRINT", [p0, pk(-1, -2, -0.5, 5)], 1), "NOT MET")]
    for name, r, want in pa:
        good = r["word"] == want
        ok &= good
        rows.append(dict(case="part a " + name, word=r["word"], want=want, good=good, prints={k: r.get(k) for k in ("rho_ii", "reading_i", "rho_i", "largest")}))
    # part b
    def rb(K, rho, word="UNRESOLVED CLOSURE, PRINT", point=False, hh=0.1263):
        return dict(K=K, rho_t=rho * hh, h=hh, word=word, point=point)
    pb = [("1 NOT RUN", part_b(None, None), "NOT SCORED, NOT RUN"),
          ("2 ONE K", part_b(rb(300, 1.2), None), "NOT SCORED, ONE K"),
          ("3 NOT SCORED", part_b(rb(300, 1.2, "LATTICE SLIP, PRINT"), rb(500, 1.2)), "NOT SCORED"),
          ("4 LATTICE-LIMITED", part_b(rb(300, 0.9), rb(500, 1.2)), "LATTICE-LIMITED"),
          ("5 POINT CORE", part_b(rb(300, 1.2, point=True), rb(500, 1.2)), "NOT RESOLVED, POINT CORE"),
          ("6 MET", part_b(rb(300, 1.40), rb(500, 1.0)), "MET"),
          ("7 NOT MET", part_b(rb(300, 1.0), rb(1000, 1.0)), "NOT MET"),
          ("8 NOT RESOLVED", part_b(rb(300, 1.0), rb(500, 1.0)), "NOT RESOLVED")]
    for name, r, want in pb:
        good = r["word"] == want
        ok &= good
        rows.append(dict(case="part b " + name, word=r["word"], want=want, good=good, band=r.get("band")))
    # refinement triggers
    segs, trig = refine_segments([syn(1), syn(1), syn(0, True, rho=0.1), syn(0, True, rho=0.1), syn(0), syn(0)])
    good = segs == [1, 2, 3] and trig["ii"]["images"] == 2
    segs2, _ = refine_segments([syn(1), syn(1), syn(1), syn(0), syn(0)])
    good2 = segs2 == [2]
    segs3, _ = refine_segments([syn(1)] + [syn("NOT READ", True, rho=0.1)] * 5 + [syn(0)])
    good3 = segs3 == []
    ok &= good and good2 and good3
    rows.append(dict(case="refinement (ii) on two closure images", segments=segs, good=good))
    rows.append(dict(case="refinement (i)", segments=segs2, good=good2))
    rows.append(dict(case="refinement not triggered (five closure images)", segments=segs3, good=good3))
    return dict(met=bool(ok), rows=rows)


def check_energy(N=12):
    """The energy and gradient of LatticePhys against m5_64_energy.Soft.evaluate (the same kernels)."""
    m6 = EN.seed_m6(N)
    rng = np.random.default_rng(7)
    m6[1:-1, 1:-1, 1:-1] += 0.05 * rng.standard_normal((N - 2, N - 2, N - 2, 6))
    ref = EN.Soft(N, 300.0).evaluate(m6.reshape(-1), True)
    ph = LatticePhys(N, 300.0)
    g = np.zeros(ph.size)
    E, p = ph.energy_grad(m6.reshape(-1).copy(), g)
    E2, _ = ph.energy(m6.reshape(-1).copy())
    gr = ref["grad"].reshape(-1)
    rel = float(np.abs(g - gr).max() / np.abs(gr).max())
    return dict(E=E, E_soft=float(ref["E"]), E_equal=bool(E == ref["E"]), E_no_grad_equal=bool(E2 == ref["E"]), grad_rel=rel,
                parts_equal=all(p[k] == ref[k] for k in ("U2", "U4", "W12", "W23", "Wpin")),
                met=bool(E == ref["E"] and E2 == ref["E"] and rel <= 1e-13))


def check_metric(N=10):
    """2T of the path against the quadratic form of m5_47_evolve.a_field (two code paths), the planes split against the
    whole, and the twist identity T = I Omega^2 / 2 on N = 16 (P2's identity on another grid)."""
    rng = np.random.default_rng(11)
    x, h = EN.grid(N)
    A = rng.standard_normal((N, N, N, 3, 3)) * 0.2
    M = np.diag(EN.LAM) + A + np.swapaxes(A, -1, -2)
    m6 = EN.to6(M)
    d6 = 0.1 * rng.standard_normal(m6.shape)
    d6[0] = d6[-1] = 0
    d6[:, 0] = d6[:, -1] = 0
    d6[:, :, 0] = d6[:, :, -1] = 0
    Af = np.zeros((N, N, N, 6, 6))
    E47.a_field(m6, Q.AVERAGED, h, EN.C2, EN.C4, Q.IDX, E47.PA, E47.PB, Af)
    ref = h ** 3 * float(np.einsum("...a,...ab,...b", d6, Af, d6).sum())
    ph = LatticePhys(N, 300.0)
    xa, xb = (m6 - 0.5 * d6).reshape(-1), (m6 + 0.5 * d6).reshape(-1)
    full = ph.seg_metric(xa, xb, 0.5, 0, N)
    parts = ph.seg_metric(xa, xb, 0.5, 0, 3) + ph.seg_metric(xa, xb, 0.5, 3, 7) + ph.seg_metric(xa, xb, 0.5, 7, N)
    # the evaluation point at t != 0.5
    t = 0.3
    xt = (1 - t) * xa + t * xb
    sc = ph.m6(ph.scratch6())
    np.copyto(sc, xt.reshape(ph.shape6))
    direct = ph.metric(sc.reshape(-1), xa, xb, 0, N)
    via = ph.seg_metric(xa, xb, t, 0, N)
    # midpoint metric differs from the metric at M: a print
    model, s6, I = twist_state(16)
    om = 0.37
    R = om * E47.twist_rate(model, s6)
    ph16 = LatticePhys(16, 300.0)
    T = 0.5 * ph16.seg_metric((s6 - 0.5 * R).reshape(-1), (s6 + 0.5 * R).reshape(-1), 0.5, 0, 16)
    tw = abs(T - 0.5 * I * om * om) / (0.5 * I * om * om)
    out = dict(a_field_rel=abs(full - ref) / ref, planes_rel=abs(parts - full) / full, t_rel=abs(via - direct) / direct, twist16_rel=tw)
    out["met"] = bool(out["a_field_rel"] <= 1e-12 and out["planes_rel"] <= 1e-13 and out["t_rel"] <= 1e-12 and tw <= 1e-12)
    return out


def dev_toy(n, subdivs, **kw):
    """Method 1 on another potential of the family (eps 0.3, a4 0.7, mu 0.25; not the plan's toy)."""
    return run_toy(n, subdivs, eps=0.3, a4=0.7, mu=0.25, **kw)


def check_string():
    rows = []
    ok = True
    for n, sd, sb in ((12, (8, 16), 2e-3), (24, (4, 8), 1e-3)):
        r = dev_toy(n, sd)
        good = (r["end"] == "CONVERGED" and abs(r["dE_rel"]) <= 1e-6 and r["least_sep_over_mean"] >= 0.5
                and abs(r[f"S{sd[1]}"] / r["Sx"] - 1) <= sb and abs(r["highest_r"] - r["saddle_r"]) <= 1e-4)
        r["good"] = bool(good)
        ok &= good
        rows.append(r)
    # the zero-power rule (row 3 of amendment 6): on the axis before the climb the perpendicular force is 0, P = 0
    spec = ("toy", 0.3, 0.7, 0.25)
    res = {}
    for zr in (False, True):
        ph = ToyPhys(0.3, 0.7, 0.25)
        pool = LocalPool(spec, 1)
        pr = PathRun(pool, spec, 12, ("values", [0.0, 0.0]), ("values", [ph.saddle()[2], 0.0]), out=None, cap=60)
        pr.eng.zero_resets = zr
        pr.setup()
        s, _ = pr.method1()
        res[zr] = s.dt / s.dtmax
    good = res[False] == FIRE_DT0 and res[True] < 1e-10
    ok &= good
    rows.append(dict(case="P = 0 leaves the step (dt/dtmax after 60 iterations)", zero_power_kept=res[False],
                     standard_reset=res[True], good=bool(good)))
    # the reset holding the climbing image
    d = np.array([1.0, 1.0, 3.0, 1.0, 1.0])
    tg = reset_targets(d, 2)
    s_ = np.concatenate([[0], np.cumsum(d)])
    pos = {j: s_[k] + w * d[k] for j, k, w in tg}
    good = abs(pos[1] - 1.0) < 1e-12 and abs(pos[3] - (2 + 5 / 3)) < 1e-12 and abs(pos[4] - (2 + 10 / 3)) < 1e-12 and 2 not in pos
    ok &= good
    rows.append(dict(case="reset with the climbing image held", positions=pos, good=bool(good)))
    return dict(met=bool(ok), rows=rows)


def check_pools(N=12, P=6, iters=25):
    """ProcPool (3 workers, 2 reads at once) against LocalPool on one lattice path: positions bitwise equal after the
    same iterations (the coordinator's reductions do not depend on which process did a job)."""
    spec = ("lattice", N, 300.0)
    seed = EN.seed_m6(N).reshape(-1)
    outs = []
    for kind in ("local", "proc"):
        pool = LocalPool(spec, 3) if kind == "local" else ProcPool(spec, 3, 2)
        try:
            pr = PathRun(pool, spec, P, ("values", seed), ("vacuum", None), out=None, read=True, timing_iters=iters)
            pr.setup()
            s, _ = pr.method1()
            core = pool.local_core(spec)
            outs.append(np.concatenate([core.A(pr.eng.I[i]["x"]).copy() for i in range(1, P - 1)] +
                                       [core.A(pr.eng.I[i]["v"]).copy() for i in range(1, P - 1)]))
        finally:
            pool.close()
    same = bool(np.array_equal(outs[0], outs[1]))
    return dict(met=same, max_abs_diff=float(np.abs(outs[0] - outs[1]).max()))


def check_resume(N=12, P=6, total=40, stop=17):
    """A row stopped at a checkpoint and resumed equals the uninterrupted row (positions and velocities bitwise)."""
    import tempfile
    spec = ("lattice", N, 300.0)
    seed = EN.seed_m6(N).reshape(-1)
    res = []
    with tempfile.TemporaryDirectory(dir=str(PDIR / "pb")) as td:
        for label, runs in (("straight", [None]), ("resumed", [stop, None])):
            out = Path(td) / label
            out.mkdir()
            for st in runs:
                pool = LocalPool(spec, 2)
                pr = PathRun(pool, spec, P, ("values", seed), ("vacuum", None), out=out, read=True, cap=total, stop_at=st,
                             ckpt_seconds=1e9)
                pr.setup()
                try:
                    s, _ = pr.method1()
                    res.append(np.concatenate([pool.store.get(pr.eng.I[i]["x"]).copy() for i in range(1, P - 1)] +
                                              [pool.store.get(pr.eng.I[i]["v"]).copy() for i in range(1, P - 1)]))
                    hist = [json.loads(ln) for ln in (out / "history.jsonl").read_text().splitlines()]
                    res.append([(d["iteration"], d["image"], d.get("hopf")) for d in hist])
                except RowCut:
                    with open(out / "history.jsonl", "a") as fh:
                        fh.write('{"phase": "m1", "iteration": 1')   # a torn last line (a process killed while writing)
    same = bool(np.array_equal(res[0], res[2]))
    same_hist = res[1] == res[3]
    return dict(met=bool(same and same_hist), state_equal=same, history_equal=same_hist, stop_at=stop, total=total,
                torn_line="a torn last line was appended before the resume")


def check_guards_and_records():
    """P1 (the words withheld when A2-H3 is not met), P5 (every pin print withheld when C9 is not met), P7 (dE at the
    climbing image), P8 (point by the largest pair), P6 (part a test 4 on an independent total), R1 (a missing
    sub-point keeps the record), the order rule reversed (P5's failing input)."""
    out = {}
    h = 0.1
    reads = [syn(1), syn(1), syn("NOT READ", True, rho=0.2), syn("NOT READ", True, rho=0.2), syn(0), syn(0), syn(0)]
    for r in reads:
        r["texture"]["E"] = None
    reads[2]["closed_set_shape"] = dict(extent=0.15, largest_pair=0.3)
    E = [10.0, 12.0, 14.0, 16.0, 15.0, 13.0, 0.0]
    parts = [dict(E=e, U2=0.0, U4=0.0, W12=e, W23=0.0, Wpin=0.0) for e in E]
    segE = np.stack([np.array(E[:-1]), np.array(E[1:])], -1)
    segM = np.ones_like(segE)
    pins = [dict(E_pin=0.0, E_ref=0.0, trace_sector=0.0) for _ in E]
    rec = assemble(list(range(7)), E, parts, reads, segE, segM, (1, 1), "CONVERGED", 4, h, pins=pins)
    out["dE_at_climbing_image"] = dict(dE=rec["dE"], highest=rec["dE_highest"], note=rec.get("dE_note"),
                                       good=rec["dE"] == 5.0 and rec["dE_highest"]["value"] == 6.0 and "dE_note" in rec)
    out["point_by_largest_pair"] = dict(shape=rec["k_u_record"]["shape"], largest_pair=0.3, extent=0.15,
                                        good=rec["k_u_record"]["shape"] == "line")
    g = dict(controls=dict(P5=True, **{"A2-H3": False}, C9=False), notes=[], withhold_words=True, withhold_pin=True)
    r2 = apply_guards(dict(rec), g)
    out["withheld"] = dict(word=r2["word"], a3=r2.get("a3"), pins=sorted(set(str(p["pin"]) for p in r2["per_image"])),
                           good=r2["word"] == "no label" and r2["a3"] == dict(withheld="withheld: C9 not met") and
                           all(p["pin"] == "withheld: C9 not met" for p in r2["per_image"]))
    import tempfile
    global CONTROLS
    keep = CONTROLS
    try:
        with tempfile.TemporaryDirectory(dir=str(PDIR / "pb")) as td:
            CONTROLS = Path(td)
            for c in CONTROL_IDS:
                write_json(CONTROLS / c / "result.json", dict(id=c, met=(c != "A2-H3")))
            ga = row_guards("PATH300-96")
            write_json(CONTROLS / "A2-H3" / "result.json", dict(id="A2-H3", met=True))
            gb = row_guards("PATH300-96")
    finally:
        CONTROLS = keep
    out["row_guard_rule"] = dict(a2h3_not_met=ga["withhold_words"], all_met=gb["withhold_words"],
                                 good=ga["withhold_words"] is True and gb["withhold_words"] is False)
    segE2 = segE.copy()
    segE2[3, 0] = np.nan
    rec3 = assemble(list(range(7)), E, parts, reads, segE2, segM, (1, 1), "CONVERGED", 3, h, pins=pins)
    out["missing_sub_point"] = dict(word=rec3["word"], dE=rec3["dE"], S=rec3["action"]["S"], has_records="per_image" in rec3,
                                    good=rec3["word"] == "no label" and rec3["dE"] == 6.0 and "per_image" in rec3
                                    and rec3["action"].get("note") == "not read, worker lost")
    p0 = dict(E=100.0, U2=50.0, U4=40.0, W12=6.0, W23=4.0, Wpin=0.0)
    p1 = dict(E=105.0, U2=51.0, U4=41.0, W12=9.0, W23=4.0, Wpin=0.0)
    a_ok = part_a("GAP CLOSURE, PRINT", [p0, p1], 1, E_indep=(100.0, 105.0 + 1e-13))
    a_bad = part_a("GAP CLOSURE, PRINT", [p0, p1], 1, E_indep=(100.0, 105.001))
    out["part_a_independent_total"] = dict(ok=a_ok["word"], bad=a_bad["word"],
                                           good=a_ok["word"] == "MET" and a_bad["word"] == "no label, SCRIPT FAULT")
    rr = [syn(1), syn(1, narrow=0, wide=3), syn("NOT READ", True, rho=0.2), syn(0), syn(0)]
    rc = synth_rec(rr, [10.0, 12.0, 14.0, 12.0, 0.0], h=h)
    f, rv = path_word(rc, "wide")["word"], path_word(rc, "wide", order="rule_reversed")["word"]
    out["order_rule_reversed"] = dict(forward=f, reversed=rv, good=f == "LATTICE SLIP, PRINT" and rv != f)
    out["met"] = all(v["good"] for v in out.values() if isinstance(v, dict))
    return out


def check_a7():
    """Amendment 7 section III: the corrected known answer is met only with every clause; each wrong input below must
    not meet it (another k_u, another first robust image, a node gap outside its bar, a no label by another test, a B
    clause not met)."""
    h = 0.1263

    def seq(gap2=0.0479, rob=4, ku=2, b_after=0):
        rd = [syn(1, h_min=0.6), syn(1, h_min=0.6)]
        for k in range(2, 8):
            r = syn("NOT READ" if k in (4, 5) else (1 if k < 4 else 0), k >= ku, rho=0.29, robust=k >= rob, h_min=gap2)
            r["top_closed_nodes"] = 8 if k >= ku else 0
            r["closure_plaquettes"] = 20 if k >= rob else 0
            rd.append(r)
        rd.append(syn(b_after, h_min=0.6))
        for k in range(len(rd)):
            if k < ku:
                rd[k]["closure"] = rd[k]["closure_robust"] = False
        return rd

    def run(**kw):
        rd = seq(**kw)
        rec = synth_rec(rd, bump(len(rd)), h=h)
        return a7_known_answer(path_word(rec, "narrow"), rd, 0.0479)["met"]
    cases = dict(right=run(), robust_at_3=run(rob=3), k_u_3=run(ku=3), gap_off=run(gap2=0.0495), B_after_1=run(b_after=1))
    good = cases["right"] and not any(v for k, v in cases.items() if k != "right")
    return dict(cases=cases, met=bool(good))


def check_losses(N=16, P=8):
    """R1, R2, R9 on a lattice path of N = 12 (the kit's seed, the end tests forced so that refinement runs): a worker
    lost in method 1 (dE and S of the last complete iteration printed); a converged sub-string on a lost worker
    discarded; a second loss after method 1 keeps the record and the end word."""
    import tempfile
    spec = ("lattice", N, 300.0)
    seed = EN.seed_m6(N).reshape(-1)
    orig_end, orig_it, orig_cf = Engine.end_tests, Engine.iterate, globals()["CLIMB_FROM"]
    orig_reads, orig_action = PathRun.final_reads, PathRun.action
    st = dict(mode=None)

    def forced(self, s, it, fres):
        w = orig_end(self, s, it, fres)
        if w:
            return w
        if s.climb and it >= 30:
            return "CONVERGED"
        if not s.climb and it >= 3:
            return "CONVERGED"
        return None

    def it_hook(self, strs, it, read_now=False, on_read=None):
        if st["mode"] == "m1" and it == 12 and strs[0].climb:
            self.pool.procs[1].kill()
            self.pool.procs[1].join()
            st["mode"] = None
        return orig_it(self, strs, it, read_now, on_read)

    def eng_read_hook(self_eng, imgs, _o=Engine.read):
        if st["mode"] == "ref" and imgs and all(i >= 100000 for i in imgs):
            w = self_eng.I[imgs[0]]["w"]
            self_eng.pool.procs[w].kill()
            self_eng.pool.procs[w].join()
            st["mode"] = None
            st["lost_owner"] = w
        return _o(self_eng, imgs)

    def reads_hook(self, imgs):
        if st["mode"] == "two" and len(imgs) > 2:
            self.pool.procs[0].kill()
            self.pool.procs[0].join()
            st["mode"] = "two-b"
        return orig_reads(self, imgs)

    def action_hook(self, path, nf):
        if st["mode"] == "two-b":
            self.pool.procs[2].kill()
            self.pool.procs[2].join()
            st["mode"] = None
        return orig_action(self, path, nf)

    Engine.end_tests, Engine.iterate = forced, it_hook
    globals()["CLIMB_FROM"] = 10
    orig_engine_read = Engine.read
    Engine.read = eng_read_hook
    PathRun.final_reads, PathRun.action = reads_hook, action_hook
    out = {}
    try:
        with tempfile.TemporaryDirectory(dir=str(PDIR / "pb")) as td:
            for mode in ("m1", "ref", "two"):
                st["mode"] = mode
                o = Path(td) / mode
                o.mkdir()
                pool = ProcPool(spec, 3, 2)
                try:
                    pr = PathRun(pool, spec, P, ("values", seed), ("vacuum", None), out=o, refine=True, subdivs=(4, 8))
                    rec = pr.full()
                finally:
                    pool.close()
                if mode == "m1":
                    out["m1"] = dict(end=rec.get("end_word"), dE=rec.get("dE"), S=rec.get("S"), saved=rec.get("saved_state"),
                                     action=("action" in rec),
                                     good=rec.get("end_word") == "ABNORMAL" and isinstance(rec.get("dE"), float)
                                     and "action" in rec and rec.get("saved_state") == "last_complete/")
                elif mode == "ref":
                    ends = [x["end"] for r in (rec.get("refinement") or {}).get("rounds", []) for x in r["strings"]]
                    lost = [x for r in (rec.get("refinement") or {}).get("rounds", []) for x in r["strings"] if x["end"] == "WORKER LOST"]
                    out["refinement"] = dict(ends=ends, lost_owner=st.get("lost_owner"),
                                             good=bool(lost) and rec.get("end_word") == "CONVERGED")
                else:
                    out["second_loss"] = dict(end=rec.get("end_word"), word=rec.get("word"), dE=rec.get("dE"),
                                              losses=rec.get("losses"), S=(rec.get("action") or {}).get("S"),
                                              note=(rec.get("action") or {}).get("note"), ended=rec.get("ended_by_worker_loss"),
                                              good=rec.get("end_word") == "CONVERGED" and rec.get("losses") == 2
                                              and rec.get("dE") is not None and "per_image" in rec and rec.get("ended_by_worker_loss") is True)
    finally:
        Engine.end_tests, Engine.iterate, Engine.read = orig_end, orig_it, orig_engine_read
        PathRun.final_reads, PathRun.action = orig_reads, orig_action
        globals()["CLIMB_FROM"] = orig_cf
    out["met"] = all(v["good"] for v in out.values())
    return out


def check_locks():
    """R6: a second process cannot take a row's lock; a stale lock is taken over; workers end by themselves when their
    coordinator is killed."""
    import subprocess
    import tempfile
    out = {}
    with tempfile.TemporaryDirectory(dir=str(PDIR / "pb")) as td:
        lk = Path(td) / "row.lock"
        take_lock(lk, marker="python")
        busy = False
        try:
            take_lock(lk, marker="python")
        except RowBusy:
            busy = True
        release_lock(lk)
        lk.write_text(json.dumps(dict(pid=999999, taken=0)))
        stale = take_lock(lk, marker="python") == lk
        release_lock(lk)
        out["lock"] = dict(busy_refused=busy, stale_taken=stale, good=busy and stale)
        code = ("import sys, time; sys.path.insert(0, %r); import m5_64_path as PB; "
                "p = PB.ProcPool(('lattice', 8, 300.0), 2, 1); print(' '.join(map(str, p.pids())), flush=True); time.sleep(120)") % str(HERE)
        pr = subprocess.Popen([sys.executable, "-I", "-c", code], stdout=subprocess.PIPE, text=True)
        pids = [int(v) for v in pr.stdout.readline().split()]
        pr.kill()
        pr.wait()
        t = now()
        while now() - t < 30 and any(pid_alive(p, "multiprocessing") for p in pids):
            time.sleep(0.5)
        gone = not any(pid_alive(p, "multiprocessing") for p in pids)
        out["orphans"] = dict(workers=pids, gone_after_s=round(now() - t, 1), good=gone)
    out["met"] = all(v["good"] for v in out.values())
    return out


def check_mem():
    C = 48e9
    t = dict(r96=reads_at_once(96, 24, 11, C), r96ref=reads_at_once(96, 84, 11, C), r144=reads_at_once(144, 12, 10, C),
             peak96=mem_peak(96, 24, 11, 1) / 1e9, peak96ref=mem_peak(96, 84, 11, 1) / 1e9, peak144=mem_peak(144, 12, 10, 1) / 1e9,
             add96=MEM_READ * 96 ** 3 / 1e9, add144=MEM_READ * 144 ** 3 / 1e9)
    table = {c: [reads_at_once(144, 12, 10, c * 1e9), reads_at_once(96, 24, 11, c * 1e9), reads_at_once(96, 84, 11, c * 1e9)]
             for c in (12, 16, 24, 32, 48)}
    plan = {12: [1, 7, "CUT"], 16: [2, 11, 4], 24: [4, 11, 11], 32: [6, 11, 11], 48: [10, 11, 11]}
    agree = all((table[c][0] == plan[c][0]) and (table[c][1] == plan[c][1]) and
                ((table[c][2] < 1) if plan[c][2] == "CUT" else table[c][2] == plan[c][2]) for c in plan)
    t.update(table=table, plan_table=plan, met=bool(agree and t["r96"] == 11 and t["r144"] == 10))
    return t


def check_list_rows():
    rows = list_rows()
    by = {r["id"]: r for r in rows}
    p96, p144 = by["PATH300-96"]["cap_evals"], by["PATH300-144-12"]["cap_evals"]
    out = dict(PATH96=p96, PATH96_per_node=by["PATH300-96"]["cap_evals_per_node"]["per_node"], PATH144=p144,
               PATH144_per_node=by["PATH300-144-12"]["cap_evals_per_node"]["per_node"], SUBSAMPLE=by[SUBSAMPLE]["cap_evals"],
               plan=dict(PATH96=3.9e11, PATH96_per_node=4.4e5, PATH144=2.5e11, PATH144_per_node=8.5e4,
                         three_rows_96=1.17e12, HE_and_H1=4.2e10, others_under=4e9, queue_without_500=6.9e11, queue_with_500=1.08e12,
                         a5_two_rows=8.2e11, a5_three_rows=1.2e12))
    he = 3 * 1.2e4 * 96 ** 3 + 1.2e4 * 96 ** 3
    out["sums"] = dict(three_rows_96=3 * p96, queue_without_500=p96 + p144 + he + by[SUBSAMPLE]["cap_evals"],
                       queue_with_500=2 * p96 + p144 + he + by[SUBSAMPLE]["cap_evals"], a5_two_rows=2 * p96 + he, a5_three_rows=3 * p96 + he,
                       note="the rows HE and H1 counted at 6000 products (1.2e4 N^3 each, amendment 4 section III (8)); the other "
                            "controls and the two timing units are not in --list-rows (under 4e9 by amendment 6)")
    pr = lambda v, w: f"{v:.2g}" == f"{w:.2g}" or f"{v:.3g}" == f"{w:.3g}"
    out["agree"] = {k: pr(out["sums"][k], out["plan"][k]) for k in ("three_rows_96", "queue_without_500", "queue_with_500",
                                                                     "a5_two_rows", "a5_three_rows")}
    out["agree"].update(PATH96=pr(p96, 3.9e11), PATH144=pr(p144, 2.5e11))
    out["met"] = all(out["agree"].values())
    return out


def selftest(out):
    res = {}
    t0 = now()
    for name, fn in (("words", check_words), ("energy", check_energy), ("metric", check_metric), ("string", check_string),
                     ("mem", check_mem), ("list_rows", check_list_rows), ("pools", check_pools), ("resume", check_resume),
                     ("guards_records", check_guards_and_records), ("amendment7", check_a7), ("losses", check_losses),
                     ("locks", check_locks),
                     ("stored_ends", check_all_stored_ends)):
        t = now()
        try:
            res[name] = fn()
        except Exception:  # noqa: BLE001
            res[name] = dict(met=False, error=traceback.format_exc())
        res[name]["seconds"] = round(now() - t, 1)
        print(name, "ok" if res[name].get("met") else "FAILED", "(%.1f s)" % (now() - t), flush=True)
        if out:
            write_json(out, res)
    res["all"] = all(v.get("met") for v in res.values() if isinstance(v, dict))
    print("selftest", "green" if res["all"] else "NOT green", "(%.0f s)" % (now() - t0), flush=True)
    if out:
        write_json(out, res)
    return res


# ----------------------------------------------------------------------------- the command line

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--row")
    ap.add_argument("--timing", choices=("a", "b"))
    ap.add_argument("--control", choices=CONTROL_IDS)
    ap.add_argument("--check-ends", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.list_rows:
        print(json.dumps(RD.jsonable(list_rows())))
        return
    if a.selftest:
        r = selftest(a.out or str(PDIR / "pb" / "selftest.json"))
        sys.exit(0 if r["all"] else 1)
    if a.check_ends:
        print(json.dumps(RD.jsonable(check_all_stored_ends()), indent=1))
        return
    if a.timing:
        do_timing(a.timing, Path(a.out or TIMING / f"{a.timing}.json"))
        return
    if a.control:
        do_control(a.control, Path(a.out or CONTROLS / a.control))
        return
    if a.row:
        out = Path(a.out or ROWS_OUT / a.row)
        if a.row == SUBSAMPLE:
            do_subsample(out)
        else:
            do_row(a.row, out)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
