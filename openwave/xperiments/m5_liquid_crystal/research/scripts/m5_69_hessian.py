"""M5.69: the stability gate of section 6 of m5_69_task_details.md as plan amendment 1 changed it: the lowest modes of
the static Hessian of the lattice energy (8) on the tangent space of the quaternion at a relaxed end, the labels of
tests 1 to 9 with 4n, 4a, 5 and 5a, the size of a unit, the step words and the task word; controls H1, H2, H5 and H6
(six parts) of sections 7 and V.

The equations (numbering of the task document and of amendment 1):

    q_n(u) = (q_n + sum_a u_{n,a} q_n e_a) / |.| ,   H = d^2 E / du du at u = 0 ,   H v = w^2 G v ,   G = 2 A h^3 1
    w^2_k = mbar^2 + (4 / h^2) sum_i sin^2(pi k_i / (2 (N - 1))) ,   k_i = 1 .. N - 2 , three times each            (10)
    (X q)^T H (X q) = - g . X^2 q ,
    gamma_N = max( max_i |g . D_i^2 q| / (t_i^T G t_i) , max_a |g . T_a^2 q| / (r_a^T G r_a) )                    (11)
    m_cf = 10 max(phi_c, phi_f) + gamma_c + gamma_f + eps_c + eps_f ,   rho_cf = (N_c - 1) / (N_f - 1)
    o_t^- = cos^2( min( pi/2 , arccos sqrt(o_t) + arcsin min(1, r / gap) ) )                                     (12)

e_a the imaginary units, right multiplication (q e_1 = (-x, w, z, -y), q e_2 = (-y, -z, w, x), q e_3 = (-z, y, -x, w)
for q = (w, x, y, z)); the tangent coordinates are orthonormal in R^4, so the standard form of (10) is H / (2 A h^3) on
the tangent coordinates and the G-inner product is the Euclidean one of the standard form.

The products: central differences of the projected gradient of E(q / |q|) (m5_69_energy.Lattice) along v, H v =
B^T (g(q + eps B v) - g(q - eps B v)) / (2 eps), eps = delta / max |v|, delta = 1e-6, B the tangent basis at the end.
The preconditioner: the inverse of the vacuum operator 2 A h^3 (-Delta_h + mbar^2) on each tangent coordinate (in the
standard form (-Delta_h + mbar^2)^-1) by the type-I sine transform with held faces. The solver: LOBPCG on the standard
form, a block of 12, the lowest 10 Ritz pairs read, through m5_64_hessian.run_solver (imported unchanged: it takes the
operator as an object with products, the preconditioner and the counters; chunks of 50 iterations with a checkpoint
after each, fresh products of the lowest pairs after each chunk, CONVERGED when every residual is at most
tau = 1e-4 fm^-2, caps 250 iterations and 3000 products per run). Run A starts from the reference vectors (the
translations, the isorotations and the spatial rotations, orthonormalized) plus random vectors to 12 (generator 6905);
run B from 12 random vectors (generator 6906); the two runs are two processes side by side. The runs agree when their
lowest values are within 2 tau.

The reference vectors: t_i = P d_i q (central differences), r_a = T_a q, T_a q = (0, e_a x qvec), s_k = eps_kab
(x_a - c_a) P d_b q about the energy centroid c. The classes of a G-unit Ritz vector: TRANSLATION-LIKE if
o_t = |P_t u|^2 >= 0.5; ISOROTATION-LIKE if o_r >= 0.5 and not the first; ROTATION-LIKE (a DEFORMED END only, the span of
s made orthogonal to that of r) if o_s >= 0.5 and neither; OTHER otherwise. H3: seven test vectors (two white, two
smoothed over three spacings, the three translations; generator 6910) at delta = 1e-5, 1e-6, 1e-7: the floor phi (over
the translations, the largest of |R(1e-6) - R(1e-5)|, |R(1e-6) - R(1e-7)| and their mutual asymmetry at 1e-6) and the
vector noise nu (the largest |Hv(1e-5) - Hv(1e-6)| in the G^-1 norm over the smooth and translation vectors); met if
both <= 1e-5; its failing input the step 1e-2. H4: sqrt(o) t^ + sqrt(1 - o) w with r^ (and s^ on a deformed end),
o = 0.8 and 0.2, w a smoothed random vector (generator 6907) G-orthogonal to the soft spans; met if the overlaps equal o
within 1e-10 and the classes are as built.

A negative vector: a stored Ritz vector among the lowest 10 of a run whose quotient, recomputed with fresh products at
delta = 1e-6 and 1e-5, is below -10 phi at both; its value is the mean of the two. Its projected quotient rho_perp on
u_perp = (1 - P_soft) u (P_soft the projector on the soft spans of the end) at the same two steps; it is beyond the
six when rho_perp < -10 phi at both steps. A CLEAN TRANSLATION: o_t^- >= 0.95, with r its fresh residual and gap the
distance from its Ritz value to the nearest Ritz value of another pair among the lowest 10 of its run that is not
TRANSLATION-LIKE.

Equation-to-code map:

    term or read                                          function
    the tangent shift and the tangent part (B, B^T)        _tan_shift, _tan_acc (numba)
    the products, the standard form, (10)                  Op.apply_one, Op.apply_block
    the preconditioner                                     Op.precond_one
    the reference vectors, the spans, the classes          references, Spans, classify
    H3, H4                                                 h3_products, h4_classes
    the projected quotient, the gap, (12)                  Op.quotient, Spans.perp, gap_of, weight_lower_bound
    (11), the gradient term                                gamma_terms
    the size a_N, its READ rule                            unit_size
    the step words                                         step_word, steps_of_sizes
    the labels of tests 1 to 9, 4n, 4a, 5, 5a              unit_label
    the six-count, the agreement, every OTHER above tau    plan5_conditions
    the labels of the task, the task word                  task_labels, task_word
    a Hessian unit (runs A and B side by side)              run_unit, run_one
    controls H1, H2, H5, H6                                control_H1, control_H2, control_H5, control_H6

Commands (from this folder, with the interpreter's -I flag):

    --list-rows                          the Hessian units as one JSON list on stdout
    --row ID --out DIR                   run or resume HE-RH-72, HE-RH-96, HE-RH-144, HE-RD-96 or HE-RD-144 (run B is a
                                         second process that this one starts); DIR/end.json at the end
    --timing-products --tag T --out DIR  the timing unit's part: 20 products at 144 nodes on the RH-144 seed; walls,
                                         counts and peak memory only (DIR/products_T.json)
    --control H1|H2|H5|H6 --out DIR      one try of the control; DIR/result.json
    --selftest [--out FILE]              toy-size checks of this script (not controls of the plan)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.fft as sfft  # noqa: E402
from numba import njit  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_64_hessian as HE64  # noqa: E402
import m5_64_static as ST64  # noqa: E402
import m5_69_energy as EN  # noqa: E402
import m5_69_radial as RAD  # noqa: E402
import m5_69_static as ST  # noqa: E402

A = EN.A
MB = EN.MB
KDIR = RAD.KDIR
DELTA = 1e-6
DELTA2 = 1e-5
TAU = 1e-4
BLOCK = HE64.BLOCK
NPAIRS = 10
CAP_ITER = 250
CAP_PROD = 3000
CHUNK = 50
SEED_A = 6905
SEED_B = 6906
SEED_H4 = 6907
SEED_H3 = 6910
SEED_TIMING = 6911
FLOOR = 10.0
H3_STEPS = (1e-5, 1e-6, 1e-7)
H3_FAIL = 1e-2
H3_BAR = 1e-5
H4_BUILT = (0.8, 0.2)
H4_TOL = 1e-10
CLASS_BAR = 0.5
CLEAN_BAR = 0.95
TRY_LIMIT = 3
TRANS, ISO, ROT, OTHER = "TRANSLATION-LIKE", "ISOROTATION-LIKE", "ROTATION-LIKE", "OTHER"
SOFT = (TRANS, ISO, ROT)
HE_MEM_GB = {72: 2.1, 96: 5.0, 144: 17.0}  # section 13, per run; replaced by the timing unit's peaks at the projection
EXTRA_PRODUCTS = 220  # per unit beside the 2 x 3000 of the runs: H3 (28), fresh checks (10 per chunk), recomputations
UNITS = {"HE-RH-72": dict(relax="RH-72", N=72, kind="RH"), "HE-RH-96": dict(relax="RH-96", N=96, kind="RH"),
         "HE-RH-144": dict(relax="RH-144", N=144, kind="RH"), "HE-RD-96": dict(relax="RD-96", N=96, kind="RD", pair="RH-96"),
         "HE-RD-144": dict(relax="RD-144", N=144, kind="RD", pair="RH-144")}
UNIT_ORDER = ("HE-RH-144", "HE-RH-96", "HE-RH-72", "HE-RD-144", "HE-RD-96")
LABELS = {"1": "NOT RUN", "2": "PRODUCTS NOT CONTROLLED", "3": "NEGATIVE, CLASS NOT READ", "4": "NEGATIVE MODE BEYOND THE SIX",
          "4n": "NEGATIVE WITHIN THE SOFT SPAN, RULE NOT CONTROLLED", "4a": "NEGATIVE WITHIN THE SOFT SPAN, NOT SHRINKING WITH THE SPACING",
          "5": "NEGATIVE ALONG THE TRANSLATIONS ONLY, SHRINKING WITH THE SPACING", "5a": "NEGATIVE WITHIN THE SOFT SPAN, NOT PASSED AS A TRANSLATION",
          "6": "CUT", "7": "NO NEGATIVE MODE BEYOND THE SIX, CONVERGED", "8": "NOT CONVERGED AT CAP", "9": "no label"}
GATE = {"4": "FAILS", "4a": "FAILS", "5": "PASSES", "7": "PASSES"}
write_json = RAD.write_json
jsonable = RAD.jsonable


# ----------------------------------------------------------------------------- the tangent basis (numba)

@njit(cache=True)
def _tan_shift(q, u, eps, x):
    """x = q + eps B u at the interior nodes (u flat, three tangent coordinates per interior node in C order); the
    faces of x are left as they are."""
    N = q.shape[0]
    ni = N - 2
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            for k in range(1, N - 1):
                n = 3 * (((i - 1) * ni + (j - 1)) * ni + (k - 1))
                w = q[i, j, k, 0]
                a = q[i, j, k, 1]
                b = q[i, j, k, 2]
                c = q[i, j, k, 3]
                u1 = eps * u[n]
                u2 = eps * u[n + 1]
                u3 = eps * u[n + 2]
                x[i, j, k, 0] = w - a * u1 - b * u2 - c * u3
                x[i, j, k, 1] = a + w * u1 - c * u2 + b * u3
                x[i, j, k, 2] = b + c * u1 + w * u2 - a * u3
                x[i, j, k, 3] = c - b * u1 + a * u2 + w * u3


@njit(cache=True)
def _tan_acc(q, g, coef, out):
    """out[n, a] += coef (q_n e_a) . g_n at the interior nodes (out flat)."""
    N = q.shape[0]
    ni = N - 2
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            for k in range(1, N - 1):
                n = 3 * (((i - 1) * ni + (j - 1)) * ni + (k - 1))
                w = q[i, j, k, 0]
                a = q[i, j, k, 1]
                b = q[i, j, k, 2]
                c = q[i, j, k, 3]
                g0 = g[i, j, k, 0]
                g1 = g[i, j, k, 1]
                g2 = g[i, j, k, 2]
                g3 = g[i, j, k, 3]
                out[n] += coef * (-a * g0 + w * g1 + c * g2 - b * g3)
                out[n + 1] += coef * (-b * g0 - c * g1 + w * g2 + a * g3)
                out[n + 2] += coef * (-c * g0 + b * g1 - a * g2 + w * g3)


def tan_of(q, w_full):
    """The tangent coordinates (q e_a) . w of a full four-component field w (the interior nodes)."""
    out = np.zeros(3 * (q.shape[0] - 2) ** 3)
    _tan_acc(np.ascontiguousarray(q), np.ascontiguousarray(w_full, dtype=np.float64), 1.0, out)
    return out


def full_of_interior(N, w_int):
    w = np.zeros((N, N, N, 4))
    w[1:-1, 1:-1, 1:-1] = w_int
    return w


# ----------------------------------------------------------------------------- the operator

class Op:
    """The standard form of (10) at the end field q (N, N, N, 4, unit quaternions, faces at the vacuum). Vectors are
    flat arrays of 3 (N - 2)^3 tangent coordinates. raw: the failing input of H2 (the energy on q + eps v without the
    normalization, its plain gradient); metric: the factor of A h^3 in G (2; 1 is the failing input of H1); shift: a
    rank-one shift (vector, value) of the products (control H5 only)."""

    def __init__(self, q, half=EN.HALF, raw=False, metric=2.0, shift=None):
        q = np.ascontiguousarray(q, dtype=np.float64)
        self.N = N = q.shape[0]
        self.q = q
        self.half = float(half)
        self.lat = EN.Lattice(N, half)
        self.h = self.lat.h
        self.x = self.lat.x
        self.ni = N - 2
        self.nn = self.ni ** 3
        self.n = 3 * self.nn
        self.metric = float(metric)
        self.scale = 1.0 / (self.metric * A * self.h ** 3)
        self.raw = bool(raw)
        self.shift = shift
        self.products = 0
        self._x = q.copy()
        k = np.arange(1, self.ni + 1)
        mu = 4.0 * np.sin(np.pi * k / (2.0 * (N - 1))) ** 2 / self.h ** 2
        self.lam = mu[:, None, None] + mu[None, :, None] + mu[None, None, :] + MB ** 2

    def _grad(self):
        if self.raw:
            self.lat.evaluate(self._x, normalize=False)
            return self.lat.gr
        self.lat.evaluate(self._x)
        return self.lat.gp

    def apply_one(self, u, delta=DELTA, out=None):
        u = np.ascontiguousarray(u, dtype=np.float64)
        out = np.zeros(self.n) if out is None else out
        out[:] = 0.0
        umax = float(np.abs(u).max())
        if umax == 0.0:
            return out
        eps = delta / umax
        c = self.scale / (2.0 * eps)
        _tan_shift(self.q, u, eps, self._x)
        _tan_acc(self.q, self._grad(), c, out)
        _tan_shift(self.q, u, -eps, self._x)
        _tan_acc(self.q, self._grad(), -c, out)
        if self.shift is not None:
            v, val = self.shift
            out += val * v * float(v @ u)
        self.products += 1
        if not np.all(np.isfinite(out)):
            raise HE64.NonFinite("a product held a non-finite value")
        return out

    def apply_block(self, U):
        U = np.asarray(U, float)
        if U.ndim == 1:
            return self.apply_one(U)
        out = np.empty_like(U)
        col = np.empty(self.n)
        w = np.empty(self.n)
        for j in range(U.shape[1]):
            col[:] = U[:, j]
            out[:, j] = self.apply_one(col, out=w)
        return out

    def precond_one(self, r, out=None):
        s = np.asarray(r, float).reshape(self.ni, self.ni, self.ni, 3)
        s = sfft.dstn(s, type=1, axes=(0, 1, 2), norm="ortho", workers=1)
        s /= self.lam[..., None]
        s = sfft.dstn(s, type=1, axes=(0, 1, 2), norm="ortho", workers=1)
        out = np.empty(self.n) if out is None else out
        out[:] = s.reshape(-1)
        return out

    def precond_block(self, R):
        R = np.asarray(R, float)
        if R.ndim == 1:
            return self.precond_one(R)
        out = np.empty_like(R)
        for j in range(R.shape[1]):
            out[:, j] = self.precond_one(R[:, j])
        return out

    def quotient(self, u, delta=DELTA):
        u = np.asarray(u, float)
        return float(u @ self.apply_one(u, delta) / (u @ u))

    def gradient(self):
        """The projected gradient at the end (full array copy) and its tangent coordinates."""
        self.lat.evaluate(self.q)
        g = self.lat.gp.copy()
        return g, tan_of(self.q, g)


# ----------------------------------------------------------------------------- reference vectors, spans, classes

def central_d(q, h):
    return [(q[2:, 1:-1, 1:-1] - q[:-2, 1:-1, 1:-1]) / (2 * h), (q[1:-1, 2:, 1:-1] - q[1:-1, :-2, 1:-1]) / (2 * h),
            (q[1:-1, 1:-1, 2:] - q[1:-1, 1:-1, :-2]) / (2 * h)]


def iso_gen(v, a):
    """T_a v = (0, e_a x vvec) on the last axis."""
    out = np.zeros_like(v)
    b, c = ((1, 2), (2, 0), (0, 1))[a]
    out[..., 1 + b] = -v[..., 1 + c]
    out[..., 1 + c] = v[..., 1 + b]
    return out


def references(op, center):
    """t_i, r_a, s_k in tangent coordinates."""
    q, h, N = op.q, op.h, op.N
    d = central_d(q, h)
    t = [tan_of(q, full_of_interior(N, di)) for di in d]
    r = [tan_of(q, iso_gen(q, a)) for a in range(3)]
    xi = op.x[1:-1]
    P = [(xi - center[0])[:, None, None, None], (xi - center[1])[None, :, None, None], (xi - center[2])[None, None, :, None]]
    s = []
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        s.append(tan_of(q, full_of_interior(N, P[a] * d[b] - P[b] * d[a])))
    return t, r, s


class Spans:
    """Orthonormal bases of the translation and isorotation spans (and, on a deformed end, of the rotation span made
    orthogonal to the isorotations) in the standard form, where G is the Euclidean product. metric_free: the failing
    input of H4 (the spans orthonormalized without G, which is a multiple of the identity in these coordinates)."""

    def __init__(self, t, r, s=None, metric_free=False):
        self.Qt = np.linalg.qr(np.stack(t, 1))[0]
        self.Qr = np.linalg.qr(np.stack(r, 1))[0]
        self.deformed = s is not None
        if self.deformed:
            S = np.stack(s, 1)
            S = S - self.Qr @ (self.Qr.T @ S)
            self.Qs = np.linalg.qr(S)[0]
        else:
            self.Qs = None
        allv = list(t) + list(r) + (list(s) if s is not None else [])
        self.Qsoft = np.linalg.qr(np.stack(allv, 1))[0]
        self.cos_tr = [float(c) for c in np.linalg.svd(self.Qt.T @ self.Qr, compute_uv=False)]
        self.cos_sr = ([float(c) for c in np.linalg.svd(np.linalg.qr(np.stack(s, 1))[0].T @ self.Qr, compute_uv=False)] if s is not None else None)

    def overlaps(self, u):
        u = np.asarray(u, float) / np.linalg.norm(u)
        ot = float(np.sum((self.Qt.T @ u) ** 2))
        orr = float(np.sum((self.Qr.T @ u) ** 2))
        os_ = float(np.sum((self.Qs.T @ u) ** 2)) if self.deformed else 0.0
        return ot, orr, os_

    def perp(self, u):
        u = np.asarray(u, float)
        return u - self.Qsoft @ (self.Qsoft.T @ u)


def classify(o_t, o_r, o_s=0.0, deformed=False):
    if o_t >= CLASS_BAR:
        return TRANS
    if o_r >= CLASS_BAR:
        return ISO
    if deformed and o_s >= CLASS_BAR:
        return ROT
    return OTHER


def smooth_random(op, rng, sigma=3.0):
    f = rng.standard_normal((op.N, op.N, op.N, 3))
    for c in range(3):
        f[..., c] = ndimage.gaussian_filter(f[..., c], sigma, mode="constant")
    return np.ascontiguousarray(f[1:-1, 1:-1, 1:-1]).reshape(-1)


# ----------------------------------------------------------------------------- H3, H4

def h3_products(op, t, log, fail=True):
    rng = np.random.default_rng(SEED_H3)
    vecs = {"white0": rng.standard_normal(op.n), "white1": rng.standard_normal(op.n), "smooth0": smooth_random(op, rng),
            "smooth1": smooth_random(op, rng)}
    for i, ti in enumerate(t):
        vecs["t" + "xyz"[i]] = np.asarray(ti, float).copy()
    for k in vecs:
        vecs[k] = vecs[k] / np.linalg.norm(vecs[k])
    names = list(vecs)
    steps = list(H3_STEPS) + ([H3_FAIL] if fail else [])
    Hv, R, asym = {}, {}, {}
    p0 = op.products
    for d in steps:
        Hv[d] = {k: op.apply_one(vecs[k], d).copy() for k in names}
        Mx = np.array([[vecs[a] @ Hv[d][b] for b in names] for a in names])
        R[d] = {k: float(Mx[i, i]) for i, k in enumerate(names)}
        asym[d] = dict(all=float(np.abs(Mx - Mx.T).max()), trans=float(np.abs(Mx[4:, 4:] - Mx[4:, 4:].T).max()))
        log(f"H3 step {d:g}: asymmetry {asym[d]['all']:.2e}; quotients " + ", ".join(f"{k} {R[d][k]:.7g}" for k in names))
    tn = ("tx", "ty", "tz")
    sm = ("smooth0", "smooth1", "tx", "ty", "tz")

    def floor(dc, d1, d2):
        vals = []
        for k in tn:
            vals += [abs(R[dc][k] - R[d1][k]), abs(R[dc][k] - R[d2][k])]
        vals.append(asym[dc]["trans"])
        return float(max(vals))

    def noise(da, db):
        return float(max(np.linalg.norm(Hv[da][k] - Hv[db][k]) for k in sm))

    phi = floor(1e-6, 1e-5, 1e-7)
    nu = noise(1e-5, 1e-6)
    out = dict(phi=phi, nu=nu, met=bool(phi <= H3_BAR and nu <= H3_BAR), bar=H3_BAR, R={f"{d:g}": R[d] for d in steps}, asym={f"{d:g}": asym[d] for d in steps})
    if fail:
        pf = floor(H3_FAIL, 1e-5, 1e-7)
        nf = noise(1e-5, H3_FAIL)
        out["fail_input"] = dict(step=H3_FAIL, phi=pf, nu=nf, fails=bool(not (pf <= H3_BAR and nf <= H3_BAR)))
    out["products"] = op.products - p0
    log(f"H3: phi {phi:.3e} nu {nu:.3e} met {out['met']}" + (f"; step 1e-2: phi {out['fail_input']['phi']:.3e} nu {out['fail_input']['nu']:.3e}" if fail else ""))
    return out


def _lsq_perp(M, v):
    """v minus its least-squares fit on the columns of M (no orthonormal basis formed)."""
    c = np.linalg.lstsq(M, v, rcond=None)[0]
    return v - M @ c


def h4_classes(op, spans, log, t, r, s=None):
    """H4 on an end. The built vectors come from the RAW reference vectors, each made G-unit (in the standard form, unit):
    t^ = t_x / |t_x|, r^ = r_x / |r_x|, and on a deformed end s^ = s_x with its least-squares part on the raw r removed,
    normalized; w a smoothed random vector (generator 6907) with its least-squares part on all the raw reference vectors
    removed, normalized. The overlaps are read through the production projector (Spans). The plan's failing input (the
    spans orthonormalized without G) is recorded; it cannot fail here, since G is a multiple of the identity in these
    coordinates. An added failing input (not the plan's): the projector formed from the raw reference vectors without any
    orthonormalization, o = sum_i (v_i . u)^2."""
    rng = np.random.default_rng(SEED_H4)
    raw = list(t) + list(r) + (list(s) if s is not None and spans.deformed else [])
    Mraw = np.stack(raw, 1)
    w = _lsq_perp(Mraw, smooth_random(op, rng))
    w /= np.linalg.norm(w)
    built = [("translation", t[0] / np.linalg.norm(t[0]), TRANS), ("isorotation", r[0] / np.linalg.norm(r[0]), ISO)]
    if spans.deformed:
        s0 = _lsq_perp(np.stack(r, 1), np.asarray(s[0], float))
        built.append(("rotation", s0 / np.linalg.norm(s0), ROT))
    fam = {"translation": list(t), "isorotation": list(r), "rotation": list(s) if s is not None else []}
    cases = []
    ok = True
    sp2 = Spans(t, r, s if spans.deformed else None, metric_free=True)
    plan_fail = False
    add_fail = False
    for span, vec, cls in built:
        for o in H4_BUILT:
            u = np.sqrt(o) * vec + np.sqrt(1.0 - o) * w
            ot, orr, os_ = spans.overlaps(u)
            got = {"translation": ot, "isorotation": orr, "rotation": os_}[span]
            want = cls if o >= CLASS_BAR else OTHER
            c = classify(ot, orr, os_, spans.deformed)
            f1 = sp2.overlaps(u)
            g1 = {"translation": f1[0], "isorotation": f1[1], "rotation": f1[2]}[span]
            un = u / np.linalg.norm(u)
            g2 = float(sum((np.asarray(v, float) @ un) ** 2 for v in fam[span]))
            plan_fail |= abs(g1 - o) > H4_TOL
            add_fail |= abs(g2 - o) > H4_TOL
            cases.append(dict(span=span, built=o, o_t=ot, o_r=orr, o_s=os_, cls=c, expected=want, error=abs(got - o), plan_fail_overlap=g1,
                              raw_projector_overlap=g2))
            ok &= abs(got - o) <= H4_TOL and c == want
    out = dict(met=bool(ok), cases=cases, cos_tr=spans.cos_tr, cos_sr=spans.cos_sr,
               fail_input=dict(what="the spans orthonormalized without G (the plan's)", fails=bool(plan_fail),
                               reason="G = 2 A h^3 times the identity in the tangent coordinates: the same projector"),
               fail_input_added=dict(what="the projector of the raw reference vectors without orthonormalization (an addition, not the plan's)",
                                     fails=bool(add_fail)))
    log(f"H4: met {out['met']} classes {[c['cls'] for c in cases]} errors {[f'{c['error']:.1e}' for c in cases]}; plan's failing input fails "
        f"{plan_fail}; added failing input fails {add_fail}")
    return out


# ----------------------------------------------------------------------------- (11), (12), the gap

def gamma_terms(q, g, h, metric=2.0, halves="both"):
    """Equation (11) on the interior nodes: the three translation terms |g . D_i^2 q| / (t_i^T G t_i) and the three
    isorotation terms |g . T_a^2 q| / (r_a^T G r_a), G = metric A h^3 times the Euclidean product of the four components;
    q, g full arrays. halves: "both", or "translations" (a failing input of H6 (c))."""
    I = (slice(1, -1),) * 3
    qi, gi = q[I], g[I]
    tr = []
    for ax in range(3):
        sp = [slice(1, -1)] * 3
        sm = [slice(1, -1)] * 3
        sp[ax] = slice(2, None)
        sm[ax] = slice(0, -2)
        d1 = (q[tuple(sp)] - q[tuple(sm)]) / (2 * h)
        ti = d1 - (d1 * qi).sum(-1, keepdims=True) * qi
        d2 = (q[tuple(sp)] - 2 * qi + q[tuple(sm)]) / h ** 2
        tr.append(float(abs((gi * d2).sum()) / (metric * A * h ** 3 * (ti * ti).sum())))
    iso = []
    for a in range(3):
        ra = iso_gen(qi, a)
        iso.append(float(abs((gi * iso_gen(ra, a)).sum()) / (metric * A * h ** 3 * (ra * ra).sum())))
    val = max(tr) if halves == "translations" else max(tr + iso)
    return dict(translations=tr, isorotations=iso, gamma=val)


def weight_lower_bound(o_t, ratio):
    """Equation (12): the weight on the translations that a vector of weight o_t and residual over gap `ratio` is shown
    to have."""
    if ratio is None or not np.isfinite(ratio):
        return 0.0
    ang = np.arccos(np.sqrt(min(1.0, max(0.0, o_t)))) + np.arcsin(min(1.0, ratio))
    return 0.0 if ang >= np.pi / 2 else float(np.cos(ang) ** 2)


def gap_of(values, classes, idx, any_class=False):
    """The distance from values[idx] to the nearest value of another pair that is not TRANSLATION-LIKE (any_class: of
    any class, a failing input of H6 (a)). None where no such pair exists."""
    d = [abs(v - values[idx]) for j, (v, c) in enumerate(zip(values, classes)) if j != idx and (any_class or c != TRANS)]
    return min(d) if d else None


# ----------------------------------------------------------------------------- sizes, steps, labels

def is_negative(q1, q2, phi):
    return bool(q1 < -FLOOR * phi and q2 < -FLOOR * phi)


def beyond_six(rho1, rho2, phi, q1=None, q2=None, rule="projected"):
    """Test 4's condition for a negative vector; rule "raw" decides it on the raw quotient (the failing input of H5)."""
    if rule == "raw":
        return bool(q1 < -FLOOR * phi and q2 < -FLOOR * phi)
    return bool(rho1 < -FLOOR * phi and rho2 < -FLOOR * phi)


def negatives_of(u):
    return [v for v in u.get("negatives", []) if v.get("negative")]


def controls_ok(u):
    c = u.get("controls", {})
    return all(c.get(k) for k in ("H1", "H2", "H5"))


def unit_size(u, measure="mean", runs=("A", "B"), count="both"):
    """a_N of a unit record (amendment 1 section II), or None where it is NOT READ. measure "max" (the larger of the
    two steps), runs ("A",) and count "either" (a vector below the floor at one step counted) are failing inputs of
    H6 (d)."""
    if u is None or u.get("status") != "RAN" or not controls_ok(u) or not u.get("controls", {}).get("H6", True):
        return None
    if u.get("row_word") != ST.HEDGEHOG or not u.get("h3", {}).get("met") or not u.get("h4", {}).get("met"):
        return None
    rs = u.get("runs", {})
    if not all(rs.get(k, {}).get("end") == "CONVERGED" for k in ("A", "B")) or not u.get("agree"):
        return None
    if u.get("cut"):
        return None
    phi = u.get("h3", {}).get("phi", 0.0)
    if count == "either":
        neg = [v for v in u.get("negatives", []) if v["run"] in runs and (v["q1"] < -FLOOR * phi or v["q2"] < -FLOOR * phi)]
    else:
        neg = [v for v in negatives_of(u) if v["run"] in runs]
    if any(v.get("beyond") for v in negatives_of(u)):
        return None
    if not neg:
        return 0.0
    return float(max((max(-v["q1"], -v["q2"]) if measure == "max" else -0.5 * (v["q1"] + v["q2"])) for v in neg))


def step_word(ac, af, rho, phi_c, phi_f, gam=(0.0, 0.0), eps=(0.0, 0.0), wrong=None):
    """The step word of amendment 1 section II. wrong (H6 (e) only): no_margin, min_floor, no_zero_clause (a zero tested
    against the line without 10 phi_f), zero_is_down (any zero on the finer grid read as DOWN), no_gamma, no_eps,
    silence (the step words of the wrong rules of the table of part (e))."""
    if ac is None or af is None:
        return "NOT READ"
    fl = min(phi_c, phi_f) if wrong == "min_floor" else max(phi_c, phi_f)
    m = 10.0 * fl + (0.0 if wrong == "no_gamma" else gam[0] + gam[1]) + (0.0 if wrong == "no_eps" else eps[0] + eps[1])
    if wrong == "no_margin":
        m = 0.0
    if ac == 0.0 and af == 0.0:
        return "DOWN"
    if wrong == "zero_is_down" and af == 0.0:
        return "DOWN"
    if af > 0.0 and af <= rho * ac - m:
        return "DOWN"
    if af == 0.0:
        lim = 0.0 if wrong == "no_zero_clause" else 10.0 * phi_f
        if lim <= rho * ac - m:
            return "DOWN"
    if af > 0.0 and af >= rho * ac + m:
        return "UP"
    return "FLAT"


def steps_of_sizes(a, Ns=(72, 96, 144), phi=(0, 0, 0), gam=(0, 0, 0), eps=(0, 0, 0), wrong=None):
    """The two steps from the sizes on 72, 96, 144 nodes (None for NOT READ)."""
    if wrong == "silence" and any(v is None for v in a):
        return ("NOT READ", "NOT READ")
    out = []
    for c, f in ((0, 1), (1, 2)):
        if wrong == "rho_N":
            rho = Ns[c] / Ns[f]
        elif wrong == "rho_1":
            rho = 1.0
        else:
            rho = (Ns[c] - 1) / (Ns[f] - 1)
        out.append(step_word(a[c], a[f], rho, phi[c], phi[f], (gam[c], gam[f]), (eps[c], eps[f]), wrong=wrong))
    return tuple(out)


def plan5_conditions(u):
    """The conditions of test 5 as the plan wrote them, except the clause on the negative values: both runs CONVERGED
    and agreeing, the six-count met in both runs (nine on a deformed end), every OTHER of both runs above tau."""
    rs = u.get("runs", {})
    if not all(rs.get(k, {}).get("end") == "CONVERGED" for k in ("A", "B")) or not u.get("agree"):
        return False, "runs not converged and agreeing"
    nsoft = 9 if u.get("row_word") == ST.DEFORMED else 6
    for k in ("A", "B"):
        pairs = sorted(rs[k]["pairs"], key=lambda p: p["theta"])
        cls = [p.get("cls") for p in pairs]
        if len(cls) < nsoft + 1:
            return False, f"run {k}: fewer than {nsoft + 1} pairs"
        first = cls[:nsoft]
        counts = {c: first.count(c) for c in SOFT}
        want = {TRANS: 3, ISO: 3, ROT: 3 if nsoft == 9 else 0}
        if counts != want or cls[nsoft] != OTHER:
            return False, f"six-count not met in run {k}: {cls}"
        if any(p["theta"] <= TAU for p in pairs if p.get("cls") == OTHER):
            return False, f"an OTHER at or below tau in run {k}"
    return True, "met"


def unit_label(u, steps=None, wrong=None):
    """The label of a Hessian unit by the first test that holds (section 6 with amendment 1 section III), the gate word
    and the reasons. steps: dict(into=the step into the unit's grid or None, s1=72 to 96, s2=96 to 144). wrong (H6 (f)
    only): "any" ("any" in place of "every" in test 5), "5_before_4a", "class_in_4a"."""
    steps = steps or {}
    r = dict(test=None, label=None, gate=None, reasons=[])

    def give(t, *why):
        r.update(test=t, label=LABELS[t], gate=GATE.get(t))
        r["reasons"] += list(why)
        return r

    if u is None:
        return give("1", "no end file")
    if u.get("status") == "NOT RUN" or not controls_ok(u) or u.get("row_word") not in (ST.HEDGEHOG, ST.DEFORMED) or u.get("cut_before_first_product"):
        return give("1", u.get("not_run_reason") or "a control not met or the end not at rest")
    if u.get("status") == "ABNORMAL" and not u.get("h3"):
        return give("9", u.get("abnormal") or "abnormal before H3")
    if not u.get("h3", {}).get("met"):
        return give("2", "H3 not met")
    neg = negatives_of(u)
    h4 = bool(u.get("h4", {}).get("met"))
    is_rd = u.get("kind") == "RD"
    grid = u.get("N")
    if not h4 and neg:
        return give("3", "H4 not met with a negative vector")
    if h4:
        if any(v.get("beyond") for v in neg):
            return give("4", "a negative vector with rho_perp below -10 phi")
        if neg and not u.get("controls", {}).get("H6"):
            return give("4n", "H6 not met")

        def t4a():
            ok = (not is_rd) and grid in (96, 144) and bool(neg) and steps.get("into") == "UP"
            if wrong == "class_in_4a":
                ok = ok and any(v.get("o_t", 0.0) >= CLASS_BAR for v in neg)
            return ok

        def t5():
            p5, why = plan5_conditions(u)
            if not (p5 and neg):
                return None
            if is_rd:
                return give("5a", "two grids, another lattice position")
            clean = [bool(v.get("clean")) for v in neg]
            good_w = any(clean) if wrong == "any" else all(clean)
            down = steps.get("s1") == "DOWN" and steps.get("s2") == "DOWN"
            if good_w and down:
                return give("5", "every negative vector a CLEAN TRANSLATION; both steps DOWN")
            why5 = []
            if not all(clean):
                why5.append("weight: " + ", ".join(f"o_t^- {v.get('ot_lower', 0):.5f}" for v in neg if not v.get("clean")))
            if not down:
                why5.append(f"steps: {steps.get('s1')}, {steps.get('s2')}")
            return give("5a", *why5)

        if wrong == "5_before_4a":
            res = t5()
            if res is not None:
                return res
            if t4a():
                return give("4a", f"step into {grid} UP")
        else:
            if t4a():
                return give("4a", f"step into {grid} UP")
            res = t5()
            if res is not None:
                return res
    if u.get("cut"):
        return give("6", "the wall cap")
    if h4:
        p5, why = plan5_conditions(u)
        phi = u.get("h3", {}).get("phi", 0.0)
        below_ritz = any(p["theta"] < -FLOOR * phi for rr in u.get("runs", {}).values() for p in rr.get("pairs", []))
        below_any = any(v["q1"] < -FLOOR * phi or v["q2"] < -FLOOR * phi for v in u.get("negatives", []))
        if p5 and not neg and not below_ritz and not below_any:
            return give("7", "both runs converged and agreeing, the six-count met, no value below -10 phi")
        if p5 and not neg:
            return give("9", "a fresh Ritz value or a recomputed quotient below -10 phi at one step only")
    if any(rr.get("end") == "CAPPED" for rr in u.get("runs", {}).values()):
        return give("8", "a run at its cap")
    p5, why = plan5_conditions(u) if h4 else (False, "H4 not met")
    return give("9", why)


def unit_extras(u):
    """phi, gamma, eps of a unit for the margins (None where the unit did not run)."""
    if u is None or u.get("status") != "RAN":
        return None, None, None
    return u.get("h3", {}).get("phi"), u.get("gamma", {}).get("gamma"), u.get("eps_N")


def task_labels(units):
    """units: {unit id: end record or None}. The sizes, the steps and the labels of every unit (one function of the
    end files, applied after the rows; amendment 1 sections II and III)."""
    sizes = {}
    ex = {}
    for N in (72, 96, 144):
        u = units.get(f"HE-RH-{N}")
        sizes[N] = unit_size(u)
        ex[N] = unit_extras(u)
    a = [sizes[72], sizes[96], sizes[144]]
    phi = [ex[N][0] if ex[N][0] is not None else 0.0 for N in (72, 96, 144)]
    gam = [ex[N][1] if ex[N][1] is not None else 0.0 for N in (72, 96, 144)]
    eps = [ex[N][2] if ex[N][2] is not None else 0.0 for N in (72, 96, 144)]
    s1, s2 = steps_of_sizes(a, phi=phi, gam=gam, eps=eps)
    orders = []
    for (c, f) in ((0, 1), (1, 2)):
        if a[c] and a[f]:
            hc, hf = 10.0 / ((72, 96, 144)[c] - 1), 10.0 / ((72, 96, 144)[f] - 1)
            orders.append(float(np.log(a[c] / a[f]) / np.log(hc / hf)))
        else:
            orders.append(None)
    out = dict(sizes={str(k): v for k, v in sizes.items()}, steps=dict(s1=s1, s2=s2), observed_orders=orders, units={})
    for uid, u in units.items():
        N = UNITS[uid]["N"]
        into = None if N == 72 else (s1 if N == 96 else s2)
        out["units"][uid] = unit_label(u, dict(into=into, s1=s1, s2=s2))
    return out


def task_word(rh96, rh144, lab96, lab144, pair96=None, pair144=None):
    """The stability word of the task (section 6 and amendment 1 section III) from the relaxation end records of RH-96
    and RH-144, the labels of their Hessian units and the pair words."""
    def state(rh, lab, N):
        if rh is None or rh.get("row_word") != ST.HEDGEHOG:
            if rh is not None and rh.get("row_word") == ST.DEFORMED:
                return "X", f"NOT A HEDGEHOG AT {N}"
            return "X", f"END NOT AT REST AT {N} ({(rh or {}).get('end')})"
        g = (lab or {}).get("gate")
        return ("P" if g == "PASSES" else "F" if g == "FAILS" else "U"), (lab or {}).get("label")

    s96, w96 = state(rh96, lab96, 96)
    s144, w144 = state(rh144, lab144, 144)
    out = dict(state96=s96, state144=s144, word=None, line=None)
    if s96 == "X":
        out["line"] = w96
    elif s144 == "X":
        out["line"] = w144
    elif (s96, s144) == ("P", "P"):
        out["word"] = "STABLE ON TWO GRIDS"
    elif (s96, s144) == ("F", "F"):
        out["word"] = "NOT STABLE ON TWO GRIDS"
    elif {s96, s144} == {"P", "F"}:
        out["word"] = "GRIDS DISAGREE"
    elif s144 == "U" and s96 in ("P", "F"):
        out["line"] = f"{'PASSES' if s96 == 'P' else 'FAILS'} AT 96 ONLY (label at 144: {w144})"
    elif s96 == "U" and s144 in ("P", "F"):
        out["line"] = f"{'PASSES' if s144 == 'P' else 'FAILS'} AT 144 ONLY (label at 96: {w96})"
    else:
        out["line"] = f"labels: 96 {w96}; 144 {w144}"
    for N, pw in ((96, pair96), (144, pair144)):
        if pw == ST.LOWER:
            out["word"] = None
            out["line"] = f"a lower state than the hedgehog at {N}" + (f"; {out['line']}" if out["line"] else "")
    return out


# ----------------------------------------------------------------------------- a Hessian unit

def load_end_field(relax_dir, N):
    with np.load(Path(relax_dir) / "cont" / "end.npz", allow_pickle=False) as d:
        x = np.array(d["x"], float)
    q = np.zeros((N, N, N, 4))
    q[..., 0] = 1.0
    q[1:-1, 1:-1, 1:-1] = x.reshape(N - 2, N - 2, N - 2, 4)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q, x


def control_met(cid, ctrl_dir=None):
    f = (KDIR / "controls" if ctrl_dir is None else Path(ctrl_dir)) / cid / "result.json"
    if not f.exists():
        return None
    return bool(json.loads(f.read_text()).get("met"))


class ParentGuard:
    """The guard of run B: a power warning (the optional hook) or the death of the unit's main process."""

    def __init__(self, ppid, power):
        self.ppid = ppid
        self.power = power

    def wrap_up(self):
        if os.getppid() != self.ppid:
            return True
        if self.power is not None:
            try:
                return bool(self.power.wrap_up())
            except Exception:  # noqa: BLE001
                return False
        return False


def start_block(op, seed, refs=()):
    rng = np.random.default_rng(seed)
    cols = [np.asarray(r, float) for r in refs]
    while len(cols) < BLOCK:
        cols.append(rng.standard_normal(op.n))
    X = np.stack(cols, 1)
    return np.linalg.qr(X)[0]


def run_one(op, tag, refs, work, deadline, log, guard, caps):
    seed = SEED_A if tag == "A" else SEED_B
    X0 = start_block(op, seed, refs if tag == "A" else ())
    st, X, lam = HE64.run_solver(op, X0, Path(work) / f"run{tag}", caps["tau"], log, deadline=deadline, guard=guard, cap_iter=caps["iter"],
                                 cap_prod=caps["prod"], chunk=caps["chunk"], npairs=NPAIRS, tag=f"run {tag}")
    return st, X


def unit_decision(uid, spec, rows_dir, ctrl_dir):
    """The rule of section 6 at the start of a unit: (run, reason, relaxation record, pair word)."""
    rf = Path(rows_dir) / spec["relax"] / "end.json"
    if not rf.exists():
        return False, "the relaxation has no end file", None, None
    rec = json.loads(rf.read_text())
    pw = None
    if spec["kind"] == "RD":
        pf = Path(rows_dir) / spec["pair"] / "end.json"
        if not pf.exists():
            return False, "the pair's relaxation has no end file", rec, None
        pw = ST.pair_word(json.loads(pf.read_text()), rec)
    states = RAD.control_states(KDIR if ctrl_dir is None else Path(ctrl_dir).parent)
    allowed, why = RAD.hessian_allowed(states)
    if not allowed:
        return False, why, rec, pw
    if rec.get("row_word") not in (ST.HEDGEHOG, ST.DEFORMED):
        return False, f"end not at rest ({rec.get('end')}, row word {rec.get('row_word')})", rec, pw
    if pw == ST.SAME:
        return False, "the pair word is SAME HEDGEHOG", rec, pw
    return True, None, rec, pw


def run_unit(uid, out, spec=None, rows_dir=None, ctrl_dir=None, deadline=None, caps=None, guard="default", half=EN.HALF, side_by_side=True):
    """One Hessian unit, resumable from out/. out/end.json is written at the end whatever happened (atomic), except on a
    power warning (exit 75, the state on disk)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ef = out / "end.json"
    if ef.exists():
        print("already ended:", json.loads(ef.read_text()).get("status"))
        return json.loads(ef.read_text())
    log = ST.make_logger(out / "log.txt")
    spec = dict(UNITS[uid]) if spec is None else spec
    rows_dir = KDIR / "rows" if rows_dir is None else Path(rows_dir)
    deadline = ST.cap_epoch() if deadline is None else deadline
    caps = dict(iter=CAP_ITER, prod=CAP_PROD, chunk=CHUNK, tau=TAU) if caps is None else caps
    N = spec["N"]
    base = dict(id=uid, N=N, kind=spec["kind"], relax=spec["relax"], h=EN.h_of(N, half), tau=caps["tau"], caps=caps, block=BLOCK, pairs=NPAIRS,
                delta=DELTA)
    ctx = {}

    def finish(d):
        d = dict(base, **d)
        d["finished"] = time.time()
        d["peak_rss_gb"] = ST.peak_rss_gb()
        write_json(ef, d)
        log(f"END {d.get('status')} {d.get('not_run_reason') or ''}")
        return d

    run, why, rec, pw = unit_decision(uid, spec, rows_dir, ctrl_dir)
    base.update(row_end=(rec or {}).get("end"), row_word=(rec or {}).get("row_word"), pair_word=pw,
                controls={k: control_met(k, ctrl_dir) for k in ("H1", "H2", "H5", "H6")})
    if not run:
        return finish(dict(status="NOT RUN", not_run_reason=why, node_evals=0))
    began = out / "products_began.json"
    if time.time() >= deadline and not began.exists():
        return finish(dict(status="NOT RUN", not_run_reason="cut before the first product", cut_before_first_product=True, node_evals=0))
    guard = ST64.power_guard(log) if guard == "default" else guard
    op = None
    try:
        q, x = load_end_field(rows_dir / spec["relax"], N)
        op = Op(q, half)
        E0 = float(op.lat.evaluate(q))
        base["E_check"] = dict(E_code=E0, E_record=rec.get("E"), equal=bool(abs(E0 - rec.get("E", np.nan)) <= 1e-9 * abs(E0)))
        if not base["E_check"]["equal"]:
            return finish(dict(status="ABNORMAL", abnormal="the stored end does not match its record", node_evals=N ** 3))
        deformed = rec.get("row_word") == ST.DEFORMED
        c, rE, _ = EN.centroid_rE(q, op.x, op.h)
        t, r, s = references(op, c)
        spans = Spans(t, r, s if deformed else None)
        g4, gt = op.gradient()
        gam = gamma_terms(q, g4, op.h)
        node = np.round((c + half) / op.h) * op.h - half
        base.update(E0=E0, centroid=c.tolist(), r_E=rE, centroid_offset_spacings=((c - node) / op.h).tolist(), cos_tr=spans.cos_tr, cos_sr=spans.cos_sr,
                    g_Ginv=float(np.linalg.norm(gt) / np.sqrt(2.0 * A * op.h ** 3)), gamma=gam,
                    iso_values=[float(-(g4 * iso_gen(iso_gen(q, a), a))[1:-1, 1:-1, 1:-1].sum() / (2 * A * op.h ** 3 * (iso_gen(q, a)[1:-1, 1:-1, 1:-1] ** 2).sum()))
                                for a in range(3)])
        # H3 and H4 on the end, before the runs
        h3_f = out / "h3.json"
        if h3_f.exists():
            h3 = json.loads(h3_f.read_text())
        else:
            if time.time() >= deadline and not began.exists():
                return finish(dict(status="NOT RUN", not_run_reason="cut before the first product", cut_before_first_product=True, node_evals=N ** 3))
            write_json(began, dict(at=time.time()))
            h3 = h3_products(op, t, log)
            write_json(h3_f, h3)
        ctx["h3"] = h3
        if not h3["met"]:
            return finish(dict(status="RAN", h3=h3, runs={}, negatives=[], node_evals=evals(op, N)))
        h4_f = out / "h4.json"
        if h4_f.exists():
            h4 = json.loads(h4_f.read_text())
        else:
            h4 = h4_classes(op, spans, log, t, r, s if deformed else None)
            write_json(h4_f, h4)
        ctx["h4"] = h4
        refs = t + r + s
        # run B as a second process, run A here
        procB = None
        if side_by_side:
            write_json(out / "b_spec.json", dict(relax_dir=str(rows_dir / spec["relax"]), N=N, half=half, caps=caps, deadline=deadline))
            procB = spawn_B(uid, out, log)
        stA, XA = run_one(op, "A", refs, out, deadline, log, guard, caps)
        if side_by_side:
            rc = procB.wait()
            if rc == 75:
                log("run B stopped on a power warning or the main process: exit 75")
                sys.exit(75)
            if rc != 0:
                raise RuntimeError(f"run B exited with code {rc}")
            ck = HE64.load_ckpt(out / "runB")
            XB, stB = ck if ck is not None else (None, None)
        else:
            stB, XB = run_one(op, "B", refs, out, deadline, log, guard, caps)
        runs = {"A": (stA, XA), "B": (stB, XB)}
        cut = any((st or {}).get("end") == "CUT" for st, X in runs.values())
        return finish(post_runs(op, spans, runs, h3, h4, deformed, out, log, base, cut, N, b_external=side_by_side))
    except SystemExit:
        raise
    except HE64.PowerWrap:
        log("power warning at a checkpoint boundary: exit 75")
        sys.exit(75)
    except Exception as e:  # noqa: BLE001
        import traceback
        log(f"error: {type(e).__name__}: {e}")
        return finish(dict(status="ABNORMAL", abnormal=f"{type(e).__name__}: {e}", traceback=traceback.format_exc(), h3=ctx.get("h3"),
                           h4=ctx.get("h4"), node_evals=evals(op, N) if op is not None else 0))


def evals(op, N):
    return float(2 * op.products * N ** 3 + 3 * N ** 3)


B_WAIT = 3600.0  # the longest wait on a run B left by an earlier main process (it stops at its next chunk boundary)


def proc_start(pid):
    """The start time of process pid as the system reports it (None if there is no such process): with the pid it names
    one process, so a reused pid number is not taken for it."""
    try:
        r = subprocess.run(["ps", "-o", "lstart=", "-p", str(int(pid))], capture_output=True, text=True, timeout=30)
        t = r.stdout.strip()
        return t or None
    except Exception:  # noqa: BLE001
        return None


def spawn_B(uid, out, log):
    pidf = Path(out) / "runB_pid.json"
    if pidf.exists():
        old = json.loads(pidf.read_text())
        t0 = time.time()
        while old.get("pid") and old.get("start") and proc_start(old["pid"]) == old["start"]:
            if time.time() - t0 > B_WAIT:
                raise RuntimeError(f"run B of an earlier main process (pid {old['pid']}) still runs after {B_WAIT:.0f} s")
            log(f"run B of an earlier main process (pid {old['pid']}) is still running; waiting for it")
            time.sleep(30)
    p = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "--row", uid, "--out", str(out), "--run-b"],
                         stdout=open(Path(out) / "runB_stdout.txt", "a"), stderr=subprocess.STDOUT)
    write_json(pidf, dict(pid=p.pid, start=proc_start(p.pid), at=time.time()))
    log(f"run B started as pid {p.pid}")
    return p


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def run_B_process(uid, out):
    """The second process of a unit: run B on the same end (out/b_spec.json, written by the unit's main process),
    resumable from out/runB."""
    out = Path(out)
    log = ST.make_logger(out / "runB_log.txt")
    b = json.loads((out / "b_spec.json").read_text())
    q, _ = load_end_field(Path(b["relax_dir"]), int(b["N"]))
    op = Op(q, float(b["half"]))
    guard = ParentGuard(os.getppid(), ST64.power_guard(log))
    try:
        run_one(op, "B", (), out, float(b["deadline"]), log, guard, b["caps"])
    except HE64.PowerWrap:
        sys.exit(75)


def post_runs(op, spans, runs, h3, h4, deformed, out, log, base, cut, N, b_external=True):
    """The reads after the runs: per run the lowest 10 pairs with their classes; per negative vector the quotients at two
    steps, rho_perp at two steps, the weights, the residual, the gap, o_t^-, g^T v. Resumable (vectors.json)."""
    phi = h3["phi"]
    vf = Path(out) / "vectors.json"
    vec = json.loads(vf.read_text()) if vf.exists() else {}
    g4, gt = op.gradient()
    sG = np.sqrt(2.0 * A * op.h ** 3)
    run_out = {}
    negatives = []
    eps_N = 0.0
    for tag, (st, X) in runs.items():
        if st is None:
            run_out[tag] = dict(end="ABNORMAL", abnormal="no state")
            continue
        chk = st.get("check")
        pairs = []
        for p in (chk["pairs"] if chk else []):
            u = X[:, p["index"]] / np.linalg.norm(X[:, p["index"]])
            ot, orr, os_ = spans.overlaps(u)
            cls = classify(ot, orr, os_, deformed) if h4["met"] else None
            pairs.append(dict(index=p["index"], ritz=p["ritz"], theta=p["theta"], resid=p["resid"], o_t=ot, o_r=orr, o_s=os_, cls=cls))
            eps_N = max(eps_N, p["resid"])
        thetas = [pp["theta"] for pp in pairs]
        classes = [pp["cls"] for pp in pairs]
        for i, pp in enumerate(pairs):
            if pp["theta"] >= -FLOOR * phi:
                continue
            key = f"{tag}{pp['index']}"
            if key not in vec:
                u = X[:, pp["index"]] / np.linalg.norm(X[:, pp["index"]])
                q1 = op.quotient(u, DELTA)
                q2 = op.quotient(u, DELTA2)
                up = spans.perp(u)
                rho1 = op.quotient(up, DELTA)
                rho2 = op.quotient(up, DELTA2)
                vec[key] = dict(q1=q1, q2=q2, rho1=rho1, rho2=rho2, perp_norm=float(np.linalg.norm(up)), gTv=float(gt @ u / sG))
                write_json(vf, vec)
            v = dict(vec[key])
            gap = gap_of(thetas, classes, i) if h4["met"] else None
            ratio = (pp["resid"] / gap) if gap else None
            olow = weight_lower_bound(pp["o_t"], ratio) if gap else 0.0
            neg = is_negative(v["q1"], v["q2"], phi)
            v.update(run=tag, index=pp["index"], theta=pp["theta"], negative=neg, value=0.5 * (v["q1"] + v["q2"]),
                     beyond=bool(neg and beyond_six(v["rho1"], v["rho2"], phi)), o_t=pp["o_t"], o_r=pp["o_r"], o_s=pp["o_s"], cls=pp["cls"],
                     resid=pp["resid"], gap=gap, ratio=ratio, ot_lower=olow, clean=bool(olow >= CLEAN_BAR),
                     gTv_over_w2=abs(v["gTv"]) / abs(v["q1"]) if v["q1"] != 0 else None)
            negatives.append(v)
        run_out[tag] = dict(end=st.get("end"), iterations=st.get("iterations"), solver_products=st.get("solver_products"),
                            check_products=st.get("check_products"), lowest=min(thetas) if thetas else None, pairs=pairs,
                            chunks=st.get("chunks"), abnormal=st.get("abnormal"), cut_reason=st.get("cut_reason"))
    lows = [r.get("lowest") for r in run_out.values()]
    both = len(lows) == 2 and None not in lows
    agree = bool(both and abs(lows[0] - lows[1]) <= 2 * TAU)
    ext = sum((r.get("solver_products") or 0) + (r.get("check_products") or 0) for k, r in run_out.items() if k == "B") if b_external else 0
    total_products = op.products + ext
    return dict(status="RAN", h3=h3, h4=h4, phi=phi, nu=h3["nu"], floor_10phi=FLOOR * phi, runs=run_out, agree=agree,
                agreement=abs(lows[0] - lows[1]) if both else None, cut=cut,
                negatives=negatives, eps_N=eps_N, products=total_products, node_evals=float(2 * total_products * N ** 3 + 3 * N ** 3))


def list_rows():
    out = []
    for uid in UNIT_ORDER:
        sp = UNITS[uid]
        N = sp["N"]
        deps = [sp["relax"]] + ([sp["pair"]] if sp["kind"] == "RD" else [])
        out.append({"id": uid, "cap_evals": float(2 * 2 * CAP_PROD * N ** 3), "cap_evals_per_run": float(2 * CAP_PROD * N ** 3),
                    "cap_evals_extra": float(2 * EXTRA_PRODUCTS * N ** 3), "mem_gb": 2 * HE_MEM_GB[N], "mem_gb_per_proc": HE_MEM_GB[N],
                    "procs": 2, "deps": deps, "kind": "hessian", "N": N,
                    "argv": [str(HERE / "m5_69_hessian.py"), "--row", uid, "--out", str(KDIR / "rows" / uid)]})
    return out


# ----------------------------------------------------------------------------- the timing unit's products

def timing_products(tag, out, N=144, nprod=20):
    """20 products at 144 nodes on the RH-144 seed (random directions, generator 6911 plus the tag); walls, counts and
    the peak resident memory only; nothing else is stored."""
    q = EN.hedgehog_seed(N)
    op = Op(q)
    rng = np.random.default_rng(SEED_TIMING + (0 if tag == "A" else 1))
    v = rng.standard_normal(op.n)
    w = np.empty(op.n)
    op.apply_one(v, out=w)  # compile and warm outside the clock
    op.precond_one(v)
    t0 = time.time()
    for _ in range(nprod):
        op.apply_one(v, out=w)
        v = rng.standard_normal(op.n)
    wall = time.time() - t0
    t1 = time.time()
    for _ in range(3):
        op.precond_one(v)
    d = dict(tag=tag, N=N, products=nprod, wall_s=wall, wall_per_product=wall / nprod, wall_per_node_eval=wall / (2 * nprod * N ** 3),
             wall_per_precond=(time.time() - t1) / 3, peak_rss_gb=ST.peak_rss_gb())
    write_json(Path(out) / f"products_{tag}.json", d)
    print(json.dumps(jsonable(d)), flush=True)
    return d


# ----------------------------------------------------------------------------- controls

next_try = RAD.next_try
finish_control = RAD.finish_control


def vacuum(N):
    q = np.zeros((N, N, N, 4))
    q[..., 0] = 1.0
    return q


def vacuum_levels(N, h):
    s1 = np.sin(np.pi / (2 * (N - 1))) ** 2
    s2 = np.sin(np.pi * 2 / (2 * (N - 1))) ** 2
    return MB ** 2 + 4.0 / h ** 2 * 3 * s1, MB ** 2 + 4.0 / h ** 2 * (2 * s1 + s2)


def control_H1(out, N=96, half=EN.HALF):
    """H1: q = 1 at 96 nodes, runs A and B (A from twelve random vectors of generator 6905, B from 6906): the lowest
    three 0.7851472 and the next 1.0811004 fm^-2 (equation (10)) to 1e-5 relative over the lowest 10 pairs, both runs
    CONVERGED. The failing input: the metric A h^3 in place of 2 A h^3 (run A again; every value doubled)."""
    n = next_try(out)
    work = Path(out) / f"try{n}"
    log = ST.make_logger(work / "log.txt")
    h = EN.h_of(N, half)
    l1, l2 = vacuum_levels(N, h)
    res = dict(id="H1", started=time.time(), N=N, closed_form=dict(lowest=l1, next=l2), plan_time=dict(lowest=0.7851472, next=1.0811004))
    runs = {}
    ok = True
    caps = dict(iter=CAP_ITER, prod=CAP_PROD, chunk=CHUNK, tau=TAU)
    for tag in ("A", "B"):
        op = Op(vacuum(N), half)
        st, X = run_one(op, tag, (), work, ST.cap_epoch(), log, None, caps)
        th = sorted(p["theta"] for p in st["check"]["pairs"]) if st.get("check") else []
        rel = [abs(t - (l1 if i < 3 else l2)) / (l1 if i < 3 else l2) for i, t in enumerate(th)]
        runs[tag] = dict(end=st["end"], iterations=st["iterations"], products=st["solver_products"], theta=th, resid=[p["resid"] for p in st["check"]["pairs"]],
                         max_rel=max(rel) if rel else None)
        ok &= st["end"] == "CONVERGED" and len(th) == NPAIRS and bool(rel) and max(rel) <= 1e-5
    res["runs"] = runs
    res["met"] = bool(ok)
    # the result file at once with the failing input pending (the Hessian units read met only); rewritten after it
    res.update(fail_input="pending", fail_input_fails=None, fail_input_as_plan_says=None)
    finish_control(out, n, res)
    opf = Op(vacuum(N), half, metric=1.0)
    stf, Xf = run_one(opf, "A", (), work / "fail", ST.cap_epoch(), log, None, caps)
    thf = sorted(p["theta"] for p in stf["check"]["pairs"]) if stf.get("check") else []
    res["fail_input"] = dict(what="the metric A h^3", end=stf["end"], theta=thf, ratio_lowest=thf[0] / l1 if thf else None)
    res["fail_input_fails"] = bool(not thf or abs(thf[0] - l1) / l1 > 1e-5)
    res["fail_input_as_plan_says"] = bool(thf and abs(thf[0] / l1 - 2.0) < 1e-4)
    res["fail_input_finished"] = time.time()
    log(f"H1: runs {[(k, v['end'], v['max_rel']) for k, v in runs.items()]}; failing input lowest {thf[:1]} against {l1}")
    return finish_control(out, n, res)


def dense_matrix(op):
    M = np.empty((op.n, op.n))
    e = np.zeros(op.n)
    for j in range(op.n):
        e[:] = 0.0
        e[j] = 1.0
        M[:, j] = op.apply_one(e)
    asym = float(np.abs(M - M.T).max() / np.abs(M).max())
    return 0.5 * (M + M.T), asym


def h2_fields(N, half, prof, center=(0.03, 0.02, 0.01)):
    pr, pf = prof
    return {"a": EN.set_faces(vacuum(N)), "b": EN.placed(N, pr, pf, center=center, half=half)}


def h2_run(work, N, half, prof, log, caps=None):
    caps = caps or dict(iter=CAP_ITER, prod=CAP_PROD, chunk=CHUNK, tau=TAU)
    d = {}
    for name, q in h2_fields(N, half, prof).items():
        op = Op(q, half)
        M, asym = dense_matrix(op)
        ev = np.linalg.eigvalsh(M)
        c, rE, _ = EN.centroid_rE(q, op.x, op.h)
        t, r, s = references(op, c)
        refs = [v for v in t + r + s if np.abs(v).max() > 0]
        rr = {}
        for tag in ("A", "B"):
            opr = Op(q, half)
            st, X = run_one(opr, tag, refs, Path(work) / name, float("inf"), log, None, caps)
            th = sorted(p["theta"] for p in st["check"]["pairs"]) if st.get("check") else []
            err = [abs(a - b) for a, b in zip(th[:5], ev[:5])]
            rr[tag] = dict(end=st["end"], iterations=st["iterations"], theta=th, max_err5=max(err) if err else None)
        opf = Op(q, half, raw=True)
        Mf, _ = dense_matrix(opf)
        evf = np.linalg.eigvalsh(Mf)
        d[name] = dict(dense_lowest=ev[:10].tolist(), n_negative=int((ev < 0).sum()), asym=asym, runs=rr, fail_dense_lowest=evf[:5].tolist(),
                       fail_err5=float(np.abs(evf[:5] - ev[:5]).max()))
    return d


def control_H2(out, N=8, half=1.0):
    """H2: 8^3 nodes, half-width 1 fm, faces held at q = 1: (a) the vacuum; (b) the infinite-space solution of R1 placed
    unscaled about (0.03, 0.02, 0.01) fm; the dense matrix by products and its full eigen-solve: (a) no negative value;
    (b) the lowest -7.8153 fm^-2 (plan time; next 0.3195); the lowest five of both runs within 1e-6 of the dense solve.
    The failing input: the products on q + eps v without the normalization (the dense matrix of that operator against
    the correct one)."""
    n = next_try(out)
    work = Path(out) / f"try{n}"
    log = ST.make_logger(work / "log.txt")
    prof = EN.control_profile("inf")
    d = h2_run(work, N, half, prof, log)
    ok = d["a"]["n_negative"] == 0 and d["b"]["n_negative"] >= 1
    for name in ("a", "b"):
        for tag, rr in d[name]["runs"].items():
            ok &= rr["max_err5"] is not None and rr["max_err5"] <= 1e-6
    res = dict(id="H2", started=time.time(), N=N, half=half, toys=d, plan_time=dict(b_lowest=-7.8153, b_next=0.3195), met=bool(ok))
    lo2 = d["b"]["dense_lowest"][:2]
    diffs = [lo2[0] - (-7.8153), lo2[1] - 0.3195]
    res["plan_time_compare"] = dict(dense_lowest_two=lo2, differences=diffs, plan_time_agrees=bool(all(abs(x) <= 1e-3 for x in diffs)))
    res["fail_input_fails"] = bool(d["b"]["fail_err5"] > 1e-6)
    res["fail_input_as_plan_says"] = res["fail_input_fails"]
    log(f"H2: a negatives {d['a']['n_negative']}, b lowest {d['b']['dense_lowest'][:2]}, run errors "
        f"{[(k, t, r['max_err5']) for k in d for t, r in d[k]['runs'].items()]}; failing input error {d['b']['fail_err5']:.3e}")
    return finish_control(out, n, res)


def sine_mode(N, kvec, comp):
    """The G-unit eigenvector of the vacuum operator with wave numbers kvec on tangent component comp."""
    ni = N - 2
    j = np.arange(1, ni + 1)
    f = [np.sin(np.pi * k * j / (N - 1)) for k in kvec]
    m = f[0][:, None, None] * f[1][None, :, None] * f[2][None, None, :]
    v = np.zeros((ni, ni, ni, 3))
    v[..., comp] = m
    v = v.reshape(-1)
    return v / np.linalg.norm(v)


def h5_toy(N=12, half=1.2, o=0.45, kt=(2, 1, 1), kw=(1, 1, 1), shift_to=-10.0):
    """The toy of H5: the vacuum of N^3 nodes, half-width `half`; the eigenvector t^ of wave numbers kt (component 0)
    shifted by the products to `shift_to` and named the translation span; u = sqrt(o) t^ + sqrt(1 - o) w, w of wave
    numbers kw."""
    h = EN.h_of(N, half)
    lev = lambda k: MB ** 2 + 4.0 / h ** 2 * sum(np.sin(np.pi * kk / (2 * (N - 1))) ** 2 for kk in k)  # noqa: E731
    t_hat = sine_mode(N, kt, 0)
    w = sine_mode(N, kw, 0)
    op = Op(EN.set_faces(vacuum(N)), half, shift=(t_hat, shift_to - lev(kt)))
    u = np.sqrt(o) * t_hat + np.sqrt(1.0 - o) * w
    return op, t_hat, w, u, lev(kt), lev(kw)


def h5_record(op, t_hat, u, rule="projected"):
    """A unit record holding u as the one negative vector (the toy's soft span: t^), for the label function."""
    sp = Spans([t_hat], [sine_mode(op.N, (1, 2, 1), 2)])  # an isorotation span orthogonal to u, so that o_r = 0
    sp.Qsoft = sp.Qt
    q1, q2 = op.quotient(u, DELTA), op.quotient(u, DELTA2)
    floor_vals = []
    for vv in (u, t_hat):
        floor_vals += [abs(op.quotient(vv, 1e-6) - op.quotient(vv, 1e-5)), abs(op.quotient(vv, 1e-6) - op.quotient(vv, 1e-7))]
    phi = float(max(floor_vals))
    up = sp.perp(u)
    rho1, rho2 = op.quotient(up, DELTA), op.quotient(up, DELTA2)
    ot, orr, os_ = sp.overlaps(u)
    neg = dict(run="A", index=0, q1=q1, q2=q2, rho1=rho1, rho2=rho2, negative=is_negative(q1, q2, phi), o_t=ot, o_r=orr, o_s=os_,
               cls=classify(ot, orr), beyond=bool(is_negative(q1, q2, phi) and beyond_six(rho1, rho2, phi, q1, q2, rule)), clean=False, ot_lower=0.0)
    rec = synth_unit(negs=[neg], phi=phi)
    return rec, neg, phi


def synth_unit(N=96, kind="RH", negs=(), phi=1e-6, h6=True, h4=True, conv=("CONVERGED", "CONVERGED"), sixcount=True, other_tau=True, cut=False,
               row_word=ST.HEDGEHOG):
    """A synthetic unit record for the label function (H5, H6 (d), (f) and the script's own checks): per run the
    negative vectors of that run with their classes, the soft classes completed to three translations and three
    isorotations at small positive values, then OTHER pairs above tau (or one at 5e-5 without other_tau); without
    sixcount the highest soft pair is turned OTHER."""
    negs = [dict(v, negative=v.get("negative", True)) for v in negs]
    runs = {}
    for k, e in zip(("A", "B"), conv):
        rn = [v for v in negs if v.get("run", "A") == k and v.get("negative")]
        p = [dict(theta=0.5 * (v["q1"] + v["q2"]), cls=v.get("cls", TRANS), resid=v.get("resid", 1e-6)) for v in rn]
        need = [TRANS] * 3 + [ISO] * 3
        for pp in p:
            if pp["cls"] in need:
                need.remove(pp["cls"])
        for i, c in enumerate(need):
            p.append(dict(theta=1e-6 * (i + 1), cls=c, resid=1e-6))
        if not sixcount:
            soft = sorted([pp for pp in p if pp["cls"] in SOFT], key=lambda pp: pp["theta"])
            soft[-1]["cls"] = OTHER
        p.append(dict(theta=0.5 if other_tau else 5e-5, cls=OTHER, resid=1e-6))
        while len(p) < NPAIRS:
            p.append(dict(theta=0.6 + 0.01 * len(p), cls=OTHER, resid=1e-6))
        p = sorted(p, key=lambda pp: pp["theta"])
        runs[k] = dict(end=e, lowest=p[0]["theta"], pairs=p)
    return dict(id="synthetic", N=N, kind=kind, status="RAN", row_word=row_word, controls=dict(H1=True, H2=True, H5=True, H6=h6),
                h3=dict(met=True, phi=phi), h4=dict(met=h4), runs=runs, agree=True, cut=cut, negatives=negs, gamma=dict(gamma=0.0), eps_N=0.0)


def control_H5(out, N=12, half=1.2, o=0.45):
    """H5: the vacuum of 12^3 nodes, half-width 1.2 fm (lowest level 5.59466 fm^-2); the eigenvector t^ of the level
    10.56236 (wave numbers (2, 1, 1)) shifted by the products to -10 fm^-2 and named the translation span;
    u = sqrt(0.45) t^ + sqrt(0.55) w, w the lowest mode: u reads class OTHER (o_t = 0.45), quotient -1.42294,
    rho_perp = 5.59466, and the label is not FAILS. The failing input: FAILS decided on the raw quotient."""
    n = next_try(out)
    op, t_hat, w, u, lt, lw = h5_toy(N=N, half=half, o=o)
    rec, neg, phi = h5_record(op, t_hat, u)
    lab = unit_label(rec, dict(into="DOWN", s1="DOWN", s2="DOWN"))
    recf, negf, _ = h5_record(op, t_hat, u, rule="raw")
    labf = unit_label(recf, dict(into="DOWN", s1="DOWN", s2="DOWN"))
    ok = (neg["cls"] == OTHER and abs(neg["o_t"] - 0.45) <= 1e-10 and abs(neg["q1"] - (-1.42294)) <= 1e-5 and abs(neg["rho1"] - 5.59466) <= 1e-5
          and lab["gate"] != "FAILS")
    res = dict(id="H5", started=time.time(), levels=dict(lowest=lw, shifted=lt), vector=neg, phi=phi, label=lab, met=bool(ok),
               plan_time=dict(o_t=0.45, quotient=-1.42294, rho_perp=5.59466),
               fail_input=dict(what="FAILS decided on the raw quotient", label=labf))
    res["fail_input_fails"] = bool(labf["gate"] == "FAILS")
    res["fail_input_as_plan_says"] = res["fail_input_fails"]
    print(f"H5: class {neg['cls']} o_t {neg['o_t']:.6f} q {neg['q1']:.6f} rho {neg['rho1']:.6f} label {lab['label']} | raw rule: {labf['label']}", flush=True)
    return finish_control(out, n, res)


# H6 (amendment 1 section V)

H6_D = {"u1": dict(A=[(-3.0e-4, -3.2e-4), (2e-5, 2e-5)], B=[(-2.9e-4, -2.9e-4)], want=3.1e-4),
        "u2": dict(A=[(-3.0e-5, -0.5e-5)], B=[], want=0.0),
        "u3": dict(A=[(5e-5, 5e-5)], B=[(6e-5, 6e-5)], want=0.0),
        "u4": dict(A=[(-3.0e-4, -3.2e-4)], B=[], conv=("CONVERGED", "CAPPED"), want=None),
        "u5": dict(A=[(-3.0e-4, -3.2e-4)], B=[(-4.0e-4, -4.4e-4)], test4=True, want=None),
        "u6": dict(A=[(-1.0e-4, -1.2e-4)], B=[(-4.0e-4, -4.4e-4)], want=4.2e-4)}
H6_E = {"A": ((3e-4, 1e-4, 0.0), {}, ("DOWN", "DOWN"), None), "B": ((3e-4, 1e-4, 2e-5), {}, ("DOWN", "DOWN"), None),
        "C": ((0.0, 0.0, 2e-4), {}, ("DOWN", "UP"), None), "D": ((0.0, 1e-4, 0.0), {}, ("UP", "DOWN"), None),
        "E": ((3e-4, 1e-4, 1e-4), {}, ("DOWN", "UP"), ("rho_1", ("DOWN", "FLAT"))),
        "F": ((1.2e-2, 1.1e-2, 1.05e-2), {}, ("UP", "UP"), ("rho_1", ("DOWN", "DOWN"))),
        "G": ((3e-4, 1e-4, 6.5e-5), {}, ("DOWN", "FLAT"), ("no_margin", ("DOWN", "DOWN"))),
        "H": ((3e-4, 1e-4, 7.0e-5), {}, ("DOWN", "FLAT"), ("no_margin", ("DOWN", "UP"))),
        "I": ((None, 1e-4, 3e-4), {}, ("NOT READ", "UP"), ("silence", ("NOT READ", "NOT READ"))),
        "J": ((3e-3, 1e-3, 6.0e-4), dict(phi=(1e-6, 1e-6, 1e-5)), ("DOWN", "FLAT"), ("min_floor", ("DOWN", "DOWN"))),
        "K": ((3e-3, 1e-3, 5.5e-4), dict(gam=(0.0, 0.0, 2e-4)), ("DOWN", "FLAT"), ("no_gamma", ("DOWN", "DOWN"))),
        "L": ((0.0, 0.0, 0.0), {}, ("DOWN", "DOWN"), None),
        "M": ((1e-1, 7.49e-2, 0.0), {}, ("UP", "DOWN"), ("rho_N", ("DOWN", "DOWN"))),
        "N": ((3e-4, 1e-4, 0.0), dict(phi=(1e-6, 1e-6, 1e-5)), ("DOWN", "FLAT"), ("zero_is_down", ("DOWN", "DOWN"))),
        "O": ((1e-4, 2e-4, 1e-4), {}, ("UP", "DOWN"), None),
        "P": ((3e-3, 1e-3, 5.5e-4), dict(eps=(0.0, 0.0, 2e-4)), ("DOWN", "FLAT"), ("no_eps", ("DOWN", "DOWN"))),
        "Q": ((1e-4, 1e-4, 6.5e-5), {}, ("UP", "FLAT"), None),
        "R": ((1e-4, 2.5e-5, 0.0), {}, ("DOWN", "FLAT"), ("no_zero_clause", ("DOWN", "DOWN")))}
# H6 (f): (negative vectors as (o_t, r/gap, beyond), steps (s1, s2), options, expected test)
H6_F = {1: ([(0.30, 0.01, True)], ("NOT READ", "NOT READ"), {}, "4"), 2: ([(0.97, 0.01, False)], ("DOWN", "DOWN"), {}, "5"),
        3: ([(0.97, 0.01, False)], ("UP", "DOWN"), {}, "4a"), 4: ([(0.97, 0.01, False)], ("FLAT", "DOWN"), {}, "5a"),
        5: ([(0.90, 0.01, False)], ("DOWN", "DOWN"), {}, "5a"), 6: ([(0.97, 0.01, False), (0.60, 0.01, False)], ("DOWN", "DOWN"), {}, "5a"),
        7: ([(0.964, 0.095, False)], ("DOWN", "DOWN"), {}, "5a"), 8: ([(0.10, 0.01, False)], ("UP", "DOWN"), {}, "4a"),
        9: ([], ("DOWN", "DOWN"), {}, "7"), 10: ([(0.97, 0.01, False)], ("NOT READ", "DOWN"), {}, "5a"),
        11: ([(0.97, 0.01, False)], ("DOWN", "DOWN"), dict(sixcount=False), "9"),
        12: ([(0.97, 0.01, False)], ("NOT READ", "NOT READ"), dict(conv=("CONVERGED", "CAPPED")), "8"),
        13: ([(0.97, 0.01, False)], ("DOWN", "DOWN"), dict(h6=False), "4n"), 14: ([(0.97, 0.01, False)], ("UP", "DOWN"), dict(N=144), "5a"),
        15: ([(0.97, 0.01, False)], ("DOWN", "UP"), {}, "5a"), 16: ([(0.97, 0.01, False)], ("NOT READ", "UP"), dict(N=144), "4a"),
        17: ([(0.97, 0.01, False)], ("UP", "DOWN"), dict(N=72), "5a"), 18: ([(0.97, 0.01, False)], ("UP", "DOWN"), dict(sixcount=False), "4a"),
        19: ([(0.90, 0.01, False)], ("FLAT", "DOWN"), {}, "5a"),
        20: ([(0.97, 0.01, False)], ("NOT READ", "NOT READ"), dict(h6=False, conv=("CONVERGED", "CAPPED")), "4n")}
H6_F_WRONG = {"any": {6: "5"}, "5_before_4a": {3: "5a", 8: "5a", 16: "5a"}, "class_in_4a": {8: "5a"}}


def h6_case_unit(negs, opts):
    nv = []
    for i, (ot, ratio, beyond) in enumerate(negs):
        gap = 1e-3
        lb = weight_lower_bound(ot, ratio)
        nv.append(dict(run="A", index=i, q1=-2e-4, q2=-2e-4, value=-2e-4, rho1=-1.0 if beyond else 0.3, rho2=-1.0 if beyond else 0.3, negative=True,
                       beyond=beyond, o_t=ot, o_r=1.0 - ot, cls=TRANS if ot >= 0.5 else (ISO if 1 - ot >= 0.5 else OTHER), resid=ratio * gap, gap=gap,
                       ot_lower=lb, clean=bool(lb >= CLEAN_BAR)))
    kw = dict(N=opts.get("N", 96), negs=nv, h6=opts.get("h6", True), conv=opts.get("conv", ("CONVERGED", "CONVERGED")), sixcount=opts.get("sixcount", True))
    return synth_unit(**kw)


def h6_part_f(wrong=None):
    got = {}
    for c, (negs, st, opts, want) in H6_F.items():
        u = h6_case_unit(negs, opts)
        N = u["N"]
        into = None if N == 72 else (st[0] if N == 96 else st[1])
        got[c] = unit_label(u, dict(into=into, s1=st[0], s2=st[1]), wrong=wrong)["test"]
    return got


def h6_toy_b(seed=7, n=6, a=2, t=1e-3, project=True):
    """H6 (b): the toy energy on 6^3 periodic unit quaternions, links to second and fourth order and the mass term
    (sum over the three axes of s + 0.3 s^2, s = |q_{n+e} - q_n|^2, plus 0.7 (1 - q0^2)), at a random field (generator
    7, normalized); the value of H on the isorotation reference vector T_a q by second differences of the energy along
    the retraction against - g . T_a^2 q over the vector's squared norm."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, n, n, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)

    def energy(q):
        e = 0.0
        for ax in range(3):
            d = np.roll(q, -1, axis=ax) - q
            s = (d * d).sum(-1)
            e += s.sum() + 0.3 * (s * s).sum()
        return e + 0.7 * (1.0 - q[..., 0] ** 2).sum()

    def grad(q):
        g = np.zeros_like(q)
        for ax in range(3):
            d = np.roll(q, -1, axis=ax) - q
            s = (d * d).sum(-1, keepdims=True)
            c = (2.0 + 4.0 * 0.3 * s) * d
            g -= c
            g += np.roll(c, 1, axis=ax)
        g[..., 0] -= 1.4 * q[..., 0]
        return g

    gE = grad(q)
    g = gE - (gE * q).sum(-1, keepdims=True) * q if project else gE
    r = iso_gen(q, a)

    def retract(tt):
        x = q + tt * r
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    sec = (energy(retract(t)) - 2.0 * energy(q) + energy(retract(-t))) / t ** 2 / (r * r).sum()
    ident = float(-(g * iso_gen(r, a)).sum() / (r * r).sum())
    # the analytic gradient against central differences of the toy energy (a check of this function's own code)
    i = (1, 2, 3, 1)
    qp, qm = q.copy(), q.copy()
    qp[i] += 1e-6
    qm[i] -= 1e-6
    gfd = (energy(qp) - energy(qm)) / 2e-6
    return dict(second_difference=float(sec), identity=ident, rel=abs(sec - ident) / abs(sec), grad_check=abs(gfd - gE[i]) / abs(gE[i]))


def h6_field_c(N=8, half=1.0):
    h = 2.0 * half / (N - 1)
    x = -half + h * np.arange(N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    c = (0.03, 0.02, 0.01)
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    rr = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    f = np.pi * np.exp(-4.0 * rr ** 2)
    q = np.stack([np.cos(f), np.sin(f) * dx / rr, np.sin(f) * dy / rr, np.sin(f) * dz / rr], -1)
    w = np.stack([np.sin(X + 2 * Y), np.cos(Y - Z), np.sin(3 * Z + X), np.cos(X * Y)], -1)
    g = A * h ** 3 * (w - (w * q).sum(-1, keepdims=True) * q)
    return q, g, h


def control_H6(out):
    """H6, six parts (amendment 1 section V): (a) the weight, its lower bound and the gap; (b) the identity of (11);
    (c) the two halves of gamma; (d) the size; (e) the steps; (f) the labels; each with its failing inputs."""
    n = next_try(out)
    res = dict(id="H6", started=time.time(), parts={})
    ok = True
    fails = True
    # (a)
    op, t_hat, w, u, lt, lw = h5_toy()
    a_toy = {}
    for o, want in ((0.96, -9.37621), (0.94, -9.06432)):
        uu = np.sqrt(o) * t_hat + np.sqrt(1.0 - o) * w
        sp = Spans([t_hat], [sine_mode(op.N, (1, 2, 1), 2)])
        sp.Qsoft = sp.Qt
        qv = op.quotient(uu)
        rp = op.quotient(sp.perp(uu))
        a_toy[str(o)] = dict(quotient=qv, rho_perp=rp, want=want, ok=bool(abs(qv - want) <= 1e-5 and abs(rp - 5.59466) <= 1e-5),
                             norm_reading=float(np.sqrt(o)))
    bounds = {}
    for (o, x, want, clean) in ((0.96, 0.0, 0.96000, True), (0.94, 0.0, 0.94000, False), (0.964, 0.095, 0.92039, False),
                                (0.99, 0.05, 0.97761, True), (0.99, 0.15, 0.93844, False)):
        lb = weight_lower_bound(o, x)
        bounds[f"{o},{x}"] = dict(bound=lb, want=want, clean=lb >= CLEAN_BAR, ok=bool(abs(lb - want) <= 1e-5 and (lb >= CLEAN_BAR) == clean),
                                  measured_clean=o >= CLEAN_BAR)
    vals = [-1.0e-4, -0.8e-4, 0.2e-4, 0.3e-4, 0.4e-4]
    cls = [TRANS, TRANS, ISO, OTHER, TRANS]
    gp = gap_of(vals, cls, 0)
    gp_any = gap_of(vals, cls, 0, any_class=True)
    a_ok = all(v["ok"] for v in a_toy.values()) and all(v["ok"] for v in bounds.values()) and abs(gp - 1.2e-4) <= 1e-12
    a_fail = (a_toy["0.94"]["norm_reading"] >= CLEAN_BAR) and bounds["0.964,0.095"]["measured_clean"] and abs(gp_any - 2e-5) <= 1e-12
    res["parts"]["a"] = dict(toy=a_toy, bounds=bounds, gap=gp, gap_any_class=gp_any, met=bool(a_ok), fail_inputs_fail=bool(a_fail))
    # (b)
    b = {a: h6_toy_b(a=a) for a in range(3)}
    bf = h6_toy_b(a=2, project=False)
    b_ok = all(v["rel"] <= 1e-4 for v in b.values())
    b_fail = abs(bf["second_difference"] - bf["identity"]) / abs(bf["second_difference"]) > 1e-4
    res["parts"]["b"] = dict(axes={str(k): v for k, v in b.items()}, plan_time=dict(axis="z", second_difference=-0.180424, identity=-0.180425),
                             without_projection=bf["identity"], plan_time_without_projection=27.807, met=bool(b_ok), fail_inputs_fail=bool(b_fail))
    # (c)
    qc, gc, hc = h6_field_c()
    gm = gamma_terms(qc, gc, hc)
    gm1 = gamma_terms(qc, gc, hc, metric=1.0)
    gmt = gamma_terms(qc, gc, hc, halves="translations")
    want_t = (0.0017353283, 0.018673648, 0.0088554427)
    want_i = (0.011130424, 0.021846557, 0.014414155)
    c_ok = all(abs(x - y) <= 1e-7 * y for x, y in zip(gm["translations"] + gm["isorotations"], want_t + want_i)) and abs(gm["gamma"] - 0.021846557) <= 1e-7 * 0.021846557
    c_fail = abs(gm1["gamma"] - 0.021846557) > 1e-7 * 0.021846557 and abs(gmt["gamma"] - 0.021846557) > 1e-7 * 0.021846557
    res["parts"]["c"] = dict(terms=gm, without_factor_2=gm1["gamma"], translations_alone=gmt["gamma"], met=bool(c_ok), fail_inputs_fail=bool(c_fail))
    # (d)
    d = {}
    d_ok = True
    for k, sp in H6_D.items():
        u_ = h6_size_unit(sp)
        got = unit_size(u_)
        d[k] = dict(size=got, want=sp["want"], max_rule=unit_size(u_, measure="max"), run_A=unit_size(u_, runs=("A",)))
        d_ok &= (got is None and sp["want"] is None) or (got is not None and sp["want"] is not None and abs(got - sp["want"]) <= 1e-12)
    u2e = unit_size(h6_size_unit(H6_D["u2"]), count="either")
    d_fail = (abs(d["u1"]["max_rule"] - 3.2e-4) <= 1e-12 and abs(d["u6"]["run_A"] - 1.1e-4) <= 1e-12 and abs(u2e - 1.75e-5) <= 1e-12)
    res["parts"]["d"] = dict(records=d, u2_counted_below_floor_at_one_step=u2e, met=bool(d_ok), fail_inputs_fail=bool(d_fail))
    # (e)
    e = {}
    e_ok = True
    e_fail = True
    for k, (a3, kw, want, wr) in H6_E.items():
        got = steps_of_sizes(a3, phi=kw.get("phi", (1e-6,) * 3), gam=kw.get("gam", (0.0,) * 3), eps=kw.get("eps", (0.0,) * 3))
        e[k] = dict(steps=got, want=want)
        e_ok &= got == want
        if wr is not None:
            gw = steps_of_sizes(a3, phi=kw.get("phi", (1e-6,) * 3), gam=kw.get("gam", (0.0,) * 3), eps=kw.get("eps", (0.0,) * 3), wrong=wr[0])
            e[k]["wrong"] = dict(rule=wr[0], steps=gw, want=wr[1])
            e_fail &= gw == wr[1]
    res["parts"]["e"] = dict(triples=e, met=bool(e_ok), fail_inputs_fail=bool(e_fail))
    # (f)
    f = h6_part_f()
    f_ok = all(f[c] == H6_F[c][3] for c in H6_F)
    fw = {}
    f_fail = True
    for wr, exp in H6_F_WRONG.items():
        gw = h6_part_f(wr)
        fw[wr] = {str(c): gw[c] for c in exp}
        f_fail &= all(gw[c] == exp[c] for c in exp)
    res["parts"]["f"] = dict(labels={str(c): v for c, v in f.items()}, want={str(c): v[3] for c, v in H6_F.items()}, wrong=fw, met=bool(f_ok), fail_inputs_fail=bool(f_fail))
    for p in res["parts"].values():
        ok &= p["met"]
        fails &= p["fail_inputs_fail"]
    res["met"] = bool(ok)
    res["fail_input_fails"] = bool(fails)
    res["fail_input_as_plan_says"] = bool(fails)
    print("H6:", {k: (v["met"], v["fail_inputs_fail"]) for k, v in res["parts"].items()}, flush=True)
    return finish_control(out, n, res)


def h6_size_unit(sp, phi=1e-6):
    negs = []
    for run in ("A", "B"):
        for i, (q1, q2) in enumerate(sp[run]):
            negs.append(dict(run=run, index=i, q1=q1, q2=q2, rho1=-1.0 if sp.get("test4") else 1.0, rho2=-1.0 if sp.get("test4") else 1.0,
                             negative=is_negative(q1, q2, phi), beyond=bool(sp.get("test4") and is_negative(q1, q2, phi)), o_t=0.97, cls=TRANS))
    return synth_unit(negs=negs, phi=phi, conv=sp.get("conv", ("CONVERGED", "CONVERGED")))


CONTROLS = dict(H1=control_H1, H2=control_H2, H5=control_H5, H6=control_H6)


# ----------------------------------------------------------------------------- the script's own checks

def selftest(tmp):
    out = {}
    ok = True
    log = ST.make_logger(Path(tmp) / "log.txt")
    # (a) the tangent basis: B^T B = 1 and B^T q = 0 on a random field
    rng = np.random.default_rng(31)
    N = 7
    q = rng.standard_normal((N, N, N, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    u = rng.standard_normal(3 * (N - 2) ** 3)
    x = q.copy()
    _tan_shift(q, u, 1.0, x)
    back = tan_of(q, x - q)
    out["tangent"] = dict(roundtrip=float(np.abs(back - u).max()), along_q=float(np.abs(tan_of(q, q)).max()))
    ok &= out["tangent"]["roundtrip"] < 1e-12 and out["tangent"]["along_q"] < 1e-14
    # (b) the vacuum: the dense standard form of a toy of 7^3 nodes, half-width 0.8, against (10); the preconditioner
    # inverts it there; symmetry of the products
    N, half = 7, 0.8
    op = Op(EN.set_faces(vacuum(N)), half)
    M, asym = dense_matrix(op)
    ev = np.linalg.eigvalsh(M)
    h = EN.h_of(N, half)
    k = np.arange(1, N - 1)
    lev = sorted([MB ** 2 + 4 / h ** 2 * (np.sin(np.pi * a / (2 * (N - 1))) ** 2 + np.sin(np.pi * b / (2 * (N - 1))) ** 2 + np.sin(np.pi * c / (2 * (N - 1))) ** 2)
                  for a in k for b in k for c in k] * 3)
    vtest = rng.standard_normal(op.n)
    pre = op.precond_one(M @ vtest)
    out["vacuum_7"] = dict(asym=asym, max_rel=float(np.abs(ev - np.array(lev)).max() / np.abs(ev).max()), precond_inverse=float(np.abs(pre - vtest).max() / np.abs(vtest).max()))
    ok &= asym < 1e-8 and out["vacuum_7"]["max_rel"] < 1e-8 and out["vacuum_7"]["precond_inverse"] < 1e-6
    # (c) a texture of 8^3 nodes, half-width 1.3 (not H2's): products against a dense Hessian of the energy by second
    # differences of E along the retraction; the raw products differ; the isorotation identity (11)
    pr, pf = np.linspace(0, 1.2, 50), np.pi * (1 - np.linspace(0, 1, 50)) ** 3 * (1 + 3 * np.linspace(0, 1, 50))
    qt = EN.placed(8, pr, pf, center=(0.05, -0.03, 0.02), half=1.3)
    op = Op(qt, 1.3)
    M, asym = dense_matrix(op)
    lat = EN.Lattice(8, 1.3)

    def Eu(uu):
        xx = qt.copy()
        _tan_shift(qt, uu, 1.0, xx)
        return lat.evaluate(xx)
    idx = rng.choice(op.n, 4, replace=False)
    errs = []
    tt = 1e-4
    for i in idx:
        for j in idx:
            ei = np.zeros(op.n)
            ej = np.zeros(op.n)
            ei[i] = tt
            ej[j] = tt
            sd = (Eu(ei + ej) - Eu(ei - ej) - Eu(ej - ei) + Eu(-ei - ej)) / (4 * tt * tt) * op.scale
            errs.append(abs(sd - M[i, j]) / np.abs(M).max())
    Mraw, _ = dense_matrix(Op(qt, 1.3, raw=True))
    g4, gt = op.gradient()
    c, rE, _ = EN.centroid_rE(qt, op.x, op.h)
    t, r, s = references(op, c)
    iso_q = [float(r[a] @ M @ r[a] / (r[a] @ r[a])) for a in range(3)]
    iso_id = [float(-(g4 * iso_gen(iso_gen(qt, a), a))[1:-1, 1:-1, 1:-1].sum() / (2 * A * op.h ** 3 * (iso_gen(qt, a)[1:-1, 1:-1, 1:-1] ** 2).sum())) for a in range(3)]
    out["texture_8"] = dict(asym=asym, second_diff_err=max(errs), raw_differs=float(np.abs(Mraw - M).max() / np.abs(M).max()), iso_quotient=iso_q, iso_identity=iso_id,
                            lowest=np.linalg.eigvalsh(M)[:4].tolist())
    ok &= asym < 1e-7 and max(errs) < 1e-5 and out["texture_8"]["raw_differs"] > 1e-3
    ok &= all(abs(a_ - b_) <= 1e-6 * max(1.0, abs(b_)) for a_, b_ in zip(iso_q, iso_id))
    # (d) the solver on the same texture: runs A and B against the dense solve; H3, H4 on it
    ev = np.linalg.eigvalsh(M)
    caps = dict(iter=CAP_ITER, prod=CAP_PROD, chunk=CHUNK, tau=TAU)
    spans = Spans(t, r, None)
    sol = {}
    for tag in ("A", "B"):
        o2 = Op(qt, 1.3)
        st, X = run_one(o2, tag, t + r + s, Path(tmp) / "tex8", float("inf"), log, None, caps)
        th = sorted(p["theta"] for p in st["check"]["pairs"])
        sol[tag] = dict(end=st["end"], err=float(max(abs(a_ - b_) for a_, b_ in zip(th[:5], ev[:5]))))
        ok &= st["end"] == "CONVERGED" and sol[tag]["err"] < 1e-6
    h3 = h3_products(op, t, log)
    h4 = h4_classes(op, spans, log, t, r, None)
    spans_d = Spans(t, r, s)
    h4d = h4_classes(op, spans_d, log, t, r, s)
    ok &= h4d["met"] and h4d["fail_input_added"]["fails"]
    out["h4_deformed_spans"] = dict(met=h4d["met"], classes=[c["cls"] for c in h4d["cases"]], errors=[c["error"] for c in h4d["cases"]])
    out["solver_8"] = dict(runs=sol, h3=dict(phi=h3["phi"], nu=h3["nu"], met=h3["met"], fail=h3["fail_input"]["fails"]),
                           h4=dict(met=h4["met"], fail=h4["fail_input"]["fails"], fail_added=h4["fail_input_added"]["fails"],
                                   errors=[c["error"] for c in h4["cases"]]))
    ok &= h3["met"] and h3["fail_input"]["fails"] and h4["met"] and h4["fail_input_added"]["fails"]
    # (e) the H5 and H6 machinery on other constants: a 10^3 toy, half-width 1.0, o = 0.47; H6 (b) with generator 8;
    # (c) on a 7^3 field; the size, the steps and the labels on synthetic inputs of this check's own (not the tables of
    # H6 (d), (e), (f), which are that control's inputs)
    op5, th5, w5, u5, lt5, lw5 = h5_toy(N=10, half=1.0, o=0.47)
    rec5, neg5, phi5 = h5_record(op5, th5, u5)
    want_q = 0.47 * (-10.0) + 0.53 * lw5
    out["h5_toy"] = dict(q=neg5["q1"], want=want_q, rho=neg5["rho1"], want_rho=lw5, cls=neg5["cls"], label=unit_label(rec5, dict(into="DOWN", s1="DOWN", s2="DOWN"))["test"],
                         raw_label=unit_label(h5_record(op5, th5, u5, rule="raw")[0], dict(into="DOWN", s1="DOWN", s2="DOWN"))["test"])
    ok &= abs(neg5["q1"] - want_q) < 1e-5 and abs(neg5["rho1"] - lw5) < 1e-5 and out["h5_toy"]["label"] != "4" and out["h5_toy"]["raw_label"] == "4"
    bb = h6_toy_b(seed=8)
    out["h6b_seed8"] = bb
    ok &= bb["rel"] < 1e-4 and bb["grad_check"] < 1e-7
    qc, gc, hc = h6_field_c(N=7, half=0.9)
    out["h6c_7"] = gamma_terms(qc, gc, hc)
    # steps (worked by hand from the rule): phi 2e-6 on each grid, gamma and eps zero unless stated
    own_e = [((5e-4, 2e-4, 0.0), {}, ("DOWN", "DOWN")), ((2e-4, 2e-4, 2e-4), {}, ("UP", "UP")), ((None, 0.0, 0.0), {}, ("NOT READ", "DOWN")),
             ((4e-4, 2.95e-4, 1e-4), {}, ("FLAT", "DOWN")), ((4e-4, 2.0e-4, 1.6e-4), dict(gam=(0.0, 3e-5, 0.0)), ("DOWN", "FLAT")),
             ((0.0, 0.0, 1e-5), {}, ("DOWN", "FLAT")), ((8e-4, 5e-4, 0.0), dict(phi=(2e-6, 2e-6, 3e-6)), ("DOWN", "DOWN"))]
    e_got = [steps_of_sizes(a3, phi=kw.get("phi", (2e-6,) * 3), gam=kw.get("gam", (0.0,) * 3), eps=kw.get("eps", (0.0,) * 3)) for a3, kw, want in own_e]
    e_ok = all(g == w[2] for g, w in zip(e_got, own_e))
    # sizes: means of the two steps, the floor at both steps, both runs
    own_d = [(dict(A=[(-5e-4, -6e-4)], B=[(-2e-4, -2e-4), (-1e-6, -3e-5)]), 5.5e-4), (dict(A=[(-1.5e-5, -2.5e-5)], B=[]), 2e-5),
             (dict(A=[(-1.5e-5, -0.9e-5)], B=[]), 0.0), (dict(A=[(-5e-4, -6e-4)], B=[], conv=("CAPPED", "CONVERGED")), None)]
    d_got = [unit_size(h6_size_unit(sp)) for sp, want in own_d]
    d_ok = all((g is None and w is None) or (g is not None and w is not None and abs(g - w) < 1e-15) for g, (sp, w) in zip(d_got, own_d))
    # labels: synthetic units of this check's own
    lab_cases = [(dict(N=144), [(0.99, 0.001, False)], dict(into="DOWN", s1="DOWN", s2="DOWN"), "5"),
                 (dict(N=96), [(0.99, 0.001, False)], dict(into="FLAT", s1="FLAT", s2="DOWN"), "5a"),
                 (dict(N=96, kind="RD"), [(0.99, 0.001, False)], dict(into="UP", s1="UP", s2="DOWN"), "5a"),
                 (dict(N=144, h4=False), [(0.99, 0.001, False)], dict(into="DOWN", s1="DOWN", s2="DOWN"), "3"),
                 (dict(N=96, cut=True, conv=("CUT", "CONVERGED")), [], dict(into="DOWN", s1="DOWN", s2="DOWN"), "6"),
                 (dict(N=96, conv=("CONVERGED", "CAPPED")), [], dict(into="DOWN", s1="DOWN", s2="DOWN"), "8"),
                 (dict(N=72), [(0.99, 0.001, False)], dict(into=None, s1="DOWN", s2="DOWN"), "5"),
                 (dict(N=144), [(0.2, 0.001, False)], dict(into="UP", s1="DOWN", s2="UP"), "4a"),
                 (dict(N=96, other_tau=False), [], dict(into="DOWN", s1="DOWN", s2="DOWN"), "9")]
    f_got = []
    for kw, negs, st_, want in lab_cases:
        nv = []
        for i, (ot, ratio, beyond) in enumerate(negs):
            lb = weight_lower_bound(ot, ratio)
            nv.append(dict(run="A", index=i, q1=-3e-4, q2=-3e-4, rho1=0.2, rho2=0.2, negative=True, beyond=beyond, o_t=ot, o_r=1 - ot,
                           cls=TRANS if ot >= 0.5 else ISO, resid=ratio * 1e-3, gap=1e-3, ot_lower=lb, clean=bool(lb >= CLEAN_BAR)))
        u_ = synth_unit(negs=nv, **kw)
        f_got.append((unit_label(u_, st_)["test"], want))
    h2_ = synth_unit(negs=[])
    h2_["h3"] = dict(met=False, phi=1e-6)
    f_got.append((unit_label(h2_)["test"], "2"))
    u7 = synth_unit(negs=[dict(run="A", index=0, q1=-3e-5, q2=-5e-6, rho1=1.0, rho2=1.0, negative=False, beyond=False, o_t=0.9, cls=TRANS)])
    f_got.append((unit_label(u7, dict(into="DOWN", s1="DOWN", s2="DOWN"))["test"], "9"))
    u7b = synth_unit(negs=[])
    u7b["runs"]["B"]["pairs"][0]["theta"] = -5e-5
    f_got.append((unit_label(u7b, dict(into="DOWN", s1="DOWN", s2="DOWN"))["test"], "9"))
    f_ok = all(a_ == b_ for a_, b_ in f_got)
    out["own_size_step_label"] = dict(steps=e_got, sizes=d_got, labels=f_got)
    ok &= e_ok and d_ok and f_ok
    # (f) the task word on synthetic records
    rh = dict(row_word=ST.HEDGEHOG, end="CONVERGED")
    P, F, U = dict(gate="PASSES", label="x"), dict(gate="FAILS", label="y"), dict(gate=None, label="z")
    tw = [(task_word(rh, rh, P, P)["word"], "STABLE ON TWO GRIDS"), (task_word(rh, rh, F, F)["word"], "NOT STABLE ON TWO GRIDS"),
          (task_word(rh, rh, P, F)["word"], "GRIDS DISAGREE"), (task_word(rh, rh, F, P)["word"], "GRIDS DISAGREE"),
          (task_word(rh, rh, P, U)["word"], None), (task_word(rh, rh, P, P, pair144=ST.LOWER)["word"], None),
          (task_word(dict(row_word=None, end="LOOSE"), rh, P, P)["word"], None), (task_word(rh, dict(row_word=ST.DEFORMED, end="SETTLED"), P, P)["word"], None),
          (task_word(rh, rh, P, P, pair96=ST.SAME)["word"], "STABLE ON TWO GRIDS")]
    out["task_word"] = tw
    ok &= all(a_ == b_ for a_, b_ in tw)
    lines = [task_word(rh, rh, P, U)["line"], task_word(rh, rh, U, F)["line"], task_word(dict(row_word=ST.DEFORMED, end="SETTLED"), rh, P, P)["line"]]
    out["task_lines"] = lines
    ok &= lines[0].startswith("PASSES AT 96 ONLY") and lines[1].startswith("FAILS AT 144 ONLY") and lines[2] == "NOT A HEDGEHOG AT 96"
    # (g) a unit end to end on a toy relaxation (24^3 nodes, half-width 2): decisions, H3, H4, runs A and B in one
    # process, the reads after the runs; a NOT RUN when a control is missing
    rows = Path(tmp) / "rows"
    ctrl = Path(tmp) / "controls"
    for cid in RAD.CONTROL_IDS:
        write_json(ctrl / cid / "result.json", dict(id=cid, met=True))
    spec_r = dict(N=24, seed="hedgehog")
    rr = ST.do_row("RH-24", rows / "RH-24", spec=spec_r, half=2.0, cap=600, repeat_cap=300, deadline=float("inf"), guard=None)
    uspec = dict(relax="RH-24", N=24, kind="RH")
    if rr.get("row_word") in (ST.HEDGEHOG, ST.DEFORMED):
        ue = run_unit("HE-RH-24", Path(tmp) / "HE-RH-24", spec=uspec, rows_dir=rows, ctrl_dir=ctrl, deadline=float("inf"), guard=None, half=2.0, side_by_side=False)
        us = run_unit("HE-RH-24", Path(tmp) / "HE-RH-24s", spec=uspec, rows_dir=rows, ctrl_dir=ctrl, deadline=float("inf"), guard=None, half=2.0, side_by_side=True)
        out["unit_24_two_processes"] = dict(status=us["status"], runs={k: (v["end"], v["lowest"]) for k, v in us["runs"].items()},
                                            same_as_one_process=bool(all(abs(us["runs"][k]["lowest"] - ue["runs"][k]["lowest"]) <= 1e-12 for k in "AB")),
                                            label=unit_label(us, dict(into="DOWN", s1="DOWN", s2="DOWN"))["test"])
        ok &= us["status"] == "RAN" and out["unit_24_two_processes"]["same_as_one_process"]
        lab = unit_label(ue, dict(into="DOWN", s1="DOWN", s2="DOWN"))
        out["unit_24"] = dict(relax=rr["end"], status=ue["status"], label=lab, runs={k: (v["end"], v["lowest"]) for k, v in ue["runs"].items()},
                              negatives=len(ue["negatives"]), gamma=ue.get("gamma", {}).get("gamma"))
        ok &= ue["status"] == "RAN" and (Path(tmp) / "HE-RH-24" / "end.json").exists()
    else:
        out["unit_24"] = dict(relax=rr["end"], row_word=rr.get("row_word"))
        ok = False
    write_json(ctrl / "H2" / "result.json", dict(id="H2", met=False))
    ue2 = run_unit("HE-RH-24", Path(tmp) / "HE-RH-24b", spec=uspec, rows_dir=rows, ctrl_dir=ctrl, deadline=float("inf"), guard=None, half=2.0, side_by_side=False)
    out["unit_not_run"] = dict(status=ue2["status"], reason=ue2.get("not_run_reason"), label=unit_label(ue2)["test"])
    ok &= ue2["status"] == "NOT RUN" and unit_label(ue2)["test"] == "1"
    out["ok"] = bool(ok)
    print("hessian selftest", "PASSED" if ok else "FAILED", json.dumps(jsonable(out))[:5000], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--row")
    ap.add_argument("--run-b", action="store_true", help="internal: run B of the unit --row (started by the unit itself)")
    ap.add_argument("--timing-products", action="store_true")
    ap.add_argument("--tag", default="A")
    ap.add_argument("--control")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.list_rows:
        print(json.dumps(list_rows()))
        return
    if a.selftest:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            r = selftest(tmp)
        if a.out:
            write_json(Path(a.out), r)
        sys.exit(0 if r["ok"] else 1)
    if a.row:
        out = Path(a.out) if a.out else KDIR / "rows" / a.row
        if a.run_b:
            run_B_process(a.row, out)
            return
        if a.row not in UNITS:
            raise SystemExit(f"unknown unit {a.row}")
        run_unit(a.row, out)
        return
    if a.timing_products:
        timing_products(a.tag, Path(a.out) if a.out else KDIR / "timing")
        return
    if a.control:
        if a.control not in CONTROLS:
            raise SystemExit(f"unknown control {a.control}")
        CONTROLS[a.control](Path(a.out) if a.out else KDIR / "controls" / a.control)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
