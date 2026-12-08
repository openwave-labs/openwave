"""M5.64, the Hessian print of amendment 4 section III (m5_64_path_stage.md): the lowest eigenvalues of the lattice
Hessian at the end of a print row at 96 nodes (the rows HE), the controls H1 to H4, and the products and the power
estimate that the path stage reuses (amendment 4 section III (10)).

The equations (numbering of m5_64_path_stage.md, amendment 4 section III; E is equation (1) with (2) of the task
document, m the six components (00, 01, 02, 11, 12, 22) of M at the interior nodes, the faces held):

    H_ab = d^2 E / dm_a dm_b ,   H v = w^2 G v ,   G = h^3 (+)_n A_n ,   T(mdot) = 1/2 mdot^T G mdot            (10)
    H v ~ ( grad E(m + eps v) - grad E(m - eps v) ) / (2 eps) ,   eps = delta / max_a |v_a| ,   delta = 1e-6      (11)

A_n is the 6 x 6 matrix of the time part at node n: m5_47_evolve.a_field (imported unchanged) with L1 -> c2 = 1 and
kappa -> c4 = 4 on the mirror-averaged weights; its diagonal carries the factor 2 of the off-diagonal components, so
dm^T G dm = 2 T(dM). The gradient is m5_64_energy.Soft.evaluate (unchanged).

The standard form. L_n L_n^T = h^3 A_n (Cholesky per node), u = L^T m: the operator L^-1 H L^-T has the eigenvalues
w^2, and the Euclidean residual of u is the G^-1-norm residual of (10).

The preconditioner, two sectors split in each node's eigenframe F_n (columns: the eigenvectors of M_n in descending
eigenvalue), applied to a residual r of the standard form as T r = L^T P (L r). P acts on a covector c in the
Frobenius-orthonormal components y = S m, S = diag(1, sqrt 2, sqrt 2, 1, sqrt 2, 1), with C the symmetric matrix of
c_y = S^-1 c and C' = F^T C F:
    the eigenvalue sector  diag(C') mapped by (h^3 H_lambda)^-1, H_lambda of equation (6) of amendment 3:
                           kappa_L 1 + (8 K / s12^2) a a^T + (8 K / s23^2) b b^T + (2 w / 9) u u^T, kappa_L = 12 c2 / h^2
    the rotation sector    the off-diagonal part of C', taken back to the grid frame and solved with the Hessian of the
                           quadratic gradient term in y, 2 c2 h (the lattice Laplacian with held faces) on every
                           component, exactly by a type-I sine transform, then projected back on the off-diagonal
                           part of each node's frame.
P is symmetric and positive, so T is.

The solver and its end rule (amendment 4 section III (3)): scipy.sparse.linalg.lobpcg on the standard form with T,
a block of 12 vectors, the lowest 8 Ritz pairs read. Run A starts from the six reference vectors and six random
vectors (generator 6408), run B from twelve random vectors (generator 6409). A run goes on from its current block in
chunks (a checkpoint after each); after each chunk the lowest 8 stored vectors get FRESH products and the run is
CONVERGED when each residual |A u - theta u| (theta = u^T A u, u unit) is at most tau = 1e-4. The caps: 250
iterations and 3000 products of the solver per run (the fresh products of the end rule are counted beside). The two
runs agree when their lowest values lie within 2 tau.

The reference vectors (4): t_i = d_i M by the central difference on the interior nodes, r_k = eps_kab (x_a - c_a)
d_b M about the energy centroid c of section 3 (h). The overlaps o_t = |P_t u|_G^2 and o_r = |P_r u|_G^2 with the
G-orthogonal projectors on the two spans; the class TRANSLATION-LIKE if o_t >= 0.5, ROTATION-LIKE if o_r >= 0.5 and not
translation-like, OTHER otherwise.

The floor phi of an end (H3): over the three translation vectors, the largest of |R(1e-6) - R(1e-5)|,
|R(1e-6) - R(1e-7)| and their mutual asymmetry at 1e-6 (R the quotient at that step); the vector noise nu: the largest
|H v(1e-5) - H v(1e-6)|_G^-1 over the smooth and translation vectors. A value with |w^2| <= 10 phi is not told from
zero; a vector counts as negative when its quotient recomputed for the stored vector at delta = 1e-6 and at 1e-5 is
below -10 phi at both.

The labels (6), one per end, by the first test that holds: NOT RUN; PRODUCTS NOT CONTROLLED; NEGATIVE DIRECTION;
NEGATIVE DIRECTION, CLASS NOT READ; NEGATIVE ALONG SOFT DIRECTIONS ONLY; CUT; NO NEGATIVE DIRECTION, CONVERGED;
NOT CONVERGED AT CAP; no label.

The power estimate (10) in the Euclidean product of the six components: from a start vector of generator 6411 on the
interior components (unit norm), 30 steps of w = H v, theta = <v, w>, v = w / |w|; the estimate is the last theta.

Equation-to-code map:

    term or read                                          function
    the product of (11)                                    hessian_vector; Op.apply_one (standard form)
    G of (10), the factor 2 of the off-diagonal parts      Op.__init__ through m5_47_evolve.a_field
    L_n, L^-T, L^-1, L, L^T per node                      _chol_all, _solve_LT, _solve_L, _mul_L, _mul_LT
    the two-sector preconditioner                         _pre1, Op.precond_one (sine transform), _pre2
    H_lambda of equation (6) of amendment 3               m5_64_static.rest_matrix (unchanged)
    a run and its end rule                                run_solver, fresh_check
    the reference vectors, overlaps, classes              translations, rotations, Spans, classify
    phi, nu (H3); the classes control (H4)                h3_products, h4_classes
    the reads of (5)                                      negative_prints (m5_64_reads.read_state, unchanged)
    the labels of (6)                                     he_label
    the power estimate of (10), Euclidean; in G           power_estimate; power_estimate_G
    controls H1, H2, H3 on the end of PB300-144           control_H1, control_H2, control_H3_PB300_144
    a row HE                                              run_row

Commands (run from this folder with the interpreter's -I flag):

    --list-rows                       the queue units of this script as one JSON list on stdout
    --row ID --out DIR                run or resume the row HE300-96, HE500-96 or HE1000-96; DIR/end.json at the end;
                                      on a power warning the state is saved and the process exits 75 with no end file
                                      (the same command resumes)
    --row ID --out DIR --h3-retry R   rerun H3 on a row that ended PRODUCTS NOT CONTROLLED (three tries in all, the
                                      reason R logged), then the row as usual
    --control ID --out DIR            H1, H2 or H3-PB300-144 with its failing input; DIR/result.json (one try per call)
    --selftest [NAMES] [--out FILE]   toy-size checks of this script (not controls of the plan)
    --check-ends                      the energy of every stored end through Soft.evaluate against its end file
    --he-report [--out FILE] [--no-plots]
                                      the summary of the print (default checkpoints/m5_64/p/hb/he_summary.json) and the
                                      plots m5_64_he_lowest.png, m5_64_he_weight.png, from the end files and stored blocks
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.fft as sfft  # noqa: E402
from numba import njit  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.sparse.linalg import LinearOperator, lobpcg  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_42_eq42 as Q  # noqa: E402
import m5_47_evolve as EV  # noqa: E402
import m5_64_energy as EN  # noqa: E402
import m5_64_reads as RD  # noqa: E402
import m5_64_static as ST  # noqa: E402

DELTA = 1e-6
POWER_SEED = 6411
POWER_STEPS = 30
TAU = 1e-4
BLOCK = 12
NPAIRS = 8
CAP_ITER = 250
CAP_PROD = 3000
CHUNK = 50
SEED_A = 6408
SEED_B = 6409
SEED_H4 = 6410
SEED_H3 = 64041
FLOOR_FACTOR = 10.0
H3_STEPS = (1e-5, 1e-6, 1e-7)
H3_FAIL_STEP = 1e-2
H3_BAR = 1e-5
H4_BUILT = (0.8, 0.2)
H4_TOL = 1e-10
CLASS_BAR = 0.5
SMOOTH_SIGMA = 3.0
READ_AMPS = (0.01, 0.05)
H1_REL = 1e-5
H2_TAU = 1e-7
H2_ERR = 1e-6
H2_FAIL_ITERS = 400
TRY_LIMIT = 3
SQ2 = np.sqrt(2.0)
SV = np.array([1.0, SQ2, SQ2, 1.0, SQ2, 1.0])
TRANS, ROT, OTHER = "TRANSLATION-LIKE", "ROTATION-LIKE", "OTHER"

RESEARCH = HERE.parent
KDIR = RESEARCH / "checkpoints" / "m5_64"
PDIR = KDIR / "p"
CAP_FILE = KDIR / "p_cap_epoch.txt"
CONTROLS_DIR = PDIR / "controls"
ROWS_DIR = PDIR / "rows"

# the rows HE (amendment 4 section III (8)); end: (stage folder, row whose stored end is read)
ROWS = {"HE300-96": dict(K=300, N=96, end=("s2", "PB300-96")),
        "HE500-96": dict(K=500, N=96, end=("s2", "PB500-96")),
        "HE1000-96": dict(K=1000, N=96, end=("s", "S1000-96"))}
ROW_ORDER = ("HE300-96", "HE500-96", "HE1000-96")
ROW_MEM_GB = 10.0  # amendment 4 section III (9): about 10 GB per process at 96 nodes
STORED_ENDS = {"PB300-96": (("s2", "PB300-96"), 300, 96), "PB500-96": (("s2", "PB500-96"), 500, 96),
               "S1000-96": (("s", "S1000-96"), 1000, 96), "PB300-144": (("s2", "PB300-144"), 300, 144)}
CONTROL_IDS = ("H1", "H2", "H3-PB300-144")


# ----------------------------------------------------------------------------- per-node kernels

@njit(cache=True)
def _chol_all(A, h3, L):
    """L[n] lower with L[n] L[n]^T = h3 A[n] (A symmetrized); returns the number of nodes that are not positive."""
    nn = A.shape[0]
    bad = 0
    for n in range(nn):
        for i in range(6):
            for j in range(6):
                L[n, i, j] = 0.0
        for i in range(6):
            for j in range(i + 1):
                s = 0.5 * h3 * (A[n, i, j] + A[n, j, i])
                for k in range(j):
                    s -= L[n, i, k] * L[n, j, k]
                if i == j:
                    if s <= 0.0:
                        bad += 1
                        s = 1e-300
                    L[n, i, i] = np.sqrt(s)
                else:
                    L[n, i, j] = s / L[n, j, j]
    return bad


@njit(cache=True)
def _solve_LT(L, u, out):
    """out[n] = L[n]^-T u[n]."""
    for n in range(L.shape[0]):
        for i in range(5, -1, -1):
            s = u[n, i]
            for k in range(i + 1, 6):
                s -= L[n, k, i] * out[n, k]
            out[n, i] = s / L[n, i, i]


@njit(cache=True)
def _solve_L(L, g, out):
    """out[n] = L[n]^-1 g[n]."""
    for n in range(L.shape[0]):
        for i in range(6):
            s = g[n, i]
            for k in range(i):
                s -= L[n, i, k] * out[n, k]
            out[n, i] = s / L[n, i, i]


@njit(cache=True)
def _mul_L(L, x, out):
    for n in range(L.shape[0]):
        for i in range(6):
            s = 0.0
            for k in range(i + 1):
                s += L[n, i, k] * x[n, k]
            out[n, i] = s


@njit(cache=True)
def _mul_LT(L, x, out):
    for n in range(L.shape[0]):
        for i in range(6):
            s = 0.0
            for k in range(i, 6):
                s += L[n, k, i] * x[n, k]
            out[n, i] = s


@njit(cache=True, inline="always")
def _y_to_mat(y, C):
    C[0, 0] = y[0]
    C[1, 1] = y[3]
    C[2, 2] = y[5]
    C[0, 1] = C[1, 0] = y[1] / np.sqrt(2.0)
    C[0, 2] = C[2, 0] = y[2] / np.sqrt(2.0)
    C[1, 2] = C[2, 1] = y[4] / np.sqrt(2.0)


@njit(cache=True, inline="always")
def _mat_to_y(C, y):
    y[0] = C[0, 0]
    y[1] = np.sqrt(2.0) * C[0, 1]
    y[2] = np.sqrt(2.0) * C[0, 2]
    y[3] = C[1, 1]
    y[4] = np.sqrt(2.0) * C[1, 2]
    y[5] = C[2, 2]


@njit(cache=True, inline="always")
def _to_frame(F, C, out):
    """out = F^T C F."""
    for a in range(3):
        for b in range(3):
            s = 0.0
            for i in range(3):
                for j in range(3):
                    s += F[i, a] * C[i, j] * F[j, b]
            out[a, b] = s


@njit(cache=True, inline="always")
def _from_frame(F, C, out):
    """out = F C F^T."""
    for i in range(3):
        for j in range(3):
            s = 0.0
            for a in range(3):
                for b in range(3):
                    s += F[i, a] * C[a, b] * F[j, b]
            out[i, j] = s


@njit(cache=True)
def _pre1(L, F, Hli, r, xd, oy):
    """First pass of the preconditioner: c = L r; c_y = S^-1 c; C' = F^T C F; xd = Hli diag(C'); oy = the off-diagonal
    part of C' back in the grid frame, in y components."""
    sv = np.array([1.0, np.sqrt(2.0), np.sqrt(2.0), 1.0, np.sqrt(2.0), 1.0])
    c = np.empty(6)
    C = np.empty((3, 3))
    Cp = np.empty((3, 3))
    O = np.empty((3, 3))
    y = np.empty(6)
    for n in range(L.shape[0]):
        for i in range(6):
            s = 0.0
            for k in range(i + 1):
                s += L[n, i, k] * r[n, k]
            c[i] = s / sv[i]
        _y_to_mat(c, C)
        _to_frame(F[n], C, Cp)
        for a in range(3):
            s = 0.0
            for b in range(3):
                s += Hli[a, b] * Cp[b, b]
            xd[n, a] = s
        for a in range(3):
            Cp[a, a] = 0.0
        _from_frame(F[n], Cp, O)
        _mat_to_y(O, y)
        for i in range(6):
            oy[n, i] = y[i]


@njit(cache=True)
def _pre2(L, F, xd, xs, out):
    """Second pass: X' = the off-diagonal part of F^T Xs F with diag(X') = xd; X = F X' F^T; x_m = S^-1 x_y; out = L^T x_m."""
    sv = np.array([1.0, np.sqrt(2.0), np.sqrt(2.0), 1.0, np.sqrt(2.0), 1.0])
    Xl = np.empty((3, 3))
    Xp = np.empty((3, 3))
    X = np.empty((3, 3))
    y = np.empty(6)
    for n in range(L.shape[0]):
        for i in range(6):
            y[i] = xs[n, i]
        _y_to_mat(y, Xl)
        _to_frame(F[n], Xl, Xp)
        for a in range(3):
            Xp[a, a] = xd[n, a]
        _from_frame(F[n], Xp, X)
        _mat_to_y(X, y)
        for i in range(6):
            y[i] = y[i] / sv[i]
        for i in range(6):
            s = 0.0
            for k in range(i, 6):
                s += L[n, k, i] * y[k]
            out[n, i] = s


# ----------------------------------------------------------------------------- the interface of the path script

def hessian_vector(soft, m6, v6, delta=DELTA, out=None):
    """Equation (11): (grad E(m + eps v) - grad E(m - eps v)) / (2 eps), eps = delta / max|v| over the interior
    components, by two calls of soft.evaluate (m5_64_energy.Soft). m6, v6: float64 (N, N, N, 6); the face nodes of v6
    are ignored. Returns float64 (N, N, N, 6) with the faces 0 (written into out when given). A direction that is 0
    on every interior component returns zeros without a call. Non-finite values are passed through."""
    N = soft.N
    m6 = np.asarray(m6, float).reshape(N, N, N, 6)
    v6 = np.asarray(v6, float).reshape(N, N, N, 6)
    if out is None:
        out = np.zeros((N, N, N, 6))
    vi = v6[1:-1, 1:-1, 1:-1]
    vmax = float(np.max(np.abs(vi)))
    if vmax == 0.0:
        out[...] = 0.0
        return out
    eps = delta / vmax
    f = m6.copy()
    f[1:-1, 1:-1, 1:-1] += eps * vi
    gp = soft.evaluate(f.reshape(-1), True)["grad"]
    f[1:-1, 1:-1, 1:-1] = m6[1:-1, 1:-1, 1:-1] - eps * vi
    gm = soft.evaluate(f.reshape(-1), True)["grad"]
    np.subtract(gp.reshape(N, N, N, 6), gm.reshape(N, N, N, 6), out=out)
    out *= 1.0 / (2.0 * eps)
    return out


def power_estimate(soft, m6, steps=POWER_STEPS, seed=POWER_SEED, delta=DELTA):
    """The 30-step estimate of the largest eigenvalue of H in the Euclidean product of the interior components
    (amendment 4 section III (10)). See the note of the interface for the keys of the result."""
    t0 = time.time()
    N = soft.N
    m6 = np.ascontiguousarray(np.asarray(m6, float).reshape(N, N, N, 6))
    v = np.zeros((N, N, N, 6))
    rng = np.random.default_rng(seed)
    v[1:-1, 1:-1, 1:-1] = rng.standard_normal((N - 2, N - 2, N - 2, 6))
    v /= np.sqrt(np.sum(v * v))
    w = np.zeros_like(v)
    hist = []
    finite = True
    prods = 0
    for _ in range(steps):
        hessian_vector(soft, m6, v, delta, out=w)
        prods += 1
        if not np.all(np.isfinite(w)):
            finite = False
            break
        hist.append(float(np.sum(v * w)))
        nw = float(np.sqrt(np.sum(w * w)))
        if nw == 0.0:
            break
        np.multiply(w, 1.0 / nw, out=v)
    return dict(lam_max=(hist[-1] if (finite and hist) else None), history=hist, products=prods,
                node_evals=int(2 * prods * N ** 3), finite=finite, seed=seed, steps=steps, delta=delta,
                wall_s=time.time() - t0)


# ----------------------------------------------------------------------------- the operator of the print

class NonFinite(Exception):
    pass


class Op:
    """The standard form of (10) at the field m6 of the model soft: the products of (11), the factors of G, the
    preconditioner and the reference vectors. Vectors of the standard form and interior fields are flat arrays of
    (N - 2)^3 nodes times 6 components in C order."""

    def __init__(self, soft, m6, metric_fail=False, frames=True):
        self.soft = soft
        N = soft.N
        self.N = N
        self.h = float(soft.h)
        self.h3 = self.h ** 3
        self.K = float(soft.K)
        self.x = soft.x
        self.m6 = np.ascontiguousarray(np.asarray(m6, float).reshape(N, N, N, 6))
        ni = N - 2
        self.ni, self.nn = ni, ni ** 3
        self.n = self.nn * 6
        A = np.zeros((N, N, N, 6, 6))
        EV.a_field(self.m6, Q.AVERAGED, self.h, EN.C2, EN.C4, Q.IDX, EV.PA, EV.PB, A)
        Ai = np.ascontiguousarray(A[1:-1, 1:-1, 1:-1]).reshape(self.nn, 6, 6)
        del A
        if metric_fail:
            # the failing input of H1: the off-diagonal components without their factor 2 in the c2 part (wn = 1 inside)
            for c in (1, 2, 4):
                Ai[:, c, c] -= 2.0 * EN.C2
        self.L = np.empty((self.nn, 6, 6))
        bad = _chol_all(Ai, self.h3, self.L)
        del Ai
        if bad:
            raise ValueError(f"the metric is not positive at {bad} nodes")
        self.products = 0
        self._m = np.empty((self.nn, 6))
        self._v6 = np.zeros((N, N, N, 6))
        self._hv = np.zeros((N, N, N, 6))
        self._g = np.empty((self.nn, 6))
        if frames:
            Mi = EN.from6(np.ascontiguousarray(self.m6[1:-1, 1:-1, 1:-1]))
            lam = np.empty((ni, ni, ni, 3))
            F = np.empty((ni, ni, ni, 3, 3))
            EN.eig_field(Mi, lam, F)
            self.F = np.ascontiguousarray(F.reshape(self.nn, 3, 3))
            kl, Hl = ST.rest_matrix(self.K, self.h)
            self.Hli = np.ascontiguousarray(np.linalg.inv(self.h3 * Hl))
            k = np.arange(1, ni + 1)
            mu = 4.0 * np.sin(np.pi * k / (2.0 * (N - 1))) ** 2
            self.lap = 2.0 * self.h * EN.C2 * (mu[:, None, None] + mu[None, :, None] + mu[None, None, :])
            self._xd = np.empty((self.nn, 3))
            self._oy = np.empty((self.nn, 6))

    # coordinates
    def interior(self, f6):
        return np.ascontiguousarray(np.asarray(f6, float).reshape(self.N, self.N, self.N, 6)[1:-1, 1:-1, 1:-1]).reshape(-1)

    def m_of_u(self, u):
        out = np.empty((self.nn, 6))
        _solve_LT(self.L, np.ascontiguousarray(u).reshape(self.nn, 6), out)
        return out.reshape(-1)

    def u_of_m(self, m):
        out = np.empty((self.nn, 6))
        _mul_LT(self.L, np.ascontiguousarray(m).reshape(self.nn, 6), out)
        return out.reshape(-1)

    def std_of_cov(self, g):
        """L^-1 g for a covector g of the interior components (so |L^-1 g| is the G^-1-norm of g)."""
        out = np.empty((self.nn, 6))
        _solve_L(self.L, np.ascontiguousarray(g).reshape(self.nn, 6), out)
        return out.reshape(-1)

    def cov_of_std(self, w):
        out = np.empty((self.nn, 6))
        _mul_L(self.L, np.ascontiguousarray(w).reshape(self.nn, 6), out)
        return out.reshape(-1)

    def g_norm(self, m):
        return float(np.linalg.norm(self.u_of_m(m)))

    def ginv_norm(self, g):
        return float(np.linalg.norm(self.std_of_cov(g)))

    def full(self, m_int, out=None):
        out = np.zeros((self.N, self.N, self.N, 6)) if out is None else out
        out[1:-1, 1:-1, 1:-1] = np.asarray(m_int).reshape(self.ni, self.ni, self.ni, 6)
        return out

    # products
    def hv_m(self, m_int, delta=DELTA):
        """H v for v given by its interior components; returns the interior covector (one product)."""
        self._v6[1:-1, 1:-1, 1:-1] = np.asarray(m_int).reshape(self.ni, self.ni, self.ni, 6)
        hessian_vector(self.soft, self.m6, self._v6, delta, out=self._hv)
        self.products += 1
        g = np.ascontiguousarray(self._hv[1:-1, 1:-1, 1:-1]).reshape(-1)
        if not np.all(np.isfinite(g)):
            raise NonFinite("a product held a non-finite value")
        return g

    def apply_one(self, u, delta=DELTA, out=None):
        """L^-1 H L^-T u (one product of (11))."""
        _solve_LT(self.L, np.ascontiguousarray(u, dtype=float).reshape(self.nn, 6), self._m)
        g = self.hv_m(self._m, delta)
        out = np.empty(self.n) if out is None else out
        _solve_L(self.L, g.reshape(self.nn, 6), out.reshape(self.nn, 6))
        return out

    def apply_block(self, U):
        U = np.asarray(U, float)
        if U.ndim == 1:
            return self.apply_one(U)
        out = np.empty_like(U)
        col = np.empty(self.n)
        for j in range(U.shape[1]):
            col[:] = U[:, j]
            out[:, j] = self.apply_one(col)
        return out

    # the preconditioner
    def precond_one(self, r, out=None):
        _pre1(self.L, self.F, self.Hli, np.ascontiguousarray(r, dtype=float).reshape(self.nn, 6), self._xd, self._oy)
        s = sfft.dstn(self._oy.reshape(self.ni, self.ni, self.ni, 6), type=1, axes=(0, 1, 2), norm="ortho", workers=1)
        s /= self.lap[..., None]
        s = sfft.dstn(s, type=1, axes=(0, 1, 2), norm="ortho", workers=1)
        out = np.empty(self.n) if out is None else out
        _pre2(self.L, self.F, self._xd, np.ascontiguousarray(s).reshape(self.nn, 6), out.reshape(self.nn, 6))
        return out

    def precond_block(self, R):
        R = np.asarray(R, float)
        if R.ndim == 1:
            return self.precond_one(R)
        out = np.empty_like(R)
        col = np.empty(self.n)
        for j in range(R.shape[1]):
            col[:] = R[:, j]
            out[:, j] = self.precond_one(col)
        return out

    def grad_int(self):
        return self.interior(self.soft.evaluate(self.m6.reshape(-1), True)["grad"])

    def energy(self, m6=None):
        return float(self.soft.evaluate((self.m6 if m6 is None else m6).reshape(-1), False)["E"])


# ----------------------------------------------------------------------------- reference vectors, spans, classes

def translations(op):
    """t_i = d_i M by the central difference at the interior nodes, as interior vectors (m components)."""
    z, h = op.m6, op.h
    out = [(z[2:, 1:-1, 1:-1] - z[:-2, 1:-1, 1:-1]) / (2 * h), (z[1:-1, 2:, 1:-1] - z[1:-1, :-2, 1:-1]) / (2 * h),
           (z[1:-1, 1:-1, 2:] - z[1:-1, 1:-1, :-2]) / (2 * h)]
    return [np.ascontiguousarray(t).reshape(-1) for t in out]


def rotations(op, center, tr=None):
    """r_k = eps_kab (x_a - c_a) d_b M about the center, as interior vectors."""
    tr = translations(op) if tr is None else tr
    xi = op.x[1:-1]
    P = [(xi - center[0])[:, None, None, None], (xi - center[1])[None, :, None, None], (xi - center[2])[None, None, :, None]]
    T = [t.reshape(op.ni, op.ni, op.ni, 6) for t in tr]
    out = []
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        out.append(np.ascontiguousarray(P[a] * T[b] - P[b] * T[a]).reshape(-1))
    return out


def energy_centroid(op):
    """The energy centroid and r_E of section 3 (h) (m5_64_reads.texture, unchanged)."""
    M = EN.from6(op.m6)
    lam = np.empty(M.shape[:3] + (3,))
    F = np.empty(M.shape)
    EN.eig_field(np.ascontiguousarray(M), lam, F)
    tx = RD.texture(M, op.x, op.h, op.K, lam)
    return np.array(tx["centroid"]), float(tx["r_E"]), tx


class Spans:
    """G-orthonormal bases of the translation and rotation spans in the standard form."""

    def __init__(self, op, tr_m, rot_m):
        self.tr_m, self.rot_m = tr_m, rot_m
        Ut = np.stack([op.u_of_m(t) for t in tr_m], 1)
        Ur = np.stack([op.u_of_m(r) for r in rot_m], 1)
        self.Qt, _ = np.linalg.qr(Ut)
        self.Qr, _ = np.linalg.qr(Ur)
        self.cos = [float(c) for c in np.linalg.svd(self.Qt.T @ self.Qr, compute_uv=False)]

    def overlaps(self, u):
        u = u / np.linalg.norm(u)
        return float(np.sum((self.Qt.T @ u) ** 2)), float(np.sum((self.Qr.T @ u) ** 2))


def classify(o_t, o_r):
    if o_t >= CLASS_BAR:
        return TRANS
    if o_r >= CLASS_BAR:
        return ROT
    return OTHER


def smooth_random(op, rng, sigma=SMOOTH_SIGMA):
    """A standard normal field on the whole grid, each component smoothed by a Gaussian of sigma spacings (faces
    taken as zero beyond the grid), as an interior vector."""
    f = rng.standard_normal((op.N, op.N, op.N, 6))
    for c in range(6):
        f[..., c] = ndimage.gaussian_filter(f[..., c], sigma, mode="constant")
    return op.interior(f)


# ----------------------------------------------------------------------------- the solver

def write_json(path, d):
    ST.write_json(Path(path), d)


class PowerWrap(Exception):
    """A power warning at a checkpoint boundary: the state is on disk; the process exits with code 75 and writes no
    end file, and the same command later resumes where it stopped."""


class SimKill(Exception):
    """The script's own checks only: a process killed at a chosen point of a run."""


_KILL_AT = {}  # the script's own checks only: {"before_save" or "after_save": chunk number}


def save_ckpt(work, X, st):
    """One atomic file per chunk holding the block, the counters and the fresh check together (ckpt.npz); state.json
    is a readable copy, never read back."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / "ckpt.tmp.npz"
    np.savez(tmp, X=X, state=np.array(json.dumps(RD.jsonable(st))))
    os.replace(tmp, work / "ckpt.npz")
    write_json(work / "state.json", st)


def load_ckpt(work):
    f = Path(work) / "ckpt.npz"
    if not f.exists():
        return None
    with np.load(f, allow_pickle=False) as d:
        return np.array(d["X"]), json.loads(str(d["state"]))


def wrap_up(guard):
    if guard is None:
        return False
    try:
        return bool(guard.wrap_up())
    except Exception:  # noqa: BLE001
        return False


def cap_epoch():
    try:
        return float(CAP_FILE.read_text().split()[0])
    except Exception:  # noqa: BLE001
        return None


def fresh_check(op, X, lam, tau, npairs=NPAIRS):
    """The end rule on the stored block: fresh products of the lowest npairs vectors; theta = u^T A u, residual
    |A u - theta u| (u unit). Returns the pairs in ascending theta order of the Ritz values."""
    order = np.argsort(lam)[:npairs]
    pairs = []
    w = np.empty(op.n)
    for i in order:
        u = X[:, i] / np.linalg.norm(X[:, i])
        op.apply_one(u, out=w)
        th = float(u @ w)
        r = float(np.linalg.norm(w - th * u))
        pairs.append(dict(index=int(i), ritz=float(lam[i]), theta=th, resid=r))
    return dict(pairs=pairs, converged=bool(all(p["resid"] <= tau for p in pairs)), tau=tau)


def run_solver(op, X0, work, tau, log, deadline=None, guard=None, precond=True, cap_iter=CAP_ITER, cap_prod=CAP_PROD,
               chunk=CHUNK, npairs=NPAIRS, tag="run", solver_tol=None, stop_at_solver_tol=False):
    """One run of amendment 4 section III (3), resumable from work/ckpt.npz. Each chunk is one call of lobpcg of at
    most `chunk` iterations from the current block (the block lobpcg returned at the end of the previous call); after
    it the end rule is checked on the returned block with fresh products, and the block, the counters and the check
    are saved together in one atomic file (a process killed before that save repeats the chunk from the old block).
    Before each chunk: past the wall cap the run ends CUT (its state on disk); on a power warning PowerWrap is raised
    (the state on disk; the caller exits 75 with no end file). Ends: CONVERGED, CAPPED (250 iterations or 3000
    products of the solver), CUT, ABNORMAL (a non-finite product or a solver failure), and, with stop_at_solver_tol
    (control H2 only), SOLVER TOL when lobpcg stops with every residual of its own at or below its tolerance. The
    solver's own tolerance is tau / 2 unless solver_tol is given. Returns (state, X, lam)."""
    stol = 0.5 * tau if solver_tol is None else solver_tol
    work = Path(work) if work is not None else None
    ck = load_ckpt(work) if work is not None else None
    if ck is not None:
        X, st = ck
        log(f"{tag}: resumed at iteration {st['iterations']}, products {st['solver_products']}, end {st['end']}")
    else:
        X = np.array(X0, float, copy=True)
        st = dict(tag=tag, tau=tau, solver_tol=stol, precond=bool(precond), cap_iter=cap_iter, cap_prod=cap_prod, chunk=chunk,
                  iterations=0, solver_products=0, check_products=0, chunks=[], end=None, lam=None, check=None)
    calls = dict(n=0, cols=0)

    def A_mat(U):
        U = np.asarray(U)
        calls["n"] += 1
        calls["cols"] += 1 if U.ndim == 1 else U.shape[1]
        return op.apply_block(U)

    Aop = LinearOperator((op.n, op.n), matvec=A_mat, matmat=A_mat, dtype=float)
    Mop = LinearOperator((op.n, op.n), matvec=op.precond_block, matmat=op.precond_block, dtype=float) if precond else None
    while st["end"] is None:
        if deadline is not None and time.time() >= deadline:
            st["end"] = "CUT"
            st["cut_reason"] = "the wall cap"
            break
        if wrap_up(guard):
            log(f"{tag}: power warning at a checkpoint boundary, state on disk")
            raise PowerWrap(tag)
        left_it = cap_iter - st["iterations"]
        left_pr = cap_prod - st["solver_products"]
        k = min(chunk, left_it, (left_pr - 2 * BLOCK) // BLOCK)
        if k < 1:
            st["end"] = "CAPPED"
            break
        calls["n"] = calls["cols"] = 0
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # restartControl 1000: no forced restart inside a call (each chunk starts from fresh products of its
                # block), so that the calls of the operator are the start block, one per iteration and the final one
                lam, Xn, rh = lobpcg(Aop, X, M=Mop, largest=False, tol=stol, maxiter=k - 1, restartControl=1000,
                                     retResidualNormsHistory=True)
        except Exception as e:  # noqa: BLE001
            st["end"] = "ABNORMAL"
            st["abnormal"] = str(e) if isinstance(e, NonFinite) else f"solver: {type(e).__name__}: {e}"
            st["solver_products"] += calls["cols"]
            break
        iters = max(calls["n"] - 2, 0)
        o = np.argsort(lam)
        lam = np.asarray(lam)[o]
        Xc = np.ascontiguousarray(Xn[:, o])
        p0 = op.products
        try:
            chk = fresh_check(op, Xc, lam, tau, npairs)
        except NonFinite as e:
            st["iterations"] += iters
            st["solver_products"] += calls["cols"]
            st["end"] = "ABNORMAL"
            st["abnormal"] = f"end-rule check: {e}"
            break
        X = Xc
        st["iterations"] += iters
        st["solver_products"] += calls["cols"]
        st["check_products"] += op.products - p0
        st["lam"] = [float(v) for v in lam]
        st["check"] = chk
        last = [float(v) for v in np.asarray(rh[-1]).ravel()] if len(rh) else None
        st["chunks"].append(dict(iterations=iters, products=calls["cols"], ritz=st["lam"], solver_resid=last,
                                 theta=[p["theta"] for p in chk["pairs"]], resid=[p["resid"] for p in chk["pairs"]],
                                 converged=chk["converged"], wall=time.time() - t0, at=time.time()))
        log(f"{tag}: it {st['iterations']} products {st['solver_products']}+{st['check_products']} lowest "
            f"{chk['pairs'][0]['theta']:.8g} max resid {max(p['resid'] for p in chk['pairs']):.3e} converged {chk['converged']}")
        if chk["converged"]:
            st["end"] = "CONVERGED"
        elif stop_at_solver_tol and iters < k and last is not None and max(last) <= stol:
            st["end"] = "SOLVER TOL"
        elif st["iterations"] >= cap_iter or cap_prod - st["solver_products"] < 3 * BLOCK:
            st["end"] = "CAPPED"
        if _KILL_AT.get("before_save") == len(st["chunks"]):
            raise SimKill("before the save")
        if work is not None:
            save_ckpt(work, X, st)
        if _KILL_AT.get("after_save") == len(st["chunks"]):
            raise SimKill("after the save")
    if work is not None:
        save_ckpt(work, X, st)
    return st, X, (np.asarray(st["lam"]) if st.get("lam") is not None else None)


def start_block(op, seed, refs_u=()):
    rng = np.random.default_rng(seed)
    cols = [np.asarray(r, float) for r in refs_u]
    while len(cols) < BLOCK:
        cols.append(rng.standard_normal(op.n))
    return np.stack(cols, 1)


# ----------------------------------------------------------------------------- H3 and H4 on an end

def h3_products(op, tr_m, log, fail=True):
    """H3: the seven G-unit test vectors (two white, two smoothed over three spacings, the three translations;
    generator 64041) at delta = 1e-5, 1e-6, 1e-7; the floor phi and the vector noise nu; met if both <= 1e-5. With
    fail, the failing input (the step 1e-2 in place of 1e-6) is read too."""
    rng = np.random.default_rng(SEED_H3)
    vecs = {"white0": rng.standard_normal(op.n), "white1": rng.standard_normal(op.n)}
    vecs["smooth0"] = smooth_random(op, rng)
    vecs["smooth1"] = smooth_random(op, rng)
    for i, t in enumerate(tr_m):
        vecs["t" + "xyz"[i]] = np.asarray(t, float).copy()
    for k in vecs:
        vecs[k] = vecs[k] / op.g_norm(vecs[k])
    names = list(vecs)
    steps = list(H3_STEPS) + ([H3_FAIL_STEP] if fail else [])
    Hv = {}
    R = {}
    asym = {}
    p0 = op.products
    for d in steps:
        Hv[d] = {k: op.hv_m(vecs[k], d) for k in names}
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
        return float(max(op.ginv_norm(Hv[da][k] - Hv[db][k]) for k in sm))

    phi = floor(1e-6, 1e-5, 1e-7)
    nu = noise(1e-5, 1e-6)
    out = dict(phi=phi, nu=nu, met=bool(phi <= H3_BAR and nu <= H3_BAR), bar=H3_BAR, R={f"{d:g}": R[d] for d in steps},
               asym={f"{d:g}": asym[d] for d in steps}, noise_all={f"{k}": op.ginv_norm(Hv[1e-5][k] - Hv[1e-6][k]) for k in sm})
    if fail:
        pf = floor(H3_FAIL_STEP, 1e-5, 1e-7)
        nf = noise(1e-5, H3_FAIL_STEP)
        moved = {k: abs(R[H3_FAIL_STEP][k] - R[1e-6][k]) for k in tn}
        out["fail_input"] = dict(step=H3_FAIL_STEP, phi=pf, nu=nf, fails=bool(not (pf <= H3_BAR and nf <= H3_BAR)),
                                 translation_quotients_moved=moved, largest_move=float(max(moved.values())))
    out["products"] = op.products - p0
    log(f"H3: phi {phi:.3e} nu {nu:.3e} met {out['met']}" + (f"; failing input phi {out['fail_input']['phi']:.3e} nu "
        f"{out['fail_input']['nu']:.3e} fails {out['fail_input']['fails']}" if fail else ""))
    return out


def h4_classes(op, spans, log):
    """H4: sqrt(o) t^ + sqrt(1 - o) w and sqrt(o) r^ + sqrt(1 - o) w (t^, r^ G-unit in the spans, w G-orthogonal to
    both, smoothed random of generator 6410), o = 0.8 and 0.2; the overlaps against o within 1e-10 and the classes
    TRANSLATION-LIKE, OTHER, ROTATION-LIKE, OTHER. The failing input: the spans orthonormalized in the raw six
    components and the overlap read there."""
    rng = np.random.default_rng(SEED_H4)
    w = op.u_of_m(smooth_random(op, rng))
    Qa, _ = np.linalg.qr(np.concatenate([spans.Qt, spans.Qr], 1))
    w = w - Qa @ (Qa.T @ w)
    w /= np.linalg.norm(w)
    Qm_t, _ = np.linalg.qr(np.stack(spans.tr_m, 1))
    Qm_r, _ = np.linalg.qr(np.stack(spans.rot_m, 1))
    expected = [TRANS, OTHER, ROT, OTHER]
    cases = []
    for span, s in (("translation", spans.Qt[:, 0]), ("rotation", spans.Qr[:, 0])):
        for o in H4_BUILT:
            u = np.sqrt(o) * s + np.sqrt(1.0 - o) * w
            ot, orr = spans.overlaps(u)
            m = op.m_of_u(u)
            m /= np.linalg.norm(m)
            bt = float(np.sum((Qm_t.T @ m) ** 2))
            br = float(np.sum((Qm_r.T @ m) ** 2))
            cases.append(dict(span=span, built=o, o_t=ot, o_r=orr, cls=classify(ot, orr),
                              error=abs((ot if span == "translation" else orr) - o), raw_o_t=bt, raw_o_r=br, raw_cls=classify(bt, br)))
    met = all(c["error"] <= H4_TOL for c in cases) and [c["cls"] for c in cases] == expected
    fails = [c["raw_cls"] for c in cases] != expected or any(abs((c["raw_o_t"] if c["span"] == "translation" else c["raw_o_r"]) - c["built"]) > H4_TOL
                                                            for c in cases)
    out = dict(met=bool(met), expected=expected, cases=cases, span_cosines=spans.cos, fail_input=dict(fails=bool(fails),
               raw_classes=[c["raw_cls"] for c in cases], raw_overlaps=[c["raw_o_t"] if c["span"] == "translation" else c["raw_o_r"] for c in cases]))
    log(f"H4: met {out['met']} classes {[c['cls'] for c in cases]} errors {[f'{c['error']:.1e}' for c in cases]}; failing input "
        f"overlaps {[round(v, 3) for v in out['fail_input']['raw_overlaps']]} classes {out['fail_input']['raw_classes']}")
    return out


def power_estimate_G(op, steps=POWER_STEPS, seed=POWER_SEED, delta=DELTA):
    """The largest w^2 of (10) by 30 power steps on the standard form, from the start vector of generator 6411 (the
    estimate printed with every label)."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(op.n)
    v /= np.linalg.norm(v)
    w = np.empty(op.n)
    hist = []
    for _ in range(steps):
        op.apply_one(v, delta, out=w)
        hist.append(float(v @ w))
        v = w / np.linalg.norm(w)
    return dict(lam_max=hist[-1], history=hist, products=steps, seed=seed)


# ----------------------------------------------------------------------------- the reads of (5) and the labels

def weight_stats(op, u, cE, rE):
    w = (u.reshape(op.nn, 6) ** 2).sum(1)
    w = w / w.sum()
    xi = op.x[1:-1]
    X = np.stack(np.meshgrid(xi, xi, xi, indexing="ij"), -1).reshape(-1, 3)
    c = (w[:, None] * X).sum(0)
    rms = float(np.sqrt((w * ((X - c) ** 2).sum(1)).sum()))
    dE = np.sqrt(((X - cE) ** 2).sum(1))
    return dict(centroid=c.tolist(), rms_radius=rms, distance_from_energy_centroid=float(np.linalg.norm(c - cE)),
                share_within_rE=float(w[dE <= rE].sum()), peak_node=X[int(np.argmax(w))].tolist(), peak_weight=float(w.max()))


def lean(r):
    keep = ("B", "hopf", "hopf_int", "degree_int", "closure", "closure_robust", "top_closed_nodes", "closure_plaquettes",
            "slip_narrow", "slip_wide", "lower_closure", "min_margin", "counts", "rho_t", "rho_t_spacings")
    out = {k: r[k] for k in keep if k in r}
    tx = r.get("texture", {})
    out.update(h_min=tx.get("h_min", r.get("h_min")), g23_min=tx.get("g23_min", r.get("g23_min")))
    return RD.jsonable(out)


def negative_prints(op, u, theta, E0, g_std, cE, rE, spans_ok, spans, do_reads=True):
    """The prints of (5) for one vector of negative curvature: its value, g^T v and |g^T v| / |w^2|, its overlaps,
    its weight per node, and the reads of section 3 on m +- a v at the amplitudes whose largest component change is
    0.01 and 0.05 (the energy change against a^2 w^2 / 2)."""
    u = u / np.linalg.norm(u)
    gv = float(g_std @ u)
    d = dict(theta=theta, gTv=gv, gTv_over_w2=abs(gv) / abs(theta) if theta != 0 else None, weight=weight_stats(op, u, cE, rE))
    if spans_ok:
        ot, orr = spans.overlaps(u)
        d.update(o_t=ot, o_r=orr, cls=classify(ot, orr))
    if do_reads:
        v = op.m_of_u(u)
        vmax = float(np.abs(v).max())
        d["reads"] = []
        for amp in READ_AMPS:
            a = amp / vmax
            for sgn in (1.0, -1.0):
                f = op.m6.copy()
                f[1:-1, 1:-1, 1:-1] += sgn * a * v.reshape(op.ni, op.ni, op.ni, 6)
                E = op.energy(f)
                r = RD.read_state(EN.from6(f), op.x, K=op.K)
                d["reads"].append(dict(amplitude=amp, sign=sgn, a=a, dE=E - E0, quad=0.5 * a * a * theta,
                                       lin=sgn * a * gv, read=lean(r)))
    return d


LABELS = ("NOT RUN", "PRODUCTS NOT CONTROLLED", "NEGATIVE DIRECTION", "NEGATIVE DIRECTION, CLASS NOT READ",
          "NEGATIVE ALONG SOFT DIRECTIONS ONLY", "CUT", "NO NEGATIVE DIRECTION, CONVERGED", "NOT CONVERGED AT CAP", "no label")


def he_label(rec, tau=TAU):
    """The label of (6) by the first test that holds. rec: not_run (str or None), h3_met, h4_met, cut (bool), runs
    {"A", "B"}: end and vectors [{theta, below (both recomputed quotients below -10 phi), cls}], lowest (theta)."""
    if rec.get("not_run"):
        return 1, LABELS[0]
    if not rec.get("h3_met"):
        return 2, LABELS[1]
    runs = rec.get("runs", {})
    neg = [v for r in runs.values() for v in r.get("vectors", []) if v.get("below")]
    h4 = bool(rec.get("h4_met"))
    if h4 and any(v.get("cls") == OTHER for v in neg):
        return 3, LABELS[2]
    if (not h4) and neg:
        return 4, LABELS[3]
    if neg and all(v.get("cls") in (TRANS, ROT) for v in neg):
        return 5, LABELS[4]
    if rec.get("cut"):
        return 6, LABELS[5]
    a, b = runs.get("A", {}), runs.get("B", {})
    if (a.get("end") == "CONVERGED" and b.get("end") == "CONVERGED" and a.get("lowest") is not None
            and b.get("lowest") is not None and abs(a["lowest"] - b["lowest"]) <= 2 * tau and min(a["lowest"], b["lowest"]) > tau):
        return 7, LABELS[6]
    if any(r.get("end") == "CAPPED" for r in runs.values()):
        return 8, LABELS[7]
    return 9, LABELS[8]


SENTENCE_7 = ("within the floor of the products and the end rule, the Hessian of the lattice functional at the end is "
              "positive definite on this grid at this K; a mode absent from both starts can be missed; the end is not "
              "stationary, and the distance d of (5) is printed beside")


# ----------------------------------------------------------------------------- stored ends

def stored_end(src, N):
    kind, name = src
    base = KDIR / kind / "rows"
    z = np.asarray(np.load(base / name / "cont" / "end.npz", allow_pickle=False)["z"], float).reshape(N, N, N, 6)
    rec = json.loads((base / f"{name}.end.json").read_text())
    return z, rec


def check_end(key):
    """The energy of a stored end at its own K through Soft.evaluate against the E of its end file (printed digits:
    three decimals, as in the findings)."""
    src, K, N = STORED_ENDS[key]
    z, rec = stored_end(src, N)
    E = float(EN.Soft(N, K).evaluate(z.reshape(-1), False)["E"])
    Er = float(rec["E"])
    return dict(end=key, file=f"{src[0]}/rows/{src[1]}/cont/end.npz", K=K, N=N, E_code=E, E_record=Er, abs_diff=abs(E - Er),
                printed_code=f"{E:.3f}", printed_record=f"{Er:.3f}", equal=f"{E:.3f}" == f"{Er:.3f}")


# ----------------------------------------------------------------------------- a row HE

def control_met(ctrl_dir, cid):
    f = Path(ctrl_dir) / cid / "result.json"
    if not f.exists():
        return False, "no result file"
    d = json.loads(f.read_text())
    return bool(d.get("met")), f"try {d.get('try')}, met {d.get('met')}"


def h3_retry_prepare(out, reason):
    """--h3-retry: a row that ended PRODUCTS NOT CONTROLLED is run again with H3 on the same end, at most three tries
    of H3 in all (section 7); the earlier end file and H3 record are kept under their try number."""
    out = Path(out)
    ef = out / "end.json"
    if not ef.exists():
        raise SystemExit("--h3-retry: the row has no end file")
    e = json.loads(ef.read_text())
    if e.get("end") != LABELS[1]:
        raise SystemExit(f"--h3-retry applies only to a row that ended {LABELS[1]} (this one: {e.get('end')})")
    tf = out / "h3_tries.json"
    tries = json.loads(tf.read_text()) if tf.exists() else [dict(attempt=1, reason="the row's first run", at=e.get("finished"))]
    n = len(tries) + 1
    if n > TRY_LIMIT:
        raise SystemExit("three tries of H3 used on this end")
    os.replace(ef, out / f"end_h3try{n - 1}.json")
    if (out / "h3.json").exists():
        os.replace(out / "h3.json", out / f"h3_try{n - 1}.json")
    tries.append(dict(attempt=n, reason=str(reason), at=time.time()))
    write_json(tf, tries)
    return n


def run_row(rid, out, spec=None, field=None, ctrl_dir=None, deadline=None, caps=None, do_reads=True, stored_check=True,
            guard="default", h3_retry=None):
    """One row HE (amendment 4 section III), resumable from out/. spec, field, ctrl_dir, caps, guard: overrides for the
    script's own checks on toys. end.json (atomic) is written whatever happens, except on a power warning (PowerWrap:
    the state on disk, no end file; the command line exits 75). h3_retry (a reason): rerun H3 on a row that ended
    PRODUCTS NOT CONTROLLED (h3_retry_prepare)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ef = out / "end.json"
    h3_try = None
    if h3_retry is not None:
        h3_try = h3_retry_prepare(out, h3_retry)
    if ef.exists():
        print("already ended:", json.loads(ef.read_text()).get("end"))
        return json.loads(ef.read_text())
    log = ST.make_logger(out / "log.txt")
    if h3_try is not None:
        log(f"H3 try {h3_try} on this end: {h3_retry}")
    spec = dict(ROWS[rid]) if spec is None else spec
    ctrl_dir = CONTROLS_DIR if ctrl_dir is None else Path(ctrl_dir)
    deadline = cap_epoch() if deadline is None else deadline
    caps = dict(iter=CAP_ITER, prod=CAP_PROD, chunk=CHUNK, tau=TAU) if caps is None else caps
    N, K = spec["N"], spec["K"]
    base = dict(id=rid, N=N, K=K, h=float(EN.grid(N)[1]), end_source=spec.get("end"), deadline=deadline, tau=caps["tau"],
                caps=dict(iterations=caps["iter"], products=caps["prod"]), block=BLOCK, pairs=NPAIRS, delta=DELTA)
    tf = out / "h3_tries.json"
    base["h3_tries"] = json.loads(tf.read_text()) if tf.exists() else None
    ctx = dict(label=None, test=None, H3=dict(ran=False, met=None, phi=None, nu=None))
    log(f"starts {rid} N {N} K {K} deadline {deadline}")

    def finish(d):
        d = dict(base, **d)
        d.setdefault("H3", ctx["H3"])
        d["finished"] = time.time()
        write_json(ef, d)
        log(f"END {d.get('end')} (test {d.get('label_test')})")
        return d

    try:
        return _row_body(rid, out, spec, field, ctrl_dir, deadline, caps, do_reads, stored_check, guard, log, base, ctx, finish)
    except (PowerWrap, SimKill, KeyboardInterrupt):
        raise
    except Exception as e:  # noqa: BLE001
        import traceback
        err = f"{type(e).__name__}: {e}"
        log(f"error: {err}")
        if ctx["label"] is not None:
            return finish(dict(end=ctx["label"], label_test=ctx["test"], error=err, prints="not read",
                               note="the label was decided before the error; the prints after it are not read",
                               traceback=traceback.format_exc(), **ctx.get("partial", {})))
        return finish(dict(end="ABNORMAL", label="no label", label_test=None, error=err, traceback=traceback.format_exc()))


def _row_body(rid, out, spec, field, ctrl_dir, deadline, caps, do_reads, stored_check, guard, log, base, ctx, finish):
    N, K = spec["N"], spec["K"]
    h1, h1w = control_met(ctrl_dir, "H1")
    h2, h2w = control_met(ctrl_dir, "H2")
    base["controls"] = dict(H1=h1w, H2=h2w)
    if not (h1 and h2):
        why = "H1 not met" if not h1 else "H2 not met"
        return finish(dict(end="NOT RUN", label_test=1, reason=why, evals=0))
    began_f = out / "products_began.json"

    def past_cap():
        return deadline is not None and time.time() >= deadline

    if past_cap() and not began_f.exists():
        return finish(dict(end="NOT RUN", label_test=1, reason="the wall cap passed before its first product", evals=0))
    if not (out / "started.json").exists():
        write_json(out / "started.json", dict(started=time.time()))
    guard = ST.power_guard(log) if guard == "default" else guard

    def boundary():
        """A checkpoint boundary: a power warning raises PowerWrap (the state on disk); returns True past the cap."""
        if wrap_up(guard):
            log("power warning at a checkpoint boundary, state on disk")
            raise PowerWrap(rid)
        return past_cap()

    soft = EN.Soft(N, K, half=spec.get("half", EN.HALF))
    if field is None:
        z, rec = stored_end(spec["end"], N)
        if stored_check:
            ck_f = out / "ends_check.json"
            if ck_f.exists():
                ck = json.loads(ck_f.read_text())
            else:
                E = float(soft.evaluate(z.reshape(-1), False)["E"])
                ck = dict(E_code=E, E_record=float(rec["E"]), abs_diff=abs(E - float(rec["E"])),
                          equal=f"{E:.3f}" == f"{float(rec['E']):.3f}")
                write_json(ck_f, ck)
            base["ends_check"] = ck
            log(f"stored end: E {ck['E_code']:.10f} record {ck['E_record']:.10f} equal to the printed digits {ck['equal']}")
            if not ck["equal"]:
                return finish(dict(end="no label", label_test=9, reason="the stored end does not match its record", evals=N ** 3))
    else:
        z = np.asarray(field, float).reshape(N, N, N, 6)
    op = Op(soft, z)
    E0 = op.energy()
    cE, rE, tex = energy_centroid(op)
    tr = translations(op)
    rot = rotations(op, cE, tr)
    spans = Spans(op, tr, rot)
    g_std = op.std_of_cov(op.grad_int())
    base.update(E0=E0, energy_centroid=cE.tolist(), r_E=rE, g_Ginv=float(np.linalg.norm(g_std)), span_cosines=spans.cos,
                tx_G=float(op.g_norm(tr[0])))

    def cut_end(where, h3=None, h4=None):
        """Past the cap at a boundary before the runs: the label of (6) with no run (tests 3 to 5 have no value)."""
        test, label = he_label(dict(not_run=None, h3_met=True if h3 is None else h3["met"], h4_met=bool(h4 and h4["met"]),
                                    cut=True, runs={}), caps["tau"])
        return finish(dict(end=label, label_test=test, cut=True, cut_reason=f"the wall cap, {where}", h3=h3,
                           products=(h3 or {}).get("products", 0), evals=2 * N ** 3 * (h3 or {}).get("products", 0) + 3 * N ** 3))

    # H3, the first product of the row
    h3_f = out / "h3.json"
    if h3_f.exists():
        h3 = json.loads(h3_f.read_text())
    else:
        if boundary():
            if not began_f.exists():
                return finish(dict(end="NOT RUN", label_test=1, reason="the wall cap passed before its first product", evals=0))
            return cut_end("before H3")
        if not began_f.exists():
            write_json(began_f, dict(at=time.time()))
        h3 = h3_products(op, tr, log, fail=True)
        write_json(h3_f, h3)
    tries = base.get("h3_tries")
    ctx["H3"] = dict(ran=True, met=h3["met"], phi=h3["phi"], nu=h3["nu"], attempt=len(tries) if tries else 1)
    if not h3["met"]:
        return finish(dict(end=LABELS[1], label_test=2, h3=h3, products=h3["products"], evals=2 * N ** 3 * h3["products"] + 3 * N ** 3))
    phi = h3["phi"]
    # H4
    h4_f = out / "h4.json"
    if h4_f.exists():
        h4 = json.loads(h4_f.read_text())
    else:
        if boundary():
            return cut_end("before H4", h3)
        h4 = h4_classes(op, spans, log)
        write_json(h4_f, h4)
    # runs A and B (run_solver tests the cap and the power warning before each of its chunks, so before run B too)
    refs_u = [op.u_of_m(r) for r in tr + rot if np.abs(r).max() > 0]
    runs = {}
    blocks = {}
    cut = False
    for tag, seed, refs in (("A", SEED_A, refs_u), ("B", SEED_B, ())):
        st, X, lam = run_solver(op, start_block(op, seed, refs), out / f"run{tag}", caps["tau"], log, deadline=deadline,
                                guard=guard, cap_iter=caps["iter"], cap_prod=caps["prod"], chunk=caps["chunk"], tag=f"run {tag}")
        runs[tag] = st
        blocks[tag] = X
        if st["end"] == "CUT":
            cut = True
            break
    # the lowest 8 of each run's stored block; the recomputation at 1e-5 of those below -10 phi (tests 3 to 5 need it)
    neg_f = out / "vectors.json"
    vec_rec = json.loads(neg_f.read_text()) if neg_f.exists() else {}
    run_out = {}
    cand = []
    for tag, st in runs.items():
        X = blocks[tag]
        chk = st.get("check")
        vlist = []
        for p in (chk["pairs"] if chk else []):
            u = X[:, p["index"]] / np.linalg.norm(X[:, p["index"]])
            v = dict(index=p["index"], ritz=p["ritz"], theta=p["theta"], resid=p["resid"])
            ot, orr = spans.overlaps(u)
            v.update(o_t=ot, o_r=orr, cls=classify(ot, orr) if h4["met"] else None, below=False)
            if p["theta"] < -FLOOR_FACTOR * phi:
                key = f"{tag}{p['index']}"
                if key not in vec_rec:
                    th5 = float(u @ op.apply_one(u, 1e-5))
                    vec_rec[key] = dict(theta5=th5, below=bool(th5 < -FLOOR_FACTOR * phi))
                    write_json(neg_f, vec_rec)
                v.update(theta5=vec_rec[key]["theta5"], below=vec_rec[key]["below"])
                cand.append((key, u, v))
            vlist.append(v)
        run_out[tag] = dict(end=st["end"], iterations=st["iterations"], solver_products=st["solver_products"],
                            check_products=st["check_products"], lowest=(min(p["theta"] for p in chk["pairs"]) if chk else None),
                            vectors=vlist, chunks=st["chunks"], abnormal=st.get("abnormal"), cut_reason=st.get("cut_reason"))
    test, label = he_label(dict(not_run=None, h3_met=True, h4_met=h4["met"], cut=cut, runs=run_out), caps["tau"])
    ctx.update(label=label, test=test, partial=dict(runs=run_out, phi=phi, nu=h3["nu"], h3=h3))
    log(f"label {label} (test {test})")
    # the prints: each guarded, a failed print marked "not read" with its error; the label stands
    prints_err = {}
    pw_f = out / "power_G.json"
    if pw_f.exists():
        pw = json.loads(pw_f.read_text())
    elif cut or boundary():
        pw = dict(lam_max=None, products=0, not_read="the wall cap")
    else:
        try:
            pw = power_estimate_G(op)
            write_json(pw_f, pw)
            log(f"largest w^2 (30 power steps): {pw['lam_max']:.6g}")
        except Exception as e:  # noqa: BLE001
            pw = dict(lam_max=None, products=0, not_read=f"{type(e).__name__}: {e}")
            prints_err["power_G"] = pw["not_read"]
    for key, u, v in cand:
        if "prints" not in vec_rec[key]:
            reads = do_reads and not cut and h4["met"] and v["cls"] == OTHER
            if reads and boundary():
                reads = False
            try:
                vec_rec[key]["prints"] = RD.jsonable(negative_prints(op, u, v["theta"], E0, g_std, cE, rE, h4["met"], spans, do_reads=reads))
            except Exception as e:  # noqa: BLE001
                vec_rec[key]["prints"] = dict(not_read=f"{type(e).__name__}: {e}")
                prints_err[key] = vec_rec[key]["prints"]["not_read"]
            write_json(neg_f, vec_rec)
        v["prints"] = vec_rec[key]["prints"]
    extra = {}
    if test == 7:
        lo = min(run_out["A"]["lowest"], run_out["B"]["lowest"])
        d = float(np.linalg.norm(g_std)) / lo
        extra = dict(sentence=SENTENCE_7, d_G=d, d_spacings=d / (op.h * base["tx_G"]))
    agree = (abs(run_out["A"]["lowest"] - run_out["B"]["lowest"]) if ("A" in run_out and "B" in run_out and run_out["A"]["lowest"] is not None
             and run_out["B"]["lowest"] is not None) else None)
    # every product of the row from its records (a resumed row counts the products of its earlier processes)
    n_theta5 = sum(1 for r in vec_rec.values() if "theta5" in r)
    n_read_vecs = sum(1 for r in vec_rec.values() if r.get("prints", {}).get("reads"))
    total_products = (h3["products"] + pw["products"] + n_theta5
                      + sum(r["solver_products"] + r["check_products"] for r in run_out.values()))
    # node-evaluations: two per node and product; the energy and gradient at the end, the stored end's energy, and
    # four reads of (5) per vector with reads (an energy and a read each)
    evals = 2 * N ** 3 * total_products + 3 * N ** 3 + 2 * N ** 3 * 2 * len(READ_AMPS) * n_read_vecs
    return finish(dict(end=label, label_test=test, h3=h3, h4=dict(met=h4["met"], cases=h4["cases"], fail_input=h4["fail_input"]),
                       phi=phi, nu=h3["nu"], floor_10phi=FLOOR_FACTOR * phi, largest_w2=pw["lam_max"], power_G=pw, runs=run_out,
                       agreement=agree, cut=cut, cut_reason=(runs[list(runs)[-1]].get("cut_reason") if cut else None),
                       products=total_products, evals=evals, vectors_recomputed=n_theta5, vectors_read=n_read_vecs,
                       prints_not_read=prints_err or None, **extra))


# ----------------------------------------------------------------------------- the controls

def vacuum(N):
    return EN.to6(np.broadcast_to(np.diag(EN.LAM), (N, N, N, 3, 3)).copy())


def twisted_vacuum(N, half=6.0, amp=0.3, width=1.8):
    """The vacuum turned about z by amp exp(-(r / width)^2)."""
    x = np.linspace(-half, half, N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    th = amp * np.exp(-(X ** 2 + Y ** 2 + Z ** 2) / width ** 2)
    R = np.zeros((N, N, N, 3, 3))
    c, s = np.cos(th), np.sin(th)
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    return EN.to6(EN.field_of_R(R))


def kit_texture(N, half, Rc):
    x = np.linspace(-half, half, N)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    return EN.to6(EN.field_of_q(EN.tex_q(X, Y, Z, Rc=Rc)))


def vacuum_levels(N):
    h = 12.0 / (N - 1)
    s1 = np.sin(np.pi / (2 * (N - 1))) ** 2
    return 12.0 / h ** 2 * s1, 4.0 / h ** 2 * (np.sin(np.pi / (N - 1)) ** 2 + 2.0 * s1)


def full_matrix(op):
    """The standard-form matrix built column by column from (11), symmetrized, and its asymmetry."""
    n = op.n
    Af = np.empty((n, n))
    e = np.zeros(n)
    for j in range(n):
        e[:] = 0.0
        e[j] = 1.0
        Af[:, j] = op.apply_one(e)
    asym = float(np.abs(Af - Af.T).max() / np.abs(Af).max())
    return 0.5 * (Af + Af.T), asym


def next_try(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = 1 + len(list(out.glob("result_try*.json")))
    if n > TRY_LIMIT:
        raise SystemExit(f"three tries used in {out}")
    return n


def finish_control(out, n, res):
    res["try"] = n
    res["finished"] = time.time()
    write_json(Path(out) / f"result_try{n}.json", res)
    write_json(Path(out) / "result.json", res)
    print(json.dumps(RD.jsonable(dict(id=res["id"], met=res["met"], fail_input_fails=res.get("fail_input_fails"),
                                      fail_input_as_plan_says=res.get("fail_input_as_plan_says"))), indent=None), flush=True)
    return res


def control_H1(out, N=96, K=300.0, fail_N=8):
    """H1: the vacuum at N = 96, K = 300, runs A and B (A with twelve random vectors from 6408: the references vanish);
    the lowest three and the next level against the closed forms to 1e-5 relative, both runs CONVERGED. The failing
    input: the metric without the factor 2 of the off-diagonal components, read at 8 nodes by the full matrix (the
    plan's own size for it)."""
    out = Path(out)
    n = next_try(out)
    work = out / f"try{n}"
    log = ST.make_logger(work / "log.txt")
    res = dict(id="H1", started=time.time(), N=N, K=K)
    soft = EN.Soft(N, K)
    op = Op(soft, vacuum(N))
    x1, x2 = vacuum_levels(N)
    res.update(closed_form_lowest=x1, closed_form_next=x2, plan_time=dict(lowest=0.2055980, next=0.4111211))
    runs = {}
    for tag, seed in (("A", SEED_A), ("B", SEED_B)):
        st, X, lam = run_solver(op, start_block(op, seed), work / f"run{tag}", TAU, log, deadline=cap_epoch(), tag=f"H1 run {tag}")
        th = sorted(p["theta"] for p in st["check"]["pairs"]) if st.get("check") else []
        rel = [abs(t - (x1 if i < 3 else x2)) / (x1 if i < 3 else x2) for i, t in enumerate(th)]
        runs[tag] = dict(end=st["end"], iterations=st["iterations"], products=st["solver_products"], check_products=st["check_products"],
                         theta=th, resid=[p["resid"] for p in st["check"]["pairs"]] if st.get("check") else [], rel_err=rel,
                         max_rel_err=max(rel) if rel else None)
        log(f"H1 run {tag}: {runs[tag]['end']} lowest {th[:3]} next {th[3:]} max rel err {runs[tag]['max_rel_err']}")
    res["runs"] = runs
    res["met"] = bool(all(r["end"] == "CONVERGED" and r["max_rel_err"] is not None and r["max_rel_err"] <= H1_REL and len(r["theta"]) == NPAIRS
                          for r in runs.values()))
    # the failing input
    fsoft = EN.Soft(fail_N, K)
    fx1, _ = vacuum_levels(fail_N)
    ev_ok = np.linalg.eigvalsh(full_matrix(Op(fsoft, vacuum(fail_N), frames=False))[0])
    ev_bad = np.linalg.eigvalsh(full_matrix(Op(fsoft, vacuum(fail_N), metric_fail=True, frames=False))[0])
    res["fail_input"] = dict(N=fail_N, closed_form=fx1, correct_metric_lowest=[float(v) for v in ev_ok[:4]],
                             failing_metric_lowest=[float(v) for v in ev_bad[:4]], plan_time=dict(failing=0.404377, closed=0.202189))
    res["fail_input_fails"] = bool(abs(ev_bad[0] - fx1) / fx1 > H1_REL)
    res["fail_input_as_plan_says"] = bool(abs(ev_bad[0] / fx1 - 2.0) < 0.01)
    log(f"H1 failing input at {fail_N} nodes: lowest {ev_bad[:3]} against {fx1:.6f} (correct metric {ev_ok[:3]})")
    return finish_control(out, n, res)


def control_H2(out, N=12, K=300.0):
    """H2: the solver on two toys at 12 nodes, K = 300: (a) the vacuum turned about z by 0.3 exp(-(r / 1.8)^2)
    (half-width 6); (b) the kit's profile with compact radius 2.1 (half-width 3); the full matrix of (11) and its full
    eigen-solve; (a) no negative value, (b) at least one; the lowest five of both runs within 1e-6 of the full solve at
    the residual bound 1e-7, read as the solver's own tolerance (the fresh residuals of products at delta 1e-6 lie near
    their noise floor, about 1e-6 on these toys, and are printed). The failing input: no preconditioner, 400
    iterations, on (a)."""
    out = Path(out)
    n = next_try(out)
    work = out / f"try{n}"
    log = ST.make_logger(work / "log.txt")
    res = dict(id="H2", started=time.time(), N=N, K=K, tau=H2_TAU, err_bar=H2_ERR,
               plan_time=dict(a_lowest=0.203352, b_negatives=8, b_lowest=-1.167502, err=[1.2e-7, 1.7e-9]))
    toys = {"a": (6.0, twisted_vacuum(N, 6.0)), "b": (3.0, kit_texture(N, 3.0, 2.1))}
    ok = True
    for name, (half, z) in toys.items():
        soft = EN.Soft(N, K, half=half)
        op = Op(soft, z)
        Af, asym = full_matrix(op)
        ev = np.linalg.eigvalsh(Af)
        cE, rE, _ = energy_centroid(op)
        tr = translations(op)
        refs = [op.u_of_m(r) for r in tr + rotations(op, cE, tr) if np.abs(r).max() > 0]
        d = dict(half=half, asym_rel=asym, full_lowest=[float(v) for v in ev[:10]], n_negative=int((ev < 0).sum()), runs={})
        for tag, seed, rf in (("A", SEED_A, refs), ("B", SEED_B, ())):
            st, X, lam = run_solver(op, start_block(op, seed, rf), work / f"{name}_run{tag}", H2_TAU, log, tag=f"H2 {name} run {tag}",
                                    solver_tol=H2_TAU, stop_at_solver_tol=True)
            th = sorted(p["theta"] for p in st["check"]["pairs"]) if st.get("check") else []
            err = [abs(t - e) for t, e in zip(th[:5], ev[:5])]
            d["runs"][tag] = dict(end=st["end"], iterations=st["iterations"], products=st["solver_products"], theta=th,
                                  resid=[p["resid"] for p in st["check"]["pairs"]] if st.get("check") else [], err5=err,
                                  max_err5=max(err) if err else None)
            ok &= st["end"] in ("CONVERGED", "SOLVER TOL", "CAPPED") and bool(err) and max(err) <= H2_ERR
        d["sign_ok"] = bool(d["n_negative"] == 0) if name == "a" else bool(d["n_negative"] >= 1)
        d["runs_sign_ok"] = bool(all((min(r["theta"]) > 0) if name == "a" else (min(r["theta"]) < 0) for r in d["runs"].values() if r["theta"]))
        ok &= d["sign_ok"] and d["runs_sign_ok"]
        res[name] = d
        log(f"H2 {name}: full lowest {ev[:5]}, negatives {d['n_negative']}; runs " + "; ".join(
            f"{t} {r['end']} it {r['iterations']} max err {r['max_err5']}" for t, r in d["runs"].items()))
        if name == "a":
            st, X, lam = run_solver(op, start_block(op, SEED_B), work / "a_fail_noprecond", H2_TAU, log, precond=False,
                                    cap_iter=H2_FAIL_ITERS, cap_prod=10 ** 9, chunk=H2_FAIL_ITERS, tag="H2 a failing input",
                                    solver_tol=H2_TAU, stop_at_solver_tol=True)
            th = sorted(p["theta"] for p in st["check"]["pairs"]) if st.get("check") else []
            err = [abs(t - e) for t, e in zip(th[:5], ev[:5])]
            res["fail_input"] = dict(end=st["end"], iterations=st["iterations"], theta=th, err5=err, max_err5=max(err) if err else None,
                                     resid=[p["resid"] for p in st["check"]["pairs"]] if st.get("check") else [])
            res["fail_input_fails"] = bool(not err or max(err) > H2_ERR)
            res["fail_input_as_plan_says"] = bool(st["end"] not in ("CONVERGED", "SOLVER TOL") and bool(err) and max(err) > 1e-3)
    res["met"] = bool(ok)
    return finish_control(out, n, res)


def control_H3_PB300_144(out):
    """H3 on the end of PB300-144 (amendment 6 section III row 13): phi <= 1e-5 and nu <= 1e-5 (plan time 1.3e-7,
    1.4e-6); the failing input, the step 1e-2."""
    out = Path(out)
    n = next_try(out)
    log = ST.make_logger(out / f"try{n}" / "log.txt")
    ck = check_end("PB300-144")
    res = dict(id="H3-PB300-144", started=time.time(), stored_end=ck, plan_time=dict(phi=1.3e-7, nu=1.4e-6))
    if not ck["equal"]:
        res.update(met=False, reason="the stored end does not match its record")
        return finish_control(out, n, res)
    src, K, N = STORED_ENDS["PB300-144"]
    z, _ = stored_end(src, N)
    op = Op(EN.Soft(N, K), z, frames=False)
    h3 = h3_products(op, translations(op), log, fail=True)
    res.update(h3=h3, phi=h3["phi"], nu=h3["nu"], met=h3["met"], fail_input_fails=h3["fail_input"]["fails"],
               fail_input_as_plan_says=bool(h3["fail_input"]["largest_move"] > 1e-2))
    return finish_control(out, n, res)


# ----------------------------------------------------------------------------- the list of the queue

def list_rows():
    out = []
    for rid in ROW_ORDER:
        N = ROWS[rid]["N"]
        out.append({"id": rid, "place": 2, "cap_evals": float(2 * 2 * CAP_PROD * N ** 3), "mem_gb": ROW_MEM_GB, "procs": 1,
                    "deps": [], "argv": ["--row", rid, "--out", str(ROWS_DIR / rid)]})
    return out


# ----------------------------------------------------------------------------- the script's own checks

def _toy_texture(N, half=5.0, Rc=3.2, K=200.0, noise=0.0, seed=99):
    z = kit_texture(N, half, Rc)
    if noise:
        z[1:-1, 1:-1, 1:-1] += noise * np.random.default_rng(seed).standard_normal((N - 2, N - 2, N - 2, 6))
    return EN.Soft(N, K, half=half), z


def _T_reference(m6, dM6, h):
    """2 T(dM) of the time part written directly from its definition (an independent loop): h^3 sum_n [2 c2 wn |dM|^2
    + 2 c4 sum_{i, s} wd |[dM, d_i^s M]|^2]."""
    N = m6.shape[0]
    M = EN.from6(m6)
    D = EN.from6(dM6)
    tot = 0.0
    for i in range(N):
        for j in range(N):
            for k in range(N):
                idx = (i, j, k)
                val = [[idx[a] > 0, idx[a] < N - 1] for a in range(3)]
                wn = 0.0
                for a in range(2):
                    for b in range(2):
                        for c in range(2):
                            if val[0][a] and val[1][b] and val[2][c]:
                                wn += 0.125
                s = EN.C2 * wn * np.sum(D[i, j, k] ** 2)
                for ax in range(3):
                    o1, o2 = (ax + 1) % 3, (ax + 2) % 3
                    for sg in range(2):
                        if not val[ax][sg]:
                            continue
                        wd = 0.125 * sum(1 for p in range(2) for q in range(2) if val[o1][p] and val[o2][q])
                        nb = list(idx)
                        nb[ax] += 2 * sg - 1
                        dm = (M[tuple(nb)] - M[idx]) / h
                        C = D[idx] @ dm - dm @ D[idx]
                        s += EN.C4 * wd * np.sum(C ** 2)
                tot += 2.0 * s
    return h ** 3 * tot


def _pre_reference(op, r):
    """The preconditioner written with dense numpy operations (an independent path)."""
    nn, ni = op.nn, op.ni
    c = np.einsum("nab,nb->na", op.L, r.reshape(nn, 6)) / SV
    C = np.zeros((nn, 3, 3))
    iu = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    for q, (a, b) in enumerate(iu):
        C[:, a, b] = c[:, q] / (1.0 if a == b else SQ2)
        C[:, b, a] = C[:, a, b]
    Cp = np.einsum("nia,nij,njb->nab", op.F, C, op.F)
    d = np.stack([Cp[:, 0, 0], Cp[:, 1, 1], Cp[:, 2, 2]], 1)
    xd = d @ op.Hli.T
    Op_ = Cp.copy()
    for a in range(3):
        Op_[:, a, a] = 0.0
    O = np.einsum("nia,nab,njb->nij", op.F, Op_, op.F)
    oy = np.stack([O[:, a, b] * (1.0 if a == b else SQ2) for a, b in iu], 1)
    # the Laplacian solve by a dense matrix
    n1 = ni
    T1 = 2 * np.eye(n1) - np.eye(n1, k=1) - np.eye(n1, k=-1)
    I1 = np.eye(n1)
    Lg = np.kron(np.kron(T1, I1), I1) + np.kron(np.kron(I1, T1), I1) + np.kron(np.kron(I1, I1), T1)
    xs = np.linalg.solve(2 * op.h * EN.C2 * Lg, oy)
    X = np.zeros((nn, 3, 3))
    for q, (a, b) in enumerate(iu):
        X[:, a, b] = xs[:, q] / (1.0 if a == b else SQ2)
        X[:, b, a] = X[:, a, b]
    Xp = np.einsum("nia,nij,njb->nab", op.F, X, op.F)
    for a in range(3):
        Xp[:, a, a] = xd[:, a]
    Xg = np.einsum("nia,nab,njb->nij", op.F, Xp, op.F)
    xm = np.stack([Xg[:, a, b] * (1.0 if a == b else SQ2) for a, b in iu], 1) / SV
    return np.einsum("nba,nb->na", op.L, xm).reshape(-1)


def st_ends(log):
    res = {k: check_end(k) for k in STORED_ENDS}
    for k, v in res.items():
        log(f"stored end {k}: E code {v['E_code']:.10f} record {v['E_record']:.10f} diff {v['abs_diff']:.2e} printed "
            f"{v['printed_code']} / {v['printed_record']} equal {v['equal']}")
    return dict(ends=res, ok=all(v["equal"] for v in res.values()))


def st_metric(log):
    """A of a_field against 2 T written directly; the vacuum's A is 2 c2 diag(1, 2, 2, 1, 2, 1) inside; the standard
    form's factors."""
    soft, z = _toy_texture(6, half=4.0, Rc=2.5, noise=0.05)
    op = Op(soft, z, frames=False)
    rng = np.random.default_rng(5)
    errs = []
    for _ in range(3):
        d = np.zeros_like(z)
        d[1:-1, 1:-1, 1:-1] = rng.standard_normal((4, 4, 4, 6))
        lhs = op.g_norm(op.interior(d)) ** 2
        rhs = _T_reference(z, d, op.h)
        errs.append(abs(lhs - rhs) / abs(rhs))
    vop = Op(EN.Soft(6, 200.0), vacuum(6), frames=False)
    A = np.zeros((6, 6, 6, 6, 6))
    EV.a_field(np.ascontiguousarray(vacuum(6)), Q.AVERAGED, vop.h, EN.C2, EN.C4, Q.IDX, EV.PA, EV.PB, A)
    vac_err = float(np.abs(A[1:-1, 1:-1, 1:-1] - 2 * EN.C2 * np.diag(EV.METRIC)).max())
    LLT = np.einsum("nab,ncb->nac", op.L, op.L)
    A2 = np.zeros((6, 6, 6, 6, 6))
    EV.a_field(op.m6, Q.AVERAGED, op.h, EN.C2, EN.C4, Q.IDX, EV.PA, EV.PB, A2)
    fac_err = float(np.abs(LLT - op.h3 * A2[1:-1, 1:-1, 1:-1].reshape(-1, 6, 6)).max() / (op.h3 * np.abs(A2).max()))
    u = rng.standard_normal(op.n)
    round_trip = float(np.abs(op.u_of_m(op.m_of_u(u)) - u).max())
    ok = max(errs) < 1e-12 and vac_err < 1e-12 and fac_err < 1e-13 and round_trip < 1e-10
    log(f"metric: 2T against the direct loop {max(errs):.1e}; vacuum A - 2c2 g {vac_err:.1e}; L L^T - h^3 A {fac_err:.1e}; "
        f"u round trip {round_trip:.1e}: {ok}")
    return dict(T_rel_err=errs, vacuum_A_err=vac_err, factor_err=fac_err, round_trip=round_trip, ok=bool(ok))


def st_products(log):
    """The product against second differences of the energy alone; the matrix symmetric; the standard form's spectrum
    against the generalized problem (H, G); the interface function on a zero direction."""
    soft, z = _toy_texture(7, half=4.0, Rc=2.6, noise=0.02, K=150.0)
    op = Op(soft, z, frames=False)
    rng = np.random.default_rng(11)
    E_of = lambda m: op.energy(op.m6 + op.full(m))  # noqa: E731
    errs = []
    for _ in range(4):
        a = rng.standard_normal(op.n)
        b = rng.standard_normal(op.n)
        hb = op.hv_m(b)
        num = []
        for e in (1e-4, 2e-4):
            num.append((E_of(e * a + e * b) - E_of(e * a - e * b) - E_of(-e * a + e * b) + E_of(-e * a - e * b)) / (4 * e * e))
        d2 = num[0] - (num[1] - num[0]) / 3.0
        errs.append(abs(d2 - a @ hb) / abs(d2))
    Af, asym = full_matrix(op)
    ev = np.linalg.eigvalsh(Af)
    # the generalized problem with H in m components and G block-diagonal
    Hm = np.empty((op.n, op.n))
    e = np.zeros(op.n)
    for j in range(op.n):
        e[:] = 0.0
        e[j] = 1.0
        Hm[:, j] = op.hv_m(e)
    Hm = 0.5 * (Hm + Hm.T)
    Gm = np.zeros((op.n, op.n))
    for k in range(op.nn):
        Gm[6 * k:6 * k + 6, 6 * k:6 * k + 6] = op.L[k] @ op.L[k].T
    import scipy.linalg as sla
    evg = sla.eigh(Hm, Gm, eigvals_only=True)
    spec_err = float(np.abs(ev - evg).max() / np.abs(ev).max())
    z0 = hessian_vector(soft, z, np.zeros_like(z))
    zero_ok = bool(np.all(z0 == 0.0))
    ok = max(errs) < 1e-6 and asym < 1e-8 and spec_err < 1e-9 and zero_ok
    log(f"products: against second differences of E {max(errs):.1e}; asymmetry {asym:.1e}; standard form against (H, G) "
        f"{spec_err:.1e}; zero direction {zero_ok}: {ok}")
    return dict(second_diff_rel=errs, asym_rel=asym, spectrum_err=spec_err, negatives=int((ev < 0).sum()), zero_ok=zero_ok, ok=bool(ok))


def st_precond(log):
    """The numba preconditioner against the dense reference; symmetric and positive; exact on the rotation sector of
    a vacuum (T A u = u there); the sine-transform solve against the Laplacian."""
    soft, z = _toy_texture(7, half=4.0, Rc=2.6, noise=0.02, K=150.0)
    op = Op(soft, z)
    rng = np.random.default_rng(12)
    r = rng.standard_normal(op.n)
    a = op.precond_one(r)
    b = _pre_reference(op, r)
    ref_err = float(np.abs(a - b).max() / np.abs(b).max())
    P = op.precond_block(np.eye(op.n))
    sym = float(np.abs(P - P.T).max() / np.abs(P).max())
    pmin = float(np.linalg.eigvalsh(0.5 * (P + P.T)).min())
    vop = Op(EN.Soft(9, 200.0), vacuum(9))
    m = np.zeros((vop.nn, 6))
    m[:, [1, 2, 4]] = rng.standard_normal((vop.nn, 3))
    u = vop.u_of_m(m.reshape(-1))
    back = vop.precond_one(vop.apply_one(u))
    rot_err = float(np.abs(back - u).max() / np.abs(u).max())
    ok = ref_err < 1e-11 and sym < 1e-11 and pmin > 0 and rot_err < 1e-6
    log(f"preconditioner: against the dense reference {ref_err:.1e}; asymmetry {sym:.1e}; least eigenvalue {pmin:.3e}; "
        f"T A u - u on the vacuum's rotation sector {rot_err:.1e}: {ok}")
    return dict(ref_err=ref_err, asym=sym, least=pmin, vacuum_rotation_err=rot_err, ok=bool(ok))


def st_vacuum(log):
    """A vacuum of 9 nodes at K = 200 (not an input of H1): the full spectrum's lowest levels against the closed forms;
    the metric without the factor 2 reads them twice."""
    N = 9
    soft = EN.Soft(N, 200.0)
    ev = np.linalg.eigvalsh(full_matrix(Op(soft, vacuum(N), frames=False))[0])
    evb = np.linalg.eigvalsh(full_matrix(Op(soft, vacuum(N), metric_fail=True, frames=False))[0])
    x1, x2 = vacuum_levels(N)
    e1 = float(max(abs(v - x1) / x1 for v in ev[:3]))
    e2 = float(max(abs(v - x2) / x2 for v in ev[3:12]))
    ratio = float(evb[0] / x1)
    plan = vacuum_levels(96)
    ok = e1 < 1e-6 and e2 < 1e-6 and abs(ratio - 2.0) < 0.01 and abs(plan[0] - 0.2055980) < 5e-8 and abs(plan[1] - 0.4111211) < 5e-8
    log(f"vacuum N {N}: lowest three {ev[:3]} against {x1:.9f} (rel {e1:.1e}); next nine against {x2:.9f} (rel {e2:.1e}); "
        f"without the factor 2: {evb[0]:.6f} = {ratio:.4f} x; closed forms at 96: {plan[0]:.7f}, {plan[1]:.7f}: {ok}")
    return dict(lowest=[float(v) for v in ev[:12]], closed=[x1, x2], rel1=e1, rel2=e2, fail_ratio=ratio, closed_96=list(plan), ok=bool(ok))


def st_solver(log, tmp):
    """Runs A and B on a toy (a twisted vacuum of 10 nodes, amplitude 0.5 about z, width 2.4, K = 200; not an input of
    H2) against the full solve; a run cut and resumed equals the same run uninterrupted; the failing input (no
    preconditioner, few iterations) does not converge."""
    N = 10
    soft = EN.Soft(N, 200.0)
    op = Op(soft, twisted_vacuum(N, 6.0, 0.5, 2.4))
    ev = np.linalg.eigvalsh(full_matrix(op)[0])
    cE, rE, _ = energy_centroid(op)
    tr = translations(op)
    refs = [op.u_of_m(r) for r in tr + rotations(op, cE, tr) if np.abs(r).max() > 0]
    logq = lambda s: None  # noqa: E731
    out = {}
    tau = 1e-5
    for tag, seed, rf in (("A", SEED_A, refs), ("B", SEED_B, ())):
        st, X, lam = run_solver(op, start_block(op, seed, rf), Path(tmp) / f"s{tag}", tau, logq, chunk=20)
        th = sorted(p["theta"] for p in st["check"]["pairs"])
        out[tag] = dict(end=st["end"], iterations=st["iterations"], products=st["solver_products"], err5=float(max(abs(a - b) for a, b in zip(th[:5], ev[:5]))),
                        max_resid=max(p["resid"] for p in st["check"]["pairs"]))
    # the mode of H2: the solver's own tolerance 1e-7 and its stop
    st, X, lam = run_solver(op, start_block(op, SEED_B), Path(tmp) / "h2mode", 1e-7, logq, chunk=50, solver_tol=1e-7, stop_at_solver_tol=True)
    th = sorted(p["theta"] for p in st["check"]["pairs"])
    out["H2mode"] = dict(end=st["end"], iterations=st["iterations"], products=st["solver_products"],
                         err5=float(max(abs(a - b) for a, b in zip(th[:5], ev[:5]))), max_resid=max(p["resid"] for p in st["check"]["pairs"]))
    # a process killed inside the save window of chunk 2 (before its atomic save) and one killed just after it, each
    # resumed with the same command, against the uninterrupted run; a run whose cap passed before its first chunk
    st3, X3, _ = run_solver(op, start_block(op, SEED_B), Path(tmp) / "whole", tau, logq, chunk=7)
    resumed = {}
    for where in ("before_save", "after_save"):
        _KILL_AT.clear()
        _KILL_AT[where] = 2
        killed = False
        try:
            run_solver(op, start_block(op, SEED_B), Path(tmp) / where, tau, logq, chunk=7)
        except SimKill:
            killed = True
        _KILL_AT.clear()
        on_disk = load_ckpt(Path(tmp) / where)[1]["iterations"]
        st2, X2, _ = run_solver(op, start_block(op, SEED_B), Path(tmp) / where, tau, logq, chunk=7)
        resumed[where] = dict(killed=killed, iterations_on_disk=on_disk, equal=bool(
            st2["iterations"] == st3["iterations"] and st2["solver_products"] == st3["solver_products"]
            and len(st2["chunks"]) == len(st3["chunks"]) and np.array_equal(X2, X3) and st2["end"] == st3["end"]))
    same = all(v["killed"] and v["equal"] for v in resumed.values())
    window_ok = resumed["before_save"]["iterations_on_disk"] < resumed["after_save"]["iterations_on_disk"]
    stc, Xc, _ = run_solver(op, start_block(op, SEED_B), Path(tmp) / "cut", tau, logq, deadline=0.0, chunk=7)
    stf, Xf, _ = run_solver(op, start_block(op, SEED_B), Path(tmp) / "noprec", tau, logq, precond=False, cap_iter=30)
    ok = (all(out[t]["end"] == "CONVERGED" and out[t]["err5"] < 1e-6 for t in ("A", "B")) and out["H2mode"]["err5"] < 1e-6
          and stc["end"] == "CUT" and stc["iterations"] == 0 and same and window_ok and stf["end"] != "CONVERGED")
    log(f"solver: A {out['A']}; B {out['B']}; H2 mode {out['H2mode']}; killed and resumed {resumed} (uninterrupted {st3['end']} at "
        f"{st3['iterations']}); cap passed before the first chunk: {stc['end']} at {stc['iterations']}; no preconditioner, 30 "
        f"iterations: {stf['end']}: {ok}")
    return dict(runs=out, resumed=resumed, cut_end=stc["end"], noprecond_end=stf["end"], full_lowest=[float(v) for v in ev[:6]], ok=bool(ok))


def st_power(log):
    """The interface's power estimate on a toy against the largest Euclidean eigenvalue of the full matrix (below it,
    and close); shapes and the counts."""
    soft, z = _toy_texture(8, half=4.0, Rc=2.6, noise=0.0, K=150.0)
    op = Op(soft, z, frames=False)
    Hm = np.empty((op.n, op.n))
    e = np.zeros(op.n)
    for j in range(op.n):
        e[:] = 0.0
        e[j] = 1.0
        Hm[:, j] = op.hv_m(e)
    lmax = float(np.linalg.eigvalsh(0.5 * (Hm + Hm.T))[-1])
    r = power_estimate(soft, z)
    r2 = power_estimate(soft, z)
    ok = (r["finite"] and r["products"] == 30 and len(r["history"]) == 30 and r["lam_max"] <= lmax * (1 + 1e-9)
          and r["lam_max"] > 0.9 * lmax and r["history"] == r2["history"] and r["node_evals"] == 60 * 8 ** 3)
    log(f"power estimate: {r['lam_max']:.6f} against the largest eigenvalue {lmax:.6f} ({r['lam_max'] / lmax:.4f}); repeatable "
        f"{r['history'] == r2['history']}: {ok}")
    return dict(estimate=r["lam_max"], largest=lmax, ok=bool(ok))


def st_h3h4(log):
    """H3 and H4 on a toy texture (14 nodes, K = 200, compact radius 3.2, half-width 5): the floor, the noise, the
    failing step; the classes of the built vectors and the read in the raw components."""
    soft, z = _toy_texture(14, half=5.0, Rc=3.2, K=200.0)
    op = Op(soft, z)
    cE, rE, _ = energy_centroid(op)
    tr = translations(op)
    rot = rotations(op, cE, tr)
    spans = Spans(op, tr, rot)
    quiet = lambda s: None  # noqa: E731
    h3 = h3_products(op, tr, quiet, fail=True)
    h4 = h4_classes(op, spans, quiet)
    ok = h3["met"] and h3["fail_input"]["fails"] and h4["met"] and h3["products"] == 28
    log(f"H3 on a toy: phi {h3['phi']:.2e} nu {h3['nu']:.2e} met {h3['met']}; step 1e-2 phi {h3['fail_input']['phi']:.2e} fails "
        f"{h3['fail_input']['fails']}; H4: met {h4['met']} {[c['cls'] for c in h4['cases']]}, raw components "
        f"{[round(v, 3) for v in h4['fail_input']['raw_overlaps']]} {h4['fail_input']['raw_classes']} (failing input fails "
        f"{h4['fail_input']['fails']}); span cosines {[round(c, 3) for c in spans.cos]}: {ok}")
    return dict(h3=dict(phi=h3["phi"], nu=h3["nu"], met=h3["met"], fail=h3["fail_input"]), h4=dict(met=h4["met"], cases=h4["cases"],
                fail=h4["fail_input"]), ok=bool(ok))


def st_labels(log):
    """Every test of the label table reached on a synthetic record, each beside an input that must not reach it."""
    tau, phi = TAU, 1e-7

    def run(end, lowest, vecs=()):
        return dict(end=end, lowest=lowest, vectors=[dict(theta=t, below=t < -10 * phi, cls=c) for t, c in vecs])

    good = dict(not_run=None, h3_met=True, h4_met=True, cut=False, runs=dict(A=run("CONVERGED", 0.05), B=run("CONVERGED", 0.05 + tau)))
    cases = [
        ("1", dict(good, not_run="H1 not met"), 1, dict(good), 7),
        ("2", dict(good, h3_met=False), 2, dict(good), 7),
        ("3", dict(good, runs=dict(A=run("CONVERGED", -0.1, [(-0.1, OTHER)]), B=run("CAPPED", 0.05))), 3,
         dict(good, runs=dict(A=run("CONVERGED", -0.1, [(-0.1, TRANS)]), B=run("CAPPED", 0.05))), 5),
        ("4", dict(good, h4_met=False, runs=dict(A=run("CONVERGED", -0.1, [(-0.1, None)]), B=run("CONVERGED", 0.05))), 4,
         dict(good, h4_met=False), 7),
        ("5", dict(good, runs=dict(A=run("CONVERGED", -0.1, [(-0.1, ROT)]), B=run("CONVERGED", -0.1, [(-0.1, TRANS)]))), 5,
         dict(good, runs=dict(A=run("CONVERGED", -0.1, [(-0.1, ROT)]), B=run("CONVERGED", -0.1, [(-0.1, OTHER)]))), 3),
        ("6", dict(good, cut=True, runs=dict(A=run("CUT", 0.05))), 6, dict(good, cut=True, runs=dict(A=run("CUT", -0.1, [(-0.1, OTHER)]))), 3),
        ("7", dict(good), 7, dict(good, runs=dict(A=run("CONVERGED", 0.05), B=run("CONVERGED", 0.05 + 3 * tau))), 9),
        ("7b", dict(good), 7, dict(good, runs=dict(A=run("CONVERGED", 0.5 * tau), B=run("CONVERGED", 0.5 * tau))), 9),
        ("8", dict(good, runs=dict(A=run("CAPPED", 0.05), B=run("CONVERGED", 0.05))), 8,
         dict(good, runs=dict(A=run("ABNORMAL", 0.05), B=run("CONVERGED", 0.05))), 9),
        ("9", dict(good, runs=dict(A=run("CONVERGED", -5 * phi, [(-5 * phi, OTHER)]), B=run("CONVERGED", -5 * phi))), 9, dict(good), 7),
        ("vec at -10 phi exactly not below", dict(good, runs=dict(A=run("CONVERGED", -10 * phi, [(-10 * phi, OTHER)]), B=run("CONVERGED", -10 * phi))), 9,
         dict(good, runs=dict(A=run("CONVERGED", -11 * phi, [(-11 * phi, OTHER)]), B=run("CONVERGED", -11 * phi))), 3),
    ]
    rows = []
    ok = True
    for name, rin, want, rnot, want_not in cases:
        g1 = he_label(rin, tau)[0]
        g2 = he_label(rnot, tau)[0]
        good_ = g1 == want and g2 == want_not and g2 != want
        ok &= good_
        rows.append(dict(case=name, got=g1, want=want, other_got=g2, other_want=want_not, ok=good_))
    reached = sorted({r["want"] for r in rows})
    ok &= reached == list(range(1, 10))
    log(f"labels: {sum(r['ok'] for r in rows)} of {len(rows)} cases; tests reached {reached}: {ok}")
    return dict(cases=rows, ok=bool(ok))


def st_row(log, tmp):
    """A row HE end to end on a toy (a texture of 14 nodes, K = 200, unrelaxed: negative directions), with small caps:
    the steps, the vectors, the reads of (5), the label, the end file; a second call reads the end file. Then the same
    with H1 not met: NOT RUN."""
    soft, z = _toy_texture(14, half=5.0, Rc=3.2, K=200.0)
    ctrl = Path(tmp) / "controls"
    for c in ("H1", "H2"):
        write_json(ctrl / c / "result.json", dict(id=c, met=True, try_=0))
    spec = dict(N=14, K=200.0, half=5.0, end=None)
    caps = dict(iter=30, prod=600, chunk=10, tau=1e-4)
    d = run_row("TOY", Path(tmp) / "row", spec=spec, field=z, ctrl_dir=ctrl, deadline=time.time() + 3600, caps=caps)
    d2 = run_row("TOY", Path(tmp) / "row", spec=spec, field=z, ctrl_dir=ctrl, deadline=time.time() + 3600, caps=caps)
    write_json(ctrl / "H1" / "result.json", dict(id="H1", met=False))
    d3 = run_row("TOY", Path(tmp) / "row_nr", spec=spec, field=z, ctrl_dir=ctrl, deadline=time.time() + 3600, caps=caps)
    write_json(ctrl / "H1" / "result.json", dict(id="H1", met=True))
    d4 = run_row("TOY", Path(tmp) / "row_cap", spec=spec, field=z, ctrl_dir=ctrl, deadline=time.time() - 1, caps=caps)
    negs = [v for r in d["runs"].values() for v in r["vectors"] if v.get("below")]
    reads = [v for v in negs if v.get("prints", {}).get("reads")]
    ok = (d["end"] in LABELS and d2["end"] == d["end"] and d3["end"] == "NOT RUN" and d4["end"] == "NOT RUN"
          and (Path(tmp) / "row" / "end.json").exists() and d["H3"]["ran"] and d3["H3"]["ran"] is False)
    log(f"row on a toy: {d['end']} (test {d['label_test']}); runs " + "; ".join(f"{t} {r['end']} it {r['iterations']} lowest {r['lowest']:.5g}"
        for t, r in d["runs"].items()) + f"; negative vectors {len(negs)}, with reads {len(reads)}; phi {d['phi']:.2e}; largest w2 "
        f"{d['largest_w2']:.4g}; products {d['products']}, evals {d['evals']:.3g}; second call {d2['end']}; H1 not met: {d3['end']}; "
        f"past the cap: {d4['end']}: {ok}")
    return dict(end=d["end"], test=d["label_test"], negatives=len(negs), with_reads=len(reads), ok=bool(ok))


class _FakeGuard:
    """The script's own checks: a power warning at the n-th checkpoint boundary."""

    def __init__(self, n):
        self.n, self.calls = n, 0

    def wrap_up(self):
        self.calls += 1
        return self.calls == self.n


def st_robust(log, tmp):
    """The row's paths that are not its plain run, on the toy of st_row: a power warning in run A and in run B (no end
    file, the same command resumes, the end equals the uninterrupted row); the cap passed before the first product with
    started.json left by a dead process (NOT RUN); the cap passed after the products began (CUT); an error before the
    label (ABNORMAL, the error kept); a failed print after the label (the label kept, the print "not read"); --h3-retry."""
    soft, z = _toy_texture(14, half=5.0, Rc=3.2, K=200.0)
    ctrl = Path(tmp) / "controls"
    for c in ("H1", "H2"):
        write_json(ctrl / c / "result.json", dict(id=c, met=True))
    spec = dict(N=14, K=200.0, half=5.0, end=None)
    caps = dict(iter=30, prod=600, chunk=10, tau=1e-4)
    T = Path(tmp)
    later = time.time() + 3600

    def row(name, **kw):
        kw.setdefault("deadline", later)
        kw.setdefault("guard", None)
        return run_row("TOY", T / name, spec=spec, field=z, ctrl_dir=ctrl, caps=caps, **kw)

    def same(a, b):
        return (a["end"] == b["end"] and all(a["runs"][t]["iterations"] == b["runs"][t]["iterations"]
                                             and a["runs"][t]["lowest"] == b["runs"][t]["lowest"] for t in ("A", "B")))
    ref = row("ref")
    res = {}
    for name, n in (("power_runA", 4), ("power_runB", 7)):
        raised = False
        try:
            row(name, guard=_FakeGuard(n))
        except PowerWrap:
            raised = True
        no_end = not (T / name / "end.json").exists()
        d = row(name)
        res[name] = dict(raised=raised, no_end_file=no_end, resumed_equal=same(d, ref))
    (T / "dead").mkdir()
    write_json(T / "dead" / "started.json", dict(started=0))
    res["cap_before_first_product"] = row("dead", deadline=time.time() - 1)["end"]
    (T / "began").mkdir()
    write_json(T / "began" / "started.json", dict(started=0))
    write_json(T / "began" / "products_began.json", dict(at=0))
    d = row("began", deadline=time.time() - 1)
    res["cap_after_products_began"] = f"{d['end']} (test {d['label_test']})"
    g = globals()
    h3_orig, np_orig = g["h3_products"], g["negative_prints"]

    def boom(*a, **k):
        raise RuntimeError("an injected error")
    try:
        g["h3_products"] = boom
        d = row("err_before")
        res["error_before_label"] = dict(end=d["end"], error=d.get("error"), file=(T / "err_before" / "end.json").exists())
        g["h3_products"] = h3_orig
        g["negative_prints"] = boom
        d = row("err_print")
        res["error_in_a_print"] = dict(end=d["end"], kept=d["end"] == ref["end"], not_read=len(d.get("prints_not_read") or {}))
        g["negative_prints"] = np_orig

        def h3_fail(*a, **k):
            r = h3_orig(*a, **k)
            r["met"] = False
            return r
        g["h3_products"] = h3_fail
        d1 = row("retry")
        d1b = row("retry")
        g["h3_products"] = h3_orig
        d2 = row("retry", h3_retry="a script defect repaired (the script's own check)")
        refused = False
        try:
            row("retry", h3_retry="again")
        except SystemExit:
            refused = True
        tries = json.loads((T / "retry" / "h3_tries.json").read_text())
        res["h3_retry"] = dict(first=d1["end"], without_flag=d1b["end"], with_flag=d2["end"], equal_ref=same(d2, ref),
                               attempts=len(tries), attempt_in_end=d2["H3"].get("attempt"), refused_on_a_held_end=refused,
                               kept=(T / "retry" / "end_h3try1.json").exists() and (T / "retry" / "h3_try1.json").exists())
    finally:
        g["h3_products"], g["negative_prints"] = h3_orig, np_orig
    ok = (all(v["raised"] and v["no_end_file"] and v["resumed_equal"] for k, v in res.items() if k.startswith("power"))
          and res["cap_before_first_product"] == "NOT RUN" and res["cap_after_products_began"].startswith("CUT")
          and res["error_before_label"]["end"] == "ABNORMAL" and "injected" in (res["error_before_label"]["error"] or "")
          and res["error_in_a_print"]["kept"] and res["error_in_a_print"]["not_read"] > 0
          and res["h3_retry"]["first"] == LABELS[1] and res["h3_retry"]["without_flag"] == LABELS[1]
          and res["h3_retry"]["equal_ref"] and res["h3_retry"]["attempts"] == 2 and res["h3_retry"]["attempt_in_end"] == 2
          and res["h3_retry"]["refused_on_a_held_end"] and res["h3_retry"]["kept"])
    log(f"robust: reference {ref['end']}; {res}: {ok}")
    return dict(res, ok=bool(ok))


def st_controls(log, tmp):
    """The control functions end to end on sizes that are not the plan's inputs (the code of H1 on a vacuum of 9 nodes
    with its failing input at 6; the code of H2 on its two toys at 8 nodes): result files, tries, the keys."""
    r1 = control_H1(Path(tmp) / "H1", N=9, fail_N=6)
    r2 = control_H2(Path(tmp) / "H2", N=8)
    keys = ("id", "met", "try", "fail_input_fails", "fail_input_as_plan_says")
    files = all((Path(tmp) / c / "result.json").exists() and (Path(tmp) / c / "result_try1.json").exists() for c in ("H1", "H2"))
    ok = files and all(k in r for r in (r1, r2) for k in keys) and r1["met"] and r1["fail_input_fails"] and r2["fail_input_fails"]
    log(f"controls on toys: H1 code (9 nodes) met {r1['met']} runs " + ", ".join(f"{t} {v['end']} it {v['iterations']} max rel "
        f"{v['max_rel_err']:.1e}" for t, v in r1["runs"].items()) + f"; failing input {r1['fail_input']['failing_metric_lowest'][0]:.5f} "
        f"against {r1['fail_input']['closed_form']:.5f}; H2 code (8 nodes) met {r2['met']}: a negatives {r2['a']['n_negative']}, b "
        f"negatives {r2['b']['n_negative']}, max errors " + ", ".join(f"{t}{k} {v['max_err5']:.1e}" for t in ("a", "b") for k, v in r2[t]["runs"].items())
        + f"; failing input {r2['fail_input']['end']} max error {r2['fail_input']['max_err5']:.1e}: {ok}")
    return dict(H1=dict(met=r1["met"], fail=r1["fail_input_fails"]), H2=dict(met=r2["met"], fail=r2["fail_input_fails"],
                a_neg=r2["a"]["n_negative"], b_neg=r2["b"]["n_negative"]), ok=bool(ok))


SELFTESTS = dict(ends=st_ends, metric=st_metric, products=st_products, precond=st_precond, vacuum=st_vacuum,
                 solver=st_solver, power=st_power, h3h4=st_h3h4, labels=st_labels, row=st_row, robust=st_robust, controls=st_controls)


def selftest(names, out):
    import tempfile
    res = dict(started=time.time())
    log = print
    with tempfile.TemporaryDirectory(dir=str(PDIR / "hb")) as tmp:
        for nm in names:
            f = SELFTESTS[nm]
            t0 = time.time()
            r = f(log, tmp) if nm in ("solver", "row", "robust", "controls") else f(log)
            r["seconds"] = time.time() - t0
            res[nm] = r
    res["ok"] = bool(all(res[nm]["ok"] for nm in names))
    res["finished"] = time.time()
    if out:
        write_json(Path(out), res)
    print("SELFTEST", "PASSED" if res["ok"] else "FAILED", {nm: res[nm]["ok"] for nm in names}, flush=True)
    return res


# ----------------------------------------------------------------------------- the record of the print (reads end files and stored blocks only)

PLOTS = RESEARCH / "plots"
HB_DIR = PDIR / "hb"
PLAN_TIME = {"HE300-96": dict(end="PB300-96", t=(0.0761, 0.1976, 0.1065), phi=1.3e-7, nu=1.6e-6, lmax=1.76e4, asym6=9.7e-10),
             "HE500-96": dict(end="PB500-96", t=(0.0979, 0.2565, 0.1373), phi=2.4e-7, nu=2.6e-6, lmax=2.90e4, asym6=1.4e-9),
             "HE1000-96": dict(end="PA1000-96", t=(0.1447, 0.3983, 0.1999), phi=5.2e-7, nu=5.1e-6, lmax=5.75e4, asym6=2.2e-9)}
CLASS_STYLE = {TRANS: ("#257de0", "o"), ROT: ("#f47230", "s"), OTHER: ("#00b894", "^")}


def he_summary(rows_dir=ROWS_DIR, ctrl_dir=CONTROLS_DIR):
    """Every number of the tables of the print, from the end files of the rows HE and the control result files."""
    out = dict(tau=TAU, floor_factor=FLOOR_FACTOR, block=BLOCK, pairs=NPAIRS, caps=dict(iterations=CAP_ITER, products=CAP_PROD),
               delta=DELTA, controls={}, rows={})
    for cid in CONTROL_IDS:
        r = json.loads((Path(ctrl_dir) / cid / "result.json").read_text())
        tries = len(list((Path(ctrl_dir) / cid).glob("result_try*.json")))
        c = dict(met=r["met"], tries=tries, fail_input_fails=r.get("fail_input_fails"), fail_input_as_plan_says=r.get("fail_input_as_plan_says"))
        if cid == "H1":
            c.update(closed=[r["closed_form_lowest"], r["closed_form_next"]], fail_input=r["fail_input"],
                     runs={t: dict(end=v["end"], iterations=v["iterations"], products=v["products"], check_products=v["check_products"],
                                   theta=v["theta"], max_rel_err=v["max_rel_err"], max_resid=max(v["resid"])) for t, v in r["runs"].items()})
        elif cid == "H2":
            for toy in ("a", "b"):
                c[toy] = dict(full_lowest=r[toy]["full_lowest"][:5], n_negative=r[toy]["n_negative"], asym_rel=r[toy]["asym_rel"],
                              runs={t: dict(end=v["end"], iterations=v["iterations"], products=v["products"], max_err5=v["max_err5"],
                                            max_resid=max(v["resid"])) for t, v in r[toy]["runs"].items()})
            f = r["fail_input"]
            c["fail_input"] = dict(end=f["end"], iterations=f["iterations"], max_err5=f["max_err5"], max_resid=max(f["resid"]))
        else:
            h3 = r["h3"]
            c.update(phi=r["phi"], nu=r["nu"], plan_time=r["plan_time"], stored_end_equal=r["stored_end"]["equal"],
                     translation_quotients=[h3["R"]["1e-06"][k] for k in ("tx", "ty", "tz")], asym_1e6=h3["asym"]["1e-06"],
                     fail_input=dict(phi=h3["fail_input"]["phi"], nu=h3["fail_input"]["nu"], moved=h3["fail_input"]["translation_quotients_moved"]))
        out["controls"][cid] = c
    for rid in ROW_ORDER:
        d = json.loads((Path(rows_dir) / rid / "end.json").read_text())
        h3 = d.get("h3") or {}
        row = dict(end=d["end"], label_test=d["label_test"], K=d["K"], N=d["N"], E0=d.get("E0"), stored_end_equal=d.get("ends_check", {}).get("equal"),
                   phi=d.get("phi"), nu=d.get("nu"), floor_10phi=d.get("floor_10phi"), largest_w2=d.get("largest_w2"), g_Ginv=d.get("g_Ginv"),
                   tx_G=d.get("tx_G"), span_cosines=d.get("span_cosines"), r_E=d.get("r_E"), energy_centroid=d.get("energy_centroid"),
                   products=d.get("products"), evals=d.get("evals"), agreement=d.get("agreement"), d_G=d.get("d_G"), d_spacings=d.get("d_spacings"),
                   sentence=d.get("sentence"), cut=d.get("cut"), plan_time=PLAN_TIME[rid])
        if h3:
            row["H3"] = dict(met=h3["met"], phi=h3["phi"], nu=h3["nu"], products=h3["products"],
                             translation_quotients=[h3["R"]["1e-06"][k] for k in ("tx", "ty", "tz")], asym_1e6=h3["asym"]["1e-06"],
                             fail_input=dict(phi=h3["fail_input"]["phi"], nu=h3["fail_input"]["nu"], fails=h3["fail_input"]["fails"],
                                             moved=h3["fail_input"]["translation_quotients_moved"]))
        if d.get("h4"):
            row["H4"] = dict(met=d["h4"]["met"], cases=[dict(span=c["span"], built=c["built"], o_t=c["o_t"], o_r=c["o_r"], cls=c["cls"],
                                                           error=c["error"]) for c in d["h4"]["cases"]],
                             fail_input=dict(fails=d["h4"]["fail_input"]["fails"], raw_overlaps=d["h4"]["fail_input"]["raw_overlaps"],
                                             raw_classes=d["h4"]["fail_input"]["raw_classes"]))
        row["runs"] = {t: dict(end=r["end"], iterations=r["iterations"], solver_products=r["solver_products"], check_products=r["check_products"],
                               lowest=r["lowest"], chunks=[dict(iterations=c["iterations"], products=c["products"], lowest=min(c["theta"]),
                                                                max_resid=max(c["resid"]), converged=c["converged"]) for c in r["chunks"]],
                               vectors=[dict(index=v["index"], theta=v["theta"], ritz=v["ritz"], resid=v["resid"], o_t=v["o_t"], o_r=v["o_r"],
                                             cls=v["cls"], below=v["below"]) for v in r["vectors"]])
                       for t, r in d.get("runs", {}).items()}
        out["rows"][rid] = row
    return out


def he_weight(rid, rows_dir=ROWS_DIR, run="A"):
    """The per-node weight |u_n|^2 of the lowest stored vector of a run (standard form, G-unit), on the interior grid."""
    X, st = load_ckpt(Path(rows_dir) / rid / f"run{run}")
    lam = np.asarray(st["lam"])
    u = X[:, int(np.argmin(lam))]
    N = ROWS[rid]["N"]
    w = (u.reshape(N - 2, N - 2, N - 2, 6) ** 2).sum(-1)
    return w / w.sum(), float(lam.min())


def he_plots(summary, rows_dir=ROWS_DIR, plots=PLOTS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2 = "#191919", "#666666"
    paths = []
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for ax, rid in zip(axs, ROW_ORDER):
        r = summary["rows"][rid]
        for t, dx, fill in (("A", -0.12, True), ("B", 0.12, False)):
            for v in r["runs"][t]["vectors"]:
                col, mk = CLASS_STYLE[v["cls"]]
                ax.plot(v["index"] + 1 + dx, v["theta"], mk, ms=8, mfc=col if fill else "white", mec=col, mew=1.6, ls="none")
        ax.axhline(summary["tau"], color=ink2, lw=1.0, ls="--")
        ax.axhline(-r["floor_10phi"], color=ink2, lw=1.0, ls=":")
        ax.axhline(0.0, color=ink, lw=0.6)
        ax.text(8.55, summary["tau"] * 1.25, "tau = 1e-4", color=ink2, fontsize=8, ha="right", va="bottom")
        ax.text(0.55, -r["floor_10phi"] * 1.3, f"-10 phi = {-r['floor_10phi']:.2g}", color=ink2, fontsize=8, ha="left", va="top")
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.set_ylim(-1e-4, 0.3)
        ax.set_xlim(0.4, 8.6)
        ax.set_xticks(range(1, 9))
        ax.set_xlabel("Ritz Pair (Lowest First)", color=ink)
        ax.set_title(f"{rid}: {r['end']}", fontsize=10, color=ink)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("w^2 (Fresh Quotient, Symlog)", color=ink)
    handles = [plt.Line2D([], [], marker=CLASS_STYLE[c][1], color=CLASS_STYLE[c][0], ls="none", ms=8, label=c.title()) for c in (TRANS, ROT, OTHER)]
    handles += [plt.Line2D([], [], marker="o", mfc=ink2, mec=ink2, ls="none", ms=7, label="Run A (Filled)"),
                plt.Line2D([], [], marker="o", mfc="white", mec=ink2, ls="none", ms=7, label="Run B (Open)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.suptitle("The Hessian print: lowest 8 values of w^2 at each end, both runs, by class (a print with no bar; tau and -10 phi drawn)",
                 fontsize=11, color=ink)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    p = plots / "m5_64_he_lowest.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    paths.append(p)
    fig, axs = plt.subplots(3, 3, figsize=(11.5, 11.0))
    for i, rid in enumerate(ROW_ORDER):
        w, lo = he_weight(rid, rows_dir)
        N = ROWS[rid]["N"]
        x = EN.grid(N)[0][1:-1]
        c = np.array([(w.sum((1, 2)) * x).sum(), (w.sum((0, 2)) * x).sum(), (w.sum((0, 1)) * x).sum()])
        k = [int(np.argmin(np.abs(x - c[a]))) for a in range(3)]
        sl = [("z", w[:, :, k[2]].T, "x", "y"), ("y", w[:, k[1], :].T, "x", "z"), ("x", w[k[0], :, :].T, "y", "z")]
        vmax = max(s[1].max() for s in sl)
        for j, (ax_name, img, xl, yl) in enumerate(sl):
            ax = axs[i, j]
            im = ax.imshow(img, origin="lower", extent=(x[0], x[-1], x[0], x[-1]), cmap="Blues", vmin=0.0, vmax=vmax)
            ax.set_title(f"{rid}, {ax_name} = {x[k['xyz'.index(ax_name)]]:.3f}", fontsize=9, color=ink)
            ax.set_xlabel(xl, color=ink)
            ax.set_ylabel(yl, color=ink)
        cb = fig.colorbar(im, ax=list(axs[i]), shrink=0.85, pad=0.02)
        cb.set_label(f"Weight Per Node (lowest w^2 = {lo:.3g})", fontsize=8)
    fig.suptitle("The Hessian print: per-node weight |u_n|^2 of the lowest vector of run A, sections through its weight centroid (a print)",
                 fontsize=11, color=ink)
    p = plots / "m5_64_he_weight.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    paths.append(p)
    return paths


def he_report(out_json=None, plots=PLOTS):
    s = he_summary()
    out_json = Path(out_json) if out_json else HB_DIR / "he_summary.json"
    write_json(out_json, s)
    paths = he_plots(s, plots=plots) if plots is not None else []
    print("summary", out_json, out_json.stat().st_size, "bytes;", ", ".join(f"{p.name} {p.stat().st_size} bytes" for p in paths), flush=True)
    return s


# ----------------------------------------------------------------------------- the command line

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--row")
    ap.add_argument("--control")
    ap.add_argument("--out")
    ap.add_argument("--selftest", nargs="?", const=",".join(SELFTESTS))
    ap.add_argument("--check-ends", action="store_true")
    ap.add_argument("--he-report", action="store_true", help="the summary JSON and the plots of the print, from the end files")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--h3-retry", metavar="REASON", help="with --row: rerun H3 on a row that ended PRODUCTS NOT CONTROLLED")
    a = ap.parse_args()
    if a.list_rows:
        print(json.dumps(list_rows()))
        return
    if a.he_report:
        he_report(a.out, plots=None if a.no_plots else PLOTS)
        return
    if a.check_ends:
        print(json.dumps(RD.jsonable(st_ends(print)), indent=1))
        return
    if a.selftest is not None:
        names = [s for s in a.selftest.split(",") if s]
        r = selftest(names, a.out)
        sys.exit(0 if r["ok"] else 1)
    if a.row:
        if a.row not in ROWS:
            raise SystemExit(f"unknown row {a.row}")
        try:
            run_row(a.row, Path(a.out) if a.out else ROWS_DIR / a.row, h3_retry=a.h3_retry)
        except PowerWrap:
            print("power warning: state saved, exit 75 (rerun the same command after a wait)", flush=True)
            sys.exit(75)
        return
    if a.control:
        out = Path(a.out) if a.out else CONTROLS_DIR / a.control
        f = dict(H1=control_H1, H2=control_H2)
        f["H3-PB300-144"] = control_H3_PB300_144
        if a.control not in f:
            raise SystemExit(f"unknown control {a.control}")
        f[a.control](out)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
