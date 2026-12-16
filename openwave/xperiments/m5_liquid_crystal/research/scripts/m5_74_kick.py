"""M5.74, the kicked relaxation at 3/2 (m5_74_task_details.md, TASK PLANNING sections 1 to 13): the stored 1/2 line of
key H-2 of the M5.70 Hessian read (A2, K / sqrt(kappa H) = 0.051, delta = 0.03, eps = delta/10, the wall 8), carried
to a co-rotating polar grid, displaced along its pair-to-director and pair-to-time vectors at nu = 3/2, and relaxed by
the read's damped-Newton driver (path I) and by a preconditioned L-BFGS-B (path II); the readers, the words of
section 6, the controls C-1 to C-10, the timing unit and the launcher.

EQUATIONS FIRST
---------------
The field: M = U(phi/2) Mt(rho, phi) U(phi/2)^T, Mt = diag(g, 0, 0, 1) + sum_e x_e E_e over the ten entries
(s, u, v, e0, e3, m03, a13, a23, a01, a02) (index 0 the time, 1 and 2 the pair plane, 3 the director), carried as the
samples Mt(rho_k, phi_j) at the nodes of a read's radial grid and N_phi equally spaced angles. D_phi Mt = d_phi Mt +
(1/2)[J, Mt], d_phi by (12) of M5.68 amendment 2 (periodic entries: integer numbers |n| < N_phi/2, the Nyquist number
zeroed; antiperiodic entries: half-integer numbers |nu| <= (N_phi - 1)/2).
(E1) E_PG = sum_{k,q,j} W_q L_k rho_kq (2 pi / N_phi) [ kappa ||[A_kj, B_kqj / rho_kq]||_F^2
          + K F_A2(Mt_kqj; A_kj, B_kqj / rho_kq) + H sum_a (lambda_(a)(Mt_kqj) - d_(a))^2 ],
     Mt_kqj = (1 - t_q) Mt_kj + t_q Mt_k+1,j, A_kj = (Mt_k+1,j - Mt_kj) / L_k,
     B_kqj = (1 - t_q)(D_phi Mt)_kj + t_q (D_phi Mt)_k+1,j; d = (0, delta, 1, g), kappa = H = 1, g = 3,
     F_A2 (18) of M5.70: sum over the pairs (1,2), (3,4) of (1/2)|grad(lambda_P1 + lambda_P2)|^2
          + Delta_P^2 |grad(Delta_P^2)|^2 / (8 (Delta_P^4 + eps^4)).
     Held: the wall ring (the line's values), the Nyquist content of the periodic entries on every ring; the axis
     node carries one constant lab matrix M_0 (ten numbers), Mt(0, phi_j) = U(phi_j/2)^T M_0 U(phi_j/2).
(E2) the kick: dMt = Re[Z(rho) e^{i nu phi}] on (a13, a23) (pair-to-director) or (a01, a02) (pair-to-time), nu = 3/2.
(E3) X_+-(s) = X_line +- a(s) Re[Z e^{i nu phi}] + n, a(s) = s b(rho*) / ||Z(rho*)||_inf, ||n||_G = 1e-6 a(s) on A24;
     n = sum_{e,m} Re[c_em e^{i m phi}] exp(-(ln rho - ln 0.0615)^2 / 2), c_em complex normal (generator 7474, the
     order: entry, then number ascending; real part then imaginary part), |m| <= 11 (periodic), |m| <= 23/2 (anti).
(E4) R(a) = (dE(a) + dE(-a)) / (mu_g a^2), dE(a) = E_PG(X_line + a Re[Z e^{i nu phi}]) - E_PG(X_line), summed per
     sample against the line's sample.
(E5) a statement on the spectator block (not used by any word).
(E6) S_d = <lambda_(3) - lambda_(3)^line>_core, S_t = <lambda_(4) - lambda_(4)^line>_core,
     P_c = max_nodes |lambda_(c) - lambda_(c)^line|, Sigma = max(|S_d|, |S_t|, P_3, P_4),
     A_ps = ||x_anti||_G / ||x_anti^start||_G; core: rho <= rho_0.9, weight the lumped area times 2 pi / N_phi.
(E7) d(x, y) = min_alpha ||R_alpha x - y||_G / ||y - x_line||_G, R_alpha the spectral shift of the co-rotating samples.
G: the lumped area weight times 2 pi / N_phi times the Frobenius weight of each entry (the metric of the samples).
The local Hessian at a general point (new): the base point is brought to block form (weak pair | time, director) by
the exact solution Y0 of the Riccati equation B + S Y - Y W - Y B^T Y = 0 (an orthogonal frame
[[I, -Y^T], [Y, I]] diag(G_w^-1/2, G_o^-1/2)); around it the frame of a perturbation m is [I; Y](I - Y^T Y / 2) with
Y = Y1 + Y2 to second order, S0 Y1 - Y1 W0 = -m_ow, S0 Y2 - Y2 W0 = -(m_oo Y1 - Y1 m_ww); each cluster's 2 x 2 block
W = c + q.sigma gives the pin through c -+ |q| and A2 through Delta^2 = 4|q|^2, grad(Delta^2) = 8 q.p (p the traceless
part of the projected derivative), as in the read; second-order jets in the ten entries of Mt, and the A2 term linear
in each derivative matrix; the quartic in closed form.

EQUATION-TO-CODE MAP
--------------------
    the grid, the holds, the axis map, the metric G                 PG (unpack, pack, adj, Gx)
    (E1) and its gradient (eig_dens of the energy rows for A2)      PG.energy
    the local Hessian at a general point                            _point_hessian (_riccati, jets _jm, _jz)
    the ring assembly into a banded matrix or ring blocks           PG.hessian (_elem_tilde, PG._element_blocks)
    the count over ring blocks (the read's _count)                  count_rings
    the carry, L1 to L5                                             carry
    (E2), (E3), the common perturbation, (E4)                       kick_field, common_field, pretest
    path I (the read's continuation, unchanged, in saved segments)  path_one, Evals, save_state, load_state
    path II (L-BFGS-B, then the driver)                             path_two
    the energy at every step, ENERGY ROSE (section 14, item 1)      energy_trail
    a run of the pool, C-7 and its failing input                    run_item, c7_run, SectorSub, endpoint_prints
    (E6), (E7) (section 14, item 3), readouts O1 to O7, the flags   readouts, dist_e7, _e7_scan, sections
    the words of section 6, against the expectation                words, agree, against_expectation
    the final process, the prints, C-6 (a), the reads compared      final_process, prints, c6a_read, compare_reads
    the tries of the controls (section 7)                           try_state, record_try, check_tries
    C-10 against the first listing of the go                        control_C10, listing_of
    (in m5_74_run.py: C-1 to C-9, the timing unit, the projection, the cut order, the serial process, the launcher,
    the freeze, a new read, the selftest)

The script is split in two by part: this file (the instruments, the paths, the readers, the words, C-10) and
m5_74_run.py (the controls C-1 to C-9, the timing unit, the projection and the cut order, the launcher, the
selftest); every mode below is served by m5_74_run.py, and this file's main passes it on.

MODES
-----
    python3 -I -B m5_74_kick.py --selftest [core|paths|readers|words|launcher|controls|e2e|fixes]
    python3 -I -B m5_74_kick.py --timing --out DIR            (toy fields of the planned sizes; wall times only)
    python3 -I -B m5_74_kick.py --freeze --run DIR --mem-rule VALUES   (copies and hashes the scripts; the memory rule)
    python3 -I -B m5_74_kick.py --new-read --run DIR          (moves an earlier read whole to DIR/read_<n>/)
    python3 -I -B m5_74_kick.py --log-change CONTROL TEXT --run DIR   (a control's script change, under the identity)
    python3 -I -B m5_74_kick.py --driver --run DIR [--accept-misses]  (the launcher, from the frozen copy)
    python3 -I -B m5_74_kick.py --serial --run DIR            (started by the launcher)
    python3 -I -B m5_74_kick.py --item ID --run DIR           (one run of the pool; started by the launcher)
    python3 -I -B m5_74_kick.py --final --run DIR             (the readers, the words, C-10's second listing)
"""

import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if HERE.name == "scripts_frozen":
    KDIR = HERE.parent
else:
    KDIR = HERE.parent / "checkpoints" / "m5_74" / "run"
RDIR = KDIR.parents[2]
SCRIPTS = RDIR / "scripts"
CACHE = KDIR / "cache"


def own_dirs():
    """caches, bytecode and temporary files under the run folder; set before the read's modules load and again after
    (they set their own)"""
    os.environ["NUMBA_CACHE_DIR"] = str(CACHE / "numba")
    os.environ["PYTHONPYCACHEPREFIX"] = str(CACHE / "pycache")
    os.environ["MPLCONFIGDIR"] = str(CACHE / "mpl")
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(CACHE / "pycache")
    (CACHE / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(CACHE / "tmp")
    tempfile.tempdir = str(CACHE / "tmp")


own_dirs()
sys.path.insert(0, str(HERE))

import hashlib  # noqa: E402
import json  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

import m5_70_hessian as HX  # noqa: E402
import m5_70_regular as REG  # noqa: E402
import m5_70_radial as RD  # noqa: E402
import m5_68_radial as RAD  # noqa: E402
import m5_73_checks as C73  # noqa: E402
import m5_68_lattice as LT  # noqa: E402

own_dirs()

IMPORTED = ("m5_70_hessian.py", "m5_70_regular.py", "m5_70_radial.py", "m5_68_radial.py", "m5_73_checks.py",
            "m5_68_terms.py", "m5_68_lattice.py")
M570 = RDIR / "checkpoints" / "m5_70"
M573 = RDIR / "checkpoints" / "m5_73" / "run"
KEY = "E-A2-e10-K0.051-d0.03"
CFG = HX.key_cfg(KEY)
RES = {"A24": ("A", 24), "B24": ("B", 24), "A48": ("A", 48)}
RES_ORDER = ("A24", "B24", "A48")
NU = 1.5
VEC = {"dir": dict(k=2, ents=(6, 7), group="pair-director (a13, a23)", other=(5, 8, 9)),
       "time": dict(k=1, ents=(8, 9), group="pair-time (a01, a02)", other=(5, 6, 7))}
ANTI = (6, 7, 8, 9)
PERIODIC = (0, 1, 2, 3, 4, 5)
FRO = HX.FRO.copy()
EMAT = C73.EMAT.copy()
GX6, GW6 = HX.GX6.copy(), HX.GW6.copy()

# the plan's numbers (sections 2 to 8)
SIG_B = 1e-5                     # the band
CAPS = dict(damp=200, raises=30, halve=10, exact=30, lam0=1e-6, dec=1e-24)
SEG = 10                         # steps between saved states
L1_BAR, L2_BAR, L3_BAR, L4_BAR = 1e-13, 1e-24, 1e-6, 1e-8
L5_EXPECT = 88
S_REC, S_BIG = 1e-2, 1e-1
S_PRE = (1e-2, 10 ** -2.5, 1e-3)
R_BAR = 1e-4
N_REL = 1e-6
RHO_BAR = 0.0615
SEED_N, SEED_N2, SEED_V = 7474, 7475, 7071
LBFGS_CAP, II_DAMP, II_EXACT, PRECOND_SHIFT = 15000, 30, 30, 10.0
F_WALL, F_TOP, F_CUT, F_ROT = 0.1, 1e-3, 1e-3, 1e-2
SHIFTS = (-1e-6, -1e-5, -1e-4)
MEM_RULE = 6.0e9                 # the default only: the launch's number is given to the freeze and recorded there

# the three rules of the plan's section 14 (Amendment 1), one constant each
ENERGY_ROSE_BOUND = 1e-12        # section 14, item 1: a rise above this times |E_line| is ENERGY ROSE
C9D_D_BAR_OFF_SCAN = 1e-8        # section 14, item 2: C-9 (d) off the scan's points, d at most this (on them 1e-12)
E7_TURNS = 2                     # section 14, item 3: (E7) scans alpha over two turns (the first turn printed)


def _identity():
    """the frozen identity of the scripts that run (None outside a frozen copy)"""
    f = HERE / "IDENTITY.txt"
    return f.read_text().strip() if HERE.name == "scripts_frozen" and f.exists() else None


IDENTITY = _identity()

# the end-to-end test of the frozen chain on toys: honoured only when the run folder lies under cache/tmp/selftest_go
# and the environment names a fake stored folder of toys (never the stored line)
TEST = None
if os.environ.get("M574_TEST_ROOT") and "selftest_go" in str(KDIR) and "cache" in str(KDIR):
    TEST = json.loads((Path(os.environ["M574_TEST_ROOT"]) / "test_mode.json").read_text())
    M570 = Path(TEST["m570"])
    M573 = Path(TEST["m570"])
    L5_EXPECT = dict(TEST["l5_expect"])
    L2_BAR = float(TEST["l2_bar"])
    CAPS.update(TEST["caps"])
    LBFGS_CAP = int(TEST["lbfgs_cap"])
    PRECOND_SHIFT = float(TEST["precond_shift"])


def test_switch(name):
    """a switch of the end-to-end test (the environment), None outside test mode"""
    return os.environ.get(name) if TEST is not None else None


def cut_file(kdir):
    """the cut decision belongs to the go (section 8: once, before the controls), outside the reads"""
    return Path(kdir) / "cut.json"


def timing_file(kdir):
    return Path(kdir) / "timing.json"


# ============================================================================= small utilities
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha_arr(a):
    """the hash of an array's values (a signed zero read as zero: -0.0 and 0.0 are the same value)"""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, float) + 0.0).tobytes()).hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def write_json(path, d, stamp=True):
    """atomic: a temporary file in the same folder, then a rename; a record (a dict) carries the frozen identity
    that produced it"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if stamp and isinstance(d, dict):
        d = dict(d)
        d.setdefault("identity", IDENTITY)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(jsonable(d), f, indent=1)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def save_npz(path, **arrs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


class Flags:
    stop = None
    cap_epoch = None


def _on_term(signum, frame):  # noqa: ARG001
    Flags.stop = "stopped by a signal"


def stop_reason():
    if Flags.stop:
        return Flags.stop
    if Flags.cap_epoch is not None and time.time() >= Flags.cap_epoch:
        return "past the wall cap"
    return None


def check_cb():
    return stop_reason()


# ============================================================================= the co-rotating polar grid
def rot_half(phi):
    return C73.rot_half(phi)


class PG:
    """the polar grid of section 1 on the radii r with nphi angles: the unknowns x are the axis's ten lab numbers, then
    each free ring's samples (periodic entries in an orthonormal basis of the Nyquist-free subspace, antiperiodic
    entries as samples), entry-major; the wall ring and the Nyquist content are held at the line's values."""

    def __init__(self, r, nphi, cfg, X_hold):
        self.r = np.asarray(r, float)
        self.Nr = len(self.r)
        self.N = int(nphi)
        N = self.N
        self.cfg = cfg
        self.L = np.diff(self.r)
        self.phi = 2.0 * np.pi * np.arange(N) / N
        self.Dp = RAD.fourier_D(N)
        self.Da = RAD.fourier_D_anti(N)
        self.Dst = np.stack([self.Dp] * 6 + [self.Da] * 4)
        self.DstT = np.ascontiguousarray(np.transpose(self.Dst, (0, 2, 1)))
        self.Kc = HX.kc_matrix()
        nyq = (-1.0) ** np.arange(N) / np.sqrt(N)
        eN = np.zeros(N)
        eN[-1] = 1.0
        w = nyq - eN
        self.hw = w / np.linalg.norm(w)
        self.nyq = nyq
        self.T = (np.eye(N) - 2.0 * np.outer(self.hw, self.hw))[:, :N - 1]
        U = rot_half(self.phi)
        Phi = np.einsum("jba,cbd,jde->jaec", U, EMAT, U)       # Mt_j = U_j^T E_c U_j  -> (j, 4, 4, c)
        self.Phi = np.einsum("jabc,eab->jec", Phi, EMAT) / FRO[None, :, None]   # (N, 10 entries, 10 lab numbers)
        self.ns = [N - 1] * 6 + [N] * 4
        self.off = np.concatenate([[0], np.cumsum(self.ns)])
        self.nb = int(self.off[-1])
        self.nfree = self.Nr - 2
        self.n = 10 + self.nfree * self.nb
        self.kd = 2 * self.nb - 1
        ga = HX.lumped_area(self.r)
        self.ga = ga
        Gx = np.empty(self.n)
        Gx[:10] = 2.0 * np.pi * ga[0] * FRO
        per_ring = np.concatenate([np.full(self.ns[e], FRO[e]) for e in range(10)])
        Gx[10:] = ((2.0 * np.pi / N) * ga[1:-1, None] * per_ring[None, :]).ravel()
        self.Gx = Gx
        self.Gs = (2.0 * np.pi / N) * ga[:, None, None] * FRO[None, None, :] * np.ones((1, N, 1))
        self.set_hold(X_hold)
        self.prm = dict(kappa=float(cfg["kappa"]), H=float(cfg["H"]), K=float(cfg["K"]), eps=float(cfg["eps"] or 0.0),
                        t0=float(cfg["t0"]), d=np.array([0.0, float(cfg["delta"]), 1.0, float(cfg["t0"])]))
        self.base = np.diag([self.prm["t0"], 0.0, 0.0, 1.0])
        self.chunk = max(8, int(4096 // N))

    def set_hold(self, X_hold):
        X_hold = np.asarray(X_hold, float)
        self.hold = np.zeros((self.Nr, self.N, 10))
        self.hold[-1] = X_hold[-1]
        nq = np.einsum("kje,j->ke", X_hold[1:-1, :, :6], self.nyq)
        self.hold[1:-1, :, :6] = nq[:, None, :] * self.nyq[None, :, None]

    # ---- the maps between x and the samples X (Nr, N, 10)
    def unpack(self, x):
        N, nb = self.N, self.nb
        X = self.hold.copy()
        X[0] = self.Phi @ x[:10]
        xf = x[10:].reshape(self.nfree, nb)
        per = xf[:, :6 * (N - 1)].reshape(self.nfree, 6, N - 1)
        X[1:-1, :, :6] += np.einsum("kei,ji->kje", per, self.T)
        X[1:-1, :, 6:] = np.transpose(xf[:, 6 * (N - 1):].reshape(self.nfree, 4, N), (0, 2, 1))
        return X

    def adj(self, gX):
        """the gradient in x from the gradient in the samples"""
        N = self.N
        out = np.empty(self.n)
        out[:10] = np.einsum("jec,je->c", self.Phi, gX[0])
        per = np.einsum("kje,ji->kei", gX[1:-1, :, :6], self.T).reshape(self.nfree, 6 * (N - 1))
        anti = np.transpose(gX[1:-1, :, 6:], (0, 2, 1)).reshape(self.nfree, 4 * N)
        out[10:] = np.concatenate([per, anti], axis=1).ravel()
        return out

    def pack(self, X, tol=1e-12):
        """x of a sample field; raises if the field is not representable (its Nyquist content or wall differs from
        the hold, or its axis is not a constant lab matrix)"""
        X = np.asarray(X, float)
        N = self.N
        m0 = np.einsum("jec,je,e->c", self.Phi, X[0], FRO) / (N * FRO)
        scale = max(1.0, float(np.max(np.abs(X))))
        res_axis = float(np.max(np.abs(self.Phi @ m0 - X[0])))
        D = X - self.hold
        res_wall = float(np.max(np.abs(D[-1])))
        res_nyq = float(np.max(np.abs(np.einsum("kje,j->ke", D[1:-1, :, :6], self.nyq)))) if self.nfree else 0.0
        if max(res_axis, res_wall, res_nyq) > tol * scale:
            raise ValueError(f"a field the grid cannot carry: axis {res_axis:.1e}, wall {res_wall:.1e}, "
                             f"Nyquist {res_nyq:.1e}")
        x = np.empty(self.n)
        x[:10] = m0
        per = np.einsum("kje,ji->kei", D[1:-1, :, :6], self.T).reshape(self.nfree, 6 * (N - 1))
        anti = np.transpose(D[1:-1, :, 6:], (0, 2, 1)).reshape(self.nfree, 4 * N)
        x[10:] = np.concatenate([per, anti], axis=1).ravel()
        return x

    def gnorm2(self, X):
        """||X||_G^2 of a sample field (the samples' metric, every node)"""
        return float(np.sum(self.Gs * X * X))

    # ---- the angle derivative and its adjoint on the entries
    def dphi(self, X):
        Z = np.empty_like(X)
        Z[..., :6] = np.einsum("jl,kle->kje", self.Dp, X[..., :6])
        Z[..., 6:] = np.einsum("jl,kle->kje", self.Da, X[..., 6:])
        return Z

    def dphi_adj(self, G):
        out = np.empty_like(G)
        out[..., :6] = np.einsum("jl,kje->kle", self.Dp, G[..., :6])
        out[..., 6:] = np.einsum("jl,kje->kle", self.Da, G[..., 6:])
        return out

    # ---- (E1)
    def energy(self, X, need_grad=True, X_ref=None, terms=False, Kc=None, kill_anti_kc=False, adj_drop_kc=False):
        """(E1) of the samples X; with X_ref the change summed per sample against X_ref's sample; need_grad returns
        the gradient in the samples; terms: the three terms' gradients apart (quartic, K F_A2, H pin). Kc and
        kill_anti_kc: the controls' failing inputs only."""
        p = self.prm
        kap, Hp, K, eps = p["kappa"], p["H"], p["K"], p["eps"]
        Kc = self.Kc if Kc is None else Kc
        if kill_anti_kc:
            Kc = Kc.copy()
            Kc[6:, 6:] = 0.0

        def prep(Xa):
            Zf = self.dphi(Xa) + np.einsum("ef,kjf->kje", Kc, Xa)
            return Zf
        Zf = prep(X)
        Zr = prep(X_ref) if X_ref is not None else None
        nphi = self.N
        E = 0.0
        if need_grad:
            gX = np.zeros_like(X)
            gZ = np.zeros_like(X)
            gT = [np.zeros_like(X) for _ in range(3)] if terms else None
            gZT = [np.zeros_like(X) for _ in range(3)] if terms else None
        ne = self.Nr - 1
        for c0 in range(0, ne, self.chunk):
            ks = np.arange(c0, min(ne, c0 + self.chunk))
            L = self.L[ks]
            for t, wt in zip(GX6, GW6):
                rho = self.r[ks] + t * L
                w = (wt * L * rho * (2.0 * np.pi / nphi))[:, None]
                f, parts = self._dens(X, Zf, ks, t, rho, L, need_grad, terms)
                if X_ref is not None:
                    f0, _ = self._dens(X_ref, Zr, ks, t, rho, L, False, False)
                    E += float(np.sum(w * (f - f0)))
                else:
                    E += float(np.sum(w * f))
                if need_grad:
                    gx, ga, gb = parts["g"]
                    ww = w[..., None]
                    gX[ks] += (1.0 - t) * ww * gx - ww * ga / L[:, None, None]
                    gX[ks + 1] += t * ww * gx + ww * ga / L[:, None, None]
                    gbr = ww * gb / rho[:, None, None]
                    gZ[ks] += (1.0 - t) * gbr
                    gZ[ks + 1] += t * gbr
                    if terms:
                        for i in range(3):
                            gx_, ga_, gb_ = parts["gt"][i]
                            gT[i][ks] += (1.0 - t) * ww * gx_ - ww * ga_ / L[:, None, None]
                            gT[i][ks + 1] += t * ww * gx_ + ww * ga_ / L[:, None, None]
                            gbr_ = ww * gb_ / rho[:, None, None]
                            gZT[i][ks] += (1.0 - t) * gbr_
                            gZT[i][ks + 1] += t * gbr_
        if not need_grad:
            return E
        gX = gX + self.dphi_adj(gZ) + (0.0 if adj_drop_kc else np.einsum("ef,kje->kjf", Kc, gZ))
        if terms:
            gts = [gT[i] + self.dphi_adj(gZT[i]) + np.einsum("ef,kje->kjf", Kc, gZT[i]) for i in range(3)]
            return E, gX, gts
        return E, gX

    def _dens(self, X, Zf, ks, t, rho, L, need_grad, terms=False):
        p = self.prm
        kap, Hp, K, eps = p["kappa"], p["H"], p["K"], p["eps"]
        x = (1.0 - t) * X[ks] + t * X[ks + 1]
        a = (X[ks + 1] - X[ks]) / L[:, None, None]
        b = ((1.0 - t) * Zf[ks] + t * Zf[ks + 1]) / rho[:, None, None]
        Mt = self.base + np.einsum("kje,eab->kjab", x, EMAT)
        A = np.einsum("kje,eab->kjab", a, EMAT)
        Bt = np.einsum("kje,eab->kjab", b, EMAT)
        C = A @ Bt - Bt @ A
        fq = kap * np.einsum("...ij,...ij->...", C, C)
        lam, V = np.linalg.eigh(Mt)
        dd = lam - p["d"]
        fp = Hp * np.sum(dd * dd, -1)
        if K != 0.0:
            if need_grad:
                fk, GM, GD = REG.eig_dens(Mt, [A, Bt], eps, "A2", need_grad=True, eig_fn=lambda M_: (lam, V))
            else:
                fk = REG.eig_dens(Mt, [A, Bt], eps, "A2", need_grad=False, eig_fn=lambda M_: (lam, V))
        else:
            fk = np.zeros_like(fq)
        f = fq + K * fk + fp
        if not need_grad:
            return f, None
        gMq = np.zeros_like(Mt)
        gAq = 2.0 * kap * (C @ Bt - Bt @ C)
        gBq = 2.0 * kap * (A @ C - C @ A)
        gMp = np.einsum("...ia,...a,...ja->...ij", V, 2.0 * Hp * dd, V)
        if K != 0.0:
            gMk, gAk, gBk = K * GM, K * GD[0], K * GD[1]
        else:
            gMk = gAk = gBk = np.zeros_like(Mt)

        def ent(G4):
            return np.einsum("kjab,eab->kje", G4, EMAT)
        g = (ent(gMq + gMk + gMp), ent(gAq + gAk), ent(gBq + gBk))
        out = dict(g=g)
        if terms:
            z = np.zeros_like(g[0])
            out["gt"] = [(ent(gMq), ent(gAq), ent(gBq)), (ent(gMk), ent(gAk), ent(gBk)), (ent(gMp), z, z)]
        return f, out

    def energy_x(self, x):
        return self.energy(self.unpack(x), need_grad=False)

    def grad_x(self, x):
        E, gX = self.energy(self.unpack(x))
        return E, self.adj(gX)


# ============================================================================= the local Hessian at a general point
_EM = np.ascontiguousarray(EMAT)
_KQ = np.ascontiguousarray(np.array([[_EM[e] @ _EM[f] - _EM[f] @ _EM[e] for f in range(10)] for e in range(10)]))
_PERM = np.array([1, 2, 0, 3], np.int64)
_L1 = 111
_L2 = 421


@njit(cache=True)
def _jm(J, o, a, b, c):
    """J[o] += c J[a] J[b], second-order jets in 10 variables"""
    va = J[a, 0]
    vb = J[b, 0]
    J[o, 0] += c * va * vb
    for i in range(10):
        J[o, 1 + i] += c * (va * J[b, 1 + i] + vb * J[a, 1 + i])
    for i in range(10):
        gai = J[a, 1 + i]
        gbi = J[b, 1 + i]
        for j in range(10):
            J[o, 11 + 10 * i + j] += c * (va * J[b, 11 + 10 * i + j] + vb * J[a, 11 + 10 * i + j]
                                          + gai * J[b, 1 + j] + gbi * J[a, 1 + j])


@njit(cache=True)
def _jz(J, o, a, b, c):
    """J[o] += c J[a] J[b] for jets taken as zero-valued (their values and Hessians do not enter): the second-order
    part of a product of two first-order quantities"""
    for i in range(10):
        gai = J[a, 1 + i]
        gbi = J[b, 1 + i]
        for j in range(10):
            J[o, 11 + 10 * i + j] += c * (gai * J[b, 1 + j] + gbi * J[a, 1 + j])


@njit(cache=True)
def _jax(J, o, a, c):
    for i in range(J.shape[1]):
        J[o, i] += c * J[a, i]


@njit(cache=True)
def _jf(J, o, a, f0, f1, f2, n):
    """J[o] = f(J[a]) with f(v) = f0, f'(v) = f1, f''(v) = f2; n variables"""
    J[o, 0] = f0
    for i in range(n):
        J[o, 1 + i] = f1 * J[a, 1 + i]
    for i in range(n):
        gi = J[a, 1 + i]
        for j in range(n):
            J[o, 1 + n + n * i + j] = f1 * J[a, 1 + n + n * i + j] + f2 * gi * J[a, 1 + j]


@njit(cache=True)
def _jm2(J, o, a, b, c):
    """J[o] += c J[a] J[b], second-order jets in 20 variables"""
    va = J[a, 0]
    vb = J[b, 0]
    J[o, 0] += c * va * vb
    for i in range(20):
        J[o, 1 + i] += c * (va * J[b, 1 + i] + vb * J[a, 1 + i])
    for i in range(20):
        gai = J[a, 1 + i]
        gbi = J[b, 1 + i]
        for j in range(20):
            J[o, 21 + 20 * i + j] += c * (va * J[b, 21 + 20 * i + j] + vb * J[a, 21 + 20 * i + j]
                                          + gai * J[b, 1 + j] + gbi * J[a, 1 + j])


@njit(cache=True)
def _embed(J1, a, J2, o):
    """a 10-variable jet as a 20-variable one (its variables first)"""
    for i in range(_L2):
        J2[o, i] = 0.0
    J2[o, 0] = J1[a, 0]
    for i in range(10):
        J2[o, 1 + i] = J1[a, 1 + i]
        for j in range(10):
            J2[o, 21 + 20 * i + j] = J1[a, 11 + 10 * i + j]


@njit(cache=True)
def _inv_sqrt2(a, b, c):
    """(G)^(-1/2) of the 2 x 2 symmetric positive definite [[a, b], [b, c]]"""
    det = a * c - b * b
    s = np.sqrt(det)
    t = np.sqrt(a + c + 2.0 * s)
    r00, r01, r11 = (a + s) / t, b / t, (c + s) / t
    dr = r00 * r11 - r01 * r01
    return r11 / dr, -r01 / dr, r00 / dr


# ---- double-double arithmetic for the base frame (values only)
@njit(cache=True)
def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


@njit(cache=True)
def _two_prod(a, b):
    p = a * b
    c = 134217729.0 * a
    ah = c - (c - a)
    al = a - ah
    c = 134217729.0 * b
    bh = c - (c - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@njit(cache=True)
def _dda(ah, al, bh, bl):
    s, e = _two_sum(ah, bh)
    e += al + bl
    return _two_sum(s, e)


@njit(cache=True)
def _ddm(ah, al, bh, bl):
    p, e = _two_prod(ah, bh)
    e += ah * bl + al * bh
    return _two_sum(p, e)


@njit(cache=True)
def _ddd(ah, al, bh, bl):
    q1 = ah / bh
    ph, pl = _ddm(q1, 0.0, bh, bl)
    rh, rl = _dda(ah, al, -ph, -pl)
    q2 = rh / bh
    ph, pl = _ddm(q2, 0.0, bh, bl)
    rh, rl = _dda(rh, rl, -ph, -pl)
    s, e = _two_sum(q1, q2)
    return _dda(s, e, rh / bh, 0.0)


@njit(cache=True)
def _dds(ah, al):
    x = np.sqrt(ah)
    ph, pl = _two_prod(x, x)
    rh, rl = _dda(ah, al, -ph, -pl)
    return _two_sum(x, rh / (2.0 * x))


@njit(cache=True)
def _mmd(Ah, Al, Bh, Bl):
    """A B for 2 x 2 double-double matrices given as (hi, lo)"""
    Ch = np.zeros((2, 2))
    Cl = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            sh, sl = 0.0, 0.0
            for k in range(2):
                ph, pl = _ddm(Ah[i, k], Al[i, k], Bh[k, j], Bl[k, j])
                sh, sl = _dda(sh, sl, ph, pl)
            Ch[i, j], Cl[i, j] = sh, sl
    return Ch, Cl


@njit(cache=True)
def _add_d(Ah, Al, Bh, Bl, sgn):
    Ch = np.zeros((2, 2))
    Cl = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            Ch[i, j], Cl[i, j] = _dda(Ah[i, j], Al[i, j], sgn * Bh[i, j], sgn * Bl[i, j])
    return Ch, Cl


@njit(cache=True)
def _isq_d(Ah, Al):
    """(A)^(-1/2) of a 2 x 2 symmetric positive definite double-double matrix (the symmetric part of A)"""
    ah, al = Ah[0, 0], Al[0, 0]
    ch, cl = Ah[1, 1], Al[1, 1]
    th, tl = _dda(Ah[0, 1], Al[0, 1], Ah[1, 0], Al[1, 0])
    bh, bl = 0.5 * th, 0.5 * tl
    p1h, p1l = _ddm(ah, al, ch, cl)
    p2h, p2l = _ddm(bh, bl, bh, bl)
    dh, dl = _dda(p1h, p1l, -p2h, -p2l)
    sh, sl = _dds(dh, dl)
    xh, xl = _dda(ah, al, ch, cl)
    xh, xl = _dda(xh, xl, 2.0 * sh, 2.0 * sl)
    tsh, tsl = _dds(xh, xl)
    yh, yl = _dda(ah, al, sh, sl)
    r00h, r00l = _ddd(yh, yl, tsh, tsl)
    yh, yl = _dda(ch, cl, sh, sl)
    r11h, r11l = _ddd(yh, yl, tsh, tsl)
    r01h, r01l = _ddd(bh, bl, tsh, tsl)
    p1h, p1l = _ddm(r00h, r00l, r11h, r11l)
    p2h, p2l = _ddm(r01h, r01l, r01h, r01l)
    drh, drl = _dda(p1h, p1l, -p2h, -p2l)
    Rh = np.zeros((2, 2))
    Rl = np.zeros((2, 2))
    Rh[0, 0], Rl[0, 0] = _ddd(r11h, r11l, drh, drl)
    Rh[1, 1], Rl[1, 1] = _ddd(r00h, r00l, drh, drl)
    Rh[0, 1], Rl[0, 1] = _ddd(-r01h, -r01l, drh, drl)
    Rh[1, 0], Rl[1, 0] = Rh[0, 1], Rl[0, 1]
    return Rh, Rl


@njit(cache=True)
def _riccati(xv, t0, Q, base):
    """the exact block form of the base point: Y with B + S Y - Y W - Y B^T Y = 0 (Newton from the span of the two
    lowest eigenvectors, then two refinements with the residual in double-double), the orthogonal frame Q (lab rows;
    columns the weak pair, then the time and director cluster) and each cluster's block in that frame as
    base = (c_w, qz_w, qx_w, c_s, qz_s, qx_s), computed in double-double from the entries, so that a traceless part
    keeps its relative accuracy as a gap falls. Returns the Newton iterations used, or -1 if not converged."""
    s_, u_, v_, e0, e3, m3 = xv[0], xv[1], xv[2], xv[3], xv[4], xv[5]
    W = np.array([[s_ + u_, v_], [v_, s_ - u_]])
    tt = t0 + e0
    dd_ = 1.0 + e3
    S = np.array([[tt, m3], [m3, dd_]])
    B = np.array([[xv[8], xv[9]], [xv[6], xv[7]]])          # rows time, director; columns the pair plane
    Z2 = np.zeros((2, 2))
    # exact double-double forms of W and S from the entries (s + u, s - u, t0 + e0, 1 + e3 kept to all digits)
    Wh = np.zeros((2, 2))
    Wl = np.zeros((2, 2))
    Wh[0, 0], Wl[0, 0] = _two_sum(s_, u_)
    Wh[1, 1], Wl[1, 1] = _two_sum(s_, -u_)
    Wh[0, 1] = Wh[1, 0] = v_
    Sh = np.zeros((2, 2))
    Sl = np.zeros((2, 2))
    Sh[0, 0], Sl[0, 0] = _two_sum(t0, e0)
    Sh[1, 1], Sl[1, 1] = _two_sum(1.0, e3)
    Sh[0, 1] = Sh[1, 0] = m3
    Y = np.zeros((2, 2))
    Yl = np.zeros((2, 2))
    its = 0
    if B[0, 0] != 0.0 or B[0, 1] != 0.0 or B[1, 0] != 0.0 or B[1, 1] != 0.0:
        Mp = np.zeros((4, 4))
        Mp[0:2, 0:2] = W
        Mp[2:4, 2:4] = S
        Mp[2:4, 0:2] = B
        Mp[0:2, 2:4] = B.T
        lam_, V_ = np.linalg.eigh(Mp)
        Vw = np.ascontiguousarray(V_[0:2, 0:2])
        Vo = np.ascontiguousarray(V_[2:4, 0:2])
        Y = Vo @ np.linalg.inv(Vw)
        conv = False
        prev = 1e308
        Lm = np.zeros((4, 4))
        for it in range(60):
            its = it + 1
            F = B + S @ Y - Y @ W - Y @ B.T @ Y
            Shh = S - Y @ B.T
            Whh = W + B.T @ Y
            Lm[:, :] = 0.0
            for i in range(2):
                for j in range(2):
                    rr = 2 * i + j
                    for k in range(2):
                        Lm[rr, 2 * k + j] += Shh[i, k]
                        Lm[rr, 2 * i + k] -= Whh[k, j]
            rhs = np.empty(4)
            for i in range(2):
                for j in range(2):
                    rhs[2 * i + j] = -F[i, j]
            dv = np.linalg.solve(Lm, rhs)
            big = 0.0
            ybig = 0.0
            for i in range(2):
                for j in range(2):
                    Y[i, j] += dv[2 * i + j]
                    big = max(big, abs(dv[2 * i + j]))
                    ybig = max(ybig, abs(Y[i, j]))
            if big <= 4.0e-16 * ybig or big == 0.0:
                conv = True
                break
            if it >= 2 and big <= 1e-12 * ybig and big >= 0.25 * prev:
                conv = True
                break
            prev = big
        if not conv:
            return -1
        # two refinements with the residual in double-double
        Bh, Bl = B.copy(), Z2.copy()
        BTh, BTl = np.ascontiguousarray(B.T), Z2.copy()
        for ref in range(2):
            SYh, SYl = _mmd(Sh, Sl, Y, Yl)
            YWh, YWl = _mmd(Y, Yl, Wh, Wl)
            YBh, YBl = _mmd(Y, Yl, BTh, BTl)
            YBYh, YBYl = _mmd(YBh, YBl, Y, Yl)
            Fh, Fl = _add_d(Bh, Bl, SYh, SYl, 1.0)
            Fh, Fl = _add_d(Fh, Fl, YWh, YWl, -1.0)
            Fh, Fl = _add_d(Fh, Fl, YBYh, YBYl, -1.0)
            rhs = np.empty(4)
            for i in range(2):
                for j in range(2):
                    rhs[2 * i + j] = -Fh[i, j]
            dv = np.linalg.solve(Lm, rhs)
            for i in range(2):
                for j in range(2):
                    Y[i, j], Yl[i, j] = _dda(Y[i, j], Yl[i, j], dv[2 * i + j], 0.0)
    YT = np.ascontiguousarray(Y.T)
    YTl = np.ascontiguousarray(Yl.T)
    Ih = np.eye(2)
    YtYh, YtYl = _mmd(YT, YTl, Y, Yl)
    YYth, YYtl = _mmd(Y, Yl, YT, YTl)
    Gh_, Gl_ = _add_d(Ih, Z2, YtYh, YtYl, 1.0)
    Goh_, Gol_ = _add_d(Ih, Z2, YYth, YYtl, 1.0)
    Rh, Rl = _isq_d(Gh_, Gl_)
    Roh, Rol = _isq_d(Goh_, Gol_)
    BT = np.ascontiguousarray(B.T)
    # Nw = W + Y^T B + B^T Y + Y^T S Y ; No = S - Y B^T - B Y^T + Y W Y^T
    t1h, t1l = _mmd(YT, YTl, B, Z2)
    t2h, t2l = _mmd(BT, Z2, Y, Yl)
    t3h, t3l = _mmd(YT, YTl, Sh, Sl)
    t3h, t3l = _mmd(t3h, t3l, Y, Yl)
    Nwh, Nwl = _add_d(Wh, Wl, t1h, t1l, 1.0)
    Nwh, Nwl = _add_d(Nwh, Nwl, t2h, t2l, 1.0)
    Nwh, Nwl = _add_d(Nwh, Nwl, t3h, t3l, 1.0)
    t1h, t1l = _mmd(Y, Yl, BT, Z2)
    t2h, t2l = _mmd(B, Z2, YT, YTl)
    t3h, t3l = _mmd(Y, Yl, Wh, Wl)
    t3h, t3l = _mmd(t3h, t3l, YT, YTl)
    Noh, Nol = _add_d(Sh, Sl, t1h, t1l, -1.0)
    Noh, Nol = _add_d(Noh, Nol, t2h, t2l, -1.0)
    Noh, Nol = _add_d(Noh, Nol, t3h, t3l, 1.0)
    for clus in range(2):
        if clus == 0:
            Ah, Al = _mmd(Rh, Rl, Nwh, Nwl)
            Ah, Al = _mmd(Ah, Al, Rh, Rl)
        else:
            Ah, Al = _mmd(Roh, Rol, Noh, Nol)
            Ah, Al = _mmd(Ah, Al, Roh, Rol)
        ch, cl = _dda(Ah[0, 0], Al[0, 0], Ah[1, 1], Al[1, 1])
        qh, ql = _dda(Ah[0, 0], Al[0, 0], -Ah[1, 1], -Al[1, 1])
        xh, xl = _dda(Ah[0, 1], Al[0, 1], Ah[1, 0], Al[1, 0])
        base[3 * clus + 0] = 0.5 * (ch + cl)
        base[3 * clus + 1] = 0.5 * (qh + ql)
        base[3 * clus + 2] = 0.5 * (xh + xl)
    Fw = np.zeros((4, 2))
    Fo = np.zeros((4, 2))
    YG = _mmd(Y, Yl, Rh, Rl)[0]
    YTG = _mmd(YT, YTl, Roh, Rol)[0]
    Fw[0:2, :] = Rh
    Fw[2:4, :] = YG
    Fo[0:2, :] = -YTG
    Fo[2:4, :] = Roh
    for rr in range(4):
        for c in range(2):
            Q[_PERM[rr], c] = Fw[rr, c]
            Q[_PERM[rr], 2 + c] = Fo[rr, c]
    return its


@njit(cache=True)
def _zero_rows(J, a, b):
    for i in range(a, b):
        for k in range(J.shape[1]):
            J[i, k] = 0.0


@njit(cache=True)
def _project(J1, F0, mp0, out0, Yt0, c0):
    """the cluster block of a 4 x 4 jet matrix (slots mp0 .. mp0 + 15, its own trace part of the cluster removed
    from its values) through the frame F (slots F0 .. F0 + 7): out (slots out0, out0 + 1, out0 + 2 for the
    components 00, 11, 01) = F^T M F - c0 (Y^T Y or Y Y^T, slots Yt0 .. Yt0 + 2); temporaries 54 .. 61"""
    _zero_rows(J1, 54, 62)
    _zero_rows(J1, out0, out0 + 3)
    for a in range(4):
        for c in range(2):
            for b in range(4):
                _jm(J1, 54 + 2 * a + c, mp0 + 4 * a + b, F0 + 2 * b + c, 1.0)
    for m in range(3):
        c = 0 if m == 0 else (1 if m == 1 else 0)
        d = 0 if m == 0 else 1
        for a in range(4):
            _jm(J1, out0 + m, F0 + 2 * a + c, 54 + 2 * a + d, 1.0)
        if c0 != 0.0:
            _jax(J1, out0 + m, Yt0 + m, -c0)


@njit(cache=True)
def _point_hessian(xv, av, bv, prm, mode, h, g, e3, J1, J2):
    """the density of (1') with the pin at the point (IE-G's density), its gradient g (30) and Hessian h (30 x 30) in
    the inputs (x, d_rho x, D_phi x / rho) at a general point; e3 the three terms (quartic, K F_A2, H pin).
    mode 1: the weak-strong blocks of the derivative inputs left out (the read's sector form forced; C-3's failing
    input). Returns 0, or -1 when the base frame did not converge, -2 when a gap is exactly zero."""
    kap, Hp, K, eps4, t0 = prm[0], prm[1], prm[2], prm[3], prm[4]
    Q = np.zeros((4, 4))
    base = np.zeros(6)
    its = _riccati(xv, t0, Q, base)
    if its < 0:
        return -1
    Ep = np.empty((10, 4, 4))
    for e in range(10):
        Ep[e] = Q.T @ _EM[e] @ Q
    # the derivative matrices in the frame, from the rotated basis matrices (linear in the entries)
    Dp = np.zeros((2, 4, 4))
    for e in range(10):
        for a in range(4):
            for b in range(4):
                Dp[0, a, b] += av[e] * Ep[e, a, b]
                Dp[1, a, b] += bv[e] * Ep[e, a, b]
    # their cluster trace parts and traceless parts, also from the entries
    dtr = np.zeros((2, 2))
    dtl = np.zeros((2, 2, 3))
    for w in range(2):
        vv = av if w == 0 else bv
        for e in range(10):
            dtr[w, 0] += vv[e] * 0.5 * (Ep[e, 0, 0] + Ep[e, 1, 1])
            dtr[w, 1] += vv[e] * 0.5 * (Ep[e, 2, 2] + Ep[e, 3, 3])
            dtl[w, 0, 0] += vv[e] * 0.5 * (Ep[e, 0, 0] - Ep[e, 1, 1])
            dtl[w, 0, 1] += vv[e] * 0.5 * (Ep[e, 0, 1] + Ep[e, 1, 0])
            dtl[w, 1, 0] += vv[e] * 0.5 * (Ep[e, 2, 2] - Ep[e, 3, 3])
            dtl[w, 1, 1] += vv[e] * 0.5 * (Ep[e, 2, 3] + Ep[e, 3, 2])
    if mode == 1:
        for w in range(2):
            for a in range(2):
                for b in range(2, 4):
                    Dp[w, a, b] = 0.0
                    Dp[w, b, a] = 0.0
    cw0, qz0, qx0, cs0, rz0, rx0 = base[0], base[1], base[2], base[3], base[4], base[5]
    W0 = np.array([[cw0 + qz0, qx0], [qx0, cw0 - qz0]])
    S0 = np.array([[cs0 + rz0, rx0], [rx0, cs0 - rz0]])
    Lm = np.zeros((4, 4))
    for i in range(2):
        for j in range(2):
            rr = 2 * i + j
            for k in range(2):
                Lm[rr, 2 * k + j] += S0[i, k]
                Lm[rr, 2 * i + k] -= W0[k, j]
    Li = np.linalg.inv(Lm)
    _zero_rows(J1, 0, J1.shape[0])
    # slots: MP (the perturbation, gradients only) 0..15, Y1 16..19, R2 20..23, Y2 24..27, Y 28..31, YtY 32..34,
    # YYt 35..37, Fw 38..45, Fo 46..53, P 54..61, Wdev 62..64, Sdev 65..67, scalars 68..79, gamma 80..83,
    # K 84..86, the valued 4 x 4 matrices: weak view 87..102, strong view 103..118, D views 119..134
    for a in range(4):
        for b in range(4):
            for e in range(10):
                J1[4 * a + b, 1 + e] = Ep[e, a, b]
    for rr in range(4):
        for s in range(4):
            _jax(J1, 16 + rr, 4 * (2 + s // 2) + s % 2, -Li[rr, s])
    for i in range(2):
        for j in range(2):
            o = 20 + 2 * i + j
            for k in range(2):
                _jz(J1, o, 4 * (2 + i) + (2 + k), 16 + 2 * k + j, -1.0)
                _jz(J1, o, 16 + 2 * i + k, 4 * k + j, 1.0)
    for rr in range(4):
        for s in range(4):
            _jax(J1, 24 + rr, 20 + s, Li[rr, s])
    for rr in range(4):
        _jax(J1, 28 + rr, 16 + rr, 1.0)
        _jax(J1, 28 + rr, 24 + rr, 1.0)
    for m in range(3):
        c = 0 if m == 0 else (1 if m == 1 else 0)
        d = 0 if m == 0 else 1
        for i in range(2):
            _jz(J1, 32 + m, 28 + 2 * i + c, 28 + 2 * i + d, 1.0)
            _jz(J1, 35 + m, 28 + 2 * c + i, 28 + 2 * d + i, 1.0)
    for rr in range(4):
        for c in range(2):
            o = 38 + 2 * rr + c
            if rr < 2:
                J1[o, 0] = 1.0 if rr == c else 0.0
                _jax(J1, o, 32 + (2 if rr != c else rr), -0.5)
            else:
                _jax(J1, o, 28 + 2 * (rr - 2) + c, 1.0)
            o2 = 46 + 2 * rr + c
            if rr < 2:
                _jax(J1, o2, 28 + 2 * c + rr, -1.0)
            else:
                J1[o2, 0] = 1.0 if (rr - 2) == c else 0.0
                _jax(J1, o2, 35 + (2 if (rr - 2) != c else (rr - 2)), -0.5)
    # the two views of M' = M0' + m': weak view (the weak block's trace part cw0 removed), strong view (cs0 removed)
    for a in range(4):
        for b in range(4):
            _jax(J1, 87 + 4 * a + b, 4 * a + b, 1.0)
            _jax(J1, 103 + 4 * a + b, 4 * a + b, 1.0)
    J1[87 + 0, 0], J1[87 + 5, 0], J1[87 + 1, 0], J1[87 + 4, 0] = qz0, -qz0, qx0, qx0
    J1[87 + 10, 0], J1[87 + 15, 0], J1[87 + 11, 0], J1[87 + 14, 0] = cs0 + rz0, cs0 - rz0, rx0, rx0
    J1[103 + 0, 0], J1[103 + 5, 0], J1[103 + 1, 0], J1[103 + 4, 0] = cw0 + qz0, cw0 - qz0, qx0, qx0
    J1[103 + 10, 0], J1[103 + 15, 0], J1[103 + 11, 0], J1[103 + 14, 0] = rz0, -rz0, rx0, rx0
    _project(J1, 38, 87, 62, 32, cw0)
    _project(J1, 46, 103, 65, 35, cs0)
    # scalars: 68 c, 69 qz, 70 qx, 71 qq, 72 |q| (weak); 73 .. 77 (strong); 78 pin; 79 tmp
    for clus in range(2):
        W_ = 62 if clus == 0 else 65
        b_ = 68 if clus == 0 else 73
        _jax(J1, b_, W_ + 0, 0.5)
        _jax(J1, b_, W_ + 1, 0.5)
        J1[b_, 0] += cw0 if clus == 0 else cs0
        _jax(J1, b_ + 1, W_ + 0, 0.5)
        _jax(J1, b_ + 1, W_ + 1, -0.5)
        _jax(J1, b_ + 2, W_ + 2, 1.0)
        _jm(J1, b_ + 3, b_ + 1, b_ + 1, 1.0)
        _jm(J1, b_ + 3, b_ + 2, b_ + 2, 1.0)
        v = J1[b_ + 3, 0]
        if v <= 0.0:
            return -2
        sv = np.sqrt(v)
        _jf(J1, b_ + 4, b_ + 3, sv, 0.5 / sv, -0.25 / (v * sv), 10)
    for clus in range(2):
        b_ = 68 if clus == 0 else 73
        for sg in range(2):
            _zero_rows(J1, 79, 80)
            _jax(J1, 79, b_, 1.0)
            _jax(J1, 79, b_ + 4, -1.0 if sg == 0 else 1.0)
            J1[79, 0] -= prm[5 + 2 * clus + sg]
            _jm(J1, 78, 79, 79, Hp)
    # the quartic in closed form
    A0 = np.zeros((4, 4))
    B0 = np.zeros((4, 4))
    for e in range(10):
        for a in range(4):
            for b in range(4):
                A0[a, b] += av[e] * _EM[e, a, b]
                B0[a, b] += bv[e] * _EM[e, a, b]
    Cm = A0 @ B0 - B0 @ A0
    Ve = np.empty((10, 4, 4))
    Ue = np.empty((10, 4, 4))
    for e in range(10):
        Ve[e] = _EM[e] @ B0 - B0 @ _EM[e]
        Ue[e] = A0 @ _EM[e] - _EM[e] @ A0
    for i in range(30):
        g[i] = 0.0
        for j in range(30):
            h[i, j] = 0.0
    qv = 0.0
    for a in range(4):
        for b in range(4):
            qv += Cm[a, b] * Cm[a, b]
    e3[0] = kap * qv
    e3[1] = 0.0
    e3[2] = J1[78, 0]
    for e in range(10):
        s1 = 0.0
        s2 = 0.0
        for a in range(4):
            for b in range(4):
                s1 += Cm[a, b] * Ve[e, a, b]
                s2 += Cm[a, b] * Ue[e, a, b]
        g[10 + e] += 2.0 * kap * s1
        g[20 + e] += 2.0 * kap * s2
    for e in range(10):
        for f in range(10):
            vv = 0.0
            uu = 0.0
            vu = 0.0
            ck = 0.0
            for a in range(4):
                for b in range(4):
                    vv += Ve[e, a, b] * Ve[f, a, b]
                    uu += Ue[e, a, b] * Ue[f, a, b]
                    vu += Ve[e, a, b] * Ue[f, a, b]
                    ck += Cm[a, b] * _KQ[e, f, a, b]
            h[10 + e, 10 + f] += 2.0 * kap * vv
            h[20 + e, 20 + f] += 2.0 * kap * uu
            h[10 + e, 20 + f] += 2.0 * kap * (vu + ck)
            h[20 + f, 10 + e] += 2.0 * kap * (vu + ck)
    for i in range(10):
        g[i] += J1[78, 1 + i]
        for j in range(10):
            h[i, j] += J1[78, 11 + 10 * i + j]
    if K == 0.0:
        return 0
    # A2: per basis matrix E_e, its cluster blocks F^T E_e' F to first order (values and gradients)
    kv = np.zeros((2, 10, 3))
    kg = np.zeros((2, 10, 3, 10))
    for e in range(10):
        trw = 0.5 * (Ep[e, 0, 0] + Ep[e, 1, 1])
        trs = 0.5 * (Ep[e, 2, 2] + Ep[e, 3, 3])
        kv[0, e, 0] = 0.5 * (Ep[e, 0, 0] + Ep[e, 1, 1])
        kv[0, e, 1] = 0.5 * (Ep[e, 0, 0] - Ep[e, 1, 1])
        kv[0, e, 2] = 0.5 * (Ep[e, 0, 1] + Ep[e, 1, 0])
        kv[1, e, 0] = 0.5 * (Ep[e, 2, 2] + Ep[e, 3, 3])
        kv[1, e, 1] = 0.5 * (Ep[e, 2, 2] - Ep[e, 3, 3])
        kv[1, e, 2] = 0.5 * (Ep[e, 2, 3] + Ep[e, 3, 2])
        for i in range(10):
            # (Y1^T X_ow + X_wo Y1)[c, d] and -(Y1 X_wo + X_ow Y1^T)[c, d], then (trace, traceless) components
            mw = np.zeros((2, 2))
            ms = np.zeros((2, 2))
            for c in range(2):
                for d in range(2):
                    aw = 0.0
                    as_ = 0.0
                    for k in range(2):
                        aw += J1[16 + 2 * k + c, 1 + i] * Ep[e, 2 + k, d] + Ep[e, c, 2 + k] * J1[16 + 2 * k + d, 1 + i]
                        as_ -= J1[16 + 2 * c + k, 1 + i] * Ep[e, k, 2 + d] + Ep[e, 2 + c, k] * J1[16 + 2 * d + k, 1 + i]
                    mw[c, d] = aw
                    ms[c, d] = as_
            kg[0, e, 0, i] = 0.5 * (mw[0, 0] + mw[1, 1])
            kg[0, e, 1, i] = 0.5 * (mw[0, 0] - mw[1, 1])
            kg[0, e, 2, i] = 0.5 * (mw[0, 1] + mw[1, 0])
            kg[1, e, 0, i] = 0.5 * (ms[0, 0] + ms[1, 1])
            kg[1, e, 1, i] = 0.5 * (ms[0, 0] - ms[1, 1])
            kg[1, e, 2, i] = 0.5 * (ms[0, 1] + ms[1, 0])
        if trw != trw or trs != trs:
            return -3
    # gamma(qq) = 32 qq / (16 qq^2 + eps^4) per cluster: slots 80 (weak), 81 (strong); temporaries 82, 83
    for clus in range(2):
        qq = 71 if clus == 0 else 76
        o = 80 + clus
        _zero_rows(J1, 82, 84)
        _jm(J1, 82, qq, qq, 16.0)
        J1[82, 0] += eps4
        dv = J1[82, 0]
        _jf(J1, 83, 82, 1.0 / dv, -1.0 / (dv * dv), 2.0 / (dv * dv * dv), 10)
        _jm(J1, o, qq, 83, 32.0)
    for dsel in range(2):
        doff = 10 + 10 * dsel
        _zero_rows(J2, 0, J2.shape[0])
        # J2 slots: 0 Phi; 1 d0; 2 pz; 3 px; 4 qz; 5 qx; 6 qp; 7 gamma; 8 qp^2
        for clus in range(2):
            F0 = 38 if clus == 0 else 46
            Yt0 = 32 if clus == 0 else 35
            lo = 0 if clus == 0 else 2
            dc = dtr[dsel, clus]
            # the D view: values D0' with this cluster's trace part removed (no gradient: D is not an x variable)
            _zero_rows(J1, 119, 135)
            for a in range(4):
                for b in range(4):
                    J1[119 + 4 * a + b, 0] = Dp[dsel, a, b]
            J1[119 + 4 * lo + lo, 0] = dtl[dsel, clus, 0]
            J1[119 + 4 * (lo + 1) + lo + 1, 0] = -dtl[dsel, clus, 0]
            J1[119 + 4 * lo + lo + 1, 0] = dtl[dsel, clus, 1]
            J1[119 + 4 * (lo + 1) + lo, 0] = dtl[dsel, clus, 1]
            _project(J1, F0, 119, 84, Yt0, dc)
            # d0 = dc + (K00 + K11) / 2, pz = (K00 - K11) / 2, px = K01: 20-variable jets
            coef = ((0.5, 0.5, 0.0), (0.5, -0.5, 0.0), (0.0, 0.0, 1.0))
            for comp in range(3):
                o = 1 + comp
                _zero_rows(J2, o, o + 1)
                for m in range(3):
                    cf = coef[comp][m]
                    if cf == 0.0:
                        continue
                    J2[o, 0] += cf * J1[84 + m, 0]
                    for i in range(10):
                        J2[o, 1 + i] += cf * J1[84 + m, 1 + i]
                        for j in range(10):
                            J2[o, 21 + 20 * i + j] += cf * J1[84 + m, 11 + 10 * i + j]
                if comp == 0:
                    J2[o, 0] += dc
                for e in range(10):
                    J2[o, 11 + e] += kv[clus, e, comp]
                    for i in range(10):
                        J2[o, 21 + 20 * i + 10 + e] += kg[clus, e, comp, i]
                        J2[o, 21 + 20 * (10 + e) + i] += kg[clus, e, comp, i]
            b_ = 68 if clus == 0 else 73
            _embed(J1, b_ + 1, J2, 4)
            _embed(J1, b_ + 2, J2, 5)
            _embed(J1, 80 + clus, J2, 7)
            _zero_rows(J2, 6, 7)
            _zero_rows(J2, 8, 9)
            _jm2(J2, 6, 4, 2, 1.0)
            _jm2(J2, 6, 5, 3, 1.0)
            _jm2(J2, 8, 6, 6, 1.0)
            _jm2(J2, 0, 1, 1, 2.0)
            _jm2(J2, 0, 7, 8, 1.0)
        e3[1] += K * J2[0, 0]
        for i in range(20):
            ii = i if i < 10 else doff + (i - 10)
            g[ii] += K * J2[0, 1 + i]
            for j in range(20):
                jj = j if j < 10 else doff + (j - 10)
                h[ii, jj] += K * J2[0, 21 + 20 * i + j]
    return 0


def point_hessian(vin, cfg_or_prm, mode=0):
    """the local Hessian of one point (vin: x, d_rho x, D_phi x / rho): (h, g, e3)"""
    prm = cfg_or_prm if isinstance(cfg_or_prm, np.ndarray) else HX.dens_prm(cfg_or_prm)
    h = np.zeros((30, 30))
    g = np.zeros(30)
    e3 = np.zeros(3)
    J1 = np.zeros((NJ1, _L1))
    J2 = np.zeros((10, _L2))
    rc = _point_hessian(np.ascontiguousarray(vin[:10], float), np.ascontiguousarray(vin[10:20], float),
                        np.ascontiguousarray(vin[20:30], float), prm, int(mode), h, g, e3, J1, J2)
    if rc != 0:
        raise FloatingPointError(f"the local Hessian at a point failed (code {rc})")
    return h, g, e3


NJ1 = 136


@njit(cache=True)
def _elem_tilde(X, Zf, r, k0, k1, prm, Kc, mode, Ht, gx6, gw6):
    """the element matrices of (E1) in the local variables of each angle: Ht[k - k0, j] (40 x 40) over
    (Mt_k, Mt_k+1, d_phi Mt_k, d_phi Mt_k+1) at angle j (the derivative by (12) alone; (1/2)[J, .] enters through
    the inputs), summed over the six Gauss points with the weights W_q L_k rho_kq 2 pi / N_phi. Returns 0, or the
    failing code of a point."""
    N = X.shape[1]
    h = np.zeros((30, 30))
    g = np.zeros(30)
    e3 = np.zeros(3)
    J1 = np.zeros((136, _L1))
    J2 = np.zeros((10, _L2))
    xv = np.zeros(10)
    av = np.zeros(10)
    bv = np.zeros(10)
    rows = np.zeros((40, 3), np.int64)
    cfs = np.zeros((40, 3))
    nnz = np.zeros(40, np.int64)
    hT = np.zeros((30, 40))
    fac = 2.0 * np.pi / N
    for k in range(k0, k1):
        L = r[k + 1] - r[k]
        for q in range(6):
            t = gx6[q]
            rho = r[k] + t * L
            w = gw6[q] * L * rho * fac
            # the columns of T: (row, coefficient) pairs
            for c in range(10):
                for side in range(2):
                    col = 10 * side + c
                    ph = (1.0 - t) if side == 0 else t
                    nnz[col] = 0
                    rows[col, 0] = c
                    cfs[col, 0] = ph
                    rows[col, 1] = 10 + c
                    cfs[col, 1] = (-1.0 / L) if side == 0 else (1.0 / L)
                    nnz[col] = 2
                    for f in range(10):
                        if Kc[f, c] != 0.0:
                            rows[col, nnz[col]] = 20 + f
                            cfs[col, nnz[col]] = ph * Kc[f, c] / rho
                            nnz[col] += 1
                    colz = 20 + 10 * side + c
                    rows[colz, 0] = 20 + c
                    cfs[colz, 0] = ph / rho
                    nnz[colz] = 1
            for j in range(N):
                for e in range(10):
                    xv[e] = (1.0 - t) * X[k, j, e] + t * X[k + 1, j, e]
                    av[e] = (X[k + 1, j, e] - X[k, j, e]) / L
                    bv[e] = ((1.0 - t) * Zf[k, j, e] + t * Zf[k + 1, j, e]) / rho
                rc = _point_hessian(xv, av, bv, prm, mode, h, g, e3, J1, J2)
                if rc != 0:
                    return rc
                for col in range(40):
                    for i in range(30):
                        acc = 0.0
                        for z in range(nnz[col]):
                            acc += cfs[col, z] * h[i, rows[col, z]]
                        hT[i, col] = acc
                for c1 in range(40):
                    for c2 in range(40):
                        acc = 0.0
                        for z in range(nnz[c1]):
                            acc += cfs[c1, z] * hT[rows[c1, z], c2]
                        Ht[k - k0, j, c1, c2] += w * acc
    return 0


@njit(cache=True)
def _band_place(ab, kd, i0, j0, Bk, upper_only):
    """a dense block Bk at (i0, j0) into the upper band storage ab[kd + i - j, j] (i <= j only)"""
    nr, nc = Bk.shape
    for jj in range(nc):
        j = j0 + jj
        for ii in range(nr):
            i = i0 + ii
            if i > j:
                continue
            if j - i > kd:
                continue
            ab[kd + i - j, j] += Bk[ii, jj]


# ============================================================================= the ring assembly
def _red_left(PG_, Bs, axis):
    """R^T B on the left (Bs (10, N, M)): Householder on the periodic entries (free ring) or the axis map"""
    N = PG_.N
    if axis:
        return np.einsum("jec,ejm->cm", PG_.Phi, Bs)
    w = PG_.hw
    out = np.empty((PG_.nb, Bs.shape[2]))
    per = Bs[:6] - 2.0 * w[None, :, None] * np.einsum("j,ejm->em", w, Bs[:6])[:, None, :]
    out[:6 * (N - 1)] = per[:, :N - 1, :].reshape(6 * (N - 1), -1)
    out[6 * (N - 1):] = Bs[6:].reshape(4 * N, -1)
    return out


def _red_right(PG_, Bs, axis):
    """B R on the right (Bs (M, 10, N))"""
    N = PG_.N
    if axis:
        return np.einsum("mej,jec->mc", Bs, PG_.Phi)
    w = PG_.hw
    out = np.empty((Bs.shape[0], PG_.nb))
    per = Bs[:, :6] - 2.0 * np.einsum("mej,j->me", Bs[:, :6], w)[:, :, None] * w[None, None, :]
    out[:, :6 * (N - 1)] = per[:, :, :N - 1].reshape(-1, 6 * (N - 1))
    out[:, 6 * (N - 1):] = Bs[:, 6:].reshape(-1, 4 * N)
    return out


def _element_blocks(PG_, Ht):
    """the sample-space blocks of a chunk of elements from their per-angle matrices Ht (nel, N, 40, 40): for each side
    pair (k k), (k k+1), (k+1 k+1) an array (nel, 10, N, 10, N)"""
    Dst = PG_.Dst
    out = []
    for s1, s2 in ((0, 0), (0, 1), (1, 1)):
        M1, M2 = slice(10 * s1, 10 * s1 + 10), slice(10 * s2, 10 * s2 + 10)
        Z1, Z2 = slice(20 + 10 * s1, 30 + 10 * s1), slice(20 + 10 * s2, 30 + 10 * s2)
        HMM = Ht[:, :, M1, M2]
        HMZ = Ht[:, :, M1, Z2]
        HZM = Ht[:, :, Z1, M2]
        HZZ = Ht[:, :, Z1, Z2]
        nel, N = Ht.shape[0], Ht.shape[1]
        B = np.zeros((nel, 10, N, 10, N))
        idx = np.arange(N)
        B[:, :, idx, :, idx] = np.transpose(HMM, (1, 0, 2, 3))
        B += np.einsum("kjab,bjl->kajbl", HMZ, Dst)
        B += np.einsum("ali,klab->kaibl", Dst, HZM)
        T2 = HZZ[:, :, :, :, None] * np.transpose(Dst, (1, 0, 2))[None, :, None, :, :]   # (k, j, a, b, l)
        T2 = np.transpose(T2, (0, 2, 1, 3, 4)).reshape(nel, 10, N, 10 * N)                  # (k, a, j, (b l))
        for grp, Dm in ((slice(0, 6), PG_.Dp), (slice(6, 10), PG_.Da)):
            sub = T2[:, grp]                                                                  # (k, a', j, bl)
            res = np.matmul(Dm.T[None, None], sub)                                            # (k, a', i, bl)
            B[:, grp] += res.reshape(nel, -1, N, 10, N)
        out.append(B)
    return out


def assemble(PG_, X, sigma_g=0.0, out="band", mode=0, dst_periodic=False):
    """the exact Hessian of (E1) at the samples X in the unknowns x: out 'band' gives the upper band (kd + 1, n) of
    H + sigma_g G; out 'blocks' gives the ring blocks (D, C, G) of H for the read's _count (block 0 the axis padded
    with inert unknowns, H = 1, G = 0). mode 1 and dst_periodic: the controls' failing inputs."""
    N, nb, kd = PG_.N, PG_.nb, PG_.kd
    if dst_periodic:
        Dsave = (PG_.Da, PG_.Dst)
        PG_.Da = PG_.Dp
        PG_.Dst = np.stack([PG_.Dp] * 10)
    try:
        Zf = PG_.dphi(X) + np.einsum("ef,kjf->kje", PG_.Kc, X)
        prm = HX.dens_prm(PG_.cfg)
        ne = PG_.Nr - 1
        nfree = PG_.nfree
        if out == "band":
            ab = np.zeros((kd + 1, PG_.n))
        else:
            Db = np.zeros((nfree + 1, nb, nb))
            Cb = np.zeros((nfree, nb, nb))
            Gb = np.zeros((nfree + 1, nb))
            Gb[0, :10] = PG_.Gx[:10]
            Gb[1:] = PG_.Gx[10:].reshape(nfree, nb)
            for i in range(10, nb):
                Db[0, i, i] = 1.0
        pend = None
        ch = max(4, int(6000 // (N * N)))
        Xc = np.ascontiguousarray(X)
        Zc = np.ascontiguousarray(Zf)
        Kc = np.ascontiguousarray(PG_.Kc)
        for c0 in range(0, ne, ch):
            c1 = min(ne, c0 + ch)
            why = stop_reason()
            if why:
                raise LT.Cut(why)
            Ht = np.zeros((c1 - c0, N, 40, 40))
            rc = _elem_tilde(Xc, Zc, PG_.r, c0, c1, prm, Kc, int(mode), Ht, GX6, GW6)
            if rc != 0:
                raise FloatingPointError(f"the local Hessian failed at an element of the chunk {c0} (code {rc})")
            if not np.all(np.isfinite(Ht)):
                raise FloatingPointError("an element matrix that is not finite")
            Bkk, Bk1, B11 = _element_blocks(PG_, Ht)
            for i, k in enumerate(range(c0, c1)):
                Dk = Bkk[i] if pend is None else Bkk[i] + pend
                pend = B11[i]
                axis = (k == 0)
                Dred = _red_right(PG_, _red_left(PG_, Dk.reshape(10, N, 10 * N), axis).reshape(-1, 10, N), axis)
                o_k = 0 if axis else 10 + (k - 1) * nb
                if k + 1 <= ne - 1:
                    Cred = _red_right(PG_, _red_left(PG_, Bk1[i].reshape(10, N, 10 * N), axis).reshape(-1, 10, N),
                                      False)
                else:
                    Cred = None
                if out == "band":
                    _band_place(ab, kd, o_k, o_k, np.ascontiguousarray(Dred), True)
                    if Cred is not None:
                        _band_place(ab, kd, o_k, 10 + k * nb, np.ascontiguousarray(Cred), False)
                else:
                    if axis:
                        Db[0, :10, :10] = Dred
                        if Cred is not None:
                            Cb[0, :10, :] = Cred
                    else:
                        Db[k] = Dred
                        if Cred is not None:
                            Cb[k] = Cred
        if out == "band":
            ab[kd] += sigma_g * PG_.Gx
            if not np.all(np.isfinite(ab)):
                raise FloatingPointError("a banded Hessian that is not finite")
            return ab
        Db = 0.5 * (Db + np.transpose(Db, (0, 2, 1)))
        return dict(D=Db, C=Cb, G=Gb)
    finally:
        if dst_periodic:
            PG_.Da, PG_.Dst = Dsave


def band_matvec(ab, kd, v):
    """y = A v for the symmetric matrix in upper band storage"""
    n = len(v)
    y = ab[kd] * v
    for d in range(1, kd + 1):
        a = ab[kd - d, d:]
        y[:n - d] += a * v[d:]
        y[d:] += a * v[:n - d]
    return y


def count_rings(blk, sigma):
    """the read's _count over the ring blocks: the number of values of (H, G) below sigma, and the singular flag"""
    c, sing, ok = HX._count(blk["D"], blk["C"], blk["G"], float(sigma), 1)
    if not ok:
        raise FloatingPointError("a count met a value that is not finite")
    return int(c), bool(sing)


# ============================================================================= the stored line and the carry (section 2)
def bg_dir(grid):
    return M570 / "run_h" / "backgrounds" / f"H_{KEY}_g{grid}"


def load_line(grid):
    """the stored continued profile of key H-2 on a read's grid: read with allow_pickle False after its sha256 is
    checked against the end file's continuation.profile_sha256"""
    d = bg_dir(grid)
    end = read_json(d / "end.json")
    prof = d / "profile_continued.npz"
    sha = sha_file(prof)
    due = (end.get("continuation") or {}).get("profile_sha256")
    out = dict(dir=d.name, end=end, sha=sha, sha_due=due, ok=bool(sha == due), r=None, X10=None)
    if out["ok"]:
        z = load_npz(prof)
        out["r"], out["X10"] = np.asarray(z["r"], float), np.asarray(z["X"], float)
    return out


def line_samples(X10, nphi):
    return np.ascontiguousarray(np.broadcast_to(X10[:, None, :], (len(X10), nphi, 10)).copy())


def stored_value(end, which):
    """the stored value at 3/2 whose content is the vector's sector (pair-director or pair-time)"""
    for v in end["blocks"]["h3"]["values"]["below"]:
        c = (v.get("content") or {}).get("f_E") or {}
        if v.get("value") is not None and c.get(VEC[which]["group"], 0.0) > 0.5:
            return v
    return None


def sector_Z(Z, which):
    """(E2): the kick holds the vector's entries of its own pair only (a13, a23 or a01, a02)"""
    Zs = np.zeros_like(Z)
    cols = (0, 1) if which == "dir" else (2, 3)
    Zs[:, cols] = Z[:, cols]
    return Zs


def kick_field(pg, Z):
    """Re[Z e^{i nu phi}] on the four antiperiodic entries, as samples (Nr, N, 10)"""
    V = np.zeros((pg.Nr, pg.N, 10))
    V[:, :, 6:] = np.real(Z[:, None, :] * np.exp(1j * NU * pg.phi)[None, :, None])
    return V


def amp_of(Z, X10, s):
    """M5.73's amp_ladder rule a(s) = s b(rho*) / ||Z(rho*)||_inf (rho* the node of the vector's largest entry)"""
    a, lad = C73.amp_ladder(Z, X10)
    return float(s * lad["b"] / lad["z_inf"]), lad


def common_coeffs(seed):
    """(E3): one complex normal coefficient per entry and number, drawn in the stated order (entry, then number
    ascending; real part, then imaginary part)"""
    rng = np.random.default_rng(seed)
    out = []
    for e in range(10):
        ms = np.arange(-11, 12, dtype=float) if e < 6 else np.arange(-11.5, 12.0, 1.0)
        cs = np.array([rng.standard_normal() + 1j * rng.standard_normal() for _ in ms])
        out.append((ms, cs))
    return out


def common_field(pg, seed):
    """the continuum field of (E3) sampled at the grid's nodes (unscaled); zero at the axis and on the wall"""
    rr = pg.r
    prof = np.zeros(pg.Nr)
    pos = rr > 0
    prof[pos] = np.exp(-0.5 * (np.log(rr[pos]) - np.log(RHO_BAR)) ** 2)
    prof[-1] = 0.0
    F = np.zeros((pg.Nr, pg.N, 10))
    for e, (ms, cs) in enumerate(common_coeffs(seed)):
        ang = np.real(np.exp(1j * np.outer(pg.phi, ms)) @ cs)
        F[:, :, e] = prof[:, None] * ang[None, :]
    return F


def flip_signs(entries, nphi_pg):
    """the sign vector in x of the flip that reverses the given entries"""
    pg = nphi_pg
    sg = np.ones(pg.n)
    for e in entries:
        sg[e] = -1.0
    per = np.ones((pg.nfree, pg.nb))
    for e in entries:
        per[:, pg.off[e]:pg.off[e + 1]] = -1.0
    sg[10:] = per.ravel()
    return sg


FLIP_D = (5, 6, 7)       # the director flip diag(1, 1, 1, -1): m03, a13, a23
FLIP_T = (5, 8, 9)       # the time flip diag(-1, 1, 1, 1): m03, a01, a02


def turn_samples(X, k):
    """the rotation about the axis by k grid steps: a roll of the co-rotating samples, the antiperiodic entries
    reversed where they wrap"""
    Y = np.roll(X, k, axis=1)
    if k > 0:
        Y[:, :k, 6:] *= -1.0
    return Y


def shift_spectral(pg, X, alpha):
    """R_alpha: the spectral shift phi -> phi - alpha of the co-rotating samples (periodic entries by their integer
    numbers, the Nyquist content dropped; antiperiodic entries by their half-integer numbers)"""
    N = pg.N
    m = np.fft.fftfreq(N, 1.0 / N)
    Y = np.empty_like(X)
    Fp = np.fft.fft(X[..., :6], axis=1)
    mp = m.copy()
    mp[N // 2] = 0.0
    ph = np.exp(-1j * mp * alpha)
    ph[N // 2] = 0.0
    Y[..., :6] = np.real(np.fft.ifft(Fp * ph[None, :, None], axis=1))
    g = np.exp(-0.5j * pg.phi)[None, :, None] * X[..., 6:]
    Fa = np.fft.fft(g, axis=1)
    pa = np.exp(-1j * (m + 0.5) * alpha)
    Y[..., 6:] = np.real(np.exp(0.5j * pg.phi)[None, :, None] * np.fft.ifft(Fa * pa[None, :, None], axis=1))
    return Y


def word_pretest(R):
    """MET: two adjacent amplitudes with |R - 1| <= 1e-4 (M5.73's rule)"""
    R = [float(v) for v in R]
    for i in range(len(R) - 1):
        if abs(R[i] - 1.0) <= R_BAR and abs(R[i + 1] - 1.0) <= R_BAR:
            return "MET"
    return "NOT MET"


def carry(res, out_dir):
    """section 2 on one resolution: the line on the polar grid, the vectors recomputed by the read's code, L1 to L5,
    the pre-test (E4) with M5.73's lab_change beside it; the vectors saved for the runs"""
    grid, N = RES[res]
    out_dir = Path(out_dir)
    rec = dict(item=f"carry {res}", res=res, grid=grid, nphi=N, checks={}, vectors={})
    L = load_line(grid)
    rec.update(profile=L["dir"], profile_sha256=L["sha"], profile_sha256_due=L["sha_due"], hash_ok=L["ok"])
    if not L["ok"]:
        rec["word"] = "NOT CARRIED"
        rec["reason"] = "the stored profile's hash differs from its end file"
        rec["missed"] = ["the stored profile's hash"]
        return rec
    r, X10, end = L["r"], L["X10"], L["end"]
    rec["grid_r_equal"] = bool(np.array_equal(r, HX.grid_r(grid)))
    line = line_samples(X10, N)
    pg = PG(r, N, CFG, line)
    x_line = pg.pack(line)
    rec.update(n_unknowns=pg.n, bandwidth=pg.kd, rho09=end["rho_0.9"])
    E1 = pg.energy(line, need_grad=False)
    hsE = HX.local_hessians(X10, r, CFG, sel=HX.SEL_NONE, order=1)
    Eg = HX.energy_G(r, hsE["e"])[0]
    rec["E_line"] = E1
    rec["checks"]["L1"] = dict(E1=E1, IE_G=Eg, rel=abs(E1 - Eg) / abs(Eg), bar=L1_BAR,
                               E_continued_stored=end["continuation"]["E_continued"],
                               met=bool(abs(E1 - Eg) <= L1_BAR * abs(Eg)))
    hs = HX.local_hessians(X10, r, CFG)
    bm = HX.block_matrices(hs, r, ANTI, NU, True)
    Zs = {}
    for which in ("dir", "time"):
        v = stored_value(end, which)
        vr = dict(stored_k=v["k"], mu=float(v["value"]), content_stored=v["content"])
        z = HX.inverse_vector(bm, v["value"], seed=SEED_V)
        cont = HX.vector_content(bm, z, end["rho_0.9"])
        ok, why = C73.content_matches(v["content"], cont)
        vr["content_recomputed"] = cont
        vr["L3"] = dict(met=bool(ok), reason=why, bar=L3_BAR)
        Z = np.zeros((pg.Nr, 4), complex)
        Z[:z.shape[0]] = z
        vr["other_pair_weight"] = float(cont["f_E"].get(VEC["time" if which == "dir" else "dir"]["group"], 0.0))
        Zk = sector_Z(Z, which)
        Zs[which] = Zk
        a2, lad = amp_of(Zk, X10, S_REC)
        vr["ladder"] = lad
        vr["a"] = {"1e-2": a2, "1e-1": amp_of(Zk, X10, S_BIG)[0]}
        vr["a_pre"] = [amp_of(Zk, X10, s)[0] for s in S_PRE]
        rec["vectors"][which] = vr
    save_npz(out_dir / f"vectors_{res}.npz", Z_dir=Zs["dir"], Z_time=Zs["time"], r=r)
    # the assembled Hessian at the line: L4, then L2 (shift 10 G)
    E, gX = pg.energy(line)
    g = pg.adj(gX)
    ab = assemble(pg, line, sigma_g=0.0)
    for which in ("dir", "time"):
        V = kick_field(pg, Zs[which])
        xv = pg.pack(line + V) - x_line
        q = float(xv @ band_matvec(ab, pg.kd, xv) / (xv @ (pg.Gx * xv)))
        mu = rec["vectors"][which]["mu"]
        rec["vectors"][which]["L4"] = dict(quotient=q, mu=mu, rel=abs(q / mu - 1.0), bar=L4_BAR,
                                           met=bool(abs(q / mu - 1.0) <= L4_BAR))
    ab[pg.kd] += PRECOND_SHIFT * pg.Gx
    c = HX._chol(ab)
    del ab
    if c is None:
        rec["checks"]["L2"] = dict(met=False, reason="the factorization of H + 10 G failed")
    else:
        d = HX._cho_solve(c, g)
        dec = 0.5 * float(g @ d)
        rec["checks"]["L2"] = dict(half_decrement=dec, over_E=dec / abs(E), bar=L2_BAR,
                                   met=bool(0.0 <= dec <= L2_BAR * abs(E)))
    del c
    blk = assemble(pg, line, out="blocks")
    cnt, sing = count_rings(blk, -1e-5)
    del blk
    l5e = (L5_EXPECT.get(res) if isinstance(L5_EXPECT, dict) else L5_EXPECT) if N == 24 else None
    rec["checks"]["L5"] = dict(count=cnt, singular=sing, expected=l5e,
                               met=bool((not sing) and (cnt == l5e if N == 24 else True)),
                               note=None if N == 24 else "printed (the numbers above 23/2 were not read)")
    # the pre-test (E4) on (E1) and by M5.73's lab_change
    prm73 = C73.prm_of(CFG)
    for which in ("dir", "time"):
        vr = rec["vectors"][which]
        mu = vr["mu"]
        V = kick_field(pg, Zs[which])
        pre = []
        for s, a in zip(S_PRE, vr["a_pre"]):
            dp = pg.energy(line + a * V, need_grad=False, X_ref=line)
            dm = pg.energy(line - a * V, need_grad=False, X_ref=line)
            pre.append(dict(s=s, a=a, dE_plus=dp, dE_minus=dm, odd=dp - dm, R=(dp + dm) / (mu * a * a)))
        vr["pretest"] = dict(rows=pre, word=word_pretest([p_["R"] for p_ in pre]))
        amps = np.array(vr["a_pre"])
        g2 = C73.gnorm2(r, ANTI, Zs[which])
        dE = C73.lab_change(r, X10, prm73, NU, ANTI, Zs[which], np.concatenate([amps, -amps]))
        Rl = (dE[:3] + dE[3:]) / (mu * g2 * amps ** 2)
        vr["pretest_lab"] = dict(R=Rl, g2=g2, word=word_pretest(Rl))
    # the common perturbations' norms on this grid (their scale is fixed on A24)
    rec["n_norm"] = {str(sd): float(np.sqrt(pg.gnorm2(common_field(pg, sd)))) for sd in (SEED_N, SEED_N2)}
    checks_ok = all(rec["checks"][k]["met"] for k in ("L1", "L2", "L5"))
    for which in ("dir", "time"):
        vr = rec["vectors"][which]
        vr["carried"] = bool(checks_ok and vr["L3"]["met"] and vr["L4"]["met"])
        vr["word"] = (None if vr["carried"] else ("NOT REPRODUCED" if not vr["L3"]["met"] else "NOT CARRIED"))
    rec["word"] = None if checks_ok else "NOT CARRIED"
    rec["missed"] = [k for k in ("L1", "L2", "L5") if not rec["checks"][k]["met"]]
    for which in ("dir", "time"):
        vr = rec["vectors"][which]
        vr["missed"] = rec["missed"] + [k for k in ("L3", "L4") if not vr[k]["met"]]
    return rec


def not_run_reason(spec, carries):
    """section 2: a resolution with a missed check runs no relaxation (nor along a vector not reproduced); the reason
    named, or None"""
    car = carries.get(spec["res"])
    if car is None:
        return "no carry record"
    miss = list(car.get("missed") or [])
    if spec.get("vec") is not None:
        vr = (car.get("vectors") or {}).get(spec["vec"])
        if vr is None:
            miss.append("the vector not recomputed")
        else:
            miss += [m_ for m_ in (vr.get("missed") or []) if m_ not in miss]
    return ", ".join(miss) if miss else None


# ============================================================================= path I: the read's driver in saved segments
class Evals:
    """the callbacks of the driver on (E1): ev(x) -> E; evh(x) -> (E, g, upper band of H + sigma_b G); every call
    logged (energy, the hash of x, and of its flipped image when flip is given)"""

    def __init__(self, pg, flip=None, sub=None, sigma=SIG_B, extra=None):
        self.pg = pg
        self.flip = flip
        self.sub = sub
        self.sigma = sigma
        self.extra = extra
        self.log = []
        self.last_x = None
        self.last_E = None
        self.n_ev = 0
        self.n_evh = 0

    def _X(self, x):
        return self.sub.X(x) if self.sub is not None else self.pg.unpack(x)

    def _note(self, kind, x, E):
        d = dict(kind=kind, E=E, h=sha_arr(x))
        if self.flip is not None:
            d["hf"] = sha_arr(x * self.flip)
        self.log.append(d)

    def ev(self, x):
        E = self.pg.energy(self._X(x), need_grad=False)
        if self.extra is not None:
            E += self.extra(x)[0]
        if not np.isfinite(E):
            raise FloatingPointError("an energy that is not finite (a code fault, before the driver sees it)")
        self.n_ev += 1
        self._note("ev", x, E)
        return E

    def evh(self, x):
        X = self._X(x)
        E, gX = self.pg.energy(X)
        if self.sub is not None:
            g = self.sub.adj(gX)
            ab = self.sub.band(assemble(self.pg, X, out="blocks"), self.sigma)
        else:
            g = self.pg.adj(gX)
            ab = assemble(self.pg, X, sigma_g=self.sigma)
        if self.extra is not None:
            e1, g1 = self.extra(x)
            E += e1
            g = g + g1
        if not (np.isfinite(E) and np.all(np.isfinite(g)) and np.all(np.isfinite(ab))):
            raise FloatingPointError("an energy, gradient or Hessian that is not finite (a code fault, before the "
                                     "driver sees it)")
        self.n_evh += 1
        self.last_x = np.array(x, copy=True)
        self.last_E = E
        self._note("evh", x, E)
        return E, g, ab


def path_one(pg, x0, sdir, caps=None, flip=None, sub=None, extra=None, tag="I", evals=None):
    """the read's continuation (unchanged) called in segments of at most 10 damped or exact steps: each segment starts
    from the saved state (x, lambda, the counters) with the same arithmetic as one call; the state is saved after
    every segment and the stop state at any stop. Returns the record (endpoint, NOT CONVERGED, or CUT)."""
    cp = dict(CAPS)
    if caps:
        cp.update(caps)
    sdir = Path(sdir)
    sfile = sdir / f"state_{tag}.npz"
    if sfile.exists():
        x, st = load_state(sfile)
        if st.get("identity") != IDENTITY:
            raise RuntimeError("a saved state of another frozen identity: not resumed (a new read starts from the "
                               "start)")
        st["resumes"] = st.get("resumes", 0) + 1
    else:
        x = np.array(x0, float, copy=True)
        st = dict(lam=cp["lam0"], damped=0, exact=0, history=[], segments=0, resumes=0, log=[], phase="damped",
                  identity=IDENTITY)
    ev = evals if evals is not None else Evals(pg, flip=flip, sub=sub, extra=extra)
    empty = np.array([], dtype=np.int64)
    out = dict(caps=cp)
    if st.get("outcome"):
        # the descent had ended before the stop: its outcome is read back, the driver is not called again
        out.update(st["outcome"], x=x)
    while not st.get("outcome"):
        seg_caps = dict(damp=max(0, min(SEG, cp["damp"] - st["damped"])), exact=max(0, min(SEG, cp["exact"] - st["exact"])),
                        raises=cp["raises"], halve=cp["halve"], lam0=st["lam"], dec=cp["dec"])
        ev.log = []
        try:
            x_new, rec = HX.continuation(x, ev.ev, ev.evh, empty, empty, 1.0, check=check_cb, caps=seg_caps)
        except LT.Cut as c:
            st["log"] += ev.log
            if ev.last_x is not None:
                save_npz(sdir / f"stop_{tag}.npz", x=ev.last_x)
            out.update(word="CUT", reason=str(c.why), x=ev.last_x if ev.last_x is not None else x,
                       E_stop=ev.last_E)
            break
        st["log"] += ev.log
        st["segments"] += 1
        st["damped"] += rec["damped_steps"]
        st["exact"] += rec["exact_steps"]
        for hh in rec["history"]:
            st["history"].append(hh)
        dam = [hh for hh in rec["history"] if hh["phase"] == "damped"]
        if dam:
            st["lam"] = dam[-1]["lam"] / 10.0
        if rec["exact_steps"] > 0 or rec.get("end_test"):
            st["phase"] = "exact"
        x = np.asarray(x_new, float)
        st["last"] = rec.get("last")
        save_state(sfile, x, st)
        if rec["word"] is None:
            out.update(word=None, reason=None, x=x, end_test=rec.get("end_test"))
            st["outcome"] = dict(word=None, reason=None, end_test=rec.get("end_test"))
            save_state(sfile, x, st)
            break
        why = rec["reason"] or ""
        if "the damped phase spent its" in why and st["damped"] < cp["damp"]:
            continue
        if "the exact phase did not end (its" in why and st["exact"] < cp["exact"]:
            continue
        if "the damped phase spent its" in why:
            why = f"no positive definite Hessian reached (the damped phase spent its {cp['damp']} steps)"
        elif "the exact phase did not end (its" in why:
            why = f"the exact phase did not end (its {cp['exact']} steps spent)"
        out.update(word="NOT CONVERGED", reason=why, x=x)
        st["outcome"] = dict(word="NOT CONVERGED", reason=why)
        save_state(sfile, x, st)
        break
    out["state"] = dict(damped=st["damped"], exact=st["exact"], segments=st["segments"], resumes=st["resumes"],
                        lam=st["lam"])
    out["history"] = st["history"]
    out["log"] = st["log"]
    return out


def energy_trail(res_rec, E_start, E_line, roundoff=None):
    """the energy at every step and the rises (section 14, item 1): an exact step that raised the energy, or an end
    above its start, by more than ENERGY_ROSE_BOUND |E_line| is the flag ENERGY ROSE; every rise is recorded with its
    step and size (to full precision), the measured round-off of the energy's evaluation beside it, and read against
    the rule as first written (no bound)"""
    steps = [h_ for h_ in res_rec["log"] if h_["kind"] == "evh"]
    E = [h_["E"] for h_ in steps]
    hist = res_rec["history"]
    ex = [h_ for h_ in hist if h_["phase"] == "exact"]
    seq = [h_["E"] for h_ in hist] + ([E[-1]] if E else [])
    bound = ENERGY_ROSE_BOUND * abs(E_line)
    rises = []
    for i, h_ in enumerate(hist):
        if h_["phase"] == "exact" and i + 1 < len(seq) and seq[i + 1] > h_["E"]:
            rises.append(dict(step=i + 1, rise=repr(seq[i + 1] - h_["E"]), rise_over_E_line=(seq[i + 1] - h_["E"])
                              / abs(E_line)))
    E_end = seq[-1] if seq else None
    if E_end is not None and E_end > E_start:
        rises.append(dict(step="end", rise=repr(E_end - E_start), rise_over_E_line=(E_end - E_start) / abs(E_line)))
    for r_ in rises:
        r_["flag"] = bool(float(r_["rise"]) > bound)
        r_["flag_as_first_written"] = True
        r_["roundoff_relative"] = roundoff
    return dict(E_steps=seq, n_exact=len(ex), energy_rose=[r_ for r_ in rises if r_["flag"]], rises=rises,
                rose_as_first_written=bool(rises), bound=bound)


def save_state(f, x, st):
    """the state and its counters as one file, atomically"""
    save_npz(f, x=np.asarray(x, float), state_json=np.array(json.dumps(jsonable(st))))


def load_state(f):
    z = load_npz(f)
    return z["x"], json.loads(str(z["state_json"]))


# ============================================================================= C-7: the line's own sector, angle-independent
class SectorSub:
    """the subspace fixed by the director flip, the time flip and the angle: (s, u, e0, e3) per node, independent of
    the angle (the axis: s, e0, e3), the wall held; maps to the polar samples; its Hessian is the full assembly
    restricted (counted on the full grid)"""
    ENT = (0, 1, 3, 4)

    def __init__(self, pg, line):
        self.pg = pg
        self.line = line
        Nr = pg.Nr
        free = np.zeros((Nr, 4), bool)
        free[:Nr - 1] = True
        free[0, 1] = False
        self.idx = np.argwhere(free)
        self.n = len(self.idx)
        # the local x-vectors of a unit change of one entry at every angle of one ring
        one = np.ones(pg.N)
        self.loc_ring = {}
        for a, e in enumerate(self.ENT):
            v = np.zeros(pg.nb)
            v[pg.off[e]:pg.off[e + 1]] = pg.T.T @ one
            self.loc_ring[a] = v
        self.loc_axis = {}
        for a, e in enumerate(self.ENT):
            v = np.zeros(10)
            v[e] = 1.0
            self.loc_axis[a] = v
        self.Gs = np.empty(self.n)
        for i, (k, a) in enumerate(self.idx):
            if k == 0:
                self.Gs[i] = float(self.loc_axis[a] @ (pg.Gx[:10] * self.loc_axis[a]))
            else:
                o = 10 + (k - 1) * pg.nb
                self.Gs[i] = float(self.loc_ring[a] @ (pg.Gx[o:o + pg.nb] * self.loc_ring[a]))

    def X(self, y):
        X = self.line.copy()
        X[self.idx[:, 0], :, np.array(self.ENT)[self.idx[:, 1]]] = y[:, None]
        return X

    def pack(self, X):
        return X[self.idx[:, 0], 0, np.array(self.ENT)[self.idx[:, 1]]].copy()

    def adj(self, gX):
        return np.sum(gX[self.idx[:, 0], :, np.array(self.ENT)[self.idx[:, 1]]], axis=1)

    def band(self, blk, sigma):
        """the upper band (bandwidth 7) of P^T H P + sigma G_sub from the ring blocks"""
        pg = self.pg
        rows = {}
        for i, (k, a) in enumerate(self.idx):
            rows.setdefault(int(k), []).append((i, int(a)))
        Hs = np.zeros((self.n, self.n))

        def Pmat(k):
            cols = rows[k]
            if k == 0:
                return np.array([self.loc_axis[a] for (_, a) in cols]).T, [i for (i, _) in cols], 10
            return np.array([self.loc_ring[a] for (_, a) in cols]).T, [i for (i, _) in cols], pg.nb
        for k in rows:
            Pk, ik, w = Pmat(k)
            Hs[np.ix_(ik, ik)] += Pk.T @ blk["D"][k][:w, :w] @ Pk
            if (k + 1) in rows:
                Pk2, ik2, w2 = Pmat(k + 1)
                Cs = Pk.T @ blk["C"][k][:w, :w2] @ Pk2
                Hs[np.ix_(ik, ik2)] += Cs
                Hs[np.ix_(ik2, ik)] += Cs.T
        Hs[np.diag_indices(self.n)] += sigma * self.Gs
        kd = 7
        ab = np.zeros((kd + 1, self.n))
        for d in range(kd + 1):
            ab[kd - d, d:] = np.diagonal(Hs, d)
        return ab


# ============================================================================= path II: L-BFGS-B in the preconditioned variables
def path_two(pg, x_line, x0, sdir, cap=None, shift=None):
    """L-BFGS-B (memory 50, scipy's; ftol = gtol = 0; the objective over the start's |E|, as the energy rows used it)
    in y = L^T (x - x_line), L L^T = H_line + 10 G factorized once; cap 15000 evaluations; then path I's driver from
    its last point with at most 30 damped and 30 exact steps. Its iterate is saved every 10 iterations; a resume runs
    the L-BFGS-B part again from its start (the same arithmetic: its memory is not saved)."""
    from scipy.optimize import minimize
    from scipy.linalg.lapack import dtbtrs
    import warnings
    cap = LBFGS_CAP if cap is None else cap
    shift = PRECOND_SHIFT if shift is None else shift
    sdir = Path(sdir)
    done = sdir / "lbfgs_done.npz"
    info = {}
    if done.exists():
        info = read_json(sdir / "lbfgs_done.json")
        if info.get("identity") != IDENTITY:
            raise RuntimeError("path II: a saved L-BFGS-B end of another frozen identity: not resumed")
        z = load_npz(done)
        x_end = z["x"]
    else:
        Xl = pg.unpack(x_line)
        ab = assemble(pg, Xl, sigma_g=shift)
        U = HX._chol(ab)
        del ab
        if U is None:
            raise FloatingPointError("the preconditioner H_line + 10 G is not positive definite")
        U = np.asfortranarray(U)
        E0 = abs(pg.energy_x(x0))
        cnt = dict(nf=0, it=0, solves=0)

        def xof(y):
            xx, inf = dtbtrs(U, y[:, None], uplo="U", trans="N")
            cnt["solves"] += 1
            if inf != 0:
                raise FloatingPointError("a triangular solve failed")
            return x_line + xx[:, 0]

        def fun(y):
            why = stop_reason()
            if why:
                raise LT.Cut(why)
            cnt["nf"] += 1
            E, g = pg.grad_x(xof(y))
            if not (np.isfinite(E) and np.all(np.isfinite(g))):
                raise FloatingPointError("an energy or gradient that is not finite in path II")
            gy, inf = dtbtrs(U, g[:, None], uplo="U", trans="T")
            if inf != 0 or not np.all(np.isfinite(gy)):
                raise FloatingPointError("a value that is not finite in path II")
            return E / E0, gy[:, 0] / E0

        def cb(intermediate_result):
            cnt["it"] += 1
            if cnt["it"] % SEG == 0:
                save_npz(sdir / "lbfgs_iterate.npz", y=np.asarray(intermediate_result.x, float))
                write_json(sdir / "lbfgs_iterate.json", dict(it=cnt["it"], nf=cnt["nf"]))
        yy = x0 - x_line
        y0 = np.zeros_like(yy)
        # y0 = U (x0 - x_line): the upper band times a vector
        kd = U.shape[0] - 1
        n = len(yy)
        y0 += U[kd] * yy
        for d in range(1, kd + 1):
            y0[:n - d] += U[kd - d, d:] * yy[d:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(fun, y0, jac=True, method="L-BFGS-B", callback=cb,
                           options=dict(maxcor=50, maxiter=cap, maxfun=cap, ftol=0.0, gtol=0.0))
        x_end = xof(np.asarray(res.x, float))
        info = dict(message=str(res.message), nit=int(res.nit), nfev=int(res.nfev), evaluations=cnt["nf"],
                    solves=cnt["solves"], E_over_start=float(res.fun))
        save_npz(done, x=x_end)
        write_json(sdir / "lbfgs_done.json", info)
        del U
    out = path_one(pg, x_end, sdir, caps=dict(damp=II_DAMP, exact=II_EXACT), tag="II")
    out["lbfgs"] = info
    return out


# ============================================================================= the runs (section 8)
def run_specs():
    """the 19 runs of section 8, longest first within the pool's order (A48, B24, A24, path II, C-7), and C-7's
    failing input (the same start as C-7's first run, the end test over all ten entries)"""
    sp = []
    for res in ("A48", "B24", "A24"):
        for vec in ("dir", "time"):
            sp.append(dict(id=f"I_{res}_{vec}+_s2", path="I", res=res, vec=vec, sign=1, s=S_REC, seed=SEED_N,
                           kind="record"))
        sp.append(dict(id=f"I_{res}_dir-_s2", path="I", res=res, vec="dir", sign=-1, s=S_REC, seed=SEED_N,
                       kind="second_sign"))
    for sg in (1, -1):
        sp.append(dict(id=f"I_A24_dir{'+' if sg > 0 else '-'}_s2_n0", path="I", res="A24", vec="dir", sign=sg, s=S_REC,
                       seed=None, kind="code_control"))
    for vec in ("dir", "time"):
        sp.append(dict(id=f"I_A24_{vec}+_s2_n7475", path="I", res="A24", vec=vec, sign=1, s=S_REC, seed=SEED_N2,
                       kind="second_seed"))
    for vec in ("dir", "time"):
        sp.append(dict(id=f"I_A24_{vec}+_s1", path="I", res="A24", vec=vec, sign=1, s=S_BIG, seed=SEED_N,
                       kind="big_amp"))
    for vec in ("dir", "time"):
        sp.append(dict(id=f"II_A24_{vec}+_s2", path="II", res="A24", vec=vec, sign=1, s=S_REC, seed=SEED_N,
                       kind="path2"))
    sp.append(dict(id="C7_A24_s2", path="C7", res="A24", vec=None, sign=1, s=S_REC, seed=None, kind="c7"))
    sp.append(dict(id="C7_A24_s0", path="C7", res="A24", vec=None, sign=1, s=1.0, seed=None, kind="c7"))
    sp.append(dict(id="C7F_A24_s2", path="C7F", res="A24", vec=None, sign=1, s=S_REC, seed=None, kind="c7f"))
    return sp


def spec_of(rid):
    for s_ in run_specs():
        if s_["id"] == rid:
            return s_
    raise KeyError(rid)


def setup_res(res, kdir):
    """the line, the grid and the carried vectors of one resolution (from its carry record)"""
    grid, N = RES[res]
    L = load_line(grid)
    if not L["ok"]:
        raise RuntimeError("the stored profile's hash differs from its end file")
    line = line_samples(L["X10"], N)
    pg = PG(L["r"], N, CFG, line)
    vz = load_npz(Path(kdir) / "carry" / f"vectors_{res}.npz")
    return L, line, pg, dict(dir=vz["Z_dir"], time=vz["Z_time"])


def start_field(spec, kdir):
    """(E3): the start X_+-(s) = X_line +- a(s) Re[Z e^{i nu phi}] + n, n scaled on A24; and its pieces"""
    kdir = Path(kdir)
    L, line, pg, Zs = setup_res(spec["res"], kdir)
    car = read_json(kdir / "items" / f"carry_{spec['res']}.json")
    car24 = read_json(kdir / "items" / "carry_A24.json")
    key = "1e-2" if spec["s"] == S_REC else "1e-1"
    a = car["vectors"][spec["vec"]]["a"][key]
    V = kick_field(pg, Zs[spec["vec"]])
    if spec["seed"] is None:
        n = np.zeros_like(line)
        scale = 0.0
    else:
        a24 = car24["vectors"][spec["vec"]]["a"][key]
        scale = N_REL * a24 / car24["n_norm"][str(spec["seed"])]
        n = scale * common_field(pg, spec["seed"])
    X0 = line + spec["sign"] * a * V + n
    return dict(L=L, line=line, pg=pg, V=V, n=n, a=a, X0=X0, scale=scale, carry=car)


def endpoint_prints(pg, X, line, acc=None):
    """section 4's prints at an endpoint (or a stop): the counts at three shifts over the ring blocks, the quotient
    of the rotation generator, the gradient's largest entry over the largest term-wise contribution. Filled into acc
    piece by piece; a stop between pieces raises Cut and leaves acc with what was done."""
    acc = {} if acc is None else acc

    def chk():
        why = stop_reason()
        if why:
            raise LT.Cut(why)
    blk = assemble(pg, X, out="blocks")
    acc["counts"] = {}
    for s_ in SHIFTS:
        chk()
        c, sg = count_rings(blk, s_)
        acc["counts"][str(s_)] = dict(count=c, singular=sg)
    chk()
    t = pg.dphi(X)
    t[0] = pg.Phi @ (np.einsum("jec,je,e->c", pg.Phi, t[0], FRO) / (pg.N * FRO))
    tx = pg.pack(line + t) - pg.pack(line)
    tb = np.zeros((pg.nfree + 1, pg.nb))
    tb[0, :10] = tx[:10]
    tb[1:] = tx[10:].reshape(pg.nfree, pg.nb)
    num = float(np.einsum("ki,kij,kj->", tb, blk["D"], tb) + 2.0 * np.einsum("ki,kij,kj->", tb[:-1], blk["C"], tb[1:]))
    den = float(tx @ (pg.Gx * tx))
    del blk
    acc.update(rotation_quotient=(num / den) if den > 0 else None, rotation_norm2=den)
    chk()
    E, gX, gts = pg.energy(X, terms=True)
    g = pg.adj(gX)
    scale = max(float(np.max(np.abs(pg.adj(gt_)))) for gt_ in gts)
    acc.update(grad_max=float(np.max(np.abs(g))), grad_scale=scale,
               grad_ratio=float(np.max(np.abs(g)) / scale) if scale > 0 else None, E=E)
    return acc


PRINT_KEYS = ("counts", "rotation_quotient", "grad_ratio")


def roundoff_of(kdir, res):
    """the measured round-off of the energy's evaluation on this resolution (the timing unit's file), or None"""
    f = timing_file(kdir)
    if not f.exists():
        return None
    tm = read_json(f)
    return (tm.get(res) or {}).get("energy_roundoff") or (tm.get("A24") or {}).get("energy_roundoff")


def run_item(rid, out, kdir):
    """one run of the pool. It ALWAYS ends by writing out/result.json (atomic), except that it refuses (and writes
    nothing) where a result of a code fault, or of another frozen identity, is already there."""
    out = Path(out)
    kdir = Path(kdir)
    out.mkdir(parents=True, exist_ok=True)
    old = out / "result.json"
    if old.exists():
        o = read_json(old)
        if o.get("code_fault"):
            raise SystemExit(f"{rid}: a faulted item is never resumed")
        if o.get("identity") != IDENTITY:
            raise SystemExit(f"{rid}: a record of another frozen identity is there")
        if o.get("final"):
            return o
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    cap_f = kdir / "cap_epoch.txt"
    Flags.cap_epoch = float(cap_f.read_text().strip()) if cap_f.exists() else None
    spec = spec_of(rid)
    rec = dict(item=rid, spec=spec, code_fault=False, started_epoch=time.time(), final=False)
    ended = False
    acc = {}
    try:
        cut = read_json(cut_file(kdir)) if cut_file(kdir).exists() else {}
        caps = dict(CAPS)
        if test_switch("M574_TEST_FAULT") == rid:
            raise RuntimeError("a planted code fault (the end-to-end test)")
        if spec["path"] == "I" and spec["res"] in (cut.get("damp100") or []):
            caps["damp"] = 100
        if spec["path"] in ("C7", "C7F"):
            rec.update(c7_run(spec, out, kdir, caps, full=(spec["path"] == "C7F")))
        else:
            sf = start_field(spec, kdir)
            pg, line, X0 = sf["pg"], sf["line"], sf["X0"]
            E_line = pg.energy(line, need_grad=False)
            dE0 = pg.energy(X0, need_grad=False, X_ref=line)
            rec.update(a=sf["a"], n_scale=sf["scale"], E_line=E_line, dE_start=dE0,
                       n_norm=float(np.sqrt(pg.gnorm2(sf["n"]))))
            if not dE0 < 0.0:
                rec.update(word="NOT A DESCENT START", final=True)
                return rec
            x0 = pg.pack(X0)
            flip = flip_signs(FLIP_D, pg) if spec["kind"] == "code_control" else None
            if spec["path"] == "I":
                res = path_one(pg, x0, out, caps=caps, flip=flip)
            else:
                res = path_two(pg, pg.pack(line), x0, out)
                rec["lbfgs"] = res.get("lbfgs")
            hist = res["history"]
            tr = energy_trail(res, hist[0]["E"] if hist else pg.energy(pg.unpack(x0), need_grad=False), E_line,
                              roundoff_of(kdir, spec["res"]))
            rec.update(word=res["word"], reason=res["reason"], state=res["state"], energy=tr,
                       calls=dict(ev=sum(1 for h_ in res["log"] if h_["kind"] == "ev"),
                                  evh=sum(1 for h_ in res["log"] if h_["kind"] == "evh")))
            if flip is not None:
                rec["hashes"] = [(h_["kind"], h_["h"], h_.get("hf")) for h_ in res["log"]]
            xe = res["x"]
            Xe = pg.unpack(xe)
            E_end = pg.energy(Xe, need_grad=False)
            rec.update(E_end=E_end, dE_end_vs_line=pg.energy(Xe, need_grad=False, X_ref=line))
            save_npz(out / "end.npz", X=Xe, X0=X0)
            rec["end_sha256"] = sha_file(out / "end.npz")
            ended = res["word"] is None
            if res["word"] != "CUT":
                rec["prints"] = endpoint_prints(pg, Xe, line, acc)
        rec["final"] = True
    except LT.Cut as c:
        # a stop by a signal is resumed from the saved state (not final); the wall cap is final
        rec.update(word="CUT", reason=str(c.why), final=bool(c.why != "stopped by a signal"))
        if ended:
            rec.update(end_test_passed=True, prints=acc, prints_missing=[k_ for k_ in PRINT_KEYS if k_ not in acc],
                       note="the end test had been passed; the endpoint state and energy are on disk")
    except BaseException as e:  # noqa: BLE001  (a code fault: recorded, never decided here)
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        write_json(out / "result.json", rec)
    return rec


def c7_run(spec, out, kdir, caps, full=False):
    """C-7: on A24, the line displaced along a smooth bump of the trace s in its own sector (angle-independent; the
    entries s, u, e0, e3), path I with its end test on that subspace; RETURNS TO THE LINE and DOES NOT FALL read
    there. full: C-7's failing input, the same start with the end test over all ten entries (the line must not
    pass it)."""
    L, line, pg, Zs = setup_res("A24", kdir)
    sub = SectorSub(pg, line)
    rr = pg.r
    bump = np.zeros(pg.Nr)
    pos = rr > 0
    bump[pos] = np.exp(-0.5 * (np.log(rr[pos]) - np.log(RHO_BAR)) ** 2)
    bump[-1] = 0.0
    Vb = np.zeros_like(line)
    Vb[:, :, 0] = bump[:, None]
    nrm = np.sqrt(pg.gnorm2(Vb))
    Vb /= nrm
    ks = int(np.argmax(np.abs(Vb[:, 0, 0])))
    a = float(spec["s"] * L["X10"][ks, 1] / abs(Vb[ks, 0, 0]))
    X0 = line + a * Vb
    E_line = pg.energy(line, need_grad=False)
    if full:
        res = path_one(pg, pg.pack(X0), out, caps=caps, tag="C7F")
        Xe = pg.unpack(res["x"])
    else:
        res = path_one(pg, sub.pack(X0), out, caps=caps, sub=sub, tag="C7")
        Xe = sub.X(res["x"])
    dist = float(np.sqrt(pg.gnorm2(Xe - line)))
    E_end = pg.energy(Xe, need_grad=False)
    ret = bool(res["word"] is None and dist <= 1e-3 * a and abs(E_end - E_line) <= 1e-8 * abs(E_line))
    phases = dict(damped=res["state"]["damped"], exact=res["state"]["exact"])
    return dict(a=a, bump_node=ks, word=res["word"], reason=res["reason"], dist_G=dist, dist_over_a=dist / a,
                E_line=E_line, E_end=E_end, dE=E_end - E_line, phases=phases, full_space=full,
                returns=ret, c7_word=("RETURNS TO THE LINE" if ret else "NO RETURN"),
                does_not_fall=ret, n_sector=sub.n)


# ============================================================================= the readers (section 5)
def node_eigs(pg, X):
    """ordered eigenvalues and the weak pair's eigenprojector at every node sample"""
    M = pg.base + np.einsum("kje,eab->kjab", X, EMAT)
    lam, V = np.linalg.eigh(M)
    Pw = np.einsum("...ia,...ja->...ij", V[..., :2], V[..., :2])
    return lam, Pw


def fourier_weights(pg, D):
    """the G-weighted square of D per co-rotating number: periodic entries by integer numbers, antiperiodic entries
    by half-integer numbers (Parseval per node and entry). Returns (numbers_p, wp, numbers_a, wa, total)."""
    N = pg.N
    gk = (2.0 * np.pi / N) * pg.ga
    Fp = np.fft.fft(D[..., :6], axis=1)
    g = np.exp(-0.5j * pg.phi)[None, :, None] * D[..., 6:]
    Fa = np.fft.fft(g, axis=1)
    m = np.fft.fftfreq(N, 1.0 / N)
    wp = np.einsum("k,kme,e->m", gk, np.abs(Fp) ** 2, FRO[:6]) / N
    wa = np.einsum("k,kme,e->m", gk, np.abs(Fa) ** 2, FRO[6:]) / N
    tot = float(np.sum(pg.Gs * D * D))
    return m, wp, m + 0.5, wa, tot


def number_fractions(pg, D):
    """O6: the fractions of ||D||_G^2 at the two top members of the kicks' own family and at the two top numbers of
    each kind (both signs)"""
    N = pg.N
    m, wp, nu, wa, tot = fourier_weights(pg, D)
    if tot <= 0:
        return dict(family_periodic=0.0, family_anti=0.0, top_periodic=0.0, top_anti=0.0, total=tot)
    fam_p = (6, 9) if N == 24 else (18, 21)
    fam_a = (7.5, 10.5) if N == 24 else (19.5, 22.5)
    top_p = (N // 2 - 1, N // 2 - 2)
    top_a = ((N - 1) / 2.0, (N - 3) / 2.0)

    def frac(nums, ws, sel):
        return float(np.sum(ws[np.isin(np.abs(nums), sel)]) / tot)
    return dict(family_periodic=frac(m, wp, fam_p), family_anti=frac(nu, wa, fam_a), top_periodic=frac(m, wp, top_p),
                top_anti=frac(nu, wa, top_a), total=tot, numbers=dict(family=[fam_p, fam_a], top=[top_p, top_a]))


def interp_angles(pg, X, n_out):
    """the co-rotating samples at n_out equally spaced angles (spectral: the grid's numbers kept exactly)"""
    N = pg.N
    phi_o = 2.0 * np.pi * np.arange(n_out) / n_out
    m = np.fft.fftfreq(N, 1.0 / N)
    Fp = np.fft.fft(X[..., :6], axis=1) / N
    Fp[:, N // 2] = 0.0
    Ep_ = np.exp(1j * np.outer(phi_o, m))
    Y = np.empty((X.shape[0], n_out, 10))
    Y[..., :6] = np.real(np.einsum("om,kme->koe", Ep_, Fp))
    g = np.exp(-0.5j * pg.phi)[None, :, None] * X[..., 6:]
    Fa = np.fft.fft(g, axis=1) / N
    Y[..., 6:] = np.real(np.exp(0.5j * phi_o)[None, :, None] * np.einsum("om,kme->koe", Ep_, Fa))
    return Y


def lab_energy(pg, X, n_lab=96):
    """O6: the energy of a polar field by M5.73's lab-frame density (C73.density, C73.dphi_spectral) on n_lab lab
    angles: M = U(phi/2) Mt U(phi/2)^T, d_rho from each element's slope, d_phi spectral on the lab samples"""
    Y = interp_angles(pg, X, n_lab)
    phi = 2.0 * np.pi * np.arange(n_lab) / n_lab
    U = C73.rot_half(phi)
    Ut = np.swapaxes(U, -1, -2)
    prm73 = C73.prm_of(pg.cfg)
    Mn = pg.base + np.einsum("koe,eab->koab", Y, EMAT)
    Ml = C73._sym(U[None] @ Mn @ Ut[None])
    E = 0.0
    for c0 in range(0, pg.Nr - 1, 64):
        ks = np.arange(c0, min(pg.Nr - 1, c0 + 64))
        L = pg.L[ks]
        for q in range(6):
            t = GX6[q]
            rho = pg.r[ks] + t * L
            w = GW6[q] * L * rho * (2.0 * np.pi / n_lab)
            M = (1 - t) * Ml[ks] + t * Ml[ks + 1]
            Dr = (Ml[ks + 1] - Ml[ks]) / L[:, None, None, None]
            Df = C73._sym(C73.dphi_spectral(M, n_lab) / rho[:, None, None, None])
            f = C73.density(M, Dr, Df, prm73)
            E += float(np.sum(w[:, None] * f))
    return E


def _e7_scan(pg, f, turns):
    """alpha scanned on turns x N_phi steps and 16 subdivisions of each, then the golden-section refinement to 1e-8 of
    a step around the best scan point"""
    step = 2.0 * np.pi / pg.N
    grid = np.arange(16 * pg.N * turns) * step / 16.0
    vals = np.array([f(a_) for a_ in grid])
    i = int(np.argmin(vals))
    lo, hi = grid[i] - step / 16.0, grid[i] + step / 16.0
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = f(c), f(d)
    while (hi - lo) > 1e-8 * step:
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = f(d)
    al = 0.5 * (lo + hi)
    fa = f(al)
    if vals[i] <= fa:
        al, fa = grid[i], vals[i]
    span = pg.N * turns
    return float(fa), float(((al / step) + 0.5 * span) % span - 0.5 * span)


def dist_e7(pg, X, Y, X_line, turns=None):
    """(E7) with section 14, item 3: min over alpha of ||R_alpha X - Y||_G / ||Y - X_line||_G, alpha over E7_TURNS
    turns (the shift by one turn reverses the antiperiodic entries; the field returns after two); the minimum over
    the first turn alone printed beside it"""
    turns = E7_TURNS if turns is None else turns
    den = np.sqrt(pg.gnorm2(Y - X_line))
    if den == 0:
        return dict(d=None, alpha_steps=None, d_first_turn=None, alpha_steps_first_turn=None)

    def f(al):
        return np.sqrt(pg.gnorm2(shift_spectral(pg, X, al) - Y))
    fa, al = _e7_scan(pg, f, turns)
    out = dict(d=float(fa / den), alpha_steps=al, turns=turns)
    if turns != 1:
        f1, a1 = _e7_scan(pg, f, 1)
        out.update(d_first_turn=float(f1 / den), alpha_steps_first_turn=a1)
    return out


def readouts(pg, X, X0, X_line, rho09, vec, n_field, E_drop, swap_cols=False):
    """(E6) and the readouts O2 to O6 of one state X (an endpoint or a stop), against the line and the start X0.
    swap_cols: C-9's failing input (the time and director columns swapped in the split's reader)."""
    lam, Pw = node_eigs(pg, X)
    lam_l, _ = node_eigs(pg, X_line)
    c3, c4 = (3, 2) if swap_cols else (2, 3)
    dev3 = lam[..., c3] - lam_l[..., c3]
    dev4 = lam[..., c4] - lam_l[..., c4]
    wk = (2.0 * np.pi / pg.N) * pg.ga
    core = pg.r <= rho09
    W = np.broadcast_to(wk[:, None], dev3.shape) * core[:, None]
    Sd = float(np.sum(W * dev3) / np.sum(W))
    St = float(np.sum(W * dev4) / np.sum(W))
    i3 = np.unravel_index(np.argmax(np.abs(dev3)), dev3.shape)
    i4 = np.unravel_index(np.argmax(np.abs(dev4)), dev4.shape)
    P3, P4 = float(abs(dev3[i3])), float(abs(dev4[i4]))
    Sig = max(abs(Sd), abs(St), P3, P4)
    carrier = "director-like (lambda_(3))" if abs(Sd) + P3 >= abs(St) + P4 else "time-like (lambda_(4))"
    if carrier.startswith("director"):
        sgn = (int(np.sign(Sd)), int(np.sign(dev3[i3])))
    else:
        sgn = (int(np.sign(St)), int(np.sign(dev4[i4])))
    gap = float(np.sum(W * ((lam[..., 3] - lam[..., 2]) - (pg.prm["t0"] - 1.0))) / np.sum(W))
    prof = dict(r=pg.r, mean3=np.mean(dev3, axis=1), mean4=np.mean(dev4, axis=1), max3=np.max(np.abs(dev3), axis=1),
                max4=np.max(np.abs(dev4), axis=1))
    other = list(VEC[vec]["other"]) if vec else []

    def gn(F, ents):
        Z_ = np.zeros_like(F)
        Z_[..., ents] = F[..., ents]
        return np.sqrt(pg.gnorm2(Z_))
    A_other = None
    if vec and n_field is not None and gn(n_field, other) > 0:
        A_other = float(gn(X - X_line, other) / gn(n_field, other))
    sector = None
    if A_other is not None:
        sector = "stays in its sector" if A_other <= 10.0 else ("leaves its sector" if A_other > 1e3 else "between")
    A_ps = float(gn(X, [6, 7, 8, 9]) / gn(X0, [6, 7, 8, 9])) if gn(X0, [6, 7, 8, 9]) > 0 else None
    parts = dict(dir=(float(gn(X, [6, 7]) / gn(X0, [6, 7])) if gn(X0, [6, 7]) > 0 else None),
                 time=(float(gn(X, [8, 9]) / gn(X0, [8, 9])) if gn(X0, [8, 9]) > 0 else None))
    tilt = 0.5 * (Pw[..., 0, 0] + Pw[..., 3, 3])
    tau = float(np.max(tilt[core]))
    hg = 0.5 * (lam[..., 1] - lam[..., 0])
    iz = np.unravel_index(np.argmin(hg), hg.shape)
    D = X - X_line
    tot = pg.gnorm2(D)
    wall = float(pg.gnorm2(D * (pg.r >= 4.0)[:, None, None]) / tot) if tot > 0 else 0.0
    cutf = float(pg.gnorm2(D * (pg.r < 1e-5)[:, None, None]) / tot) if tot > 0 else 0.0
    fr = number_fractions(pg, D)
    step = 2.0 * np.pi / pg.N
    E_X = pg.energy(X, need_grad=False)
    rot = max(abs(pg.energy(shift_spectral(pg, X, f_ * step), need_grad=False, X_ref=X)) for f_ in (0.125, 0.25, 0.5))
    flags = []
    if wall > F_WALL:
        flags.append("REACHES THE WALL")
    ang = max(fr["family_periodic"], fr["family_anti"], fr["top_periodic"], fr["top_anti"]) > F_TOP
    rot_flag = (rot > F_ROT * E_drop) if (E_drop is not None and E_drop > 0) else (rot > 0)
    if ang or rot_flag:
        flags.append("AT THE ANGULAR LIMIT")
    if cutf > F_CUT:
        flags.append("AT THE INNER CUT")
    return dict(S_d=Sd, S_t=St, P_3=P3, P_4=P4, Sigma=Sig, carrier=carrier, carrier_signs=sgn, gap_change=gap,
                A_other=A_other, sector=sector, A_ps=A_ps, A_ps_parts=parts, tilt_max=tau,
                zero_radius=float(pg.r[iz[0]]), zero_halfgap=float(hg[iz]), wall_fraction=wall, cut_fraction=cutf,
                number_fractions=fr, rotation_diag=float(rot), E=E_X, flags=flags, profiles=prof)


def sections(pg, X, X_line, rmax=0.5):
    """O7: lambda_(3) - 1, lambda_(4) - g, the weak half-gap, |w| of (E2) and its pair-to-time twin on rho <= rmax"""
    sel = pg.r <= rmax
    lam, _ = node_eigs(pg, X[sel])
    return dict(r=pg.r[sel], phi=pg.phi, l3=lam[..., 2] - 1.0, l4=lam[..., 3] - pg.prm["t0"],
                halfgap=0.5 * (lam[..., 1] - lam[..., 0]), w_dir=np.hypot(X[sel][..., 6], X[sel][..., 7]),
                w_time=np.hypot(X[sel][..., 8], X[sel][..., 9]))


# ============================================================================= the words (section 6)
GUARDS = dict(energy=("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-8", "C-9", "C-10"),
              endpoint=("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-8", "C-9", "C-10"),
              choices=("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-8", "C-9", "C-10"),
              c7=("C-1", "C-2", "C-3", "C-4", "C-5", "C-7", "C-8", "C-9", "C-10"))


def same_state(Ea, Eb, d, E_line):
    """the bars of the prints: energies within 1e-9 E_line and d of (E7) at most 1e-4"""
    return bool(d is not None and abs(Ea - Eb) <= 1e-9 * abs(E_line) and d <= 1e-4)


def agree(desc, drops=None, E_line=None):
    """section 6's rule across resolutions: desc[res] holds the per-resolution description (every flag, ENERGY ROSE
    among them); the drop by the rule of FALLS (Delta E_A24 > e_E + 1e-8 E_line); returns (agrees, what differs)"""
    r0 = desc["A24"]
    diff = []
    if drops is not None:
        if any(drops[r_] is None for r_ in RES_ORDER):
            diff.append("the drop: a resolution without a drop")
        else:
            e_E = sum(abs(drops[r_] - drops["A24"]) for r_ in ("B24", "A48"))
            if not drops["A24"] > e_E + 1e-8 * abs(E_line):
                diff.append(f"the drop by the rule of FALLS ({drops['A24']:.3e} against e_E {e_E:.1e})")
    for res in ("B24", "A48"):
        d = desc[res]
        if d["split"] != r0["split"] or sorted(d["flags_all"]) != sorted(r0["flags_all"]):
            diff.append(f"{res}: the split or the flags differ")
        if d["sector"] != r0["sector"]:
            diff.append(f"{res}: the sector reading differs")
        if abs(d["Sigma"] - r0["Sigma"]) > 0.1 * r0["Sigma"]:
            diff.append(f"{res}: Sigma beyond 0.1 of A24's")
        if d["carrier"] != r0["carrier"] or d["carrier_signs"] != r0["carrier_signs"]:
            diff.append(f"{res}: the carrying eigenvalue or its sign differs")
        a0, a1 = r0["A_ps"], d["A_ps"]
        if a0 is None or a1 is None or (a0 <= 1e-3) != (a1 <= 1e-3) or (a0 > 1e-3 and not 0.5 <= a1 / a0 <= 2.0):
            diff.append(f"{res}: A_ps off its bar")
        if abs(d["tilt_max"] - r0["tilt_max"]) > 0.1 * r0["tilt_max"]:
            diff.append(f"{res}: the largest tilt beyond 0.1 of A24's")
        z0, z1 = r0["zero_radius"], d["zero_radius"]
        if not ((z0 < 1e-3 and z1 < 1e-3) or abs(z1 - z0) <= 0.1 * z0):
            diff.append(f"{res}: the radius of the core's zero differs")
    return (not diff), diff


def words(ctx):
    """the words of section 6 from the context ctx: per record kick and resolution the run records and readouts,
    the carry records, the controls' states, the prints' records, the cut. Every rule as written; a guarding
    control not met or a resolution not carried gives NOT DECIDED with it named."""
    out = dict(kicks={}, choices=None)
    failed = [c for c, st in ctx["controls"].items() if not st.get("met")]
    for vec in ("dir", "time"):
        kw = dict()
        miss_g = [c for c in GUARDS["energy"] if c in failed]
        carried = {res: bool(ctx["carry"][res].get("word") is None and ctx["carry"][res]["vectors"][vec]["carried"])
                   for res in RES_ORDER}
        pre = {res: (ctx["carry"][res]["vectors"][vec]["pretest"]["word"],
                     ctx["carry"][res]["vectors"][vec]["pretest_lab"]["word"]) for res in RES_ORDER}
        runs = {res: ctx["runs"].get(f"I_{res}_{vec}+_s2") or {} for res in RES_ORDER}
        reads = {res: (runs[res].get("readout") or {}) for res in RES_ORDER}
        endp = {res: bool(runs[res].get("word") is None and runs[res].get("final") and "E_end" in runs[res]
                          and not runs[res].get("code_fault")) for res in RES_ORDER}
        rose = {res: bool((runs[res].get("energy") or {}).get("energy_rose")) for res in RES_ORDER}
        E_line = ctx["carry"]["A24"].get("E_line")
        drops = {res: (-runs[res]["dE_end_vs_line"] if endp[res] else None) for res in RES_ORDER}
        missing = []
        if miss_g:
            missing.append("a guarding control not met: " + ", ".join(miss_g))
        for res in RES_ORDER:
            if not carried[res]:
                why_c = ctx["carry"][res].get("missed") or []
                missing.append(f"{res} not carried" + (f" ({', '.join(why_c)})" if why_c else ""))
            if pre[res] != ("MET", "MET"):
                missing.append(f"{res}: the pre-test not MET ({pre[res][0]}, lab {pre[res][1]})")
            if not endp[res]:
                missing.append(f"{res}: no endpoint ({runs[res].get('word') or 'no record'})")
            if rose[res]:
                missing.append(f"{res}: ENERGY ROSE")
        e_E = None
        if all(endp.values()):
            e_E = sum(abs(drops[r_] - drops["A24"]) for r_ in ("B24", "A48"))
        word_E = "NOT DECIDED"
        if not missing and e_E is not None:
            if drops["A24"] > e_E + 1e-8 * abs(E_line):
                word_E = "FALLS"
            else:
                missing.append("the drop not above its spread")
        resolved = bool(e_E is not None and drops["A24"] is not None and e_E <= 0.1 * abs(drops["A24"]))
        kw["energy"] = dict(word=word_E, drop_A24=drops["A24"], e_E=e_E, resolved=resolved, drops=drops,
                            missing=missing, printed=(f"{drops['A24']:.6e} +- {e_E:.1e}" if e_E is not None else None))
        # the endpoint word
        missing_p = [m_ for m_ in missing if "pre-test" not in m_ and "ENERGY ROSE" not in m_
                     and "spread" not in m_]
        desc = {}
        for res in RES_ORDER:
            rd = reads[res]
            if rd:
                st_sig = rd.get("Sigma_start", 0.0)
                fl_all = list(rd["flags"]) + (["ENERGY ROSE"] if rose[res] else [])
                desc[res] = dict(split=bool(rd["Sigma"] >= max(10.0 * st_sig, 1e-6)), flags_all=fl_all,
                                 flags=[f_ for f_ in rd["flags"] if f_ != "REACHES THE WALL"],
                                 sector=rd.get("sector"), Sigma=rd["Sigma"], carrier=rd["carrier"],
                                 carrier_signs=list(rd["carrier_signs"]), A_ps=rd["A_ps"], tilt_max=rd["tilt_max"],
                                 zero_radius=rd["zero_radius"], wall=("REACHES THE WALL" in rd["flags"]))
        if miss_g or not all(carried.values()):
            word_P = "NOT DECIDED"
            why_P = [m_ for m_ in missing_p if "guarding" in m_ or "carried" in m_]
        elif not all(endp.values()):
            word_P = "NOT CONVERGED"
            why_P = [m_ for m_ in missing_p if "no endpoint" in m_]
        else:
            ok, diff = agree(desc, drops, E_line)
            flagged = [f"{res}: {f_}" for res in RES_ORDER for f_ in desc[res]["flags"]]
            if flagged or not ok:
                word_P = "NOT RESOLVED IN THE GRID"
                why_P = flagged + diff
            elif all(desc[res]["split"] for res in RES_ORDER):
                word_P = "SPLITS THE SPECTATOR PAIR"
                why_P = []
            else:
                word_P = "ANOTHER ENDPOINT"
                why_P = []
        reading = None
        if word_P == "SPLITS THE SPECTATOR PAIR":
            reading = ("the pair-to-spectator amplitude decayed" if all(desc[r_]["A_ps"] is not None and
                                                                        desc[r_]["A_ps"] <= 1e-3 for r_ in RES_ORDER)
                       else "with a tilted core")
        qual = []
        seed = ctx["prints"].get(f"seed_{vec}") or {}
        if seed.get("state") == "depends":
            qual.append("one of a family: the endpoint depends on the common perturbation at the level of 1e-6 of "
                        "the kick")
        route = ctx["prints"].get(f"route_{vec}") or {}
        if word_P in ("SPLITS THE SPECTATOR PAIR", "ANOTHER ENDPOINT"):
            if route.get("state") == "differs":
                word_P, why_P = "NOT DECIDED", ["the route decides the endpoint"]
            elif route.get("state") == "no endpoint":
                word_P, why_P = "NOT DECIDED", ["the second route did not reach an endpoint"]
            elif route.get("state") == "cut":
                qual.append("one route")
        amp = ctx["prints"].get(f"amp_{vec}") or {}
        if amp.get("state") == "differs":
            qual.append("the endpoint depends on the kick's amplitude")
        wall = [res for res in RES_ORDER if desc.get(res, {}).get("wall")]
        if wall:
            qual.append("REACHES THE WALL (" + ", ".join(wall) + ")")
        if any(rose.values()):
            qual.append("ENERGY ROSE (" + ", ".join(r_ for r_ in RES_ORDER if rose[r_]) + ")")
        kw["endpoint"] = dict(word=word_P, reading=reading, reasons=why_P, qualifiers=qual,
                              carrier=desc.get("A24", {}).get("carrier"), sector=desc.get("A24", {}).get("sector"))
        kw["descriptions"] = desc
        out["kicks"][vec] = kw
    # the two spectator choices
    ed, et = out["kicks"]["dir"]["energy"], out["kicks"]["time"]["energy"]
    seeddep = any((ctx["prints"].get(f"seed_{v}") or {}).get("state") in ("depends", "no endpoint") for v in ("dir",
                                                                                                             "time"))
    E_line = ctx["carry"]["A24"].get("E_line")
    cw = "NOT DECIDED"
    why = []
    if ed["word"] != "FALLS" or et["word"] != "FALLS":
        why.append("a kick does not read FALLS")
    elif not (ed["resolved"] and et["resolved"]):
        why.append("a drop not resolved")
    elif seeddep:
        why.append("an endpoint depends on the perturbation")
    else:
        dd_ = abs(ed["drop_A24"] - et["drop_A24"])
        if dd_ <= ed["e_E"] + et["e_E"] + 1e-8 * abs(E_line):
            cw = "EQUAL"
        elif dd_ > 10.0 * (ed["e_E"] + et["e_E"]) + 1e-7 * abs(E_line):
            cw = "DIFFERENT"
            why.append("the lower: " + ("pair-to-director" if ed["drop_A24"] > et["drop_A24"] else "pair-to-time"))
        else:
            why.append("a difference between the two bars")
    out["choices"] = dict(word=cw, notes=why,
                          larger_drop=(None if ed["drop_A24"] is None or et["drop_A24"] is None else
                                       ("pair-to-director" if ed["drop_A24"] > et["drop_A24"] else "pair-to-time")))
    out["against"] = against_expectation(out)
    return out


def against_expectation(w):
    """section 6's table against the registered expectation, and the table of the dated opinion"""
    res = {}
    words_e = [w["kicks"][v]["energy"]["word"] for v in ("dir", "time")]
    words_p = [w["kicks"][v]["endpoint"] for v in ("dir", "time")]
    cw = w["choices"]["word"]
    if any(x_ in ("NOT CONVERGED", "NOT RESOLVED IN THE GRID", "NOT DECIDED") for x_ in
           words_e + [p_["word"] for p_ in words_p] + [cw]):
        res["registered"] = "no statement either way"
    elif cw == "DIFFERENT" or any(p_["word"] == "ANOTHER ENDPOINT" for p_ in words_p):
        res["registered"] = "differs"
    elif all(p_["word"] == "SPLITS THE SPECTATOR PAIR" for p_ in words_p) and cw == "EQUAL":
        if all(p_["reading"] == "the pair-to-spectator amplitude decayed" for p_ in words_p):
            res["registered"] = "agrees in full"
        else:
            res["registered"] = "agrees in the fall, the split and the equal energies; differs in the residual"
    else:
        res["registered"] = "no statement either way"
    if cw == "EQUAL":
        res["dated_opinion"] = "differs"
    elif cw == "DIFFERENT":
        res["dated_opinion"] = ("agrees" if w["choices"]["larger_drop"] == "pair-to-director" else
                                "differs in the direction")
    else:
        res["dated_opinion"] = "no statement either way"
    return res


# ============================================================================= the final process: readers, prints, words
def load_end(kdir, rid):
    f = Path(kdir) / "items" / rid / "end.npz"
    return load_npz(f) if f.exists() else None


def read_runs(kdir, write=True):
    """the run records, with the readouts of every endpoint or stop (and of its start) added; write: the profiles and
    sections saved beside each run (not into an earlier read kept as it was)"""
    kdir = Path(kdir)
    runs = {}
    rho = {}
    for res in RES_ORDER:
        cf = kdir / "items" / f"carry_{res}.json"
        if cf.exists():
            rho[res] = read_json(cf).get("rho09")
    pgs = {}
    for sp in run_specs():
        f = kdir / "items" / sp["id"] / "result.json"
        if not f.exists():
            continue
        rr = read_json(f)
        runs[sp["id"]] = rr
        if sp["path"] in ("C7", "C7F") or rr.get("code_fault") or not rr.get("final"):
            continue
        ed = load_end(kdir, sp["id"])
        if ed is None:
            continue
        res = sp["res"]
        if res not in pgs:
            L, line, pg, Zs = setup_res(res, kdir)
            pgs[res] = (pg, line)
        pg, line = pgs[res]
        sf = start_field(sp, kdir)
        drop = -rr.get("dE_end_vs_line", 0.0)
        rd = readouts(pg, ed["X"], sf["X0"], line, rho[res], sp["vec"], sf["n"] if sp["seed"] else None, drop)
        st = readouts(pg, sf["X0"], sf["X0"], line, rho[res], sp["vec"], sf["n"] if sp["seed"] else None, None)
        rd["Sigma_start"] = st["Sigma"]
        rd["lab_energy"] = lab_energy(pg, ed["X"])
        rr["readout"] = rd
        if write:
            save_npz(kdir / "items" / sp["id"] / "profiles.npz",
                     **{k_: np.asarray(v_) for k_, v_ in rd["profiles"].items()})
            save_npz(kdir / "items" / sp["id"] / "sections.npz",
                     **{f"start_{k}": v for k, v in sections(pg, sf["X0"], line).items()},
                     **{f"end_{k}": v for k, v in sections(pg, ed["X"], line).items()})
    return runs


def prints(kdir, runs, cut):
    """the prints that void nothing: C-6 (b), the second seed, path II, the second amplitude"""
    kdir = Path(kdir)
    pr = {}
    cache = {}

    def pgl(res):
        if res not in cache:
            L, line, pg, Zs = setup_res(res, kdir)
            cache[res] = (pg, line)
        return cache[res]

    def ended(rid):
        r_ = runs.get(rid) or {}
        return bool(r_.get("final") and r_.get("word") is None and "E_end" in r_ and not r_.get("code_fault"))

    def compare(ra, rb, res, under=None):
        pg, line = pgl(res)
        Xa, Xb = load_end(kdir, ra)["X"], load_end(kdir, rb)["X"]
        if under == "D":
            Xa = Xa.copy()
            Xa[..., list(FLIP_D)] *= -1.0
        elif under == "turn":
            Xa = turn_samples(Xa, pg.N // 3)
        d = dist_e7(pg, Xa, Xb, line)
        Ea, Eb = runs[ra]["E_end"], runs[rb]["E_end"]
        E_line = runs[rb]["E_line"]
        return dict(E_a=Ea, E_b=Eb, dE_rel=abs(Ea - Eb) / abs(E_line), d=d["d"], alpha_steps=d["alpha_steps"],
                    same=same_state(Ea, Eb, d["d"], E_line))
    # C-6 (b): the two signs, with n on each resolution, and the n = 0 pair on A24
    c6b = {}
    for res in RES_ORDER:
        rp, rm = f"I_{res}_dir+_s2", f"I_{res}_dir-_s2"
        if ended(rp) and ended(rm):
            c6b[res] = {u: compare(rp, rm, res, u) for u in ("D", "turn")}
            for u in c6b[res]:
                c6b[res][u]["reading"] = ("turned copies of one another" if c6b[res][u]["same"] else
                                          "different: a branch of the descent")
        else:
            c6b[res] = "not compared (a run without an endpoint or not run)"
    if ended("I_A24_dir+_s2_n0") and ended("I_A24_dir-_s2_n0"):
        c6b["A24_n0"] = {u: compare("I_A24_dir+_s2_n0", "I_A24_dir-_s2_n0", "A24", u) for u in ("D", "turn")}
    pr["c6b"] = c6b
    for vec in ("dir", "time"):
        base = f"I_A24_{vec}+_s2"
        # the second seed
        rid = f"I_A24_{vec}+_s2_n7475"
        if "second_seed" in (cut.get("cut_kinds") or []):
            pr[f"seed_{vec}"] = dict(state="cut")
        elif ended(base) and ended(rid):
            c = compare(base, rid, "A24")
            pr[f"seed_{vec}"] = dict(state="same" if c["same"] else "depends", **c)
        else:
            pr[f"seed_{vec}"] = dict(state="no endpoint")
        # path II
        rid = f"II_A24_{vec}+_s2"
        if "path2" in (cut.get("cut_kinds") or []):
            pr[f"route_{vec}"] = dict(state="cut")
        elif ended(base) and ended(rid):
            c = compare(base, rid, "A24")
            pr[f"route_{vec}"] = dict(state="same" if c["same"] else "differs", **c)
        else:
            pr[f"route_{vec}"] = dict(state="no endpoint")
        # the second amplitude
        rid = f"I_A24_{vec}+_s1"
        if "big_amp" in (cut.get("cut_kinds") or []):
            pr[f"amp_{vec}"] = dict(state="cut")
        elif ended(base) and ended(rid):
            c = compare(base, rid, "A24")
            pr[f"amp_{vec}"] = dict(state="same" if c["same"] else "differs", **c)
        else:
            pr[f"amp_{vec}"] = dict(state="no endpoint")
    return pr


def c6a_read(runs):
    """C-6 (a): every iterate of the - sign the image by D of the + sign's, equal to the bit, and the endpoints'
    energies equal to the bit"""
    rp, rm = runs.get("I_A24_dir+_s2_n0") or {}, runs.get("I_A24_dir-_s2_n0") or {}
    if not (rp.get("final") and rm.get("final")):
        return dict(met=False, reason="a code-control run did not end")
    hp = [(k_, hf) for (k_, h_, hf) in rp.get("hashes") or []]
    hm = [(k_, h_) for (k_, h_, hf) in rm.get("hashes") or []]
    same = bool(hp == hm and len(hp) > 0)
    first = next((i for i, (a_, b_) in enumerate(zip(hp, hm)) if a_ != b_), None)
    Ep, Em = rp.get("E_end"), rm.get("E_end")
    return dict(met=bool(same and Ep is not None and Ep == Em), iterates=len(hp), iterates_minus=len(hm),
                first_difference=first, E_plus=Ep, E_minus=Em)


GO_FILES = ("words.json", "read_comparison.json")


def record_identities(kdir):
    """the frozen identity of every record a read wrote under its items/ (every .json, at any depth)"""
    ids = {}
    kd = Path(kdir) / "items"
    for f in sorted(kd.rglob("*.json")):
        rel = str(f.relative_to(kd))
        if rel in GO_FILES:
            continue
        try:
            d = read_json(f)
        except Exception:  # noqa: BLE001  (an unreadable file is named, not read)
            ids[rel] = "unreadable"
            continue
        ids[rel] = d.get("identity") if isinstance(d, dict) else "not a record"
    return ids


# what differs between two reads by construction: the identity, the fault and status fields, clock and cost entries
_SKIP = {"identity", "code_fault", "final", "error", "traceback", "started_epoch", "ended_epoch", "epoch", "wall_s",
         "end_sha256", "resumes", "try_n", "state", "cost", "first_written", "read_comparison", "cut_read_from_go"}


def _numbers(d, path=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k in _SKIP:
                continue
            out.update(_numbers(v, f"{path}/{k}"))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(_numbers(v, f"{path}[{i}]"))
    elif isinstance(d, (int, float, str, bool)) or d is None:
        out[path] = d
    return out


def _steps_of(folder):
    """the energies and counters an unfinished item recorded step by step (its saved states)"""
    out = {}
    for f in sorted(Path(folder).glob("state_*.npz")):
        x, st = load_state(f)
        out[f.name] = dict(history=st.get("history", []), damped=st.get("damped"), exact=st.get("exact"),
                           lam=st.get("lam"))
    return out


def compare_reads(kdir, earlier):
    """section 8: every number the earlier read completed against this read: the numbers of every finished item
    (controls and carries included) and, for an item it did not finish, the energies and counters it recorded step
    by step up to where it stopped; written to items/read_comparison.json"""
    kdir = Path(kdir)
    prev = Path(earlier) / "items"
    res = dict(earlier=Path(earlier).name, earlier_identity=(Path(earlier) / "IDENTITY.txt").read_text().strip()
               if (Path(earlier) / "IDENTITY.txt").exists() else None, items={}, differences=0)
    for f in sorted(prev.rglob("*.json")):
        rel = f.relative_to(prev)
        if str(rel) in GO_FILES or f.name.startswith("lbfgs_iterate"):
            continue
        g = kdir / "items" / rel
        d = read_json(f)
        unfinished = f.name == "result.json" and isinstance(d, dict) and not d.get("final")
        if unfinished:
            a = _steps_of(f.parent)
            b_all = _steps_of(g.parent) if g.parent.exists() else {}
            diff = []
            for tag, sa in a.items():
                sb = b_all.get(tag)
                if sb is None:
                    rb = read_json(g) if g.exists() else {}
                    hb = None
                else:
                    hb = sb["history"]
                if hb is None:
                    diff.append(f"{tag}: no steps in this read")
                    continue
                for i, h_ in enumerate(sa["history"]):
                    if i >= len(hb) or _numbers(h_) != _numbers(hb[i]):
                        diff.append(f"{tag}: step {i}")
                        break
            res["items"][str(rel)] = dict(unfinished=True, steps=sum(len(v["history"]) for v in a.values()),
                                          identical=not diff, differences=diff)
            res["differences"] += len(diff)
            continue
        if not g.exists():
            res["items"][str(rel)] = dict(identical=False, differences=["not in this read"])
            res["differences"] += 1
            continue
        na, nb = _numbers(d), _numbers(read_json(g))
        diff = [k for k in na if na[k] != nb.get(k, "<absent>")]
        res["items"][str(rel)] = dict(identical=not diff, differences=diff[:100], n=len(diff))
        res["differences"] += len(diff)
    res["record"] = "the later read" if res["differences"] == 0 else "the earlier read"
    res["why"] = ("every number the earlier read completed is identical in the later" if res["differences"] == 0
                  else f"{res['differences']} numbers of the earlier read differ in the later")
    write_json(kdir / "items" / "read_comparison.json", res)
    return res


def read_words(kd_read, listing2, write=True):
    """the readers, the prints and the words of one read's records (C-10's second listing given)"""
    kd_read = Path(kd_read)
    kgo = kd_read if (kd_read / "cut.json").exists() else kd_read.parent
    cut = read_json(cut_file(kgo)) if cut_file(kgo).exists() else {}
    carry_ = {res: read_json(kd_read / "items" / f"carry_{res}.json") for res in RES_ORDER}
    controls = read_json(kd_read / "items" / "controls_state.json")["controls"]
    runs = read_runs(kd_read, write=write)
    ctl = dict(controls)
    ctl["C-6"] = c6a_read(runs)
    ctl["C-6"]["failing_input"] = controls.get("C-6", {}).get("failing_input")
    ctl["C-6"]["met"] = bool(ctl["C-6"]["met"] and controls.get("C-6", {}).get("met", False))
    c7 = {rid: runs.get(rid) for rid in ("C7_A24_s2", "C7_A24_s0")}
    c7f = runs.get("C7F_A24_s2") or {}
    c7f_fails = bool(c7f.get("final") and not c7f.get("code_fault") and not c7f.get("returns"))
    ctl["C-7"] = dict(met=bool(all((r_ or {}).get("returns") for r_ in c7.values()) and c7f_fails),
                      runs={k: (v or {}).get("c7_word") for k, v in c7.items()},
                      failing_input=dict(run="C7F_A24_s2", word=c7f.get("word"), reason=c7f.get("reason"),
                                         c7_word=c7f.get("c7_word"), fails=c7f_fails))
    ctl["C-10"] = dict(met=bool(listing2.get("met") and controls.get("C-10", {}).get("met", False)),
                       listing=listing2)
    pr = prints(kd_read, runs, cut)
    w = words(dict(carry=carry_, controls=ctl, runs=runs, prints=pr, cut=cut))
    return w, ctl, pr, runs


def final_process(kdir):
    """the readers, the prints, the words, C-10's second listing, the tries of C-6, C-7 and C-10; after a code
    fault the comparison with the earlier read and the record chosen by section 8's rule; writes items/words.json.
    It refuses records of mixed frozen identities."""
    kdir = Path(kdir)
    rec = dict(item="final", code_fault=False, started_epoch=time.time())
    try:
        ids = record_identities(kdir)
        bad = {k: v for k, v in ids.items() if v != IDENTITY}
        if bad:
            rec.update(refused=True, reason="records of another frozen identity (or without one) in this read",
                       identities=bad)
            return rec
        lst = control_C10(kdir, 2)
        w, ctl, pr, runs = read_words(kdir, lst)
        for cid in ("C-6", "C-7", "C-10"):
            record_try(kdir, cid, ctl[cid]["met"], "read after the pool")
        reads = sorted(kdir.glob("read_*"), key=lambda p_: int(p_.name.split("_")[1]))
        rec["record"] = dict(read="this read", why="no earlier read")
        if reads:
            cmp_ = compare_reads(kdir, reads[-1])
            rec["read_comparison"] = dict(differences=cmp_["differences"], record=cmp_["record"])
            if cmp_["differences"] == 0:
                rec["record"] = dict(read="this read", why=cmp_["why"])
            else:
                we, ce, pe, re_ = read_words(reads[-1], lst, write=False)
                rec["record"] = dict(read=reads[-1].name, why=cmp_["why"])
                rec["second_read_not_the_record"] = dict(words=w, controls=ctl, prints=pr)
                w, ctl, pr, runs = we, ce, pe, re_
        rec.update(words=w, controls=ctl, prints=pr,
                   runs={k: {kk: vv for kk, vv in v.items() if kk not in ("hashes",)} for k, v in runs.items()})
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        write_json(kdir / "items" / "words.json", rec)
    return rec


# ============================================================================= the tries of the controls (section 7)
TRIES = 3


def _tries_file(kdir):
    return Path(kdir) / "check_tries.json"


def check_tries(kdir):
    f = _tries_file(kdir)
    return read_json(f) if f.exists() else {}


def logged_changes(kdir, cid, identity):
    f = Path(kdir) / "control_changes.json"
    ch = read_json(f) if f.exists() else {}
    return [c for c in ch.get(cid, []) if c.get("identity") == identity]


def misses(kdir, cid):
    return sum(1 for t in check_tries(kdir).get(cid, []) if not t["met"])


def try_state(kdir, cid):
    """whether a control runs under this identity: 'reuse' (a try of this identity is there), 'run', 'refused' (a
    miss before and no change of its script logged under this identity), 'final' (its third miss). A try is spent
    by a miss; a met rerun under a new identity spends nothing."""
    tries = check_tries(kdir).get(cid, [])
    mine = [t for t in tries if t.get("identity") == IDENTITY]
    if mine:
        return "reuse", mine[-1]
    if misses(kdir, cid) >= TRIES:
        return "final", tries[-1]
    if tries and not tries[-1]["met"] and not logged_changes(kdir, cid, IDENTITY):
        return "refused", tries[-1]
    return "run", None


def record_try(kdir, cid, met, note=""):
    """one try of a control (K/check_tries.json, outside the reads): appended, never replaced"""
    allt = check_tries(kdir)
    tries = allt.get(cid, [])
    ch = logged_changes(kdir, cid, IDENTITY)
    tries.append(dict(identity=IDENTITY, met=bool(met), note=note, change=(ch[-1]["change"] if ch else None),
                      epoch=time.time()))
    allt[cid] = tries
    write_json(_tries_file(kdir), allt, stamp=False)
    return tries


# ============================================================================= C-10: the stored files untouched
def listing_of(roots, scripts_dir, names):
    """sha256 of every file under each root and of the named scripts (and of any bytecode of the read's modules
    beside them)"""
    out = {}
    for root, tag in roots:
        root = Path(root)
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out[f"{tag}/{p.relative_to(root)}"] = sha_file(p)
    sd = Path(scripts_dir)
    for nm in names:
        if (sd / nm).exists():
            out["scripts/" + nm] = sha_file(sd / nm)
    pc = sd / "__pycache__"
    if pc.exists():
        for p in sorted(pc.iterdir()):
            if p.name.startswith(("m5_70", "m5_68", "m5_73", "m5_74")):
                out["scripts/__pycache__/" + p.name] = sha_file(p)
    return out


def cache_state(kdir):
    import numba
    kd = Path(kdir).resolve()
    cd = Path(str(numba.config.CACHE_DIR)).resolve() if numba.config.CACHE_DIR else None
    out = dict(numba_cache_in_run=bool(cd is not None and kd in cd.parents),
               dont_write_bytecode=bool(sys.dont_write_bytecode),
               tmp_in_run=bool(kd in Path(tempfile.gettempdir()).resolve().parents),
               pycache_prefix_in_run=bool(sys.pycache_prefix and kd in Path(sys.pycache_prefix).resolve().parents))
    out["ok"] = all(out.values())
    return out


def control_C10(kdir, n, roots=None):
    """one listing of C-10 against the first listing of the go (K/c10_first_listing.json, written once, before the
    first control of the first read, never overwritten): every file named that differs, hidden files included; the
    first listing of a read also runs the failing input (one byte changed in a copied toy folder)"""
    import shutil
    kdir = Path(kdir)
    roots = roots or ((M570, "m5_70"), (M573, "m5_73_run"))
    rec = dict(item=f"C-10 listing {n}", started_epoch=time.time())
    lst = listing_of(roots, SCRIPTS, IMPORTED)
    write_json(kdir / "items" / f"c10_listing_{n}_files.json", dict(files=lst))
    first = kdir / "c10_first_listing.json"
    if not first.exists():
        write_json(first, dict(files=lst, epoch=time.time(), identity=IDENTITY), stamp=False)
        rec["first_written"] = True
    l1 = read_json(first)["files"]
    diff = sorted(set(l1) ^ set(lst)) + sorted(k for k in set(l1) & set(lst) if l1[k] != lst[k])
    rec.update(files=len(lst), digest=hashlib.sha256(json.dumps(sorted(lst.items())).encode()).hexdigest(),
               cache=cache_state(kdir), identical=bool(not diff), differences=diff, n_differences=len(diff))
    if n == 1:
        work = kdir / "cache" / "tmp" / "c10_toy"
        if work.exists():
            shutil.rmtree(work)
        (work / "a").mkdir(parents=True)
        (work / "s").mkdir()
        (work / "a" / "x.json").write_text('{"x": 1}\n')
        (work / "s" / "m5_70_toy.py").write_text("# toy\n")
        t1 = listing_of(((work / "a", "a"),), work / "s", ("m5_70_toy.py",))
        with open(work / "a" / "x.json", "ab") as fh:
            fh.write(b" ")
        t2 = listing_of(((work / "a", "a"),), work / "s", ("m5_70_toy.py",))
        shutil.rmtree(work)
        rec["failing_input"] = dict(differs=bool(t1 != t2))
        rec["met"] = bool(rec["cache"]["ok"] and rec["failing_input"]["differs"] and rec["identical"])
    else:
        rec["met"] = bool(rec["identical"] and rec["cache"]["ok"])
    rec["ended_epoch"] = time.time()
    write_json(kdir / "items" / f"c10_listing_{n}.json", rec)
    return rec


def main():
    import m5_74_run as RUN
    RUN.main()


if __name__ == "__main__":
    main()
