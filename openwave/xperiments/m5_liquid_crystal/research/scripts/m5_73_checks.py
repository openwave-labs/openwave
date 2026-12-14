"""M5.73, two checks on the negative values of the M5.70 supplementary read (m5_73_task_details.md, TASK PLANNING
sections 1 to 13): check A (the count at the author's operators), check B in two parts, B (i) (a constructed
background with a closed form) and B (iii) (the energy of IE-G along each stored negative vector, by an independent
lab-frame evaluation), the kinetic norm (a print), the controls C-1 to C-6, the words of section 6 and the prints of
sections 4, 5 and 7. The read of M5.70 is imported unchanged: m5_70_hessian.py (scalar_blocks, count, value_wide,
count_mp, local_hessians, block_matrices, block_matrices_extra, _assemble, _reduce, axis_basis, kc_matrix,
bisect_value, inverse_vector, vector_content, ladder_counts, values_block, closed_X10, key_cfg, _profile_reads,
_entry_mats, lumped_area, is_half, the constants GRID_ORDER, KEYS, NEG, LADDER, VAL_RTOL, GX6, GW6, ENT_GROUPS),
m5_70_regular.py (eig_dens), m5_70_radial.py (cfg70). The independent evaluation of B (iii) calls eig_dens and nothing
else of the read; _entry_mats, lumped_area, GX6 and GW6 enter only comparisons (C-5, the selftests).

EQUATIONS FIRST
---------------
(E1) L_m u = -(1/rho)(rho u')' + (m^2/rho^2) u on [0, 8], u(8) = 0;  mu_{m,k} = (j_{m,k} / 8)^2, j_{m,k} the k-th
     positive zero of J_m.  Check A at m = 1/2, 3/2, 7/2 (the lowest value of each, and the second at 3/2):
     A1: N((1 - 1e-2) mu_{m,k}) = k - 1 and N((1 + 1e-2) mu_{m,k}) = k on the five grids;
     A2: |mu_C - mu_{m,k}| <= e, e = |mu_C - mu_B| + |mu_C - mu_C'|, e <= 1e-3 mu_{m,k}.
(E2) i nu Z + (1/2)[J, Z] = i (nu -+ 1/2) Z for (a_o1, a_o2) ~ (1, +- i): a co-rotating half-integer number nu holds the
     lab numbers nu - 1/2 and nu + 1/2 (U(phi/2) turns the pair plane by half the angle).
(E3) On u = alpha rho, s = s0 (every other entry at the vacuum), alpha = sqrt(b0 / 2), b0 = delta / 2, kappa = 1,
     H = K = 0: z^H H_nu z = 4 pi kappa alpha^2 sum_{o,+-} int rho (|c'|^2 + (nu +- 1/2)^2 / rho^2 |c|^2) d rho
     (the boundary term vanishes), z^H G_nu z = 2 pi sum_{o,+-} int rho |c|^2 d rho: the discrete values of the block are
     2 kappa alpha^2 times those of (E1) at m = nu -+ 1/2, each once for the time and once for the director.
     With H = 1 the pin adds per entry (p, o) at each Gauss point 4 H (lambda_p - d_p) / (lambda_p - lambda_o).
(E4) M(rho, phi) = U(phi/2) ( Mt(rho) + a Re[Z(rho) e^{i nu phi}] ) U(phi/2)^T,
     R(a) = (dE(a) + dE(-a)) / (mu a^2 ||v||_G^2),  dE(a) = E(M) - E|_{a = 0},
     E = sum_{k,q} W_q L_k rho_kq (2 pi / 64) sum_phi [ kappa ||[d_rho M, d_phi M / rho]||_F^2 + K F_A2 + H sum_a
     (lambda_(a) - d_a)^2 ],  d = (0, delta, 1, g);  ||v||_G^2 = pi sum_k A_k sum_e F_e |Z_ke|^2 (A_k the lumped area,
     F_e the Frobenius weight of entry e). Amplitudes a_j = 10^(-2 - j/2) b(rho*) / ||Z(rho*)||_inf, j = 0 to 10.
     MET: two adjacent amplitudes with |R - 1| <= 1e-4; NOT MET: not MET, and two adjacent amplitudes with
     |R_j - R_j+1| <= 1e-4 whose mean lies more than 1e-3 from 1; NO PLATEAU otherwise.
     B-i-1's values: the complex values k = 1 to 5 by bisect_value to 1e-13, each between two fixed brackets: below
     it the midpoint of the shift set between the next lower distinct known value and it (half the lowest known value
     for the lowest), times (1 - sqrt(2) 1e-4); above it the midpoint to the next distinct known value, times
     (1 + sqrt(3) 1e-4); so no bracket and no bisection point is placed on a known value.
     C-6: sha256 of every file under research/checkpoints/m5_70/ and of the scripts m5_70_*.py, m5_68_*.py with their
     bytecode and numba cache entries, before the first control and after the last process; met when the two listings
     are identical, the failing input fails, and the caches lie under the run folder at both listings.
(E5) K2(v) / ||v||_G^2 = sum_E sigma_E f_E = 1 - 2 (f_a3 + f_m03),  K1(v) / ||v||_G^2 = 1  (POSITIVE at >= 0.5,
     NEGATIVE at <= -0.5, MIXED between).
(E6) K x'' = -H_nu x, x = v e^{gamma t}: gamma^2 = -v^H H_nu v / v^H K v (a reading, printed only).
(K1) (1/2) tr(Mdot Mdot);  (K2) (1/2) tr(eta Mdot eta Mdot) = (1/2) sum_{i,j} eta_i eta_j Mdot_ij^2,
     eta = diag(-1, 1, 1, 1) on (time, pair, pair, director).

EQUATION-TO-CODE MAP
--------------------
    (E1), the zeros two ways, A1 and A2, C-1             zeros_two_ways, check_A, count_no_schur, control_C1
    (E1) by the tridiagonal count (the reference of B (i)) tri_coeffs, _tri_count, tri_value, tri_vector
    (E2), the entry map, the lab rotation, C-5           entry_matrices, rot_half, control_C5
    (E3) and B-i-1, B-i-2 (the closed-form node blocks)  bi_background, bi_reference, bi1_unit, closed_blocks,
                                                         bi2_unit, check_Bi, control_C2
    (E4), the independent evaluation and its word         density, dphi_spectral, lab_change, gnorm2, amp_ladder,
                                                         word_iii, energy_read, single_valued
    B (iii) on one stored background                     run_biii (read_vector)
    C-3 (a) to (e)                                       control_C3 (c3a, c3b, c3c, c3d, c3e)
    (E5), (K1), (K2), C-4, the norm print                e5, control_C4, norm_print
    C-6 (the listings)                                   listing_of, run_listing
    the words of section 6, the prints of 5 and 7        make_words
    the summary                                          summary_from_words

MODES
-----
    python3 -I m5_73_checks.py --selftest words|eval|toyA|toyBi|toyBiii|controls|c6|frozen
    python3 -I m5_73_checks.py --listing 1|2 --out DIR
    python3 -I m5_73_checks.py --control C-1|C-2|C-3|C-4|C-5 --try N --out DIR
    python3 -I m5_73_checks.py --serial --out DIR          (A, B (i) and the norm print, in that order)
    python3 -I m5_73_checks.py --biii KEY_gGRID --out DIR  (B (iii) on one stored background)
    python3 -I m5_73_checks.py --words --out DIR
    python3 -I m5_73_checks.py --summary WORDS_JSON --out FILE
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if HERE.parent.name == "scripts_frozen":
    KDIR = HERE.parent.parent
else:
    KDIR = HERE.parent / "checkpoints" / "m5_73" / "run"
RDIR = KDIR.parents[2]
_CACHE = KDIR / "cache"


def _own_dirs():
    """caches, bytecode and temporary files under the run folder, set before any import of the read's modules and
    again after it (the read's module sets its own)"""
    os.environ["NUMBA_CACHE_DIR"] = str(_CACHE / "numba")
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(_CACHE / "pycache")
    (_CACHE / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(_CACHE / "tmp")
    tempfile.tempdir = str(_CACHE / "tmp")


_own_dirs()
sys.path.insert(0, str(HERE))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

import m5_70_hessian as HX  # noqa: E402
import m5_70_regular as REG  # noqa: E402
import m5_70_radial as RD  # noqa: E402

_own_dirs()

M570 = Path(os.environ.get("M573_M570", str(RDIR / "checkpoints" / "m5_70" / "run_h")))
M570_LIST = Path(os.environ.get("M573_M570_LIST", str(RDIR / "checkpoints" / "m5_70")))
SCRIPTS_DIR = RDIR / "scripts"


def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


SCRIPT_SHA = _sha_file(Path(__file__).resolve())


def _identity():
    f = HERE / "IDENTITY.txt"
    return f.read_text().strip() if HERE.parent.name == "scripts_frozen" and f.exists() else None


RUN_IDENTITY = _identity()


def verify_frozen():
    """at the start of every item and control: every file of the frozen set against its manifest, no script outside
    it, the identity against the manifest's hash; a difference is a code fault. Returns the identity, or 'not frozen'
    (a selftest run from the scripts folder)."""
    if HERE.parent.name != "scripts_frozen":
        return "not frozen"
    hs = json.loads((HERE / "hashes.json").read_text())["hashes"]
    for name, h in hs.items():
        if _sha_file(HERE / name) != h:
            raise RuntimeError(f"the frozen file {name} differs from its manifest")
    extra = [x.name for x in HERE.glob("*.py") if x.name not in hs]
    if extra:
        raise RuntimeError(f"scripts outside the manifest: {extra}")
    ident = hashlib.sha256(json.dumps(sorted(hs.items())).encode()).hexdigest()
    if ident != RUN_IDENTITY:
        raise RuntimeError("the identity differs from the manifest's hash")
    return ident


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if np.isfinite(x) else str(x)
    if isinstance(x, complex):
        return [x.real, x.imag]
    return x


def write_json(path, d):
    """atomic: a temporary file renamed over the target"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(jsonable(d), indent=1) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def stamp(d):
    d["script_sha256"] = SCRIPT_SHA
    d["identity"] = RUN_IDENTITY
    return d


class Stop:
    why = None


class Cut(Exception):
    """the wall cap or a signal: the item ends, writes its result, and what was not read is CUT"""


def _on_term(signum, frame):  # noqa: ARG001
    Stop.why = "stopped by a signal"


def _on_term_raise(signum, frame):  # noqa: ARG001
    Stop.why = "stopped by a signal"
    raise Cut(Stop.why)


def deadline():
    v = os.environ.get("M573_DEADLINE")
    return float(v) if v else float("inf")


def stop_reason():
    if Stop.why:
        return Stop.why
    if time.time() >= deadline():
        return "past the wall cap"
    return None


# ============================================================================= constants of the plan
GRID_ORDER = HX.GRID_ORDER                        # A, B, C, Bp, Cp
KEYS = HX.KEYS                                    # (label, key, reading, eps_div, K, delta)
LABEL = {k[1]: k[0] for k in KEYS}
COUPLED = [k[1] for k in KEYS if k[4] > 0]
ZERO = [k[1] for k in KEYS if k[4] == 0]
NUS_ALL = [k + 0.5 for k in range(12)]            # 1/2 to 23/2 (B (i))
NUS_OBJ = [k + 0.5 for k in range(1, 12)]         # 3/2 to 23/2 (the object)
ANTI = (6, 7, 8, 9)                               # a13, a23, a01, a02
NPHI = 64
AMP_J = 11
BAR_R = 1e-4
BAR_AWAY = 1e-3
WINDOW = 1e-8
BAR_CONTENT = 1e-6
A1_MARGIN = 1e-2
A2_CAP = 1e-3
BI_VAL_BAR = 1e-8
BI_BLOCK_BAR = 1e-12
DELTA_BI = 0.03
AUTHOR = {(0.5, 1): 0.15421, (1.5, 1): 0.31548, (1.5, 2): 0.93248, (3.5, 1): 0.76299}
A_VALUES = ((0.5, 1), (1.5, 1), (1.5, 2), (3.5, 1))
G_PAIR_DIR = "pair-director (a13, a23)"
G_PAIR_TIME = "pair-time (a01, a02)"
G_M03 = "m03"


def bid_of(nu):
    return f"h{int(round(2 * nu))}"


def nu_str(nu):
    return f"{int(round(2 * nu))}/2"


# ============================================================================= the entry map and the lab frame
_PAIRS = {2: (1, 2), 3: (0, 0), 4: (3, 3), 5: (0, 3), 6: (1, 3), 7: (2, 3), 8: (0, 1), 9: (0, 2)}


def entry_matrices():
    """the ten entries as symmetric 4 x 4 matrices (index 0 the time, 1 and 2 the pair plane, 3 the director):
    s on the pair diagonal, u = (+1, -1) on it, v, e0, e3, m03, a13, a23, a01, a02"""
    E = np.zeros((10, 4, 4))
    E[0, 1, 1] = E[0, 2, 2] = 1.0
    E[1, 1, 1], E[1, 2, 2] = 1.0, -1.0
    for e, (i, j) in _PAIRS.items():
        E[e, i, j] = E[e, j, i] = 1.0
    return E


EMAT = entry_matrices()
FROB = np.einsum("eij,eij->e", EMAT, EMAT)
_gx, _gw = np.polynomial.legendre.leggauss(6)
GX = 0.5 * (_gx + 1.0)
GW = 0.5 * _gw


def lumped(r):
    """the lumped area weight of a node: int rho phi_k d rho over its two elements"""
    g = np.zeros(len(r))
    L = np.diff(r)
    g[:-1] += L * (r[:-1] / 3.0 + r[1:] / 6.0)
    g[1:] += L * (r[:-1] / 6.0 + r[1:] / 3.0)
    return g


def rot_half(phi, lab=True):
    """U(phi/2): the rotation of the pair plane (indices 1, 2) by half the angle; lab = False: the identity (C-3 (a)'s
    failing input)"""
    phi = np.asarray(phi, float)
    U = np.zeros(phi.shape + (4, 4))
    U[..., 0, 0] = U[..., 3, 3] = 1.0
    if lab:
        c, s = np.cos(phi / 2.0), np.sin(phi / 2.0)
        U[..., 1, 1], U[..., 1, 2], U[..., 2, 1], U[..., 2, 2] = c, -s, s, c
    else:
        U[..., 1, 1] = U[..., 2, 2] = 1.0
    return U


def dphi_spectral(F, nphi):
    """d/dphi of angle samples F (..., nphi, 4, 4) on the axis -3, the Nyquist mode dropped"""
    Fh = np.fft.rfft(F, axis=-3)
    k = 1j * np.arange(Fh.shape[-3])
    if nphi % 2 == 0:
        k[-1] = 0.0
    return np.fft.irfft(Fh * k[:, None, None], n=nphi, axis=-3)


def _sym(A):
    return 0.5 * (A + np.swapaxes(A, -1, -2))


def prm_of(cfg):
    """the parameters of the density from a configuration of the energy rows: kappa, H, K, eps, the time slot, d"""
    K = float(cfg.get("K") or 0.0)
    if K != 0.0 and cfg.get("reading") != "A2":
        raise ValueError("a coupled configuration that is not under the reading A2")
    return dict(kappa=float(cfg["kappa"]), H=float(cfg["H"]), K=K, eps=float(cfg.get("eps") or 0.0),
                t0=float(cfg["t0"]), d=np.array([0.0, float(cfg["delta"]), 1.0, float(cfg["g"])]))


def density(M, Dr, Df, prm, wfun=None):
    """IE-G's density per sample: kappa ||[Dr, Df]||_F^2 + H sum_a (lambda_(a) - d_a)^2 (eigvalsh, ascending) +
    K F_A2 (eig_dens of m5_70_regular)"""
    C = Dr @ Df - Df @ Dr
    f = prm["kappa"] * np.einsum("...ij,...ij->...", C, C)
    if prm["H"] != 0.0:
        lam = np.linalg.eigvalsh(M)
        f = f + prm["H"] * np.sum((lam - prm["d"]) ** 2, axis=-1)
    if prm["K"] != 0.0:
        f = f + prm["K"] * REG.eig_dens(M, [Dr, Df], prm["eps"], "A2", need_grad=False, wfun=wfun)
    return f


def lab_change(r, X10, prm, nu, ents, Z, amps, nphi=NPHI, chunk=160, lab=True):
    """(E4): for each amplitude a in amps, dE(a) = sum over elements, the six Gauss points and the angle samples of
    w (f(M0 + a P) - f(M0)), the change taken per sample against the unperturbed sample. Mt and Z linear on each
    element, d_rho from the element's slope, d_phi by the spectral derivative of the lab samples. Z (N, len(ents))
    complex nodal amplitudes. Elements where Z is exactly zero at both nodes change nothing and are skipped."""
    r = np.asarray(r, float)
    X10 = np.asarray(X10, float)
    Z = np.asarray(Z, complex)
    amps = np.asarray(amps, float)
    phi = 2.0 * np.pi * np.arange(nphi) / nphi
    U = rot_half(phi, lab)
    Ut = np.swapaxes(U, -1, -2)
    eiv = np.exp(1j * nu * phi)
    E16 = EMAT[list(ents)].reshape(len(ents), 16)
    base = np.diag([prm["t0"], 0.0, 0.0, 1.0])
    out = np.zeros(len(amps))
    act = np.nonzero(np.any(Z[:-1] != 0, axis=1) | np.any(Z[1:] != 0, axis=1))[0]
    for c0 in range(0, len(act), chunk):
        why = stop_reason()
        if why:
            raise Cut(why)
        ks = act[c0:c0 + chunk]
        L = r[ks + 1] - r[ks]
        n = len(ks)
        for q in range(6):
            t = GX[q]
            rho = r[ks] + t * L
            w = GW[q] * L * rho * (2.0 * np.pi / nphi)
            x = (1.0 - t) * X10[ks] + t * X10[ks + 1]
            xa = (X10[ks + 1] - X10[ks]) / L[:, None]
            Mt = np.einsum("ke,eij->kij", x, EMAT) + base
            At = np.einsum("ke,eij->kij", xa, EMAT)
            Zt = (1.0 - t) * Z[ks] + t * Z[ks + 1]
            Zp = (Z[ks + 1] - Z[ks]) / L[:, None]
            P = ((Zt @ E16)[:, None, :] * eiv[None, :, None]).real.reshape(n, nphi, 4, 4)
            Pd = ((Zp @ E16)[:, None, :] * eiv[None, :, None]).real.reshape(n, nphi, 4, 4)
            rr = rho[:, None, None, None]
            M0 = _sym(U @ Mt[:, None] @ Ut)
            Dr0 = _sym(U @ At[:, None] @ Ut)
            Df0 = _sym(dphi_spectral(M0, nphi) / rr)
            Pl = _sym(U @ P @ Ut)
            Prl = _sym(U @ Pd @ Ut)
            Pfl = _sym(dphi_spectral(Pl, nphi) / rr)
            f0 = density(M0, Dr0, Df0, prm)
            for ia, a in enumerate(amps):
                f = density(M0 + a * Pl, Dr0 + a * Prl, Df0 + a * Pfl, prm)
                out[ia] += float(np.sum(w[:, None] * (f - f0)))
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("an energy change that is not finite")
    return out


def gnorm2(r, ents, Z):
    """||v||_G^2 from its definition: pi times the lumped area times the Frobenius weight, complex amplitudes"""
    return float(np.pi * np.sum(lumped(r)[:, None] * FROB[list(ents)][None, :] * np.abs(Z) ** 2))


def amp_ladder(Z, X10):
    """a_j = 10^(-2 - j/2) b(rho*) / ||Z(rho*)||_inf, rho* the node of the vector's largest entry, b = u there"""
    amp = np.max(np.abs(Z), axis=1)
    ks = int(np.argmax(amp))
    b = float(X10[ks, 1])
    if not (b > 0 and amp[ks] > 0 and np.isfinite(b)):
        raise ValueError("the ladder's scale is not positive at the vector's largest entry")
    a = np.array([10.0 ** (-2.0 - j / 2.0) * b / amp[ks] for j in range(AMP_J)])
    return a, dict(node=ks, b=b, z_inf=float(amp[ks]))


def word_iii(R):
    """B (iii)'s word per vector on the ratios R at the ladder's amplitudes (adjacent = half a decade apart)"""
    R = [float(x) for x in R]
    if not all(np.isfinite(R)):
        raise FloatingPointError("a ratio that is not finite")
    for i in range(len(R) - 1):
        if abs(R[i] - 1.0) <= BAR_R and abs(R[i + 1] - 1.0) <= BAR_R:
            return "MET"
    for i in range(len(R) - 1):
        if abs(R[i] - R[i + 1]) <= BAR_R and abs(0.5 * (R[i] + R[i + 1]) - 1.0) > BAR_AWAY:
            return "NOT MET"
    return "NO PLATEAU"


def energy_read(r, X10, prm, nu, Z, quad, lab=True, prm_eval=None):
    """R(a) of (E4) on the ladder: quad = mu ||v||_G^2 (or the closed-form quadratic form z^H H z)"""
    a, lad = amp_ladder(Z, X10)
    dE = lab_change(r, X10, prm_eval or prm, nu, ANTI, Z, np.concatenate([a, -a]), lab=lab)
    R = (dE[:AMP_J] + dE[AMP_J:]) / (quad * a ** 2)
    if not np.all(np.isfinite(R)):
        raise FloatingPointError("a ratio that is not finite")
    return dict(amps=a, ladder=lad, dE_plus=dE[:AMP_J], dE_minus=dE[AMP_J:], R=R, word=word_iii(R))


def single_valued(Z, ents, nu):
    """the lab perturbation at phi = 2 pi against phi = 0 at every node, over its largest entry"""
    E = EMAT[list(ents)]
    p0 = np.einsum("ke,eij->kij", Z, E).real
    U2 = rot_half(np.array(2.0 * np.pi))
    p2 = U2 @ np.einsum("ke,eij->kij", Z * np.exp(2j * np.pi * nu), E).real @ U2.T
    return float(np.max(np.abs(p2 - p0)) / max(float(np.max(np.abs(p0))), 1e-300))


# ============================================================================= the tridiagonal reference of (E1)
def tri_coeffs(r, ell, pot=None):
    """-Laplacian + pot^2 / rho^2 (pot = ell unless given), linear elements, six Gauss points, lumped area; the axis
    free at ell = 0 only, the wall held: the diagonal a, the off-diagonal b, the weights g"""
    pot = ell if pot is None else pot
    r = np.asarray(r, float)
    L = np.diff(r)
    T = GX[None, :]
    rho = r[:-1, None] + T * L[:, None]
    w = GW[None, :] * L[:, None] * rho
    p = pot * pot / rho ** 2
    k00 = np.sum(w * (1.0 / L[:, None] ** 2 + p * (1 - T) ** 2), axis=1)
    k11 = np.sum(w * (1.0 / L[:, None] ** 2 + p * T ** 2), axis=1)
    k01 = np.sum(w * (-1.0 / L[:, None] ** 2 + p * (1 - T) * T), axis=1)
    N = len(r)
    a = np.zeros(N)
    a[:-1] += k00
    a[1:] += k11
    g = lumped(r)
    lo = 0 if ell == 0 else 1
    return a[lo:N - 1].copy(), k01[lo:N - 2].copy(), g[lo:N - 1].copy()


@njit(cache=True)
def _tri_count(a, b, g, sig):
    n = 0
    p = 1.0
    for k in range(a.shape[0]):
        d = a[k] - sig * g[k]
        if k > 0:
            d -= b[k - 1] * b[k - 1] / p
        if d < 0:
            n += 1
        p = d
    return n


def tri_value(a, b, g, k=1, lo=0.0, hi=None, rtol=1e-13, maxit=400):
    """the k-th value by bisection on the tridiagonal count, to rtol of the value"""
    if hi is None:
        hi = 1.0
        while _tri_count(a, b, g, hi) < k:
            hi *= 2.0
    for _ in range(maxit):
        if hi - lo <= rtol * abs(hi):
            break
        mid = 0.5 * (lo + hi)
        if _tri_count(a, b, g, mid) >= k:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def tri_vector(a, b, g, mu, seed=1, iters=2):
    """the state of the tridiagonal problem at the value mu by inverse iteration (banded solve)"""
    from scipy.linalg import solve_banded
    n = len(a)
    sig = mu * (1.0 - 1e-10)
    ab = np.zeros((3, n))
    ab[0, 1:] = b
    ab[1] = a - sig * g
    ab[2, :-1] = b
    y = np.random.default_rng(seed).normal(size=n)
    for _ in range(iters):
        y = solve_banded((1, 1), ab, g * y)
        y = y / np.sqrt(np.sum(g * y * y))
    return y


# ============================================================================= check A
def zeros_two_ways(dps=50):
    """the zeros j_{m,k} of A by mpmath's besseljzero and by the elementary forms (k pi; tan x = x; the spherical
    Bessel function of order 3), in dps digits"""
    import mpmath as mp
    mp.mp.dps = dps
    out = {}
    for m, k in A_VALUES:
        jb = mp.besseljzero(mp.mpf(m), k)
        if m == 0.5:
            je = k * mp.pi
        elif m == 1.5:
            je = mp.findroot(lambda x: mp.sin(x) - x * mp.cos(x), {1: 4.4934, 2: 7.7253}[k])
        else:
            je = mp.findroot(lambda x: (15 / x ** 3 - 6 / x) * mp.sin(x) - (15 / x ** 2 - 1) * mp.cos(x), 6.9879)
        out[(m, k)] = dict(besseljzero=mp.nstr(jb, 45), elementary=mp.nstr(je, 45), diff=float(abs(jb - je)),
                           mu=float((jb / 8) ** 2), mu_str=mp.nstr((jb / 8) ** 2, 20))
    return out


def count_no_schur(bm, sigma):
    """F-A2: the count without the Schur update (each node block alone)"""
    n = 0
    for k in range(bm["D"].shape[0]):
        A = bm["D"][k] - sigma * np.diag(bm["G"][k])
        n += int(np.sum(np.linalg.eigvalsh(0.5 * (A + np.conj(A.T))) < 0))
    return 2 * n if bm["cplx"] else n


def _V0(x):
    return 0.0 * x


def a_counts(grids, exact, order=lambda m: m, counter=None):
    """A1's counts on every grid: at (1 -+ 1e-2) mu_{m,k}, k - 1 and k due"""
    out = {}
    for g, r in grids.items():
        rows = []
        for (m, k) in A_VALUES:
            bm = HX.scalar_blocks(r, order(m), _V0)
            mu = exact[(m, k)]["mu"]
            row = dict(m=m, k=k)
            for side, f, due in (("below", 1 - A1_MARGIN, k - 1), ("above", 1 + A1_MARGIN, k)):
                if counter is None:
                    c, sg = HX.count(bm, f * mu)
                else:
                    c, sg = counter(bm, f * mu), False
                row[side] = dict(count=int(c), singular=bool(sg), due=due)
            row["ok"] = all(row[s]["count"] == row[s]["due"] and not row[s]["singular"] for s in ("below", "above"))
            rows.append(row)
        out[g] = dict(rows=rows, a1=all(x["ok"] for x in rows))
    return out


def value_wide_mp(bm, kk=1, lo=-1e4, hi=10.0, rtol=HX.VAL_RTOL, maxc=200):
    """value_wide's bisection with the count in 40 digits (count_mp)"""
    import mpmath as mp
    mp.mp.dps = 40
    used = 0
    for _ in range(maxc):
        if hi - lo <= rtol * max(min(abs(lo), abs(hi)), 1e-300):
            break
        mid = 0.5 * (lo + hi)
        used += 1
        if HX.count_mp(bm, mid, mp) >= kk:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), used


def check_A(grids, cname="C", bname="B", cpname="Cp", exact=None, with_mp=True):
    """check A: the counts (A1), the values by value_wide on every grid and A2 on C against B and C'; printed: the
    relative errors, the author's numbers, C's float64 bisection against 40 digits"""
    exact = exact or zeros_two_ways()
    counts = a_counts(grids, exact)
    vals = {}
    for (m, k) in A_VALUES:
        row = dict(m=m, k=k, exact=exact[(m, k)]["mu"], exact_str=exact[(m, k)]["mu_str"], author=AUTHOR[(m, k)])
        row["exact_minus_author"] = row["exact"] - row["author"]
        row["grids"] = {}
        for g, r in grids.items():
            v = HX.value_wide(HX.scalar_blocks(r, m, _V0), kk=k)
            row["grids"][g] = dict(value=v, rel=v / row["exact"] - 1.0)
        muC, muB, muCp = (row["grids"][x]["value"] for x in (cname, bname, cpname))
        e = abs(muC - muB) + abs(muC - muCp)
        row["a2"] = dict(e=e, e_rel=e / row["exact"], inside=bool(abs(muC - row["exact"]) <= e),
                         capped=bool(e <= A2_CAP * row["exact"]))
        row["a2"]["ok"] = row["a2"]["inside"] and row["a2"]["capped"]
        if with_mp:
            v64 = row["grids"][cname]["value"]
            vmp, used = value_wide_mp(HX.scalar_blocks(grids[cname], m, _V0), kk=k)
            row["mp40"] = dict(value=vmp, counts=used, rel=abs(v64 / vmp - 1.0))
        vals[f"{m}_{k}"] = row
    a1 = all(counts[g]["a1"] for g in grids)
    a2 = all(v["a2"]["ok"] for v in vals.values())
    return dict(counts=counts, values=vals, A1=a1, A2=a2, word="MET" if (a1 and a2) else "NOT MET")


def control_C1(grids, exact=None):
    """C-1: the zeros by two derivations within 1e-40; F-A1 (order m - 1/2) and F-A2 (no Schur update) fail A1 on
    every grid"""
    exact = exact or zeros_two_ways()
    zero_ok = all(v["diff"] <= 1e-40 for v in exact.values())
    fa1 = a_counts(grids, exact, order=lambda m: m - 0.5)
    fa2 = a_counts(grids, exact, counter=count_no_schur)
    f1 = all(not fa1[g]["a1"] for g in grids)
    f2 = all(not fa2[g]["a1"] for g in grids)
    return dict(zeros={f"{m}_{k}": v for (m, k), v in exact.items()}, zeros_ok=zero_ok, F_A1=fa1, F_A2=fa2,
                F_A1_fails_every_grid=f1, F_A2_fails_every_grid=f2, met=bool(zero_ok and f1 and f2))


# ============================================================================= check B (i)
def bi_background(r, delta=DELTA_BI):
    """u = alpha rho, s = s0 = b0, every other entry at its vacuum value"""
    b0 = delta / 2.0
    alpha = np.sqrt(b0 / 2.0)
    X = np.zeros((len(r), 10))
    X[:, 0] = b0
    X[:, 1] = alpha * np.asarray(r)
    return X, dict(alpha=alpha, s0=b0, b0=b0, delta=delta)


def bi_cfgs(delta=DELTA_BI):
    cfg1 = RD.cfg70("EC", delta)                 # kappa = 1, H = 1, K = 0
    cfg0 = dict(cfg1, H=0.0)                     # the quartic alone
    if cfg1["kappa"] != 1.0 or cfg1["H"] != 1.0 or cfg1["K"] != 0.0:
        raise ValueError("the configuration of B (i) is not kappa = 1, H = 1, K = 0")
    return cfg0, cfg1


def bi_reference(r, nu, c2, nvals=7, sq=False):
    """the known values of B-i-1 (complex, with multiplicity: each scalar value once for the time and once for the
    director), the shift set and the counts due there (real directions: 4 sum_l n_l(sigma / 2 kappa alpha^2)).
    sq: the reference's failing input, ell^2 replaced by (ell + 1/2)^2."""
    tri = {}
    vals = {}
    for ell in (nu - 0.5, nu + 0.5):
        tri[ell] = tri_coeffs(r, ell, pot=(ell + 0.5) if sq else None)
        vals[ell] = [tri_value(*tri[ell], k=k) for k in range(1, nvals + 1)]
    known = np.sort(np.array([c2 * v for ell in vals for v in vals[ell] for _ in (0, 1)]))
    twelfth = known[11]
    uk = np.unique(known[known <= twelfth])
    mids = 0.5 * (uk[:-1] + uk[1:])
    geo = np.geomspace(0.5 * known[0], twelfth, 25)
    cand = np.concatenate([mids, geo])
    keep = np.min(np.abs(cand[:, None] / known[None, :] - 1.0), axis=1) > 1e-6
    sig = np.unique(cand[keep])
    due = [int(4 * sum(_tri_count(*tri[ell], s / c2) for ell in tri)) for s in sig]
    return dict(known=known, shifts=sig, due=due, scalar=vals, distinct=uk)


NUDGE_LO = 1.0 - np.sqrt(2.0) * 1e-4
NUDGE_HI = 1.0 + np.sqrt(3.0) * 1e-4
BI_K = (1, 2, 3, 4, 5)


def bi_bracket(ref, kk):
    """the fixed bracket of the kk-th complex value: the shift-set midpoints on either side of it (half the lowest
    known value below the lowest), nudged by the irrational factors NUDGE_LO and NUDGE_HI"""
    uk = ref["distinct"]
    v = ref["known"][kk - 1]
    i = int(np.argmin(np.abs(uk - v)))
    lo = 0.5 * (uk[i - 1] + uk[i]) if i > 0 else 0.5 * uk[0]
    hi = 0.5 * (uk[i] + uk[i + 1])
    return lo * NUDGE_LO, hi * NUDGE_HI


def _coupling(D, C):
    """the largest entry coupling the pair-to-director with the pair-to-time entries, over the largest entry, on the
    reduced node blocks off the axis node (whose rows are the axis combinations, not the entries)"""
    D, C = D[1:], C[1:]
    big = max(float(np.max(np.abs(D))), float(np.max(np.abs(C))) if C.size else 0.0)
    cpl = max(float(np.max(np.abs(D[:, :2, 2:]))), float(np.max(np.abs(D[:, 2:, :2]))),
              float(np.max(np.abs(C[:, :2, 2:]))) if C.size else 0.0,
              float(np.max(np.abs(C[:, 2:, :2]))) if C.size else 0.0)
    return cpl / big


def bi1_unit(hs0, r, nu, ref, Kc=None, hold_axis=False):
    """B-i-1 at one number on one grid: the counts at the shift set and the complex values k = 1 to 5 (bisect_value to
    1e-13, each in its fixed bracket) against 2 kappa alpha^2 times the reference; met only when all five lie within
    the bar; the subsets k = 1, 2, 3 (with multiplicity) and k = 1, 3, 5 (the three lowest distinct) stated apart"""
    Kc = HX.kc_matrix() if Kc is None else Kc
    N = len(r)
    if hold_axis:
        z = (np.zeros((N, 4, 4), complex), np.zeros((N - 1, 4, 4), complex))
        bm = HX.block_matrices_extra(hs0, r, ANTI, nu, True, z, Kc=Kc, hold_axis=True)
    else:
        bm = HX.block_matrices(hs0, r, ANTI, nu, True, Kc=Kc)
    counts, flags = [], []
    for s in ref["shifts"]:
        c, sg = HX.count(bm, s)
        counts.append(int(c))
        flags.append(bool(sg))
    known = ref["known"]
    vals = []
    for kk in BI_K:
        lo, hi = bi_bracket(ref, kk)
        v, used, note = HX.bisect_value(bm, kk, lo, hi, None, None, rtol=1e-13, maxc=400)
        vals.append(dict(k=kk, value=v, note=note, known=float(known[kk - 1]), bracket=[lo, hi],
                         rel=(abs(v / known[kk - 1] - 1.0) if v is not None else None)))
    counts_equal = all(c == d for c, d in zip(counts, ref["due"]))
    flagged = any(flags)
    within = {x["k"]: bool(x["rel"] is not None and x["rel"] <= BI_VAL_BAR) for x in vals}
    values_ok = all(within.values())
    subsets = dict(k_1_2_3=all(within[k] for k in (1, 2, 3)), k_1_3_5=all(within[k] for k in (1, 3, 5)))
    mism = [dict(shift=float(s), count=c, due=d) for s, c, d, f in zip(ref["shifts"], counts, ref["due"], flags)
            if c != d and not f]
    return dict(n_shifts=len(counts), counts_equal=counts_equal, count_mismatches=mism[:6], singular=flagged,
                values=vals, values_ok=values_ok, value_subsets=subsets, axis_combinations=int(bm["k0"]),
                coupling=_coupling(bm["D"], bm["C"]),
                met=bool(counts_equal and values_ok and not flagged),
                counts_miss=bool(len(mism) > 0))


def closed_blocks(r, nu, geo, kappa, H, t0, d):
    """B-i-2's closed form (E3) with the pin, node blocks (N, 4, 4) and coupling blocks (N - 1, 4, 4) in the entry
    basis (a13, a23, a01, a02), before the axis reduction, the boundary term of (E3) left out (it cancels between
    elements): per element and Gauss point, pi W L rho times 4 kappa alpha^2 (phi_i' phi_j' I + phi_i phi_j Q / rho^2)
    on each outside pair, Q = (i nu + Jh)^H (i nu + Jh), Jh (a_o1, a_o2) = (1/2)(-a_o2, a_o1), plus phi_i phi_j V_e,
    V_e = 4 H (lambda_p - d_p) / (lambda_p - lambda_o)"""
    r = np.asarray(r, float)
    N = len(r)
    L = np.diff(r)
    al, s0 = geo["alpha"], geo["s0"]
    Jh = np.array([[0.0, -0.5], [0.5, 0.0]])
    Kn = 1j * nu * np.eye(2) + Jh
    Q2 = np.conj(Kn.T) @ Kn
    D = np.zeros((N, 4, 4), complex)
    C = np.zeros((N - 1, 4, 4), complex)
    for q in range(6):
        t = GX[q]
        rho = r[:-1] + t * L
        w = np.pi * GW[q] * L * rho
        u = al * rho
        lam_up, lam_lo = s0 + u, s0 - u            # pair index 1 (target delta), pair index 2 (target 0)
        Vd = np.stack([4 * H * (lam_up - d[1]) / (lam_up - 1.0), 4 * H * (lam_lo - d[0]) / (lam_lo - 1.0),
                       4 * H * (lam_up - d[1]) / (lam_up - t0), 4 * H * (lam_lo - d[0]) / (lam_lo - t0)], axis=1)
        ph = (1.0 - t, t)
        dph = (-1.0 / L, 1.0 / L)
        for i in range(2):
            for j in range(2):
                blk = np.zeros((N - 1, 4, 4), complex)
                quart = 4 * kappa * al ** 2 * (dph[i][:, None, None] * dph[j][:, None, None] * np.eye(2)[None]
                                                + ph[i] * ph[j] * Q2[None] / rho[:, None, None] ** 2)
                blk[:, :2, :2] += quart
                blk[:, 2:, 2:] += quart
                blk += ph[i] * ph[j] * Vd[:, :, None] * np.eye(4)[None]
                blk *= w[:, None, None]
                if i == 0 and j == 0:
                    D[:-1] += blk
                elif i == 1 and j == 1:
                    D[1:] += blk
                elif i == 0 and j == 1:
                    C += blk
    return D, C


def bi2_unit(hs1, r, nu, geo, prm, Kc=None):
    """B-i-2 at one number on one grid: every free node block (the nodes off the axis and the wall) and every
    coupling block within 1e-12 of its largest closed-form entry, the axis node block after the reduction likewise"""
    Kc = HX.kc_matrix() if Kc is None else Kc
    N = len(r)
    D = np.zeros((N, 4, 4), complex)
    C = np.zeros((N - 1, 4, 4), complex)
    rc = HX._assemble(hs1["h"], np.ascontiguousarray(r, float), np.ascontiguousarray(hs1["sel"], np.int64),
                      np.array(ANTI, np.int64), float(nu), True, np.ascontiguousarray(Kc), D, C)
    if rc != 0:
        raise ValueError("the local Hessians lack an input the block needs")
    Dn, Cn = closed_blocks(r, nu, geo, prm["kappa"], prm["H"], prm["t0"], prm["d"])
    sD = np.max(np.abs(Dn), axis=(1, 2))
    devD = np.max(np.abs(D - Dn), axis=(1, 2)) / sD
    sC = np.max(np.abs(Cn), axis=(1, 2))
    devC = np.max(np.abs(C - Cn), axis=(1, 2)) / sC
    red = HX._reduce(D, C, r, ANTI, nu, True, Kc)
    redn = HX._reduce(Dn, Cn, r, ANTI, nu, True, HX.kc_matrix())
    devA = float(np.max(np.abs(red["D"][0] - redn["D"][0])) / np.max(np.abs(redn["D"][0])))
    nodes = float(np.max(devD[1:N - 1]))
    coup = float(np.max(devC))
    return dict(node_dev=nodes, coupling_dev=coup, axis_dev_reduced=devA, axis_dev_unreduced=float(devD[0]),
                wall_dev_unreduced=float(devD[N - 1]), axis_judged=bool(nu == 0.5),
                axis_note="judged at 1/2; an identity at 3/2 and above",
                met=bool(nodes <= BI_BLOCK_BAR and coup <= BI_BLOCK_BAR and devA <= BI_BLOCK_BAR))


def check_Bi(grids, nus=NUS_ALL, cname="C", bname="B", cpname="Cp"):
    """B (i) on the given grids: B-i-1 (H = 0) and B-i-2 (H = 1) at every number; printed: the lowest values against
    the continuum values 2 kappa alpha^2 (j_{nu -+ 1/2, 1} / 8)^2 with the grids' spread, and the coupling entries"""
    import mpmath as mp
    cfg0, cfg1 = bi_cfgs()
    prm1 = prm_of(cfg1)
    out = dict(units={}, continuum={})
    for g, r in grids.items():
        X, geo = bi_background(r)
        c2 = 2.0 * cfg0["kappa"] * geo["alpha"] ** 2
        hs0 = HX.local_hessians(X, r, cfg0)
        hs1 = HX.local_hessians(X, r, cfg1)
        for nu in nus:
            ref = bi_reference(r, nu, c2)
            u1 = bi1_unit(hs0, r, nu, ref)
            u2 = bi2_unit(hs1, r, nu, geo, prm1)
            out["units"][f"{nu_str(nu)}|{g}"] = dict(nu=nu, grid=g, b_i_1=u1, b_i_2=u2,
                                                     lowest_known=float(ref["known"][0]))
        del hs0, hs1
    mp.mp.dps = 30
    geo = bi_background(np.array([0.0, 1.0]))[1]
    c2 = 2.0 * geo["alpha"] ** 2
    for nu in nus:
        cont = {}
        for ell in (nu - 0.5, nu + 0.5):
            cont[str(ell)] = c2 * float((mp.besseljzero(mp.mpf(ell), 1) / 8) ** 2)
        low = {g: out["units"][f"{nu_str(nu)}|{g}"]["b_i_1"]["values"][0]["value"] for g in grids}
        row = dict(continuum=cont, lowest=low)
        if all(x in grids for x in (cname, bname, cpname)) and all(low[x] is not None for x in (cname, bname, cpname)):
            e = abs(low[cname] - low[bname]) + abs(low[cname] - low[cpname])
            ex = min(cont.values())
            row.update(e=e, continuum_lowest=ex, inside=bool(abs(low[cname] - ex) <= e), e_rel=e / ex)
        out["continuum"][nu_str(nu)] = row
    u = out["units"].values()
    out["counts_ok"] = all(x["b_i_1"]["counts_equal"] and not x["b_i_1"]["singular"] for x in u)
    out["counts_miss"] = [k for k, x in out["units"].items() if x["b_i_1"]["counts_miss"]]
    out["flagged"] = [k for k, x in out["units"].items() if x["b_i_1"]["singular"]]
    out["values_miss"] = [k for k, x in out["units"].items() if not x["b_i_1"]["values_ok"]]
    out["blocks_miss"] = [k for k, x in out["units"].items() if not x["b_i_2"]["met"]]
    if out["counts_miss"] or out["blocks_miss"]:
        w = "NOT MET"
    elif out["flagged"] or out["values_miss"]:
        w = "NOT DECIDED"
    else:
        w = "MET"
    out["word"] = w
    return out


def control_C2(grids, nus=NUS_ALL, cname="C", bname="B", cpname="Cp"):
    """C-2: the new tridiagonal count against scalar_blocks and count within 1e-11 relative, and against
    (j_{l,1} / 8)^2 by A2's rule, at l = 0, 1, 2, 6, 12; the failing input l^2 -> (l + 1/2)^2 fails A2's rule; B (i)'s
    failing inputs (the co-rotation dropped, the axis held at 1/2) fail B-i-1 and B-i-2 at every number and grid"""
    import mpmath as mp
    mp.mp.dps = 30
    rows = []
    for ell in (0, 1, 2, 6, 12):
        ex = float((mp.besseljzero(ell, 1) / 8) ** 2)
        mu = {}
        rel = {}
        muf = {}
        for g, r in grids.items():
            a, b, gg = tri_coeffs(r, ell)
            mu[g] = tri_value(a, b, gg)
            v = HX.value_wide(HX.scalar_blocks(r, ell, _V0), kk=1, lo=0.0, hi=50.0, rtol=1e-13, maxc=400)
            rel[g] = abs(mu[g] / v - 1.0)
            muf[g] = tri_value(*tri_coeffs(r, ell, pot=ell + 0.5))
        e = abs(mu[cname] - mu[bname]) + abs(mu[cname] - mu[cpname])
        ef = abs(muf[cname] - muf[bname]) + abs(muf[cname] - muf[cpname])
        rows.append(dict(ell=ell, exact=ex, values=mu, rel_vs_scalar_blocks=rel, e=e, e_rel=e / ex,
                         a2_ok=bool(abs(mu[cname] - ex) <= e and e <= A2_CAP * ex),
                         fail_values=muf, fail_rel=muf[cname] / ex - 1.0,
                         fail_a2_ok=bool(abs(muf[cname] - ex) <= ef and ef <= A2_CAP * ex)))
    ref_ok = all(max(x["rel_vs_scalar_blocks"].values()) <= 1e-11 and x["a2_ok"] for x in rows)
    ref_fail_fails = all(not x["fail_a2_ok"] for x in rows)
    cfg0, cfg1 = bi_cfgs()
    prm1 = prm_of(cfg1)
    kc_off = HX.kc_matrix(1.0, 0.0)
    fails = {}
    for g, r in grids.items():
        X, geo = bi_background(r)
        c2 = 2.0 * geo["alpha"] ** 2
        hs0 = HX.local_hessians(X, r, cfg0)
        hs1 = HX.local_hessians(X, r, cfg1)
        for nu in nus:
            ref = bi_reference(r, nu, c2)
            f1 = bi1_unit(hs0, r, nu, ref, Kc=kc_off)
            f2 = bi2_unit(hs1, r, nu, geo, prm1, Kc=kc_off)
            d = dict(corot_b_i_1_met=f1["met"], corot_counts_equal=f1["counts_equal"],
                     corot_lowest_rel=f1["values"][0]["value"] / ref["known"][0] - 1.0
                     if f1["values"][0]["value"] is not None else None,
                     corot_b_i_2_met=f2["met"], corot_node_dev=f2["node_dev"])
            if nu == 0.5:
                fa = bi1_unit(hs0, r, nu, ref, hold_axis=True)
                d.update(axis_held_b_i_1_met=fa["met"], axis_held_counts_equal=fa["counts_equal"],
                         axis_held_lowest_rel=fa["values"][0]["value"] / ref["known"][0] - 1.0
                         if fa["values"][0]["value"] is not None else None)
            fails[f"{nu_str(nu)}|{g}"] = d
        del hs0, hs1
    corot1 = all(not d["corot_b_i_1_met"] for d in fails.values())
    corot2 = all(not d["corot_b_i_2_met"] for d in fails.values())
    axis = all(not d["axis_held_b_i_1_met"] for d in fails.values() if "axis_held_b_i_1_met" in d)
    return dict(reference=rows, reference_ok=ref_ok, reference_fail_fails=ref_fail_fails, bi_fails=fails,
                corot_fails_b_i_1=corot1, corot_fails_b_i_2=corot2, axis_held_fails_b_i_1=axis,
                met=bool(ref_ok and ref_fail_fails and corot1 and corot2 and axis))


# ============================================================================= the kinetic norm (E5)
def e5(fE, fail=False):
    """(E5) under (K2) and (K1) from the fractions f_E of a vector's weight; fail: the sign of (K2) on the
    pair-to-director group in place of the pair-to-time group (C-4's failing input)"""
    neg = {G_PAIR_DIR, G_M03} if fail else {G_PAIR_TIME, G_M03}
    k2 = float(sum((-1.0 if name in neg else 1.0) * float(f) for name, f in fE.items()))
    k1 = float(sum(float(f) for f in fE.values()))
    lab = "POSITIVE" if k2 >= 0.5 else ("NEGATIVE" if k2 <= -0.5 else "MIXED")
    return dict(K2=k2, K1=k1, label=lab)


C4_CASES = (("pure pair-to-time", {G_PAIR_DIR: 0.0, G_PAIR_TIME: 1.0}, -1.0, True),
            ("pure pair-to-director", {G_PAIR_DIR: 1.0, G_PAIR_TIME: 0.0}, 1.0, True),
            ("mixed 0.7 / 0.3", {G_PAIR_DIR: 0.7, G_PAIR_TIME: 0.3}, 0.4, True),
            ("integer number, f_u 0.8, f_m03 0.2", {"u (gap, radial)": 0.8, G_M03: 0.2}, 0.6, False))


def control_C4():
    rows = []
    for name, fE, due, half in C4_CASES:
        a = e5(fE)
        f = e5(fE, fail=True)
        rows.append(dict(case=name, K2=a["K2"], K1=a["K1"], due=due, ok=bool(abs(a["K2"] - due) <= 1e-12
                                                                              and abs(a["K1"] - 1.0) <= 1e-12),
                         fail_K2=f["K2"], half=half, fail_reversed=bool(not half or np.sign(f["K2"]) == -np.sign(due))))
    known = all(x["ok"] for x in rows)
    reversed_ = all(x["fail_reversed"] and abs(x["fail_K2"] - x["due"]) > 1e-12 for x in rows if x["half"])
    return dict(cases=rows, met=bool(known and reversed_), failing_input_reverses=bool(reversed_))


# ============================================================================= C-5: the statement of section 5
def control_C5():
    """the coefficients of kc_matrix on the ten entries against (1/2)[J, .] of the lab rotation written here; the
    read's entry map against this script's; axis_basis: two columns at nu = 1/2, (1, i) per outside index, none at
    3/2 to 23/2; failing input: axis_basis with the co-rotation dropped (no column at 1/2)"""
    Jg = (rot_half(np.array(1e-3)) - rot_half(np.array(-1e-3))) / 2e-3 * 2.0       # d U(theta) / d theta at 0
    Jg = np.round(Jg, 6)
    Gram = np.einsum("eij,fij->ef", EMAT, EMAT)
    kc_here = np.zeros((10, 10))
    for f in range(10):
        A = 0.5 * (Jg @ EMAT[f] - EMAT[f] @ Jg)
        coef = np.linalg.solve(Gram, np.einsum("eij,ij->e", EMAT, A))
        kc_here[:, f] = coef
    kc_read = HX.kc_matrix()
    kc_ok = bool(np.max(np.abs(kc_here - kc_read)) <= 1e-12)
    coeffs = dict(u_v=[float(kc_read[1, 2]), float(kc_read[2, 1])], a13_a23=[float(kc_read[6, 7]), float(kc_read[7, 6])],
                  a01_a02=[float(kc_read[8, 9]), float(kc_read[9, 8])])
    others_zero = bool(np.count_nonzero(kc_read) == 6)
    emap_ok = bool(np.array_equal(HX._entry_mats(), EMAT))
    P = HX.axis_basis(ANTI, 0.5, kc_read)
    cols = int(P.shape[1])
    shape_ok = cols == 2
    for j in range(cols):
        c = P[:, j]
        pd, pt = c[:2], c[2:]
        ok_d = np.max(np.abs(pd)) > 1e-12 and np.max(np.abs(pt)) <= 1e-12 and abs(pd[1] - 1j * pd[0]) <= 1e-12 * abs(pd[0])
        ok_t = np.max(np.abs(pt)) > 1e-12 and np.max(np.abs(pd)) <= 1e-12 and abs(pt[1] - 1j * pt[0]) <= 1e-12 * abs(pt[0])
        shape_ok = shape_ok and bool(ok_d or ok_t)
    none_above = {nu_str(nu): int(HX.axis_basis(ANTI, nu, kc_read).shape[1]) for nu in NUS_OBJ}
    fail_cols = int(HX.axis_basis(ANTI, 0.5, HX.kc_matrix(1.0, 0.0)).shape[1])
    met = kc_ok and others_zero and emap_ok and shape_ok and all(v == 0 for v in none_above.values())
    return dict(kc_against_lab_rotation=kc_ok, coefficients=coeffs, only_six_nonzero=others_zero, entry_map_equal=emap_ok,
                axis_columns_half=cols, axis_columns=np.round(P, 12).astype(str).tolist(), axis_shape_1_i=shape_ok,
                axis_columns_3_2_to_23_2=none_above, fail_axis_columns_no_corotation=fail_cols,
                met=bool(met and fail_cols == 0))


# ============================================================================= C-3
def c3a(grids, nus=(1.5, 11.5)):
    """the quartic: on B (i)'s background (kappa = 1, H = K = 0), the vector of the reference's lowest state at
    l = nu - 1/2 on the time entries, x = c (1, i) / sqrt 2, against 2 kappa alpha^2 times the reference value, by the
    rule of B (iii); failing input: the lab rotation removed"""
    cfg0, _ = bi_cfgs()
    prm = prm_of(cfg0)
    rows = []
    for g, r in grids.items():
        X, geo = bi_background(r)
        c2 = 2.0 * geo["alpha"] ** 2
        N = len(r)
        for nu in nus:
            a, b, gg = tri_coeffs(r, nu - 0.5)
            mu_s = tri_value(a, b, gg)
            y = tri_vector(a, b, gg, mu_s)
            c = np.zeros(N)
            c[N - 1 - len(y):N - 1] = y
            Z = np.zeros((N, 4), complex)
            Z[:, 2] = c / np.sqrt(2.0)
            Z[:, 3] = 1j * c / np.sqrt(2.0)
            Z = Z / np.sqrt(gnorm2(r, ANTI, Z))
            mu = c2 * mu_s
            g2 = gnorm2(r, ANTI, Z)
            ok = energy_read(r, X, prm, nu, Z, mu * g2)
            bad = energy_read(r, X, prm, nu, Z, mu * g2, lab=False)
            rows.append(dict(grid=g, nu=nu, mu=mu, R=ok["R"], word=ok["word"], fail_R=bad["R"], fail_word=bad["word"]))
    return dict(rows=rows, met=all(x["word"] == "MET" for x in rows),
                fail_fails=all(x["fail_word"] != "MET" for x in rows))


def c3b():
    rng = np.random.default_rng(3)
    Zr = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
    half = {nu_str(nu): single_valued(Zr, ANTI, nu) for nu in (0.5, 1.5, 11.5)}
    fail = {str(nu): single_valued(Zr, ANTI, nu) for nu in (2.0,)}
    return dict(half=half, fail_integer=fail, met=all(v <= 1e-12 for v in half.values()),
                fail_fails=all(v > 1e-12 for v in fail.values()))


def _mp_A2(M, Ds, eps):
    """(18) as eig_dens writes it, in 40 digits: sum_i sum_P [ (x_p + x_q)^2 / 2 + w(Delta_P) (x_q - x_p)^2 / 2 ]"""
    import mpmath as mp
    Mm = mp.matrix(M.tolist())
    E, V = mp.eigsy(Mm)
    idx = sorted(range(4), key=lambda i: E[i])
    lam = [E[i] for i in idx]
    vs = [V[:, i] for i in idx]
    e4 = mp.mpf(eps) ** 4
    F = mp.mpf(0)
    for D in Ds:
        Dm = mp.matrix(D.tolist())
        x = [(v.T * Dm * v)[0] for v in vs]
        for p, q in ((0, 1), (2, 3)):
            dl = lam[q] - lam[p]
            w = dl ** 4 / (dl ** 4 + e4)
            F += (x[p] + x[q]) ** 2 / 2 + w * (x[q] - x[p]) ** 2 / 2
    return F


def c3d(bs=(1e-2, 1e-4, 1e-6, 1e-8, 1e-10), deltas=(0.03, 0.003), seed=11):
    """the regular term's float64 path (eig_dens) against (18) in 40 digits: the per-sample change
    S = F(M + aP) + F(M - aP) - 2 F(M) at sector points with the weak half-gap b, at the absolute amplitudes 1e-2,
    1e-4, 1e-6 and on B (iii)'s scaled ladder (a times the largest entry at 1e-2, 10^-4.5, 1e-7 of b); every point
    within 1e-7 of the 40-digit change plus 1e3 round-off units of one sample (eps64 |F|); failing input: w = 1"""
    import mpmath as mp
    mp.mp.dps = 40
    rng = np.random.default_rng(seed)
    e64 = np.finfo(float).eps
    rows = []
    for delta in deltas:
        eps = delta / 10.0
        for b in bs:
            for kind, scales in (("absolute", (1e-2, 1e-4, 1e-6)), ("ladder", (1e-2, 10 ** -4.5, 1e-7))):
                for sc in scales:
                    x = np.zeros(10)
                    x[0], x[1] = delta / 2.0 + 1e-3, b
                    M = np.einsum("e,eij->ij", x, EMAT) + np.diag([3.0, 0.0, 0.0, 1.0])
                    dr = np.einsum("e,eij->ij", np.array([0.02, 0.087, 0, 0.003, -0.002, 0, 0, 0, 0, 0]), EMAT)
                    df = np.einsum("e,eij->ij", np.array([0, 0, 0.087, 0, 0, 0, 0, 0, 0, 0.0]), EMAT)
                    z = rng.normal(size=4)
                    P = np.einsum("e,eij->ij", z, EMAT[6:10])
                    Pr = np.einsum("e,eij->ij", rng.normal(size=4), EMAT[6:10])
                    Pf = np.einsum("e,eij->ij", rng.normal(size=4), EMAT[6:10])
                    a = sc if kind == "absolute" else sc * b / np.max(np.abs(z))

                    def Ff(s, wf=None):
                        return float(REG.eig_dens(M + s * P, [dr + s * Pr, df + s * Pf], eps, "A2", need_grad=False,
                                                  wfun=wf))

                    def Fm(s):
                        return _mp_A2(M + s * P, [dr + s * Pr, df + s * Pf], eps)
                    S64 = (Ff(a) - Ff(0.0)) + (Ff(-a) - Ff(0.0))
                    F0 = Fm(0.0)
                    Smp = float((Fm(a) - F0) + (Fm(-a) - F0))
                    one = lambda D: np.ones_like(D)  # noqa: E731
                    Sf = (Ff(a, one) - Ff(0.0, one)) + (Ff(-a, one) - Ff(0.0, one))
                    unit = e64 * abs(float(F0))
                    bound = 1e-7 * abs(Smp) + 1e3 * unit
                    rows.append(dict(delta=delta, b=b, kind=kind, scale=sc, a=a, S40=Smp, err_units=abs(S64 - Smp) / unit,
                                     within=bool(abs(S64 - Smp) <= bound), defect_1e6_units=1e-6 * abs(Smp) / unit,
                                     fail_units=abs(Sf - Smp) / unit, fail_outside=bool(abs(Sf - Smp) > bound),
                                     b_le_10eps=bool(b <= 10 * eps)))
    met = all(x["within"] for x in rows)
    ff = all(x["fail_outside"] for x in rows if x["kind"] == "absolute" and x["b_le_10eps"])
    return dict(rows=rows, met=met, fail_fails=ff, worst_err_units=max(x["err_units"] for x in rows), points=len(rows))


def c3e(grids, nus=(1.5, 11.5), seed=5):
    """the pin: on B (i)'s background at kappa = 1, H = 1, K = 0, a smooth vector held at the axis and the wall, on
    B (iii)'s ladder, against the quadratic form of B-i-2's closed-form blocks, by the rule of B (iii); failing input:
    the targets d in reverse order in the pin"""
    _, cfg1 = bi_cfgs()
    prm = prm_of(cfg1)
    prm_f = dict(prm, d=prm["d"][::-1].copy())
    rng = np.random.default_rng(seed)
    rows = []
    for g, r in grids.items():
        X, geo = bi_background(r)
        for nu in nus:
            c = rng.normal(size=4) + 1j * rng.normal(size=4)
            prof = (r / 0.2) * np.exp(-(r / 0.3) ** 2)
            Z = prof[:, None] * c[None, :]
            Z[0] = 0.0
            Z[-1] = 0.0
            Z = Z / np.sqrt(gnorm2(r, ANTI, Z))
            Dn, Cn = closed_blocks(r, nu, geo, prm["kappa"], prm["H"], prm["t0"], prm["d"])
            q = np.einsum("ki,kij,kj->", np.conj(Z), Dn, Z)
            q += 2.0 * np.einsum("ki,kij,kj->", np.conj(Z[:-1]), Cn, Z[1:]).real
            q = float(np.real(q))
            ok = energy_read(r, X, prm, nu, Z, q)
            bad = energy_read(r, X, prm, nu, Z, q, prm_eval=prm_f)
            rows.append(dict(grid=g, nu=nu, quotient=q, R=ok["R"], word=ok["word"], fail_R=bad["R"],
                             fail_word=bad["word"]))
    return dict(rows=rows, met=all(x["word"] == "MET" for x in rows),
                fail_fails=all(x["fail_word"] != "MET" for x in rows))


def lowest_values(bm, n=2, lo=-1e4, hi=10.0, rtol=HX.VAL_RTOL):
    """the n lowest complex values of a block by bisection on the count (bisect_value) over a wide bracket"""
    out = []
    for kk in range(1, n + 1):
        v, used, note = HX.bisect_value(bm, kk, lo, hi, None, None, rtol=rtol, maxc=200)
        out.append(dict(k=kk, value=v, note=note))
    return out


def c3c_toy_failing(r=None):
    """C-3 (c)'s failing input on a toy: the vector of the correct block (the closed form at zero coupling, 400 radii
    from 1e-6) reads MET"""
    r = np.concatenate([[0.0], np.geomspace(1e-6, 8.0, 400)]) if r is None else r
    cfg = RD.cfg70("EC", 0.03)
    prm = prm_of(cfg)
    X = HX.closed_X10(r, 0.03)
    hs = HX.local_hessians(X, r, cfg)
    bm = HX.block_matrices(hs, r, ANTI, 1.5, True)
    v = lowest_values(bm, 1)[0]["value"]
    z = HX.inverse_vector(bm, v)
    Z = np.zeros((len(r), 4), complex)
    Z[:z.shape[0]] = z
    er = energy_read(r, X, prm, 1.5, Z, v * gnorm2(r, ANTI, Z))
    return dict(mu=v, R=er["R"], word=er["word"])


def load_background(key, grid):
    """a stored continued background of the read: its end file, the profile (allow_pickle False) and its hash against
    the end file's continuation.profile_sha256"""
    d = M570 / "backgrounds" / f"H_{key}_g{grid}"
    end = read_json(d / "end.json")
    prof = d / "profile_continued.npz"
    sha = _sha_file(prof)
    due = (end.get("continuation") or {}).get("profile_sha256")
    out = dict(dir=str(d.name), end=end, r=None, X=None, sha=sha, sha_due=due, sha_ok=bool(sha == due))
    if out["sha_ok"]:
        with np.load(prof, allow_pickle=False) as z:
            out["r"] = np.array(z["r"], float)
            out["X"] = np.array(z["X"], float)
    return out


def c3c(key="E-A2-e10-K0.051-d0.03", grid="C", nu=1.5):
    """B (iii)'s failing input: on H-2 at 3/2 on C, the block assembled with the co-rotation term dropped on the four
    entries, its two lowest values and vectors, through the same evaluation: each must read NOT MET"""
    bg = load_background(key, grid)
    if not bg["sha_ok"]:
        return dict(met=False, reason="the profile's hash differs from its end file")
    cfg = bg["end"]["cfg"]
    prm = prm_of(cfg)
    r, X = bg["r"], bg["X"]
    hs = HX.local_hessians(X, r, cfg)
    bm = HX.block_matrices(hs, r, ANTI, nu, True, Kc=HX.kc_matrix(1.0, 0.0))
    del hs
    rows = []
    for v in lowest_values(bm, 2):
        if v["value"] is None:
            rows.append(dict(k=v["k"], value=None, note=v["note"], word="NOT COMPUTED"))
            continue
        z = HX.inverse_vector(bm, v["value"])
        Z = np.zeros((len(r), 4), complex)
        Z[:z.shape[0]] = z
        er = energy_read(r, X, prm, nu, Z, v["value"] * gnorm2(r, ANTI, Z))
        rows.append(dict(k=v["k"], value=v["value"], R=er["R"], word=er["word"], ladder=er["ladder"]))
    return dict(background=bg["dir"], vectors=rows, met=all(x["word"] == "NOT MET" for x in rows))


def control_C3(toys, grid_a=None, stored=True):
    """C-3 (a) to (e); toys: the plan's toy grids ({'t400': ...} for (a), and the two of (e)); grid_a: the read's grid
    A (the run); stored: (c) on the stored background of H-2 (the run)"""
    ga = {} if grid_a is None else {"A": grid_a}
    a = c3a(dict({"t400": toys["t400"]}, **ga))
    b = c3b()
    d = c3d()
    e = c3e(dict({"t400": toys["t400"], "t1400": toys["t1400"]}, **ga))
    cfail = c3c_toy_failing(toys["t400"])
    c = c3c() if stored else dict(met=None, note="not run (toys only)")
    c["fail_input_correct_block_toy"] = cfail
    c["fail_fails"] = cfail["word"] == "MET"
    parts = dict(a=bool(a["met"] and a["fail_fails"]), b=bool(b["met"] and b["fail_fails"]),
                 c=bool(c["met"] is True and c["fail_fails"]), d=bool(d["met"] and d["fail_fails"]),
                 e=bool(e["met"] and e["fail_fails"]))
    return dict(a=a, b=b, c=c, d=d, e=e, parts=parts, met=all(parts.values()), e_met=parts["e"])


# ============================================================================= C-6: the listings
def listing_of(root, scripts_dir):
    """sha256 of every file under root and of the scripts m5_70_*.py, m5_68_*.py (and any bytecode or cache of them
    under the scripts' __pycache__)"""
    out = {}
    root = Path(root)
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out["m570/" + str(p.relative_to(root))] = _sha_file(p)
    sd = Path(scripts_dir)
    for pat in ("m5_70_*.py", "m5_68_*.py"):
        for p in sorted(sd.glob(pat)):
            out["scripts/" + p.name] = _sha_file(p)
    pc = sd / "__pycache__"
    if pc.exists():
        for p in sorted(pc.iterdir()):
            if p.name.startswith(("m5_70", "m5_68", "m5_73")):
                out["scripts/__pycache__/" + p.name] = _sha_file(p)
    return out


def cache_state():
    """the run's caches under K: numba's cache folder, no bytecode written, the temporary folder"""
    import numba
    cd = Path(str(numba.config.CACHE_DIR)).resolve() if numba.config.CACHE_DIR else None
    out = dict(numba_cache_dir_in_run=bool(cd is not None and KDIR.resolve() in cd.parents),
               dont_write_bytecode=bool(sys.dont_write_bytecode),
               tmp_in_run=bool(KDIR.resolve() in Path(tempfile.gettempdir()).resolve().parents))
    out["ok"] = all(out.values())
    return out


def c6_failing_input(work):
    """one byte changed in a file of a copied toy folder: the listings differ"""
    work = Path(work)
    if work.exists():
        shutil.rmtree(work)
    (work / "m570").mkdir(parents=True)
    (work / "scripts").mkdir()
    (work / "m570" / "a.json").write_text('{"x": 1}\n')
    (work / "m570" / "b.txt").write_text("toy\n")
    (work / "scripts" / "m5_70_toy.py").write_text("# toy\n")
    l1 = listing_of(work / "m570", work / "scripts")
    same = listing_of(work / "m570", work / "scripts") == l1
    with open(work / "m570" / "b.txt", "ab") as fh:
        fh.write(b" ")
    changed = listing_of(work / "m570", work / "scripts") != l1
    shutil.rmtree(work)
    return dict(unchanged_equal=same, one_byte_changed_differs=changed, fail_fails=bool(same and changed))


def _root_rel(root):
    try:
        return str(Path(root).resolve().relative_to(RDIR.resolve()))
    except ValueError:
        return "outside the research root: " + Path(root).name


def run_listing(n, out, allow_env=False):
    """one listing of C-6; the run's listing refuses an environment that redirects its root (M573_M570_LIST, used by
    the selftest only)"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = stamp(dict(item=f"C-6 listing {n}", code_fault=False, started_epoch=time.time()))
    try:
        if not allow_env and (os.environ.get("M573_M570_LIST") or os.environ.get("M573_M570")):
            raise RuntimeError("the root of C-6 is redirected by the environment (M573_M570_LIST or M573_M570): "
                               "refused outside the selftest")
        rec["identity_checked"] = verify_frozen()
        rec["root"] = _root_rel(M570_LIST)
        lst = listing_of(M570_LIST, SCRIPTS_DIR)
        write_json(out / f"listing_{n}_files.json", lst)
        rec.update(files=len(lst), digest=hashlib.sha256(json.dumps(sorted(lst.items())).encode()).hexdigest(),
                   cache=cache_state())
        if n == 1:
            rec["failing_input"] = c6_failing_input(KDIR / "cache" / "tmp" / "c6_toy")
        else:
            f1 = out / "listing_1_files.json"
            if not f1.exists():
                raise FileNotFoundError("the first listing is missing")
            l1 = read_json(f1)
            diff = sorted(set(l1) ^ set(lst)) + sorted(k for k in set(l1) & set(lst) if l1[k] != lst[k])
            c1 = (read_json(out / "listing_1.json").get("cache") or {}) if (out / "listing_1.json").exists() else {}
            rec.update(identical=bool(not diff), differences=diff[:50], n_differences=len(diff),
                       cache_ok_both=bool(c1.get("ok") and rec["cache"]["ok"]))
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-4000:])
    finally:
        rec["ended_epoch"] = time.time()
        write_json(out / f"listing_{n}.json", rec)
    return rec


# ============================================================================= B (iii) on one stored background
def biii_vectors(end, grid):
    """the vectors read on one background: on C every stored value below -1e-6 at 3/2 to 23/2; on B and C' the two
    lowest at 3/2 and 23/2"""
    nus = NUS_OBJ if grid == "C" else (1.5, 11.5)
    todo, absent = [], []
    for nu in nus:
        b = end["blocks"].get(bid_of(nu))
        below = ((b or {}).get("values") or {}).get("below") or []
        for v in below:
            if grid != "C" and v.get("k") not in (1, 2):
                continue
            if v.get("value") is None:
                absent.append(dict(nu=nu, k=v.get("k"), note=v.get("note") or "no value stored"))
                continue
            todo.append(dict(nu=nu, k=int(v["k"]), mu=float(v["value"]), content=v.get("content")))
    return todo, absent


def rq_block(bm, z):
    """the Rayleigh quotient of the assembled block (reduced coordinates) at the vector z"""
    x = np.array(z, complex)
    if bm["k0"]:
        x0 = np.linalg.lstsq(bm["P0"], z[0], rcond=None)[0]
        x[0] = 0.0
        x[0, :bm["k0"]] = x0
    else:
        x[0] = 0.0
    D, C, G = bm["D"], bm["C"], bm["G"]
    num = np.einsum("ki,kij,kj->", np.conj(x), D, x) + 2.0 * np.real(np.einsum("ki,kij,kj->", np.conj(x[:-1]), C, x[1:]))
    den = np.sum(G * np.abs(x) ** 2)
    return float(np.real(num) / den)


def content_matches(stored, new):
    if not stored:
        return False, "no stored content"
    if abs(stored["f_core"] - new["f_core"]) > BAR_CONTENT:
        return False, "f_core"
    if abs(stored["mean_radius"] / new["mean_radius"] - 1.0) > BAR_CONTENT:
        return False, "mean radius"
    for k, v in stored["f_E"].items():
        if k not in new["f_E"] or abs(v - new["f_E"][k]) > BAR_CONTENT:
            return False, f"f_E {k}"
    return True, None


def read_vector(bm, r, X, prm, v, grid, rho09):
    """one vector of B (iii): the value's window, the vector (inverse_vector, the read's seed), on C its content
    against the stored content, the energy along it (E4), and the prints"""
    nu, mu = v["nu"], v["mu"]
    rec = dict(nu=nu, number=nu_str(nu), k=v["k"], mu=mu)
    lo, hi = sorted((mu * (1.0 - WINDOW), mu * (1.0 + WINDOW)))
    c_lo, s_lo = HX.count(bm, lo)
    c_hi, s_hi = HX.count(bm, hi)
    rec["window"] = dict(lo=lo, hi=hi, counts=[c_lo, c_hi], singular=[s_lo, s_hi], diff=c_hi - c_lo)
    window_ok = (not s_lo) and (not s_hi) and (c_hi - c_lo == 2)
    z = HX.inverse_vector(bm, mu)
    cont = HX.vector_content(bm, z, rho09)
    rec["content_recomputed"] = cont
    rec["e5_recomputed"] = e5(cont["f_E"])
    content_ok, why = (True, None)
    if grid == "C":
        rec["content_stored"] = v.get("content")
        content_ok, why = content_matches(v.get("content"), cont)
        if v.get("content"):
            rec["e5_stored"] = e5(v["content"]["f_E"])
    N = len(r)
    Z = np.zeros((N, 4), complex)
    Z[:z.shape[0]] = z
    rec["single_valued"] = single_valued(Z, ANTI, nu)
    rec["rayleigh_block"] = rq_block(bm, z)
    rec["rayleigh_rel"] = rec["rayleigh_block"] / mu - 1.0
    if not window_ok:
        rec.update(word="NOT REPRODUCED", reason=f"the counts at mu (1 -+ 1e-8) differ by {c_hi - c_lo}"
                   + (" (a singular pivot)" if (s_lo or s_hi) else "") + ", not by 2")
        return rec
    if not content_ok:
        rec.update(word="NOT REPRODUCED", reason=f"the content differs from the stored content ({why})")
        return rec
    g2 = gnorm2(r, ANTI, Z)
    er = energy_read(r, X, prm, nu, Z, mu * g2)
    rec.update(g2=g2, amps=er["amps"], ladder=er["ladder"], dE_plus=er["dE_plus"], dE_minus=er["dE_minus"], R=er["R"],
               word=er["word"])
    return rec


def run_biii(bg_id, out):
    """B (iii) on one stored background (an item of the pool). It ALWAYS ends by writing out/result.json."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    key, grid = bg_id.rsplit("_g", 1)
    rec = stamp(dict(item=f"Biii {bg_id}", key=key, label=LABEL.get(key), grid=grid, coupled=key in COUPLED,
                     code_fault=False, complete=False, started_epoch=time.time(), vectors=[], absent=[], units={}))
    try:
        rec["identity_checked"] = verify_frozen()
        bg = load_background(key, grid)
        rec.update(background=bg["dir"], profile_sha256=bg["sha"], profile_sha256_due=bg["sha_due"], sha_ok=bg["sha_ok"])
        todo, absent = biii_vectors(bg["end"], grid)
        rec["absent"] = absent
        rec["planned"] = [dict(nu=v["nu"], k=v["k"], mu=v["mu"]) for v in todo]
        if not bg["sha_ok"]:
            for v in todo:
                rec["vectors"].append(dict(nu=v["nu"], number=nu_str(v["nu"]), k=v["k"], mu=v["mu"],
                                           word="NOT REPRODUCED", reason="the profile's hash differs from its end file"))
            rec["complete"] = True
            return rec
        cfg = bg["end"]["cfg"]
        prm = prm_of(cfg)
        rec["cfg"] = cfg
        r, X = bg["r"], bg["X"]
        rho09 = bg["end"]["rho_0.9"]
        hs = HX.local_hessians(X, r, cfg)
        cur_nu, bm = None, None
        for v in todo:
            why = stop_reason()
            if why:
                rec["vectors"].append(dict(nu=v["nu"], number=nu_str(v["nu"]), k=v["k"], mu=v["mu"], word="CUT",
                                           reason=why))
                continue
            if v["nu"] != cur_nu:
                bm = HX.block_matrices(hs, r, ANTI, v["nu"], True)
                cur_nu = v["nu"]
                rec["units"][nu_str(cur_nu)] = dict(coupling=_coupling(bm["D"], bm["C"]), axis_combinations=int(bm["k0"]))
            try:
                rec["vectors"].append(read_vector(bm, r, X, prm, v, grid, rho09))
            except Cut as c:
                rec["vectors"].append(dict(nu=v["nu"], number=nu_str(v["nu"]), k=v["k"], mu=v["mu"], word="CUT",
                                           reason=str(c)))
            write_json(out / "partial.json", rec)
        rec["complete"] = True
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-4000:])
    finally:
        rec["ended_epoch"] = time.time()
        rec["wall_s"] = rec["ended_epoch"] - rec["started_epoch"]
        write_json(out / "result.json", rec)
    return rec


# ============================================================================= the norm print (section 4)
def norm_print(keys=None):
    """(E5) under (K1) and (K2) for every vector whose content the end files on C hold, below and above the band, in
    every unit; the values below -1e-6 not bisected in the read, printed with the unit's count; per coupled key the
    POSITIVE vector of lowest value at 3/2 to 23/2"""
    keys = keys or [k[1] for k in KEYS]
    try:
        wsr = read_json(M570 / "words" / "words.json").get("units", {})
    except FileNotFoundError:
        wsr = {}
    rows, unbisected, per_key = [], [], {}
    for key in keys:
        end = read_json(M570 / "backgrounds" / f"H_{key}_gC" / "end.json")
        best = None
        for bid, b in end["blocks"].items():
            vals = b.get("values") or {}
            cs = b.get("counts") or []
            c_m6 = cs[len(HX.NEG) - 1] if cs else None
            sg_m6 = (b.get("singular") or [False] * len(HX.LADDER))[len(HX.NEG) - 1] if cs else None
            per = b.get("real_dirs_per_value", 2)
            for side in ("below", "above"):
                for v in vals.get(side) or []:
                    c = v.get("content")
                    row = dict(key=key, label=LABEL[key], block=bid, side=side, k=v.get("k"), value=v.get("value"))
                    if c and v.get("value") is not None:
                        row["e5"] = e5(c["f_E"])
                    else:
                        row["e5"] = None
                        row["note"] = v.get("note") or v.get("content_note") or "no content stored"
                    rows.append(row)
                    if (side == "below" and key in COUPLED and HX.is_half(bid) and bid != "h1" and row["e5"]
                            and row["e5"]["label"] == "POSITIVE"):
                        if best is None or row["value"] < best["value"]:
                            best = dict(row)
            if c_m6 is not None and not sg_m6:
                n_values = c_m6 // per
                stored = len([v for v in vals.get("below") or [] if v.get("value") is not None])
                if n_values > stored:
                    unbisected.append(dict(key=key, label=LABEL[key], block=bid, count_below_m6_real=c_m6,
                                           values_below=n_values, stored=stored,
                                           print=f"values {stored + 1} to {n_values}: no value or content stored"))
        if key in COUPLED:
            if best is not None:
                nu = int(best["block"][1:]) / 2.0
                lo = max([x for x in HX.NEG if x < best["value"]], default=None)
                hi = min([x for x in HX.NEG if x >= best["value"]], default=None)
                best.update(number=nu_str(nu), rung_bracket=[lo, hi],
                            sread_word=((wsr.get(key) or {}).get(best["block"]) or {}).get("word_sread"))
            per_key[key] = dict(label=LABEL[key], positive_lowest=best)
    return dict(rows=rows, unbisected=unbisected, per_key=per_key, n_ratios=sum(1 for x in rows if x["e5"]))


# ============================================================================= the serial items
def run_item(name, fn, out):
    """one item: ALWAYS ends by writing out/name/result.json"""
    d = Path(out) / name
    d.mkdir(parents=True, exist_ok=True)
    rec = stamp(dict(item=name, code_fault=False, started_epoch=time.time()))
    try:
        rec["identity_checked"] = verify_frozen()
        rec["result"] = fn()
    except Cut as c:
        rec.update(cut=str(c))
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-4000:])
    finally:
        rec["ended_epoch"] = time.time()
        write_json(d / "result.json", rec)
    return rec


def read_grids():
    return {g: HX.grid_r(g) for g in GRID_ORDER}


def toy_grids5():
    """toy five grids for the selftest (not the read's)"""
    t = lambda n, c: np.concatenate([[0.0], np.geomspace(c, 8.0, n)])  # noqa: E731
    return {"A": t(325, 1e-6), "B": t(650, 1e-6), "C": t(1300, 1e-6), "Bp": t(487, 1e-4), "Cp": t(975, 1e-4)}


def plan_toys():
    t = lambda n, c: np.concatenate([[0.0], np.geomspace(c, 8.0, n)])  # noqa: E731
    return {"t400": t(400, 1e-6), "t1400": t(1400, 1e-7)}


def run_serial(out, guards):
    """A (C-1 met), B (i) (C-2 met), the norm print (C-4 met), in that order, one process; a code fault stops it"""
    grids = read_grids()
    plan = [("A", guards.get("C-1"), lambda: check_A(grids)),
            ("Bi", guards.get("C-2"), lambda: check_Bi(grids)),
            ("norm", guards.get("C-4"), lambda: norm_print())]
    signal.signal(signal.SIGTERM, _on_term_raise)
    faulted = False
    for name, ok, fn in plan:
        if faulted or stop_reason():
            write_json(Path(out) / name / "result.json",
                       stamp(dict(item=name, code_fault=False, cut=stop_reason() or "a code fault or a cut before it",
                                  not_started="a code fault, the wall cap or a signal before it")))
            continue
        if not ok:
            write_json(Path(out) / name / "result.json",
                       stamp(dict(item=name, code_fault=False, not_started="its guarding control was not met")))
            continue
        rec = run_item(name, fn, out)
        faulted = faulted or rec["code_fault"] or bool(rec.get("cut"))


CONTROLS = ("C-1", "C-2", "C-3", "C-4", "C-5")


def run_control(cid, try_n, out, toy=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = stamp(dict(item=cid, try_n=try_n, toy=bool(toy), code_fault=False, started_epoch=time.time()))
    try:
        rec["identity_checked"] = verify_frozen()
        grids = toy_grids5() if toy else read_grids()
        if cid == "C-1":
            res = control_C1(grids)
        elif cid == "C-2":
            res = control_C2(grids)
        elif cid == "C-3":
            res = control_C3(plan_toys(), grid_a=None if toy else grids["A"], stored=not toy)
        elif cid == "C-4":
            res = control_C4()
        elif cid == "C-5":
            res = control_C5()
        else:
            raise ValueError(cid)
        rec["result"] = res
        rec["met"] = bool(res["met"])
        if cid == "C-3":
            rec["e_met"] = bool(res["e_met"])
            rec["parts"] = res["parts"]
    except Cut as c:
        rec.update(met=None, cut=str(c))
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, met=None, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-4000:])
    finally:
        rec["ended_epoch"] = time.time()
        write_json(out / "result.json", rec)
    return rec


# ============================================================================= the words (section 6), one function
def _control_states(kdir):
    st = {}
    for cid in CONTROLS:
        d = Path(kdir) / "items" / cid
        tries = []
        if d.exists():
            for t in sorted(d.glob("try_*/result.json"), key=lambda p: int(p.parent.name.split("_")[1])):
                rr = read_json(t)
                tries.append(dict(n=rr.get("try_n"), met=rr.get("met"), code_fault=rr.get("code_fault"),
                                  e_met=rr.get("e_met"), identity=rr.get("identity"), result=rr.get("result")))
        counted = [x for x in tries if not x["code_fault"] and x["met"] is not None]
        refused = counted[3:]                      # a try above three is refused: it gives no met
        counted = counted[:3]
        if cid == "C-3":
            for x in counted:                      # C-3 is met only when (a) to (e) are met at the same try
                x["met"] = bool(x["met"] and x.get("e_met") is not False)
        met = any(x["met"] for x in counted)
        last = next((x for x in reversed(counted) if x["met"]), counted[-1] if counted else None)
        st[cid] = dict(tries=len(counted), met=met, settled=met or len(counted) >= 3, last=last,
                       refused_tries=[x["n"] for x in refused])
    return st


def biii_expected_items():
    out = []
    for k in KEYS:
        for g in ("C", "B", "Cp"):
            out.append(f"{k[1]}_g{g}")
    return out


def make_words(kdir, expected_items=None):
    """the words of section 6 from the result files of the run, with the prints of sections 4, 5 and 7"""
    kdir = Path(kdir)
    items = kdir / "items"
    W = dict(notes=[])
    cs = _control_states(kdir)
    W["controls"] = {c: dict(tries=v["tries"], met=v["met"], settled=v["settled"], refused_tries=v["refused_tries"])
                     for c, v in cs.items()}
    W["controls"]["C-3"]["parts"] = (cs["C-3"]["last"] or {}).get("parts") or ((cs["C-3"]["last"] or {}).get("result")
                                                                              or {}).get("parts")
    l1 = items / "C-6" / "listing_1.json"
    l2 = items / "C-6" / "listing_2.json"
    c6 = dict(listing_1=l1.exists(), listing_2=l2.exists())
    if l1.exists():
        r1 = read_json(l1)
        c6["failing_input_fails"] = bool((r1.get("failing_input") or {}).get("fail_fails"))
        c6["cache_1"] = r1.get("cache")
    if l2.exists():
        r2 = read_json(l2)
        c6["identical"] = bool(r2.get("identical"))
        c6["differences"] = r2.get("differences")
        c6["cache_2"] = r2.get("cache")
    c6["cache_ok"] = bool((c6.get("cache_1") or {}).get("ok") and (c6.get("cache_2") or {}).get("ok"))
    c6["met"] = bool(c6.get("identical") and c6.get("failing_input_fails") and c6["cache_ok"])
    W["controls"]["C-6"] = c6
    faults = []

    def res(name):
        f = items / name / "result.json"
        if not f.exists():
            return None
        rr = read_json(f)
        if rr.get("code_fault"):
            faults.append(name)
        return rr

    # ---- A
    ra = res("A")
    if not cs["C-1"]["met"]:
        W["A"] = dict(word=None, why=f"C-1 not met after {cs['C-1']['tries']} tries")
    elif ra is None or ra.get("code_fault") or "result" not in ra:
        W["A"] = dict(word=None, why="check A unreadable (" + ("a code fault" if ra and ra.get("code_fault")
                                                                else "no result") + ")")
    else:
        W["A"] = dict(word=ra["result"]["word"], A1=ra["result"]["A1"], A2=ra["result"]["A2"])
    # ---- B (section 6's table): NOT MET from B (i)'s counts or node blocks, or a coupled vector NOT MET, with C-2
    # and C-3 met; with no NOT MET, anything missing at B (i) or a coupled item (a code fault named) reads NOT DECIDED;
    # the zero-coupling items enter no word (printed beside)
    bnd, bnm = [], []
    rb = res("Bi")
    bi_word = None
    if not cs["C-2"]["met"]:
        bnd.append(f"C-2 not met after {cs['C-2']['tries']} tries (no word from B)")
    if not cs["C-3"]["met"]:
        bnd.append(f"C-3 not met after {cs['C-3']['tries']} tries (no word from B)")
    if rb is None or "result" not in rb:
        bnd.append("B (i): " + ("a code fault (a check made unreadable by a code fault)" if rb and rb.get("code_fault")
                                else ("cut: " + str(rb.get("cut")) if rb and rb.get("cut") else "no result")))
    else:
        bi = rb["result"]
        bi_word = bi["word"]
        if bi["counts_miss"]:
            bnm.append("B (i) by its counts: " + ", ".join(bi["counts_miss"]))
        if bi["blocks_miss"]:
            bnm.append("B (i) by its node blocks: " + ", ".join(bi["blocks_miss"]))
        if bi["values_miss"]:
            bnd.append("B-i-1 missed on the values alone: " + ", ".join(bi["values_miss"]))
        if bi["flagged"]:
            bnd.append("B-i-1 with a singular pivot: " + ", ".join(bi["flagged"]))
    W["B_i"] = dict(word=bi_word)
    vec_rows = []
    zero_notes = []
    if items.exists():
        for it in (expected_items or biii_expected_items()):
            rr = res(f"Biii_{it}")
            key = it.rsplit("_g", 1)[0]
            coupled = key in COUPLED
            miss = None
            if rr is None:
                miss = "no result"
            elif rr.get("code_fault"):
                miss = "a code fault (a check made unreadable by a code fault)"
            elif not rr.get("complete"):
                miss = "not complete" + (f" ({rr.get('cut')})" if rr.get("cut") else "")
            if miss:
                (bnd if coupled else zero_notes).append(f"B (iii) {LABEL[key]} {it}: {miss}")
            if rr is None:
                continue
            for v in rr.get("vectors") or []:
                vec_rows.append(dict(item=it, key=key, label=LABEL[key], grid=rr.get("grid"), coupled=coupled,
                                     number=v.get("number"), k=v.get("k"), mu=v.get("mu"), word=v.get("word"),
                                     R=v.get("R"), reason=v.get("reason"), single_valued=v.get("single_valued"),
                                     rayleigh_rel=v.get("rayleigh_rel"),
                                     e5=(v.get("e5_stored") or v.get("e5_recomputed")),
                                     e5_source="stored" if v.get("e5_stored") else "recomputed"))
            done = {(v.get("nu"), v.get("k")) for v in rr.get("vectors") or []}
            for p in rr.get("planned") or []:
                if (p["nu"], p["k"]) not in done:
                    (bnd if coupled else zero_notes).append(
                        f"B (iii) {LABEL[key]} {it} number {nu_str(p['nu'])} value {p['k']}: not read")
        for v in vec_rows:
            tag = f"{v['label']} {v['grid']} number {v['number']} value {v['k']}"
            if not v["coupled"]:
                if v["word"] != "MET":
                    zero_notes.append(f"B (iii) {tag} {v['word']} (zero coupling: printed, no word)")
                continue
            if v["word"] == "NOT MET":
                bnm.append("B (iii) " + tag + " NOT MET")
            elif v["word"] != "MET":
                bnd.append(f"B (iii) {tag} {v['word']}" + (f" ({v['reason']})" if v.get("reason") else ""))
    bnm_eff = bnm
    guards_b = cs["C-2"]["met"] and cs["C-3"]["met"]
    if not guards_b:
        bw = None
    elif bnm:
        bw = "NOT MET"
    elif bnd:
        bw = "NOT DECIDED"
    else:
        bw = "MET"
    W["B_zero_coupling_notes"] = zero_notes
    W["B"] = dict(word=bw, not_met=bnm_eff, missing=bnd)
    W["B_iii_vectors"] = vec_rows
    W["B_iii_zero_coupling_words"] = [v for v in vec_rows if not v["coupled"]]
    # ---- the norm print
    rn = res("norm")
    W["norm"] = None
    if not cs["C-4"]["met"]:
        W["norm_note"] = "C-4 not met: the norm print's routine not confirmed"
    if rn is not None and "result" in rn:
        W["norm"] = dict(per_key=rn["result"]["per_key"], unbisected=rn["result"]["unbisected"],
                         n_ratios=rn["result"]["n_ratios"])
    # ---- section 5
    c5 = (cs["C-5"]["last"] or {}).get("result")
    sv_bad = [v for v in vec_rows if v.get("single_valued") is not None and v["single_valued"] > 1e-12]
    W["section5"] = dict(confirmed=bool(cs["C-5"]["met"] and not sv_bad),
                         note=None if (cs["C-5"]["met"] and not sv_bad) else "not confirmed against the code",
                         c5=c5, vectors_not_single_valued=[(v["item"], v["number"], v["k"]) for v in sv_bad])
    # ---- the word for the negative values
    a_w = W["A"]["word"]
    if not c6["met"]:
        reasons = []
        if not (c6["listing_1"] and c6["listing_2"]):
            reasons.append("a listing is missing")
        diffs = c6.get("differences") or []
        files = [x for x in diffs if not x.startswith("scripts/__pycache__/")]
        caches = [x for x in diffs if x.startswith("scripts/__pycache__/")]
        if files:
            reasons.append("a listed file changed (" + ", ".join(files[:5]) + "); the run's words are void until it is "
                           "restored to its hash")
        if caches:
            reasons.append("a bytecode or numba cache file written beside the tracked scripts (" + ", ".join(caches[:5])
                           + ")")
        if c6.get("listing_1") and c6.get("listing_2") and not c6["cache_ok"]:
            reasons.append("the run's caches not under the run folder at a listing (a cache or bytecode file written "
                           "outside the run folder)")
        if c6.get("listing_1") and not c6.get("failing_input_fails"):
            reasons.append("C-6's failing input did not fail")
        final = dict(word=None, why="C-6: " + "; ".join(reasons or ["not met"]))
    elif a_w == "MET" and bw == "MET" and not (W["norm"] and cs["C-4"]["met"]):
        final = dict(word="NOT DECIDED", missing=["the norm print (the sentence of SURVIVE BOTH): " +
                                                  ("C-4 not met" if not cs["C-4"]["met"] else "not run or unreadable")])
    elif a_w == "MET" and bw == "MET":
        sent = []
        if W["norm"]:
            for key in COUPLED:
                pk = W["norm"]["per_key"].get(key, {}).get("positive_lowest")
                if pk:
                    sent.append(f"{LABEL[key]}: nu = {pk['number']}, value {pk['k']}, {pk['value']:.7g}, the rungs "
                                f"({pk['rung_bracket'][0]:g}, {pk['rung_bracket'][1]:g})")
                else:
                    sent.append(f"{LABEL[key]}: no POSITIVE vector with a value below -1e-6 in a NEGATIVE unit "
                                f"(named, as the plan states)")
        final = dict(word="SURVIVE BOTH", per_key=sent,
                     kinetic_norm="the record's fact, known before the run, not a check that was met")
    elif bw == "NOT MET":
        final = dict(word="DO NOT SURVIVE", part=bnm_eff)
    else:
        miss = []
        if a_w is None:
            miss.append("A: " + W["A"].get("why", "no word"))
        elif a_w == "NOT MET":
            miss.append("A NOT MET (a note limited to the count)")
        if bw is None:
            miss.append("B: no word (" + "; ".join(bnd) + ")")
        elif bw == "NOT DECIDED":
            miss.append("B NOT DECIDED: " + "; ".join(bnd))
        final = dict(word="NOT DECIDED", missing=miss, a_not_met_note=bool(a_w == "NOT MET"))
    W["negative_values"] = final
    W["code_faults"] = faults
    # ---- section 7 (zero coupling)
    s7 = {}
    for nu in NUS_OBJ:
        rows = []
        for key in ZERO:
            vs = sorted([v for v in vec_rows if v["key"] == key and v["grid"] == "C" and v["number"] == nu_str(nu)],
                        key=lambda x: x["k"])[:2]
            for v in vs:
                desc = -(2 * nu - 1) ** 2 / (8 * nu ** 2)
                rows.append(dict(label=LABEL[key], k=v["k"], value=v["mu"], word=v["word"], R=v["R"],
                                 e5_K2=(v["e5"] or {}).get("K2"), description=desc,
                                 value_minus_description=(v["mu"] - desc) if v["mu"] is not None else None))
        s7[nu_str(nu)] = dict(values=rows)
    if rb is not None and "result" in rb:
        for nu in NUS_OBJ:
            s7[nu_str(nu)]["axis"] = rb["result"]["continuum"].get(nu_str(nu))
    W["section7"] = s7
    return W


def run_words(out, kdir=None):
    out = Path(out)
    rec = stamp(dict(item="words", code_fault=False, started_epoch=time.time()))
    try:
        rec["identity_checked"] = verify_frozen()
        rec["words"] = make_words(kdir or KDIR)
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-4000:])
    finally:
        rec["ended_epoch"] = time.time()
        write_json(out / "words.json", rec)
    return rec


_NO_TRACK = ("wall_s", "started_epoch", "ended_epoch", "cost", "traceback", "cache_1", "cache_2")


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in _NO_TRACK}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def summary_from_words(words_rec, frozen_hashes=None):
    """the tracked summary: the words, the prints, the controls' parts and the script hashes; no wall times"""
    w = _strip(words_rec.get("words") or {})
    return dict(task="M5.73", words=w, script_sha256=words_rec.get("script_sha256"), identity=words_rec.get("identity"),
                scripts=frozen_hashes)


# ============================================================================= selftests
def _synthetic_ok_R():
    return [1 - 1.2e-4, 1 - 1.2e-5, 1 + 2e-6, 1 + 3e-6, 1 + 2e-5, 1 + 3e-4, 1.01, 1.1, 2.0, 5.0, -3.0]


def selftest_words():
    """the per-vector rule and the words of section 6 on synthetic records, each with an input that must not reach
    the word"""
    fails = []
    # the per-vector rule (E4)
    cases = [("plateau near 1", _synthetic_ok_R(), "MET"),
             ("two top rungs alone", [1 - 1.2e-4, 1 - 1.2e-5, 0.9, 1.3, 0.2, 5, -1, 3, 0.5, 7, 9], "NO PLATEAU"),
             ("plateau at 0.6944", [0.69, 0.6944, 0.69441, 0.69442, 0.7, 1.2, 3, 0.1, 5, 6, 7], "NOT MET"),
             ("agree near 1 outside the bar", [1 + 5e-4, 1 + 5.5e-4, 1.2, 0.3, 4, 5, 6, 7, 8, 9, 10], "NO PLATEAU"),
             ("single rung within the bar", [1 + 5e-5, 1.3, 0.2, 1 - 5e-5, 0.4, 1.5, 7, 8, 9, 10, 11], "NO PLATEAU")]
    for name, R, due in cases:
        if word_iii(R) != due:
            fails.append(f"word_iii {name}: {word_iii(R)} != {due}")
    try:
        word_iii([1.0, float("nan")] + [1.0] * 9)
        fails.append("word_iii accepted a value that is not finite")
    except FloatingPointError:
        pass
    # the words of section 6 on synthetic result files
    root = KDIR / "selftest" / "words"

    def scenario(name, ctl=None, a="MET", bi=None, vec=None, vec2=None, zero_vec=None, c6_same=True, faults=(),
                 c3e=True, missing_item=None, norm=True, cache_ok=True, no_positive=False):
        d = root / name
        if d.exists():
            shutil.rmtree(d)
        ctl = ctl or {}
        for c in CONTROLS:
            tries = ctl.get(c, [True])
            for i, m in enumerate(tries, 1):
                rr = dict(item=c, try_n=i, met=m, code_fault=False, result=dict(met=m))
                if c == "C-3":
                    rr["e_met"] = c3e
                write_json(d / "items" / c / f"try_{i}" / "result.json", rr)
        write_json(d / "items" / "C-6" / "listing_1.json", dict(failing_input=dict(fail_fails=True),
                                                                cache=dict(ok=True)))
        write_json(d / "items" / "C-6" / "listing_2.json", dict(identical=c6_same, differences=[] if c6_same else ["m570/run_state.md"],
                                                                cache=dict(ok=cache_ok)))
        write_json(d / "items" / "A" / "result.json", dict(code_fault=False, result=dict(word=a, A1=a == "MET",
                                                                                         A2=a == "MET")))
        bi = bi or dict(word="MET", counts_miss=[], blocks_miss=[], values_miss=[], flagged=[], continuum={})
        if "Bi" in faults:
            write_json(d / "items" / "Bi" / "result.json", dict(code_fault=True, traceback="synthetic"))
        else:
            write_json(d / "items" / "Bi" / "result.json", dict(code_fault=False, result=bi))
        if norm:
            pk = {k: dict(label=LABEL[k], positive_lowest=dict(number="3/2", k=2, value=-1.0, rung_bracket=[-3, -1]))
                  for k in COUPLED}
            if no_positive:
                pk[COUPLED[0]]["positive_lowest"] = None
            write_json(d / "items" / "norm" / "result.json", dict(code_fault=False, result=dict(
                per_key=pk, unbisected=[], n_ratios=0)))
        items = []
        for tag, key, w in (("c1", COUPLED[0], vec), ("c2", COUPLED[1], vec2), ("z", ZERO[0], zero_vec)):
            it = f"{key}_gC"
            items.append(it)
            if tag == missing_item:
                continue
            if tag in faults:
                write_json(d / "items" / f"Biii_{it}" / "result.json", dict(
                    code_fault=True, complete=False, grid="C", planned=[dict(nu=1.5, k=1, mu=-1.0)], vectors=[]))
                continue
            write_json(d / "items" / f"Biii_{it}" / "result.json", dict(
                code_fault=False, complete=True, grid="C", planned=[dict(nu=1.5, k=1, mu=-1.0)],
                vectors=[dict(nu=1.5, number="3/2", k=1, mu=-1.0, word=w or "MET", R=[1.0] * 11, single_valued=0.0)]))
        return make_words(d, expected_items=items)

    BI_COUNTS = dict(word="NOT MET", counts_miss=["3/2|C"], blocks_miss=[], values_miss=[], flagged=[], continuum={})
    S = [("all met", {}, "SURVIVE BOTH"),
         ("B (iii) NOT MET", dict(vec="NOT MET"), "DO NOT SURVIVE"),
         ("zero coupling NOT MET only", dict(zero_vec="NOT MET"), "SURVIVE BOTH"),
         ("zero coupling NO PLATEAU", dict(zero_vec="NO PLATEAU"), "SURVIVE BOTH"),
         ("zero coupling NOT REPRODUCED", dict(zero_vec="NOT REPRODUCED"), "SURVIVE BOTH"),
         ("zero coupling code fault", dict(faults=("z",)), "SURVIVE BOTH"),
         ("zero coupling item missing", dict(missing_item="z"), "SURVIVE BOTH"),
         ("NO PLATEAU", dict(vec="NO PLATEAU"), "NOT DECIDED"),
         ("NOT REPRODUCED", dict(vec="NOT REPRODUCED"), "NOT DECIDED"),
         ("A NOT MET, B MET", dict(a="NOT MET"), "NOT DECIDED"),
         ("A NOT MET, B NOT MET", dict(a="NOT MET", vec="NOT MET"), "DO NOT SURVIVE"),
         ("C-1 not met after three", dict(ctl={"C-1": [False, False, False]}), "NOT DECIDED"),
         ("C-3 not met after three", dict(ctl={"C-3": [False, False, False]}, vec="NOT MET"), "NOT DECIDED"),
         ("C-2 not met, B (iii) NOT MET", dict(ctl={"C-2": [False, False, False]}, vec="NOT MET"), "NOT DECIDED"),
         ("C-3 (e) missed", dict(c3e=False), "NOT DECIDED"),
         ("C-3 (e) missed, a coupled NOT MET", dict(c3e=False, vec="NOT MET"), "NOT DECIDED"),
         ("B (i) counts miss", dict(bi=BI_COUNTS), "DO NOT SURVIVE"),
         ("B (i) values only", dict(bi=dict(word="NOT DECIDED", counts_miss=[], blocks_miss=[], values_miss=["1/2|C"],
                                            flagged=[], continuum={})), "NOT DECIDED"),
         ("a coupled code fault, no NOT MET", dict(faults=("c2",)), "NOT DECIDED"),
         ("a coupled code fault, NOT MET in another item", dict(faults=("c2",), vec="NOT MET"), "DO NOT SURVIVE"),
         ("B (i) code fault, no NOT MET", dict(faults=("Bi",)), "NOT DECIDED"),
         ("B (i) code fault, a coupled NOT MET", dict(faults=("Bi",), vec="NOT MET"), "DO NOT SURVIVE"),
         ("B (i) counts miss, a coupled code fault", dict(bi=BI_COUNTS, faults=("c2",)), "DO NOT SURVIVE"),
         ("a coupled item missing", dict(missing_item="c1"), "NOT DECIDED"),
         ("the norm print missing", dict(norm=False), "NOT DECIDED"),
         ("C-4 not met", dict(ctl={"C-4": [False, False, False]}), "NOT DECIDED"),
         ("a coupled key without a POSITIVE vector", dict(no_positive=True), "SURVIVE BOTH"),
         ("C-6 changed", dict(c6_same=False), None),
         ("C-6 cache outside the run", dict(cache_ok=False), None),
         ("met on the second try", dict(ctl={"C-2": [False, True]}), "SURVIVE BOTH"),
         ("met only at a fourth try", dict(ctl={"C-1": [False, False, False, True]}), "NOT DECIDED")]
    rows = []
    for name, kw, due in S:
        W = scenario(name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", ""), **kw)
        got = W["negative_values"]["word"]
        rows.append((name, got, due))
        if got != due:
            fails.append(f"words {name}: {got} != {due}")
        if name == "C-6 changed" and "a listed file changed" not in W["negative_values"]["why"]:
            fails.append("C-6's message for a changed file")
        if name == "C-6 cache outside the run" and ("outside the run folder" not in W["negative_values"]["why"]
                                                    or "a listed file changed" in W["negative_values"]["why"]):
            fails.append("C-6's message for a cache outside the run")
        if name == "a coupled key without a POSITIVE vector" and not any(
                LABEL[COUPLED[0]] in x and "named" in x for x in W["negative_values"].get("per_key", [])):
            fails.append("SURVIVE BOTH does not name the key without a POSITIVE vector")
    shutil.rmtree(root, ignore_errors=True)
    # (E5) and C-4
    c4 = control_C4()
    if not c4["met"]:
        fails.append("C-4 not met on its synthetic contents")
    if e5({G_PAIR_TIME: 1.0})["label"] != "NEGATIVE" or e5({G_PAIR_DIR: 1.0})["label"] != "POSITIVE":
        fails.append("e5 labels")
    if set(HX.ENT_GROUPS) != {"u (gap, radial)", "v (twist)", "s (trace)", "slots (e0, e3)", G_M03, G_PAIR_DIR,
                              G_PAIR_TIME}:
        fails.append("the group names of vector_content changed")
    return dict(part="words", fails=fails, scenarios=rows, c4=c4)


def _naive_change(r, X10, prm, nu, Z, a, nphi=NPHI):
    """a second evaluation of dE(a): per sample, the lab field by explicit cos/sin, d_phi analytic (the derivative
    of U(phi/2) and of e^{i nu phi} written out), no FFT, a scalar loop over samples"""
    out = 0.0
    E = EMAT[list(ANTI)]
    for k in range(len(r) - 1):
        if not (np.any(Z[k] != 0) or np.any(Z[k + 1] != 0)):
            continue
        L = r[k + 1] - r[k]
        for q in range(6):
            t = GX[q]
            rho = r[k] + t * L
            x = (1 - t) * X10[k] + t * X10[k + 1]
            xa = (X10[k + 1] - X10[k]) / L
            Mt = np.einsum("e,eij->ij", x, EMAT) + np.diag([prm["t0"], 0, 0, 1.0])
            At = np.einsum("e,eij->ij", xa, EMAT)
            Zt = (1 - t) * Z[k] + t * Z[k + 1]
            Zp = (Z[k + 1] - Z[k]) / L
            for p in range(nphi):
                ph = 2 * np.pi * p / nphi
                c, s = np.cos(ph / 2), np.sin(ph / 2)
                U = np.eye(4)
                U[1, 1], U[1, 2], U[2, 1], U[2, 2] = c, -s, s, c
                dU = np.zeros((4, 4))
                dU[1, 1], dU[1, 2], dU[2, 1], dU[2, 2] = -s / 2, -c / 2, c / 2, -s / 2
                ev = np.exp(1j * nu * ph)
                Pc = np.einsum("e,eij->ij", Zt * ev, E)
                P = Pc.real
                dP = (1j * nu * Pc).real
                Pd = np.einsum("e,eij->ij", Zp * ev, E).real

                def lab(MM, dMM):
                    M = U @ MM @ U.T
                    Df = (dU @ MM @ U.T + U @ MM @ dU.T + U @ dMM @ U.T) / rho
                    return M, Df
                M0, Df0 = lab(Mt, np.zeros((4, 4)))
                Dr0 = U @ At @ U.T
                M1, Df1 = lab(Mt + a * P, a * dP)
                Dr1 = U @ (At + a * Pd) @ U.T
                f0 = density(M0[None], Dr0[None], Df0[None], prm)[0]
                f1 = density(M1[None], Dr1[None], Df1[None], prm)[0]
                out += GW[q] * L * rho * (2 * np.pi / nphi) * (f1 - f0)
    return out


def selftest_eval():
    """the evaluation against a second evaluation (scalar loop, analytic d_phi) on a small constructed background,
    the lab frame, C-3 (b), C-3 (d) (40 digits), the read's block against the evaluation on a constructed toy"""
    fails = []
    rows = {}
    r = np.concatenate([[0.0], np.geomspace(1e-3, 8.0, 14)])
    cfg = RD.cfg70("E", 0.03, 0.051, "A2", 10)
    prm = prm_of(cfg)
    X = HX.closed_X10(r, 0.03)
    rng = np.random.default_rng(2)
    Z = (rng.normal(size=(len(r), 4)) + 1j * rng.normal(size=(len(r), 4))) * np.exp(-r)[:, None]
    Z[0] = 0
    Z[-1] = 0
    for nu in (1.5, 11.5):
        for a in (1e-2, 1e-4):
            v1 = lab_change(r, X, prm, nu, ANTI, Z, [a])[0]
            v2 = _naive_change(r, X, prm, nu, Z, a)
            rel = abs(v1 / v2 - 1)
            rows[f"{nu_str(nu)} a={a:g}"] = dict(vectorized=v1, second=v2, rel=rel)
            if rel > 1e-8:
                fails.append(f"evaluation against the second evaluation at {nu_str(nu)} a={a:g}: {rel:.2e}")
    # the evaluation against the read's assembled block on a constructed toy (closed form, zero coupling and A2)
    rt = np.concatenate([[0.0], np.geomspace(1e-6, 8.0, 200)])
    Xt = HX.closed_X10(rt, 0.03)
    blk = {}
    for tag, cfgt in (("zero coupling", RD.cfg70("EC", 0.03)), ("A2 0.051", cfg)):
        hs = HX.local_hessians(Xt, rt, cfgt)
        bm = HX.block_matrices(hs, rt, ANTI, 1.5, True)
        v = lowest_values(bm, 1)[0]["value"]
        z = HX.inverse_vector(bm, v)
        Zt = np.zeros((len(rt), 4), complex)
        Zt[:z.shape[0]] = z
        er = energy_read(rt, Xt, prm_of(cfgt), 1.5, Zt, v * gnorm2(rt, ANTI, Zt))
        blk[tag] = dict(mu=v, R_minus_1=[x - 1 for x in er["R"]], word=er["word"], g2_read=float(np.sum(bm["G"] * np.abs(z) ** 2)),
                        g2_here=gnorm2(rt, ANTI, Zt), rq=rq_block(bm, z))
        if er["word"] != "MET":
            fails.append(f"the read's block against the evaluation on the toy ({tag}): {er['word']}")
        if abs(blk[tag]["g2_read"] / blk[tag]["g2_here"] - 1) > 1e-12:
            fails.append("the metric written here differs from the read's")
        bmf = HX.block_matrices(hs, rt, ANTI, 1.5, True, Kc=HX.kc_matrix(1.0, 0.0))
        vf = lowest_values(bmf, 1)[0]["value"]
        zf = HX.inverse_vector(bmf, vf)
        Zf = np.zeros((len(rt), 4), complex)
        Zf[:zf.shape[0]] = zf
        ef = energy_read(rt, Xt, prm_of(cfgt), 1.5, Zf, vf * gnorm2(rt, ANTI, Zf))
        blk[tag]["fail_word"] = ef["word"]
        blk[tag]["fail_R"] = ef["R"][2]
        if ef["word"] != "NOT MET":
            fails.append(f"the co-rotation dropped on the toy ({tag}) reads {ef['word']}")
    if not np.allclose(GX, HX.GX6, rtol=0, atol=1e-15) or not np.allclose(GW, HX.GW6, rtol=0, atol=1e-15):
        fails.append("Gauss points")
    if np.max(np.abs(lumped(rt) - HX.lumped_area(rt))) > 1e-15 * np.max(lumped(rt)):
        fails.append("lumped area")
    b = c3b()
    if not (b["met"] and b["fail_fails"]):
        fails.append("C-3 (b)")
    d = c3d()
    if not (d["met"] and d["fail_fails"]):
        fails.append(f"C-3 (d): met {d['met']}, failing input fails {d['fail_fails']}")
    return dict(part="eval", fails=fails, second=rows, block=blk, c3b=b,
                c3d=dict(met=d["met"], fail_fails=d["fail_fails"], worst_err_units=d["worst_err_units"], points=d["points"]))


def selftest_toyA():
    fails = []
    g = toy_grids5()
    ex = zeros_two_ways()
    A = check_A(g, exact=ex, with_mp=True)
    c1 = control_C1(g, exact=ex)
    if not c1["met"]:
        fails.append("C-1 on the toy grids")
    if not A["A1"]:
        fails.append("A1 on the toy grids")
    # A must not reach MET on a failing input: the values with the order m - 1/2
    bad = a_counts(g, ex, order=lambda m: m - 0.5)
    if all(bad[x]["a1"] for x in g):
        fails.append("A1 met on F-A1")
    return dict(part="toyA", fails=fails, A=dict(A1=A["A1"], A2=A["A2"], word=A["word"],
                                                 values={k: dict(a2=v["a2"], mp40=v.get("mp40"))
                                                         for k, v in A["values"].items()}),
                C1=dict(met=c1["met"], zeros_ok=c1["zeros_ok"], f1=c1["F_A1_fails_every_grid"],
                        f2=c1["F_A2_fails_every_grid"]))


def selftest_toyBi():
    fails = []
    t = lambda n, c: np.concatenate([[0.0], np.geomspace(c, 8.0, n)])  # noqa: E731
    g = {"A": t(200, 1e-6), "B": t(400, 1e-6), "C": t(800, 1e-6), "Bp": t(300, 1e-4), "Cp": t(600, 1e-4)}
    nus = (0.5, 1.5, 11.5)
    bi = check_Bi(g, nus=nus)
    # C-2 on toys of the plan-time densities (P8: 1300 and 2600 radii from 1e-6, 1950 from 1e-4), where the spread
    # cap of A2's rule is a property of the grid
    g = {"A": t(650, 1e-6), "B": t(1300, 1e-6), "C": t(2600, 1e-6), "Bp": t(975, 1e-4), "Cp": t(1950, 1e-4)}
    nus = (0.5, 11.5)
    if bi["counts_miss"] or bi["blocks_miss"]:
        fails.append(f"B (i) on the toys: counts {bi['counts_miss']}, blocks {bi['blocks_miss']}")
    c2 = control_C2(g, nus=nus)
    if not c2["met"]:
        fails.append("C-2 on the toys: " + str({k: c2[k] for k in ("reference_ok", "reference_fail_fails",
                                                                    "corot_fails_b_i_1", "corot_fails_b_i_2",
                                                                    "axis_held_fails_b_i_1")}))
    c5 = control_C5()
    if not c5["met"]:
        fails.append("C-5")
    # the bracket of B-i-1's values: a toy of 250 radii at 15/2 (where a bracket (0, 2 x the twelfth) put its first
    # midpoint on a known value), every number of 1/2 to 23/2, k = 1 to 5, both subsets stated
    rt = t(250, 1e-6)
    Xt, geo = bi_background(rt)
    cfg0, _ = bi_cfgs()
    hs0 = HX.local_hessians(Xt, rt, cfg0)
    brk = {}
    for nu in NUS_ALL:
        ref = bi_reference(rt, nu, 2.0 * geo["alpha"] ** 2)
        u = bi1_unit(hs0, rt, nu, ref)
        brk[nu_str(nu)] = dict(met=u["met"], subsets=u["value_subsets"], ks=[x["k"] for x in u["values"]],
                               worst=max((x["rel"] if x["rel"] is not None else 1.0) for x in u["values"]),
                               notes=[x["note"] for x in u["values"] if x["note"]])
        if not u["met"] or u["singular"] or [x["k"] for x in u["values"]] != [1, 2, 3, 4, 5]:
            fails.append(f"B-i-1 on 250 radii at {nu_str(nu)}: {brk[nu_str(nu)]}")
    old = HX.bisect_value(HX.block_matrices(hs0, rt, ANTI, 7.5, True), 1, 0.0,
                          2.0 * bi_reference(rt, 7.5, 2.0 * geo["alpha"] ** 2)["known"][11], None, None, rtol=1e-13,
                          maxc=400)
    brk["old bracket at 15/2"] = dict(value=old[0], note=old[2])
    worst = dict(values=max(max(x["rel"] for x in u["b_i_1"]["values"]) for u in bi["units"].values()),
                 nodes=max(u["b_i_2"]["node_dev"] for u in bi["units"].values()),
                 coupling=max(u["b_i_2"]["coupling_dev"] for u in bi["units"].values()),
                 axis=max(u["b_i_2"]["axis_dev_reduced"] for u in bi["units"].values()),
                 a2_a3=max(u["b_i_1"]["coupling"] for u in bi["units"].values()))
    worst["axis_note"] = next(iter(bi["units"].values()))["b_i_2"]["axis_note"]
    return dict(part="toyBi", fails=fails, word=bi["word"], worst=worst, values_miss=bi["values_miss"], brackets=brk,
                c2={k: c2[k] for k in ("reference_ok", "reference_fail_fails", "corot_fails_b_i_1", "corot_fails_b_i_2",
                                       "axis_held_fails_b_i_1", "met")}, c5_met=c5["met"])


def _fake_m570(root, key="E-A2-e10-K0.051-d0.03", nus=(1.5, 11.5), n=300):
    """a constructed stand-in for a stored background (the closed form on a toy grid), with an end file written by
    the read's own functions: for the B (iii) item's selftest only"""
    root = Path(root)
    r = np.concatenate([[0.0], np.geomspace(1e-6, 8.0, n)])
    cfg = HX.key_cfg(key)
    X = HX.closed_X10(r, cfg["delta"])
    d = root / "backgrounds" / f"H_{key}_gC"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "profile_continued.npz", r=r, X=X)
    rho09 = HX._profile_reads(X, r, cfg["delta"])["rho_0.9"]
    hs = HX.local_hessians(X, r, cfg)
    blocks = {}
    for nu in nus:
        bm = HX.block_matrices(hs, r, ANTI, nu, True)
        cs, sg = HX.ladder_counts(bm)
        vals = HX.values_block(bm, cs, sg, 3, 0)
        for v in vals["below"]:
            if v.get("value") is not None:
                v["content"] = HX.vector_content(bm, HX.inverse_vector(bm, v["value"]), rho09)
        blocks[bid_of(nu)] = dict(counts=cs, singular=sg, real_dirs_per_value=2, values=vals)
    end = dict(cfg=cfg, continuation=dict(profile_sha256=_sha_file(d / "profile_continued.npz")), blocks=blocks)
    end["rho_0.9"] = rho09
    write_json(d / "end.json", end)
    return d


def selftest_toyBiii():
    """the B (iii) item end to end on a constructed stand-in background (closed form, toy grid), and its refusals: a
    changed profile hash, a wrong stored value, a wrong stored content"""
    global M570
    fails = []
    root = KDIR / "selftest" / "fake_m570"
    if root.exists():
        shutil.rmtree(root)
    keep = M570
    M570 = root
    try:
        key = "E-A2-e10-K0.051-d0.03"
        d = _fake_m570(root, key)
        res = run_biii(f"{key}_gC", KDIR / "selftest" / "biii_out")
        if res["code_fault"]:
            fails.append("code fault: " + res.get("error", ""))
        words = [v["word"] for v in res["vectors"]]
        if not words or any(w != "MET" for w in words):
            fails.append(f"the item's words on the stand-in: {words}")
        end = read_json(d / "end.json")
        b = end["blocks"]["h3"]["values"]["below"]
        b[0]["value"] = b[0]["value"] * (1 + 3e-8)        # a wrong stored value: the window must refuse it
        b[1]["content"]["f_core"] += 1e-4                  # a wrong stored content
        write_json(d / "end.json", end)
        res2 = run_biii(f"{key}_gC", KDIR / "selftest" / "biii_out2")
        w2 = {(v["number"], v["k"]): v["word"] for v in res2["vectors"]}
        if w2.get(("3/2", 1)) != "NOT REPRODUCED" or w2.get(("3/2", 2)) != "NOT REPRODUCED":
            fails.append(f"refusals of a wrong value or content: {w2}")
        # C-3 (c) on the stand-in (the co-rotation dropped must read NOT MET)
        c = c3c(key=key, grid="C")
        if not c["met"]:
            fails.append(f"C-3 (c) on the stand-in: {[x['word'] for x in c.get('vectors', [])]} {c.get('reason')}")
        with open(d / "profile_continued.npz", "ab") as fh:
            fh.write(b"\0")
        res3 = run_biii(f"{key}_gC", KDIR / "selftest" / "biii_out3")
        if res3.get("sha_ok") is not False or not res3["vectors"] or any(v["word"] != "NOT REPRODUCED"
                                                                        for v in res3["vectors"]):
            fails.append("a changed profile hash was not refused")
        c_bad = c3c(key=key, grid="C")
        if c_bad["met"]:
            fails.append("C-3 (c) read a background whose hash differs")
        out = dict(part="toyBiii", fails=fails, vectors=[dict(number=v["number"], k=v["k"], mu=v["mu"], word=v["word"],
                                                               R_minus_1=[x - 1 for x in v.get("R", [])],
                                                               rq=v.get("rayleigh_rel"), sv=v.get("single_valued"))
                                                          for v in res["vectors"]],
                   absent=res["absent"], refusals=w2, c3c=[x["word"] for x in c.get("vectors", [])])
    finally:
        M570 = keep
        shutil.rmtree(root, ignore_errors=True)
        for x in ("biii_out", "biii_out2", "biii_out3"):
            shutil.rmtree(KDIR / "selftest" / x, ignore_errors=True)
    return out


def selftest_controls():
    """C-3 (a), (c)'s failing input and (e) on the plan's toys (not grid A, not the stored background), C-6's failing
    input and the cache state"""
    fails = []
    toys = plan_toys()
    a = c3a({"t400": toys["t400"]})
    e = c3e({"t400": toys["t400"], "t1400": toys["t1400"]})
    cf = c3c_toy_failing(toys["t400"])
    c6 = c6_failing_input(KDIR / "cache" / "tmp" / "c6_selftest")
    cs = cache_state()
    if not (a["met"] and a["fail_fails"]):
        fails.append("C-3 (a) on the toy")
    if not (e["met"] and e["fail_fails"]):
        fails.append("C-3 (e) on the toys")
    if cf["word"] != "MET":
        fails.append("C-3 (c)'s failing input on the toy")
    if not c6["fail_fails"]:
        fails.append("C-6's failing input")
    if not all(cs.values()):
        fails.append(f"cache state {cs}")
    return dict(part="controls", fails=fails,
                c3a=[dict(nu=x["nu"], word=x["word"], R_minus_1=[y - 1 for y in x["R"]], fail_word=x["fail_word"],
                          fail_R=x["fail_R"][2]) for x in a["rows"]],
                c3e=[dict(grid=x["grid"], nu=x["nu"], word=x["word"], R_minus_1=[y - 1 for y in x["R"]],
                          fail_word=x["fail_word"]) for x in e["rows"]],
                c3c_fail=dict(mu=cf["mu"], word=cf["word"]), c6=c6, cache=cs)


def selftest_c6():
    """C-6 on a toy root: a clean pair of listings is identical; a bytecode file written beside the scripts between the
    listings, a file changed under the root, and the caches outside the run each fail C-6"""
    global M570_LIST, SCRIPTS_DIR
    fails = []
    keep = (M570_LIST, SCRIPTS_DIR)
    work = KDIR / "selftest" / "c6"
    if work.exists():
        shutil.rmtree(work)
    root, sd = work / "m5_70", work / "scripts"
    (root / "run_h" / "backgrounds" / "x").mkdir(parents=True)
    (root / "run_state.md").write_text("state\n")
    (root / "run_h" / "backgrounds" / "x" / "end.json").write_text("{}\n")
    (sd / "__pycache__").mkdir(parents=True)
    (sd / "m5_70_hessian.py").write_text("# toy\n")
    M570_LIST, SCRIPTS_DIR = root, sd
    out = {}
    try:
        for case in ("clean", "bytecode", "changed"):
            o = work / f"out_{case}"
            run_listing(1, o, allow_env=True)
            if case == "bytecode":
                (sd / "__pycache__" / "m5_70_hessian.cpython-312.pyc").write_bytes(b"x")
            if case == "changed":
                with open(root / "run_state.md", "a") as fh:
                    fh.write("x")
            r2 = run_listing(2, o, allow_env=True)
            out[case] = dict(identical=r2.get("identical"), cache_ok_both=r2.get("cache_ok_both"),
                             differences=r2.get("differences"), root_files=r2.get("files"))
        if not out["clean"]["identical"] or not out["clean"]["cache_ok_both"]:
            fails.append("C-6: a clean pair of listings does not read identical with the caches in the run")
        if out["bytecode"]["identical"] or out["changed"]["identical"]:
            fails.append("C-6: a bytecode file or a changed file was not seen")
        os.environ["M573_M570_LIST"] = str(root)
        try:
            rr = run_listing(1, work / "out_env")
        finally:
            del os.environ["M573_M570_LIST"]
        if not rr["code_fault"] or "redirected" not in rr.get("error", ""):
            fails.append("C-6: the run's listing accepted a root redirected by the environment")
        out["env_refused"] = rr.get("error")
        out["root_recorded"] = r2.get("root")
        if out["clean"]["root_files"] != 3:
            fails.append(f"C-6: the toy root and scripts list {out['clean']['root_files']} files, not 3")
        # the words: the caches outside the run void the words
        W = dict(failing_input=dict(fail_fails=True), cache=dict(ok=True))
        d = work / "words"
        write_json(d / "items" / "C-6" / "listing_1.json", W)
        write_json(d / "items" / "C-6" / "listing_2.json", dict(identical=True, cache=dict(ok=False)))
        if make_words(d, expected_items=[])["controls"]["C-6"]["met"]:
            fails.append("C-6: the caches outside the run were not judged")
    finally:
        M570_LIST, SCRIPTS_DIR = keep
        shutil.rmtree(work, ignore_errors=True)
    if _root_rel(M570_LIST) != "checkpoints/m5_70":
        fails.append("C-6's root is not research/checkpoints/m5_70")
    return dict(part="c6", fails=fails, cases=out, root=_root_rel(M570_LIST))


def selftest_frozen():
    """the identity check: a frozen copy of the scripts runs; the same copy with one byte changed is a code fault"""
    import subprocess
    fails = []
    base = KDIR / "selftest" / "fz"
    if base.exists():
        shutil.rmtree(base)
    F = base / "run" / "scripts_frozen" / "1"
    F.mkdir(parents=True)
    names = ("m5_73_checks.py", "m5_70_hessian.py", "m5_70_radial.py", "m5_70_regular.py", "m5_68_radial.py",
             "m5_68_terms.py", "m5_68_lattice.py")
    for nm in names:
        shutil.copy2(HERE / nm, F / nm)
    hs = {nm: _sha_file(F / nm) for nm in names}
    write_json(F / "hashes.json", dict(hashes=hs))
    (F / "IDENTITY.txt").write_text(hashlib.sha256(json.dumps(sorted(hs.items())).encode()).hexdigest() + "\n")
    res = {}
    try:
        for case in ("intact", "tampered"):
            if case == "tampered":
                with open(F / "m5_68_terms.py", "a") as fh:
                    fh.write("\n")
            o = base / f"words_{case}"
            subprocess.run([sys.executable, "-I", "-B", str(F / "m5_73_checks.py"), "--words", "--out", str(o)],
                           capture_output=True, text=True, timeout=110)
            r = read_json(o / "words.json")
            res[case] = dict(code_fault=r.get("code_fault"), identity_checked=r.get("identity_checked"),
                             error=r.get("error"))
        if res["intact"]["code_fault"] or not str(res["intact"]["identity_checked"]).startswith(
                hashlib.sha256(json.dumps(sorted(hs.items())).encode()).hexdigest()[:12]):
            fails.append(f"the intact frozen copy: {res['intact']}")
        if not res["tampered"]["code_fault"]:
            fails.append("a changed frozen file was not a code fault")
    finally:
        shutil.rmtree(base, ignore_errors=True)
    return dict(part="frozen", fails=fails, cases=res)


SELFTESTS = dict(words=selftest_words, eval=selftest_eval, toyA=selftest_toyA, toyBi=selftest_toyBi,
                 toyBiii=selftest_toyBiii, controls=selftest_controls, c6=selftest_c6, frozen=selftest_frozen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest")
    ap.add_argument("--listing", type=int)
    ap.add_argument("--control")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--guards", default="")
    ap.add_argument("--biii")
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--summary")
    ap.add_argument("--hashes")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        t0 = time.time()
        res = SELFTESTS[a.selftest]()
        res["wall_s"] = time.time() - t0
        write_json(KDIR / "selftest" / f"selftest_{a.selftest}.json", res)
        print(json.dumps(jsonable(res), indent=1)[:6000])
        print("SELFTEST", a.selftest, "FAIL" if res["fails"] else "OK")
        sys.exit(1 if res["fails"] else 0)
    if a.listing:
        rec = run_listing(a.listing, a.out)
        sys.exit(1 if rec["code_fault"] else 0)
    if a.control:
        rec = run_control(a.control, a.try_n, a.out, toy=a.toy)
        print(a.control, "met" if rec.get("met") else ("code fault" if rec["code_fault"] else "not met"))
        sys.exit(1 if rec["code_fault"] else 0)
    if a.serial:
        guards = {g: True for g in a.guards.split(",") if g}
        run_serial(a.out, guards)
        bad = any(read_json(Path(a.out) / n / "result.json").get("code_fault") for n in ("A", "Bi", "norm"))
        sys.exit(1 if bad else 0)
    if a.biii:
        rec = run_biii(a.biii, a.out)
        sys.exit(1 if rec["code_fault"] else 0)
    if a.words:
        rec = run_words(a.out)
        sys.exit(1 if rec["code_fault"] else 0)
    if a.summary:
        w = read_json(a.summary)
        hs = read_json(a.hashes)["hashes"] if a.hashes else None
        write_json(a.out, summary_from_words(w, hs))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
