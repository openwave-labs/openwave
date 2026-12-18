"""M5.71.3, member E-mech (m5_71_3_task_details.md, TASK PLANNING sections 2, 3, 4, 5, 7 and 14): the rigid entity
(F8) with the kinetic energy (G3) and the projected moments, the coupling (G4) on the simple cubic lattice, the identity
(G5), the rigid-body and coupled integrators, the gradient expansion (G7) with its numerical side and its structural
readers, the average over the fast phase and its slow equations, the conditions on the clock branch.

EQUATIONS FIRST
---------------
(F8)  T_b = (c c^T - 1/3) + lam (a a^T - b b^T), T = R T_b R^T, 0 < lam < 1/3.
(G3)  (1/2) tr Tdot^2 = (1/2) w^T I(T) w,  I(T) = 2 (2 tr(T^2) 1 - 3 T^2),  I(T_b) = diag(2(1+lam)^2, 2(1-lam)^2,
      8 lam^2) in (a, b, c); under (G2) with the moving plane the moments (0, 0, 8 lam^2).
(G4)  H_E = sum_k (1/2) w_k^T I(T_k) w_k - K sum_<kl> T_k : T_l, nearest neighbors counted once (3N pairs).
      The torque on k: tau_k = -2 K b_k with G_{b_k} = [T_k, M_k], M_k = sum of the neighbors' tensors.
(G5)  T_k : T_l = 2/3 + 2 lam^2 cos 2(theta_k - theta_l) for c_k = c_l = e_L.
(G6)  eps = 6 K / (I_c W^2); the slow time I_c W / 6K.
(Dd)  the mean over one common turn: <T_k : T_l> = (n_k . n_l)^2 - 1/3 + (lam^2 / 2) Re((m_k . conj m_l)^2),
      m_k = R_k (e_a + i e_b) of the slow frame; the first-order slow equations: the slow frames R~_k with the
      averaged Lagrangian sum_k [(1/2) Ibar |w~_perp|^2 + (1/2) I_c (w~_c + W)^2] - Vbar(R~), Ibar = (I_a + I_b)/2
      (a gyrostat with the spin W about c), compared on the long axes after one slow time (C-16).
(G7)  -K sum_<kl> T_k:T_l = -3K sum_k T_k:T_k + (K a^2 / 2) sum_k sum_mu d_mu T : d_mu T + O(a^4); the a^4 term
      -(K a^4 / 24) sum_mu d_mu^2 T : d_mu^2 T (cubic anisotropy, printed).
(F9)  T_bar of entities turning about e_L: split 2 lam c_theta, I(T_bar) = 4 lam^2 c_theta^2 (F5 convention).

EQUATION-TO-CODE MAP
--------------------
    (F8), (G3), (G2) moments              body_T, entity_T, inertia_G3, moments_raw, moments_proj
    the lattice and (G4)                  cubic_pairs, coupling_energy, torques
    the rigid-body integrator (C-4)       integrate_body, steady_dev
    the coupled integrator (C-5)          Coupled (free and pinned), coupled_run
    (G5), the turn mean, (Dd), C-16       turn_mean_sym, slow_rhs, compare_slow
    (G7), plane waves (C-6)               taylor_bond_sym, plane_wave_energy, extract_a2, scalar_wave_energy
    the structural readers (C-7, C-20)    structural_read, commutator_test
    the routes (Da), (Db), (Dc), (Dd)     steps_Da, steps_Db, steps_Dc, steps_Dd
    the part                              part_Emech (PLAN_E)

MODES
-----
    python3 -I m5_71_3_entities.py --selftest      (constants of its own: lam = 0.2, K = 0.7, small lattices)
    python3 -I m5_71_3_entities.py --cost          (the cost of C-5, C-16 on toys of its own; written under the run
                                                    folder only)
    (the part runs only from the driver m5_71_3_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True  # before the first import of a sibling: no bytecode beside the tracked scripts
import m5_71_3_readers as RD  # noqa: E402

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

CodeFault = RD.CodeFault
_ok = RD._ok
EL = np.array([0.0, 0.0, 1.0])

PLAN_E = dict(lams=(0.25, 0.30), K=1.0, sides=(3, 4), seed=71312, Js=RD.LAW_JS, rtol=1e-12, atol=1e-14,
              c16_eps=(1e-4, 3e-4, 1e-3), c16_bar=0.15, c5_turns=200, c5_eps=1e-2, c5_bar=1e-10, c5_tilt=0.3,
              c4_turns=50, Ls=(16, 32, 64, 128, 256, 512, 1024), wave_axis=(1.0, 0.0, 0.0),
              wave_diag=(1.0, 1.0, 0.0), wave_u=(0.3, 0.5, 0.8), family_N=8, family_n=11, b3_starts=20)


# ============================================================================ (F8), (G3), (G2)
def body_T(lam):
    return np.diag([lam - 1 / 3, -lam - 1 / 3, 2 / 3])


def entity_T(R, lam):
    return R @ body_T(lam) @ R.T


def inertia_G3(T, factor=3):
    """(G3); factor: the failing input of C-1 (the factor 3 replaced by 1)"""
    return 2 * (2 * np.trace(T @ T) * np.eye(3) - factor * T @ T)


def moments_raw(lam):
    return np.array([2 * (1 + lam) ** 2, 2 * (1 - lam) ** 2, 8 * lam**2])


def gen(u):
    u = np.asarray(u, float)
    return np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])


def vec(A):
    """the vector b of an antisymmetric A = G_b"""
    return np.array([A[2, 1], A[0, 2], A[1, 0]])


def rot(u, a):
    u = np.asarray(u, float) / np.linalg.norm(u)
    K = gen(u)
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def moments_proj(lam, h=1e-5):
    """the moments under (G2) with the moving plane: the kinetic term of the entity turned about each body axis, by a
    fourth-order time difference of B = P T P - (1/2) tr(P T P) P, P = 1 - n n^T (n its long axis)"""
    out = []
    for ax in np.eye(3):
        def B_at(t):
            R = rot(ax, t)
            T = entity_T(R, lam)
            w, v = np.linalg.eigh(T)
            n = v[:, int(np.argmax(w))]
            P = np.eye(3) - np.outer(n, n)
            return P @ T @ P - 0.5 * np.trace(P @ T @ P) * P, P
        Bd = (-B_at(2 * h)[0] + 8 * B_at(h)[0] - 8 * B_at(-h)[0] + B_at(-2 * h)[0]) / (12 * h)
        P0 = B_at(0.0)[1]
        X = P0 @ Bd @ P0
        out.append(float(np.trace(X @ X)))  # 2 KE at unit rate: the rigid normalization's moment
    return np.array(out)


def moment_about_eL_projected(lam, phi, h=1e-5):
    """the moment about e_L (rigid normalization) under (G2) with the moving plane, of an entity whose long axis is tilted
    by phi off e_L (about its axis a), turning about e_L: twice the kinetic energy at unit rate, from the definition
    (a fourth-order time difference of the projected minor block)"""
    R0 = rot([1, 0, 0], phi)

    def B_at(t):
        T = entity_T(rot([0, 0, 1], t) @ R0, lam)
        w, v = np.linalg.eigh(T)
        n = v[:, int(np.argmax(w))]
        P = np.eye(3) - np.outer(n, n)
        return P @ T @ P - 0.5 * np.trace(P @ T @ P) * P, P
    Bd = (-B_at(2 * h)[0] + 8 * B_at(h)[0] - 8 * B_at(-h)[0] + B_at(-2 * h)[0]) / (12 * h)
    P0 = B_at(0.0)[1]
    X = P0 @ Bd @ P0
    return float(np.trace(X @ X))


# ============================================================================ the lattice and (G4)
def cubic_pairs(n):
    """the simple cubic lattice of side n, periodic, each nearest-neighbor pair once (3 n^3 pairs; n >= 3)"""
    if n < 3:
        raise CodeFault("the lattice needs side at least 3")
    idx = lambda i, j, k: ((i % n) * n + (j % n)) * n + (k % n)  # noqa: E731
    pairs = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                a = idx(i, j, k)
                pairs += [(a, idx(i + 1, j, k)), (a, idx(i, j + 1, k)), (a, idx(i, j, k + 1))]
    return np.array(pairs, int)


def ring_pairs(n):
    """a toy lattice of its own for the selftest: a ring of n entities"""
    return np.array([(k, (k + 1) % n) for k in range(n)], int)


def coupling_energy(Ts, pairs, K):
    Ts = np.asarray(Ts)
    return -K * float(np.einsum("pij,pij->", Ts[pairs[:, 0]], Ts[pairs[:, 1]]))


def neighbor_sums(Ts, pairs):
    M = np.zeros_like(Ts)
    np.add.at(M, pairs[:, 0], Ts[pairs[:, 1]])
    np.add.at(M, pairs[:, 1], Ts[pairs[:, 0]])
    return M


def torques(Ts, pairs, K, extra=None):
    """tau_k = -2 K b_k, G_{b_k} = [T_k, M_k]; extra (the failing input of C-5): a fixed tensor S with weight K'"""
    M = neighbor_sums(Ts, pairs)
    if extra is not None:
        M = M + extra[0] / K * extra[1][None, :, :]
    C = Ts @ M - M @ Ts
    b = np.stack([C[:, 2, 1], C[:, 0, 2], C[:, 1, 0]], axis=1)
    return -2 * K * b


# ============================================================================ the rigid-body integrator (C-4)
def integrate_body(R0, w0_body, moments, T_end, rtol, atol, n_out=400):
    """a torque-free rigid body: R' = R G(w_b), L_b' = L_b x w_b, w_b = L_b / I; DOP853"""
    I = np.asarray(moments, float)

    def f(t, y):
        R = y[:9].reshape(3, 3)
        Lb = y[9:]
        wb = Lb / I
        return np.concatenate([(R @ gen(wb)).ravel(), np.cross(Lb, wb)])

    y0 = np.concatenate([np.asarray(R0, float).ravel(), I * np.asarray(w0_body, float)])
    ts = np.linspace(0, T_end, n_out)
    sol = solve_ivp(f, (0, T_end), y0, method="DOP853", rtol=rtol, atol=atol, t_eval=ts)
    if not sol.success:
        raise CodeFault(f"integrate_body: {sol.message}")
    return sol, I


def steady_dev(sol, I, w0_body):
    """the deviation from the steady turn: the body rate against its start, the body axis of the turn in the lab
    against its start (relative), the energy and |L| drifts (relative)"""
    w0 = np.asarray(w0_body, float)
    Ls = sol.y[9:].T
    wb = Ls / I
    dw = float(np.max(np.linalg.norm(wb - w0, axis=1)) / np.linalg.norm(w0))
    u = w0 / np.linalg.norm(w0)
    R0 = sol.y[:9, 0].reshape(3, 3)
    ax0 = R0 @ u
    dax = max(float(np.linalg.norm(sol.y[:9, i].reshape(3, 3) @ u - ax0)) for i in range(sol.y.shape[1]))
    E = 0.5 * np.sum(Ls * wb, axis=1)
    Lm = np.linalg.norm(Ls, axis=1)
    return dict(rate_dev=dw, axis_dev=dax, energy_drift=float(np.max(np.abs(E / E[0] - 1))),
                L_drift=float(np.max(np.abs(Lm / Lm[0] - 1))), steady=max(dw, dax))


# ============================================================================ the coupled integrator (C-5, C-16)
class Coupled:
    """N rigid entities with the coupling (G4). free: y = (R_k (9), L_k lab (3)); pinned: y = (theta_k, w_k) with
    c_k held along e_L, the torque about e_L from the tensors. extra: the failing input of C-5"""

    def __init__(self, pairs, N, lam, K, pinned=False, extra=None):
        self.p, self.N, self.lam, self.K, self.pinned, self.extra = pairs, N, lam, K, pinned, extra
        self.I = moments_raw(lam)
        self.Tb = body_T(lam)

    def tensors_free(self, y):
        R = y[: 9 * self.N].reshape(self.N, 3, 3)
        return R, R @ self.Tb @ R.transpose(0, 2, 1)

    def tensors_pinned(self, th):
        c, s = np.cos(th), np.sin(th)
        R = np.zeros((self.N, 3, 3))
        R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
        return R, R @ self.Tb @ R.transpose(0, 2, 1)

    def rhs(self, t, y):
        N = self.N
        if self.pinned:
            th, w = y[:N], y[N:]
            _, T = self.tensors_pinned(th)
            tau = torques(T, self.p, self.K, self.extra)
            return np.concatenate([w, tau[:, 2] / self.I[2]])
        R, T = self.tensors_free(y)
        L = y[9 * N:].reshape(N, 3)
        Lb = np.einsum("kji,kj->ki", R, L)
        wb = Lb / self.I
        w = np.einsum("kij,kj->ki", R, wb)
        G = np.zeros((N, 3, 3))
        G[:, 0, 1], G[:, 0, 2], G[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
        G[:, 1, 0], G[:, 2, 0], G[:, 2, 1] = w[:, 2], -w[:, 1], w[:, 0]
        dR = G @ R
        tau = torques(T, self.p, self.K, self.extra)
        return np.concatenate([dR.ravel(), tau.ravel()])

    def energy_charge(self, y):
        N = self.N
        if self.pinned:
            th, w = y[:N], y[N:]
            _, T = self.tensors_pinned(th)
            V = coupling_energy(T, self.p, self.K)
            if self.extra is not None:
                V -= self.extra[0] * float(np.einsum("kij,ij->", T, self.extra[1]))
            return 0.5 * self.I[2] * float(np.sum(w * w)) + V, self.I[2] * float(np.mean(w))
        R, T = self.tensors_free(y)
        L = y[9 * N:].reshape(N, 3)
        Lb = np.einsum("kji,kj->ki", R, L)
        KE = 0.5 * float(np.sum(Lb * Lb / self.I))
        V = coupling_energy(T, self.p, self.K)
        if self.extra is not None:
            V -= self.extra[0] * float(np.einsum("kij,ij->", T, self.extra[1]))
        return KE + V, float(np.mean(L @ EL))

    def start(self, Rs, W):
        """every entity turning about its own long axis c at the rate W"""
        if self.pinned:
            th = np.array([math.atan2(R[1, 0], R[0, 0]) for R in Rs])
            return np.concatenate([th, np.full(self.N, W)])
        L = np.array([R @ (self.I * np.array([0, 0, W])) for R in Rs])
        return np.concatenate([np.asarray(Rs).ravel(), L.ravel()])


def coupled_run(model, y0, T_end, rtol, atol, n_out=201):
    ts = np.linspace(0, T_end, n_out)
    sol = solve_ivp(model.rhs, (0, T_end), y0, method="DOP853", rtol=rtol, atol=atol, t_eval=ts)
    if not sol.success:
        raise CodeFault(f"coupled_run: {sol.message}")
    ec = np.array([model.energy_charge(sol.y[:, i]) for i in range(sol.y.shape[1])])
    E, J = ec[:, 0], ec[:, 1]
    return dict(sol=sol, energy_drift=float(np.max(np.abs(E - E[0])) / abs(E[0])),
                charge_drift=float(np.max(np.abs(J - J[0])) / max(abs(J[0]), 1e-300)), nfev=int(sol.nfev))


def haar(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


# ============================================================================ the average and the slow equations (Dd)
def averaged_pair(Rk, Rl, lam):
    """the mean of T_k : T_l over one common turn of the body angle about c, at the frozen slow frames"""
    nk, nl = Rk[:, 2], Rl[:, 2]
    mk, ml = Rk[:, 0] + 1j * Rk[:, 1], Rl[:, 0] + 1j * Rl[:, 1]
    return (nk @ nl) ** 2 - 1 / 3 + 0.5 * lam**2 * float(np.real((mk @ np.conj(ml)) ** 2))


def turn_average(f, n, frac=1.0):
    """the averaging instrument: the mean of f over n equally spaced body angles on [0, 2 pi frac) (frac 1: one whole
    turn, exact for trigonometric polynomials of degree below n; frac 1/4: C-3's failing input)"""
    th = 2 * np.pi * frac * np.arange(n) / n
    return float(np.mean([f(t) for t in th]))


def turn_mean_numeric(Rk, Rl, lam, n=4096):
    """the same mean by the averaging instrument over one turn (the numerical side, from the definition)"""
    Tb = body_T(lam)

    def f(t):
        Rc = rot([0, 0, 1], t)
        return float(np.tensordot(Rk @ Rc @ Tb @ Rc.T @ Rk.T, Rl @ Rc @ Tb @ Rc.T @ Rl.T))
    return turn_average(f, n)


class Slow:
    """the first-order slow equations: N gyrostats R~_k with the transverse moment Ibar = (I_a + I_b)/2, I_c about c,
    the internal spin W about c, and the averaged coupling; frozen: the failing input (the coupling frozen at the body
    angle zero, not averaged)"""

    def __init__(self, pairs, N, lam, K, W, frozen=False):
        self.p, self.N, self.lam, self.K, self.W, self.frozen = pairs, N, lam, K, W, frozen
        I = moments_raw(lam)
        self.Ib = np.array([(I[0] + I[1]) / 2, (I[0] + I[1]) / 2, I[2]])
        self.Tb = body_T(lam)
        self.Uniax = np.diag([-1 / 3, -1 / 3, 2 / 3])

    def torques(self, R):
        """the averaged torque: the coupling written as -K sum [U_k : U_l + (lam^2/2) Re((m_k . conj m_l)^2)], whose
        derivative under a rotation of entity k is taken in closed form through the complex tensor m m^T"""
        N, lam, K = self.N, self.lam, self.K
        if self.frozen:
            T = R @ self.Tb @ R.transpose(0, 2, 1)
            return torques(T, self.p, K)
        U = R @ self.Uniax @ R.transpose(0, 2, 1)
        m = R[:, :, 0] + 1j * R[:, :, 1]
        Mc = np.einsum("ki,kj->kij", m, m)                       # m m^T (complex symmetric)
        tauU = torques(U, self.p, K)
        # the biaxial part: -K (lam^2/2) sum_pairs Re(Mc_k : conj Mc_l); its torque on k is -2 (K lam^2 / 2) Re(vec of
        # [Mc_k, conj Msum_k]) by the same derivation as (G4)'s torque, applied to the real and imaginary parts
        Ms = np.zeros_like(Mc)
        np.add.at(Ms, self.p[:, 0], np.conj(Mc[self.p[:, 1]]))
        np.add.at(Ms, self.p[:, 1], np.conj(Mc[self.p[:, 0]]))
        C = Mc @ Ms - Ms @ Mc
        b = np.stack([C[:, 2, 1], C[:, 0, 2], C[:, 1, 0]], axis=1)
        return tauU - K * lam**2 * np.real(b)

    def rhs(self, t, y):
        N = self.N
        R = y[: 9 * N].reshape(N, 3, 3)
        L = y[9 * N:].reshape(N, 3)                              # lab angular momentum of the gyrostat
        Lb = np.einsum("kji,kj->ki", R, L)
        spin = np.array([0, 0, self.Ib[2] * self.W])
        wb = (Lb - spin) / self.Ib
        w = np.einsum("kij,kj->ki", R, wb)
        G = np.zeros((N, 3, 3))
        G[:, 0, 1], G[:, 0, 2], G[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
        G[:, 1, 0], G[:, 2, 0], G[:, 2, 1] = w[:, 2], -w[:, 1], w[:, 0]
        return np.concatenate([(G @ R).ravel(), self.torques(R).ravel()])

    def start(self, Rs):
        L = np.array([R @ np.array([0, 0, self.Ib[2] * self.W]) for R in Rs])
        return np.concatenate([np.asarray(Rs).ravel(), L.ravel()])


_FULL_CACHE = {}


def compare_slow(pairs, N, lam, K, eps, Rs, rtol, atol, frozen=False):
    """from one slow state: the full equations (every entity turning about its c at W) against the slow equations,
    the long axes compared after one slow time I_c W / 6K; returns the largest |n_full - n_slow| over the entities.
    The full trajectory of a state is integrated once and reused by the failing input (frozen)"""
    Ic = moments_raw(lam)[2]
    W = math.sqrt(6 * K / (Ic * eps))
    Ts = Ic * W / (6 * K)
    full = Coupled(pairs, N, lam, K)
    key = (N, lam, K, eps, rtol, atol, np.asarray(Rs).tobytes(), np.asarray(pairs).tobytes())
    t0 = time.time()
    if key not in _FULL_CACHE:
        _FULL_CACHE.clear()
        _FULL_CACHE[key] = solve_ivp(full.rhs, (0, Ts), full.start(Rs, W), method="DOP853", rtol=rtol, atol=atol)
    sf = _FULL_CACHE[key]
    t_full = time.time() - t0
    slow = Slow(pairs, N, lam, K, W, frozen=frozen)
    ss = solve_ivp(slow.rhs, (0, Ts), slow.start(Rs), method="DOP853", rtol=rtol, atol=atol)
    if not (sf.success and ss.success):
        raise CodeFault(f"compare_slow: {sf.message} / {ss.message}")
    nf = sf.y[: 9 * N, -1].reshape(N, 3, 3)[:, :, 2]
    ns = ss.y[: 9 * N, -1].reshape(N, 3, 3)[:, :, 2]
    n0 = np.asarray(Rs)[:, :, 2]
    return dict(eps=eps, W=W, slow_time=Ts, diff=float(np.max(np.linalg.norm(nf - ns, axis=1))),
                moved=float(np.max(np.linalg.norm(nf - n0, axis=1))), nfev_full=int(sf.nfev), nfev_slow=int(ss.nfev),
                seconds_full=t_full)


def slope_of(eps, diffs):
    return float(np.polyfit(np.log(eps), np.log(diffs), 1)[0])


# ============================================================================ (G7), plane waves (C-6)
def plane_wave_energy(L, lam, K, u, direction, count_twice=False, T0=None):
    """the coupling energy per site of the texture T(x) = R(u, q . x) T0 R^T summed over one wavelength of L sites
    along `direction` (q = 2 pi / (L |d|) along d), each site with its three bonds +e_mu (twice: the failing input)"""
    T0 = body_T(lam) if T0 is None else T0
    d = np.asarray(direction, float)
    q = 2 * np.pi / (L * float(d @ d)) * d
    terms = []
    for j in range(L):
        x = j * d
        Tx = rot(u, float(q @ x)) @ T0 @ rot(u, float(q @ x)).T
        for mu in np.eye(3):
            Ty = rot(u, float(q @ (x + mu))) @ T0 @ rot(u, float(q @ (x + mu))).T
            # the bond's energy relative to its value at equal tensors (the sum carries no large constant)
            terms.append(-K * math.fsum((Tx * Ty - T0 * T0).ravel()) * (2 if count_twice else 1))
    E_rel = math.fsum(terms) / L
    return E_rel + (-3 * K * math.fsum((T0 * T0).ravel()) * (2 if count_twice else 1)), float(q @ q), E_rel


def scalar_wave_energy(L, direction, count_twice=False):
    """C-6's scalar toy: a unit complex field exp(i k . x) with the bond -Re(phi_x conj phi_y), one wavelength of L sites"""
    d = np.asarray(direction, float)
    k = 2 * np.pi / (L * float(d @ d)) * d
    terms = []
    for j in range(L):
        for mu in np.eye(3):
            th = float(k @ mu)
            terms.append(2 * math.sin(th / 2) ** 2 * (2 if count_twice else 1))   # 1 - cos(th), no cancellation
    E_rel = math.fsum(terms) / L
    return E_rel - 3.0 * (2 if count_twice else 1), float(k @ k), E_rel


def extract_a2(Ls, energies, qsq, E_inf, rel=None):
    """the coefficient of a^2 (a = 1, the wave vector carrying the scale): c(L) = (E(L) - E_inf) / q^2, extrapolated by a
    least-squares fit c + b / L^2 + e / L^4 + f / L^6 over the given L (the energy per site is even in q, a choice of
    the code); the remainder |c(L) - c| against 1 / L, its slope"""
    Ls = np.asarray(Ls, float)
    c = (np.asarray(rel) if rel is not None else (np.asarray(energies) - E_inf)) / np.asarray(qsq)
    A = np.stack([np.ones_like(Ls), 1 / Ls**2, 1 / Ls**4, 1 / Ls**6], axis=1)
    coef = np.linalg.lstsq(A, c, rcond=None)[0]
    rem = np.abs(c - coef[0])
    use = rem > 0
    slope = float(np.polyfit(np.log(1 / Ls[use]), np.log(rem[use]), 1)[0]) if use.sum() >= 2 else None
    return dict(coefficient=float(coef[0]), per_L=c.tolist(), remainder_slope=slope)


def g7_coefficient(lam, K, u, T0=None):
    """the symbolic side of (G7) on the plane wave: (K/2) sum_mu d_mu T : d_mu T per site / q^2 = (K/2) |[G_u, T0]|^2"""
    T0 = body_T(lam) if T0 is None else T0
    X = gen(np.asarray(u) / np.linalg.norm(u)) @ T0 - T0 @ gen(np.asarray(u) / np.linalg.norm(u))
    return 0.5 * K * float(np.tensordot(X, X))


# ============================================================================ the structural readers (C-7, C-20)
X_, Y_, Z_, T_ = sp.symbols("x y z t", real=True)
A_ = sp.Symbol("a", positive=True)


def _deriv_dirs(f):
    """the spatial directions and whether a time derivative appears in one factor"""
    if isinstance(f, sp.Derivative):
        vs = [v for v, _ in f.variable_count]
        return set(v for v in vs if v in (X_, Y_, Z_)), (T_ in vs)
    return set(), False


def structural_read(expr, order=4, static_only=False, one_direction_only=False):
    """the series of expr in a to `order`; for every monomial: the spatial directions its factors carry derivatives
    along (mixed: two or more), and whether a time derivative meets a spatial one in one monomial (a velocity with a
    gradient). static_only, one_direction_only: the failing readers of C-20 and C-7"""
    ser = sp.expand(sp.series(expr, A_, 0, order + 1).removeO().doit())
    mixed, vel_grad = [], []
    for n in range(order + 1):
        cn = sp.expand(ser.coeff(A_, n))
        for mono in sp.Add.make_args(cn):
            dirs, has_t = set(), False
            for fac in sp.Mul.make_args(mono):
                base = fac.base if isinstance(fac, sp.Pow) else fac
                ds, tt = _deriv_dirs(base)
                dirs |= ds
                has_t = has_t or tt
            if len(dirs) >= 2 and not one_direction_only:
                mixed.append((n, mono))
            if has_t and dirs and not static_only:
                vel_grad.append((n, mono))
    return dict(mixed=mixed, velocity_gradient=vel_grad, series=ser)


def commutator_test(expr_fn, order=4, kind="mixed"):
    """a term found by the reader is a commutator when its part vanishes for commuting fields (diagonal matrices) and
    not in general"""
    gen_r = structural_read(expr_fn(False), order)
    diag_r = structural_read(expr_fn(True), order)
    key = "mixed" if kind == "mixed" else "velocity_gradient"
    g = sp.simplify(sum(m for _, m in gen_r[key]) if gen_r[key] else 0)
    dg = sp.simplify(sum(m for _, m in diag_r[key]) if diag_r[key] else 0)
    return dict(found=bool(g != 0), vanishes_when_commuting=bool(dg == 0), commutator=bool(g != 0 and dg == 0))


def _field2(name, args, diagonal=False):
    f = [sp.Function(f"{name}{i}")(*args) for i in range(3)]
    return sp.Matrix([[f[0], 0 if diagonal else f[2]], [0 if diagonal else f[2], f[1]]])


def _shift(M, sub):
    return M.applyfunc(lambda e: e.subs(sub, simultaneous=True))


def toy_three_site():
    p = sp.Function("phi")
    return p(X_, Y_) * p(X_ + A_, Y_) * p(X_, Y_ + A_)


def toy_diagonal_pair():
    p = sp.Function("phi")
    return p(X_, Y_) * p(X_ + A_, Y_ + A_)


def toy_commutator(diagonal=False):
    T = _field2("q", (X_, Y_), diagonal)
    D1 = _shift(T, {X_: X_ + A_}) - T
    D2 = _shift(T, {Y_: Y_ + A_}) - T
    C = D1 * D2 - D2 * D1
    return (C * C).trace()


def toy_velocity_bond(diagonal=False):
    T = _field2("q", (T_, X_), diagonal)
    Td = T.diff(T_)
    Tl = _shift(T, {X_: X_ + A_})
    C = Td * Tl - Tl * Td
    return (C * C).trace()


def g4_bond_terms(diagonal=False, sym3=True):
    """(G4)'s pair along each axis and its on-site kinetic term, on a general symmetric traceless 3 x 3 field"""
    f = [sp.Function(f"u{i}")(T_, X_, Y_, Z_) for i in range(5)]
    if diagonal:
        f[2] = f[3] = f[4] = 0
    T = sp.Matrix([[f[0], f[3], f[4]], [f[3], f[1], f[2]], [f[4], f[2], -f[0] - f[1]]])
    tot = 0
    for v in (X_, Y_, Z_):
        tot += (T * _shift(T, {v: v + A_})).trace()
    Td = T.diff(T_)
    return tot + (Td * Td).trace() / 2


# ============================================================================ the routes (Da), (Db), (Dc), (Dd)
def _sym_frame():
    al, be, ga = sp.symbols("alpha beta gamma", real=True)
    Rz = lambda a: sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])  # noqa: E731
    Ry = lambda a: sp.Matrix([[sp.cos(a), 0, sp.sin(a)], [0, 1, 0], [-sp.sin(a), 0, sp.cos(a)]])  # noqa: E731
    return Rz(al) * Ry(be) * Rz(ga)


def _sym_body(lam):
    return sp.diag(lam - sp.Rational(1, 3), -lam - sp.Rational(1, 3), sp.Rational(2, 3))


def _rz(t):
    return sp.Matrix([[sp.cos(t), -sp.sin(t), 0], [sp.sin(t), sp.cos(t), 0], [0, 0, 1]])


def steps_Da(lam_value, records):
    lam = sp.Symbol("lambda", positive=True)
    t1, t2 = sp.symbols("theta1 theta2", real=True)

    def g5_sym():
        Tk = _rz(t1) * _sym_body(lam) * _rz(t1).T
        Tl = _rz(t2) * _sym_body(lam) * _rz(t2).T
        return sum(Tk[i, j] * Tl[i, j] for i in range(3) for j in range(3)), \
            sp.Rational(2, 3) + 2 * lam**2 * sp.cos(2 * (t1 - t2))

    def g5_num(rng):
        lv, a, b = rng.uniform(0.01, 0.33), rng.uniform(-4, 4), rng.uniform(-4, 4)
        Tk, Tl = entity_T(rot([0, 0, 1], a), lv), entity_T(rot([0, 0, 1], b), lv)
        return float(np.tensordot(Tk, Tl)), 2 / 3 + 2 * lv * lv * math.cos(2 * (a - b))

    c = sp.Symbol("c_theta", nonnegative=True)
    W = sp.Symbol("Omega", positive=True)

    def f9_sym():
        # a rigid turn at coherence c: two halves at angles 0 and phi with |cos phi| = c; I(T_bar) against 4 lam^2 c^2
        ph = sp.Symbol("phi", real=True)
        Tbar = (_sym_body(lam) + _rz(ph) * _sym_body(lam) * _rz(ph).T) / 2
        G = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
        I = ((G * Tbar - Tbar * G) ** 2).trace() / 2
        return I, 4 * lam**2 * sp.cos(ph) ** 2

    def f9_num(rng):
        lv, ph = rng.uniform(0.01, 0.33), rng.uniform(-3, 3)
        Tb = (entity_T(np.eye(3), lv) + entity_T(rot([0, 0, 1], ph), lv)) / 2
        X = gen([0, 0, 1]) @ Tb - Tb @ gen([0, 0, 1])
        return 0.5 * float(np.trace(X @ X)), 4 * lv * lv * math.cos(ph) ** 2

    def ineq_num(rng, alter):
        worst = math.inf
        for _ in range(2000):
            w = rng.normal(size=8)
            lhs = float(np.sum(w * w))
            rhs = float(np.sum(w)) ** 2 / 8 * (1.3 if alter else 1)
            worst = min(worst, lhs - rhs)
        return bool(worst >= -1e-12), worst

    def cos_num(rng, alter):
        worst = math.inf
        for _ in range(2000):
            th = rng.uniform(-4, 4, 6)
            v = 2 / 3 + 2 * 0.2**2 * np.cos(2 * (th - np.roll(th, 1)))
            worst = min(worst, (2 / 3 + 2 * 0.2**2) * (0.9 if alter else 1) - float(np.max(v)))
        return bool(worst >= -1e-12), worst

    steps = [dict(name="Da.G5", kind="identity", sym=g5_sym, num=g5_num),
             dict(name="Da.charge", kind="fact", fact="f2", hypotheses=(
                 "(G4) with the long axes pinned along e_L is invariant under the common turn theta_k -> theta_k + s; "
                 "the Noether charge is I_c times the mean rate")),
             dict(name="Da.kinetic_bound", kind="fact", fact="f7", num=ineq_num, hypotheses=(
                 "Cauchy-Schwarz on the N rates: sum w_k^2 >= (sum w_k)^2 / N, equality only at one rate; so the kinetic "
                 "energy is at least N J^2 / 2 I_c")),
             dict(name="Da.coupling_least", kind="fact", fact="f7", num=cos_num, hypotheses=(
                 "cos 2(theta_k - theta_l) <= 1 on each bond, equality only when theta_k = theta_l modulo pi; on a "
                 "connected lattice every phase equal modulo pi")),
             dict(name="Da.rigid_turn_F9", kind="identity", sym=f9_sym, num=f9_num,
                  scope="two halves at angles 0 and phi (|z| = |cos phi|), every coherence"),
             dict(name="Da.selected_set", kind="link",
                  rests_on=["Da.G5", "Da.charge", "Da.kinetic_bound", "Da.coupling_least"])]
    return RD.check_steps(steps)


def _quat_sym():
    a, b, c, w = sp.symbols("qa qb qc qw", real=True)
    N = a * a + b * b + c * c + w * w
    R = sp.Matrix([[w * w + a * a - b * b - c * c, 2 * (a * b - w * c), 2 * (a * c + w * b)],
                   [2 * (a * b + w * c), w * w - a * a + b * b - c * c, 2 * (b * c - w * a)],
                   [2 * (a * c - w * b), 2 * (b * c + w * a), w * w - a * a - b * b + c * c]])
    return R, N   # R = N times a rotation for every nonzero (a, b, c, w)


def _sym_sym(prefix):
    s = sp.symbols(f"{prefix}0:5", real=True)
    return sp.Matrix([[s[0], s[3], s[4]], [s[3], s[1], s[2]], [s[4], s[2], -s[0] - s[1]]])


def inv_identity():
    """the coupling of two general symmetric traceless tensors under a common rotation (a general quaternion, R
    unnormalized, both sides scaled by N^4)"""
    R, N = _quat_sym()
    T1, T2 = _sym_sym("s"), _sym_sym("r")
    return (R * T1 * R.T * R * T2 * R.T).trace(), N**4 * (T1 * T2).trace()


def steps_Db(lam_value, records):
    lam = sp.Symbol("lambda", positive=True)

    def inv_num(rng):
        lv = rng.uniform(0.01, 0.33)
        Rs = haar(rng, 3)
        Tk, Tl = entity_T(Rs[0], lv), entity_T(Rs[1], lv)
        return float(np.tensordot(Rs[2] @ Tk @ Rs[2].T, Rs[2] @ Tl @ Rs[2].T)), float(np.tensordot(Tk, Tl))

    def signs_sym():
        Ia, Ib, Ic = 2 * (1 + lam) ** 2, 2 * (1 - lam) ** 2, 8 * lam**2
        return sp.Matrix([Ia - Ib, Ia - Ic]), sp.Matrix([8 * lam, 2 * (1 + 3 * lam) * (1 - lam)])

    def signs_num(rng):
        lv = rng.uniform(0.0, 1 / 3)
        I = moments_raw(lv)
        return np.array([I[0] - I[1], I[0] - I[2]]), np.array([8 * lv, 2 * (1 + 3 * lv) * (1 - lv)])

    Lx, Ly, Lz = sp.symbols("L1 L2 L3", real=True)

    def ra1_sym():
        Ia, Ib, Ic = 2 * (1 + lam) ** 2, 2 * (1 - lam) ** 2, 8 * lam**2
        E = Lx**2 / (2 * Ia) + Ly**2 / (2 * Ib) + Lz**2 / (2 * Ic)
        return E - (Lx**2 + Ly**2 + Lz**2) / (2 * Ia), \
            Ly**2 * (Ia - Ib) / (2 * Ib * Ia) + Lz**2 * (Ia - Ic) / (2 * Ic * Ia)

    def ra1_num(rng):
        lv = rng.uniform(0.01, 0.33)
        I = moments_raw(lv)
        L = rng.normal(size=3)
        return float(np.sum(L * L / (2 * I))) - float(L @ L) / (2 * I[0]), \
            L[1] ** 2 * (I[0] - I[1]) / (2 * I[1] * I[0]) + L[2] ** 2 * (I[0] - I[2]) / (2 * I[2] * I[0])

    e1, e2, e3 = sp.symbols("e1 e2 e3", real=True)

    def ra2_sym():
        L = sp.Matrix([Lx, Ly, Lz])
        e = sp.Matrix([e1, e2, e3])
        c = L.cross(e)
        return (L.T * L)[0] * (e.T * e)[0] - (L.T * e)[0] ** 2, (c.T * c)[0]

    def ra2_num(rng):
        L, e = rng.normal(size=3), rng.normal(size=3)
        c = np.cross(L, e)
        return float(L @ L) * float(e @ e) - float(L @ e) ** 2, float(c @ c)

    J = sp.Symbol("J", positive=True)

    def rotor_sym():
        # every entity with a along e_L turning about e_L at J / I_a: energy per entity J^2 / 2 I_a
        Ia = 2 * (1 + lam) ** 2
        Wr = J / Ia
        return Ia * Wr**2 / 2, J**2 / (2 * Ia)

    def rotor_num(rng):
        lv, Jv = rng.uniform(0.01, 0.33), rng.uniform(0.1, 3)
        I = moments_raw(lv)
        R = rot([0, 1, 0], -math.pi / 2)            # the body a along e_L
        w = np.array([0, 0, Jv / I[0]])
        Ib = R.T @ w
        return 0.5 * float(Ib @ (I * Ib)), Jv * Jv / (2 * I[0])

    ph = sp.Symbol("phi", real=True)

    def proj_sym():
        Ic = 8 * lam**2
        Wc = J / (Ic * sp.cos(ph) ** 2)
        return Ic * (Wc * sp.cos(ph)) ** 2 / 2, J**2 / (2 * Ic * sp.cos(ph) ** 2)

    def proj_num(rng):
        lv, Jv, pv = rng.uniform(0.01, 0.33), rng.uniform(0.1, 3), rng.uniform(-1.2, 1.2)
        Ic = 8 * lv * lv
        # the charge about e_L carried by the turn about c alone: I_c w_c cos(phi) = J
        wc = Jv / (Ic * math.cos(pv))
        return 0.5 * Ic * wc * wc, Jv * Jv / (2 * Ic * math.cos(pv) ** 2)

    def ms_num(rng, alter):
        worst = math.inf
        for _ in range(2000):
            x = rng.normal(size=7)
            worst = min(worst, float(np.mean(x * x)) - float(np.mean(x)) ** 2 * (1.2 if alter else 1))
        return bool(worst >= -1e-12), worst

    def cs_num(rng, alter):
        worst = math.inf
        for _ in range(500):
            Rs = haar(rng, 2)
            T1, T2 = entity_T(Rs[0], 0.2), entity_T(Rs[1], 0.2)
            worst = min(worst, float(np.tensordot(T1, T1)) * (0.9 if alter else 1) - float(np.tensordot(T1, T2)))
        return bool(worst >= -1e-12), worst

    steps = [dict(name="Db.Ra_signs", kind="identity", sym=signs_sym, num=signs_num,
                  scope=("I_a - I_b = 8 lam and I_a - I_c = 2 (1 + 3 lam)(1 - lam), each factor positive on "
                         "0 < lam < 1/3: I_a is the largest moment, the one (Ra)'s steps 1 and 2 read")),
             dict(name="Db.invariance", kind="identity", sym=inv_identity, num=inv_num, n=60,
                  scope="two general symmetric traceless tensors, a general common rotation (quaternion)"),
             dict(name="Db.Ra_step1", kind="identity", sym=ra1_sym, num=ra1_num,
                  scope="the moments of (G3), I_max = I_a (positive moments)"),
             dict(name="Db.Ra_step2", kind="identity", sym=ra2_sym, num=ra2_num),
             dict(name="Db.mean_squares", kind="fact", fact="f7", num=ms_num, hypotheses=(
                 "the mean of the squares of the projections L_k . e_L is at least the square of their mean J")),
             dict(name="Db.coupling_bound", kind="fact", fact="f7", num=cs_num, hypotheses=(
                 "T_k : T_l <= |T_k| |T_l| = T_b : T_b (Cauchy-Schwarz; |T| the same for every rigid entity), equality "
                 "at equal tensors")),
             dict(name="Db.rotor_attains", kind="identity", sym=rotor_sym, num=rotor_num),
             dict(name="Db.projected_energy", kind="identity", sym=proj_sym, num=proj_num)]
    return RD.check_steps(steps)


def steps_Dc(c6_ok, c7_ok, tensor=True):
    """(Dc): Taylor along one bond to a^4 on a general symmetric traceless field (identity), summation by parts (f4),
    (G7) (link), the structural step (link)"""
    f = [sp.Function(f"u{i}")(X_) for i in range(5)]
    T = sp.Matrix([[f[0], f[3], f[4]], [f[3], f[1], f[2]], [f[4], f[2], -f[0] - f[1]]])

    def tay_sym():
        lhs = sp.series((T * _shift(T, {X_: X_ + A_})).trace(), A_, 0, 5).removeO()
        rhs = sum(A_**n / sp.factorial(n) * (T * T.diff(X_, n)).trace() for n in range(5))
        return sp.expand(lhs), sp.expand(rhs)

    steps = [dict(name="Dc.taylor", kind="identity", sym=tay_sym, num=None, scope="one axis bond, order a^4"),
             dict(name="Dc.by_parts", kind="fact", fact="f4", hypotheses=(
                 "on a periodic lattice sum_x T : d T = 0 and sum_x T : d^2 T = -sum_x dT : dT, the texture smooth on "
                 "the scale a")),
             dict(name="Dc.numeric_side", kind="computed", fn=lambda: dict(ok=bool(c6_ok))),
             dict(name="Dc.reader", kind="computed", fn=lambda: dict(ok=bool(c7_ok))),
             dict(name="Dc.G7", kind="link", rests_on=["Dc.taylor", "Dc.by_parts", "Dc.numeric_side"]),
             dict(name="Dc.structural", kind="link", rests_on=["Dc.taylor", "Dc.reader"])]
    return RD.check_steps(steps)


def steps_Dd(c16_ok):
    """(Dd): the mean over one common turn for a general second frame (R_k = 1; a general R_k follows by the invariance
    under a common rotation, repeated here as a step of this list), the quadrature against the closed form (computed),
    the slow equations (link), C-16"""
    lam, th = sp.symbols("lambda theta", real=True)

    def tm_sym():
        R, N = _quat_sym()
        Tb = _sym_body(lam)
        Tk = _rz(th) * Tb * _rz(th).T
        Tl = R * _rz(th) * Tb * _rz(th).T * R.T                     # N^2 T_l
        prod = sp.expand(sp.expand((Tk * Tl).trace()).rewrite(sp.exp))
        mean = sp.integrate(prod, (th, 0, 2 * sp.pi)) / (2 * sp.pi)
        nl, ml = R * sp.Matrix([0, 0, 1]), R * sp.Matrix([1, sp.I, 0])
        mk = sp.Matrix([1, sp.I, 0])
        cross = sp.expand(((mk.T * ml.conjugate())[0]) ** 2)
        claim = (nl[2] ** 2 / N**2 - sp.Rational(1, 3)) * N**2 + lam**2 / 2 * sp.expand(sp.re(cross))
        return sp.expand(mean), sp.expand(claim)

    def tm_num(rng):
        lv = rng.uniform(0.01, 0.33)
        Rs = haar(rng, 2)
        return turn_mean_numeric(np.eye(3), Rs[1], lv, 64), averaged_pair(np.eye(3), Rs[1], lv)

    def tm_quad():
        rng = np.random.default_rng(RD.SEED_NUM)
        worst = 0.0
        for _ in range(40):
            lv = rng.uniform(0.01, 0.33)
            Rs = haar(rng, 2)
            worst = max(worst, abs(turn_mean_numeric(Rs[0], Rs[1], lv, 256) - averaged_pair(Rs[0], Rs[1], lv)))
        return dict(ok=bool(worst <= 1e-12), worst=worst)

    steps = [dict(name="Dd.turn_mean", kind="identity", sym=tm_sym, num=tm_num,
                  scope="R_k = 1, R_l a general rotation (quaternion), the common body angle theta"),
             dict(name="Dd.invariance", kind="identity", sym=inv_identity, num=None,
                  scope="the coupling under a common rotation, general tensors and quaternion (reduces R_k to 1)"),
             dict(name="Dd.turn_mean_general", kind="computed", fn=tm_quad),
             dict(name="Dd.slow_equations", kind="link", rests_on=["Dd.turn_mean", "Dd.invariance",
                                                                    "Dd.turn_mean_general"]),
             dict(name="Dd.C16", kind="computed", fn=lambda: dict(ok=bool(c16_ok)))]
    return RD.check_steps(steps)


# ============================================================================ the conditions of E-mech
def selected_state(N, lam, J, coherence=1.0, axis="c"):
    """the rigid collective turn about e_L at the charge J: every entity with `axis` along e_L turning at J / I_axis,
    half the entities at the angle 0 and half at phi with |cos phi| = coherence"""
    I = moments_raw(lam)
    k = {"a": 0, "b": 1, "c": 2}[axis]
    W = J / I[k]
    base = {"c": np.eye(3), "a": rot([0, 1, 0], -math.pi / 2), "b": rot([1, 0, 0], math.pi / 2)}[axis]
    ph = math.acos(min(1.0, coherence))
    Rs = [rot([0, 0, 1], (ph if i % 2 else 0.0)) @ base for i in range(N)]
    return Rs, W


def bar_tensor(Rs, lam, W, t):
    return np.mean([rot([0, 0, 1], W * t) @ entity_T(R, lam) @ rot([0, 0, 1], W * t).T for R in Rs], axis=0)


def emech_conditions(lam, K, P, pairs, N, rng, log=print):
    """the records of B1 to B5 and the law on E-mech, pinned and free, raw and projected; the global state beside"""
    I = moments_raw(lam)
    Js = list(P["Js"])
    recs = []
    # B1, the law on the selected set (pinned and free: every long axis along e_L, c_theta = 1)
    b1 = []
    for J in Js:
        Rs, W = selected_state(P["family_N"], lam, J)
        T0 = bar_tensor(Rs, lam, W, 0.0)
        res_ = 0.0
        for t in np.linspace(0, 2 * np.pi / W, 9)[1:]:
            Tt = bar_tensor(Rs, lam, W, t)
            Rw = rot([0, 0, 1], W * t)
            res_ = max(res_, float(np.max(np.abs(Tt - Rw @ T0 @ Rw.T))))
        b1.append(dict(J=J, split=RD.block_average([entity_T(R, lam) for R in Rs])["split"], rigid_residual=res_,
                       scale=1.0))
    law = dict(Js=Js, splits=[r["split"] for r in b1], rates=[J / I[2] for J in Js])
    # B2 on the family (s2): rigid collective turns at every coherence; the kinetic energy per entity against I(T_bar)
    fam = []
    for cth in np.linspace(0, 1, P["family_n"]):
        Rs, W = selected_state(P["family_N"], lam, 1.0, cth)
        Tbar = np.mean([entity_T(R, lam) for R in Rs], axis=0)
        X = gen(EL) @ Tbar - Tbar @ gen(EL)
        fam.append(dict(coherence=float(cth), split=RD.block_average([entity_T(R, lam) for R in Rs])["split"],
                        KE=0.5 * I[2] * W * W, I=0.5 * float(np.trace(X @ X)), Omega=W))
    # B3: the least of the coupling at J = 0 from random phases (pinned), its block split
    best = None
    Tf = lambda th: np.array([entity_T(rot([0, 0, 1], t), lam) for t in th])  # noqa: E731
    f = lambda th: coupling_energy(Tf(th), pairs, K)  # noqa: E731
    gfun = lambda th: -torques(Tf(th), pairs, K)[:, 2]  # noqa: E731  (dE/dtheta_k = -tau_k . e_L)
    for _ in range(P["b3_starts"]):
        th0 = rng.uniform(0, np.pi, N)
        r = minimize(f, th0, jac=gfun, method="BFGS", options=dict(gtol=1e-13, maxiter=20000))
        x = r.x
        for _k in range(8):   # Newton polish on the analytic gradient (the common turn is a zero mode: least squares)
            Hm = np.column_stack([(gfun(x + 1e-6 * e) - gfun(x - 1e-6 * e)) / 2e-6 for e in np.eye(N)])
            st = np.linalg.lstsq(Hm, gfun(x), rcond=1e-10)[0]
            x = x - st
            if np.max(np.abs(st)) <= 1e-15:
                break
        r.x, r.fun = x, f(x)
        if best is None or r.fun < best.fun:
            best = r
    Tl = [entity_T(rot([0, 0, 1], t), lam) for t in best.x]
    sp0 = RD.block_average(Tl)["split"]
    kap, kinfo = split_curvature(lam, K, pairs, N, best.x)
    b3 = dict(split_at_J0=sp0, scale=2 * lam, curvature=kap, curvature_scale=kinfo.get("scale"),
              curvature_why=kinfo.get("why"), least_coupling=float(best.fun))
    b4 = dict(noether=True, least_energy_fixed_charge_rate_free=True)
    # the global state at fixed charge for free axes: the coherent rotor (a along e_L) against the branch
    glob = []
    for J in (1e-6, 1e-3, 1.0):
        Ebranch = J * J / (2 * I[2])
        Erotor = J * J / (2 * I[0])
        glob.append(dict(J=J, branch_kinetic=Ebranch, rotor_kinetic=Erotor, rotor_lower=bool(Erotor < Ebranch),
                         ratio=Ebranch / Erotor))
    for variant in ("E-mech pinned", "E-mech free"):
        for term in (("raw",) if variant.endswith("pinned") else ("raw", "projected")):
            if variant.endswith("pinned"):
                b5 = dict(pinned=True, constrained_least_on_branch=True)
            elif term == "raw":
                b5 = dict(pinned=False, global_on_branch=not any(g["rotor_lower"] for g in glob), tilt_curvatures=[],
                          global_state=glob)
            else:
                # under (G2): the kinetic energy at fixed charge of an entity whose long axis is tilted by phi, from the
                # moving-plane moment about e_L (computed); its least over phi and its curvature at phi = 0
                phis = np.linspace(-1.2, 1.2, 49)
                Ie = np.array([moment_about_eL_projected(lam, p) for p in phis])
                tc, ts, g_on = [], [], True
                for J in Js:
                    E = J * J / (2 * Ie)
                    g_on = g_on and int(np.argmin(E)) == len(phis) // 2
                    hp = 1e-3
                    Em = [J * J / (2 * moment_about_eL_projected(lam, p)) for p in (-hp, 0.0, hp)]
                    tc.append((Em[0] - 2 * Em[1] + Em[2]) / hp**2)
                    ts.append(Em[1])
                b5 = dict(pinned=False, global_on_branch=bool(g_on), tilt_curvatures=tc, tilt_scales=ts,
                          tilt_res=[1e-3 * x for x in ts])
            recs.append(dict(key=f"{variant}|{term}|s2", member="E-mech", variant=variant, term=term, reading="s2",
                             B1=dict(rows=b1), B2=dict(family=fam), B3=b3, B4=b4, B5=b5, law=law,
                             printed=dict(global_state=glob, lam=lam)))
            # reading (s1): each entity's own split, 2 lam, on the same family (it takes one value)
            fam1 = [dict(f, split=RD.block_average([entity_T(np.eye(3), lam)])["split"]) for f in fam]
            recs.append(dict(key=f"{variant}|{term}|s1", member="E-mech", variant=variant, term=term, reading="s1",
                             B2=dict(family=fam1)))
    return recs


# ============================================================================ the terms and the count of E-mech
def gradient_side(lam, K, P):
    """the numerical side of (G7)'s gradient coefficient on plane-wave textures along an axis and a diagonal, at L of
    the plan: extrapolated within 1e-8 relative of (K/2)|[G_u, T0]|^2, the remainder's slope 2 within 0.05; the a^4
    coefficient per direction printed (the cubic anisotropy)"""
    out = {}
    T0 = body_T(lam)
    E_inf = -3 * K * float(np.tensordot(T0, T0))
    ok = True
    for name, d in (("axis", P["wave_axis"]), ("diagonal", P["wave_diag"])):
        E = [plane_wave_energy(L, lam, K, P["wave_u"], d) for L in P["Ls"]]
        ex = extract_a2(P["Ls"], [e[0] for e in E], [e[1] for e in E], E_inf, rel=[e[2] for e in E])
        sym = g7_coefficient(lam, K, P["wave_u"])
        rel = abs(ex["coefficient"] / sym - 1)
        ok = ok and rel <= 1e-8 and ex["remainder_slope"] is not None and abs(ex["remainder_slope"] - 2) <= 0.05
        out[name] = dict(extrapolated=ex["coefficient"], symbolic=sym, relative=rel, remainder_slope=ex["remainder_slope"])
    th = sp.Symbol("theta", real=True)
    l = sp.nsimplify(lam)
    u = sp.Matrix(P["wave_u"]).applyfunc(sp.nsimplify)
    u = u / sp.sqrt((u.T * u)[0])
    Kx = sp.Matrix([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    Rt = sp.eye(3) + sp.sin(th) * Kx + (1 - sp.cos(th)) * Kx * Kx
    Tb = sp.diag(l - sp.Rational(1, 3), -l - sp.Rational(1, 3), sp.Rational(2, 3))
    f = sum((Tb.multiply_elementwise(Rt * Tb * Rt.T)))
    ser = sp.series(f, th, 0, 5).removeO()
    out["per_bond_series"] = dict(a2=str(sp.nsimplify(ser.coeff(th, 2))), a4=str(sp.nsimplify(ser.coeff(th, 4))))
    return ok, out


# ============================================================================ the member's energy, built (section 5)
def member_bonds(K=1, twice=False, three_site=False, velocity_bond=False, axes=(X_, Y_, Z_), with_kinetic=True):
    """(G4)'s pair energy -K sum_mu T(x) : T(x + a e_mu) over the axis bonds of a smooth field (a general symmetric
    traceless 3 x 3 field of t, x, y, z), with (G3)'s on-site kinetic energy (1/2) tr Tdot^2; the altered members of the
    selftest: every pair counted twice, an added three-site term, an added velocity across a bond"""
    f = [sp.Function(f"u{i}")(T_, X_, Y_, Z_) for i in range(5)]
    T = sp.Matrix([[f[0], f[3], f[4]], [f[3], f[1], f[2]], [f[4], f[2], -f[0] - f[1]]])
    tot = 0
    for v in axes:
        tot += -K * (T * _shift(T, {v: v + A_})).trace() * (2 if twice else 1)
    if three_site:
        D1, D2 = _shift(T, {X_: X_ + A_}) - T, _shift(T, {Y_: Y_ + A_}) - T
        Cm = D1 * D2 - D2 * D1
        tot += (Cm * Cm).trace()
    if velocity_bond:
        Td = T.diff(T_)
        Tl = _shift(T, {X_: X_ + A_})
        Cm = Td * Tl - Tl * Td
        tot += (Cm * Cm).trace()
    if with_kinetic:
        Td = T.diff(T_)
        tot += (Td * Td).trace() / 2
    return tot, T


def gradient_coefficient(K=1, twice=False, bond=None):
    """the coefficient of I_grad = (1/2) sum_mu tr(d_mu T d_mu T) in the member's pair energy, built: the series of one
    axis bond to a^4 (Dc.taylor), its a^1 term a total derivative, its a^2 term -K/2 tr(T T'') turned by summation by
    parts (f4) into +K/2 tr(T' T') (the difference checked to be the total derivative d/dx(-K/2 tr(T T'))), then the
    ratio to (1/2) tr(T' T'); the a^4 term printed"""
    f = [sp.Function(f"u{i}")(X_) for i in range(5)]
    T = sp.Matrix([[f[0], f[3], f[4]], [f[3], f[1], f[2]], [f[4], f[2], -f[0] - f[1]]])
    fac = (2 if twice else 1)
    bnd = bond(T, _shift(T, {X_: X_ + A_})) if bond is not None else -K * (T * _shift(T, {X_: X_ + A_})).trace()
    bnd = bnd * fac
    ser = sp.expand(sp.series(bnd, A_, 0, 5).removeO().doit())
    c1, c2, c4 = ser.coeff(A_, 1), ser.coeff(A_, 2), ser.coeff(A_, 4)
    Tp = T.diff(X_)
    # the a^1 term is a total derivative and the a^2 term's T : T'' part is turned by parts: for a bilinear bond
    # b(T, T') = T : M T' the a^1 term is (1/2) d/dx b(T, T) and c2 - d/dx(b(T, T')/2) leaves the gradient form
    c1_total = RD.sym_zero(c1 - sp.diff(ser.coeff(A_, 0), X_) / 2)
    by_parts = sp.expand(c2 - sp.diff(sp.expand(ser.coeff(A_, 1)) / 2, X_))   # c2 minus a total derivative
    g = sp.simplify(by_parts / ((Tp * Tp).trace() / 2))
    const = not g.has(X_) and not any(g.has(fi) for fi in f)
    return dict(coefficient=g if const else None, a1_total_derivative=bool(c1_total), a4=str(sp.factor(c4)),
                by_parts=str(by_parts))


def kinetic_coefficient(factor=3):
    """(G3)'s kinetic energy (1/2) w^T I(T) w, I(T) = 2 (2 tr T^2 - factor T^2), against (1/2) tr Tdot^2 with
    Tdot = [G_w, T]: the constant ratio, or None when the ratio is not a constant (factor 1, C-1's failing input)"""
    s = sp.symbols("s0:5", real=True)
    T = sp.Matrix([[s[0], s[3], s[4]], [s[3], s[1], s[2]], [s[4], s[2], -s[0] - s[1]]])
    w = sp.Matrix(sp.symbols("w0:3", real=True))
    G = sp.Matrix([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    kin = (w.T * (2 * (2 * (T * T).trace() * sp.eye(3) - factor * T * T)) * w)[0] / 2
    ref = ((G * T - T * G) ** 2).trace() / 2
    k = sp.Symbol("k")
    sol = sp.solve(sp.Poly(sp.expand(kin - k * ref), *s, *w).coeffs(), k, dict=True)
    return sol[0][k] if sol else None


def onsite_is_constant(rigid=True):
    """the on-site part -3K T_k : T_k of (G7) on the member's configurations: for a rigid entity T = R T_b R^T,
    tr(T^2) = tr(T_b^2) for every rotation (a general quaternion, R unnormalized: R R^T = N^2); an entity with an
    amplitude rho (the altered member) has rho^2 tr(T_b^2)"""
    a, b, c, w = sp.symbols("qa qb qc qw", real=True)
    lam, rho = sp.symbols("lambda rho", positive=True)
    N = a * a + b * b + c * c + w * w
    R = sp.Matrix([[w * w + a * a - b * b - c * c, 2 * (a * b - w * c), 2 * (a * c + w * b)],
                   [2 * (a * b + w * c), w * w - a * a + b * b - c * c, 2 * (b * c - w * a)],
                   [2 * (a * c - w * b), 2 * (b * c + w * a), w * w - a * a - b * b + c * c]])
    Tb = _sym_body(lam) * (1 if rigid else rho)
    T = R * Tb * R.T
    ok = RD.sym_zero((T * T).trace() - N**4 * (Tb * Tb).trace())
    return bool(ok and not (Tb * Tb).trace().has(rho))


def terms_Emech(numeric_ok, reader_order=4, member=None, **alter):
    """E-mech's expansion BUILT from its energy: the kinetic coefficient from (G3), the gradient coefficient from the
    bond's series and summation by parts, the structural readers on the member's own pair energy for R-curv and R-kin,
    the on-site part's constancy for the potential; the claimed coefficients are the field's"""
    lam, K, a = sp.symbols("lambda K a", positive=True)
    kc = kinetic_coefficient(alter.get("factor", 3))
    gc = gradient_coefficient(K, twice=alter.get("twice", False), bond=alter.get("bond"))
    rigid = alter.get("rigid", True)
    const = onsite_is_constant(rigid)
    bonds = (member or (lambda: member_bonds(K, twice=alter.get("twice", False),
                                              three_site=alter.get("three_site", False),
                                              velocity_bond=alter.get("velocity_bond", False))[0]))()
    sr = structural_read(bonds, reader_order)
    gco = gc["coefficient"]
    expr = (kc if kc is not None else 0) * RD.IKIN + (gco * a**2 if gco is not None else 0) * RD.IGRAD
    if not const:
        aa = sp.symbols("a0:5", real=True)
        Q = sp.Matrix([[aa[0], aa[3], aa[4]], [aa[3], aa[1], aa[2]], [aa[4], aa[2], -aa[0] - aa[1]]])
        Vx = -3 * K * (Q * Q).trace() + alter.get("extra_onsite", lambda Q: 0)(Q)
        ex = RD.expansion_from_energy(None, Vx, Q, None, None, (aa, (), ()))
        expr = expr + ex["expr"]
    nm = "member E-mech, raw term (G3), the pair coupling (G4), simple cubic lattice"
    ns_k = None if kc is not None else "the kinetic energy is no constant times (1/2) tr Tdot^2"
    ns_g = None if (gco is not None and gc["a1_total_derivative"]) else "the bond's series does not reduce to I_grad"
    mixed = bool(sr["mixed"])
    vg = bool(sr["velocity_gradient"])
    recs = [RD.term_record("E-mech", "R-can", expr, 1, claims=("E",), order="exact, per site", not_shown=ns_k,
                           names=nm + "; under the identification Q := T of the coherent texture (the author's "
                           "\"That ensemble is the uniform field\"); the block average beside: (1/2) tr of the "
                           "average's rate squared is 4 lam^2 c_theta^2 W^2 against 4 lam^2 W^2 per entity, the "
                           "incoherent part 4 lam^2 (1 - c_theta^2) W^2"),
            RD.term_record("E-mech", "gradient", expr, K * a**2, claims=("E", "Dc"), order="a^2", not_shown=ns_g,
                           names=nm + f"; on coherent textures, entity normalization (chart: x 9/4); a^4 term {gc['a4']}",
                           numeric_ok=numeric_ok),
            RD.term_record("E-mech", "R-curv", expr, 0, claims=("E", "Dc", "R-curv on E"), order="every order",
                           names=nm + "; the structural step on the member's own pair energy", structural_absent=not mixed,
                           not_shown=("a product of derivatives along two directions found; its coefficient is not "
                                      "derived") if mixed else None),
            RD.term_record("E-mech", "R-kin", expr, 0, claims=("E", "R-kin on E"), order="every order",
                           names=nm + "; the velocity-gradient reader on the member's own energy",
                           not_shown=("a velocity with a gradient found; its coefficient is not derived") if vg else None),
            RD.term_record("E-mech", "R-pot", expr, 0, claims=("E",), order="exact", names=nm + "; T_k : T_k is "
                           "constant on the rigid entity's configurations" if const else nm,
                           other_invariant=None if const else "an on-site potential of the member"),
            RD.term_record("E-mech", "V(E1)", expr, alter.get("V_claim", (sp.Symbol("A") / 2, -sp.Symbol("B") / 3,
                                                                          sp.Symbol("C") / 4)),
                           claims=("E",), order="exact", names=nm)]
    return recs


def split_curvature(lam, K, pairs, N, theta_star, h_rel=1e-3):
    """the curvature of the least coupling along the block split at the least found at J = 0: the least coupling at a
    fixed split h (SLSQP over the phases, the split's equality held) against its value there, 2 (E(h) - E0) / h^2;
    computed only where the least has zero split (a least at the largest split has one side only: None, with why)"""
    Tf = lambda th: np.array([entity_T(rot([0, 0, 1], t), lam) for t in th])  # noqa: E731
    E0 = coupling_energy(Tf(theta_star), pairs, K)
    s0 = RD.block_average(Tf(theta_star))["split"]
    if s0 > 1e-9 * 2 * lam:
        return None, dict(why="the least has a nonzero split; the curvature along it is not read", E0=E0, split=s0)
    h = h_rel * 2 * lam
    split = lambda th: 2 * lam * abs(np.mean(np.exp(2j * th)))  # noqa: E731
    best = None
    rng = np.random.default_rng(0)
    for k in range(4):
        x0 = theta_star + rng.normal(0, 1e-2, N)
        r = minimize(lambda th: coupling_energy(Tf(th), pairs, K), x0, method="SLSQP",
                     constraints=[dict(type="eq", fun=lambda th: (split(th) - h) / h)],
                     options=dict(ftol=1e-15, maxiter=2000))
        if r.success and abs(split(r.x) - h) <= 1e-8 * h and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return None, dict(why="no constrained least at the split h", E0=E0)
    kap = 2 * (best.fun - E0) / h**2
    return kap, dict(E0=E0, E_h=best.fun, h=h, scale=abs(E0) / (2 * lam) ** 2 + abs(kap))


def tallies_Emech(lams):
    """the count of section 6: each input names the term of section 5 it multiplies (its word decides the input's word in
    words_from_files); the member's numbers per group"""
    out = []
    for variant in ("E-mech pinned", "E-mech free"):
        for lam in lams:
            base = dict(claims=("E",), printed_when_no_law=dict(split="2 lam (at every charge)", rate="J / I_c",
                                                                field="split sqrt(J / 2 W_c), rate W_c"))
            out.append(dict(base, key=f"{variant}|review|lam={lam}", law_from=f"{variant}|raw|s2|lam={lam}",
                            inputs=dict(A=dict(term="E-mech|V(E1)"), B=dict(term="E-mech|V(E1)"),
                                        C=dict(term="E-mech|V(E1)"), kinetic_normalization=dict(term="E-mech|R-can"),
                                        gradient_stiffness=dict(term="E-mech|gradient")),
                            groups=[dict(inputs=["kinetic_normalization"], member_numbers=["the normalization of (G3)"]),
                                    dict(inputs=["gradient_stiffness"], member_numbers=["K", "a"],
                                         relation="stiffness = K a^2")]))
            out.append(dict(base, key=f"{variant}|record|lam={lam}", law_from=f"{variant}|raw|s2|lam={lam}",
                            inputs=dict(w=dict(term="E-mech|R-pot"), c2=dict(term="E-mech|R-curv"),
                                        delta=dict(term="E-mech|R-pot"), g=dict(term=None), g_sign=dict(term=None)),
                            groups=[], printed=dict(own_static_split="2 lam")))
    return out


# ============================================================================ the part
def part_Emech(P=PLAN_E, log=print, checks=None):
    checks = checks or {}
    rng = np.random.default_rng(P["seed"])
    out = dict(conditions=[], routes={}, printed={})
    pairs = cubic_pairs(P["sides"][0])
    grad_ok = True
    for lam in P["lams"]:
        log(f"E-mech: lam = {lam}")
        out["conditions"] += [dict(r, key=f"{r['key']}|lam={lam}") for r in
                              emech_conditions(lam, P["K"], P, pairs, P["sides"][0] ** 3, rng, log)]
        gok, gside = gradient_side(lam, P["K"], P)
        grad_ok = grad_ok and gok
        Rk, Rl = np.eye(3), rot([1, 0, 0], 0.3)
        out["printed"][f"lam={lam}"] = dict(
            moments_raw=moments_raw(lam).tolist(), moments_proj=moments_proj(lam).tolist(),
            triangle_defect=float(moments_raw(lam)[0] - moments_raw(lam)[1] - moments_raw(lam)[2]),
            rotor_over_clock_energy=float(moments_raw(lam)[0] / moments_raw(lam)[2]), gradient=gside,
            averaged_pair_tilt_0p3=averaged_pair(Rk, Rl, lam))
    lam0 = P["lams"][0]
    log("E-mech: the routes")
    out["routes"]["Da"] = steps_Da(lam0, None)
    out["routes"]["Db"] = steps_Db(lam0, None)
    out["routes"]["Dc"] = steps_Dc(bool(checks.get("C-6")) and grad_ok, bool(checks.get("C-7")))
    out["routes"]["Dd"] = steps_Dd(bool(checks.get("C-16")))
    log("E-mech: the terms, built from the member's energy")
    # M3: the built coefficient (K a^2 times I_grad) on the plane wave against g7_coefficient, per lam
    Ks = sp.Symbol("K", positive=True)
    gb = gradient_coefficient(Ks)["coefficient"]
    g7_match = []
    for lam in P["lams"]:
        T0 = body_T(lam)
        uu = np.asarray(P["wave_u"], float) / np.linalg.norm(P["wave_u"])
        X = gen(uu) @ T0 - T0 @ gen(uu)
        built = float(gb.subs(Ks, P["K"])) * 0.5 * float(np.tensordot(X, X))
        g7 = g7_coefficient(lam, P["K"], P["wave_u"])
        g7_match.append(dict(lam=lam, built=built, g7=g7, ok=bool(abs(built - g7) <= 1e-12 * abs(g7))))
    out["printed"]["g7_against_built"] = g7_match
    out["terms"] = terms_Emech(grad_ok and all(m["ok"] for m in g7_match), reader_order=P.get("reader_order", 4),
                               member=P.get("member"))
    out["tallies"] = tallies_Emech(P["lams"])
    return out


# ============================================================================ selftest (constants of its own)
def selftest():
    res = []
    lam, K = 0.2, 0.7
    # (G3) on a random tensor against the kinetic term by time differences, and the body moments
    rng = np.random.default_rng(777)
    R = haar(rng, 1)[0]
    T = entity_T(R, lam)
    w = rng.normal(size=3)
    h = 1e-5
    Td = lambda t: entity_T(rot(w, np.linalg.norm(w) * t) @ R, lam)  # noqa: E731
    dT = (-Td(2 * h) + 8 * Td(h) - 8 * Td(-h) + Td(-2 * h)) / (12 * h)
    res.append(_ok("(G3): (1/2) tr Tdot^2 = (1/2) w I(T) w on a random state (1e-9)",
                   abs(0.5 * np.trace(dT @ dT) - 0.5 * w @ inertia_G3(T) @ w) <= 1e-9))
    res.append(_ok("moments raw (2(1+l)^2, 2(1-l)^2, 8 l^2) and projected (0, 0, 8 l^2) at lam = 0.2",
                   np.allclose(np.diag(inertia_G3(body_T(lam))), moments_raw(lam), atol=1e-14)
                   and np.allclose(moments_proj(lam), [0, 0, 8 * lam**2], atol=1e-8), str(moments_proj(lam))))
    # C-4 style on the own entity: steady about c; about b departs
    W = 1.7
    sol, I = integrate_body(np.eye(3), [0, 0, W], moments_raw(lam), 20 * 2 * np.pi / W, 1e-12, 1e-14)
    d = steady_dev(sol, I, [0, 0, W])
    sol2, _ = integrate_body(np.eye(3), [1e-6, W, 0], moments_raw(lam), 20 * 2 * np.pi / W, 1e-12, 1e-14)
    d2 = steady_dev(sol2, I, [1e-6, W, 0])
    res.append(_ok("rigid body: about c steady (1e-10), energy and |L| (1e-12); about b with 1e-6 departs (> 1e-2)",
                   d["steady"] <= 1e-10 and d["energy_drift"] <= 1e-12 and d["L_drift"] <= 1e-12 and d2["rate_dev"] > 1e-2,
                   f"{d['steady']:.1e} {d['energy_drift']:.1e} {d['L_drift']:.1e} {d2['rate_dev']:.2f}"))
    # the torque against a finite difference of the energy
    pairs = ring_pairs(5)
    Rs = haar(rng, 5)
    Ts = np.array([entity_T(Rr, lam) for Rr in Rs])
    tau = torques(Ts, pairs, K)
    u = rng.normal(size=3)
    eps_ = 1e-6
    Tp, Tm = Ts.copy(), Ts.copy()
    Tp[2] = rot(u, eps_) @ Ts[2] @ rot(u, eps_).T
    Tm[2] = rot(u, -eps_) @ Ts[2] @ rot(u, -eps_).T
    dV = (coupling_energy(Tp, pairs, K) - coupling_energy(Tm, pairs, K)) / (2 * eps_)
    res.append(_ok("torque = -dV/d(rotation) by a central difference (1e-8)",
                   abs(-dV - tau[2] @ u / np.linalg.norm(u)) <= 1e-8 * max(1.0, abs(dV)),
                   f"{-dV:.10f} {tau[2] @ u / np.linalg.norm(u):.10f}"))
    # the coupled integrator on a ring of its own: energy and charge, free and pinned; the failing input drifts
    for pinned in (False, True):
        m = Coupled(pairs, 5, lam, K, pinned=pinned)
        R0 = np.array([rot([1, 0, 0], 0.2 * k) @ rot([0, 0, 1], 0.7 * k) for k in range(5)]) if not pinned else \
            np.array([rot([0, 0, 1], 0.7 * k) for k in range(5)])
        Wv = math.sqrt(6 * K / (moments_raw(lam)[2] * 0.05))
        r = coupled_run(m, m.start(R0, Wv), 20 * 2 * np.pi / Wv, 1e-12, 1e-14)
        S = rng.normal(size=(3, 3))
        S = S + S.T
        mf = Coupled(pairs, 5, lam, K, pinned=pinned, extra=(0.3, S))
        rf = coupled_run(mf, mf.start(R0, Wv), 20 * 2 * np.pi / Wv, 1e-12, 1e-14)
        res.append(_ok(f"coupled ({'pinned' if pinned else 'free'}): energy and charge within 1e-10 over 20 turns; "
                       "with a fixed tensor the charge drifts",
                       r["energy_drift"] <= 1e-10 and r["charge_drift"] <= 1e-10 and rf["charge_drift"] > 1e-6,
                       f"{r['energy_drift']:.1e} {r['charge_drift']:.1e} drift {rf['charge_drift']:.1e}"))
    # the averaged pair: closed form against the quadrature; the slow torque against a difference of the averaged energy
    Rs2 = haar(rng, 2)
    res.append(_ok("turn mean: closed form against the quadrature over the angle (1e-13)",
                   abs(averaged_pair(Rs2[0], Rs2[1], lam) - turn_mean_numeric(Rs2[0], Rs2[1], lam, 512)) <= 1e-13))
    sl = Slow(pairs, 5, lam, K, 10.0)
    Rs5 = haar(rng, 5)
    Vbar = lambda Rr: -K * sum(averaged_pair(Rr[i], Rr[j], lam) for i, j in pairs)  # noqa: E731
    tq = sl.torques(Rs5)
    Rp, Rm = Rs5.copy(), Rs5.copy()
    u = np.array([0.3, -0.4, 0.5])
    Rp[1] = rot(u, 1e-6) @ Rs5[1]
    Rm[1] = rot(u, -1e-6) @ Rs5[1]
    dVb = (Vbar(Rp) - Vbar(Rm)) / 2e-6
    res.append(_ok("slow torque = -dVbar/d(rotation) by a central difference (1e-7)",
                   abs(-dVb - tq[1] @ u / np.linalg.norm(u)) <= 1e-7, f"{-dVb:.9f} {tq[1] @ u / np.linalg.norm(u):.9f}"))
    # the plane-wave instrument: the scalar toy and the tensor wave of its own
    Ls = (16, 32, 64, 128, 256)
    E = [scalar_wave_energy(L, (1, 0, 0)) for L in Ls]
    ex = extract_a2(Ls, [e[0] for e in E], [e[1] for e in E], -3.0, rel=[e[2] for e in E])
    E2 = [scalar_wave_energy(L, (1, 0, 0), count_twice=True) for L in Ls]
    ex2 = extract_a2(Ls, [e[0] for e in E2], [e[1] for e in E2], -6.0, rel=[e[2] for e in E2])
    res.append(_ok("scalar wave: coefficient 1/2 within 1e-8, remainder slope 2 within 0.05; counted twice doubles",
                   abs(ex["coefficient"] - 0.5) <= 1e-8 * 0.5 and abs(ex["remainder_slope"] - 2) <= 0.05
                   and abs(ex2["coefficient"] - 1.0) <= 1e-8, f"{ex['coefficient']:.12f} slope {ex['remainder_slope']:.4f}"))
    u = (0.2, 0.9, 0.4)
    Et = [plane_wave_energy(L, lam, K, u, (1, 1, 0)) for L in Ls]
    ext = extract_a2(Ls, [e[0] for e in Et], [e[1] for e in Et], None, rel=[e[2] for e in Et])
    res.append(_ok("tensor wave (diagonal): the coefficient against (K/2)|[G_u, T0]|^2 (1e-8)",
                   abs(ext["coefficient"] / g7_coefficient(lam, K, u) - 1) <= 1e-8,
                   f"{ext['coefficient']:.12f} {g7_coefficient(lam, K, u):.12f}"))
    # the structural readers on toys
    r3, rd = structural_read(toy_three_site()), structural_read(toy_diagonal_pair())
    r1d = structural_read(toy_three_site(), one_direction_only=True)
    res.append(_ok("structural: three-site and diagonal toys carry mixed products; the one-direction reader reads absent",
                   bool(r3["mixed"]) and bool(rd["mixed"]) and not r1d["mixed"]))
    ct = commutator_test(toy_commutator, order=4)
    res.append(_ok("structural: the commutator of two differences is found as a commutator", ct["commutator"], str(ct)))
    cv = commutator_test(toy_velocity_bond, order=2, kind="velocity")
    sv = structural_read(toy_velocity_bond(), order=2, static_only=True)
    res.append(_ok("kinetic: a velocity across a bond carries the commutator of a velocity with a gradient; the static "
                   "reader reads absent", cv["commutator"] and not sv["velocity_gradient"], str(cv)))
    # the routes, on the general symbols (identities and facts), and an altered claimed side fails
    for nm, fn in (("Da", lambda: steps_Da(lam, None)), ("Db", lambda: steps_Db(lam, None)),
                   ("Dd", lambda: steps_Dd(True))):
        t0 = time.time()
        r = fn()
        res.append(_ok(f"route ({nm}): every step checked", r["all_checked"], f"{r['not_closed']} {time.time() - t0:.1f} s"))
    # the conditions on a ring of its own read by the readers
    P = dict(PLAN_E, Js=RD.LAW_JS, family_N=6, family_n=6, b3_starts=4)
    recs = emech_conditions(lam, K, P, ring_pairs(6), 6, rng)
    words = {r["key"]: RD.read_conditions(r) for r in recs}
    wp = {b: v["word"] for b, v in words["E-mech pinned|raw|s2"].items()}
    wf = {b: v["word"] for b, v in words["E-mech free|raw|s2"].items()}
    wpr = {b: v["word"] for b, v in words["E-mech free|projected|s2"].items()}
    res.append(_ok("E-mech words on a ring of its own: pinned B1 MET, B2 LACKS, B3 LACKS, B5 PIN, law FIXED; free B5 "
                   "LACKS; free projected B5 MET",
                   wp == dict(B1="MET", B2="LACKS", B3="LACKS", B4="MET", B5="MET BY A STATED PIN",
                              law="FIXED AT EVERY CHARGE") and wf["B5"] == "LACKS" and wpr["B5"] == "MET",
                   f"{wp} {wf['B5']} {wpr['B5']}"))
    ws1 = RD.read_conditions([r for r in recs if r["key"] == "E-mech pinned|raw|s1"][0])["B2"]["word"]
    res.append(_ok("reading (s1): B2 NOT READ from the data (each entity's split takes one value)", ws1 == "NOT READ"))
    # B3 reads MET and LACKS through the part's own function: a repulsive coupling on a ring of four (the least at
    # alternate phases, zero block split, a positive curvature along the split) and the attractive one (split 2 lam)
    P4 = dict(P, family_N=4, b3_starts=6)
    rm = emech_conditions(lam, -K, P4, ring_pairs(4), 4, np.random.default_rng(11))
    rp = emech_conditions(lam, K, P4, ring_pairs(4), 4, np.random.default_rng(12))
    b3m = RD.read_B3(rm[0]["B3"])
    b3p = RD.read_B3(rp[0]["B3"])
    res.append(_ok("B3 through the part's function: repulsive ring MET (curvature computed), attractive ring LACKS",
                   b3m["word"] == "MET" and b3p["word"] == "LACKS", f"{b3m} {b3p['word']}"))
    # the terms built from a member's energy (a toy member of its own: a weighted bilinear bond along two axes), and
    # each word made to fail by a wrong factor in the member
    Mw = sp.diag(1, 2, -3)

    def toy_member(**alt):
        f = [sp.Function(f"u{i}")(T_, X_, Y_, Z_) for i in range(5)]
        T = sp.Matrix([[f[0], f[3], f[4]], [f[3], f[1], f[2]], [f[4], f[2], -f[0] - f[1]]])
        tot = sum(-(T * Mw * _shift(T, {v: v + A_})).trace() for v in (X_, Y_))
        if alt.get("three_site"):
            D1, D2 = _shift(T, {X_: X_ + A_}) - T, _shift(T, {Y_: Y_ + A_}) - T
            tot += ((D1 * D2 - D2 * D1) ** 2).trace()
        if alt.get("velocity_bond"):
            Td, Tl = T.diff(T_), _shift(T, {X_: X_ + A_})
            tot += ((Td * Tl - Tl * Td) ** 2).trace()
        Td = T.diff(T_)
        return tot + (Td * Td).trace() / 2

    def words(**alt):
        tr = terms_Emech(True, reader_order=4 if alt.get("three_site") else 2, member=lambda: toy_member(**alt), **alt)
        return {t["term"]: RD.read_term(t)["word"] for t in tr}
    w0 = words()
    wt = words(twice=True)
    wf3 = words(factor=1)
    w3s = words(three_site=True)
    wvb = words(velocity_bond=True)
    wr = words(rigid=False, extra_onsite=lambda Q: (Q * Q * Q).trace() + ((Q * Q).trace()) ** 2)
    res.append(_ok("terms built: R-can, gradient REPRODUCES; R-curv, R-kin, R-pot, V(E1) DIFFERS; a wrong factor fails "
                   "each (pairs twice, the factor 3 of (G3) as 1, a three-site term, a velocity across a bond, a "
                   "non-rigid on-site potential)",
                   w0 == {"R-can": "REPRODUCES", "gradient": "REPRODUCES", "R-curv": "DIFFERS", "R-kin": "DIFFERS",
                          "R-pot": "DIFFERS", "V(E1)": "DIFFERS"}
                   and wt["gradient"] != "REPRODUCES" and wf3["R-can"] != "REPRODUCES" and w3s["R-curv"] != "DIFFERS"
                   and wvb["R-kin"] != "DIFFERS" and wr["V(E1)"] != "DIFFERS",
                   f"{w0} | {wt['gradient']} {wf3['R-can']} {w3s['R-curv']} {wvb['R-kin']} {wr['V(E1)']}"))
    print(f"entities selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def measure_costs():
    """C-5 and C-16 on toys of its own (lam = 0.2, K = 0.7, a lattice of side 3 and 4), with the scaling of the slow
    comparison; written under the run folder only"""
    out = {}
    lam, K = 0.2, 0.7
    rng = np.random.default_rng(9090)
    for n in (3, 4):
        pairs = cubic_pairs(n)
        N = n**3
        Rs = haar(rng, N)
        m = Coupled(pairs, N, lam, K)
        Wv = math.sqrt(6 * K / (moments_raw(lam)[2] * 1e-2))
        t0 = time.time()
        r = coupled_run(m, m.start(Rs, Wv), 10 * 2 * np.pi / Wv, 1e-12, 1e-14)
        out[f"c5_free_N{N}_10turns_s"] = time.time() - t0
        out[f"c5_free_N{N}_10turns_drift"] = [r["energy_drift"], r["charge_drift"]]
        for eps in (1e-2, 3e-3, 1e-3):
            t0 = time.time()
            c = compare_slow(pairs, N, lam, K, eps, Rs, 1e-12, 1e-14)
            out[f"c16_N{N}_eps{eps}"] = dict(diff=c["diff"], moved=c["moved"], s=time.time() - t0, nfev=c["nfev_full"])
            print(N, eps, out[f"c16_N{N}_eps{eps}"], flush=True)
    RD.write_json(RD.KDIR / "timing" / "cost_entities.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cost", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.cost:
        measure_costs()
        return
    ap.print_help()


if __name__ == "__main__":
    main()
