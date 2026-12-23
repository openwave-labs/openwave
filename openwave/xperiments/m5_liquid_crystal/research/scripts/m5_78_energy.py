"""M5.78, first part: the two lattice energies, their gradients, the starts, the held nodes and the box terms
(m5_78_task_details.md, TASK PLANNING sections 1 to 4 and Amendment 1, A1 to A4).

EQUATIONS FIRST
---------------
Lengths in units of d0, the smallest distance. Cores on the axis at z1 = -d/2 and z2 = +d/2, cos th_k = (z - z_k)/r_k.
(H1), (H2) arm A, u = cos Theta:  E_A = 2 pi INT INT |grad u|^2 / rho  drho dz.
(H3) arm B:  E_B = INT 4 SUM_{i<j} ||[d_i M, d_j M]||^2 d^3x,  M = n n^T + delta e2 e2^T,
     e2 = cos psi phihat + sin psi (n x phihat); in the frame (rhohat, phihat, zhat) n = (sin Theta, 0, cos Theta) and
     n x phihat = (-cos Theta, 0, sin Theta); the channels are d_rho M, [J, M]/rho, d_z M.
(H4) at delta = 0, E_B = 8 E_A; two point charges: E_int^A = 8 pi q1 q2 / d.
(H5) arm A on the lattice:  E_A,h = 2 pi SUM_edges (dual length)/(length * radius) (Delta u)^2, no edge on the axis.
     Arm B on the lattice: the all-forward and the all-backward branch of the record's stencil, averaged, with
     trapezoid weights 2 pi rho l_rho l_z (zero on the axis).
(H6) u = 1 - cos th_1 + cos th_2 for the opposite pair; the singles u_1 = -cos th_1 and u_2 = cos th_2, so that
     u_pair = u_1 + u_2 + 1.
(H7) E_int = E_pair - E_1 - E_2 + c_arm T_out, T_out = 2 INT_outside E1.E2 d^3x for unit charges of opposite sign
     (negative), c_A = 1, c_B = 8 c(delta).
(H10) the reduced form of (H3), m = (sin Theta cos psi, sin Theta sin psi, cos Theta), Jac = Theta_rho psi_z -
     Theta_z psi_rho:  8 [ (1-delta)^2 |grad m3|^2 + delta^2 |grad m1|^2 + delta^2 (1-delta)^2 |grad m2|^2 ] / rho^2
     + 8 delta^2 Jac^2 [ cos^2 psi + (1-delta)^2 sin^2 psi ]  is the density of (H3).
(H11) s(Theta) = (1-delta) INT_0^Theta sqrt(sin^2 t + delta^2 cos^2 t) dt, s = s(pi)(1-u)/2, c(delta) = (s(pi)/2)^2.

Held nodes: the axis (Theta = 0 or pi on each segment, pi/2 at a core's node; psi = 90 degrees) and the outer nodes
(Theta from (H11) on the state's own u, psi = 90 degrees). Every other node is free.

EQUATION-TO-CODE MAP
--------------------
    the lattice of section 2 (uniform to 6, then spacings 1.04 times the last)      line_nodes, Grid
    (H5) arm A, its matrix, its conjugate-gradient solve                            energy_A, matrix_A, solve_A
    M of (H3) as six numbers; [J, M]; a commutator of two symmetric matrices        tensor6, rot6, comm
    (H3) on the lattice with its gradient in (Theta, psi)                           _kernel_B, energy_B
    (H3) and (H10) as densities at a point from given derivatives                   density_H3, density_H10
    the energy densities at the nodes, for O21: (H3) by _kernel_B, |grad u|^2/rho^2 density_B, density_A
    (H6), the angle-additive map                                                    cos_th, u_map, u_angle_additive
    (H11), its inverse, c(delta)                                                    s_of, s_inverse, c_delta,
                                                                                    theta_closed
    the starts of A2, A3                                                            start_B, start_A
    the oriented flux about a core (C-42)                                           core_flux
    T_out by an outside quadrature; 2 INT_inside E1.E2 (C-35)                       t_out, cross_inside
    (H7)                                                                            e_int

This module has no mode of its own; m5_78_run.py runs it:
    python3 -I -B m5_78_run.py --selftest
"""

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from numba import njit
from scipy.special import ellipe, ellipeinc

DELTA = 0.3            # the working delta of the record
GROWTH = 1.04          # the ratio of a stretched spacing to the last
UNIFORM = 6.0          # the uniform region, in d0
HALF_PI = 0.5 * np.pi


# ================= the lattice of section 2 =================
def line_nodes(h, uniform, length, growth):
    """0, h, 2h, ... up to `uniform`, then growing spacings; the last node on `length`, the last cell between half and
    one and a half of the grown spacing."""
    x = [i * h for i in range(int(round(uniform / h)) + 1)]
    step = h
    while x[-1] < length:
        step *= growth
        x.append(x[-1] + step if length - (x[-1] + step) > 0.5 * step else length)
    return np.array(x)


class Grid:
    """The half-plane rho in [0, R], z in [-R, R]. shift_z moves every z node (C-40's failing input only)."""

    def __init__(self, h, R, uniform=UNIFORM, growth=GROWTH, shift_z=0.0):
        self.h, self.R = h, R
        half = line_nodes(h, uniform, R, growth)
        self.rho = half
        self.z = np.concatenate([-half[::-1], half[1:]]) + shift_z
        self.shape = (len(self.rho), len(self.z))
        self.N = self.shape[0] * self.shape[1]
        self.RR, self.ZZ = np.meshgrid(self.rho, self.z, indexing="ij")
        self.drho, self.dz = np.diff(self.rho), np.diff(self.z)
        self.lrho, self.lz = _dual(self.drho), _dual(self.dz)
        # (H5): dual length / (length * radius) of the radial and of the axial edges (axial edges from rho_1 on)
        mid = 0.5 * (self.rho[1:] + self.rho[:-1])
        self.wA_rho = self.lz[None, :] / (self.drho * mid)[:, None]
        self.wA_z = (self.lrho[1:] / self.rho[1:])[:, None] / self.dz[None, :]
        self.wB = 2 * np.pi * (self.rho * self.lrho)[:, None] * self.lz[None, :]
        self.axis = np.zeros(self.shape, bool)
        self.axis[0] = True
        self.outer = np.zeros(self.shape, bool)
        self.outer[-1] = self.outer[:, 0] = self.outer[:, -1] = True
        self.held = self.axis | self.outer
        self.free = ~self.held

    def row_of(self, zc):
        """the axis node of a core; a core between nodes is refused (nothing would hold it)."""
        j = int(np.argmin(abs(self.z - zc)))
        if abs(self.z[j] - zc) > 1e-9 * self.h:
            raise ValueError("a core at z = %r is not on a node" % zc)
        return j


def _dual(step):
    out = np.zeros(len(step) + 1)
    out[:-1] += 0.5 * step
    out[1:] += 0.5 * step
    return out


# ================= arm A: (H5) =================
def energy_A(g, u):
    return 2 * np.pi * (np.sum(g.wA_rho * np.diff(u, axis=0) ** 2) + np.sum(g.wA_z * np.diff(u[1:], axis=1) ** 2))


def matrix_A(g):
    """K with E_A,h[u] = u^T K u over all nodes."""
    idx = np.arange(g.N).reshape(g.shape)
    rows, cols, vals = [], [], []
    for a, b, w in ((idx[:-1], idx[1:], g.wA_rho), (idx[1:, :-1], idx[1:, 1:], g.wA_z)):
        a, b, w = a.ravel(), b.ravel(), 2 * np.pi * w.ravel()
        rows += [a, b, a, b]
        cols += [a, b, b, a]
        vals += [w, w, -w, -w]
    return sps.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(g.N, g.N))


def solve_A(g, u0, held=None, rtol=1e-12, maxiter=500000, restarts=5):
    """Conjugate gradients (diagonal preconditioner) from u0 with the held nodes of u0; the TRUE relative residual is
    formed at the end and the solve is started again from its end while it is above rtol."""
    held = g.held if held is None else held
    free = ~held.ravel()
    x = u0.ravel().copy()
    K = matrix_A(g)[free]
    A, b = K[:, free].tocsr(), -(K[:, ~free] @ x[~free])
    diag = A.diagonal()
    pre = spla.LinearOperator(A.shape, matvec=lambda v: v / diag)
    count = [0]

    def tick(_):
        count[0] += 1

    sol, bnorm = x[free], np.linalg.norm(b)
    for _ in range(restarts):
        sol, _info = spla.cg(A, b, x0=sol, rtol=0.5 * rtol, atol=0.0, maxiter=maxiter, M=pre, callback=tick)
        res = np.linalg.norm(A @ sol - b) / bnorm
        if res <= rtol or count[0] >= maxiter:
            break
    x[free] = sol
    return x.reshape(g.shape), {"iterations": count[0], "residual": float(res), "converged": bool(res <= rtol),
                                "node_products": int(count[0] * g.N)}


# ================= arm B: (H3) on the record's stencil =================
# a symmetric matrix is the six numbers (00, 01, 02, 11, 12, 22) in the frame (rhohat, phihat, zhat)
@njit(cache=True)
def tensor6(T, P, delta):
    s, c, sp, cp = np.sin(T), np.cos(T), np.sin(P), np.cos(P)
    a, b, e = -sp * c, cp, sp * s                       # e2
    return (s * s + delta * a * a, delta * a * b, s * c + delta * a * e, delta * b * b, delta * b * e,
            c * c + delta * e * e)


@njit(cache=True)
def rot6(m):
    """[J, M], J the generator of rotations about z."""
    return (-2.0 * m[1], m[0] - m[3], -m[4], 2.0 * m[1], m[2], 0.0)


@njit(cache=True)
def comm(a, b):
    """the entries 01, 02, 12 of the antisymmetric [A, B]; ||[A, B]||^2 is twice the sum of their squares."""
    return (a[0] * b[1] + a[1] * b[3] + a[2] * b[4] - b[0] * a[1] - b[1] * a[3] - b[2] * a[4],
            a[0] * b[2] + a[1] * b[4] + a[2] * b[5] - b[0] * a[2] - b[1] * a[4] - b[2] * a[5],
            a[1] * b[2] + a[3] * b[4] + a[4] * b[5] - b[1] * a[2] - b[3] * a[4] - b[4] * a[5])


@njit(cache=True)
def _back(k, b, f, out):
    """out += f * d(SUM_i k_i C_i)/dA for C = comm(A, B), over the six numbers of A."""
    out[0] += f * (k[0] * b[1] + k[1] * b[2])
    out[1] += f * (k[0] * (b[3] - b[0]) + k[1] * b[4] + k[2] * b[2])
    out[2] += f * (k[0] * b[4] + k[1] * (b[5] - b[0]) - k[2] * b[1])
    out[3] += f * (-k[0] * b[1] + k[2] * b[4])
    out[4] += f * (-k[0] * b[2] - k[1] * b[1] + k[2] * (b[5] - b[3]))
    out[5] += f * (-k[1] * b[2] - k[2] * b[4])


@njit(cache=True)
def _kernel_B(T, P, delta, rho, drho, dz, w, adjoint_sign, dens, gT, gP):
    """Energy; dens gets the density at each node (both branches averaged), gT and gP the gradient. adjoint_sign is +1;
    -1 flips the adjoint of [J, M]/rho (C-31's failing input)."""
    nr, nz = T.shape
    M = np.empty((nr, nz, 6))
    G = np.zeros((nr, nz, 6))
    for i in range(nr):
        for j in range(nz):
            m = tensor6(T[i, j], P[i, j], delta)
            for k in range(6):
                M[i, j, k] = m[k]
    ar, az = np.zeros(6), np.zeros(6)
    gr, gp, gz = np.zeros(6), np.zeros(6), np.zeros(6)
    E = lost = 0.0                                       # a compensated sum: the descent compares energies near round-off
    for side in (0, 1):                                  # 0: all-forward, 1: all-backward
        for i in range(1, nr):                           # the axis nodes have weight zero
            i0 = i - side
            has_r = i0 + 1 < nr
            for j in range(nz):
                j0 = j - side
                has_z = 0 <= j0 and j0 + 1 < nz
                for k in range(6):
                    ar[k] = (M[i0 + 1, j, k] - M[i0, j, k]) / drho[i0] if has_r else 0.0
                    az[k] = (M[i, j0 + 1, k] - M[i, j0, k]) / dz[j0] if has_z else 0.0
                    gr[k] = gp[k] = gz[k] = 0.0
                m = M[i, j]
                q = rot6((m[0], m[1], m[2], m[3], m[4], m[5]))
                inv = 1.0 / rho[i]
                ap = (q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv, q[4] * inv, q[5] * inv)
                c1, c2, c3 = comm(ar, ap), comm(ar, az), comm(ap, az)
                u = 8.0 * (c1[0] ** 2 + c1[1] ** 2 + c1[2] ** 2 + c2[0] ** 2 + c2[1] ** 2 + c2[2] ** 2
                           + c3[0] ** 2 + c3[1] ** 2 + c3[2] ** 2)
                dens[i, j] += 0.5 * u
                term = 0.5 * w[i, j] * u - lost
                total = E + term
                lost = (total - E) - term
                E = total
                f = 8.0 * w[i, j]                        # 0.5 * w * 8 * 2
                _back(c1, ap, f, gr)
                _back(c2, az, f, gr)
                _back(c1, ar, -f, gp)
                _back(c3, az, f, gp)
                _back(c2, ar, -f, gz)
                _back(c3, ap, -f, gz)
                if has_r:
                    for k in range(6):
                        G[i0 + 1, j, k] += gr[k] / drho[i0]
                        G[i0, j, k] -= gr[k] / drho[i0]
                if has_z:
                    for k in range(6):
                        G[i, j0 + 1, k] += gz[k] / dz[j0]
                        G[i, j0, k] -= gz[k] / dz[j0]
                v = adjoint_sign * inv                   # the transpose of rot6
                G[i, j, 0] += v * gp[1]
                G[i, j, 1] += v * 2.0 * (gp[3] - gp[0])
                G[i, j, 2] += v * gp[4]
                G[i, j, 3] -= v * gp[1]
                G[i, j, 4] -= v * gp[2]
    for i in range(nr):
        for j in range(nz):
            s, c, sp, cp = np.sin(T[i, j]), np.cos(T[i, j]), np.sin(P[i, j]), np.cos(P[i, j])
            a, b, e = -sp * c, cp, sp * s
            aT, eT = sp * s, sp * c
            aP, bP, eP = -cp * c, -sp, cp * s
            q = G[i, j]
            gT[i, j] = (q[0] * (2 * s * c + 2 * delta * a * aT) + q[1] * delta * aT * b
                        + q[2] * (c * c - s * s + delta * (aT * e + a * eT)) + q[4] * delta * b * eT
                        + q[5] * (-2 * s * c + 2 * delta * e * eT))
            gP[i, j] = delta * (q[0] * 2 * a * aP + q[1] * (aP * b + a * bP) + q[2] * (aP * e + a * eP)
                                + q[3] * 2 * b * bP + q[4] * (bP * e + b * eP) + q[5] * 2 * e * eP)
    return E, -lost


def energy_B(g, T, P, delta, adjoint_sign=1.0, carry=False):
    """E_B,h and its gradient in Theta and in psi at every node, held ones included; carry=True adds what the last
    rounding of the sum left out of E."""
    gT, gP, dens = np.empty(g.shape), np.empty(g.shape), np.zeros(g.shape)
    E, rest = _kernel_B(T, P, delta, g.rho, g.drho, g.dz, g.wB, adjoint_sign, dens, gT, gP)
    return (E, gT, gP, rest) if carry else (E, gT, gP)


def density_B(g, T, P, delta):
    """the energy density of arm B at the nodes, the two branches averaged (zero on the axis nodes)."""
    gT, gP, dens = np.empty(g.shape), np.empty(g.shape), np.zeros(g.shape)
    _kernel_B(T, P, delta, g.rho, g.drho, g.dz, g.wB, 1.0, dens, gT, gP)
    return dens


def density_A(g, u):
    """|grad u|^2 / rho^2 at the nodes off the axis, the one-sided differences of both sides averaged."""
    out = np.zeros(g.shape)
    er, ez = (np.diff(u, axis=0) / g.drho[:, None]) ** 2, (np.diff(u, axis=1) / g.dz[None, :]) ** 2
    out[:-1] += 0.5 * er
    out[1:] += 0.5 * er
    out[:, :-1] += 0.5 * ez
    out[:, 1:] += 0.5 * ez
    out[0] = 0.0
    out[1:] /= g.rho[1:, None] ** 2
    return out


# ================= (H3) and (H10) at a point =================
def density_H3(T, P, Tr, Tz, Pr, Pz, rho, delta):
    """4 SUM ||[.,.]||^2 with the analytic derivatives of M along rho and z."""
    s, c, sp, cp = np.sin(T), np.cos(T), np.sin(P), np.cos(P)
    a, b, e = -sp * c, cp, sp * s
    aT, eT, aP, bP, eP = sp * s, sp * c, -cp * c, -sp, cp * s
    dT = (2 * s * c + 2 * delta * a * aT, delta * aT * b, c * c - s * s + delta * (aT * e + a * eT), 0 * s,
          delta * b * eT, -2 * s * c + 2 * delta * e * eT)
    dP = (2 * delta * a * aP, delta * (aP * b + a * bP), delta * (aP * e + a * eP), 2 * delta * b * bP,
          delta * (bP * e + b * eP), 2 * delta * e * eP)
    Ar = tuple(x * Tr + y * Pr for x, y in zip(dT, dP))
    Az = tuple(x * Tz + y * Pz for x, y in zip(dT, dP))
    Ap = tuple(x / rho for x in rot6.py_func(tensor6.py_func(T, P, delta)))
    return 8 * sum(x ** 2 for A, B in ((Ar, Ap), (Ar, Az), (Ap, Az)) for x in comm.py_func(A, B))


def density_H10(T, P, Tr, Tz, Pr, Pz, rho, delta, swapped=False):
    s, c, sp, cp = np.sin(T), np.cos(T), np.sin(P), np.cos(P)

    def sq(fT, fP):
        return (fT * Tr + fP * Pr) ** 2 + (fT * Tz + fP * Pz) ** 2

    k1, k2 = delta ** 2, delta ** 2 * (1 - delta) ** 2
    if swapped:                                          # C-43's failing input
        k1, k2 = k2, k1
    grads = (1 - delta) ** 2 * sq(-s, 0 * s) + k1 * sq(c * cp, -s * sp) + k2 * sq(c * sp, s * cp)
    jac = Tr * Pz - Tz * Pr
    return 8 * grads / rho ** 2 + 8 * delta ** 2 * jac ** 2 * (cp ** 2 + (1 - delta) ** 2 * sp ** 2)


# ================= (H6), (H11), the starts =================
def cos_th(rho, z, zc):
    r = (rho ** 2 + (z - zc) ** 2) ** 0.5                # plain operations: C-32 runs this function in 40 digits too
    off = np.asarray(r > 0, bool)
    return np.where(off, (z - zc) / np.where(off, r, 1.0), 0.0)


def u_map(rho, z, kind, d):
    """the flux coordinate of a state: 'pair' (H6), 's1' the lower core alone, 's2' the upper core alone."""
    if kind == "s1":
        return -cos_th(rho, z, -d / 2)
    if kind == "s2":
        return cos_th(rho, z, d / 2)
    return 1.0 - cos_th(rho, z, -d / 2) + cos_th(rho, z, d / 2)


def u_angle_additive(rho, z, d):
    """the record's map alpha = th_2 - th_1 + pi, as -cos(alpha) so that its axis values are those of (H6)."""
    return -np.cos(np.arctan2(rho, z - d / 2) - np.arctan2(rho, z + d / 2) + np.pi)


def s_of(T, delta):
    m = 1.0 - delta ** 2
    return (1.0 - delta) * (ellipe(m) + ellipeinc(np.asarray(T, float) - HALF_PI, m))


def c_delta(delta):
    """c(delta) = [(1 - delta) E(1 - delta^2)]^2, E in the parameter convention."""
    return float(((1.0 - delta) * ellipe(1.0 - delta ** 2)) ** 2)


def s_inverse(s, delta):
    """Theta in [0, pi] with s_of(Theta) = s, by Newton steps kept inside a shrinking bracket."""
    s = np.asarray(s, float)
    lo, hi = np.zeros_like(s), np.full_like(s, np.pi)
    T = np.pi * s / s_of(np.pi, delta)
    for _ in range(100):
        f = s_of(T, delta) - s
        lo, hi = np.where(f <= 0, T, lo), np.where(f >= 0, T, hi)
        slope = (1.0 - delta) * np.sqrt(np.sin(T) ** 2 + (delta * np.cos(T)) ** 2)
        new = T - f / slope
        new = np.where((new >= lo) & (new <= hi), new, 0.5 * (lo + hi))
        moved = np.max(abs(new - T), initial=0.0)
        T = new
        if moved < 1e-15:
            break
    return T


def theta_closed(u, delta):
    """(H11): Theta = s^-1( s(pi) (1 - u)/2 ); at delta = 0 it is arccos u."""
    u = np.clip(u, -1.0, 1.0)
    return np.arccos(u) if delta == 0 else s_inverse(s_of(np.pi, delta) * (1.0 - u) / 2, delta)


def cores_of(kind, d):
    """(z, flux) of the cores of a state."""
    return {"pair": ((-d / 2, 1), (d / 2, -1)), "s1": ((-d / 2, 1),), "s2": ((d / 2, -1),)}[kind]


def start_B(g, kind, d, delta, inside, draw=0.0, seed=None):
    """The start of A2: inside = 'flux' (arccos u on the free nodes) or 'closed' ((H11) there); outer nodes (H11), axis
    0, pi/2 or pi, psi = 90 degrees; draw > 0 adds a uniform draw within +-draw to psi on the free nodes."""
    cores = [g.row_of(zc) for zc, _ in cores_of(kind, d)]
    u = np.clip(u_map(g.RR, g.ZZ, kind, d), -1.0, 1.0)
    u[0, cores] = 0.0                                    # exact also where a node is off by round-off
    closed = theta_closed(u, delta)
    T = np.arccos(u) if inside == "flux" else closed.copy()
    T[g.outer] = closed[g.outer]
    T[g.axis] = HALF_PI * np.round(1.0 - u[g.axis])
    P = np.full(g.shape, HALF_PI)
    if draw:
        P[g.free] += np.random.default_rng(seed).uniform(-draw, draw, int(g.free.sum()))
    return T, P


def start_A(g, kind, d):
    """arm A's start and held values: (H6) or the single's own cosine, the axis exactly +-1 and 0."""
    cores = [g.row_of(zc) for zc, _ in cores_of(kind, d)]
    u = u_map(g.RR, g.ZZ, kind, d)
    u[g.axis] = np.round(u[g.axis])
    u[0, cores] = 0.0
    return u


# ================= the core read of C-42 =================
def core_flux(g, T, zc, half, carried=True):
    """(u at the start less u at the end)/2 along the node path of the half-square of half-width half*h about the core,
    from the axis below it to the axis above it, u the axial part of the lift of n carried by continuity."""
    j = g.row_of(zc)
    k = half
    path = ([(a, j - k) for a in range(k + 1)] + [(k, b) for b in range(j - k + 1, j + k + 1)]
            + [(a, j + k) for a in range(k - 1, -1, -1)])
    i, jj = np.array(path).T
    n = np.stack([np.sin(T[i, jj]), np.cos(T[i, jj])], -1)
    if carried:
        for q in range(1, len(n)):
            if n[q] @ n[q - 1] < 0:
                n[q] = -n[q]
    return float((n[0, 1] - n[-1, 1]) / 2)


# ================= the box term (H7), C-35 =================
def _gauss(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    a, b = np.asarray(a, float)[..., None], np.asarray(b, float)[..., None]
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def _cross(rho, z, d):
    """E1.E2 of unit charges of opposite sign at -d/2 and +d/2."""
    a, b = z + d / 2, z - d / 2
    return -(rho ** 2 + a * b) / ((rho ** 2 + a ** 2) * (rho ** 2 + b ** 2)) ** 1.5


def t_out(d, R, lids=True, n=80):
    """T_out: outside rho <= R, |z| <= R, in t = 1/r and the polar angle; the side rho > R, then the two lids
    rho < R, |z| > R (left out with lids=False, C-35's failing input)."""
    def part(th, wth, t0, t1):
        t, wt = _gauss(t0, t1, n)
        s, c = np.sin(th)[:, None], np.cos(th)[:, None]
        return 2 * np.pi * np.sum(wth[:, None] * wt * s * _cross(s / t, c / t, d) / t ** 4)

    th, w = _gauss(0.0, np.pi, n)
    total = part(th, w, np.zeros(n), np.sin(th) / R)
    if lids:
        th, w = _gauss(0.0, np.pi / 4, n)
        total += 2 * part(th, w, np.sin(th) / R, np.cos(th) / R)
    return 2 * total


def cross_inside(d, R, n=60):
    """2 INT_inside E1.E2 d^3x: polar coordinates (r, th) about the upper core over the upper half of the box, doubled
    by the reflection. In th the panels end on the box's corners and shrink toward the plane z = 0; in r they double."""
    zc = d / 2
    top, side = np.arctan2(R, R - zc), np.arctan2(R, -zc)
    edges = np.r_[np.linspace(0.0, top, 4), np.linspace(top, side, 4)[1:], side + (np.pi - side) * 2.0 ** np.arange(-9, 1)]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        th, w = _gauss(a, b, n)
        s, c = np.sin(th), np.cos(th)
        end = (R - zc) / c if b <= top else (R / s if b <= side else -zc / c)
        r0 = np.zeros(n)
        for m in range(12):
            r1 = np.minimum(end, d * 2.0 ** (m - 2)) if m < 11 else end
            r, wr = _gauss(r0, r1, n)
            total += np.sum(w[:, None] * wr * _cross(r * s[:, None], zc + r * c[:, None], d) * r ** 2 * s[:, None])
            r0 = r1
    return 2 * 2 * 2 * np.pi * total


def e_int(E_pair, E_1, E_2, coefficient, T_out):
    """(H7)"""
    return E_pair - E_1 - E_2 + coefficient * T_out
