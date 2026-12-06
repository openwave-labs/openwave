"""M5.68 part a: the three terms of action (i) on the lattice stencil, with gradients; the flat tangents, the block
coupling and the slot measure (m5_68_task_details.md, TASK PLANNING section 2 and 4, PLAN AMENDMENT 1 section III).

EQUATIONS FIRST
---------------
M is a real symmetric 4 x 4 field, the index layout (0 time, 1 and 2 the pair plane, 3 director). Action (i), per unit
length of a line uniform in z, equation (1):
    E_i = int d^2x [ kappa sum_{i<j} ||[d_i M, d_j M]||_F^2 + K sum_a |grad lambda_a(M)|^2 + H sum_a (lambda_a(M) - d_a)^2 ],
    d = (0, delta, 1, g), lambda_a the ordered eigenvalues, kappa = H = 1, g = 3, K = sqrt(10) (no 1/2), sqrt(10)/2
    (with 1/2, question 6) or 0 (amendment 1).
The lattice form (section 2): a uniform square grid of spacing h, the line at a cell center, per cell and branch b
(forward, backward, weight 1/2 each), A_i = (M_{n+e_i} - M_n)/h on the branch's corner,
    quartic   kappa h^2 ||[A_x, A_y]||_F^2,
    eigen     K h^2 sum_a sum_i (Delta_i lambda_a / h)^2 on the ordered nodal eigenvalues,
    pin       H h^2 sum_a (lambda_a(M_n) - d_a)^2 per node;
cells whose center lies inside R_d and nodes inside R_d are summed (the energy inside the held disk); nodes with
rho >= R_d are held. The gradient of an eigenvalue is v_a v_a^T. On the frozen block (only the pair block moves, the
other entries at the vacuum) the eigenvalues are s -+ b with s the pair mean and b = sqrt(u^2 + v^2), u = (p11 - p22)/2,
v = p12, and ||[A_x, A_y]||_F^2 = 8 (a_u b_v - a_v b_u)^2: the fast 2 x 2 path, equal to the 4 x 4 path (selftest).
The block formula (3): e_i = 32 kappa b^2 (d_x b d_y theta - d_y b d_x theta)^2 + 2K(|grad s|^2 + |grad b|^2)
+ 2H (s - delta/2)^2 + 2H (b - delta/2)^2.
The flat span (7) and the area-preserving span (10):
    T_td = span{ e_n (x) [G_td, M_n] }_n,  T_tw = span{ sum_{n in S_k} e_n (x) [J, M_n] }_k,
    T_sd = span{ d_y psi d_x M - d_x psi d_y M }_psi (psi zero on the held nodes),
P_flat the G-orthogonal projector on T_td + T_tw (sqrt(10)) or T_td + T_sd (K = 0), G = the area weight per node
times the Frobenius count of each component (an off-diagonal raw component counts twice). The block coupling Q is the
Frobenius norm of the 2 x 2 block of M between the pair plane and the (time, director) axes; the slot measure
Delta_d the largest deviation of the time and director eigenvalues from g and 1 and of the pair mean from delta/2.

EQUATION-TO-CODE MAP
--------------------
    (1), lattice, 4 x 4                   energy_i (energy and gradient, any stage), grad_i
    (1), lattice, frozen block (2 x 2)    energy_block
    (3), the block density                block_density
    (7), (10), the projector              flat_tangents (returns a FlatProjector), pointwise_pair_span (C15 failing)
    Q, Delta_d, S_lambda on IC            block_coupling, slot_deviation, shell_asymmetry
    the closed form of (4) at K = 0       closed_form_b (shared with m5_68_radial)

MODES
-----
    python3 m5_68_terms.py --list-rows                      prints [] (the rows are in m5_68_radial, m5_68_lattice)
    python3 m5_68_terms.py --control C4|C5|C7|C14|C18 --out DIR
    python3 m5_68_terms.py --selftest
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
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

HERE = Path(__file__).resolve().parent
KDIR = HERE.parent / "checkpoints" / "m5_68"

KAPPA = 1.0
H_PIN = 1.0
G_TIME = 3.0
SQRT10 = float(np.sqrt(10.0))
RD = 2.0
HALF = 2.1

# the components in the order of the stages: a1 the pair block, a2 adds the time and director slots and the
# director-pair entries, a3 adds the three time-space entries
ENT = [(1, 1), (1, 2), (2, 2), (0, 0), (3, 3), (1, 3), (2, 3), (0, 1), (0, 2), (0, 3)]
NCOMP = {"a1": 3, "a2": 7, "a3": 10}
OFF = np.array([1.0 if i == j else 2.0 for i, j in ENT])
EI = np.array([e[0] for e in ENT])
EJ = np.array([e[1] for e in ENT])

J_PAIR = np.zeros((4, 4))
J_PAIR[1, 2], J_PAIR[2, 1] = -1.0, 1.0
G_TD = np.zeros((4, 4))
G_TD[0, 3], G_TD[3, 0] = -1.0, 1.0


def coupling_of(norm):
    """K for a normalization: 'f' = sqrt(10) as written (no 1/2), 'h' = sqrt(10)/2 (with 1/2), '0' = 0."""
    return {"f": SQRT10, "h": SQRT10 / 2.0, "0": 0.0}[norm]


def cfg_i(delta, norm="f", K=None):
    return dict(delta=float(delta), K=float(coupling_of(norm) if K is None else K), kappa=KAPPA, H=H_PIN, g=G_TIME,
                norm=norm)


def d_target(cfg):
    return np.array([0.0, cfg["delta"], 1.0, cfg["g"]])


# ----------------------------------------------------------------------------- the closed form of (4) at K = 0
def closed_form_x(t):
    """x = b / b0 solving -x - ln(1 - x) = t (t = sqrt(H/kappa) rho^2 / (4 b0)), vectorized bisection + Newton."""
    t = np.asarray(t, float)
    x = np.zeros_like(t)
    big = t > 30.0
    x[big] = 1.0 - np.exp(-(t[big] + 1.0))
    sm = (~big) & (t > 0)
    if np.any(sm):
        tt = t[sm]
        lo = np.zeros_like(tt)
        hi = np.ones_like(tt) * (1.0 - 1e-16)
        for _ in range(70):
            mid = 0.5 * (lo + hi)
            f = -mid - np.log1p(-mid) - tt
            hi = np.where(f > 0, mid, hi)
            lo = np.where(f > 0, lo, mid)
        xm = 0.5 * (lo + hi)
        for _ in range(3):
            f = -xm - np.log1p(-xm) - tt
            fp = -1.0 + 1.0 / (1.0 - xm)
            step = np.where(fp > 0, f / np.where(fp > 0, fp, 1.0), 0.0)
            xn = xm - step
            xm = np.where((xn > 0) & (xn < 1), xn, xm)
        x[sm] = xm
    return x


def closed_form_b(rho, delta, kappa=KAPPA, H=H_PIN):
    b0 = delta / 2.0
    t = np.sqrt(H / kappa) * np.asarray(rho, float) ** 2 / (4.0 * b0)
    return b0 * closed_form_x(t)


def bound4(delta, kappa=KAPPA, H=H_PIN):
    """the Bogomolny bound of (4): (pi/3) sqrt(kappa H) delta^3."""
    return float(np.pi / 3.0 * np.sqrt(kappa * H) * delta ** 3)


def rho_half_closed(delta, kappa=KAPPA, H=H_PIN):
    return float(np.sqrt(2.0 * delta * (np.log(2.0) - 0.5) * np.sqrt(kappa / H)))


# ----------------------------------------------------------------------------- the IC grid
class Grid:
    """Uniform square grid of half-side HALF, n = 2 ceil(HALF/h) nodes per side (the line at a cell center); with
    node_center=True one node more (the line on a node, C14's failing input)."""

    def __init__(self, h, Rd=RD, half=HALF, node_center=False):
        n = 2 * int(np.ceil(half / h - 1e-9))
        if node_center:
            n += 1
        self.n, self.h, self.Rd, self.half = n, float(h), float(Rd), float(half)
        x = (np.arange(n) - (n - 1) / 2.0) * h
        self.x = x
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")
        self.rho = np.hypot(self.X, self.Y)
        self.phi = np.arctan2(self.Y, self.X)
        self.free = self.rho < Rd
        self.node_in = self.free.copy()
        xc = 0.5 * (self.X[1:, 1:] + self.X[:-1, :-1])
        yc = 0.5 * (self.Y[1:, 1:] + self.Y[:-1, :-1])
        self.cell_in = np.hypot(xc, yc) < Rd
        self.xc, self.yc = xc, yc
        self.nfree = int(self.free.sum())
        self.area = self.h * self.h
        self.fidx = np.argwhere(self.free)

    @property
    def nodes(self):
        return self.n * self.n


def line_field(grid_or_xy, delta, bfun, g=G_TIME, theta=None, winding=0.5):
    """The straight line: pair block s I + b (cos 2 theta sz + sin 2 theta sx), theta = winding * phi (+ theta), the
    other entries at the vacuum (time g, director 1). grid_or_xy: a Grid or a tuple (X, Y)."""
    if isinstance(grid_or_xy, Grid):
        X, Y = grid_or_xy.X, grid_or_xy.Y
    else:
        X, Y = grid_or_xy
    rho = np.hypot(X, Y)
    phi = np.arctan2(Y, X)
    b = bfun(rho)
    th = winding * phi + (0.0 if theta is None else theta)
    M = np.zeros(X.shape + (4, 4))
    s = delta / 2.0
    M[..., 0, 0] = g
    M[..., 3, 3] = 1.0
    M[..., 1, 1] = s + b * np.cos(2 * th)
    M[..., 2, 2] = s - b * np.cos(2 * th)
    M[..., 1, 2] = M[..., 2, 1] = b * np.sin(2 * th)
    return M


# ----------------------------------------------------------------------------- packing
def pack(M, grid, stage):
    nc = NCOMP[stage]
    fr = grid.free
    return np.concatenate([M[..., EI[c], EJ[c]][fr] for c in range(nc)])


def unpack(x, M_base, grid, stage):
    nc = NCOMP[stage]
    M = M_base.copy()
    nf = grid.nfree
    fr = grid.free
    for c in range(nc):
        i, j = EI[c], EJ[c]
        vals = x[c * nf:(c + 1) * nf]
        M[..., i, j][fr] = vals
        if i != j:
            M[..., j, i][fr] = vals
    return M


def grad_pack(G, grid, stage):
    """dE/dx for the raw upper-triangle variables from the symmetric matrix gradient G (dE = tr(G dM))."""
    nc = NCOMP[stage]
    fr = grid.free
    return np.concatenate([OFF[c] * G[..., EI[c], EJ[c]][fr] for c in range(nc)])


def metric_diag(grid, stage):
    """G per raw variable: the area weight times the Frobenius count of the component."""
    nc = NCOMP[stage]
    return np.concatenate([np.full(grid.nfree, grid.area * OFF[c]) for c in range(nc)])


def sym(X):
    return 0.5 * (X + np.swapaxes(X, -1, -2))


def comm(A, B):
    return A @ B - B @ A


# ----------------------------------------------------------------------------- the energy, 4 x 4
def _branch_slices(br):
    """(origin, x-neighbor, y-neighbor) slices of the cell (i..i+1, j..j+1) for the branch."""
    if br == "fwd":
        o = (slice(None, -1), slice(None, -1))
        a = (slice(1, None), slice(None, -1))
        b = (slice(None, -1), slice(1, None))
        return o, a, b, 1.0
    o = (slice(1, None), slice(1, None))
    a = (slice(None, -1), slice(1, None))
    b = (slice(1, None), slice(None, -1))
    return o, a, b, -1.0


def energy_i(M, grid, cfg, need_grad=True, parts=False, eig_fn=None, k_grad=None):
    """Equation (1) on the lattice, the 4 x 4 path. Returns E (and the symmetric matrix gradient G).
    eig_fn and k_grad carry the failing inputs of controls C5 and C6 (default: the plan's code)."""
    h = grid.h
    K, kap, Hp = cfg["K"], cfg["kappa"], cfg["H"]
    d = d_target(cfg)
    if eig_fn is None:
        lam, V = np.linalg.eigh(M)
    else:
        lam, V = eig_fn(M)
    nin = grid.node_in
    cin = grid.cell_in
    dl = lam - d
    E_pin = Hp * h * h * float(np.sum(np.sum(dl * dl, -1)[nin]))
    E4 = 0.0
    EK = 0.0
    if need_grad:
        G = np.zeros_like(M)
        gl = 2.0 * Hp * h * h * dl * nin[..., None]
    for br in ("fwd", "bwd"):
        o, a, b, sgn = _branch_slices(br)
        Ax = sgn * (M[a] - M[o]) / h
        Ay = sgn * (M[b] - M[o]) / h
        C = comm(Ax, Ay)
        cc = np.einsum("...kl,...kl->...", C, C)
        E4 += 0.5 * kap * h * h * float(np.sum(cc[cin]))
        lx = lam[a] - lam[o]
        ly = lam[b] - lam[o]
        EK += 0.5 * K * float(np.sum(np.sum(lx * lx + ly * ly, -1)[cin]))
        if need_grad:
            w = (0.5 * kap * h * h * 2.0) * cin[..., None, None]
            gAx = w * comm(C, Ay)
            gAy = w * comm(Ax, C)
            gx = sgn * gAx / h
            gy = sgn * gAy / h
            G[a] += gx
            G[o] -= gx + gy
            G[b] += gy
            kg = K if k_grad is None else k_grad
            wl = (0.5 * kg * 2.0) * cin[..., None]
            gl[a] += wl * lx
            gl[o] -= wl * (lx + ly)
            gl[b] += wl * ly
    E = E4 + EK + E_pin
    out = (E,)
    if need_grad:
        G = G + np.einsum("...ia,...a,...ja->...ij", V, gl, V)
        out = out + (sym(G),)
    if parts:
        out = out + ({"E4": E4, "EK": EK, "EP": E_pin},)
    return out if len(out) > 1 else out[0]


def grad_i(M, grid, cfg):
    return energy_i(M, grid, cfg, need_grad=True)[1]


# ----------------------------------------------------------------------------- the energy, frozen block (2 x 2)
def block_ok(M, cfg):
    """the fast path assumes the pair eigenvalues stay below the director's 1 and the other entries at the vacuum."""
    p11, p12, p22 = M[..., 1, 1], M[..., 1, 2], M[..., 2, 2]
    s = 0.5 * (p11 + p22)
    b = np.sqrt(0.25 * (p11 - p22) ** 2 + p12 ** 2)
    rest = (np.all(M[..., 0, 0] == cfg["g"]) and np.all(M[..., 3, 3] == 1.0) and not np.any(M[..., 0, 1:])
            and not np.any(M[..., 1:3, 3]))
    return bool(rest and np.max(s + b) < 1.0)


def energy_block(M, grid, cfg, need_grad=True, parts=False):
    """Equation (1) on the lattice for the frozen block (stage a1): the 2 x 2 closed forms; equal to energy_i on such
    fields. Returns E and the symmetric matrix gradient restricted to the pair block."""
    out = energy_block_p(M[..., 1, 1], M[..., 1, 2], M[..., 2, 2], grid, cfg, need_grad, parts)
    if not need_grad:
        return out
    G = np.zeros_like(M)
    g11, g12, g22 = out[1]
    # dE = g11 dp11 + g12 dp12 + g22 dp22 with dp12 the shared off-diagonal entry: G12 = g12 / 2
    G[..., 1, 1] = g11
    G[..., 2, 2] = g22
    G[..., 1, 2] = G[..., 2, 1] = 0.5 * g12
    return (out[0], G) + tuple(out[2:])


def energy_block_p(p11, p12, p22, grid, cfg, need_grad=True, parts=False):
    """the frozen block on the pair entries (n, n) directly; the gradient as (dE/dp11, dE/dp12, dE/dp22) with p12 the
    shared off-diagonal entry (the raw variable)."""
    h = grid.h
    K, kap, Hp, delta = cfg["K"], cfg["kappa"], cfg["H"], cfg["delta"]
    s = 0.5 * (p11 + p22)
    u = 0.5 * (p11 - p22)
    v = p12
    b = np.sqrt(u * u + v * v)
    nin = grid.node_in
    cin = grid.cell_in
    lo = s - b
    hi = s + b
    E_pin = Hp * h * h * float(np.sum(((lo - 0.0) ** 2 + (hi - delta) ** 2)[nin]))
    E4 = 0.0
    EK = 0.0
    if need_grad:
        gs = 2.0 * Hp * h * h * ((lo - 0.0) + (hi - delta)) * nin
        gb = 2.0 * Hp * h * h * (-(lo - 0.0) + (hi - delta)) * nin
        gu = np.zeros_like(u)
        gv = np.zeros_like(v)
    for br in ("fwd", "bwd"):
        o, a, bb, sgn = _branch_slices(br)
        dxu, dxv = u[a] - u[o], v[a] - v[o]
        dyu, dyv = u[bb] - u[o], v[bb] - v[o]
        c = dxu * dyv - dxv * dyu
        E4 += 0.5 * kap * 8.0 / (h * h) * float(np.sum((c * c)[cin]))
        dxs, dys = s[a] - s[o], s[bb] - s[o]
        dxb, dyb = b[a] - b[o], b[bb] - b[o]
        EK += 0.5 * K * 2.0 * float(np.sum((dxs * dxs + dys * dys + dxb * dxb + dyb * dyb)[cin]))
        if need_grad:
            k = np.where(cin, 0.5 * kap * 8.0 / (h * h) * 2.0 * c, 0.0)
            # c = dxu dyv - dxv dyu
            g_dxu, g_dyv, g_dxv, g_dyu = k * dyv, k * dxu, -k * dyu, -k * dxv
            gu[a] += g_dxu
            gu[bb] += g_dyu
            gu[o] -= g_dxu + g_dyu
            gv[a] += g_dxv
            gv[bb] += g_dyv
            gv[o] -= g_dxv + g_dyv
            kk = np.where(cin, 0.5 * K * 2.0 * 2.0, 0.0)
            gs[a] += kk * dxs
            gs[bb] += kk * dys
            gs[o] -= kk * (dxs + dys)
            gb[a] += kk * dxb
            gb[bb] += kk * dyb
            gb[o] -= kk * (dxb + dyb)
    E = E4 + EK + E_pin
    out = (E,)
    if need_grad:
        bs = np.where(b > 0, b, 1.0)
        gu = gu + np.where(b > 0, gb * u / bs, 0.0)
        gv = gv + np.where(b > 0, gb * v / bs, 0.0)
        # dE = gs ds + gu du + gv dv with s = (p11 + p22)/2, u = (p11 - p22)/2, v = p12
        out = out + ((0.5 * (gs + gu), gv, 0.5 * (gs - gu)),)
    if parts:
        out = out + ({"E4": E4, "EK": EK, "EP": E_pin},)
    return out if len(out) > 1 else out[0]


def energy_any(M, grid, cfg, stage, need_grad=True, parts=False):
    """the stage's energy: the 2 x 2 path at a1 when it applies, the 4 x 4 path otherwise."""
    if stage == "a1" and block_ok(M, cfg):
        return energy_block(M, grid, cfg, need_grad, parts)
    return energy_i(M, grid, cfg, need_grad, parts)


def block_density(b, bx, by, thx, thy, sx, sy, s, cfg):
    """the density (3) of the frozen block at a point, for the mapping check (C7)."""
    kap, K, Hp, delta = cfg["kappa"], cfg["K"], cfg["H"], cfg["delta"]
    J = bx * thy - by * thx
    return (32 * kap * b * b * J * J + 2 * K * (sx * sx + sy * sy + bx * bx + by * by)
            + 2 * Hp * (s - delta / 2) ** 2 + 2 * Hp * (b - delta / 2) ** 2)


# ----------------------------------------------------------------------------- measures
def block_coupling(M):
    """Q per node: the Frobenius norm, in the full matrix (both symmetric copies), of the block coupling the pair plane
    (1, 2) to the time and director axes (the stricter of the two readings against the 1e-3 delta bars)."""
    blk = M[..., 1:3, :][..., :, [0, 3]]
    return np.sqrt(2.0 * np.einsum("...ij,...ij->...", blk, blk))


def slot_deviation(M, cfg):
    """Delta_d per node: the largest of |lambda_4 - g|, |lambda_3 - 1|, |(lambda_1 + lambda_2)/2 - delta/2|."""
    lam = np.linalg.eigvalsh(M)
    return np.maximum.reduce([np.abs(lam[..., 3] - cfg["g"]), np.abs(lam[..., 2] - 1.0),
                              np.abs(0.5 * (lam[..., 0] + lam[..., 1]) - cfg["delta"] / 2.0)])


def half_gap(M):
    lam = np.linalg.eigvalsh(M)
    return 0.5 * (lam[..., 1] - lam[..., 0])


def shell_asymmetry(M, grid):
    """S_lambda on IC (C15 (b) only): the largest, over shells k h <= rho < (k+1) h of free nodes, of the RMS of the
    shell-dependent part of each ordered eigenvalue and of Q."""
    lam = np.linalg.eigvalsh(M)
    Q = block_coupling(M)
    k = np.floor(grid.rho / grid.h).astype(int)
    best = 0.0
    for kk in np.unique(k[grid.free]):
        sel = grid.free & (k == kk)
        if sel.sum() < 2:
            continue
        for arr in [lam[..., a] for a in range(4)] + [Q]:
            x = arr[sel]
            best = max(best, float(np.sqrt(np.mean((x - x.mean()) ** 2))))
    return best


def least_gap(M):
    lam = np.linalg.eigvalsh(M)
    return float(np.min(np.diff(lam, axis=-1)))


# ----------------------------------------------------------------------------- the flat span and its projector
class FlatProjector:
    """The G-orthogonal projector on the span of the columns of B (sparse, n_var x n_col), by the regularized
    normal equations with two refinement steps (a sparse least-squares solve)."""

    def __init__(self, B, Gd, parts=None):
        self.Gd = np.asarray(Gd, float)
        B = sp.csc_matrix(B)
        if B.shape[1] == 0:
            self.B = B
            self.lu = None
            self.parts = parts or {}
            return
        nrm = np.sqrt(np.asarray(B.multiply(B).T @ self.Gd).ravel())
        keep = nrm > 1e-14 * float(nrm.max()) if nrm.size and nrm.max() > 0 else np.zeros(nrm.size, bool)
        self.keep = keep
        self.parts = parts or {}
        if not keep.any():
            self.B = sp.csc_matrix((len(self.Gd), 0))
            self.lu = None
            return
        B = B[:, np.where(keep)[0]] @ sp.diags(1.0 / nrm[keep])
        self.B = sp.csc_matrix(B)
        W = sp.diags(self.Gd)
        N = sp.csc_matrix(self.B.T @ W @ self.B)
        mu = 1e-13 * float(max(N.diagonal().max(), 1e-300))
        self.mu = mu
        self.N = N
        self.lu = splu(sp.csc_matrix(N + mu * sp.identity(N.shape[0])))
        self.parts = parts or {}

    def coeffs(self, v):
        if self.lu is None:
            return np.zeros(0)
        rhs = self.B.T @ (self.Gd * v)
        y = self.lu.solve(rhs)
        for _ in range(2):
            r = rhs - self.N @ y
            y = y + self.lu.solve(r)
        return y

    def project(self, v):
        if self.lu is None:
            return np.zeros_like(v)
        return self.B @ self.coeffs(v)

    def weight(self, v):
        """||P v||_G^2 / ||v||_G^2."""
        pv = self.project(v)
        den = float(np.sum(self.Gd * v * v))
        return float(np.sum(self.Gd * pv * pv)) / den if den > 0 else 0.0

    def max_cos(self, v):
        """the largest cosine (G) of v with a column of the span (the overlap read of C15 (c))."""
        if self.lu is None:
            return 0.0
        nv = np.sqrt(float(np.sum(self.Gd * v * v)))
        if nv == 0:
            return 0.0
        ip = np.abs(self.B.T @ (self.Gd * v))
        return float(np.max(ip) / nv)


def _tangent_columns_node(T, grid, stage):
    """sparse columns, one per free node, of the per-node tangent T (n, n, 4, 4) restricted to the stage."""
    nc = NCOMP[stage]
    nf = grid.nfree
    vals = np.stack([T[..., EI[c], EJ[c]][grid.free] for c in range(nc)])  # (nc, nf)
    rows = (np.arange(nc)[:, None] * nf + np.arange(nf)[None, :]).ravel()
    cols = np.tile(np.arange(nf), nc)
    return sp.csc_matrix((vals.ravel(), (rows, cols)), shape=(nc * nf, nf))


def tangent_vec(T, grid, stage):
    nc = NCOMP[stage]
    return np.concatenate([T[..., EI[c], EJ[c]][grid.free] for c in range(nc)])


def centered_diff(F, h, axis):
    """centered difference along an axis, one-sided at the grid edge."""
    return np.gradient(F, h, axis=axis, edge_order=1)


def sd_operator(M, grid, stage, area_changing=False):
    """the map psi (free nodes) -> d_y psi d_x M - d_x psi d_y M (centered differences), as a sparse matrix
    (n_var x n_free). area_changing=True builds d_x psi d_x M + d_y psi d_y M instead (C15's failing input)."""
    n = grid.n
    h = grid.h
    Mx = centered_diff(M, h, 0)
    My = centered_diff(M, h, 1)
    D1 = sp.diags([-1.0, 1.0], [-1, 1], shape=(n, n)).tolil()
    D1[0, 0], D1[0, 1] = -2.0, 2.0
    D1[n - 1, n - 2], D1[n - 1, n - 1] = -2.0, 2.0
    D1 = sp.csr_matrix(D1) / (2.0 * h)
    I = sp.identity(n, format="csr")
    Dx = sp.kron(D1, I, format="csr")
    Dy = sp.kron(I, D1, format="csr")
    fr = grid.free.ravel()
    Sf = sp.csr_matrix(sp.identity(n * n, format="csr")[:, np.where(fr)[0]])
    blocks = []
    nc = NCOMP[stage]
    for c in range(nc):
        mx = Mx[..., EI[c], EJ[c]].ravel()
        my = My[..., EI[c], EJ[c]].ravel()
        if area_changing:
            Bc = sp.diags(mx) @ Dx + sp.diags(my) @ Dy
        else:
            Bc = sp.diags(mx) @ Dy - sp.diags(my) @ Dx
        Bc = (Bc @ Sf)[np.where(fr)[0], :]
        blocks.append(Bc)
    return sp.csc_matrix(sp.vstack(blocks))


def flat_tangents(M, grid, stage, K, mode=None):
    """The projector (7) at K != 0 (T_td at a3 plus the shell twists) or (10) at K = 0 (T_td at a3 plus T_sd), on IC.
    mode overrides: 'tw' (T_tw only), 'sd' (T_sd only), 'pointwise' (every node's pair-angle tangent, C15's failing
    input), 'sd_area' (the area-changing span, C15's failing input at K = 0)."""
    Gd = metric_diag(grid, stage)
    cols = []
    parts = {}
    Ttd = comm(G_TD, M)
    Tpr = comm(J_PAIR, M)
    use = mode or ("sd" if K == 0 else "tw")
    if stage == "a3" and mode is None:
        c = _tangent_columns_node(Ttd, grid, stage)
        parts["td"] = (len(cols), c.shape[1])
        cols.append(c)
    if use == "tw":
        k = np.floor(grid.rho / grid.h).astype(int)[grid.free]
        tv = _tangent_columns_node(Tpr, grid, stage)  # one column per node
        S = sp.csr_matrix((np.ones(grid.nfree), (np.arange(grid.nfree), k)), shape=(grid.nfree, int(k.max()) + 1))
        c = sp.csc_matrix(tv @ S)
        start = sum(x.shape[1] for x in cols)
        parts["tw"] = (start, c.shape[1])
        cols.append(c)
    elif use in ("sd", "sd_area"):
        c = sd_operator(M, grid, stage, area_changing=(use == "sd_area"))
        start = sum(x.shape[1] for x in cols)
        parts["sd"] = (start, c.shape[1])
        cols.append(c)
    elif use == "pointwise":
        c = _tangent_columns_node(Tpr, grid, stage)
        parts["pointwise"] = (0, c.shape[1])
        cols.append(c)
    B = sp.hstack(cols) if cols else sp.csc_matrix((len(Gd), 0))
    return FlatProjector(B, Gd, parts)


def sub_projector(M, grid, stage, K, which):
    """the projector on one part only ('tw' at K != 0, 'sd' at K = 0) for test 4a."""
    return flat_tangents(M, grid, stage, K, mode=which)


# ----------------------------------------------------------------------------- controls of this file
def _write(out, d):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "result.json.tmp"
    tmp.write_text(json.dumps(d, indent=1, default=float) + "\n")
    os.replace(tmp, out / "result.json")


def _rand_sym_field(rng, shape, spread=1.0):
    Q = np.linalg.qr(rng.normal(size=shape + (4, 4)))[0]
    mu = np.sort(rng.normal(size=shape + (4,)) * spread, axis=-1)
    return np.einsum("...ia,...a,...ja->...ij", Q, mu, Q), Q, mu


def control_C4(out, try_n=1):
    """the pin of (1) on M = Q diag(mu) Q^T: H sum (sort(mu) - d)^2 to 1e-13 relative; failing: unsorted."""
    rng = np.random.default_rng(6804)
    g = Grid(0.5, Rd=1.2, half=1.2)
    cfg = cfg_i(0.03)
    Q = np.linalg.qr(rng.normal(size=(g.n, g.n, 4, 4)))[0]
    mu = rng.normal(size=(g.n, g.n, 4))
    M = np.einsum("...ia,...a,...ja->...ij", Q, mu, Q)
    d = d_target(cfg)
    want = cfg["H"] * g.h ** 2 * float(np.sum(np.sum((np.sort(mu, -1) - d) ** 2, -1)[g.node_in]))
    got = energy_i(M, g, cfg, need_grad=False, parts=True)[1]["EP"]
    rel = abs(got - want) / abs(want)
    def eig_unsorted(X):
        w, V = np.linalg.eig(X)
        w = np.real(w)
        perm = rng.permuted(np.tile(np.arange(4), X.shape[:-2] + (1,)), axis=-1)
        return np.take_along_axis(w, perm, -1), np.real(np.take_along_axis(V, perm[..., None, :], -1))
    bad = energy_i(M, g, cfg, need_grad=False, parts=True, eig_fn=eig_unsorted)[1]["EP"]
    rel_bad = abs(bad - want) / abs(want)
    d_ = dict(id="C4", met=bool(rel <= 1e-13), **{"try": try_n}, rel_err=rel, bar=1e-13,
              fail_input="eigenvalues taken unsorted (through energy_i, an eigensolver whose order is permuted per node)", fail_rel_err=rel_bad, fail_input_fails=bool(rel_bad > 1e-13))
    _write(out, d_)
    return d_


def control_C5(out, try_n=1):
    """the eigenvalue term on M = Q diag(mu(x)) Q^T with mu linear in x (the closed form K sum (Delta mu)^2 to 1e-12)
    and on M = R(x) D R(x)^T (zero to 1e-14); failing: differences of unsorted eigenvalues."""
    rng = np.random.default_rng(6805)
    g = Grid(0.25, Rd=1.0, half=1.0)
    cfg = cfg_i(0.03)
    cfg0 = dict(cfg, H=0.0, kappa=0.0)
    Q = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    a0 = np.array([-1.0, 0.2, 1.1, 2.9])
    a1 = np.array([0.31, -0.17, 0.45, 0.08])
    a2 = np.array([-0.11, 0.23, -0.05, 0.19])
    mu = a0 + a1 * g.X[..., None] + a2 * g.Y[..., None]
    M = np.einsum("ia,...a,ja->...ij", Q, mu, Q)
    lam = np.sort(mu, -1)
    want = 0.0
    for br in ("fwd", "bwd"):
        o, a, b, _ = _branch_slices(br)
        lx, ly = lam[a] - lam[o], lam[b] - lam[o]
        want += 0.5 * cfg["K"] * float(np.sum(np.sum(lx * lx + ly * ly, -1)[g.cell_in]))
    got = energy_i(M, g, cfg0, need_grad=False, parts=True)[1]["EK"]
    rel = abs(got - want) / want
    th = 0.7 * g.X + 0.4 * g.Y * g.X
    R = np.zeros(g.X.shape + (4, 4))
    R[..., 0, 0] = R[..., 3, 3] = 1.0
    R[..., 1, 1] = R[..., 2, 2] = np.cos(th)
    R[..., 1, 2], R[..., 2, 1] = -np.sin(th), np.sin(th)
    D = np.diag([2.9, 0.4, -0.3, 1.1])
    MR = R @ D @ np.swapaxes(R, -1, -2)
    zero = energy_i(MR, g, cfg0, need_grad=False, parts=True)[1]["EK"]

    def eig_unsorted(X):
        w, V = np.linalg.eig(X)
        w = np.real(w)
        perm = rng.permuted(np.tile(np.arange(4), X.shape[:-2] + (1,)), axis=-1)
        return np.take_along_axis(w, perm, -1), np.real(np.take_along_axis(V, perm[..., None, :], -1))
    bad = energy_i(M, g, cfg0, need_grad=False, parts=True, eig_fn=eig_unsorted)[1]["EK"]
    rel_bad = abs(bad - want) / want
    d_ = dict(id="C5", met=bool(rel <= 1e-12 and zero <= 1e-14), **{"try": try_n}, rel_err_linear=rel,
              zero_rotation=zero, bars=[1e-12, 1e-14], fail_input="differences of unsorted eigenvalues",
              fail_rel_err=rel_bad, fail_input_fails=bool(rel_bad > 1e-12))
    _write(out, d_)
    return d_


class OneCell:
    """a 2 x 2 node patch whose single cell is centered at (x0, y0): the symmetrized stencil of energy_i and
    energy_block_p read on that cell alone (forward branch at its lower-left node, backward at its upper-right)."""

    def __init__(self, x0, y0, h):
        self.h = float(h)
        x = np.array([x0 - h / 2, x0 + h / 2])
        y = np.array([y0 - h / 2, y0 + h / 2])
        self.X, self.Y = np.meshgrid(x, y, indexing="ij")
        self.cell_in = np.ones((1, 1), bool)
        self.node_in = np.zeros((2, 2), bool)
        self.free = self.node_in
        self.nfree = 0


def control_C7(out, try_n=1):
    """the block formula and the mapping: the lattice quartic of the analytic block field, read through energy_i
    (4 x 4) and energy_block_p (2 x 2) on one cell centered at a point, converges as h^2 to 8 kappa (b b'/rho)^2;
    the hedgehog density times r^4 equals 2. Failing input: those functions with kappa replaced by 4 kappa."""
    rho, phi = 0.7, 0.4
    x0, y0 = rho * np.cos(phi), rho * np.sin(phi)
    b, bp = np.tanh(rho), 1 - np.tanh(rho) ** 2
    ref = 8 * (b * bp / rho) ** 2

    def field(cell):
        rr, pp = np.hypot(cell.X, cell.Y), np.arctan2(cell.Y, cell.X)
        bb = np.tanh(rr)
        M = np.zeros(cell.X.shape + (4, 4))
        M[..., 0, 0] = G_TIME
        M[..., 3, 3] = 1.0
        M[..., 1, 1] = 0.3 + bb * np.cos(pp)
        M[..., 2, 2] = 0.3 - bb * np.cos(pp)
        M[..., 1, 2] = M[..., 2, 1] = bb * np.sin(pp)
        return M

    def reads(kappa):
        cfg = dict(cfg_i(0.03), K=0.0, H=0.0, kappa=kappa)
        r4, r2 = {}, {}
        for hh in (2e-3, 1e-3, 5e-4):
            cell = OneCell(x0, y0, hh)
            M = field(cell)
            r4[hh] = energy_i(M, cell, cfg, need_grad=False) / (hh * hh) / ref
            r2[hh] = energy_block_p(M[..., 1, 1], M[..., 1, 2], M[..., 2, 2], cell, cfg, need_grad=False) / (hh * hh) / ref
        return r4, r2
    r4, r2 = reads(KAPPA)
    b4, b2 = reads(4.0 * KAPPA)

    def orders(r):
        e = [abs(v - 1) for v in r.values()]
        return [float(np.log(e[i] / e[i + 1]) / np.log(2.0)) if e[i + 1] > 0 else None for i in range(2)]
    o4, o2 = orders(r4), orders(r2)
    rng = np.random.default_rng(6807)
    hed = []
    for _ in range(3):
        x = rng.normal(size=3) * 2.0
        r = np.linalg.norm(x)
        e = 1e-5

        def Mh(xx):
            nn = xx / np.linalg.norm(xx)
            return np.outer(nn, nn)
        dd = [(Mh(x + e * ee) - Mh(x - e * ee)) / (2 * e) for ee in np.eye(3)]
        s_ = sum(np.sum(comm(dd[i], dd[j]) ** 2) for i in range(3) for j in range(i + 1, 3))
        hed.append(float(s_ * r ** 4))

    def good(r, o):
        return all(x is not None and abs(x - 2.0) < 0.1 for x in o) and abs(r[5e-4] - 1) < 1e-6
    ok = good(r4, o4) and good(r2, o2) and all(abs(hv - 2.0) < 1e-4 for hv in hed)
    bad_hed = [4.0 * hv for hv in hed]
    d_ = dict(id="C7", met=bool(ok), **{"try": try_n},
              point_ratios_energy_i={str(k): v for k, v in r4.items()},
              point_ratios_energy_block_p={str(k): v for k, v in r2.items()},
              convergence_orders=dict(energy_i=o4, energy_block_p=o2), hedgehog_density_r4=hed,
              bars="orders within 0.1 of 2, the ratio at h = 5e-4 within 1e-6 of 1, the hedgehog within 1e-4 of 2",
              bars_basis="set at the build, the plan gives none",
              plan_time=dict(point_ratio=1.0000000001, hedgehog=2.0),
              read="one cell centered at (rho 0.7, phi 0.4), b = tanh(rho), through energy_i and energy_block_p "
                   "(K = H = 0); the hedgehog is a three-dimensional mapping check outside the lattice functions",
              fail_input="energy_i and energy_block_p with kappa replaced by 4 kappa (the hedgehog formula likewise)",
              fail_ratios=dict(energy_i=b4[5e-4], energy_block_p=b2[5e-4]), fail_hedgehog=bad_hed,
              fail_input_fails=bool(not good(b4, orders(b4)) and not good(b2, orders(b2))
                                    and all(abs(x - 2.0) > 1e-4 for x in bad_hed)))
    _write(out, d_)
    return d_


def unmelted_coeff(h, delta, node_center=False, winding=0.5, Rd=RD):
    g = Grid(h, Rd=Rd, node_center=node_center)
    cfg = cfg_i(delta)
    M = line_field(g, delta, lambda r: np.full_like(r, delta / 2), winding=winding)
    E = energy_i(M, g, cfg, need_grad=False)
    return E * h * h / (cfg["kappa"] * delta ** 4)


def control_C14(out, try_n=1):
    """the unmelted field reads 2.151 kappa delta^4 / h^2 within 1e-3 at h = 0.1; failing: the line on a node
    (1.887) or a full turn (4.011)."""
    c = unmelted_coeff(0.1, 0.03)
    c_node = unmelted_coeff(0.1, 0.03, node_center=True)
    c_full = unmelted_coeff(0.1, 0.03, winding=1.0)
    rel = abs(c - 2.151) / 2.151
    d_ = dict(id="C14", met=bool(rel <= 1e-3), **{"try": try_n}, coeff=c, plan_time=2.151, rel_err=rel,
              fail_inputs=dict(line_on_node=c_node, full_turn=c_full),
              fail_input_fails=bool(abs(c_node - 2.151) / 2.151 > 1e-3 and abs(c_full - 2.151) / 2.151 > 1e-3))
    _write(out, d_)
    return d_


def control_C18(out, try_n=1):
    """(a) the energy at K = 0 equals that at sqrt(10) less sqrt(10) times the eigen term at unit coupling, 1e-13;
    (b) the closed form and U at (0.03, h, 2) are 27 times their values at (0.01, h/sqrt(3), 2/sqrt(3)) within 1e-5;
    failing: (a) a coupling read from a default; (b) the pair mean held at a fixed number."""
    rng = np.random.default_rng(6818)
    g = Grid(0.3, Rd=1.0, half=1.0)
    M = _rand_sym_field(rng, (g.n, g.n))[0]
    c10 = cfg_i(0.03, "f")
    c0 = cfg_i(0.03, "0")
    cu = dict(c10, K=1.0, kappa=0.0, H=0.0)
    E10 = energy_i(M, g, c10, need_grad=False)
    E0 = energy_i(M, g, c0, need_grad=False)
    EKu = energy_i(M, g, cu, need_grad=False)
    rel_a = abs(E0 - (E10 - SQRT10 * EKu)) / abs(E0)
    # failing (a): a coupling read from a default (sqrt(10)) in place of the row's 0
    E0_bad = energy_i(M, g, dict(c0, K=coupling_of("f")), need_grad=False)
    rel_a_bad = abs(E0_bad - (E10 - SQRT10 * EKu)) / abs(E0)
    res_b = {}
    worst = 0.0
    worst_bad = 0.0
    for h in (0.2, 0.1, 0.05):
        for kind in ("S", "U"):
            vals = []
            for delta, hh, Rd, half in ((0.03, h, 2.0, 2.1), (0.01, h / np.sqrt(3), 2.0 / np.sqrt(3),
                                                                  2.1 / np.sqrt(3))):
                gg = Grid(hh, Rd=Rd, half=half)
                cf = cfg_i(delta, "0")
                if kind == "S":
                    bf = (lambda r, d=delta: closed_form_b(r, d))
                else:
                    bf = (lambda r, d=delta: np.full_like(r, d / 2))
                Mf = line_field(gg, delta, bf)
                Mf[~gg.free] = line_field(gg, delta, lambda r, d=delta: np.full_like(r, d / 2))[~gg.free]
                vals.append(energy_i(Mf, gg, cf, need_grad=False))
                if delta == 0.01:
                    Mb = Mf.copy()
                    Mb[..., 1, 1] += 0.015 - 0.005
                    Mb[..., 2, 2] += 0.015 - 0.005
                    vb = energy_i(Mb, gg, cf, need_grad=False)
            r = vals[0] / vals[1]
            res_b[f"{kind}_h{h:g}"] = r
            worst = max(worst, abs(r / 27.0 - 1))
            worst_bad = max(worst_bad, abs(vals[0] / vb / 27.0 - 1))
    ok = rel_a <= 1e-13 and worst <= 1e-5
    d_ = dict(id="C18", met=bool(ok), **{"try": try_n}, a_rel_err=rel_a, b_ratios=res_b, b_worst=worst,
              plan_time=dict(b=[5e-7, 1e-9]), fail_inputs=dict(a_default_coupling=rel_a_bad, b_fixed_mean=worst_bad),
              fail_input_fails=bool(rel_a_bad > 1e-13 and worst_bad > 1e-5))
    _write(out, d_)
    return d_


CONTROLS = {"C4": control_C4, "C5": control_C5, "C7": control_C7, "C14": control_C14, "C18": control_C18}


# ----------------------------------------------------------------------------- selftest
def _fd_check(fun, M, V, stage_mask=None, eps=1e-6):
    E0, G = fun(M)
    gv = float(np.sum(G * V))
    fd = (fun(M + eps * V)[0] - fun(M - eps * V)[0]) / (2 * eps)
    return abs(fd - gv) / max(abs(fd), 1e-300)


def selftest():
    rng = np.random.default_rng(1)
    res = {}
    # 4 x 4 gradient against central differences on a random field (toy grid)
    g = Grid(0.4, Rd=1.0, half=1.1)
    cfg = cfg_i(0.03)
    M = _rand_sym_field(rng, (g.n, g.n))[0]
    V = sym(rng.normal(size=M.shape))
    V[~g.free] = 0.0
    res["grad_4x4"] = _fd_check(lambda X: energy_i(X, g, cfg), M, V)
    res["grad_4x4_K0"] = _fd_check(lambda X: energy_i(X, g, cfg_i(0.03, "0")), M, V)
    # 2 x 2 path against the 4 x 4 path on a line field with a perturbed pair block
    g2 = Grid(0.2, Rd=1.0, half=1.1)
    Ml = line_field(g2, 0.03, lambda r: closed_form_b(r, 0.03))
    P = np.zeros_like(Ml)
    P[..., 1, 1] = 0.002 * rng.normal(size=g2.X.shape)
    P[..., 2, 2] = 0.002 * rng.normal(size=g2.X.shape)
    P[..., 1, 2] = P[..., 2, 1] = 0.002 * rng.normal(size=g2.X.shape)
    P[~g2.free] = 0.0
    Ml = Ml + P
    E4, G4 = energy_i(Ml, g2, cfg)
    E2, G2 = energy_block(Ml, g2, cfg)
    res["block_vs_4x4_E"] = abs(E2 - E4) / abs(E4)
    res["block_vs_4x4_G"] = float(np.max(np.abs(G2[..., 1:3, 1:3] - G4[..., 1:3, 1:3])) / np.max(np.abs(G4)))
    Vb = np.zeros_like(Ml)
    Vb[..., 1:3, 1:3] = sym(rng.normal(size=Ml.shape[:2] + (2, 2)))
    Vb[~g2.free] = 0.0
    res["grad_block"] = _fd_check(lambda X: energy_block(X, g2, cfg), Ml, Vb)
    # packing round trip and the raw-variable gradient
    x = pack(Ml, g2, "a3")
    res["pack_roundtrip"] = float(np.max(np.abs(unpack(x, Ml, g2, "a3") - Ml)))
    E0, G0 = energy_i(Ml, g2, cfg)
    gx = grad_pack(G0, g2, "a3")
    dx = rng.normal(size=x.size)
    e = 1e-6
    fd = (energy_i(unpack(x + e * dx, Ml, g2, "a3"), g2, cfg, False)
          - energy_i(unpack(x - e * dx, Ml, g2, "a3"), g2, cfg, False)) / (2 * e)
    res["grad_raw_vars"] = abs(fd - float(gx @ dx)) / abs(fd)
    # the unmelted coefficient (a synthetic field the plan quotes; C14 proper is a control)
    res["unmelted_coeff_h0.2"] = unmelted_coeff(0.2, 0.03)
    # the closed form: rho_1/2 and the equation
    rh = rho_half_closed(0.03)
    res["closed_half"] = float(closed_form_b(np.array([rh]), 0.03)[0] / 0.015)
    # measures: invariance under a (time, director) rotation of a3 and the twist
    Mt = line_field(g2, 0.03, lambda r: closed_form_b(r, 0.03))
    al = 0.3 * np.sin(1.7 * g2.X + 0.4)
    R = np.tile(np.eye(4), g2.X.shape + (1, 1))
    R[..., 0, 0] = R[..., 3, 3] = np.cos(al)
    R[..., 0, 3], R[..., 3, 0] = -np.sin(al), np.sin(al)
    Mr = R @ Mt @ np.swapaxes(R, -1, -2)
    res["Q_rot_invariance"] = float(np.max(np.abs(block_coupling(Mr) - block_coupling(Mt))))
    res["Dd_rot_invariance"] = float(np.max(np.abs(slot_deviation(Mr, cfg) - slot_deviation(Mt, cfg))))
    # the projector: idempotent, and a projected-out kick has a tiny overlap
    fp = flat_tangents(Mr, g2, "a3", SQRT10)
    v = rng.normal(size=metric_diag(g2, "a3").size)
    w = v - fp.project(v)
    res["proj_overlap_after"] = fp.max_cos(w)
    res["proj_idempotent"] = float(np.max(np.abs(fp.project(fp.project(v)) - fp.project(v))) / np.max(np.abs(v)))
    fp0 = flat_tangents(Mt, g2, "a1", 0.0)
    w0 = v[:3 * g2.nfree] - fp0.project(v[:3 * g2.nfree])
    res["proj0_overlap_after"] = fp0.max_cos(w0)
    ok = (res["grad_4x4"] < 1e-7 and res["grad_4x4_K0"] < 1e-7 and res["block_vs_4x4_E"] < 1e-12
          and res["block_vs_4x4_G"] < 1e-12 and res["grad_block"] < 1e-7 and res["pack_roundtrip"] == 0
          and res["grad_raw_vars"] < 1e-7 and abs(res["closed_half"] - 0.5) < 1e-12
          and res["Q_rot_invariance"] < 1e-12 and res["Dd_rot_invariance"] < 1e-12
          and res["proj_overlap_after"] < 1e-10 and res["proj0_overlap_after"] < 1e-10
          and res["proj_idempotent"] < 1e-10 and abs(res["unmelted_coeff_h0.2"] - 2.151) < 0.01)
    res["pass"] = bool(ok)
    print(json.dumps(res, indent=1, default=float))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--row")
    ap.add_argument("--timing")
    ap.add_argument("--control")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.out and not Path(a.out).is_absolute():
        a.out = str((HERE / a.out).resolve())
    if a.list_rows:
        print("[]")
    elif a.control:
        if a.control not in CONTROLS:
            sys.exit(f"control {a.control} is not in this file")
        t0 = time.time()
        d = CONTROLS[a.control](a.out, a.try_n)
        print(json.dumps(dict(id=d["id"], met=d["met"], fail_input_fails=d["fail_input_fails"],
                              wall_s=round(time.time() - t0, 1))))
    elif a.selftest:
        sys.exit(0 if selftest() else 1)
    elif a.row or a.timing:
        sys.exit("this file has no rows and no timing class")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
