"""M5.70, the regular forms of the eigenvalue-gradient term on the 4 x 4 field (m5_70_task_details.md, TASK PLANNING
sections 1, 2, 3 and 5): the readings A2 and B, the unweighted term and reading A (a failing input only), their
densities and gradients by the eigen-decomposition; controls C-0 (the synthetic background), C-1, C-2 and C-3 (its
parts that guard IE).

EQUATIONS FIRST
---------------
M a real symmetric 4 x 4 field (0 time, 1 and 2 the pair plane, 3 director), lambda_(1) <= ... <= lambda_(4) its
ordered eigenvalues, V its eigenvectors, D_i = d_i M, Dh_i = V^T D_i V, d_i lambda_a = (Dh_i)_aa. The weight (17):
    w(Delta) = Delta^4 / (Delta^4 + eps^4).
    F_0  = sum_i sum_a (Dh_i)_aa^2                                                (the unweighted term)
    F_A2 = sum_i sum_{P in {(1,2),(3,4)}} [ (1/2)(d_i lambda_P1 + d_i lambda_P2)^2
                                           + (1/2) w(Delta_P)(d_i lambda_P2 - d_i lambda_P1)^2 ]       (18)
    F_B  = sum_i sum_{a,b} c_ab (Dh_i)_ab^2,  c_aa = 1, c_ab = 1 - w(|lambda_a - lambda_b|)
         = sum_i < D_i, eps^4 (ad_M^4 + eps^4)^(-1) D_i >                          (reading B, two code paths)
    F_A  = sum_i [ (1/4)(sum_a d_i lambda_a)^2 + (1/4) sum_{a<b} w(Delta_ab)(d_i lambda_b - d_i lambda_a)^2 ]
                                                                                  (reading A, C-2's failing input)
The gradients (distinct eigenvalues): with P_i = dF/dDh_i (diag(2 dlambda) for F_0, diag(g) for F_A2, 2 c o Dh_i for
F_B), Z_i = [P_i, Dh_i] and Q_xy = 1/(lambda_y - lambda_x) (x != y):
    dF/dD_i = V P_i V^T,   dF/dM = V ( (sum_i Z_i)^T o Q + diag(dF/dlambda) ) V^T.
The bounds of section 2: 0 <= F_0 - F_A2 <= (eps / Delta_p)^4 F_0, Delta_p the smaller pair gap;
0 <= F_B - F_0 <= (eps / Delta_min)^4 (||dM||_F^2 - F_0), Delta_min the smallest gap.
C-0, the central fact: for a field uniform along the line the quartic kappa ||[d_x M, d_y M]||_F^2 and the pin
H sum_a (lambda_a - d_a)^2 are invariant under every area-preserving map of the cross-section.

EQUATION-TO-CODE MAP
--------------------
    F_0, F_A2, F_B, F_A and their gradients        eig_dens
    F_B as a rational function of ad_M            fb_rational
    IE's regular term by the 4 x 4 path            sector_regular_4x4 (the second code path of m5_70_radial)
    the bounds of section 2                        bounds_violations (C-1)
    the rotating split of the author's volume      split_defect (C-2)
    the area-preserving flow                       flow_invariance (C-0)

MODES
-----
    python3 m5_70_regular.py --control C-0|C-1|C-2|C-3 --out ../checkpoints/m5_70/run/controls/ID [--try N]
    python3 m5_70_regular.py --selftest
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_68_terms as TM  # noqa: E402
import m5_68_lattice as LT  # noqa: E402

GAMMA = 3.0  # g, the time slot


def w4(D, eps):
    D4 = D ** 4
    return D4 / (D4 + eps ** 4)


def dw4(D, eps):
    D4 = D ** 4
    e4 = eps ** 4
    return 4.0 * D ** 3 * e4 / (D4 + e4) ** 2


def _T(A):
    return np.swapaxes(A, -1, -2)


def eig_dens(M, Ds, eps, reading, need_grad=True, eig_fn=None, wfun=None, dwfun=None):
    """the density of the term (reading 'U', 'A2', 'B' or 'A') per point of M (..., 4, 4) with the derivative matrices
    Ds (a list of (..., 4, 4)); returns F (...) and, when need_grad (not for 'A'), dF/dM and [dF/dD_i]."""
    wf = wfun or (lambda D: w4(D, eps))
    dwf = dwfun or (lambda D: dw4(D, eps))
    lam, V = (eig_fn or np.linalg.eigh)(M)
    Vt = _T(V)
    Dh = [Vt @ D @ V for D in Ds]
    dl = [np.diagonal(X, axis1=-2, axis2=-1) for X in Dh]
    sh = lam.shape[:-1]
    dFdlam = np.zeros(sh + (4,))
    P = []
    if reading == "U":
        F = sum(np.sum(x * x, -1) for x in dl)
        P = [np.einsum("...a,ab->...ab", 2.0 * x, np.eye(4)) for x in dl]
    elif reading == "A2":
        F = np.zeros(sh)
        for x in dl:
            g = np.zeros(sh + (4,))
            for p, q in ((0, 1), (2, 3)):
                Dl = lam[..., q] - lam[..., p]
                w = wf(Dl)
                sm = x[..., p] + x[..., q]
                df = x[..., q] - x[..., p]
                F = F + 0.5 * sm * sm + 0.5 * w * df * df
                g[..., p] = sm - w * df
                g[..., q] = sm + w * df
                gD = 0.5 * dwf(Dl) * df * df
                dFdlam[..., q] += gD
                dFdlam[..., p] -= gD
            P.append(np.einsum("...a,ab->...ab", g, np.eye(4)))
    elif reading == "B":
        Dab = lam[..., :, None] - lam[..., None, :]
        off = ~np.eye(4, dtype=bool)
        c = np.where(off, 1.0 - wf(np.abs(Dab)), 1.0)
        F = sum(np.sum(c * X * X, (-1, -2)) for X in Dh)
        P = [2.0 * c * X for X in Dh]
        sg = np.sign(Dab)
        dc = np.where(off, -dwf(np.abs(Dab)) * sg, 0.0)
        for X in Dh:
            dFdlam += np.sum(2.0 * dc * X * X, -1)
    elif reading == "A":
        F = np.zeros(sh)
        for x in dl:
            F = F + 0.25 * np.sum(x, -1) ** 2
            for a in range(4):
                for b in range(a + 1, 4):
                    F = F + 0.25 * wf(lam[..., b] - lam[..., a]) * (x[..., b] - x[..., a]) ** 2
        return F
    else:
        raise ValueError(reading)
    if not need_grad:
        return F
    GD = [V @ Pi @ Vt for Pi in P]
    Z = sum(Pi @ X - X @ Pi for Pi, X in zip(P, Dh))
    dlm = lam[..., None, :] - lam[..., :, None]           # (x, y) -> lambda_y - lambda_x
    off = ~np.eye(4, dtype=bool)
    Q = np.where(off, 1.0 / np.where(off, dlm, 1.0), 0.0)
    Gh = _T(Z) * Q + np.einsum("...a,ab->...ab", dFdlam, np.eye(4))
    GM = V @ Gh @ Vt
    return F, GM, GD


def fb_rational(M, D, eps):
    """F_B of one derivative matrix as < D, eps^4 (ad_M^4 + eps^4)^(-1) D > on vec(D) (a second code path)."""
    out = np.zeros(M.shape[:-2])
    I4 = np.eye(4)
    for idx in np.ndindex(*M.shape[:-2]):
        m = M[idx]
        L = np.kron(m, I4) - np.kron(I4, m.T)
        L4 = np.linalg.matrix_power(L, 4)
        v = D[idx].reshape(-1)
        out[idx] = eps ** 4 * v @ np.linalg.solve(L4 + eps ** 4 * np.eye(16), v)
    return out


# ============================================================================= IE's regular term by the 4 x 4 path
def sector_regular_4x4(X, r, cfg):
    """the regular term's energy K int F_R of the sector field X (N, 6) on the radial grid r, by the 4 x 4 path at the
    six Gauss points of the linearly interpolated Mt (the second code path of m5_70_radial.energy70)."""
    import m5_68_radial as RAD
    M = RAD.build_M(X, cfg)
    L = np.diff(r)
    A = (M[1:] - M[:-1]) / L[:, None, None]
    E = 0.0
    for t, wt in zip(RAD.GX6, RAD.GW6):
        Mt = (1 - t) * M[:-1] + t * M[1:]
        rho = r[:-1] + t * L
        Kp = 0.5 * (TM.J_PAIR @ Mt - Mt @ TM.J_PAIR) / rho[:, None, None]
        F = eig_dens(Mt, [A, Kp], cfg["eps"], cfg["reading"], need_grad=False)
        E += float(np.sum(2.0 * np.pi * wt * L * rho * cfg["K"] * F))
    return E


# ============================================================================= C-1: the bounds
def _dz_spec(F, q):
    return np.real(np.fft.ifft(1j * q[:, None, None] * np.fft.fft(F, axis=0), axis=0))


def _line_fields(rng, N, eps, trials):
    """random smooth 4 x 4 fields along a periodic line: generic (every entry perturbed) and pure rotations of a fixed
    spectrum; the weak gap from 10 eps to 100 eps."""
    from scipy.linalg import expm
    z = np.linspace(0, 2 * np.pi, N + 1)[:-1]
    q = np.fft.fftfreq(N, d=z[1] - z[0]) * 2 * np.pi
    for tr in range(trials):
        Dw = eps * rng.uniform(10.0, 100.0)
        base = np.diag([GAMMA, 0.0, Dw, 1.0])
        if tr % 2 == 0:
            M = np.repeat(base[None], N, 0)
            for j in range(3):
                R = rng.normal(size=(4, 4))
                R = R + R.T
                M = M + 0.1 * Dw * np.cos((j + 1) * z + rng.uniform(0, 6))[:, None, None] * R / np.abs(R).max()
            kind = "generic"
        else:
            W = rng.normal(size=(4, 4))
            W = W - W.T
            Rz = np.array([expm(np.sin(zz) * W) for zz in z])
            M = Rz @ base @ _T(Rz)
            kind = "rotation"
        yield kind, M, _dz_spec(M, q)


def bounds_violations(seed, N, trials, eps, fail=False):
    rng = np.random.default_rng(seed)
    wf = (lambda D: D ** 2 / (D ** 2 + eps ** 2)) if fail else None
    nB = nA = tot = 0
    worst = dict(B=0.0, A2=0.0)
    for kind, M, dM in _line_fields(rng, N, eps, trials):
        lam = np.linalg.eigvalsh(M)
        F0 = eig_dens(M, [dM], eps, "U", need_grad=False)
        FA2 = eig_dens(M, [dM], eps, "A2", need_grad=False, wfun=wf)
        FB = eig_dens(M, [dM], eps, "B", need_grad=False, wfun=wf)
        fro = np.sum(dM * dM, (-1, -2))
        gaps = np.abs(lam[:, :, None] - lam[:, None, :]) + np.eye(4)[None] * 1e300
        Dmin = np.min(gaps, (1, 2))
        Dp = np.minimum(lam[:, 1] - lam[:, 0], lam[:, 3] - lam[:, 2])
        bB = (eps / Dmin) ** 4 * (fro - F0)
        bA = (eps / Dp) ** 4 * F0
        okB = (FB - F0 >= -1e-12 * fro) & (FB - F0 <= bB * (1 + 1e-9) + 1e-14 * fro)
        okA = (F0 - FA2 >= -1e-12 * F0) & (F0 - FA2 <= bA * (1 + 1e-9) + 1e-14 * F0)
        nB += int(np.sum(~okB))
        nA += int(np.sum(~okA))
        tot += M.shape[0]
    return dict(points=tot, outside_B=nB, outside_A2=nA)


def control_C1(out, try_n=1):
    """C-1: the bounds of section 2, pointwise, on random smooth 4 x 4 fields along a line (generic and pure
    rotations, the weak gap from 10 eps to 100 eps), eps = 0.003, 40 fields of 2048 points. Failing input: the weight
    Delta^2 / (Delta^2 + eps^2)."""
    good = bounds_violations(71001, 2048, 40, 0.003)
    bad = bounds_violations(71001, 2048, 40, 0.003, fail=True)
    met = good["outside_B"] == 0 and good["outside_A2"] == 0
    d = {"id": "C-1", "met": bool(met), "try": try_n, "reads": good,
         "tolerance": "round-off: lower bound -1e-12 of the scale, upper bound (1 + 1e-9) of the bound + 1e-14 of the scale",
         "plan_time": dict(points=81920, outside=0, fail_outside_B=71501, fail_outside_A2=76494),
         "fail_input": "the weight Delta^2 / (Delta^2 + eps^2)", "fail_reads": bad,
         "fail_input_fails": bool(bad["outside_B"] > 0 and bad["outside_A2"] > 0),
         "fail_input_as_plan_says": bool(bad["outside_B"] > 0 and bad["outside_A2"] > 0),
         "reading_of_as_plan": "points outside both bounds (own random fields; counts printed beside the plan's)"}
    return _w(out, d)


# ============================================================================= C-2: the rotating split
def split_defect(N, t, eps, delta=0.03, k=1.0, eta=1.0):
    """the author's rotating split in the 4 x 4 (the pair block at the degenerate point diag(g, s0, s0, 1) plus
    t (w1 sz + w2 sx)): d = Q(u+v) + Q(u-v) - 2 Q(u) - 2 Q(v), Q(w) = mean F(t w) / t^2, over k^2 eta^2, per reading."""
    z = np.linspace(0, 2 * np.pi / k, N + 1)[:-1]
    q = np.fft.fftfreq(N, d=z[1] - z[0]) * 2 * np.pi
    s0 = delta / 2

    def field(w1, w2):
        M = np.zeros((N, 4, 4))
        M[:, 0, 0], M[:, 3, 3] = GAMMA, 1.0
        M[:, 1, 1] = s0 + t * w1
        M[:, 2, 2] = s0 - t * w1
        M[:, 1, 2] = M[:, 2, 1] = t * w2
        return M

    def Q(w, rd):
        M = field(*w)
        return float(np.mean(eig_dens(M, [_dz_spec(M, q)], eps, rd, need_grad=False))) / t ** 2
    u = (eta * np.cos(k * z), 0 * z)
    v = (0 * z, eta * np.sin(k * z))
    up = (u[0] + v[0], u[1] + v[1])
    um = (u[0] - v[0], u[1] - v[1])
    return {rd: (Q(up, rd) + Q(um, rd) - 2 * Q(u, rd) - 2 * Q(v, rd)) / (k * k * eta * eta) for rd in ("A2", "B", "U", "A")}


def control_C2(out, try_n=1):
    """C-2: the author's rotating split in the 4 x 4, t = 1e-5, eps = 0.003, delta = 0.03, 4096 points: the defect over
    k^2 eta^2 below 1e-6 for A2 and B. Failing inputs: the unweighted term (-3.998) and reading A over all pairs
    (-1.999)."""
    d_ = split_defect(4096, 1e-5, 0.003)
    met = abs(d_["A2"]) < 1e-6 and abs(d_["B"]) < 1e-6
    d = {"id": "C-2", "met": bool(met), "try": try_n, "defect_over_k2eta2": d_, "bar": 1e-6,
         "plan_time": dict(A2=9.9e-10, B=7.9e-9, unweighted=-3.998, A_all_pairs=-1.999),
         "fail_input": "the unweighted term and reading A over all pairs",
         "fail_input_fails": bool(abs(d_["U"]) >= 1e-6 and abs(d_["A"]) >= 1e-6),
         "fail_input_as_plan_says": bool(abs(d_["U"] + 3.998) <= 2e-3 and abs(d_["A"] + 1.999) <= 2e-3),
         "reading_of_as_plan": "each failing defect within 2e-3 of the plan's"}
    return _w(out, d)


# ============================================================================= C-3: gradients
def _rand_points(rng, n, eps):
    """points with distinct eigenvalues: spectra with gaps from eps/2 to 20 eps around (0, 1, 3) plus a weak pair."""
    lam = np.zeros((n, 4))
    lam[:, 0] = 0.0
    lam[:, 1] = eps * rng.uniform(0.5, 20.0, n)
    lam[:, 2] = 1.0 + 0.1 * rng.normal(size=n)
    lam[:, 3] = 3.0 + 0.1 * rng.normal(size=n)
    Q, _ = np.linalg.qr(rng.normal(size=(n, 4, 4)))
    M = Q @ (lam[:, :, None] * np.eye(4)) @ _T(Q)
    Ds = [TM.sym(rng.normal(size=(n, 4, 4))) * (1.0 + j) for j in range(2)]
    return M, Ds


def fd_4x4(seed, n, eps, h=1e-7, eig_fn=None):
    """the relative error of the analytic directional derivative of sum F over the points, per reading."""
    rng = np.random.default_rng(seed)
    M, Ds = _rand_points(rng, n, eps)
    WM = TM.sym(rng.normal(size=M.shape))
    WD = [TM.sym(rng.normal(size=M.shape)) for _ in Ds]
    out = {}
    for rd in ("U", "A2", "B"):
        F, GM, GD = eig_dens(M, Ds, eps, rd, eig_fn=eig_fn)
        an = float(np.sum(GM * WM) + sum(np.sum(G * W) for G, W in zip(GD, WD)))

        def tot(s):
            return float(np.sum(eig_dens(M + s * WM, [D + s * W for D, W in zip(Ds, WD)], eps, rd, need_grad=False,
                                         eig_fn=eig_fn)))
        f1 = (tot(h) - tot(-h)) / (2 * h)
        f2 = (tot(2 * h) - tot(-2 * h)) / (4 * h)
        fd = (4 * f1 - f2) / 3.0
        out[rd] = abs(fd - an) / abs(fd)
    return out


def fd_sector(seed, R, n, rmin, delta, K, eps_div, h=1e-6, wrong=False):
    import m5_70_radial as RD
    import m5_68_radial as RAD
    rng = np.random.default_rng(seed)
    g1 = RAD.grid_1d(R, n, rmin, "a3")
    out = {}
    for rd in ("U", "A2", "B"):
        cf = RD.cfg70("E", delta, K, "A2", eps_div)
        cf["reading"] = rd
        X = RAD.seed_1d(g1, cf) + 0.1 * delta * rng.normal(size=(g1.N, 6)) * g1.free
        X[:, 2] += 0.1 * delta * rng.normal(size=g1.N) * g1.free[:, 2]
        V = rng.normal(size=X.shape) * g1.free
        _, G = RD.energy70(X, g1, cf, wrong=wrong)
        an = float(np.sum(G * V))
        f1 = (RD.energy70(X + h * V, g1, cf, need_grad=False) - RD.energy70(X - h * V, g1, cf, need_grad=False)) / (2 * h)
        f2 = (RD.energy70(X + 2 * h * V, g1, cf, need_grad=False)
              - RD.energy70(X - 2 * h * V, g1, cf, need_grad=False)) / (4 * h)
        fd = (4 * f1 - f2) / 3.0
        out[rd] = abs(fd - an) / abs(fd)
    return out


def _wrong_eig(X):
    w, V = np.linalg.eigh(X)
    return w, V[..., [2, 1, 0, 3]]


def control_C3(out, try_n=1):
    """C-3 (the parts that guard IE): the gradients of the regular terms (and the unweighted term) against central
    differences (Richardson-combined), 1e-7 relative: (i) 64 random 4 x 4 points with distinct eigenvalues, two
    derivative matrices each, eps = 0.003; (ii) the sector, IE's energy (1') at stage a3 with every entry free, on 40
    radii from 1e-3 to the wall 2, delta 0.03, sqrt(10), eps = delta/10. The polar grid (IK) is not in this go.
    Failing input: the eigenvector of the wrong eigenvalue in a weight (the 4 x 4 path: the eigenvectors of lambda_1
    and lambda_3 exchanged; the sector: the perpendicular and the parallel parts of the pair block exchanged in the
    weighted term's gradient)."""
    import m5_70_radial as RD
    a = fd_4x4(73001, 64, 0.003)
    b = fd_sector(73002, 2.0, 40, 1e-3, 0.03, RD.SQRT10, 10)
    fa = fd_4x4(73001, 64, 0.003, eig_fn=_wrong_eig)
    fb = fd_sector(73002, 2.0, 40, 1e-3, 0.03, RD.SQRT10, 10, wrong=True)
    met = all(v <= 1e-7 for v in list(a.values()) + list(b.values()))
    fails = all(fa[k] > 1e-7 for k in ("A2", "B")) and all(fb[k] > 1e-7 for k in ("A2", "B"))
    d = {"id": "C-3", "met": bool(met), "try": try_n, "bar": 1e-7, "rel_errors_4x4": a, "rel_errors_sector": b,
         "polar": "not in this go (IK cut, plan section 0)", "plan_time": dict(note="derived; M5.68 C6's bar"),
         "fail_input": "the eigenvector of the wrong eigenvalue in a weight", "fail_rel_errors_4x4": fa,
         "fail_rel_errors_sector": fb, "fail_input_fails": bool(fails), "fail_input_as_plan_says": bool(fails),
         "reading_of_as_plan": "derived: the weighted readings read beyond the bar"}
    return _w(out, d)


# ============================================================================= C-0: the central fact
def _bg_field(x, y, rng_state, delta=0.03, a=0.2):
    """a synthetic background that is not stationary: the winding line with a smooth perturbation of all ten entries
    (complex arguments allowed: derivatives by complex step)."""
    Rp, cen, amp = rng_state
    s0, b0 = delta / 2.0, delta / 2.0
    q = x * x + y * y
    sq = np.sqrt(q)
    f = b0 * np.tanh(sq / a) / sq
    M = np.zeros(np.shape(x) + (4, 4), dtype=complex)
    M[..., 0, 0] = GAMMA
    M[..., 3, 3] = 1.0
    M[..., 1, 1] = s0 + f * x
    M[..., 2, 2] = s0 - f * x
    M[..., 1, 2] = M[..., 2, 1] = f * y
    for k in range(len(Rp)):
        bump = amp * np.exp(-((x - cen[k, 0]) ** 2 + (y - cen[k, 1]) ** 2) / 0.05)
        M = M + bump[..., None, None] * Rp[k]
    return M


def _stream(x, y, A, x0, y0, sg):
    e = A * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / sg ** 2)
    ux, uy = -2 * (x - x0) / sg ** 2, -2 * (y - y0) / sg ** 2
    return e * ux, e * uy, e * (ux * ux - 2 / sg ** 2), e * (uy * uy - 2 / sg ** 2), e * ux * uy


def _backward(X, Y, kind, fl, steps=400):
    """the backward map of the flow at time 1 and its Jacobian (RK4 on the variational equations)."""
    def rhs(p1, p2, J):
        px, py, pxx, pyy, pxy = _stream(p1, p2, *fl)
        if kind == "area":
            v1, v2, D = py, -px, ((pxy, pyy), (-pxx, -pxy))
        else:
            v1, v2, D = px, py, ((pxx, pxy), (pxy, pyy))
        Dv = np.stack([np.stack(D[0], -1), np.stack(D[1], -1)], -2)
        return v1, v2, Dv @ J
    y1, y2 = X.copy(), Y.copy()
    J = np.zeros(X.shape + (2, 2))
    J[..., 0, 0] = J[..., 1, 1] = 1.0
    hh = -1.0 / steps
    for _ in range(steps):
        k1 = rhs(y1, y2, J)
        k2 = rhs(y1 + hh / 2 * k1[0], y2 + hh / 2 * k1[1], J + hh / 2 * k1[2])
        k3 = rhs(y1 + hh / 2 * k2[0], y2 + hh / 2 * k2[1], J + hh / 2 * k2[2])
        k4 = rhs(y1 + hh * k3[0], y2 + hh * k3[1], J + hh * k3[2])
        y1 = y1 + hh / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y2 = y2 + hh / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        J = J + hh / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    return y1, y2, J


def flow_invariance(N, seed, fl, delta=0.03, amp=0.004, L=1.0, kappa=1.0, H=1.0):
    """the relative changes of the quartic and the pin along the area-preserving flow and along a flow that changes
    area, on an N x N uniform grid of [-L, L]^2 offset from the axis."""
    rng = np.random.default_rng(seed)
    Rp = rng.normal(size=(3, 4, 4))
    Rp = Rp + np.swapaxes(Rp, 1, 2)
    cen = rng.uniform(-0.3, 0.3, size=(3, 2))
    st = (Rp, cen, amp)
    dt = np.array([0.0, delta, 1.0, GAMMA])
    xs = np.linspace(-L, L, N) + 0.41 * (2 * L / (N - 1))
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    wa = (xs[1] - xs[0]) ** 2
    hc = 1e-30

    def terms(px, py, J=None):
        M = _bg_field(px, py, st, delta).real
        Mx = _bg_field(px + 1j * hc, py, st, delta).imag / hc
        My = _bg_field(px, py + 1j * hc, st, delta).imag / hc
        if J is not None:
            Mx, My = (Mx * J[..., 0, 0][..., None, None] + My * J[..., 1, 0][..., None, None],
                      Mx * J[..., 0, 1][..., None, None] + My * J[..., 1, 1][..., None, None])
        C = Mx @ My - My @ Mx
        quart = kappa * wa * float(np.sum(C * C))
        lam = np.linalg.eigvalsh(M)
        pin = H * wa * float(np.sum((lam - dt) ** 2))
        return quart, pin
    q0, p0 = terms(X, Y)
    out = {}
    for kind in ("area", "gradient"):
        y1, y2, J = _backward(X, Y, kind, fl)
        q1, p1 = terms(y1, y2, J)
        out[kind] = dict(quartic_rel=q1 / q0 - 1, pin_rel=p1 / p0 - 1,
                         max_displacement=float(np.max(np.hypot(y1 - X, y2 - Y))),
                         max_det_dev=float(np.max(np.abs(np.linalg.det(J) - 1))))
    return out


C0_FLOW = (0.03, 0.12, 0.05, 0.15)   # stream-function amplitude, center, width: largest displacement about 0.155


def control_C0(out, try_n=1):
    """C-0 on the synthetic background: the quartic and the pin along a finite area-preserving flow of the plane,
    on 400 and 800 points a side; each relative change within the bar 1e-5. Failing input: a flow that changes area
    (the gradient flow of the same stream function)."""
    res = {N: flow_invariance(N, 70001, C0_FLOW) for N in (400, 800)}
    met = all(abs(res[N]["area"]["quartic_rel"]) <= 1e-5 and abs(res[N]["area"]["pin_rel"]) <= 1e-5 for N in res)
    fails = all(abs(res[N]["gradient"]["quartic_rel"]) > 1e-5 and abs(res[N]["gradient"]["pin_rel"]) > 1e-5 for N in res)
    d = {"id": "C-0", "met": bool(met), "try": try_n, "bar": 1e-5, "reads": {str(k): v for k, v in res.items()},
         "plan_time": dict(quartic=-2.2e-15, pin_400=3.6e-7, pin_800=-8.0e-8, fail_quartic_factor=44, fail_pin=-0.19,
                           max_displacement=0.155),
         "fail_input": "a flow that changes area", "fail_input_fails": bool(fails),
         "fail_input_as_plan_says": bool(fails),
         "reading_of_as_plan": "the quartic and the pin both change beyond the bar (own background and flow; the "
                               "plan's factor 44 and -0.19 printed beside)",
         "scope": "the synthetic background only; the P backgrounds are not in this go (plan section 0)"}
    return _w(out, d)


def _w(out, d):
    LT.write_json(Path(out) / "result.json", d)
    return d


# ============================================================================= selftest
def selftest():
    ok = True

    def chk(name, cond, val):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name}: {val}")
    # gradients on toy points (other seeds, sizes, eps than C-3)
    e = fd_4x4(91, 12, 0.01)
    chk("4x4 gradients (toy) vs central differences", all(v < 1e-7 for v in e.values()), e)
    ew = fd_4x4(91, 12, 0.01, eig_fn=_wrong_eig)
    chk("4x4 wrong eigenvector: A2 and B must not reach 1e-7", ew["A2"] > 1e-7 and ew["B"] > 1e-7, ew)
    # B by two code paths
    rng = np.random.default_rng(92)
    M, Ds = _rand_points(rng, 6, 0.02)
    f1 = eig_dens(M, [Ds[0]], 0.2, "B", need_grad=False)
    f2 = fb_rational(M, Ds[0], 0.2)
    chk("F_B: eigen path = rational path (eps 0.2, well conditioned)", np.max(np.abs(f1 / f2 - 1)) < 1e-9,
        float(np.max(np.abs(f1 / f2 - 1))))
    f3 = fb_rational(M, Ds[0], 0.3)
    chk("F_B rational at another eps (must not equal)", np.max(np.abs(f1 / f3 - 1)) > 1e-6, float(np.max(np.abs(f1 / f3 - 1))))
    # smoothness at a degenerate pair (toy: 512 points, eps = 0.001, t = 1e-6 and 1e-5: the defect falls as t^4)
    dd = split_defect(512, 1e-6, 0.001)
    d5 = split_defect(512, 1e-5, 0.001)
    chk("rotating split (toy): A2 and B defects small", abs(dd["A2"]) < 1e-9 and abs(dd["B"]) < 1e-9, dd)
    chk("rotating split (toy): A2 and B defects fall as t^4",
        all(3e3 < abs(d5[k] / dd[k]) < 3e4 for k in ("A2", "B")), {k: d5[k] / dd[k] for k in ("A2", "B")})
    chk("rotating split (toy): the unweighted near -4, A near -2 (must not be small)",
        abs(dd["U"] + 4) < 0.05 and abs(dd["A"] + 2) < 0.05, (dd["U"], dd["A"]))
    # bounds (toy: 4 fields of 256 points, eps 0.001)
    bv = bounds_violations(93, 256, 4, 0.001)
    chk("bounds hold (toy)", bv["outside_B"] == 0 and bv["outside_A2"] == 0, bv)
    bf = bounds_violations(93, 256, 4, 0.001, fail=True)
    chk("bounds with the weight D^2/(D^2+eps^2) (toy): must be violated", bf["outside_B"] > 0 and bf["outside_A2"] > 0, bf)
    # the central fact (toy: 120 points a side, a weaker flow, another background)
    fi = flow_invariance(120, 94, (0.02, 0.1, 0.0, 0.2))
    chk("flow (toy): area-preserving keeps the quartic", abs(fi["area"]["quartic_rel"]) < 1e-10, fi["area"])
    chk("flow (toy): area-changing moves the quartic and the pin",
        abs(fi["gradient"]["quartic_rel"]) > 1e-3 and abs(fi["gradient"]["pin_rel"]) > 1e-3, fi["gradient"])
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control")
    ap.add_argument("--out")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.control:
        fn = {"C-0": control_C0, "C-1": control_C1, "C-2": control_C2, "C-3": control_C3}[a.control]
        print(json.dumps(LT.jsonable(fn(a.out, a.try_n)), indent=1))
    elif a.selftest:
        sys.exit(0 if selftest() else 1)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
