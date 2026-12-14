"""Gauged two-component lattice Schroedinger system: split-step evolution.

Run as ./py solve.py . Writes results.json and d_series.json (relative paths).
All tolerances are fixed here, before any run.
"""
import json
import sys

import numpy as np
import scipy
import scipy.linalg

# ---------------------------------------------------------------- parameters
NX, NY, NZ = 32, 8, 8
KAPPA = LAM = Q = 0.5
EPS = 1e-4
K = 2 * np.pi / 32
H = 1.0 / 20
NSTEPS = 4000

# fixed tolerances / thresholds (set before running)
TOL_STAGE_CHECK = 1e-11      # eigen-route vs expm+quadrature route, single stage
TOL_BROKEN_CONSTRAINT = 1e-10
TOL_BROKEN_NORM = 1e-10
TOL_BROKEN_OMEGA_REL = 1e-2
N_GAUSS = 40                 # Gauss-Legendre nodes for the check route

SHAPE = (NX, NY, NZ)


def fwd(f, ax):   # f(r + mu)
    return np.roll(f, -1, axis=ax)


def bwd(f, ax):   # f(r - mu)
    return np.roll(f, 1, axis=ax)


# ---------------------------------------------------------------- observables
def rho_of(z):
    return (np.abs(z) ** 2).sum(axis=-1)


def gauss(E, z, rho_bar):
    div = sum(E[m] - bwd(E[m], m) for m in range(3))
    return div - Q * (rho_of(z) - rho_bar)


def current(z, A, mu):
    U = np.exp(1j * Q * A[mu])
    s = (np.conj(z) * (np.conj(U)[..., None] * fwd(z, mu))).sum(-1)
    return 2 * KAPPA * s.imag


# ---------------------------------------------------------------- stages
def stage_P(A, E, tau):
    A -= tau * E


def plaquette(A, mu, nu):
    return A[mu] + fwd(A[nu], mu) - fwd(A[mu], nu) - A[nu]


def stage_B(A, E, tau):
    dE = np.zeros_like(E)
    for mu in range(3):
        for nu in range(3):
            if nu != mu:
                F = plaquette(A, mu, nu)
                dE[mu] += F - bwd(F, nu)
    E += tau * dE


def stage_S(z, tau):
    z *= np.exp(-1j * tau * LAM * rho_of(z))[..., None]


def line_hamiltonians(Aline):
    """Aline: (L, N) link fields along the line. Returns (L, N, N) Hermitian H."""
    L, N = Aline.shape
    U = np.exp(1j * Q * Aline)
    Hm = np.zeros((L, N, N), dtype=complex)
    idx = np.arange(N)
    nxt = (idx + 1) % N
    Hm[:, idx, idx] = 2 * KAPPA
    Hm[:, idx, nxt] += -KAPPA * np.conj(U)   # -kappa conj(U_a) z_{a+1}
    Hm[:, nxt, idx] += -KAPPA * U            # -kappa U_a z_a  (row a+1)
    return Hm, U


def to_lines(f, mu):
    """Move axis mu to position -1 (scalar field) -> (L, N)."""
    g = np.moveaxis(f, mu, -1)
    return g.reshape(-1, g.shape[-1]), g.shape


def axis_stage(z, A, E, mu, tau, with_current=True):
    """Exact flow of the axis-mu hopping, plus exact time integral of j_mu."""
    zl = np.moveaxis(z, mu, -2)            # (..., N, 2)
    shp = zl.shape
    zl = zl.reshape(-1, shp[-2], 2)        # (L, N, 2)
    Al, ashp = to_lines(A[mu], mu)         # (L, N)
    Hm, U = line_hamiltonians(Al)
    w, V = np.linalg.eigh(Hm)              # H = V diag(w) V^H
    c0 = np.conj(np.swapaxes(V, -1, -2)) @ zl          # (L, N, 2)
    ph = np.exp(-1j * w * tau)
    znew = V @ (ph[..., None] * c0)
    if with_current:
        # Phi_mn = int_0^tau exp(i (w_m - w_n) t) dt  (exact, no branch)
        om = w[:, :, None] - w[:, None, :]
        Phi = tau * np.exp(0.5j * om * tau) * np.sinc(om * tau / (2 * np.pi))
        M = (np.conj(c0)[:, :, None, :] * c0[:, None, :, :]).sum(-1) * Phi
        Qm = np.conj(V) @ M @ np.swapaxes(V, -1, -2)    # Q[a,b] = int conj(z_a).z_b dt
        N = Al.shape[1]
        a = np.arange(N)
        Qab = Qm[:, a, (a + 1) % N]
        J = 2 * KAPPA * (np.conj(U) * Qab).imag         # int_0^tau j_a dt
        J = np.moveaxis(J.reshape(ashp), -1, mu)
        E[mu] -= Q * J
    z[...] = np.moveaxis(znew.reshape(shp), -2, mu)


def step(z, A, E, broken=False):
    stage_P(A, E, H / 2)
    stage_B(A, E, H / 2)
    axis_stage(z, A, E, 0, H / 2, with_current=not broken)
    axis_stage(z, A, E, 1, H / 2)
    axis_stage(z, A, E, 2, H / 2)
    stage_S(z, H)
    axis_stage(z, A, E, 2, H / 2)
    axis_stage(z, A, E, 1, H / 2)
    axis_stage(z, A, E, 0, H / 2)
    stage_B(A, E, H / 2)
    stage_P(A, E, H / 2)


# ---------------------------------------------------------------- check route
def axis_stage_check(z, A, E, mu, tau):
    """Second route: scipy expm on each full line, Gauss-Legendre for int j."""
    zl = np.moveaxis(z, mu, -2)
    shp = zl.shape
    zl = zl.reshape(-1, shp[-2], 2)
    Al, ashp = to_lines(A[mu], mu)
    Hm, U = line_hamiltonians(Al)
    x, wts = np.polynomial.legendre.leggauss(N_GAUSS)
    ts = 0.5 * tau * (x + 1)
    wts = 0.5 * tau * wts
    N = Al.shape[1]
    J = np.zeros(Al.shape)
    zend = np.empty_like(zl)
    for l in range(Al.shape[0]):
        for t, wt in zip(ts, wts):
            zt = scipy.linalg.expm(-1j * t * Hm[l]) @ zl[l]
            s = (np.conj(zt) * (np.conj(U[l])[:, None] * np.roll(zt, -1, axis=0))).sum(-1)
            J[l] += wt * 2 * KAPPA * s.imag
        zend[l] = scipy.linalg.expm(-1j * tau * Hm[l]) @ zl[l]
    J = np.moveaxis(J.reshape(ashp), -1, mu)
    E[mu] -= Q * J
    z[...] = np.moveaxis(zend.reshape(shp), -2, mu)


def stage_check():
    rng = np.random.default_rng(12345)
    z = rng.normal(size=SHAPE + (2,)) + 1j * rng.normal(size=SHAPE + (2,))
    A = rng.normal(size=(3,) + SHAPE)
    E = rng.normal(size=(3,) + SHAPE)
    out = {}
    worst = 0.0
    for mu in range(3):
        z1, A1, E1 = z.copy(), A.copy(), E.copy()
        z2, A2, E2 = z.copy(), A.copy(), E.copy()
        rb = rho_of(z).mean()
        G0 = gauss(E, z, rb)
        axis_stage(z1, A1, E1, mu, H / 2)
        axis_stage_check(z2, A2, E2, mu, H / 2)
        dz = np.abs(z1 - z2).max()
        dE = np.abs(E1 - E2).max()
        dG = np.abs(gauss(E1, z1, rb) - G0).max()
        dn = abs(rho_of(z1).sum() / rho_of(z).sum() - 1)
        out["xyz"[mu]] = {"max_dz": dz, "max_dE": dE, "gauss_drift": dG, "norm_drift": dn}
        worst = max(worst, dz, dE, dG, dn)
    return out, worst


# ---------------------------------------------------------------- run
def prepare():
    a = np.arange(NX)
    f1 = np.cos(K * a)
    f = np.broadcast_to(f1[:, None, None], SHAPE).copy()
    z = np.zeros(SHAPE + (2,), dtype=complex)
    z[..., 0] = 1 + EPS * f
    A = np.zeros((3,) + SHAPE)
    E = np.zeros((3,) + SHAPE)
    ex = Q * (EPS * np.sin(K * (a + 0.5)) / np.sin(K / 2)
              + (EPS ** 2 / 4) * np.sin(2 * K * (a + 0.5)) / np.sin(K))
    E[0] = ex[:, None, None]
    return f, z, A, E


def run(broken):
    f, z, A, E = prepare()
    rho_bar = rho_of(z).mean()
    norm0 = rho_of(z).sum()
    f2 = (f ** 2).sum()
    d = np.empty(NSTEPS + 1)
    G0 = np.abs(gauss(E, z, rho_bar)).max()
    maxG, maxN = G0, 0.0
    d[0] = (f * (rho_of(z) - rho_bar)).sum() / f2
    for n in range(1, NSTEPS + 1):
        step(z, A, E, broken=broken)
        r = rho_of(z)
        d[n] = (f * (r - rho_bar)).sum() / f2
        maxG = max(maxG, np.abs(gauss(E, z, rho_bar)).max())
        maxN = max(maxN, abs(r.sum() / norm0 - 1))
    num = (d[1:NSTEPS] * (d[2:] + d[:-2])).sum()
    den = 2 * (d[1:NSTEPS] ** 2).sum()
    omega_hat = np.arccos(num / den) / H
    return dict(d=d, omega_hat=omega_hat, max_constraint=maxG,
                max_norm_change=maxN, constraint_at_time_zero=G0)


def s17(x):
    x = float(x)
    return "nan" if np.isnan(x) else format(x, ".16e")


def main():
    print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
    chk, worst = stage_check()
    print("stage check (eigen route vs expm+quadrature, plus per-stage drifts):")
    for k_, v in chk.items():
        print("  ", k_, {a: f"{b:.3e}" for a, b in v.items()})
    if not worst < TOL_STAGE_CHECK:
        print(f"ROUTES DISAGREE: worst {worst:.3e} >= {TOL_STAGE_CHECK}; stopping.")
        with open("stage_check_failed.json", "w") as fh:
            json.dump({k_: {a: s17(b) for a, b in v.items()} for k_, v in chk.items()}, fh, indent=1)
        sys.exit(1)

    s = np.sin(K / 2)
    K2 = 4 * s * s
    omega_lin = np.sqrt(2 * KAPPA * Q ** 2 + KAPPA * K2 * (KAPPA * K2 + 2 * LAM))
    print("linear continuous-time omega:", s17(omega_lin))

    good = run(broken=False)
    print("good:", {k_: s17(v) for k_, v in good.items() if k_ != "d"})
    bad = run(broken=True)
    print("control:", {k_: s17(v) for k_, v in bad.items() if k_ != "d"})

    reasons = []
    if not bad["max_constraint"] <= TOL_BROKEN_CONSTRAINT:
        reasons.append(f"max_constraint {bad['max_constraint']:.3e} > {TOL_BROKEN_CONSTRAINT:g}")
    if not bad["max_norm_change"] <= TOL_BROKEN_NORM:
        reasons.append(f"max_norm_change {bad['max_norm_change']:.3e} > {TOL_BROKEN_NORM:g}")
    rel = abs(bad["omega_hat"] / omega_lin - 1)
    if not rel <= TOL_BROKEN_OMEGA_REL:
        reasons.append(f"omega_hat off linear theory by {rel:.3e} relative > {TOL_BROKEN_OMEGA_REL:g}")
    verdict = ("BROKEN: " + "; ".join(reasons)) if reasons else \
        "NOT DETECTED as broken by the pre-declared thresholds"
    # same thresholds applied to the good stepper, for the record
    good_flags = []
    if not good["max_constraint"] <= TOL_BROKEN_CONSTRAINT:
        good_flags.append("constraint")
    if not good["max_norm_change"] <= TOL_BROKEN_NORM:
        good_flags.append("norm")
    if not abs(good["omega_hat"] / omega_lin - 1) <= TOL_BROKEN_OMEGA_REL:
        good_flags.append("omega")
    print("control verdict:", verdict)
    print("good stepper flags:", good_flags or "none")

    res = {
        "omega_hat": s17(good["omega_hat"]),
        "max_constraint": s17(good["max_constraint"]),
        "max_norm_change": s17(good["max_norm_change"]),
        "constraint_at_time_zero": s17(good["constraint_at_time_zero"]),
        "control": {
            "omega_hat": s17(bad["omega_hat"]),
            "max_constraint": s17(bad["max_constraint"]),
            "max_norm_change": s17(bad["max_norm_change"]),
            "verdict": verdict,
        },
    }
    with open("results.json", "w") as fh:
        json.dump(res, fh, indent=1)
    with open("d_series.json", "w") as fh:
        json.dump([s17(x) for x in good["d"]], fh)
    print("omega_lin rel diff (good):", f"{good['omega_hat'] / omega_lin - 1:.3e}")
    print("control d at n=0,1000,2000,3000,4000:", [s17(bad["d"][i]) for i in (0, 1000, 2000, 3000, 4000)])
    print("good    d at n=0,1000,2000,3000,4000:", [s17(good["d"][i]) for i in (0, 1000, 2000, 3000, 4000)])
    print("wrote results.json d_series.json")


if __name__ == "__main__":
    main()
