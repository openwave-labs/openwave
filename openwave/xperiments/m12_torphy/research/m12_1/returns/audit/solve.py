"""Step-one computation. Run as ./py solve.py from this directory.

Axis stages: gauge change along each line (all link phases spread uniformly, flux per link alpha),
then DFT with momenta shifted by alpha, exact propagation and exact time integral of the current.
"""
import json
import sys
import numpy as np

# ---------------- fixed parameters and tolerances (set before any run) ----------------
NX, NY, NZ = 32, 8, 8
KAPPA = LAM = Q = 0.5
EPS = 1e-4
K = 2 * np.pi / 32
H = 1.0 / 20
NSTEPS = 4000

TOL_AXIS_VS_RK4 = 1e-9      # axis stage vs fine RK4
RK4_SUBSTEPS = 2000
TOL_RANDOM_STEP_G = 1e-11   # constraint after one step on a random constrained state


def fwd(X, ax):   # X(r+ax)
    return np.roll(X, -1, axis=ax)


def bwd(X, ax):   # X(r-ax)
    return np.roll(X, 1, axis=ax)


def rho_of(z):
    return (np.abs(z) ** 2).sum(axis=0)


def constraint(E, z, rho_bar):
    div = sum(E[m] - bwd(E[m], m) for m in range(3))
    return div - Q * (rho_of(z) - rho_bar)


# ---------------- stages ----------------
def stage_P(A, E, tau):
    return A - tau * E


def F(A, mu, nu):
    return A[mu] + fwd(A[nu], mu) - fwd(A[mu], nu) - A[nu]


def stage_B(A, E, tau):
    En = E.copy()
    for mu in range(3):
        s = np.zeros_like(A[0])
        for nu in range(3):
            if nu == mu:
                continue
            f = F(A, mu, nu)
            s += f - bwd(f, nu)
        En[mu] = E[mu] + tau * s
    return En


def stage_S(z, tau):
    return np.exp(-1j * tau * LAM * rho_of(z))[None] * z


def stage_axis(z, A, E, mu, tau, update_E=True):
    """Exact flow of the hopping along axis mu for time tau, with E_mu += -q * int j dt."""
    N = z.shape[1 + mu]
    zt = np.moveaxis(z, 1 + mu, -1)            # (2, ..., N)
    shp = zt.shape
    zt = zt.reshape(2, -1, N)                   # (2, L, N)
    th = Q * np.moveaxis(A[mu], mu, -1).reshape(-1, N)   # (L, N)
    L = th.shape[0]
    Phi = np.concatenate([np.zeros((L, 1)), np.cumsum(th[:, :-1], axis=1)], axis=1)
    Theta = th.sum(axis=1)
    alpha = Theta / N                            # (L,)
    jj = np.arange(N)
    phi = Phi - jj[None, :] * alpha[:, None]     # (L, N)
    v = np.exp(-1j * phi)[None] * zt
    c = np.fft.fft(v, axis=-1)                   # (2, L, N)
    p = 2 * np.pi * jj / N
    om = 2 * KAPPA * (1 - np.cos(p[None, :] - alpha[:, None]))   # (L, N)

    if update_E:
        D = om[:, :, None] - om[:, None, :]      # (L, m, n)
        I = tau * np.exp(0.5j * D * tau) * np.sinc(D * tau / (2 * np.pi))
        W = np.exp(1j * np.outer(jj, p))         # (j, m) = e^{i p_m j}
        a = np.conj(c)[:, :, None, :] * np.conj(W)[None, None]          # (2,L,j,m)
        b = (c * np.exp(1j * p))[:, :, None, :] * W[None, None]          # (2,L,j,n)
        S = np.einsum('cljm,lmn,cljn->lj', a, I, b, optimize=True)
        S = S * np.exp(-1j * alpha)[:, None] / N ** 2
        Jint = 2 * KAPPA * S.imag                 # (L, N): int_0^tau j dt
        Jint = Jint.reshape(shp[1:])
        Jint = np.moveaxis(Jint, -1, mu)
        E = E.copy()
        E[mu] = E[mu] - Q * Jint

    vt = np.fft.ifft(c * np.exp(-1j * om * tau)[None], axis=-1)
    zn = (np.exp(1j * phi)[None] * vt).reshape(shp)
    zn = np.moveaxis(zn, -1, 1 + mu)
    return zn, E


def step(z, A, E, broken=False):
    t2 = H / 2
    A = stage_P(A, E, t2)
    E = stage_B(A, E, t2)
    z, E = stage_axis(z, A, E, 0, t2, update_E=not broken)
    z, E = stage_axis(z, A, E, 1, t2)
    z, E = stage_axis(z, A, E, 2, t2)
    z = stage_S(z, H)
    z, E = stage_axis(z, A, E, 2, t2)
    z, E = stage_axis(z, A, E, 1, t2)
    z, E = stage_axis(z, A, E, 0, t2)
    E = stage_B(A, E, t2)
    A = stage_P(A, E, t2)
    return z, A, E


# ---------------- independent checks ----------------
def axis_rhs(z, A, mu):
    U = np.exp(1j * Q * A[mu])[None]
    zp = fwd(z, 1 + mu)
    Um = bwd(U, 1 + mu)
    zm = bwd(z, 1 + mu)
    dz = -1j * KAPPA * (2 * z - np.conj(U) * zp - Um * zm)
    j = 2 * KAPPA * np.imag((np.conj(z) * np.conj(U) * zp).sum(axis=0))
    return dz, -Q * j


def axis_rk4(z, A, E, mu, tau, n):
    dt = tau / n
    Emu = E[mu].copy()
    for _ in range(n):
        k1z, k1e = axis_rhs(z, A, mu)
        k2z, k2e = axis_rhs(z + 0.5 * dt * k1z, A, mu)
        k3z, k3e = axis_rhs(z + 0.5 * dt * k2z, A, mu)
        k4z, k4e = axis_rhs(z + dt * k3z, A, mu)
        z = z + dt / 6 * (k1z + 2 * k2z + 2 * k3z + k4z)
        Emu = Emu + dt / 6 * (k1e + 2 * k2e + 2 * k3e + k4e)
    E = E.copy()
    E[mu] = Emu
    return z, E


def self_checks():
    rng = np.random.default_rng(12345)
    shape = (6, 5, 4)
    z = rng.normal(size=(2,) + shape) + 1j * rng.normal(size=(2,) + shape)
    A = rng.normal(size=(3,) + shape) * 2.0
    E = rng.normal(size=(3,) + shape)
    worst = 0.0
    for mu in range(3):
        z1, E1 = stage_axis(z, A, E, mu, H / 2)
        z2, E2 = axis_rk4(z, A, E, mu, H / 2, RK4_SUBSTEPS)
        d = max(np.abs(z1 - z2).max(), np.abs(E1 - E2).max())
        print(f"check axis {mu}: max |fft-route - rk4| = {d:.3e}")
        worst = max(worst, d)
    if not worst < TOL_AXIS_VS_RK4:
        print("STOP: own routes disagree (axis stage vs RK4)")
        sys.exit(2)
    # random constrained state: pick E so that G = 0 by adding a longitudinal piece along x lines is awkward;
    # instead build E with div E = q (rho - rho_bar) by solving on the lattice in Fourier space.
    rho_bar = rho_of(z).mean()
    src = Q * (rho_of(z) - rho_bar)
    kx = [2 * np.pi * np.fft.fftfreq(n) for n in shape]
    KX = np.meshgrid(*kx, indexing='ij')
    lap = sum(2 - 2 * np.cos(k) for k in KX)
    lap[0, 0, 0] = 1.0
    phi_hat = np.fft.fftn(src) / lap
    phi_hat[0, 0, 0] = 0.0
    phi_s = np.real(np.fft.ifftn(phi_hat))      # -Laplacian phi = src
    E0 = np.stack([phi_s - fwd(phi_s, m) for m in range(3)])  # E = -grad_forward phi
    Ec = E0 + 0.0
    # add a divergence-free random piece: curl of random field is messy; use E0 plus constant
    Ec = Ec + rng.normal(size=(3, 1, 1, 1))
    g0 = np.abs(constraint(Ec, z, rho_bar)).max()
    zz, AA, EE = z, A, Ec
    for _ in range(3):
        zz, AA, EE = step(zz, AA, EE)
    g1 = np.abs(constraint(EE, zz, rho_bar)).max()
    print(f"check random state: G before {g0:.3e}, after 3 steps {g1:.3e}")
    if not g1 < TOL_RANDOM_STEP_G:
        print("STOP: random-state constraint check failed")
        sys.exit(3)


# ---------------- production ----------------
def initial():
    a = np.arange(NX)
    f1 = np.cos(K * a)
    f = np.broadcast_to(f1[:, None, None], (NX, NY, NZ)).copy()
    z = np.zeros((2, NX, NY, NZ), dtype=complex)
    z[0] = 1 + EPS * f
    A = np.zeros((3, NX, NY, NZ))
    E = np.zeros((3, NX, NY, NZ))
    ex = Q * (EPS * np.sin(K * (a + 0.5)) / np.sin(K / 2)
              + (EPS ** 2 / 4) * np.sin(2 * K * (a + 0.5)) / np.sin(K))
    E[0] = ex[:, None, None]
    return z, A, E, f


def run(broken):
    z, A, E, f = initial()
    rho_bar = rho_of(z).mean()
    norm0 = rho_of(z).sum()
    f2 = (f * f).sum()
    g0 = np.abs(constraint(E, z, rho_bar)).max()
    d = [((f * (rho_of(z) - rho_bar)).sum() / f2)]
    gmax = g0
    nmax = 0.0
    for n in range(1, NSTEPS + 1):
        z, A, E = step(z, A, E, broken=broken)
        rho = rho_of(z)
        d.append((f * (rho - rho_bar)).sum() / f2)
        gmax = max(gmax, np.abs(constraint(E, z, rho_bar)).max())
        nmax = max(nmax, abs(rho.sum() - norm0) / norm0)
    d = np.array(d)
    num = (d[1:NSTEPS] * (d[2:NSTEPS + 1] + d[0:NSTEPS - 1])).sum()
    den = 2 * (d[1:NSTEPS] ** 2).sum()
    with np.errstate(invalid='ignore'):
        om = np.arccos(num / den) / H
    return dict(omega_hat=om, max_constraint=gmax, max_norm_change=nmax, g0=g0, d=d)


def fmt(x):
    x = float(x)
    if np.isnan(x):
        return "nan"
    return "%.17e" % x


def main():
    self_checks()
    good = run(False)
    print(f"correct: omega_hat={good['omega_hat']:.17e} max_G={good['max_constraint']:.3e} "
          f"max_norm={good['max_norm_change']:.3e} G0={good['g0']:.3e}")
    bad = run(True)
    print(f"control: omega_hat={bad['omega_hat']:.17e} max_G={bad['max_constraint']:.3e} "
          f"max_norm={bad['max_norm_change']:.3e}")
    # verdict by the criteria fixed in REPORT.md before the run
    reasons = []
    if not bad['max_constraint'] <= 1e-10:
        reasons.append("max_constraint above 1e-10")
    if not bad['max_norm_change'] <= 1e-10:
        reasons.append("max_norm_change above 1e-10")
    if not abs(bad['omega_hat'] - 0.5192) <= 0.01 * 0.5192:
        reasons.append("omega_hat more than 1% from the linear prediction 0.5192")
    verdict = ("broken: " + "; ".join(reasons)) if reasons else "not detected as broken by items 2-4"
    res = {
        "omega_hat": fmt(good['omega_hat']),
        "max_constraint": fmt(good['max_constraint']),
        "max_norm_change": fmt(good['max_norm_change']),
        "constraint_at_time_zero": fmt(good['g0']),
        "control": {
            "omega_hat": fmt(bad['omega_hat']),
            "max_constraint": fmt(bad['max_constraint']),
            "max_norm_change": fmt(bad['max_norm_change']),
            "verdict": verdict,
        },
    }
    with open("results.json", "w") as fh:
        json.dump(res, fh, indent=2)
    with open("d_series.json", "w") as fh:
        json.dump([fmt(x) for x in good['d']], fh)
    print("wrote results.json, d_series.json")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
