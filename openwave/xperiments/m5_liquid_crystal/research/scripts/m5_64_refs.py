"""M5.64: the references of the plan (section 2 of m5_64_task_details.md): the radial solution of equation (4) on
the vacuum spectrum (control R1, and the ball of radius 6 that control R3 places on the lattice), the frame
identities behind the floor of equation (3) (control R2), and the straight line core of equation (5), whose profile
the reader controls rescale (fact 8).

Equation (4) on the vacuum spectrum (the hard case), q = (cos f, sin f xhat):

    E = 4 pi int dr [ alpha (r^2 f'^2 + 2 sin^2 f) + beta (2 sin^2 f f'^2 + sin^4 f / r^2) ],
    alpha = (8/3) c2 S_I,  beta = (32/3) c4 S_J,  S_I = sum g^2,  S_J = sum_c J_c,  f(0) = pi,  f(R) = 0

on a mapped grid r = 2 x / (1 - x), x uniform (to x = 1 for infinite space, to R / (R + 2) for a ball), midpoint
quadrature per cell. The winding rms radius: <r^2> = int r^2 b dV / int b dV, b = -sin^2 f f' / (2 pi^2 r^2).

Equation (5), per unit length of a straight K line with l2, l3 held and l1 = l2 + g, g(0) = 0, g(3) = s12:

    E / l = 2 pi int r dr [ c2 (g'^2 + g^2 / (2 r^2)) + c4 (g g')^2 / (2 r^2) + K (1 - (g / s12)^2)^2 + (w/9) (g - s12)^2 ]

on r = 3 (0.25 x + 0.75 x^2), 3000 cells; r_1/2 is where g reaches s12 / 2.

    --selftest-r --out FILE      controls R1, R2, R3 with their failing inputs
    --core K                     print r_1/2 of equation (5) at K (cached in the run folder)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_64_energy as EN  # noqa: E402

RESEARCH = HERE.parent
WORK = Path(os.environ.get("M564_WORK", str(RESEARCH / "checkpoints" / "m5_64" / "s")))
C2, C4, S12, S23, W_PIN = EN.C2, EN.C4, EN.S12, EN.S23, EN.W_PIN
LAM = EN.LAM


def spectra(lam=LAM):
    l1, l2, l3 = lam
    g = (l1 - l2, l1 - l3, l2 - l3)
    S_I = sum(v * v for v in g)
    J = [((lam[(c + 1) % 3] - lam[c]) ** 2) * ((lam[(c + 2) % 3] - lam[c]) ** 2) for c in range(3)]
    return S_I, sum(J)


# ----------------------------------------------------------------------------- equation (4), the hard radial solve

def radial(Rmax=None, n=3200, scale=2.0, beta_factor=1.0):
    S_I, S_J = spectra()
    alpha = 8.0 / 3.0 * C2 * S_I
    beta = 32.0 / 3.0 * C4 * S_J * beta_factor
    if Rmax is None:
        x = np.linspace(0.0, 1.0, n + 1)[:-1]
        r = np.concatenate([scale * x / (1 - x), [np.inf]])
    else:
        xm = Rmax / (Rmax + scale)
        x = np.linspace(0.0, xm, n + 1)
        r = scale * x / (1 - x)
    dr = np.diff(r)
    fin = np.isfinite(dr)
    dr_f = np.where(fin, dr, 1.0)
    rm = np.where(fin, 0.5 * (r[:-1] + np.where(np.isfinite(r[1:]), r[1:], r[:-1])), r[:-1])
    w = np.where(fin, 4.0 * np.pi * dr_f, 0.0)  # the last cell of infinite space carries f = 0 at both ends

    def cells(fin_vals):
        f = np.concatenate([[np.pi], fin_vals, [0.0]])
        fm = 0.5 * (f[1:] + f[:-1])
        fp = np.where(fin, (f[1:] - f[:-1]) / dr_f, 0.0)
        s2 = np.sin(fm) ** 2
        e2 = alpha * (rm ** 2 * fp ** 2 + 2.0 * s2)
        e4 = beta * (2.0 * s2 * fp ** 2 + s2 * s2 / np.where(rm > 0, rm, 1.0) ** 2)
        return f, fm, fp, e2, e4

    def fg(v):
        f, fm, fp, e2, e4 = cells(v)
        E = (w * (e2 + e4)).sum()
        s2 = np.sin(fm) ** 2
        ds2 = 2.0 * np.sin(fm) * np.cos(fm)
        rr = np.where(rm > 0, rm, 1.0)
        dfm = w * (alpha * 2.0 * ds2 + beta * (2.0 * ds2 * fp ** 2 + 2.0 * s2 * ds2 / rr ** 2))
        dfp = w * (alpha * 2.0 * rm ** 2 * fp + beta * 4.0 * s2 * fp)
        inv = np.where(fin, 1.0 / dr_f, 0.0)
        g = np.zeros(len(f))
        g[1:] += 0.5 * dfm + dfp * inv
        g[:-1] += 0.5 * dfm - dfp * inv
        return E, g[1:-1]

    rr_in = r[1:-1]
    v = np.pi * np.exp(-rr_in / 1.8)
    for _ in range(3):
        res = minimize(fg, v, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=100000, maxfun=200000, ftol=1e-16, gtol=1e-12, maxcor=30))
        v = res.x
    f, fm, fp, e2, e4 = cells(v)
    E2, E4 = float((w * e2).sum()), float((w * e4).sum())
    b = -(np.sin(fm) ** 2) * fp / (2 * np.pi ** 2 * np.where(rm > 0, rm, 1.0) ** 2)
    vol = w * rm ** 2
    Bt = float((vol * b).sum())
    rms = float(np.sqrt((vol * b * rm ** 2).sum() / Bt))
    return dict(Rmax=Rmax, n=n, E=E2 + E4, E2=E2, E4=E4, B=Bt, rms=rms, message=str(res.message)), r, f


# ----------------------------------------------------------------------------- equation (5), the line core

def line_core(K, R=3.0, n=3000, c4=C4, use_cache=True):
    """Returns (r, g, r_half) of equation (5) at K."""
    cache = WORK / "refs" / f"line_core_K{float(K):g}_c4{c4:g}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        return np.array(z["r"]), np.array(z["g"]), float(z["r_half"])
    x = np.linspace(0, 1, n + 1)
    r = R * (0.25 * x + 0.75 * x ** 2)
    dr = np.diff(r)
    rm = 0.5 * (r[1:] + r[:-1])
    w = 2 * np.pi * rm * dr
    S = S12

    def fg(v):
        g = np.concatenate([[0.0], v, [S]])
        gm = 0.5 * (g[1:] + g[:-1])
        gp = np.diff(g) / dr
        e = (C2 * (gp ** 2 + gm ** 2 / (2 * rm ** 2)) + c4 * (gm * gp) ** 2 / (2 * rm ** 2)
             + K * (1 - (gm / S) ** 2) ** 2 + W_PIN / 9.0 * (gm - S) ** 2)
        de_gm = (C2 * gm / rm ** 2 + c4 * gm * gp ** 2 / rm ** 2 - 4 * K * (gm / S ** 2) * (1 - (gm / S) ** 2)
                 + 2 * W_PIN / 9.0 * (gm - S))
        de_gp = 2 * C2 * gp + c4 * gm ** 2 * gp / rm ** 2
        G = np.zeros(n + 1)
        G[1:] += w * (0.5 * de_gm + de_gp / dr)
        G[:-1] += w * (0.5 * de_gm - de_gp / dr)
        return (w * e).sum(), G[1:-1]

    v = (S * (1 - np.exp(-(r / 0.2) ** 2)))[1:-1]
    for _ in range(6):
        v = minimize(fg, v, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=50000, maxfun=100000, ftol=1e-16, gtol=1e-13, maxcor=50)).x
    g = np.concatenate([[0.0], v, [S]])
    k = int(np.argmax(g >= 0.5 * S))
    rh = float(r[k - 1] + (0.5 * S - g[k - 1]) * (r[k] - r[k - 1]) / (g[k] - g[k - 1]))
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, r=r, g=g, r_half=rh)
    return r, g, rh


# ----------------------------------------------------------------------------- R2, the frame identities

def frame_identities(n=200, seed=6464, swap_J_for_I=False):
    rng = np.random.default_rng(seed)
    lam = LAM
    I = np.array([(lam[(a + 1) % 3] - lam[(a + 2) % 3]) ** 2 for a in range(3)])
    J = np.array([((lam[(c + 1) % 3] - lam[c]) ** 2) * ((lam[(c + 2) % 3] - lam[c]) ** 2) for c in range(3)])
    Juse = I if swap_J_for_I else J
    L = np.diag(lam)
    worst1 = worst2 = 0.0
    for _ in range(n):
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        R = EN.rot_of_q(q)
        om = rng.standard_normal((3, 3))  # omega_i for the three directions i
        Om = np.array([[[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]] for w in om])
        dM = np.array([R @ (O @ L - L @ O) @ R.T for O in Om])
        for i in range(3):
            lhs = (dM[i] ** 2).sum()
            rhs = 2.0 * (I * om[i] ** 2).sum()
            worst1 = max(worst1, abs(lhs - rhs) / abs(lhs))
            for j in range(i + 1, 3):
                C = dM[i] @ dM[j] - dM[j] @ dM[i]
                lhs = (C ** 2).sum()
                cr = np.cross(om[i], om[j])
                rhs = 2.0 * (Juse * cr ** 2).sum()
                worst2 = max(worst2, abs(lhs - rhs) / abs(lhs))
    prod = (lam[0] - lam[1]) * (lam[0] - lam[2]) * (lam[1] - lam[2])
    sq = [float(np.sqrt(I[c] * J[c])) for c in range(3)]
    floor = 12.0 * np.sqrt(C2 * C4) * abs(prod) * 16.0 * np.pi ** 2
    return dict(worst_identity_1=worst1, worst_identity_2=worst2, sqrt_IJ=sq, gap_product=abs(prod), floor=floor)


# ----------------------------------------------------------------------------- R3, the ball on the lattice

def ball_on_lattice(r, f, N, c2=C2, R=6.0):
    x, h, X, Y, Z = EN.mesh(N)
    rr = np.sqrt(X * X + Y * Y + Z * Z)
    F = np.interp(rr, r, f, right=0.0)
    F = np.where(rr > R, 0.0, F)
    rs = np.maximum(rr, 1e-300)
    q = np.stack([np.cos(F), np.sin(F) * X / rs, np.sin(F) * Y / rs, np.sin(F) * Z / rs], -1)
    M = EN.field_of_q(q)
    G = np.zeros(M.shape)
    gU = np.zeros((1, 1, 1, 3, 3))
    idn = np.zeros((N, N, N))
    U2, U4, _, _, _ = EN.Q.kernel(M, G, EN.Q.AVERAGED, h, c2, C4, 0.0, 0.0, 0.0, 0.0, False, False, 0.0, 0.0, 0.0,
                                  gU, gU, idn)
    return float(U2), float(U4), h


def selftest_r(out):
    res = {}
    # R1
    o, r, f = radial(None, 3200)
    ok1 = abs(o["E"] - 1457.67) <= 0.02 and abs(o["rms"] - 2.609) <= 0.001
    of, _, _ = radial(None, 3200, beta_factor=0.5)
    fail1 = abs(of["E"] - 1457.67) <= 0.02 and abs(of["rms"] - 2.609) <= 0.001
    res["R1"] = dict(read=o, plan_time=dict(E=1457.674, E2=728.83, E4=728.85, rms=2.6089), met=bool(ok1),
                     failing_input=dict(what="the quartic weight (32/3) S_J halved", read=of, passes=bool(fail1)))
    print("R1", "met" if ok1 else "NOT MET", round(o["E"], 4), round(o["rms"], 4), "| failing input E", round(of["E"], 3),
          "passes" if fail1 else "fails", flush=True)
    # R2
    fi = frame_identities()
    ok2 = fi["worst_identity_1"] <= 1e-12 and fi["worst_identity_2"] <= 1e-12 and abs(fi["floor"] - 909.58) <= 0.005
    ff = frame_identities(swap_J_for_I=True)
    fail2 = ff["worst_identity_1"] <= 1e-12 and ff["worst_identity_2"] <= 1e-12
    res["R2"] = dict(read=fi, plan_time=dict(identities=3e-15, floor=909.5827), met=bool(ok2),
                     failing_input=dict(what="the commutator weight J_c replaced by I_c", read=ff, passes=bool(fail2)))
    print("R2", "met" if ok2 else "NOT MET", fi, "| failing input", ff["worst_identity_2"], "passes" if fail2 else "fails", flush=True)
    # R3
    ob, rb, fb = radial(6.0, 3200)
    rows = []
    bars = {48: 1.5, 72: 1.0, 96: 0.6, 144: 0.3}
    for N in (48, 72, 96, 144):
        U2, U4, h = ball_on_lattice(rb, fb, N)
        rel = 100.0 * ((U2 + U4) / ob["E"] - 1.0)
        U2f, U4f, _ = ball_on_lattice(rb, fb, N, c2=0.5 * C2)
        relf = 100.0 * ((U2f + U4f) / ob["E"] - 1.0)
        rows.append(dict(N=N, h=h, U2=U2, U4=U4, E=U2 + U4, rel_percent=rel, bar_percent=bars[N],
                         failing_E=U2f + U4f, failing_rel_percent=relf))
        print("R3", N, round(U2 + U4, 3), "%.3f %%" % rel, "| failing %.2f %%" % relf, flush=True)
    rels = [q["rel_percent"] for q in rows]
    ok3 = all(abs(q["rel_percent"]) < q["bar_percent"] for q in rows) and all(abs(rels[i + 1]) < abs(rels[i]) for i in range(3))
    fail3 = all(abs(q["failing_rel_percent"]) < q["bar_percent"] for q in rows)
    res["R3"] = dict(ball=ob, rows=rows, plan_time=dict(E_ball=1548.342, rel_percent=[1.10, 0.68, 0.41, 0.19]), met=bool(ok3),
                     failing_input=dict(what="E2 with a factor one half", passes=bool(fail3)))
    print("R3", "met" if ok3 else "NOT MET", "| ball E", round(ob["E"], 3), "rms", round(ob["rms"], 4),
          "| failing input", "passes" if fail3 else "fails", flush=True)
    # equation (5): the profiles the controls use
    cores = {}
    for K in (150.0, 300.0, 500.0, 1000.0):
        _, _, rh = line_core(K)
        cores[str(int(K))] = rh
    res["line_core_r_half"] = dict(read=cores, plan_time={"150": 0.110, "300": 0.0923, "500": 0.0812, "1000": 0.0682})
    print("line cores", cores, flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest-r", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--core", type=float)
    a = ap.parse_args()
    if a.selftest_r:
        selftest_r(a.out)
        return
    if a.core:
        r, g, rh = line_core(a.core)
        print("K", a.core, "r_half", rh)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
