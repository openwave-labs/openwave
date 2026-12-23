#!/usr/bin/env python3
"""M13.2 maintainer recompute: free evolution of the B = 1 Adkins-Nappi soliton by a second route.

Written from the equations of ../tasks/m13_2_task_details.md, section 2. It imports nothing from
the author's package and reads no file of it. What differs from the author's solver:

  vector field   second order in time, all four components, from d_mu w^mu = 0:
                     w_mu'' = Lap(w_mu) - m_V^2 w_mu + g J_mu - gamma w_mu',   J = (B^0, B)
                 with E = -grad w_0 - w' and curl w entering the force on Phi
  time step      kick-drift-kick, Phi moving along the exact great circle of S^3,
                 the velocity-dependent forces closed by two corrector passes (second order)
  charge         next to h^3 sum B^0, the degree of the map: the signed count of the tetrahedra of
                 the grid (six per cell) whose image contains a fixed point of S^3, an integer
  start          LOP, a kick with no mirror symmetry: center off the grid's symmetry point, oblique
                 shears and graded squeezes of a few percent, and a lopsided velocity

The first derivative and the Laplacian are the standard fourth-order stencils on the same
cell-centered grids. The absorbing layer has the profile of the task
page; here it damps the time derivative of all four vector components.

Usage (each case is one process; NUMBA_NUM_THREADS sets its cores):
  python3 m13_2_maintainer_recompute.py --case lop_r2 --out lop_r2.json
  python3 m13_2_maintainer_recompute.py --merge a.json b.json ... --out m13_2_maintainer_recompute.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numba as nb
import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import CubicSpline

TWO_PI2 = 2.0 * math.pi**2
M_PI, M_V2 = 1.0, 3.0
# name: (N, L, start, T, g, step over h, absorbing layer strength)
CASES = {
    "a0_r1": (64, 8.0, "A0", 30.0, 15.0, 0.2, 1.5),
    "lop_r1": (64, 8.0, "LOP", 30.0, 15.0, 0.2, 1.5),
    "lop_r2": (96, 8.0, "LOP", 30.0, 15.0, 0.2, 1.5),
    "lop_r3": (96, 12.0, "LOP", 30.0, 15.0, 0.2, 1.5),
    "lop_r1_g10": (64, 8.0, "LOP", 15.0, 10.0, 0.2, 1.5),
    "lop_r1_g25": (64, 8.0, "LOP", 15.0, 25.0, 0.2, 1.5),
    "c0_r1": (64, 8.0, "LOP", 1.5, 0.0, 0.2, 1.5),
    "c0_r2": (96, 8.0, "LOP", 1.5, 0.0, 0.2, 1.5),
    "dt_1": (64, 8.0, "LOP", 2.0, 15.0, 0.2, 0.0),
    "dt_2": (64, 8.0, "LOP", 2.0, 15.0, 0.1, 0.0),
    "dt_4": (64, 8.0, "LOP", 2.0, 15.0, 0.05, 0.0),
}


def static_profile(g):
    """F(r) of the static hedgehog at coupling g, from its boundary-value problem."""
    r0, rmax, mv = 1e-3, 14.0, math.sqrt(M_V2)

    def ode(r, y):
        f, fp, w, wp = y
        s, c = np.sin(f), np.cos(f)
        fpp = -2 * fp / r + 2 * s * c / r**2 + M_PI**2 * s + g / TWO_PI2 * s**2 * wp / r**2
        wpp = -2 * wp / r + M_V2 * w + g / TWO_PI2 * s**2 * fp / r**2
        return np.vstack([fp, fpp, wp, wpp])

    def bc(a, b):
        tail_f, tail_w = (1 + M_PI * rmax) / rmax, (1 + mv * rmax) / rmax
        return np.array(
            [a[0] - np.pi - a[1] * r0, a[3], b[0] * tail_f + b[1], b[2] * tail_w + b[3]]
        )

    r = np.r_[np.linspace(r0, 3, 1500), np.linspace(3.01, rmax, 700)]
    ef, ew = np.exp(-r / 0.45), np.exp(-r / 0.6)
    sol = solve_bvp(
        ode,
        bc,
        r,
        np.vstack([np.pi * ef, -np.pi / 0.45 * ef, 2 * ew, -2 / 0.6 * ew]),
        tol=1e-8,
        max_nodes=100000,
    )
    if sol.status != 0:
        raise RuntimeError(sol.message)
    x = np.r_[0.0, np.linspace(r0, rmax, 20000)]
    return CubicSpline(x, np.r_[np.pi, sol.sol(x[1:])[0]])


@nb.njit(inline="always")
def det3(ax, ay, az, bx, by, bz, cx, cy, cz):
    return ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)


@nb.njit(inline="always")
def cross4(u, v, w):
    """C_a = eps_abcd u_b v_c w_d."""
    return (
        det3(u[1], u[2], u[3], v[1], v[2], v[3], w[1], w[2], w[3]),
        -det3(u[0], u[2], u[3], v[0], v[2], v[3], w[0], w[2], w[3]),
        det3(u[0], u[1], u[3], v[0], v[1], v[3], w[0], w[1], w[3]),
        -det3(u[0], u[1], u[2], v[0], v[1], v[2], w[0], w[1], w[2]),
    )


@nb.njit(inline="always")
def dot4(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]


@nb.njit
def grad(f, a, n, c1, c2):
    i, j, k, ip, im, i2, i_2, jp, jm, j2, j_2, kp, km, k2, k_2 = n
    return (
        c1 * (f[a, ip, j, k] - f[a, im, j, k]) + c2 * (f[a, i2, j, k] - f[a, i_2, j, k]),
        c1 * (f[a, i, jp, k] - f[a, i, jm, k]) + c2 * (f[a, i, j2, k] - f[a, i, j_2, k]),
        c1 * (f[a, i, j, kp] - f[a, i, j, km]) + c2 * (f[a, i, j, k2] - f[a, i, j, k_2]),
    )


@nb.njit
def lapl(f, a, n, l0, l1, l2):
    i, j, k, ip, im, i2, i_2, jp, jm, j2, j_2, kp, km, k2, k_2 = n
    near = (
        f[a, ip, j, k]
        + f[a, im, j, k]
        + f[a, i, jp, k]
        + f[a, i, jm, k]
        + f[a, i, j, kp]
        + f[a, i, j, km]
    )
    far = (
        f[a, i2, j, k]
        + f[a, i_2, j, k]
        + f[a, i, j2, k]
        + f[a, i, j_2, k]
        + f[a, i, j, k2]
        + f[a, i, j, k_2]
    )
    return l0 * f[a, i, j, k] + l1 * near + l2 * far


@nb.njit(parallel=True)
def forces(P, V, W, Wt, gam, h, g, aP, aW, B0):
    """Tangent acceleration of Phi, acceleration of w_mu, and the charge density."""
    N = P.shape[1]
    c1, c2 = 8 / (12 * h), -1 / (12 * h)
    l0, l1, l2 = -90 / (12 * h * h), 16 / (12 * h * h), -1 / (12 * h * h)
    for i in nb.prange(N):
        for j in range(N):
            for k in range(N):
                n = (
                    *(i, j, k),
                    *((i + 1) % N, (i - 1) % N, (i + 2) % N, (i - 2) % N),
                    *((j + 1) % N, (j - 1) % N, (j + 2) % N, (j - 2) % N),
                    *((k + 1) % N, (k - 1) % N, (k + 2) % N, (k - 2) % N),
                )
                p = (P[0, i, j, k], P[1, i, j, k], P[2, i, j, k], P[3, i, j, k])
                v = (V[0, i, j, k], V[1, i, j, k], V[2, i, j, k], V[3, i, j, k])
                q0, q1 = grad(P, 0, n, c1, c2), grad(P, 1, n, c1, c2)
                q2, q3 = grad(P, 2, n, c1, c2), grad(P, 3, n, c1, c2)
                dx = (q0[0], q1[0], q2[0], q3[0])
                dy = (q0[1], q1[1], q2[1], q3[1])
                dz = (q0[2], q1[2], q2[2], q3[2])
                yz, zx, xy = cross4(p, dy, dz), cross4(p, dz, dx), cross4(p, dx, dy)
                b0 = (
                    dot4(dx, yz) / TWO_PI2
                )  # B^0 = -det(Phi, d_x Phi, d_y Phi, d_z Phi) / (2 pi^2)
                B0[i, j, k] = b0
                damp = gam[i, j, k]
                f = [0.0, 0.0, 0.0, 0.0]
                if g != 0:
                    cur = (
                        b0,
                        -dot4(v, yz) / TWO_PI2,
                        -dot4(v, zx) / TWO_PI2,
                        -dot4(v, xy) / TWO_PI2,
                    )
                    g0, gx = grad(W, 0, n, c1, c2), grad(W, 1, n, c1, c2)
                    gy, gz = grad(W, 2, n, c1, c2), grad(W, 3, n, c1, c2)
                    ex, ey, ez = (
                        -g0[0] - Wt[1, i, j, k],
                        -g0[1] - Wt[2, i, j, k],
                        -g0[2] - Wt[3, i, j, k],
                    )
                    mx, my, mz = gz[1] - gy[2], gx[2] - gz[0], gy[0] - gx[1]
                    tx, ty, tz = cross4(p, v, dx), cross4(p, v, dy), cross4(p, v, dz)
                    for a in range(4):
                        electric = ex * yz[a] + ey * zx[a] + ez * xy[a]
                        magnetic = mx * tx[a] + my * ty[a] + mz * tz[a]
                        f[a] = -g / TWO_PI2 * (electric - magnetic)
                        aW[a, i, j, k] = (
                            lapl(W, a, n, l0, l1, l2)
                            - M_V2 * W[a, i, j, k]
                            + g * cur[a]
                            - damp * Wt[a, i, j, k]
                        )
                s = (
                    lapl(P, 0, n, l0, l1, l2) + M_PI**2 + f[0],
                    lapl(P, 1, n, l0, l1, l2) + f[1],
                    lapl(P, 2, n, l0, l1, l2) + f[2],
                    lapl(P, 3, n, l0, l1, l2) + f[3],
                )
                along = dot4(s, p)
                for a in range(4):
                    aP[a, i, j, k] = s[a] - along * p[a] - damp * v[a]


@nb.njit(parallel=True)
def drift(P, V, dt):
    """Move Phi along its great circle for dt and carry the velocity with it."""
    N = P.shape[1]
    for i in nb.prange(N):
        for j in range(N):
            for k in range(N):
                t = speed = norm = 0.0
                for a in range(4):
                    t += P[a, i, j, k] * V[a, i, j, k]
                for a in range(4):
                    V[a, i, j, k] -= t * P[a, i, j, k]
                    speed += V[a, i, j, k] ** 2
                speed = math.sqrt(speed)
                c = math.cos(speed * dt)
                s = math.sin(speed * dt) / speed if speed > 1e-14 else dt
                for a in range(4):
                    p, v = P[a, i, j, k], V[a, i, j, k]
                    P[a, i, j, k] = c * p + s * v
                    V[a, i, j, k] = c * v - speed**2 * s * p
                    norm += P[a, i, j, k] ** 2
                norm = math.sqrt(norm)
                for a in range(4):
                    P[a, i, j, k] /= norm


TETRA = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
)
ORIENT = np.array([-1, 1, 1, -1, -1, 1])  # with the sign of B^0


@nb.njit(parallel=True)
def degree(P, q, tetra, orient):
    """Signed number of grid tetrahedra whose image on S^3 contains the point q."""
    N = P.shape[1]
    total = 0
    for i in nb.prange(N - 1):
        A, M = np.empty((4, 4)), np.empty((4, 4))
        for j in range(N - 1):
            for k in range(N - 1):
                for t in range(6):
                    reach = 0.0
                    for m in range(4):
                        c = tetra[t, m]
                        for a in range(4):
                            A[a, m] = P[a, i + (c & 1), j + ((c >> 1) & 1), k + (c >> 2)]
                            reach += q[a] * A[a, m]
                    if reach <= 0:
                        continue
                    D = np.linalg.det(A)
                    if abs(D) < 1e-300:
                        continue
                    inside = True
                    for m in range(4):
                        M[:] = A
                        M[:, m] = q
                        if np.linalg.det(M) / D < 0:
                            inside = False
                            break
                    if inside:
                        total += orient[t] * (1 if D > 0 else -1)
    return total


def start_field(N, L, arm, profile):
    h = L / N
    x = -L / 2 + (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    a, b, c = X, Y, Z
    if arm == "LOP":
        u, v, w = X - 0.031, Y + 0.047, Z - 0.022
        near = np.exp(-(u * u + v * v + w * w))
        a = u + 0.05 * v + 0.04 * w + 0.06 * u * near
        b = v + 0.05 * w - 0.03 * u + 0.05 * w * w * near
        c = w + 0.04 * u + 0.05 * u * v * near
    r = np.sqrt(a * a + b * b + c * c)
    F = np.where(r < 14, profile(np.minimum(r, 14)), 0.0)
    P = np.array([np.cos(F)] + [np.sin(F) * s / np.maximum(r, 1e-12) for s in (a, b, c)])
    P /= np.sqrt((P * P).sum(0))
    V = np.zeros_like(P)
    if arm == "LOP":
        e = np.exp(-((X - 0.2) ** 2 + (Y + 0.1) ** 2 + (Z - 0.15) ** 2) / 0.25)
        V[1], V[2], V[3] = 0.35 * e, -0.2 * e * (1 + X), 0.5 * e * Y
        V -= (V * P).sum(0) * P
    return h, (X, Y, Z), P, V


def evolve(N, L, arm, T, g, cfl, strength):
    h, xyz, P, V = start_field(N, L, arm, static_profile(g if g else 15.0))
    R = np.sqrt(sum(s * s for s in xyz))
    gam = strength * np.clip((R - 0.375 * L) / (0.125 * L), 0, 1) ** 2
    W, Wt, aP, aW = (np.zeros_like(P) for _ in range(4))
    B0 = np.zeros((N, N, N))
    forces(P, V, W, Wt, gam, h, g, aP, aW, B0)
    if g:  # static w_0 of the starting charge density
        kh = 2 * np.pi * np.fft.fftfreq(N)
        s = (30 - 32 * np.cos(kh) + 2 * np.cos(2 * kh)) / (12 * h * h)
        symbol = s[:, None, None] + s[None, :, None] + s[None, None, :]
        W[0] = np.fft.ifftn(g * np.fft.fftn(B0) / (symbol + M_V2)).real
        forces(P, V, W, Wt, gam, h, g, aP, aW, B0)

    def d(f, ax):
        near, far = np.roll(f, -1, ax) - np.roll(f, 1, ax), np.roll(f, -2, ax) - np.roll(f, 2, ax)
        return (8 * near - far) / (12 * h)

    def lap(f):
        near = sum(np.roll(f, 1, a) + np.roll(f, -1, a) for a in range(3))
        far = sum(np.roll(f, 2, a) + np.roll(f, -2, a) for a in range(3))
        return (16 * near - far - 90 * f) / (12 * h * h)

    points = [
        np.array(q) / np.linalg.norm(q)
        for q in ([-0.31, 0.52, 0.43, -0.67], [0.12, -0.71, 0.55, 0.41], [-0.83, 0.11, -0.37, 0.4])
    ]

    def read(t):
        H = (
            0.5 * (V * V).sum()
            - 0.5 * sum((P[a] * lap(P[a])).sum() for a in range(4))
            + M_PI**2 * (1 - P[0]).sum()
        )
        lorenz = None
        if g:
            G = [[d(W[a], ax) for ax in range(3)] for a in range(4)]
            E = [-G[0][ax] - Wt[ax + 1] for ax in range(3)]
            M = [G[3][1] - G[2][2], G[1][2] - G[3][0], G[2][0] - G[1][1]]
            H += 0.5 * (sum((e * e).sum() for e in E + M) + M_V2 * (W * W).sum())
            inner = R < 0.375 * L
            div = (Wt[0] + G[1][0] + G[2][1] + G[3][2])[inner]
            lorenz = float(np.sqrt((div**2).sum() / ((g * B0)[inner] ** 2).sum()))
        pos = np.maximum(B0, 0)
        tot = pos.sum()
        cen = [float((pos * s).sum() / tot) for s in xyz]
        rel = [s - c for s, c in zip(xyz, cen)]
        Q = np.array([[(pos * p * q).sum() / tot for q in rel] for p in rel])
        ev = np.linalg.eigvalsh(Q)
        return {
            "t": t,
            "H": float(H * h**3),
            "B_sum": float(B0.sum() * h**3),
            "degree": [int(degree(P, q, TETRA, ORIENT)) for q in points],
            "r_rms": float(np.sqrt(np.trace(Q))),
            "axis_ratio": float(np.sqrt(ev[2] / ev[0])),
            "center": cen,
            "phi0_min": float(P[0].min()),
            "lorenz_rel": lorenz,
        }

    steps = round(T / (cfl * h))
    dt = T / steps
    every = max(1, round((0.5 if g else 0.1) / dt))
    series = [read(0.0)]
    for m in range(1, steps + 1):
        V += 0.5 * dt * aP
        Wt += 0.5 * dt * aW
        drift(P, V, dt)
        W += dt * Wt
        V_half, Wt_half = V.copy(), Wt.copy()
        V += 0.5 * dt * aP
        Wt += 0.5 * dt * aW
        for _ in range(2):
            forces(P, V, W, Wt, gam, h, g, aP, aW, B0)
            V[:] = V_half + 0.5 * dt * aP
            Wt[:] = Wt_half + 0.5 * dt * aW
        if m % every == 0 or m == steps:
            series.append(read(m * dt))
            if not math.isfinite(series[-1]["H"]):
                break
    return series


def summary(series, T):
    late = [s for s in series if s["t"] >= T / 2]
    r0 = series[0]["r_rms"]
    return {
        "finite_to": series[-1]["t"],
        "samples": len(series),
        "degrees_seen": sorted({x for s in series for x in s["degree"]}),
        "first_t_degree_not_1": next((s["t"] for s in series if s["degree"] != [1, 1, 1]), None),
        "B_sum_max_rel_change": max(abs(s["B_sum"] / series[0]["B_sum"] - 1) for s in series),
        "r_over_r0": [min(s["r_rms"] for s in series) / r0, max(s["r_rms"] for s in series) / r0],
        "late_mean_r_rms": sum(s["r_rms"] for s in late) / len(late),
        "axis_ratio_first_last": [series[0]["axis_ratio"], series[-1]["axis_ratio"]],
        "H_first_last": [series[0]["H"], series[-1]["H"]],
        "max_center_offset": max(math.dist(s["center"], (0, 0, 0)) for s in series),
        "max_lorenz_rel": max((s["lorenz_rel"] or 0.0) for s in series),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--merge", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.merge:
        docs = [json.loads(p.read_text()) for p in args.merge]
        out = {
            "task": "M13.2",
            "route": "maintainer recompute",
            "cases": {k: v for doc in docs for k, v in doc.items()},
        }
        missing = sorted(set(CASES) - set(out["cases"]))
        if missing:
            raise SystemExit(f"missing cases: {missing}")
        out["cases"] = {k: out["cases"][k] for k in CASES}
    else:
        if not args.case:
            raise SystemExit("give --case or --merge")
        N, L, arm, T, g, cfl, strength = CASES[args.case]
        series = evolve(N, L, arm, T, g, cfl, strength)
        head = {
            "N": N,
            "L": L,
            "start": arm,
            "T": T,
            "g": g,
            "dt_over_h": cfl,
            "absorber": strength,
        }
        out = {args.case: {"setup": head, "summary": summary(series, T), "series": series}}
        print(args.case, json.dumps(out[args.case]["summary"]))
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
