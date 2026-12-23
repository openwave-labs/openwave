#!/usr/bin/env python3
"""M13.3 maintainer recompute: the pi + E4 + omega soliton of P282 evolved by a second route.

Written from the equations of ../tasks/m13_3_task_details.md, section 2. It imports nothing from
the author's package and reads no file of it. What differs from the author's two 3D solvers:

  derivatives    sixth-order central stencils (theirs are fourth order, the same in both)
  constraint     every gradient of Phi is projected on the tangent space of S^3, so the mass matrix
                 keeps that space and the multiplier mu is zero
  vector field   all four components second order in time, from d_mu w^mu = 0:
                     w_mu'' = Lap(w_mu) - m_V^2 w_mu + g J_mu - gamma w_mu',   J = (B^0, B)
  start          LOP, our own kick with no mirror symmetry, with a kinetic energy of one percent of
                 the static mass, twice that of the author's A3, and no net motion

The time step is RK4 at dt = 0.2 h, and the taper and the absorbing layer have the profiles of
the task page; here the layer damps the time derivative of all four vector components.

The radial cases evolve the collapse control C0 in 1+1 dimensions on four grids. The case
c0_radial_on_3d puts that radial field on the 3D grids of R1 and R2 and reads it the way the 3D
runs are read: the charge as h^3 sum B^0 with fourth-order derivatives, and the degree.

Usage (each case is one process; NUMBA_NUM_THREADS sets its cores):
  python3 m13_3_maintainer_recompute.py --case lop_r1 --out lop_r1.json
  python3 m13_3_maintainer_recompute.py --merge a.json b.json ... --out all.json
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

M_PI, M_V = 139.57 / 92.4, 775.26 / 92.4
KAPPA, G_W = 0.0189270, 8.68840
TWO_PI2 = 2 * math.pi**2

# 3D cases: grid, box, start, end time, (kappa_4, g_omega), strength of the absorbing layer
CASES_3D = {
    "lop_r1": (64, 4.0, "LOP", 18.0, (KAPPA, G_W), 4.0),
    "lop_r2": (96, 4.0, "LOP", 18.0, (KAPPA, G_W), 4.0),
    "lop_no_layer": (64, 4.0, "LOP", 2.0, (KAPPA, G_W), 0.0),
    "c0_r1": (64, 4.0, "LOP", 1.2, (0.0, 0.0), 4.0),
    "c0_r2": (96, 4.0, "LOP", 1.2, (0.0, 0.0), 4.0),
}
# radial collapse control: grid spacing, end time
CASES_RADIAL = {
    "c0_radial_1": (0.005, 5.0),
    "c0_radial_2": (0.0025, 5.0),
    "c0_radial_3": (0.00125, 0.5),
    "c0_radial_4": (0.000625, 0.5),
}
ON_3D = "c0_radial_on_3d"
POINTS = ([-0.31, 0.52, 0.43, -0.67], [0.12, -0.71, 0.55, 0.41], [-0.83, 0.11, -0.37, 0.40])


def static_profile(rmax=9.0):
    """F(r) of the static hedgehog, its mass and the rms radius of its baryon density."""
    r0, cw = 1e-3, G_W / TWO_PI2

    def ode(r, y):
        f, fp, w, wp = y
        s, s2 = np.sin(f), np.sin(2 * f)
        a = r * r + 2 * KAPPA * s * s
        fpp = -2 * r * fp - KAPPA * s2 * fp**2 + s2 * (1 + KAPPA * s * s / r**2)
        fpp = (fpp + r * r * M_PI**2 * s + cw * s * s * wp) / a
        return np.vstack([fp, fpp, wp, -2 * wp / r + M_V**2 * w + cw * s * s * fp / r**2])

    def bc(a, b):
        kr = M_PI * rmax
        return np.array(
            [
                a[0] - np.pi - a[1] * r0,
                a[3] - (M_V**2 * a[2] + cw * a[1] ** 3) * r0 / 3,
                b[1] + b[0] * (1 + kr + 1 / (1 + kr)) / rmax,
                b[3] + b[2] * (1 + M_V * rmax) / rmax,
            ]
        )

    r = np.r_[np.geomspace(r0, 1, 900), np.linspace(1.004, rmax, 700)]
    e = np.exp(-r / 0.3)
    guess = np.vstack([np.pi * e, -np.pi * e / 0.3, e, -e / 0.3])
    sol = solve_bvp(ode, bc, r, guess, tol=1e-9, max_nodes=200000)
    if sol.status != 0:
        raise RuntimeError(sol.message)
    x = np.linspace(r0, rmax, 60001)
    f, fp, w, wp = sol.sol(x)
    s = np.sin(f)
    b = -s * s * fp
    radius = math.sqrt(np.trapezoid(b * x * x, x) / np.trapezoid(b, x))
    e2 = 0.5 * (x * x * fp**2 + 2 * s * s) + x * x * M_PI**2 * (1 - np.cos(f))
    e4 = 0.5 * KAPPA * (2 * s * s * fp**2 + s**4 / x**2)
    ew = 0.5 * x * x * (wp**2 + M_V**2 * w**2)
    mass = 4 * np.pi * np.trapezoid(e2 + e4 + ew, x)
    return CubicSpline(np.r_[0, x], np.r_[np.pi, f]), float(mass), radius


# ---- the collapse control in 1+1 dimensions ----------------------------------------------------


@nb.njit
def radial_steps(F, V, r, d, dt, steps):
    """RK4 on F'' + 2 F'/r - sin(2F)/r^2 - m_pi^2 sin F, with F fixed at both ends."""
    n = len(r)
    kF, kV = np.zeros((4, n)), np.zeros((4, n))
    for _ in range(steps):
        for s in range(4):
            c = (0.0, 0.5, 0.5, 1.0)[s] * dt
            f = F + c * kF[s - 1] if s else F.copy()
            v = V + c * kV[s - 1] if s else V.copy()
            kF[s] = v
            for j in range(1, n - 1):
                lap = (f[j + 1] - 2 * f[j] + f[j - 1]) / d**2 + (f[j + 1] - f[j - 1]) / (d * r[j])
                force = math.sin(2 * f[j]) / r[j] ** 2 + M_PI**2 * math.sin(f[j])
                kV[s, j] = lap - force
        F = F + dt / 6 * (kF[0] + 2 * kF[1] + 2 * kF[2] + kF[3])
        V = V + dt / 6 * (kV[0] + 2 * kV[1] + 2 * kV[2] + kV[3])
    return F, V


def evolve_radial(d, end, fields=None, size=8.0):
    profile, _, radius = static_profile()
    n = round(size / d) + 1
    r = np.arange(n) * d
    F, V = profile(r), np.zeros(n)
    F[0], F[-1] = np.pi, 0.0
    mid = 0.5 * (r[1:] + r[:-1])
    series = []

    def read(t):
        b = -np.diff((F - 0.5 * np.sin(2 * F)) / np.pi)  # charge of each cell, a telescoping sum
        pos, f, v = np.maximum(b, 0), 0.5 * (F[1:] + F[:-1]), 0.5 * (V[1:] + V[:-1])
        e = 0.5 * mid**2 * (v * v + (np.diff(F) / d) ** 2) + np.sin(f) ** 2
        e += mid**2 * M_PI**2 * (1 - np.cos(f))
        return {
            "t": round(t, 6),
            "charge": float(b.sum()),
            "charge_in_two_cells": float(b[:2].sum()),
            "radius_B": float(math.sqrt((pos * mid**2).sum() / pos.sum()) / radius),
            "radius_E": float(math.sqrt((e * mid**2).sum() / e.sum()) / radius),
            "H": float(4 * np.pi * d * e.sum()),
        }

    dt = 0.2 * d
    series.append(read(0.0))
    if fields is not None:
        fields.append((0.0, r, F))
    t = 0.0
    while t < end - 1e-9:
        every = 0.01 if t < 0.5 - 1e-9 else 0.1
        F, V = radial_steps(F, V, r, d, dt, round(every / dt))
        t = round(t + every, 6)
        series.append(read(t))
        if fields is not None:
            fields.append((t, r, F))
    return series


def summary_radial(series, d):
    i = next(k for k, s in enumerate(series) if s["radius_B"] < 0.70)
    a, b = series[i - 1], series[i]
    cross = a["t"] + (a["radius_B"] - 0.70) / (a["radius_B"] - b["radius_B"]) * (b["t"] - a["t"])
    before = [s for s in series if s["t"] < 0.245]  # the core reaches the grid at t = 0.25
    return {
        "spacing": d,
        "charge_min": min(s["charge"] for s in series),
        "radius_B_below_0.70_at": cross,
        "radius_B_at_0.24": next(s["radius_B"] for s in series if s["t"] == 0.24),
        "first_t_whole_charge_in_two_cells": next(
            (s["t"] for s in series if s["charge_in_two_cells"] > 0.99), None
        ),
        "radius_E_start": series[0]["radius_E"],
        "radius_E_min": min(s["radius_E"] for s in series),
        "H_max_rel_change_to_0.24": max(abs(s["H"] / series[0]["H"] - 1) for s in before),
    }


def radial_on_3d(d=0.00125, end=0.5):
    """The radial field of C0 on the grids of R1 and R2, read like a 3D run."""
    fields, out = [], {}
    evolve_radial(d, end, fields)
    points = [np.array(q) / np.linalg.norm(q) for q in POINTS]
    for name, N in (("r1", 64), ("r2", 96)):
        h = 4.0 / N
        c = -2.0 + (np.arange(N) + 0.5) * h
        X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
        R = np.sqrt(X * X + Y * Y + Z * Z)
        s = np.clip((R - 1.6) / 0.32, 0, 1)
        taper = 1 - 10 * s**3 + 15 * s**4 - 6 * s**5
        rows = []
        for t, r, F in fields[::5]:
            f = np.interp(R, r, F) * taper
            P = np.array([np.cos(f)] + [np.sin(f) * q / R for q in (X, Y, Z)])
            G = [
                (
                    8 * (np.roll(P, -1, ax) - np.roll(P, 1, ax))
                    - (np.roll(P, -2, ax) - np.roll(P, 2, ax))
                )
                / (12 * h)
                for ax in (1, 2, 3)
            ]
            det = np.linalg.det(np.moveaxis(np.array([P, *G]), (0, 1), (-2, -1)))
            rows.append(
                {
                    "t": t,
                    "B_sum": float(-det.sum() * h**3 / TWO_PI2),
                    "degree": [int(degree(P, q, TETRA, ORIENT)) for q in points],
                }
            )
        b0 = rows[0]["B_sum"]
        out[name] = {
            "N": N,
            "first_t_B_below_0.85": next((q["t"] for q in rows if q["B_sum"] < 0.85 * b0), None),
            "first_t_degree_0": next((q["t"] for q in rows if q["degree"] == [0, 0, 0]), None),
            "series": rows,
        }
    return out


# ---- three dimensions --------------------------------------------------------------------------

D1 = (45 / 60, -9 / 60, 1 / 60)
L0, L1 = -490 / 180, (270 / 180, -27 / 180, 2 / 180)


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


@nb.njit(inline="always")
def tangent(a, p):
    q = dot4(a, p)
    return (a[0] - q * p[0], a[1] - q * p[1], a[2] - q * p[2], a[3] - q * p[3])


@nb.njit(inline="always")
def grad(f, a, i, j, k, nn, h):
    """Sixth-order gradient of component a; nn[i] lists i+1, i+2, i+3, i-1, i-2, i-3."""
    x = y = z = 0.0
    for m in range(3):
        x += D1[m] * (f[a, nn[i, m], j, k] - f[a, nn[i, m + 3], j, k])
        y += D1[m] * (f[a, i, nn[j, m], k] - f[a, i, nn[j, m + 3], k])
        z += D1[m] * (f[a, i, j, nn[k, m]] - f[a, i, j, nn[k, m + 3]])
    return x / h, y / h, z / h


@nb.njit(inline="always")
def lapl(f, a, i, j, k, nn, h):
    s = 3 * L0 * f[a, i, j, k]
    for m in range(6):
        s += L1[m % 3] * (f[a, nn[i, m], j, k] + f[a, i, nn[j, m], k] + f[a, i, j, nn[k, m]])
    return s / h**2


@nb.njit(inline="always")
def velocity(q, x, y, z, xx, yy, zz, xy, xz, yz, kap):
    """v with M v = q, M = (1 + kap tr G) - kap sum X_i X_i^T, for q and X_i tangent."""
    al = 1 + kap * (xx + yy + zz)
    a, b, c = al - kap * xx, al - kap * yy, al - kap * zz
    d, e, f = -kap * xy, -kap * xz, -kap * yz
    r, s, t = dot4(x, q), dot4(y, q), dot4(z, q)
    det = det3(a, d, e, d, b, f, e, f, c)
    u1 = kap * det3(r, d, e, s, b, f, t, f, c) / det
    u2 = kap * det3(a, r, e, d, s, f, e, t, c) / det
    u3 = kap * det3(a, d, r, d, b, s, e, f, t) / det
    return (
        (q[0] + u1 * x[0] + u2 * y[0] + u3 * z[0]) / al,
        (q[1] + u1 * x[1] + u2 * y[1] + u3 * z[1]) / al,
        (q[2] + u1 * x[2] + u2 * y[2] + u3 * z[2]) / al,
        (q[3] + u1 * x[3] + u2 * y[3] + u3 * z[3]) / al,
    )


@nb.njit(parallel=True)
def rates(P, Q, W, X, gam, nn, h, kap, g, dP, dQ, dX, K, B0, top):
    """Time derivatives of the field P, its momentum Q and X = dW/dt; the charge density B0."""
    N, cw = P.shape[1], g / TWO_PI2
    for i in nb.prange(N):
        fastest = 0.0
        for j in range(N):
            for k in range(N):
                p = (P[0, i, j, k], P[1, i, j, k], P[2, i, j, k], P[3, i, j, k])
                g0, g1 = grad(P, 0, i, j, k, nn, h), grad(P, 1, i, j, k, nn, h)
                g2, g3 = grad(P, 2, i, j, k, nn, h), grad(P, 3, i, j, k, nn, h)
                x = tangent((g0[0], g1[0], g2[0], g3[0]), p)
                y = tangent((g0[1], g1[1], g2[1], g3[1]), p)
                z = tangent((g0[2], g1[2], g2[2], g3[2]), p)
                q = tangent((Q[0, i, j, k], Q[1, i, j, k], Q[2, i, j, k], Q[3, i, j, k]), p)
                xx, yy, zz = dot4(x, x), dot4(y, y), dot4(z, z)
                xy, xz, yz = dot4(x, y), dot4(x, z), dot4(y, z)
                v = velocity(q, x, y, z, xx, yy, zz, xy, xz, yz, kap)
                vv, vx, vy, vz = dot4(v, v), dot4(v, x), dot4(v, y), dot4(v, z)
                fastest = max(fastest, vv)
                e = xx + yy + zz - vv
                cyz, czx, cxy = cross4(p, y, z), cross4(p, z, x), cross4(p, x, y)
                b0 = dot4(x, cyz) / TWO_PI2
                B0[i, j, k] = b0
                damp = gam[i, j, k]
                for a in range(4):
                    dP[a, i, j, k] = v[a]
                    dQ[a, i, j, k] = lapl(P, a, i, j, k, nn, h) - damp * v[a]
                    if kap:
                        K[0, a, i, j, k] = kap * (
                            (e - xx) * x[a] + vx * v[a] - xy * y[a] - xz * z[a]
                        )
                        K[1, a, i, j, k] = kap * (
                            (e - yy) * y[a] + vy * v[a] - xy * x[a] - yz * z[a]
                        )
                        K[2, a, i, j, k] = kap * (
                            (e - zz) * z[a] + vz * v[a] - xz * x[a] - yz * y[a]
                        )
                dQ[0, i, j, k] += M_PI**2
                if g:
                    w0, wx = grad(W, 0, i, j, k, nn, h), grad(W, 1, i, j, k, nn, h)
                    wy, wz = grad(W, 2, i, j, k, nn, h), grad(W, 3, i, j, k, nn, h)
                    ex = -w0[0] - X[1, i, j, k]
                    ey = -w0[1] - X[2, i, j, k]
                    ez = -w0[2] - X[3, i, j, k]
                    mx, my, mz = wz[1] - wy[2], wx[2] - wz[0], wy[0] - wx[1]
                    tx, ty, tz = cross4(p, v, x), cross4(p, v, y), cross4(p, v, z)
                    cur = (
                        b0,
                        -dot4(v, cyz) / TWO_PI2,
                        -dot4(v, czx) / TWO_PI2,
                        -dot4(v, cxy) / TWO_PI2,
                    )
                    for a in range(4):
                        electric = ex * cyz[a] + ey * czx[a] + ez * cxy[a]
                        magnetic = mx * tx[a] + my * ty[a] + mz * tz[a]
                        dQ[a, i, j, k] -= cw * (electric - magnetic)
                        dX[a, i, j, k] = (
                            lapl(W, a, i, j, k, nn, h)
                            - M_V**2 * W[a, i, j, k]
                            + g * cur[a]
                            - damp * X[a, i, j, k]
                        )
        top[i] = fastest
    for i in nb.prange(N):
        for j in range(N):
            for k in range(N):
                along = 0.0
                for a in range(4):
                    if kap:
                        s = 0.0
                        for m in range(3):
                            s += D1[m] * (
                                K[0, a, nn[i, m], j, k]
                                - K[0, a, nn[i, m + 3], j, k]
                                + K[1, a, i, nn[j, m], k]
                                - K[1, a, i, nn[j, m + 3], k]
                                + K[2, a, i, j, nn[k, m]]
                                - K[2, a, i, j, nn[k, m + 3]]
                            )
                        dQ[a, i, j, k] += s / h
                    along += P[a, i, j, k] * dQ[a, i, j, k] + dP[a, i, j, k] * Q[a, i, j, k]
                for a in range(4):
                    dQ[a, i, j, k] -= along * P[a, i, j, k]


@nb.njit(parallel=True)
def advance(out, y, k, c):
    """out = y + c k, on flat views."""
    for m in nb.prange(y.size):
        out[m] = y[m] + c * k[m]


@nb.njit(parallel=True)
def finish(y, k1, k2, k3, k4, c):
    for m in nb.prange(y.size):
        y[m] += c * (k1[m] + 2 * k2[m] + 2 * k3[m] + k4[m])


@nb.njit(parallel=True)
def project(P, Q):
    N = P.shape[1]
    for i in nb.prange(N):
        for j in range(N):
            for k in range(N):
                n = t = 0.0
                for a in range(4):
                    n += P[a, i, j, k] ** 2
                n = math.sqrt(n)
                for a in range(4):
                    P[a, i, j, k] /= n
                    t += P[a, i, j, k] * Q[a, i, j, k]
                for a in range(4):
                    Q[a, i, j, k] -= t * P[a, i, j, k]


TETRA = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
)
ORIENT = np.array([-1, 1, 1, -1, -1, 1])  # with the sign of B^0


@nb.njit(parallel=True)
def degree(P, q, tetra, orient):
    """Signed number of grid tetrahedra whose image on S^3 contains the point q."""
    N = P.shape[1]
    total = 0
    for i in nb.prange(N):
        A, M = np.empty((4, 4)), np.empty((4, 4))
        for j in range(N):
            for k in range(N):
                for t in range(6):
                    reach = -1.0
                    for m in range(4):
                        c, s = tetra[t, m], 0.0
                        for a in range(4):
                            A[a, m] = P[
                                a, (i + (c & 1)) % N, (j + ((c >> 1) & 1)) % N, (k + (c >> 2)) % N
                            ]
                            s += q[a] * A[a, m]
                        reach = max(reach, s)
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


def evolve(N, L, arm, end, couplings, layer):
    kap, g = couplings
    h = L / N
    profile, mass, radius = static_profile()
    c = -L / 2 + (np.arange(N) + 0.5) * h
    xyz = X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    nn = np.array([[(i + s) % N for s in (1, 2, 3, -1, -2, -3)] for i in range(N)])
    gam = layer * np.clip((R - 0.375 * L) / (0.125 * L), 0, 1) ** 2

    def d1(f, ax):
        s = sum(D1[m] * (np.roll(f, -m - 1, ax) - np.roll(f, m + 1, ax)) for m in range(3))
        return s / h

    def lap(f):
        s = 3 * L0 * f
        for ax in range(3):
            for m in range(3):
                s = s + L1[m] * (np.roll(f, m + 1, ax) + np.roll(f, -m - 1, ax))
        return s / h**2

    def gradients(P):
        out = [d1(P, ax) for ax in (1, 2, 3)]
        return [q - (q * P).sum(0) * P for q in out]

    # LOP: center off the symmetry point, oblique shears, graded squeezes, lopsided velocity
    u, v, w = X - 0.017, Y + 0.026, Z - 0.012
    near = np.exp(-3.2 * (u * u + v * v + w * w))
    a = u + 0.05 * v + 0.04 * w + 0.10 * u * near
    b = v + 0.05 * w - 0.03 * u + 0.10 * w * w * near
    c = w + 0.04 * u + 0.10 * u * v * near
    r = np.sqrt(a * a + b * b + c * c)
    s = np.clip((R - 0.40 * L) / (0.08 * L), 0, 1)
    F = profile(np.minimum(r, 9.0)) * (1 - 10 * s**3 + 15 * s**4 - 6 * s**5)
    P = np.array([np.cos(F)] + [np.sin(F) * q / np.maximum(r, 1e-12) for q in (a, b, c)])
    P /= np.sqrt((P * P).sum(0))
    e = np.exp(-((X - 0.11) ** 2 + (Y + 0.055) ** 2 + (Z - 0.083) ** 2) / 0.076)
    V = np.array([0 * e, 0.35 * e, -0.2 * e * (1 + 1.8 * X), 0.9 * e * Y])
    V -= (V * P).sum(0) * P
    G = gradients(P)

    def times_m(v):
        tr = sum((q * q).sum(0) for q in G)
        return (1 + kap * tr) * v - kap * sum((q * v).sum(0) * q for q in G)

    # take out the part of the kick that would only set the soliton moving
    moves = [times_m(q) for q in G]
    gram = np.array([[(p * m).sum() for m in moves] for p in G])
    V -= sum(c * q for c, q in zip(np.linalg.solve(gram, [(V * m).sum() for m in moves]), G))
    kinetic = 0.5 * (V * times_m(V)).sum() * h**3
    V *= math.sqrt(0.01 * mass / kinetic)

    y = np.zeros((4,) + P.shape)  # Phi, its momentum, w_mu, dw_mu/dt
    y[0], y[1] = P, times_m(V)
    k = [np.zeros_like(y) for _ in range(4)]
    stage, flux = np.zeros_like(y), np.zeros((3,) + P.shape)
    B0, top = np.zeros((N, N, N)), np.zeros(N)

    def f(y, k):
        rates(y[0], y[1], y[2], y[3], gam, nn, h, kap, g, k[0], k[1], k[3], flux, B0, top)
        k[2] = y[3]

    f(y, k[0])
    if g:  # static w_0 of the starting charge density
        th = 2 * np.pi * np.fft.fftfreq(N)
        sym = -(L0 + 2 * sum(L1[m] * np.cos((m + 1) * th) for m in range(3))) / h**2
        full = sym[:, None, None] + sym[None, :, None] + sym[None, None, :] + M_V**2
        y[2, 0] = np.fft.ifftn(g * np.fft.fftn(B0) / full).real
    points = [np.array(q) / np.linalg.norm(q) for q in POINTS]

    def read(t):
        f(y, k[0])
        P, Q, W, X_ = y
        G = gradients(P)
        tr = sum((q * q).sum(0) for q in G)
        kin, mass_e = 0.5 * (Q * k[0][0]).sum(0), M_PI**2 * (1 - P[0])
        e4 = 0.25 * kap * (tr**2 - sum((p * q).sum(0) ** 2 for p in G for q in G))
        H = (kin + mass_e + e4).sum() - 0.5 * sum((P[a] * lap(P[a])).sum() for a in range(4))
        lorenz = None
        if g:
            D = [[d1(W[a], ax) for ax in range(3)] for a in range(4)]
            E = [-D[0][ax] - X_[ax + 1] for ax in range(3)]
            M = [D[3][1] - D[2][2], D[1][2] - D[3][0], D[2][0] - D[1][1]]
            H += 0.5 * (sum((q * q).sum() for q in E + M) + M_V**2 * (W * W).sum())
            inner = R < 0.375 * L
            div = (X_[0] + D[1][0] + D[2][1] + D[3][2])[inner]
            lorenz = float(np.sqrt((div**2).sum() / ((g * B0)[inner] ** 2).sum()))
        pos = np.maximum(B0, 0)
        tot = pos.sum()
        cen = [float((pos * s).sum() / tot) for s in xyz]
        rel = [s - q for s, q in zip(xyz, cen)]
        shape = np.array([[(pos * p * q).sum() / tot for q in rel] for p in rel])
        ev = np.linalg.eigvalsh(shape)
        near = sum(q * q for q in rel) <= (2 * radius) ** 2
        return {
            "t": t,
            "H": float(H * h**3),
            "B_sum": float(B0.sum() * h**3),
            "degree": [int(degree(P, q, TETRA, ORIENT)) for q in points],
            "radius_B": float(np.sqrt(np.trace(shape)) / radius),
            "axis_ratio": float(np.sqrt(ev[2] / ev[0])),
            "core_fraction": float(pos[near].sum() / tot),
            "center": cen,
            "kappa_v2": float(kap * top.max()),
            "lorenz_rel": lorenz,
        }

    steps = round(end / (0.2 * h))
    dt = end / steps
    every = max(1, round((0.3 if g else 0.05) / dt))
    series = [read(0.0)]
    flat, st, ks = y.reshape(-1), stage.reshape(-1), [q.reshape(-1) for q in k]
    fastest = 0.0
    for m in range(1, steps + 1):
        f(y, k[0])
        fastest = max(fastest, kap * top.max())
        for i, step in ((0, 0.5), (1, 0.5), (2, 1.0)):
            advance(st, flat, ks[i], step * dt)
            f(stage, k[i + 1])
        finish(flat, *ks, dt / 6)
        project(y[0], y[1])
        if m % every == 0 or m == steps:
            series.append(read(m * dt))
            if not math.isfinite(series[-1]["H"]):
                break
    return series, fastest


def summary(series, fastest, end):
    late = [s["radius_B"] for s in series if s["t"] >= end / 2 - 1e-9]
    first = series[0]
    return {
        "finite_to": series[-1]["t"],
        "samples": len(series),
        "degrees_seen": sorted({x for s in series for x in s["degree"]}),
        "first_t_degree_not_1": next((s["t"] for s in series if s["degree"] != [1, 1, 1]), None),
        "B_sum_first": first["B_sum"],
        "B_sum_max_rel_change": max(abs(s["B_sum"] / first["B_sum"] - 1) for s in series),
        "radius_B_range": [min(s["radius_B"] for s in series), max(s["radius_B"] for s in series)],
        "radius_B_late_mean": sum(late) / len(late),
        "axis_ratio_first_last": [first["axis_ratio"], series[-1]["axis_ratio"]],
        "core_fraction_min": min(s["core_fraction"] for s in series),
        "H_first_last": [first["H"], series[-1]["H"]],
        "H_max_rel_change": max(abs(s["H"] / first["H"] - 1) for s in series),
        "max_center_offset": max(math.dist(s["center"], (0, 0, 0)) for s in series),
        "max_kappa_v2": fastest,
        "max_lorenz_rel": max((s["lorenz_rel"] or 0.0) for s in series),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", choices=[*CASES_3D, *CASES_RADIAL, ON_3D, "static"])
    ap.add_argument("--merge", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.merge:
        found = {k: v for p in args.merge for k, v in json.loads(p.read_text()).items()}
        want = ["static", *CASES_3D, *CASES_RADIAL, ON_3D]
        missing = [c for c in want if c not in found]
        if missing:
            raise SystemExit(f"missing cases: {missing}")
        out = {"task": "M13.3", "route": "maintainer recompute"}
        out["note"] = "radius_B and radius_E are in units of the static baryon radius"
        out["cases"] = {c: found[c] for c in want}
    elif args.case == "static":
        _, mass, radius = static_profile()
        out = {"static": {"summary": {"mass": mass, "radius_B": radius}}}
    elif args.case in CASES_RADIAL:
        d, end = CASES_RADIAL[args.case]
        series = evolve_radial(d, end)
        out = {args.case: {"summary": summary_radial(series, d), "series": series}}
    elif args.case == ON_3D:
        out = {ON_3D: {"summary": radial_on_3d()}}
    elif args.case:
        N, L, arm, end, couplings, layer = CASES_3D[args.case]
        series, fastest = evolve(N, L, arm, end, couplings, layer)
        setup = {"N": N, "L": L, "start": arm, "T": end, "dt_over_h": 0.2, "absorber": layer}
        setup["kappa_4"], setup["g_omega"] = couplings
        out = {args.case: {"setup": setup, "summary": summary(series, fastest, end)}}
        out[args.case]["series"] = series
    else:
        raise SystemExit("give --case or --merge")
    if args.case:
        print(args.case, json.dumps(out[args.case]["summary"]), flush=True)
    args.out.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
