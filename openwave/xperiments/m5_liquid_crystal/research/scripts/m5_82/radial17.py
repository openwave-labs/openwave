"""One charge at rest and one straight half-turn line of Eq. (17), solved as radial equations.

Charge:  Q = s(r) (r r^T - 1/3),  A_i = (1 - K(r)) (r d_i r^T - d_i r r^T),  r the unit vector.
Line:    two of the three lengths change places when one goes round it once.
Units c4 = C = 1. `ball` and `line` return the energy (the tension) with its parts, and the profile.
"""

import numpy as np
from scipy.integrate import solve_bvp


def ball(k, R=60.0, N=1500):
    def f(r, y):
        s, sp, K, Kp = y
        return np.vstack(
            [
                sp,
                -2 * sp / r + 6 * s * K * K / r**2 + (s**3 - s**2) / (3 * k),
                Kp,
                -K * (1 - K * K) / r**2 + k * s * s * K,
            ]
        )

    e = 1e-3
    ms = 1 / np.sqrt(3 * k)
    mw = np.sqrt(k)

    def bc(a, b):  # regular at 0 (s ~ r^2, 1-K ~ r^2); decaying at R
        return np.array(
            [
                a[1] - 2 * a[0] / e,
                a[3] - 2 * (a[2] - 1) / e,
                b[1] + (ms + 1 / R) * (b[0] - 1),
                b[3] + mw * b[2],
            ]
        )

    r = np.concatenate(
        [
            np.geomspace(e, 1, N // 3),
            np.linspace(1, 12, N // 2)[1:],
            np.geomspace(12, R, N // 4)[1:],
        ]
    )
    s = r**2 / (r**2 + 2.0)
    K = 1 / (1 + k * r**2) * np.exp(-mw * np.maximum(r - 2, 0) * 0.5)
    y = np.vstack([s, np.gradient(s, r), K, np.gradient(K, r)])
    q = solve_bvp(f, bc, r, y, tol=1e-7, max_nodes=60000)
    assert q.success, q.message
    r = np.concatenate([np.geomspace(e, 1, 20000), np.linspace(1, R, 80001)[1:]])
    s, sp, K, Kp = q.sol(r)
    g = np.trapezoid
    e1 = 4 * np.pi * g(2 * (1 - K * K) ** 2 / r**2 + 4 * Kp**2, r) + 8 * np.pi / R
    e2 = 4 * np.pi * k * g(2 / 3 * r * r * sp**2 + 4 * s * s * K * K, r)
    e3 = 4 * np.pi * g(r * r * (s**4 / 9 - 4 * s**3 / 27 + 1 / 27), r)
    return (
        dict(
            E=e1 + e2 + e3,
            parts=[e1, e2, e3],
            virial=(-e1 + e2 + 3 * e3) / (e1 + e2 + e3),
            r_melt=float(np.interp(0.5, s, r)),
            r_K=float(np.interp(-0.5, -K, r)),
        ),
        q,
    )


def line(k, R=40.0, N=1200):
    def U_(q):
        t2 = (q**2).sum(0)
        return t2 * q - 2 * q**2  # dU/dq_i, before the trace is taken off

    def f(r, y):  # y = q1,q2 and slopes, h, h'/r
        q = np.vstack([y[0], y[1], -y[0] - y[1]])
        d = q[0] - q[1]
        g = U_(q)
        g = g - g.mean(0)
        w = (1 - y[4]) ** 2 * d / (2 * r**2)
        return np.vstack(
            [
                y[2],
                y[3],
                -y[2] / r + w + g[0] / (2 * k),
                -y[3] / r - w + g[1] / (2 * k),
                y[5] * r,
                -k * (1 - y[4]) * d * d / r,
            ]
        )

    e = 1e-3

    def bc(a, b):
        return np.array(
            [
                a[0] - a[1] - e * (a[2] - a[3]) * 1.0,
                a[2] + a[3],
                a[4] - a[5] * e * e / 2,
                b[0] - 2 / 3,
                b[1] + 1 / 3,
                b[4] - 1,
            ]
        )

    r = np.concatenate([np.geomspace(e, 1, N // 3), np.linspace(1, R, N)[1:]])
    t = np.tanh(r / np.sqrt(k))
    q1 = 1 / 6 + 0.5 * t
    q2 = 1 / 6 - 0.5 * t
    h = 1 - 1 / (1 + 0.5 * k * r * r)
    y = np.vstack([q1, q2, np.gradient(q1, r), np.gradient(q2, r), h, np.gradient(h, r) / r])
    q = solve_bvp(f, bc, r, y, tol=1e-6, max_nodes=60000)
    assert q.success, q.message
    r = np.concatenate([np.geomspace(e, 1, 20000), np.linspace(1, R, 60001)[1:]])
    y = q.sol(r)
    Q = np.vstack([y[0], y[1], -y[0] - y[1]])
    g = np.trapezoid
    U = 0.25 * ((Q**2).sum(0)) ** 2 - 2 / 3 * (Q**3).sum(0) + 1 / 27
    a = 2 * np.pi * g(0.5 * r * y[5] ** 2, r)
    b = (
        2
        * np.pi
        * k
        * g(
            r
            * (
                y[2] ** 2
                + y[3] ** 2
                + (y[2] + y[3]) ** 2
                + (1 - y[4]) ** 2 * (Q[0] - Q[1]) ** 2 / (2 * r * r)
            ),
            r,
        )
    )
    c = 2 * np.pi * g(r * U, r)
    return (
        dict(
            T=a + b + c,
            parts=[a, b, c],
            virial=(-a + c) / (a + b + c),
            centre=[float(Q[0][0]), float(Q[2][0])],
        ),
        q,
    )
