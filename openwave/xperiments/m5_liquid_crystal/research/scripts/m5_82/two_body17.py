"""Two charges on one line, let go at rest: classical electrodynamics with nothing adjusted.

K = 16 pi c4, M = E/c^2. A source with the speed w towards the field point at the retarded time
gives the force q K (1 + w) / ((1 - w) R^2) on the line of motion; radiation reaction to first
order. In rapidity y over proper time: M y' = F + (2K/3) y''  ->  M y = int F dtau + (2K/3M) F.
"""

import numpy as np

K = 16 * np.pi


def two(D0, q, ts, M=31.97, rr=True, ret=True, g=None, dt=0.01):
    """returns distance and speed of each at the times ts; g(D): extra factor on Coulomb's force (short range), if any"""
    te = 2 * K / (3 * M) if rr else 0.0
    n = int(round(max(ts) / dt)) + 1
    x = np.zeros(n)
    w = np.zeros(n)
    P = 0.0
    x[0] = D0 / 2

    def F(i, xi):  # force on the charge at +x_i at time i dt, from the partner at -x(t_ret)
        if not ret:
            return q * K / (2 * xi) ** 2 * (g(2 * xi) if g else 1.0)
        t = i * dt
        f = (
            lambda s: t - s - (xi + np.interp(s, np.arange(i + 1) * dt, x[: i + 1]))
        )  # >0: too early
        if f(0.0) <= 0:
            R = xi + D0 / 2
            b = 0.0
        else:
            a, c = 0.0, t
            for _ in range(40):
                m = 0.5 * (a + c)
                if f(m) > 0:
                    a = m
                else:
                    c = m
            s = 0.5 * (a + c)
            R = t - s
            b = -np.interp(
                s, np.arange(i + 1) * dt, w[: i + 1]
            )  # partner at -x moves with -w: towards +x if w<0
        return q * K * (1 + b) / ((1 - b) * R * R) * (g(R) if g else 1.0)

    f = F(0, x[0])
    w[0] = np.tanh(te * f / M)
    for i in range(1, n):
        x[i] = x[i - 1] + w[i - 1] * dt
        f1 = F(i, x[i]) if i % 5 == 0 or i < 20 else f
        P += f * np.sqrt(1 - w[i - 1] ** 2) * dt
        f = f1
        w[i] = np.tanh((P + te * f) / M)
        x[i] = x[i - 1] + 0.5 * (w[i] + w[i - 1]) * dt
    t = np.arange(n) * dt
    return np.interp(ts, t, 2 * x), np.interp(ts, t, w)


# |E_12| d / 16 pi c4 of resting pairs at kappa = 0.35, box 26 a: distances and strengths
REST = {
    1: ([8.429, 10.326, 12.239, 16.140, 20.090], [0.9783, 0.9954, 0.9989, 1.0001, 1.0003]),
    -1: ([6.547, 9.495, 11.714, 15.855, 19.909], [1.3278, 1.0775, 1.0229, 1.0032, 1.0013]),
}


def static(q):
    """force over K/D^2 from the energies of resting pairs: E = q K s(D)/D, so the force is q K (s/D^2 - s'/D)"""
    D, e = np.array(REST[q][0]), np.array(REST[q][1]) - 1
    if q < 0:
        s = lambda x: 1 + np.exp(np.interp(x, D, np.log(e)))
    else:
        k = np.log(e[0] / e[1]) / (D[1] - D[0])
        s = lambda x: 1 + e[0] * np.exp(-k * (np.asarray(x) - D[0]))
    return lambda x: float(s(x) - x * (s(x + 0.05) - s(x - 0.05)) / 0.1)
