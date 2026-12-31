"""Light on Eq. (17), in the vacuum.

One pulse whose field stands at an angle between the two transverse directions runs along x.
Then two pulses that cross at right angles, with E.B not zero, against the sum of each alone.
"""

import numpy as np

from eq17 import Box, lib, qm


def put(b, k, pol, f0, w, x0):
    """adds a plane pulse that runs along axis k: A_l = pol_l F(x_k - x0 - t) about the vacuum axis n = z; E_l stands for dA_l/dt"""
    from scipy.special import erf

    F = lambda y: f0 * w * np.sqrt(np.pi) / 2 * erf(y / w)
    f = lambda y: f0 * np.exp(-((y / w) ** 2))
    y = b.X[..., k] - x0
    n = np.array([0, 0, 1.0])
    for l in range(3):
        if pol[l]:
            c = b.h * pol[l] * F(y)
            q = np.zeros(b.sh + (4,))
            q[..., 0] = np.cos(c / 2)
            q[..., 1:] = np.sin(c / 2)[..., None] * n
            b.u[..., l, :] = qm(q, b.u[..., l, :])
            b.E[..., l, :] -= (pol[l] * f(y))[..., None] * n


def vacuum(h, L):
    b = Box(h, L)
    b.Q[:] = np.array([-1 / 3, -1 / 3, 2 / 3, 0, 0, 0])
    b.u[:] = 0
    b.u[..., 0] = 1
    return b


def fields(b):
    F = np.zeros(b.sh + (3, 3))
    lib().clover(b.u, F)
    return b.E[..., 2].copy(), F[..., 2].copy()


def run(h=0.5, T=8.0, deg=60.0):
    a = np.radians(deg)
    b = vacuum(h, (17, 10, 10))
    put(b, 0, (0, np.cos(a), np.sin(a)), 0.2, 2.5, -6.0)
    m = (np.abs(b.g[1]) < 1.6)[None, :, None] & (np.abs(b.g[2]) < 1.6)[None, None, :]
    x = []
    d = []
    for i in range(5):
        E, B = fields(b)
        e = ((E**2).sum(-1) + (B**2).sum(-1)) * m
        p = e.sum((1, 2))
        p[:4] = 0
        p[-4:] = 0
        x.append(float((p * b.g[0]).sum() / p.sum()))
        d.append(float(np.degrees(np.arctan2((E[..., 2] * e).sum(), (E[..., 1] * e).sum())) % 180))
        if i < 4:
            b.go(T / 4, dt=0.25 * h)
    v = float(np.polyfit(np.arange(5) * T / 4, x, 1)[0])
    r = []
    for which in ((1, 0), (0, 1), (1, 1)):  # each alone, then both
        b = vacuum(h, (12, 12, 12))
        if which[0]:
            put(b, 0, (0, 1.0, 0), 0.2, 2.0, -4.0)
        if which[1]:
            put(b, 1, (np.sin(0.5), 0, np.cos(0.5)), 0.2, 2.0, -4.0)
        b.go(5.5, dt=0.25 * h)
        r.append(fields(b))
    c = (np.abs(b.X) < 5).all(-1)
    D = max(np.abs(r[2][i] - r[0][i] - r[1][i])[c].max() for i in (0, 1))
    M = max(np.abs(r[2][i])[c].max() for i in (0, 1))
    EB = float((np.abs((r[2][0] * r[2][1]).sum(-1))[c].max()) / M**2)
    o = dict(h=h, speed=v, polarization=d, crossing=float(D / M), EB=EB)
    print(
        "pulse at %g degrees: speed %.4f c, its field stays at %.2f to %.2f degrees; two that cross (E.B up to %.2f of the largest field squared): both together against the sum of each alone, largest difference %.1e of the field"
        % (deg, v, min(d), max(d), EB, o["crossing"]),
        flush=True,
    )
    return o
