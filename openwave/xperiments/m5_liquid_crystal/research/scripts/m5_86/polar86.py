"""The polar control: a vector field f, whose sign counts, with a connection of its own.

    E = sum 2 c4 |F_ij|^2 + 2 kappa |D f|^2 + (f^2 - 1)^2 / 6,    c4 = 1, kappa = 0.35

For Q = f f^T - 1/3 with |f| = 1 the first two terms are those of the action of M5.82; the factor of
the third gives the length of f the mass that the length of Q has there. Periodic box, friction, a
smooth random vector at the start, and the reader of quench86.py.
"""

import numpy as np
from quench86 import FRICTION, carry, faces, lengths
from scipy.ndimage import gaussian_filter

K, LA = 0.7, 1 / 6


def qm(a, b):
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdims=True)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate([w, v], -1)


def back(a):
    return a * np.array([1.0, -1, -1, -1])


def forces(f, u, h):
    """the three energies, minus their slope in f, and minus their slope under small turns of the links"""
    a = (f * f).sum(-1, keepdims=True) - 1
    G = -4 * LA * a * f * h**3
    E = [0.0, 0.0, LA * float((a**2).sum()) * h**3]
    T = np.zeros(f.shape[:3] + (3, 3))
    for d in range(3):
        w = carry(u[..., d, :], np.roll(f, -1, d))
        r = f - w
        E[1] += K * h * float((r * r).sum())
        G += 2 * K * h * (np.roll(carry(back(u[..., d, :]), r), 1, d) - r)
        T[..., d, :] = 2 * K * h * np.cross(w, f)
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            x, y = u[..., i, :], u[..., j, :]
            p = qm(x, qm(np.roll(y, -1, i), qm(back(np.roll(x, -1, j)), back(y))))
            if i < j:
                E[0] += 8 / h * float((1 - p[..., 0] ** 2).sum())
            T[..., i, :] -= 8 / h * p[..., :1] * p[..., 1:]
            z = np.roll(y, 1, j)
            p = qm(x, qm(back(np.roll(z, -1, i)), qm(back(np.roll(x, 1, j)), z)))
            T[..., i, :] -= 8 / h * p[..., :1] * p[..., 1:]
    return E, G, T


def small(a):
    """the unit quaternion of the small turn a"""
    q = np.concatenate([np.ones(a.shape[:-1] + (1,)), a / 2], -1)
    return q / np.sqrt((q * q).sum(-1, keepdims=True))


def cool(h, L, seed, T, every=4.0, smooth=1.0):
    n = int(round(2 * L / h))
    r = np.random.default_rng(seed)
    s = smooth / h
    f = np.stack([gaussian_filter(r.normal(size=(n,) * 3), s, mode="wrap") for _ in range(3)], -1)
    f /= np.sqrt((f * f).sum(-1).mean())
    u = np.zeros((n,) * 3 + (3, 4))
    u[..., 0] = 1
    v, w = np.zeros_like(f), np.zeros((n,) * 3 + (3, 3))
    m = int(np.ceil(every / (0.3 * h)))
    dt = every / m
    c = np.exp(-FRICTION * dt)
    steps = []
    for i in range(int(round(T / every)) * m + 1):
        E, G, Q = forces(f, u, h)
        if i % m == 0:
            size = np.sqrt((f * f).sum(-1))
            axis = f / np.maximum(size, 1e-9)[..., None]
            _, line = lengths(*faces(axis, u, 0), h) if i * dt >= 8 else (0, 0.0)
            motion = K * h**3 * float((v * v).sum()) + 2 * h * float((w * w).sum())
            steps.append([i * dt, float(sum(E)) + motion, line, float((size < 0.45).mean())])
        v = c * v + dt * G / (2 * K * h**3)
        w = c * w + dt * Q / (4 * h)
        f = f + dt * v
        u = qm(small(dt * w), u)
    return dict(h=h, L=L, seed=seed, steps=steps)
