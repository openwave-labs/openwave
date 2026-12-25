"""M13.4 maintainer check of the author's answer on the hyperbolicity bound (reply on pull request #841, 2026-12-24).

Written by an AI agent for the maintainers. The author's argument says that eta <= 1 is necessary as well as sufficient
for real characteristic roots of the principal symbol of section 2 of the M13.4 plan,

    Q(c; a, n) = (c^2 - 1) D + k4 |a ^ (v + c X n)|^2,   D = |a|^2 + k4 sum_alpha |a ^ X e_alpha|^2,

with eta = min_b (|b|^2 + k4 |v + X b|^2). This script tests, on random states with a fixed seed:
  (a) eta = k4 v^T (I + k4 G)^-1 v with G = X X^T;
  (b) det(I + k4 S) = det(I + k4 G) (1 - eta) with S = G - v v^T;
  (c) eta > 1 exactly when I + k4 S has a negative eigenvalue, and then exactly one eigenvalue of S lies below -1/k4;
  (d) below the bound, no complex root in 400 random directions per state;
  (e) above the bound, a complex root along the direction the argument names: the spatial part X^T e_3 of the
      four-vector built on the eigenvector e_3 of S with the largest eigenvalue.
It reads no file and writes none. Run: python3 m13_4_maintainer_bound_check.py
"""
import numpy as np

K4 = 0.0189270
rng = np.random.default_rng(841843)


def eta_min(X, v):
    b = np.linalg.solve(np.eye(3) + K4*X.T@X, -K4*X.T@v)
    return b@b + K4*np.sum((v + X@b)**2)


def max_imag(X, v, n):
    n = n/np.linalg.norm(n)
    e1 = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    xn, x1, x2 = X@n, X@e1, X@e2
    G = np.eye(3) + K4*((x1@x1 + x2@x2)*np.eye(3) - np.outer(x1, x1) - np.outer(x2, x2))
    A = G + K4*((xn@xn)*np.eye(3) - np.outer(xn, xn))
    B = K4*(2*(v@xn)*np.eye(3) - np.outer(v, xn) - np.outer(xn, v))
    C = -G + K4*((v@v)*np.eye(3) - np.outer(v, v))
    comp = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.linalg.solve(A, C), -np.linalg.solve(A, B)]])
    return np.abs(np.linalg.eigvals(comp).imag).max()


def state(target=None):
    X = rng.standard_normal((3, 3))*rng.choice([0.3, 1.0, 3.0, 10.0])/np.sqrt(K4)
    v = rng.standard_normal(3)
    if target is None:
        return X, v*rng.choice([0.5, 2.0, 8.0, 30.0])/np.sqrt(K4)*rng.random()
    lo, hi = 0.0, 1.0
    while eta_min(X, hi*v) < target:
        hi *= 2
    for _ in range(80):
        mid = 0.5*(lo + hi)
        lo, hi = (mid, hi) if eta_min(X, mid*v) < target else (lo, mid)
    return X, hi*v


ea = eb = 0.0
nc = above = one = 0
N = 4000
for _ in range(N):
    X, v = state()
    G = X@X.T
    e = eta_min(X, v)
    ea = max(ea, abs(e - K4*v@np.linalg.solve(np.eye(3) + K4*G, v))/max(1.0, abs(e)))
    S = G - np.outer(v, v)
    lhs, rhs = np.linalg.det(np.eye(3) + K4*S), np.linalg.det(np.eye(3) + K4*G)*(1 - e)
    eb = max(eb, abs(lhs - rhs)/max(abs(lhs), abs(rhs), 1e-300))
    ev = np.linalg.eigvalsh(S)
    nc += (e > 1) != (1 + K4*ev[0] < 0)
    if e > 1:
        above += 1
        one += int(np.sum(ev < -1/K4) == 1)
print(f"(a) two forms of eta, largest relative difference over {N} states: {ea:.1e}")
print(f"(b) determinant identity, largest relative difference: {eb:.1e}")
print(f"(c) 'eta > 1' against 'I + k4 S has a negative eigenvalue': {nc} disagreements of {N}; "
      f"of {above} states above the bound, {one} have exactly one eigenvalue of S below -1/k4")
for target in (0.90, 0.999):
    bad = 0
    for _ in range(200):
        X, v = state(target)
        dirs = rng.standard_normal((400, 3))
        bad += max(max_imag(X, v, n) for n in dirs) > 1e-7
    print(f"(d) eta = {target}: {bad} of 200 states with a complex root in 400 random directions")
for target in (1.001, 1.01, 1.10, 2.0):
    hit = 0
    for _ in range(200):
        X, v = state(target)
        w, E = np.linalg.eigh(X@X.T - np.outer(v, v))
        hit += max_imag(X, v, X.T@E[:, 2]) > 1e-7
    print(f"(e) eta = {target}: {hit} of 200 states with a complex root along X^T e_3")
