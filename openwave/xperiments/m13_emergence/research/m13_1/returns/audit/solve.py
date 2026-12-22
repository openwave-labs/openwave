"""Step-one computation of TASK_AUDIT.md.  Run: ./py solve.py   (--main: skip control, write nothing)

Route: Newton's method on a fixed multi-element Chebyshev-Lobatto discretization in r
(elements graded by r = 2 sinh(xi)); decay-matched conditions at the outer edge.
"""
import json, sys
from fractions import Fraction
from math import factorial
import numpy as np

PI = np.pi
f, m_of, M, g = 1.0, {"A": 1.0, "B": 0.0}, np.sqrt(3.0), 15.0
C = g / (2 * PI**2)
# ---- fixed numerical choices -------------------------------------------------------
P = 12                                   # polynomial degree per element
B0, RMAX = 2.0, 36.0                     # breakpoints r = B0 sinh(xi), last one RMAX
MESHES = [10, 20, 40, 80]                # elements in the largest box
BOXES = [(56, 80), (68, 80), (80, 80)]   # elements kept, at the finest density
STEP_TOL, EXTRA, MAXIT = 1e-8, 2, 60     # Newton: stop after step<tol plus EXTRA steps
NQ = 24                                  # Gauss-Legendre points per element
BROKEN_TOL = 1e-6                        # |virial|/E above this = broken

# ---- reference element ---------------------------------------------------------------
xc = -np.cos(PI * np.arange(P + 1) / P)
bw = (-1.0) ** np.arange(P + 1); bw[0] *= .5; bw[-1] *= .5
dx = xc[:, None] - xc[None, :] + np.eye(P + 1)
D1 = (bw[None, :] / bw[:, None]) / dx
np.fill_diagonal(D1, 0.0); np.fill_diagonal(D1, -D1.sum(1))
D2 = D1 @ D1; np.fill_diagonal(D2, 0.0); np.fill_diagonal(D2, -D2.sum(1))

def interp(xq):
    d = np.asarray(xq)[:, None] - xc[None, :]
    hit = np.abs(d) < 1e-15
    A = bw / np.where(hit, 1.0, d)
    A /= A.sum(1)[:, None]
    A[hit.any(1)] = hit[hit.any(1)].astype(float)
    return A

xg, wg = np.polynomial.legendre.leggauss(NQ)
IG = interp(xg)
xt, wt = np.polynomial.legendre.leggauss(80)
xl, wl = np.polynomial.laguerre.laggauss(40)

# ---- power-law tail of set B: r F' = p(F), with p p' + p = sin 2F, p = -2F + ... -------
NS = 9                                   # odd powers F, F^3, ..., F^(2 NS - 1)
def tail_series():
    s2 = [Fraction((-1) ** k * 2 ** (2 * k + 1), factorial(2 * k + 1)) for k in range(NS)]
    p = [Fraction(-2)]
    for n in range(1, NS):               # coefficient of F^(2n+1)
        known = sum(p[i] * p[n - i] * (2 * (n - i) + 1) for i in range(1, n))
        p.append((s2[n] - known) / (p[0] * (2 * n + 1) + p[0] + 1))
    # y(F) = F + ...  with p y' = -2 y : y = a / r^2 exactly along the tail
    y = [Fraction(1)]
    for n in range(1, NS):
        known = sum(p[n - i] * y[i] * (2 * i + 1) for i in range(n))
        y.append(-known / (p[0] * (2 * n + 1) + 2))
    # tail integral of (r F')^2/2 + sin^2 F from r to infinity = r q(F), q + p q' = -(p^2/2 + sin^2 F)
    # sin^2 F = (1 - cos 2F)/2 : coefficient of F^(2n)
    q = [Fraction(0)]
    for n in range(1, NS):
        si = Fraction((-1) ** (n + 1) * 2 ** (2 * n), 2 * factorial(2 * n))
        rhs = -(sum(p[i] * p[n - 1 - i] for i in range(n)) / 2 + si)
        known = sum(p[n - i] * q[i] * (2 * i) for i in range(1, n))
        q.append((rhs - known) / (1 + p[0] * 2 * n))
    return [np.array([float(c) for c in v]) for v in (p, y, q)]
PC, YC, QC = tail_series()               # QC[n] multiplies F^(2n)
odd = lambda c, F: F * np.polyval(c[::-1], F * F)
dodd = lambda c, F: np.polyval((c * (2 * np.arange(len(c)) + 1))[::-1], F * F)

def tail_F(which, R, FR, r):
    """F and F' beyond the edge, from the value at the edge."""
    if which == "A":                     # linear: exp(-r)(1+r)/r^2
        F = FR * np.exp(R - r) * (1 + r) / (1 + R) * (R / r) ** 2
        return F, F * (-1 + 1 / (1 + r) - 2 / r)
    y = odd(YC, FR) * (R / r) ** 2
    F = y.copy()
    for _ in range(8):
        F -= (odd(YC, F) - y) / dodd(YC, F)
    return F, odd(PC, F) / r

def w_edge(which, R, FR):
    """rhs of w'(R) + (M+1/R) w(R) = -(1/R) int_R^inf exp(-M(r-R)) r S dr, S = C F' sin^2 F/r^2"""
    r = R + xl / M
    F, dF = tail_F(which, R, FR, r)
    return -C / (M * R) * np.sum(wl * dF * np.sin(F) ** 2 / r)

class Grid:
    def __init__(s, keep, full):
        xi = np.arcsinh(RMAX / B0) * np.arange(keep + 1) / full
        s.b = B0 * np.sinh(xi); s.K = keep; s.n = keep * P + 1
        s.h = np.diff(s.b) / 2; s.R = s.b[-1]
        s.r = np.empty(s.n)
        for e in range(s.K):
            s.r[e * P:(e + 1) * P + 1] = (s.b[e] + s.b[e + 1]) / 2 + s.h[e] * xc
        s.r[0] = 0.0
        s.idx = np.arange(s.K)[:, None] * P + np.arange(P + 1)
        s.rq = (s.b[:-1, None] + s.b[1:, None]) / 2 + s.h[:, None] * xg
        s.wq = s.h[:, None] * wg
        A1 = np.zeros((s.n, s.n)); A2 = np.zeros_like(A1)
        s.jump = np.zeros_like(A1); s.inner = np.zeros(s.n, bool)
        for e in range(s.K):
            I = s.idx[e]
            for a in range(1, P):
                A1[I[a], I] = D1[a] / s.h[e]; A2[I[a], I] = D2[a] / s.h[e] ** 2
                s.inner[I[a]] = True
            if e: s.jump[I[0], I] += D1[0] / s.h[e]
            if e < s.K - 1: s.jump[I[-1], I] -= D1[-1] / s.h[e]
        s.A1, s.A2 = A1, A2
        s.first = np.zeros(s.n); s.first[s.idx[0]] = D1[0] / s.h[0]
        s.last = np.zeros(s.n); s.last[s.idx[-1]] = D1[-1] / s.h[-1]
        # derivative at every node (interfaces: from the left element); used in linear sources
        s.full1 = np.zeros_like(A1)
        for e in range(s.K):
            for a in range(0 if e == 0 else 1, P + 1):
                s.full1[s.idx[e][a], s.idx[e]] = D1[a] / s.h[e]
    def nod(s, u):   return u[s.idx]
    def der(s, u):   return (u[s.idx] @ D1.T) / s.h[:, None]
    def der2(s, u):  return (u[s.idx] @ D2.T) / s.h[:, None] ** 2
    def q(s, el):    return el @ IG.T                 # element nodal values -> Gauss points
    def integ(s, vq): return float(np.sum(s.wq * vq))
    def radial(s, l, mass, src, edge_log, edge_rhs=0.0):
        """u'' + 2u'/r - (l(l+1)/r^2 + mass^2) u = src; u'(R) = edge_log u(R) + edge_rhs"""
        ri = np.where(s.r > 0, s.r, 1.0)
        A = s.A2 + (2 / ri)[:, None] * s.A1 + s.jump
        A[s.inner, s.inner] -= (l * (l + 1) / ri**2 + mass**2)[s.inner]
        b = np.where(s.inner, src, 0.0)
        if l == 0: A[0] = s.first
        else: A[0] = 0; A[0, 0] = 1
        A[-1] = s.last; A[-1, -1] -= edge_log; b[-1] = edge_rhs
        return np.linalg.solve(A, b)

def solve_w(G, which, F):
    ri = np.where(G.r > 0, G.r, 1.0)
    dF = G.full1 @ F
    return G.radial(0, M, C * dF * np.sin(F) ** 2 / ri**2, -(M + 1 / G.R), w_edge(which, G.R, F[-1]))

def guess(G, which):
    best = None
    for r0 in np.geomspace(0.3, 3.0, 25):
        if which == "A": F = 4 * np.arctan(np.exp(-G.r / r0))
        else: F = 2 * np.arctan2(r0**2, G.r**2)
        w = solve_w(G, which, F)
        E = energies(G, which, F, w)["E"]
        if best is None or E < best[0]: best = (E, r0, F, w)
    return best

def solve(G, which, cF=C):
    m = m_of[which]; n, R = G.n, G.R
    E0, r0, F, w = guess(G, which)
    F[0] = PI
    r = np.where(G.r > 0, G.r, 1.0); ok = G.inner; i = np.arange(n)
    logA = -1 + 1 / (1 + R) - 2 / R
    def residual(F, w):
        dF, dw, S = G.A1 @ F, G.A1 @ w, np.sin(F)
        a = np.where(ok, G.A2 @ F + 2 * dF / r - np.sin(2 * F) / r**2 - m * m * S - cF * dw * S**2 / r**2, G.jump @ F)
        b = np.where(ok, G.A2 @ w + 2 * dw / r - M**2 * w - C * dF * S**2 / r**2, G.jump @ w)
        a[0] = F[0] - PI; b[0] = G.first @ w
        a[-1] = G.last @ F - (F[-1] * logA if which == "A" else odd(PC, F[-1]) / R)
        b[-1] = G.last @ w + (M + 1 / R) * w[-1] - w_edge(which, R, F[-1])
        return np.concatenate([a, b])
    def jac(F, w):
        dF, dw, S, S2 = G.A1 @ F, G.A1 @ w, np.sin(F), np.sin(2 * F)
        base = G.A2 + (2 / r)[:, None] * G.A1 + G.jump
        FF = base.copy(); FF[i, i] -= np.where(ok, 2 * np.cos(2 * F) / r**2 + m * m * np.cos(F) + cF * dw * S2 / r**2, 0)
        FW = -(cF * S**2 / r**2)[:, None] * G.A1
        WW = base.copy(); WW[i, i] -= np.where(ok, M**2, 0)
        WF = -(C * S**2 / r**2)[:, None] * G.A1; WF[i, i] -= np.where(ok, C * dF * S2 / r**2, 0)
        FF[0] = 0; FF[0, 0] = 1; FW[0] = 0; WW[0] = G.first; WF[0] = 0
        FF[-1] = G.last; FW[-1] = 0; WW[-1] = G.last; WW[-1, -1] += M + 1 / R; WF[-1] = 0
        FF[-1, -1] -= logA if which == "A" else dodd(PC, F[-1]) / R
        WF[-1, -1] = -3 * w_edge(which, R, F[-1]) / F[-1]
        return np.block([[FF, FW], [WF, WW]])
    left = None
    for it in range(MAXIT):
        step = np.linalg.solve(jac(F, w), -residual(F, w))
        size = np.abs(step).max()
        lam = min(1.0, 0.5 / size)                       # cap a Newton step at 0.5
        F, w = F + lam * step[:n], w + lam * step[n:]
        if left is None and size < STEP_TOL: left = EXTRA
        elif left is not None: left -= 1
        if left == 0: break
    else:
        return None
    return F, w, dict(r0=r0, iterations=it + 1, last_step=size)

def energies(G, which, F, w):
    m, R, r = m_of[which], G.R, G.rq
    Fq, dF, wq, dw = G.q(G.nod(F)), G.q(G.der(F)), G.q(G.nod(w)), G.q(G.der(w))
    S2 = np.sin(Fq) ** 2
    o = dict(T1=4 * PI * G.integ(.5 * r**2 * dF**2 + S2),
             T2=4 * PI * G.integ(m**2 * r**2 * 2 * np.sin(Fq / 2) ** 2),
             T3=4 * PI * G.integ(.5 * r**2 * dw**2),
             T4=4 * PI * G.integ(.5 * M**2 * r**2 * wq**2),
             T5=4 * PI * G.integ(-C * wq * dF * S2),
             N=-2 / PI * G.integ(dF * S2))
    box = dict(o)
    FR = F[-1]
    o["N"] += (FR - .5 * np.sin(2 * FR)) / PI
    if which == "A":
        rt = R + 15 * (xt + 1); wq_ = 15 * wt
        Ft, dFt = tail_F("A", R, FR, rt)
        o["T1"] += 4 * PI * np.sum(wq_ * (.5 * rt**2 * dFt**2 + np.sin(Ft) ** 2))
        o["T2"] += 4 * PI * np.sum(wq_ * m**2 * rt**2 * 2 * np.sin(Ft / 2) ** 2)
        o["I_a"] = 8 * PI / 3 * (G.integ(r**2 * S2) + np.sum(wq_ * rt**2 * np.sin(Ft) ** 2))
    else:
        o["T1"] += 4 * PI * R * np.polyval(QC[::-1], FR**2)
    o["E"] = o["T1"] + o["T2"] - o["T3"] - o["T4"] + o["T5"]
    o["T1box"], o["Nbox"], o["FR"], o["R"] = box["T1"], box["N"], FR, R
    return o

def level(which, keep, full, cF=C, extras=True):
    G = Grid(keep, full)
    sol = solve(G, which, cF)
    if sol is None: return None
    F, w, info = sol
    o = energies(G, which, F, w)
    o.update(G=G, F=F, w=w, info=info)
    if not extras: return o
    R, r = G.R, G.r
    if which == "A":
        # s = r u : u'' + 2u'/r - (2/r^2 + M^2) u = C F' sin^2 F / r
        ri = np.where(r > 0, r, 1.0)
        z = M * R
        u = G.radial(1, M, C * (G.full1 @ F) * np.sin(F) ** 2 / ri, -M - M / (z * (1 + z)) - 1 / R)
        s = r * u
        sq, ds = G.q(G.nod(s)), G.q(G.der(s))
        o["I_b"] = 8 * PI / 3 * G.integ(ds**2 + (2 / G.rq**2 + M**2) * sq**2)
        o["I_b_src"] = 8 * PI / 3 * G.integ(-C * sq * G.q(G.der(F)) * np.sin(G.q(G.nod(F))) ** 2)
        o["s"] = s
    else:
        # K = (8/3)(T1 - T3) + (16/15) 4 pi int r^2 q h ; q = w'' - w'/r,  -h''-2h'/r+(6/r^2+M^2)h = q
        rn = G.nod(r).copy(); rn[0, 0] = 1.0
        qe = G.der2(w) - G.der(w) / rn; qe[0, 0] = 0.0
        qn = np.zeros(G.n); qn[G.idx] = qe
        z = M * R; pol = 1 + 3 / z + 3 / z**2
        h = G.radial(2, M, -qn, M * (-1 - 1 / z + (-3 / z**2 - 6 / z**3) / pol))
        o["K3"] = 64 * PI / 15 * G.integ(G.rq**2 * G.q(qe) * G.q(G.nod(h)))
        o["K"] = 8 / 3 * (o["T1"] - o["T3"]) + o["K3"]
        # second route, momentum space
        dens = -2 / PI * G.q(G.der(F)) * np.sin(G.q(G.nod(F))) ** 2 * G.wq
        k = (np.arange(60)[:, None] + (xg + 1) / 2).ravel(); wk = np.tile(wg / 2, 60)
        nk = np.array([np.sum(dens * np.sinc(kk * G.rq / PI)) for kk in k])
        pre = .5 * g**2 / (2 * PI**2) * wk * k**2 * nk**2; d = k**2 + M**2
        o["EwF"] = float(np.sum(pre / d))
        o["KF"] = 8 / 3 * o["T1"] + float(np.sum(pre * (32 / 15 * k**4 / d**3 - 8 / 3 * k**2 / d**2)))
    return o

def sample(G, u, r):
    e = np.clip(np.searchsorted(G.b, r, side="right") - 1, 0, G.K - 1)
    x = (r - (G.b[e] + G.b[e + 1]) / 2) / G.h[e]
    A = interp(x)
    return [np.einsum("ij,ij->i", A, t[e]) for t in (G.nod(u), G.der(u), G.der2(u))]

def virial(o): return o["T1"] + 3 * o["T2"] - o["T3"] - 3 * o["T4"]

def check_equations():
    import sympy as sp
    x, y, z, r, m, MM, c = sp.symbols("x y z r m M c", positive=True)
    rr = sp.sqrt(x*x + y*y + z*z)
    s = [sp.Matrix([[0, 1], [1, 0]]), sp.Matrix([[0, -sp.I], [sp.I, 0]]), sp.Matrix([[1, 0], [0, -1]])]
    X = (x * s[0] + y * s[1] + z * s[2]) / rr
    phi, dphi = sp.symbols("phi dphi", real=True)
    H = sp.Function("H")(x, y, z)
    U = sp.cos(H) * sp.eye(2) + sp.I * sp.sin(H) * X
    Ud = sp.cos(H) * sp.eye(2) - sp.I * sp.sin(H) * X
    pt = [(x, sp.Rational(2, 3)), (y, sp.Rational(1, 3)), (z, sp.Rational(2, 3))]   # |x| = 1, generic direction
    def at(expr):
        expr = expr.subs([(sp.diff(H, v), dphi * v / rr) for v in (x, y, z)]).subs(H, phi)
        return expr.subs(pt)
    dU = [at(U.diff(v)) for v in (x, y, z)]
    dUd = [at(Ud.diff(v)) for v in (x, y, z)]
    L = [(at(Ud) * d).applyfunc(sp.expand) for d in dU]
    n = -sum(sp.LeviCivita(i, j, k) * (L[i] * L[j] * L[k]).trace() for i in range(3) for j in range(3)
             for k in range(3) if i != j and j != k and i != k) / (24 * sp.pi**2)
    print(" n + F' sin^2F/(2 pi^2) at r=1:", sp.simplify(sp.expand(n) + dphi * sp.sin(phi)**2 / (2 * sp.pi**2)))
    kin = sum((dUd[i] * dU[i]).trace() for i in range(3))
    print(" Tr(dU+ dU) - 2(F'^2 + 2 sin^2F):", sp.simplify(sp.expand(kin) - 2 * dphi**2 - 4 * sp.sin(phi)**2))
    F, w = sp.Function("F")(r), sp.Function("w")(r)
    Lag = r**2 * (F.diff(r)**2 / 2 + sp.sin(F)**2 / r**2 + m**2 * (1 - sp.cos(F)) - w.diff(r)**2 / 2 - MM**2 * w**2 / 2) \
        - c * w * F.diff(r) * sp.sin(F)**2
    el = lambda u: Lag.diff(u) - Lag.diff(u.diff(r)).diff(r)
    eF = F.diff(r, 2) + 2 * F.diff(r) / r - sp.sin(2 * F) / r**2 - m**2 * sp.sin(F) - c * w.diff(r) * sp.sin(F)**2 / r**2
    ew = w.diff(r, 2) + 2 * w.diff(r) / r - MM**2 * w - c * F.diff(r) * sp.sin(F)**2 / r**2
    print(" EL_F + r^2 (printed F eq):", sp.simplify(sp.expand_trig(sp.expand(el(F) + r**2 * eF))))
    print(" EL_w - r^2 (printed w eq):", sp.simplify(sp.expand(el(w) - r**2 * ew)))

fmt = lambda v: "%.15e" % v

def show(which, l, v, keys):
    print("  " + l + "  " + str(v["info"]))
    print("     " + " ".join("%s=%.13g" % (k, v[k]) for k in keys))
    print("     T1box=%.13g Nbox=%.13g F(R)=%.6g virial=%.2e T5-2(T3+T4)=%.2e" % (
        v["T1box"], v["Nbox"], v["FR"], virial(v), v["T5"] - 2 * (v["T3"] + v["T4"])))
    if which == "A": print("     I_b by source=%.13g" % v["I_b_src"])
    else: print("     K Fourier=%.13g  T5/2=%.13g Fourier=%.13g" % (v["KF"], v["T5"] / 2, v["EwF"]))

def main():
    print("symbolic check (all should be 0)"); check_equations()
    res, prof = dict(), dict()
    rj = 20 * (np.arange(4001) / 4000) ** 2
    for which in "AB":
        keys = ["E", "T1", "T2", "T3", "T4", "T5", "N"] + (["I_a", "I_b"] if which == "A" else ["K"])
        lk = ["E", "T1", "N"] + (["I_a", "I_b"] if which == "A" else ["K"])
        ms = [level(which, K, K) for K in MESHES]
        bs = [level(which, a, b) for a, b in BOXES[:-1]] + [ms[-1]]
        lab = ["%d elements of degree %d, box R=%.6g" % (K, P, o["R"]) for K, o in zip(MESHES, ms)]
        labb = ["box R=%.6g, %d elements of degree %d" % (o["R"], a, P) for (a, b), o in zip(BOXES, bs)]
        o = ms[-1]
        res[which] = dict((k, fmt(o[k])) for k in keys)
        rows = lambda ls, vs: [dict([("label", l)] + [(k, fmt(v[k])) for k in lk]) for l, v in zip(ls, vs)]
        res[which]["meshes"] = rows(lab, ms)
        res[which]["boxes"] = rows(labb, bs)
        print("SET", which)
        for l, v in zip(lab + labb, ms + bs): show(which, l, v, keys)
        G = o["G"]
        F, dF, d2F = sample(G, o["F"], rj); w, dw, d2w = sample(G, o["w"], rj)
        dw[0] = 0.0
        prof[which] = dict(F=F, dF=dF, w=w, dw=dw)
        q = rj[1:]; S = np.sin(F[1:]); m = m_of[which]
        r1 = d2F[1:] + 2 * dF[1:] / q - np.sin(2 * F[1:]) / q**2 - m * m * S - C * dw[1:] * S**2 / q**2
        r2 = d2w[1:] + 2 * dw[1:] / q - M**2 * w[1:] - C * dF[1:] * S**2 / q**2
        far = q > .01
        print("  F'(0)=%.12g w(0)=%.12g F monotone: %s" % (dF[0], w[0], bool(np.all(np.diff(F) < 0))))
        print("  residual at saved points  r>0.01: F %.1e w %.1e ; r^2 * residual, all: F %.1e w %.1e" % (
            abs(r1[far]).max(), abs(r2[far]).max(), abs(q**2 * r1).max(), abs(q**2 * r2).max()))
        if which == "A":
            s, ds, d2s = sample(G, o["s"], rj); s[0] = ds[0] = 0.0
            prof[which].update(s=s, ds=ds)
            print("  s residual: %.1e" % abs((-d2s[1:] + (2 / q**2 + M**2) * s[1:] + C * dF[1:] * S**2)[far]).max())
        else:
            print("  tail amplitude a = lim r^2 F = %.10g" % (odd(YC, o["FR"]) * o["R"]**2))
        ref = virial(o) / o["E"] if which == "A" else ref
    if "--main" in sys.argv: return
    o = level("A", MESHES[-1], MESHES[-1], cF=.9 * C, extras=False)
    keys = ["E", "T1", "T2", "T3", "T4", "T5", "N"]
    if o is None:
        res["control"] = dict((k, "nan") for k in keys); res["control"]["verdict"] = "did not converge"
    else:
        v = virial(o); rel = v / o["E"]
        res["control"] = dict((k, fmt(o[k])) for k in keys)
        res["control"]["verdict"] = ("broken" if abs(rel) > BROKEN_TOL else "not detected") + \
            ": (T1+3*T2-T3-3*T4)/E = %.6e, threshold %.0e, unbroken solver %.1e" % (rel, BROKEN_TOL, ref)
        print("CONTROL", res["control"], o["info"])
        print("  virial %.13g  predicted -0.1(T3+3T4) = %.13g  T5-2(T3+T4)=%.2e" % (
            v, -.1 * (o["T3"] + 3 * o["T4"]), o["T5"] - 2 * (o["T3"] + o["T4"])))
    with open("results.json", "w") as fh: json.dump(res, fh, indent=1)
    with open("profiles.json", "w") as fh:
        json.dump(dict((a, dict((k, [fmt(t) for t in v]) for k, v in p.items())) for a, p in prof.items()), fh)

if __name__ == "__main__": main()
