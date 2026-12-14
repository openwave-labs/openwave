"""M5.71.1, item 4 (m5_71_1_task_details.md, TASK PLANNING section 5): a quartic spectral potential leaves the minor
pair degenerate. The four exact statements 4a (i) to (iv) by a symbolic route and by exact rational instances, the
counter of local minima and its plants (C-8), the enumeration (E9) (C-9), the reduction and the bound (C-7), the
symbolic routes against their instances (C-10).

EQUATIONS FIRST
---------------
(E6) V(lam) = a p2 + b p3 + c p4 + d p2^2,  p_k = sum_i lam_i^k (four eigenvalues),  sum_i lam_i = 0;
     bounded: c/4 + d > 0 and 7c/12 + d > 0  (p4 / p2^2 in [1/4, 7/12] on traceless vectors).
     dV/dlam_i = F(lam_i),  F(t) = 4c t^3 + 3b t^2 + (2a + 4d p2) t.
(E7) H_ij = F'(lam_i) delta_ij + 8 d lam_i lam_j,  F'(t) = 12c t^2 + 6b t + 2a + 4d p2,  on sum_i v_i = 0.
(E8) at a stationary point (w, w, p, r) with three distinct values, u1 = (1, -1, 0, 0), u2 = (1, 1, beta, gamma),
     beta = 2(r - w)/(p - r), gamma = 2(w - p)/(p - r):
     u1^T H u1 = 2 F'(w),  u2^T H u2 = -2 F'(w),  u1^T H u2 = 0.
(E9) y = 3b/(4c),  x + z = -2y,  x z (1 + 2d/c) = 2 y^2 + (2a + 24 d y^2)/(4c)  (the double value y).
     4a (i): dV/dlam_i = F(lam_i) with one cubic F on the general eleven-term basis of degree four;
     4a (ii): the three entries of (E8) for every position of the double value;
     4a (iii): u2^T H u2 + 8c (y - x)(z - x) = 0 with the double value at x;
     4a (iv): along (0, 0, 1, -1), the pair (w, w) the largest values and c < 0, the curvature 2 F'(w) < 0.

EQUATION-TO-CODE MAP
--------------------
    the eleven-term basis, (E6) reduction, the bound (C-7) BASIS11, reduce_to_E6, bound_check
    4a (i): symbolic route, rational instances          route_i, instances_i
    (E6), (E7) exact in rationals                      Family (grad_frac, hess_frac, Fprime_frac), frac_point,
                                                        entries_frac
    4a (ii), (iii): symbolic route, instances           route_ii_iii, instances_ii_iii
    4a (iv): symbolic route, instances                  route_iv, instances_iv
    C-10 (the routes against their instances)           c10_compare
    the counter (BFGS, Newton with (E7), the grouping)  Quartic, SexticPlant, TargetPlant, local_min, classify,
                                                        count_samples, make_plants
    (E9) and the inertia at every candidate (C-9)       enumerate_e9, c9_constructed, c9_inertia
    item 4                                              item4

MODES
-----
    python3 -I m5_71_1_spectral.py --selftest all|routes|counter|enum|cost
    (the item and the controls run only from the driver m5_71_1_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
KDIR = HERE.parent if HERE.name == "scripts_frozen" else HERE.parent / "checkpoints" / "m5_71_1" / "run"


def own_dirs():
    cache = KDIR / "cache"
    (cache / "tmp").mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(cache / "pycache")
    os.environ["TMPDIR"] = str(cache / "tmp")
    tempfile.tempdir = str(cache / "tmp")


own_dirs()

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from fractions import Fraction as Fr  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

# seeds of section 5, drawn once
SEED_1500, SEED_400, SEED_STARTS, SEED_PLANTS, SEED_C9 = 71101, 71102, 71103, 71106, 71105
# seeds the plan does not fix, fixed here before any run
SEED_INST_I, SEED_INST_II, SEED_INST_IV, SEED_C10, SEED_C7, SEED_C9_BUILD = 71121, 71122, 71123, 71124, 71125, 71126
SEED_C8_SPLIT = 71127  # the starts of C-8's failing input (the split of 1e-4)
N_INST = 1000


class CodeFault(Exception):
    pass


L4 = sp.symbols("l1:5")


def psum(k, lams=L4):
    return sum(x**k for x in lams)


# ============================================================================ the basis, the reduction, the bound
# monomials of the power sums p1..p5 by their exponents; the eleven-term basis of degree at most four (no constant)
BASIS11 = [(1, 0, 0, 0), (0, 1, 0, 0), (2, 0, 0, 0), (0, 0, 1, 0), (1, 1, 0, 0), (3, 0, 0, 0), (0, 0, 0, 1),
           (1, 0, 1, 0), (0, 2, 0, 0), (2, 1, 0, 0), (4, 0, 0, 0)]


def mono_expr(e, P):
    out = sp.Integer(1)
    for k, ek in enumerate(e):
        out *= P[k] ** ek
    return out


E6_TERMS = [(0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (0, 2, 0, 0)]


def reduce_to_E6(basis=None, expected=None):
    """C-7: at trace zero every term with a factor p1 vanishes, and the rest is (E6): p2, p3, p4, p2^2 (a basis and
    its expected remainder may be passed; the defaults are the eleven-term basis and (E6))"""
    basis = BASIS11 if basis is None else basis
    expected = E6_TERMS if expected is None else expected
    l1, l2, l3 = L4[:3]
    sub = {L4[3]: -l1 - l2 - l3}
    P = [psum(k).subs(sub) for k in range(1, 6)]
    rem = []
    for e in basis:
        val = sp.expand(mono_expr(e, P))
        if e[0] > 0:
            if val != 0:
                return dict(ok=False, why=f"term {e} does not vanish at trace zero")
        else:
            if val == 0:
                return dict(ok=False, why=f"term {e} vanishes at trace zero")
            rem.append(e)
    ok = sorted(rem) == sorted(expected)
    return dict(ok=bool(ok), remaining=rem)


def bound_check(seed=SEED_C7, n=100000):
    """C-7: p4 / p2^2 on n random traceless vectors inside [1/4, 7/12], both ends attained exactly"""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, 4))
    v -= v.mean(axis=1, keepdims=True)
    r = (v**4).sum(1) / (v**2).sum(1) ** 2
    ends = []
    for vec in ((1, 1, -1, -1), (3, -1, -1, -1)):
        f = [Fr(x) for x in vec]
        ends.append(sum(x**4 for x in f) / sum(x * x for x in f) ** 2)
    ok = bool(r.min() >= 0.25 - 1e-15 and r.max() <= 7 / 12 + 1e-15 and ends == [Fr(1, 4), Fr(7, 12)])
    return dict(ok=ok, min=float(r.min()), max=float(r.max()), ends=[str(x) for x in ends])


# ============================================================================ 4a (i)
def route_i(basis, maxj=4):
    """the symbolic route of 4a (i): V = sum_k c_k m_k(p); dV/dlam_i (sympy, from the expanded polynomial) minus
    F(lam_i), F(t) = sum_{j <= maxj} j (dV/dp_j) t^(j-1); zero for every i when the identity holds"""
    cs = sp.symbols(f"c0:{len(basis)}")
    Ps = sp.symbols("P1:6")
    Vp = sum(c * mono_expr(e, Ps) for c, e in zip(cs, basis))
    sub = {Ps[k]: psum(k + 1) for k in range(5)}
    V = sp.expand(Vp.subs(sub))
    t = sp.symbols("t")
    F = sum(j * sp.diff(Vp, Ps[j - 1]) * t ** (j - 1) for j in range(1, maxj + 1))
    resid = []
    for i in range(4):
        r = sp.expand(sp.diff(V, L4[i]) - F.subs(sub).subs(t, L4[i]))
        resid.append(r)
    deg = sp.Poly(F, t).degree()
    ok = all(r == 0 for r in resid) and deg <= 3
    return dict(ok=bool(ok), degree_F=int(deg), residuals=resid, symbols=cs, F=F)


def _rand_frac(rng, lo=1, hi=9, sign=True):
    n = int(rng.integers(lo, hi + 1))
    d = int(rng.integers(1, 10))
    s = -1 if (sign and rng.random() < 0.5) else 1
    return Fr(s * n, d)


def _poly_val(basis, cs, lam):
    p = [sum(x**k for x in lam) for k in range(1, 6)]
    tot = Fr(0)
    for c, e in zip(cs, basis):
        m = Fr(1)
        for k, ek in enumerate(e):
            m *= p[k] ** ek
        tot += c * m
    return tot, p


def _dV_dp(basis, cs, p, j):
    """dV/dp_j of the instance at the power sums p (exact)"""
    tot = Fr(0)
    for c, e in zip(cs, basis):
        if e[j - 1] == 0:
            continue
        m = Fr(e[j - 1])
        for k, ek in enumerate(e):
            m *= p[k] ** (ek - (1 if k == j - 1 else 0))
        tot += c * m
    return tot


def instances_i(basis, n=N_INST, seed=SEED_INST_I, maxj=4):
    """4a (i) on n rational instances: the exact derivative (a seven-point central difference, exact for degree up to
    six) against the cubic F(lam_i) from the power-sum derivatives"""
    rng = np.random.default_rng(seed)
    h = Fr(1, 7)
    w = [Fr(-1), Fr(9), Fr(-45), Fr(0), Fr(45), Fr(-9), Fr(1)]
    bad = None
    for k in range(n):
        cs = [_rand_frac(rng) for _ in basis]
        lam = [_rand_frac(rng) for _ in range(4)]
        _, p = _poly_val(basis, cs, lam)
        F = [j * _dV_dp(basis, cs, p, j) for j in range(1, maxj + 1)]
        for i in range(4):
            vals = []
            for m in range(-3, 4):
                l2 = list(lam)
                l2[i] = lam[i] + m * h
                vals.append(_poly_val(basis, cs, l2)[0])
            lhs = sum(a * v for a, v in zip(w, vals)) / (60 * h)
            rhs = sum(F[j] * lam[i] ** j for j in range(len(F)))
            if lhs != rhs:
                bad = dict(instance=k, i=i, lhs=str(lhs), rhs=str(rhs), cs=[str(c) for c in cs],
                           lam=[str(x) for x in lam])
                return dict(all_agree=False, counterexample=bad, n=k + 1)
    return dict(all_agree=True, counterexample=None, n=n)


# ============================================================================ (E6), (E7) and toys of the family
class Family:
    """V = a p2 + b p3 + c p4 + d p2^2 + e p5 + f p6 (e = f = 0: (E6)); the selftest's toys set e or f"""

    def __init__(self, e=0, f=0):
        self.e, self.f = e, f

    def sym(self, lams, a, b, c, d):
        e, f = sp.nsimplify(self.e), sp.nsimplify(self.f)
        return a * psum(2, lams) + b * psum(3, lams) + c * psum(4, lams) + d * psum(2, lams) ** 2 \
            + e * psum(5, lams) + f * psum(6, lams)

    def grad_frac(self, lam, a, b, c, d):
        p2 = sum(x * x for x in lam)
        e, f = Fr(self.e), Fr(self.f)
        return [2 * a * x + 3 * b * x**2 + 4 * c * x**3 + 4 * d * p2 * x + 5 * e * x**4 + 6 * f * x**5 for x in lam]

    def hess_frac(self, lam, a, b, c, d):
        """(E7) for (E6), with the toy terms on the diagonal"""
        p2 = sum(x * x for x in lam)
        e, f = Fr(self.e), Fr(self.f)
        H = [[8 * d * lam[i] * lam[j] for j in range(4)] for i in range(4)]
        for i, x in enumerate(lam):
            H[i][i] += 2 * a + 6 * b * x + 12 * c * x * x + 4 * d * p2 + 20 * e * x**3 + 30 * f * x**4
        return H

    def Fprime_frac(self, t, lam, a, b, c, d):
        p2 = sum(x * x for x in lam)
        e, f = Fr(self.e), Fr(self.f)
        return 12 * c * t * t + 6 * b * t + 2 * a + 4 * d * p2 + 20 * e * t**3 + 30 * f * t**4


def frac_point(fam, w, p, c, d):
    """a stationary point (w, w, p, r), r = -2w - p, of the family: (a, b) from grad(w) = grad(p) = grad(r), solved
    exactly by Cramer's rule (gradient linear in a and b)"""
    r = -2 * w - p
    lam = [w, w, p, r]

    def g(a, b, x):
        return fam.grad_frac(lam, a, b, c, d)[lam.index(x)]
    # g = a * G_a(x) + b * G_b(x) + G_0(x)
    def parts(x):
        g0 = g(Fr(0), Fr(0), x)
        return g(Fr(1), Fr(0), x) - g0, g(Fr(0), Fr(1), x) - g0, g0
    A1, B1, C1 = parts(w)
    A2, B2, C2 = parts(p)
    A3, B3, C3 = parts(r)
    # (A1 - A2) a + (B1 - B2) b = C2 - C1 ; (A1 - A3) a + (B1 - B3) b = C3 - C1
    m11, m12, r1 = A1 - A2, B1 - B2, C2 - C1
    m21, m22, r2 = A1 - A3, B1 - B3, C3 - C1
    det = m11 * m22 - m12 * m21
    if det == 0:
        raise CodeFault("frac_point: singular system")
    a = (r1 * m22 - m12 * r2) / det
    b = (m11 * r2 - r1 * m21) / det
    gr = fam.grad_frac(lam, a, b, c, d)
    if not (gr[0] == gr[1] == gr[2] == gr[3]):
        raise CodeFault("frac_point: the constructed point is not stationary")
    return lam, a, b


def quad(H, u, v):
    return sum(u[i] * H[i][j] * v[j] for i in range(4) for j in range(4))


def entries_frac(fam, w, p, c, d):
    lam, a, b = frac_point(fam, w, p, c, d)
    r = lam[3]
    H = fam.hess_frac(lam, a, b, c, d)
    beta = 2 * (r - w) / (p - r)
    gamma = 2 * (w - p) / (p - r)
    u1 = [Fr(1), Fr(-1), Fr(0), Fr(0)]
    u2 = [Fr(1), Fr(1), beta, gamma]
    if sum(u2) != 0 or sum(x * y for x, y in zip(lam, u2)) != 0:
        raise CodeFault("entries_frac: u2 is not on the plane")
    Fw = fam.Fprime_frac(w, lam, a, b, c, d)
    return dict(u1Hu1=quad(H, u1, u1), u2Hu2=quad(H, u2, u2), u1Hu2=quad(H, u1, u2), Fpw=Fw, a=a, b=b, r=r)


# ============================================================================ 4a (ii), (iii): symbolic route
W_, P_, C_, D_ = sp.symbols("w p c d", real=True)


def route_ii_iii(fam):
    """the symbolic route of (ii) and (iii): the family's stationary point (w, w, p, r) in symbols, (a, b) solved by
    sympy, H as the family's Hessian (sympy), the three entries against 2F'(w), -2F'(w), 0, and the printed form"""
    a, b = sp.symbols("a b", real=True)
    r = -2 * W_ - P_
    lam = (W_, W_, P_, r)
    V = fam.sym(L4, a, b, C_, D_)
    sub = dict(zip(L4, lam))
    grads = [sp.diff(V, x).subs(sub) for x in L4]
    sol = sp.solve([sp.expand(grads[0] - grads[2]), sp.expand(grads[0] - grads[3])], [a, b], dict=True)
    if len(sol) != 1:
        raise CodeFault("route_ii_iii: the stationary point is not unique in (a, b)")
    sol = sol[0]
    H = sp.Matrix(4, 4, lambda i, j: sp.diff(V, L4[i], L4[j]).subs(sub).subs(sol))
    beta = 2 * (r - W_) / (P_ - r)
    gamma = 2 * (W_ - P_) / (P_ - r)
    u1 = sp.Matrix([1, -1, 0, 0])
    u2 = sp.Matrix([1, 1, beta, gamma])
    e11 = sp.simplify((u1.T * H * u1)[0])
    e22 = sp.simplify((u2.T * H * u2)[0])
    e12 = sp.simplify((u1.T * H * u2)[0])
    Fpw = sp.simplify(H[0, 0] - 8 * D_ * W_**2)  # the diagonal part at w: F'(w)
    ok11 = sp.simplify(e11 - 2 * Fpw) == 0
    ok22 = sp.simplify(e22 + 2 * Fpw) == 0
    ok12 = sp.simplify(e12) == 0
    # (iii): the double value labeled x = w, the others y = p, z = r
    iii = sp.simplify(e22 + 8 * C_ * (P_ - W_) * (r - W_))
    return dict(ok_ii=bool(ok11 and ok22 and ok12), ok_entries=[bool(ok11), bool(ok22), bool(ok12)],
                ok_iii=bool(iii == 0), e11=e11, e22=e22, e12=e12, Fpw=Fpw, iii=iii, sol=sol)


def _draw_wpcd(rng, position, csign=None):
    """rational (w, p, c, d) with r = -2w - p, the three values distinct, w at the given position (0 below both,
    1 between, 2 above both), c of the given sign (random when None), d bounded"""
    for _ in range(100000):
        w, p = _rand_frac(rng), _rand_frac(rng)
        r = -2 * w - p
        if len({w, p, r}) < 3:
            continue
        pos = (w > p) + (w > r)
        if pos != position:
            continue
        c = _rand_frac(rng)
        if csign is not None and (c > 0) != (csign > 0):
            c = -c
        lo = max(-c / 4, -7 * c / 12)
        d = lo + _rand_frac(rng, sign=False)
        return w, p, c, d
    raise CodeFault("_draw_wpcd: no draw")


def instances_ii_iii(fam, n=N_INST, seed=SEED_INST_II):
    """(ii) and (iii) on n rational instances in exact arithmetic, the positions of the double value in turn"""
    rng = np.random.default_rng(seed)
    rows = []
    bad_ii = bad_iii = None
    mid_cneg = dict(n=0, saddle=0)
    for k in range(n):
        pos = k % 3
        w, p, c, d = _draw_wpcd(rng, pos)
        e = entries_frac(fam, w, p, c, d)
        r = e["r"]
        okii = e["u1Hu1"] == 2 * e["Fpw"] and e["u2Hu2"] == -2 * e["Fpw"] and e["u1Hu2"] == 0
        okiii = e["u2Hu2"] + 8 * c * (p - w) * (r - w) == 0
        if not okii and bad_ii is None:
            bad_ii = dict(instance=k, w=str(w), p=str(p), c=str(c), d=str(d), u1Hu1=str(e["u1Hu1"]),
                          u2Hu2=str(e["u2Hu2"]), u1Hu2=str(e["u1Hu2"]), Fpw=str(e["Fpw"]))
        if not okiii and bad_iii is None:
            bad_iii = dict(instance=k, w=str(w), p=str(p), c=str(c), d=str(d), u2Hu2=str(e["u2Hu2"]))
        if pos == 1 and c < 0:
            mid_cneg["n"] += 1
            mid_cneg["saddle"] += int(e["u1Hu1"] * e["u2Hu2"] < 0)
        rows.append((w, p, c, d, e))
    pos_counts = [sum(1 for w, p, c, d, e in rows if ((w > p) + (w > e["r"])) == k) for k in range(3)]
    return dict(ii=dict(all_agree=bad_ii is None, counterexample=bad_ii, n=n),
                iii=dict(all_agree=bad_iii is None, counterexample=bad_iii, n=n),
                middle_pair_c_negative=mid_cneg, positions=pos_counts)


# ============================================================================ 4a (iv)
def route_iv(fam):
    """the symbolic route of (iv): the pair at the edge in slots 3 and 4, (p, r, w, w), along v = (0, 0, 1, -1);
    with w the largest value and c < 0: w = (e1 + e2)/4, p = w - e1, r = w - e2, c = -k, d = 7k/12 + m, all of
    e1, e2, k, m positive symbols; the curvature must be negative"""
    a, b = sp.symbols("a b", real=True)
    r = -2 * W_ - P_
    lam = (P_, r, W_, W_)
    V = fam.sym(L4, a, b, C_, D_)
    sub = dict(zip(L4, lam))
    grads = [sp.diff(V, x).subs(sub) for x in L4]
    sol = sp.solve([sp.expand(grads[2] - grads[0]), sp.expand(grads[2] - grads[1])], [a, b], dict=True)
    if len(sol) != 1:
        raise CodeFault("route_iv: the stationary point is not unique in (a, b)")
    sol = sol[0]
    H = sp.Matrix(4, 4, lambda i, j: sp.diff(V, L4[i], L4[j]).subs(sub).subs(sol))
    v = sp.Matrix([0, 0, 1, -1])
    curv = sp.factor(sp.simplify((v.T * H * v)[0]))
    e1, e2, k, m = sp.symbols("e1 e2 k m", positive=True)
    w = (e1 + e2) / 4
    s = {W_: w, P_: w - e1, C_: -k, D_: 7 * k / 12 + m}
    cs = sp.factor(sp.simplify(curv.subs(s)))
    check_r = sp.simplify(r.subs(s) - (w - e2))
    neg = cs.is_negative
    return dict(ok=bool(neg is True and check_r == 0), curvature=curv, curvature_signed=cs, is_negative=neg)


def instances_iv(fam, n=N_INST, seed=SEED_INST_IV):
    rng = np.random.default_rng(seed)
    bad = None
    for k in range(n):
        w, p, c, d = _draw_wpcd(rng, 2, csign=-1)
        lam0, a, b = frac_point(fam, w, p, c, d)
        lam = [lam0[2], lam0[3], w, w]
        H = fam.hess_frac(lam, a, b, c, d)
        gr = fam.grad_frac(lam, a, b, c, d)
        if not gr[0] == gr[1] == gr[2] == gr[3]:
            raise CodeFault("instances_iv: not stationary")
        v = [Fr(0), Fr(0), Fr(1), Fr(-1)]
        q = quad(H, v, v)
        if not q < 0:
            bad = dict(instance=k, w=str(w), p=str(p), c=str(c), d=str(d), curvature=str(q))
            return dict(all_agree=False, counterexample=bad, n=k + 1)
    return dict(all_agree=True, counterexample=None, n=n)


# ============================================================================ C-10
def c10_compare(route2, ri, route4, fam, basis, n=N_INST, seed=SEED_C10, flip_c=False):
    """the symbolic expressions of all four routes evaluated at n rational instances against the exact instance
    values: (i) the route's cubic F at the instance's coefficients and eigenvalues against the exact derivative;
    (ii), (iii) the three entries of (E8) and the printed form; (iv) the curvature along (0, 0, 1, -1). flip_c: the
    failing input, the sign of c (in (i): of the first coefficient) flipped in the symbolic route only"""
    rng = np.random.default_rng(seed)
    mism = dict(i=0, ii=0, iii=0, iv=0)
    first = {}
    R = lambda x: sp.Rational(x.numerator, x.denominator)  # noqa: E731
    t = sp.symbols("t")
    Fsym = ri["F"]
    cs = ri["symbols"]
    Ps = sp.symbols("P1:6")
    h = Fr(1, 7)
    wst = [Fr(-1), Fr(9), Fr(-45), Fr(0), Fr(45), Fr(-9), Fr(1)]
    for k in range(n):
        # (i)
        cv = [_rand_frac(rng) for _ in basis]
        lam = [_rand_frac(rng) for _ in range(4)]
        _, p = _poly_val(basis, cv, lam)
        sub = {c: R(v) for c, v in zip(cs, cv)}
        if flip_c:
            sub[cs[0]] = -sub[cs[0]]
        sub.update({Ps[j]: R(p[j]) for j in range(5)})
        Fi = Fsym.subs(sub)
        for i in range(4):
            vals = []
            for m in range(-3, 4):
                l2 = list(lam)
                l2[i] = lam[i] + m * h
                vals.append(_poly_val(basis, cv, l2)[0])
            exact = sum(a * v for a, v in zip(wst, vals)) / (60 * h)
            if Fi.subs(t, R(lam[i])) != R(exact):
                mism["i"] += 1
                first.setdefault("i", dict(instance=k, i=i))
                break
        # (ii), (iii)
        w, pp, c, d = _draw_wpcd(rng, k % 3)
        e = entries_frac(fam, w, pp, c, d)
        cs_ = -c if flip_c else c
        s2 = {W_: R(w), P_: R(pp), C_: R(cs_), D_: R(d)}
        sym = [route2["e11"].subs(s2), route2["e22"].subs(s2), route2["e12"].subs(s2)]
        ex = [e["u1Hu1"], e["u2Hu2"], e["u1Hu2"]]
        if not all(R(x) == y for x, y in zip(ex, sym)):
            mism["ii"] += 1
            first.setdefault("ii", dict(instance=k, symbolic=[str(x) for x in sym], exact=[str(x) for x in ex]))
        iii_sym = sym[1] + 8 * R(c) * (R(pp) - R(w)) * (R(e["r"]) - R(w))
        iii_ex = e["u2Hu2"] + 8 * c * (pp - w) * (e["r"] - w)
        if R(iii_ex) != iii_sym:
            mism["iii"] += 1
            first.setdefault("iii", dict(instance=k, symbolic=str(iii_sym), exact=str(iii_ex)))
        # (iv)
        w4, p4, c4, d4 = _draw_wpcd(rng, 2, csign=-1)
        lam0, a4, b4 = frac_point(fam, w4, p4, c4, d4)
        lam4 = [lam0[2], lam0[3], w4, w4]
        H4 = fam.hess_frac(lam4, a4, b4, c4, d4)
        v = [Fr(0), Fr(0), Fr(1), Fr(-1)]
        q_ex = quad(H4, v, v)
        c4s = -c4 if flip_c else c4
        q_sym = route4["curvature"].subs({W_: R(w4), P_: R(p4), C_: R(c4s), D_: R(d4)})
        if R(q_ex) != q_sym:
            mism["iv"] += 1
            first.setdefault("iv", dict(instance=k, symbolic=str(q_sym), exact=str(q_ex)))
    total = sum(mism.values())
    return dict(n=n, mismatches=mism, total=total, first=first, all_equal=bool(total == 0))


# ============================================================================ the counter
HELMERT = np.array([[1, -1, 0, 0], [1, 1, -2, 0], [1, 1, 1, -3]], float)
HELMERT = (HELMERT / np.linalg.norm(HELMERT, axis=1)[:, None]).T  # 4 x 3, orthonormal basis of sum = 0


class Quartic:
    """(E6) with its gradient and the Hessian (E7)"""

    def __init__(self, a, b, c, d):
        self.abcd = (a, b, c, d)

    def V(self, lam):
        a, b, c, d = self.abcd
        p2 = lam @ lam
        return a * p2 + b * (lam**3).sum() + c * (lam**4).sum() + d * p2 * p2

    def grad(self, lam):
        a, b, c, d = self.abcd
        p2 = lam @ lam
        return 2 * a * lam + 3 * b * lam**2 + 4 * c * lam**3 + 4 * d * p2 * lam

    def hess(self, lam):
        a, b, c, d = self.abcd
        p2 = lam @ lam
        return np.diag(12 * c * lam**2 + 6 * b * lam + 2 * a + 4 * d * p2) + 8 * d * np.outer(lam, lam)


class SexticPlant:
    """sum_i h(lam_i), h'(t) - mu = (t - x)(t - al)(t - y)(t - be)(t - z), a strict minimum at the planted spectrum"""

    def __init__(self, roots, spectrum):
        self.coef = np.poly(roots)               # h' - mu
        self.hcoef = np.polyint(self.coef)       # h, up to the linear mu term (constant on the hyperplane)
        self.dcoef = np.polyder(self.coef)
        self.spectrum = np.sort(np.asarray(spectrum, float))

    def V(self, lam):
        return float(np.polyval(self.hcoef, lam).sum())

    def grad(self, lam):
        return np.polyval(self.coef, lam)

    def hess(self, lam):
        return np.diag(np.polyval(self.dcoef, lam))


class TargetPlant:
    """sum_{k=2..4} (p_k - p_k*)^2 at a target spectrum (degree eight)"""

    def __init__(self, target):
        self.t = np.asarray(target, float)
        self.pk = [np.sum(self.t**k) for k in (2, 3, 4)]
        self.spectrum = np.sort(self.t)

    def V(self, lam):
        return float(sum((np.sum(lam**k) - p) ** 2 for k, p in zip((2, 3, 4), self.pk)))

    def grad(self, lam):
        return sum(2 * (np.sum(lam**k) - p) * k * lam ** (k - 1) for k, p in zip((2, 3, 4), self.pk))

    def hess(self, lam):
        H = np.zeros((4, 4))
        for k, p in zip((2, 3, 4), self.pk):
            g = k * lam ** (k - 1)
            H += 2 * np.outer(g, g) + 2 * (np.sum(lam**k) - p) * np.diag(k * (k - 1) * lam ** (k - 2))
        return H


GROUP_REL = 1e-5
ISO_SPREAD = 1e-8
DECIDE_REL = 1e-8


def classify(lam, rel=GROUP_REL):
    lam = np.sort(np.asarray(lam, float))
    spread = lam[-1] - lam[0]
    if spread < ISO_SPREAD:
        return "isotropic"
    groups = [[lam[0]]]
    for v in lam[1:]:
        if v - groups[-1][-1] <= rel * spread:
            groups[-1].append(v)
        else:
            groups.append([v])
    return "+".join(str(len(g)) for g in groups)


def local_min(pot, x0, group_rel=GROUP_REL):
    """BFGS with the analytic gradient (gradient tolerance 1e-12), then Newton steps with the Hessian on the
    hyperplane while it is positive definite; the status from the Hessian's smallest and largest values"""
    B = HELMERT
    f = lambda x: pot.V(B @ x)  # noqa: E731
    g = lambda x: B.T @ pot.grad(B @ x)  # noqa: E731
    r = minimize(f, x0, jac=g, method="BFGS", options={"gtol": 1e-12, "maxiter": 5000})
    x = r.x
    for _ in range(50):
        Hp = B.T @ pot.hess(B @ x) @ B
        ev = np.linalg.eigvalsh(Hp)
        if ev.min() <= 0:
            break
        st = np.linalg.solve(Hp, g(x))
        x = x - st
        if np.linalg.norm(st) <= 1e-15 * (1 + np.linalg.norm(x)):
            break
    lam = B @ x
    ev = np.linalg.eigvalsh(B.T @ pot.hess(lam) @ B)
    if ev.max() <= 0:
        status = "not a minimum"
    elif ev.min() > DECIDE_REL * ev.max():
        status = "min"
    elif ev.min() >= -DECIDE_REL * ev.max():
        status = "not decided"
    else:
        status = "not a minimum"
    return dict(lam=np.sort(lam), status=status, pattern=classify(lam, rel=group_rel),
                grad=float(np.linalg.norm(g(x))), eig=ev.tolist())


def draw_bounded(seed, n):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        a, b, c, d = rng.standard_normal(4)
        if c / 4 + d > 0 and 7 * c / 12 + d > 0:
            out.append((a, b, c, d))
    return out


def make_plants(seed=SEED_PLANTS, n_total=1516):
    """16 plants at places drawn from the seed: five middle-pair and five edge-pair separable sextics, five
    four-distinct degree-eight targets, one degree-eight middle-pair target (singular in the split)"""
    rng = np.random.default_rng(seed)
    places = [int(x) for x in rng.choice(n_total, 16, replace=False)]
    plants = []
    for k in range(16):
        if k < 5:      # middle pair (x, y, y, z)
            y = rng.uniform(-0.25, 0.25)
            g1 = rng.uniform(0.8, 1.6) + max(0.0, 4 * y)
            x, z = y - g1, y + g1 - 4 * y
            spec = (x, y, y, z)
            plants.append(("middle", SexticPlant([x, (x + y) / 2, y, (y + z) / 2, z], spec), "1+2+1", "min"))
        elif k < 10:   # edge pair (x, x, y, z)
            x = rng.uniform(-1.2, -0.6)
            y = x + rng.uniform(0.3, 0.8) * (-x)
            z = -2 * x - y
            if not x < y < z:
                raise CodeFault("make_plants: edge plant not ordered")
            spec = (x, x, y, z)
            plants.append(("edge", SexticPlant([x, (x + y) / 2, y, (y + z) / 2, z], spec), "2+1+1", "min"))
        elif k < 15:   # four distinct targets
            gaps = rng.uniform(0.3, 1.0, 3)
            v = np.cumsum(np.r_[0.0, gaps])
            v -= v.mean()
            plants.append(("four", TargetPlant(v), "1+1+1+1", "min"))
        else:          # degree-eight middle pair
            y = rng.uniform(-0.2, 0.2)
            g1 = rng.uniform(0.8, 1.4) + max(0.0, 4 * y)
            x, z = y - g1, y + g1 - 4 * y
            plants.append(("middle8", TargetPlant([x, y, y, z]), "1+2+1", "not decided"))
    return places, plants


def count_samples(quartics, n_starts, rng_starts, plants=None, places=None, log=None):
    """the counter over a sample: per potential n_starts starts (standard normal in the hyperplane basis, the second
    half scaled by 3); the plants inserted at their places"""
    seq = list(quartics)
    plant_at = {}
    if plants:
        for pl, pc in sorted(zip(places, plants), key=lambda t: t[0]):
            seq.insert(pl, ("plant", pc))
            plant_at[pl] = pc
    counts = {}
    plant_res = []
    bad_ordered = []
    for idx, q in enumerate(seq):
        starts = rng_starts.standard_normal((n_starts, 3))
        starts[n_starts // 2:] *= 3
        if isinstance(q, tuple) and q and q[0] == "plant":
            kind, pot, pat, status = q[1]
            hits = []
            for x0 in starts:
                r = local_min(pot, x0)
                hits.append(r)
            tol = GROUP_REL * (pot.spectrum[-1] - pot.spectrum[0])
            found = [r for r in hits if np.max(np.abs(r["lam"] - pot.spectrum)) <= tol]
            plant_res.append(dict(place=idx, kind=kind, expected=pat, expected_status=status, n_found=len(found),
                                  ok=bool(found and all(r["pattern"] == pat and r["status"] == status
                                                        for r in found))))
            continue
        pot = Quartic(*q)
        sgn = "c>0" if q[2] > 0 else "c<0"
        for x0 in starts:
            r = local_min(pot, x0)
            if r["status"] == "min":
                key = r["pattern"]
            elif r["status"] == "not decided":
                key = "not decided"
            else:
                key = "not a minimum"
            counts.setdefault(sgn, {}).setdefault(key, 0)
            counts[sgn][key] += 1
            if r["status"] == "min" and r["pattern"] not in ("2+2", "3+1", "1+3", "isotropic"):
                if len(bad_ordered) < 20:
                    bad_ordered.append(dict(index=idx, abcd=list(q), lam=r["lam"].tolist(), pattern=r["pattern"],
                                            eig=r["eig"]))
        if log and idx % 250 == 0:
            log(f"  counter: {idx} of {len(seq)}")
    return dict(counts=counts, plants=plant_res, ordered_not_two=bad_ordered)


# ============================================================================ (E9) and C-9
def enumerate_e9(a, b, c, d, trace=True):
    """(E9): the double value y and the other two values x <= z (arrays); trace=False is the failing input (x + z = 0
    in place of -2y)"""
    y = 3 * b / (4 * c)
    xz = (2 * y * y + (2 * a + 24 * d * y * y) / (4 * c)) / (1 + 2 * d / c)
    s = -2 * y if trace else 0 * y
    disc = s * s / 4 - xz
    with np.errstate(invalid="ignore"):
        root = np.sqrt(disc)
    return y, s / 2 - root, s / 2 + root, disc


def c9_constructed(n=100, seed=SEED_C9_BUILD):
    """100 quartics constructed to be stationary at chosen (x, y, y, z), c of both signs; (E9) recovers (x, y, z)"""
    rng = np.random.default_rng(seed)
    worst = 0.0
    rows = 0
    while rows < n:
        x, z = sorted(rng.standard_normal(2) * 1.2)
        y = -(x + z) / 2
        if min(abs(x - y), abs(z - y), abs(z - x)) < 0.05:
            continue
        c = abs(rng.standard_normal()) + 0.1
        c = c if rows % 2 == 0 else -c
        d = max(-c / 4, -7 * c / 12) + abs(rng.standard_normal()) + 0.05
        # (a, b) from grad(y) = grad(x) = grad(z), solved exactly in rationals from the double values of
        # (x, z, c, d), then rounded once to double
        X, Z, Cf, Df = Fr(float(x)), Fr(float(z)), Fr(float(c)), Fr(float(d))
        Y = -(X + Z) / 2
        P2 = 2 * Y * Y + X * X + Z * Z

        def gp(t):
            return (2 * t, 3 * t * t), 4 * Cf * t**3 + 4 * Df * P2 * t
        (ay, by), gy = gp(Y)
        (ax, bx), gx = gp(X)
        (az, bz), gz = gp(Z)
        m11, m12, r1 = ay - ax, by - bx, gx - gy
        m21, m22, r2 = ay - az, by - bz, gz - gy
        det = m11 * m22 - m12 * m21
        a, b = float((r1 * m22 - m12 * r2) / det), float((m11 * r2 - r1 * m21) / det)
        y = float(Y)
        ye, xe, ze, disc = enumerate_e9(a, b, c, d)
        worst = max(worst, abs(ye - y), abs(xe - x), abs(ze - z))
        rows += 1
    return dict(n=n, worst=float(worst), ok=bool(worst <= 1e-12))


def _quartics_vectorized(seed, n):
    rng = np.random.default_rng(seed)
    kept = []
    total = 0
    while total < n:
        q = rng.standard_normal((2 * n, 4))
        ok = (q[:, 2] / 4 + q[:, 3] > 0) & (7 * q[:, 2] / 12 + q[:, 3] > 0)
        q = q[ok]
        kept.append(q[: n - total])
        total += min(len(q), n - total)
    return np.concatenate(kept)


def c9_inertia(n=1_000_000, seed=SEED_C9, trace=True, chunk=200_000):
    """at every candidate of (E9) on n bounded quartics: the projected gradient and the inertia of (E7) on the
    hyperplane, which (E8) requires to be indefinite"""
    q = _quartics_vectorized(seed, n)
    B = HELMERT
    n_cand = n_indef = n_degenerate = 0
    worst_grad = 0.0
    big_grad = 0
    for s in range(0, n, chunk):
        a, b, c, d = q[s:s + chunk].T
        y, x, z, disc = enumerate_e9(a, b, c, d, trace=trace)
        spread = np.abs(z - x) + np.abs(y) + 1e-300
        ok = (disc > 0) & (np.abs(x - y) > 1e-9 * spread) & (np.abs(z - y) > 1e-9 * spread)
        a, b, c, d, x, y, z = (v[ok] for v in (a, b, c, d, x, y, z))
        lam = np.stack([y, y, x, z], axis=1)
        p2 = (lam**2).sum(1)
        g = 2 * a[:, None] * lam + 3 * b[:, None] * lam**2 + 4 * c[:, None] * lam**3 + 4 * (d * p2)[:, None] * lam
        pg = np.linalg.norm(g @ B, axis=1) / (1 + np.abs(g).max(axis=1))
        Fp = 12 * c[:, None] * lam**2 + 6 * b[:, None] * lam + (2 * a + 4 * d * p2)[:, None]
        H = np.einsum("ni,ij->nij", Fp, np.eye(4)) + 8 * d[:, None, None] * np.einsum("ni,nj->nij", lam, lam)
        Hp = np.einsum("ia,nij,jb->nab", B, H, B)
        ev = np.linalg.eigvalsh(Hp)
        scale = np.abs(ev).max(axis=1)
        indef = (ev.min(axis=1) < 0) & (ev.max(axis=1) > 0)
        degen = np.abs(ev).min(axis=1) <= 1e-12 * scale
        n_cand += int(ok.sum())
        n_indef += int(indef.sum())
        n_degenerate += int(degen.sum())
        worst_grad = max(worst_grad, float(pg.max(initial=0.0)))
        big_grad += int((pg > 1e-6).sum())
    return dict(n_quartics=n, n_candidates=n_cand, n_indefinite=n_indef, n_degenerate=n_degenerate,
                worst_projected_gradient=worst_grad, n_gradient_above_1e_6=big_grad,
                ok=bool(n_cand > 0 and n_indef == n_cand))


# ============================================================================ item 4
def item4(log=print, fam=None, basis=None, n=N_INST):
    """item 4: the four exact statements by the symbolic route and 1,000 rational instances each (the selftest
    alone passes a toy family, another basis and fewer instances)"""
    fam = Family() if fam is None else fam
    basis = BASIS11 if basis is None else basis
    log("item 4: 4a (i) symbolic route on the eleven-term basis")
    ri = route_i(basis)
    ii_inst_i = instances_i(basis, n=n)
    log("item 4: 4a (ii), (iii)")
    r23 = route_ii_iii(fam)
    inst23 = instances_ii_iii(fam, n=n)
    log("item 4: 4a (iv)")
    r4 = route_iv(fam)
    inst4 = instances_iv(fam, n=n)
    g_all = ["C-7", "C-10"]
    nums = [
        dict(id="4a.i", item=4, what="the cubic identity on the eleven-term basis", review="exact",
             bar=dict(kind="exact_rule"), sym_ok=ri["ok"], inst_all_agree=ii_inst_i["all_agree"],
             inst_counterexample=ii_inst_i["counterexample"] is not None, guards=g_all),
        dict(id="4a.ii", item=4, what="the saddle: the three entries of (E8), every position", review="is always a saddle",
             bar=dict(kind="exact_rule"), sym_ok=r23["ok_ii"], inst_all_agree=inst23["ii"]["all_agree"],
             inst_counterexample=inst23["ii"]["counterexample"] is not None, guards=g_all + ["C-9"]),
        dict(id="4a.iii", item=4, what="u2 H u2 + 8c (y - x)(z - x) = 0, double value at x",
             review="-8c d1 (d1 + d2)", bar=dict(kind="exact_rule"), sym_ok=r23["ok_iii"],
             inst_all_agree=inst23["iii"]["all_agree"],
             inst_counterexample=inst23["iii"]["counterexample"] is not None, guards=g_all),
        dict(id="4a.iv", item=4, what="the edge pair for c < 0 is a saddle along (0, 0, 1, -1)",
             review="a saddle along (0, 0, 1, -1)", bar=dict(kind="exact_rule"), sym_ok=r4["ok"],
             inst_all_agree=inst4["all_agree"], inst_counterexample=inst4["counterexample"] is not None,
             guards=g_all),
    ]
    mp_ = inst23["middle_pair_c_negative"]
    return dict(item=4,
                route_i=dict(ok=ri["ok"], degree_F=ri["degree_F"]), instances_i=ii_inst_i,
                route_ii_iii=dict(ok_ii=r23["ok_ii"], ok_entries=r23["ok_entries"], ok_iii=r23["ok_iii"],
                                  e11=str(r23["e11"]), e22=str(r23["e22"]), e12=str(r23["e12"]),
                                  Fpw=str(r23["Fpw"])),
                instances_ii=inst23["ii"], instances_iii=inst23["iii"],
                route_iv=dict(ok=r4["ok"], curvature=str(r4["curvature"]),
                              curvature_signed=str(r4["curvature_signed"])),
                instances_iv=inst4,
                middle_pair_c_negative=dict(symbolic_route_covers=r23["ok_ii"], instances=mp_,
                                            confirmed=bool(r23["ok_ii"] and mp_["n"] > 0 and mp_["n"] == mp_["saddle"])),
                numbers=nums)


# ============================================================================ selftests (toys of their own)
def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


BASIS_DEG3 = [(1, 0, 0, 0), (0, 1, 0, 0), (2, 0, 0, 0), (0, 0, 1, 0), (1, 1, 0, 0), (3, 0, 0, 0)]


def selftest_routes():
    res = []
    r = route_i(BASIS_DEG3, maxj=3)
    res.append(_ok("route (i) on the degree-three basis: F of degree two, identity holds", r["ok"] and r["degree_F"] <= 2,
                   f"deg {r['degree_F']}"))
    inst = instances_i(BASIS_DEG3, n=60, seed=5, maxj=3)
    res.append(_ok("instances (i) on the degree-three basis agree", inst["all_agree"]))
    b5 = [(0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1)]
    r5 = route_i(b5, maxj=4)
    res.append(_ok("failing input: a p5 term breaks the cubic identity (symbolic)", not r5["ok"]))
    i5 = instances_i(b5, n=60, seed=6, maxj=4)
    res.append(_ok("failing input: a p5 term, a rational instance confirms the counterexample",
                   not i5["all_agree"] and i5["counterexample"] is not None))
    # the plane identity on toys: a p5 term (F - mu = (t - w)(t - p)(t - r) K(t) with K linear, for which the
    # entries of (E8) still hold), a separable lam^6 term (K quadratic: u2 H u2 = -2 F'(w) fails)
    for name, fam, holds in (("p5 toy", Family(e=Fr(1, 3)), True), ("p6 toy", Family(f=Fr(2, 5)), False)):
        rt = route_ii_iii(fam)
        ins = instances_ii_iii(fam, n=30, seed=7)
        res.append(_ok(f"{name}: the cross entry is zero (route)", rt["ok_entries"][2]))
        res.append(_ok(f"{name}: u2 H u2 = -2 F'(w) {'holds' if holds else 'fails'} (route)",
                       rt["ok_entries"][1] == holds))
        res.append(_ok(f"{name}: the instances read the same", ins["ii"]["all_agree"] == holds))
        ri3 = route_i(BASIS_DEG3, maxj=3)
        r4t = route_iv(fam)
        cmp_ = c10_compare(rt, ri3, r4t, fam, BASIS_DEG3, n=30, seed=8)
        res.append(_ok(f"{name}: the four routes and the instances agree (C-10 on the toy)", cmp_["all_equal"],
                       str(cmp_["mismatches"])))
        cf = c10_compare(rt, ri3, r4t, fam, BASIS_DEG3, n=30, seed=8, flip_c=True)
        res.append(_ok(f"{name}: C-10's failing input (c flipped in the routes) mismatches in all four",
                       all(v > 0 for v in cf["mismatches"].values()), str(cf["mismatches"])))
    # (iv) on a toy where the curvature along the pair is not always negative: a p6 term with f > 0 at the top value
    r4 = route_iv(Family(f=Fr(2, 5)))
    i4 = instances_iv(Family(f=Fr(40)), n=50, seed=9)
    res.append(_ok("p6 toy: route (iv) does not prove negativity", not r4["ok"], str(r4["is_negative"])))
    res.append(_ok("p6 toy with a large f: an instance shows a positive curvature", not i4["all_agree"]))
    rd = reduce_to_E6(BASIS_DEG3, [(0, 1, 0, 0), (0, 0, 1, 0)])
    res.append(_ok("the reduction at trace zero on the degree-three basis", rd["ok"], str(rd.get("remaining"))))
    rdf = reduce_to_E6(BASIS_DEG3, [(0, 1, 0, 0)])
    res.append(_ok("the reduction reads a wrong expected remainder as failed", not rdf["ok"]))
    bc = bound_check(seed=11, n=20000)
    res.append(_ok("C-7 bound on random traceless vectors, both ends exact", bc["ok"], str(bc)))
    return all(res)


def selftest_counter():
    res = []
    # plants of the selftest's own (seed 12345), with nearby and random starts
    places, plants = make_plants(seed=12345, n_total=40)
    rng = np.random.default_rng(777)
    found = {}
    for kind, pot, pat, status in plants:
        hits = 0
        for _ in range(12):
            r = local_min(pot, HELMERT.T @ pot.spectrum + 0.05 * rng.standard_normal(3))
            tol = GROUP_REL * (pot.spectrum[-1] - pot.spectrum[0])
            hits += int(np.max(np.abs(r["lam"] - pot.spectrum)) <= tol and r["pattern"] == pat and r["status"] == status)
        found.setdefault(kind, []).append(hits)
    print(f"    nearby starts returning (12 each): {found}")
    res.append(_ok("plants: nearby starts return and classify", all(min(v) >= 10 for v in found.values())))
    rnd = {}
    for kind, pot, pat, status in plants:
        st = rng.standard_normal((6, 3))
        st[3:] *= 3
        tol = GROUP_REL * (pot.spectrum[-1] - pot.spectrum[0])
        n = sum(int(np.max(np.abs(local_min(pot, x0)["lam"] - pot.spectrum)) <= tol) for x0 in st)
        rnd.setdefault(kind, []).append(n)
    print(f"    random starts (six each, half scaled by 3) reaching the plant: {rnd}")
    # a small sample of the selftest's own seed: every ordered minimum has two distinct values
    qs = draw_bounded(4242, 40)
    cnt = count_samples(qs, 6, np.random.default_rng(4343))
    print(f"    counts on 40 quartics of the selftest: {cnt['counts']}")
    res.append(_ok("sample of the selftest: no ordered minimum with three or four distinct values",
                   not cnt["ordered_not_two"]))
    # the failing input: a split of 1e-4 merged by the grouping bar 1e-3 (on the spectrum itself)
    spec = np.array([-1.0, -5e-5, 5e-5, 1.0])
    res.append(_ok("grouping 1e-5 reads a 1e-4 split as four distinct", classify(spec) == "1+1+1+1", classify(spec)))
    res.append(_ok("failing input: grouping 1e-3 merges it into 1+2+1", classify(spec, rel=1e-3) == "1+2+1"))
    tp = TargetPlant([-1.0, -1e-4, 1e-4, 1.0])
    r = local_min(tp, HELMERT.T @ tp.spectrum + 1e-3 * rng.standard_normal(3))
    print(f"    a degree-eight target split by 2e-4, minimized: split found {r['lam'][2] - r['lam'][1]:.3e}, "
          f"{r['pattern']}, {r['status']}")
    return all(res)


def selftest_enum():
    res = []
    c = c9_constructed(n=40, seed=555)
    res.append(_ok("(E9) recovers constructed points within 1e-12", c["ok"], f"{c['worst']:.1e}"))
    ci = c9_inertia(n=20000, seed=556, chunk=10000)
    res.append(_ok("(E9) candidates on 2e4 bounded quartics of the selftest: indefinite", ci["ok"], str(ci)))
    cf = c9_inertia(n=20000, seed=556, trace=False, chunk=10000)
    res.append(_ok("failing input: (E9) without the trace condition gives non-stationary candidates",
                   cf["n_gradient_above_1e_6"] > 0.5 * cf["n_candidates"], str(cf)))
    return all(res)


def measure_costs():
    out = {}
    qs = draw_bounded(999, 30)
    t = time.perf_counter()
    count_samples(qs, 6, np.random.default_rng(998))
    out["counter_per_start_s"] = (time.perf_counter() - t) / 180
    t = time.perf_counter()
    c9_inertia(n=100000, seed=997, chunk=100000)
    out["c9_per_1e6_s"] = (time.perf_counter() - t) * 10
    t = time.perf_counter()
    instances_ii_iii(Family(), n=100, seed=996)
    out["instances_ii_iii_per_1000_s"] = (time.perf_counter() - t) * 10
    t = time.perf_counter()
    instances_i(BASIS_DEG3, n=20, seed=995, maxj=3)
    out["instances_i_deg3_per_1000_s"] = (time.perf_counter() - t) * 50
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", choices=["all", "routes", "counter", "enum", "cost"])
    a = ap.parse_args()
    ok = True
    if a.selftest in ("all", "routes"):
        print("selftest routes")
        ok &= selftest_routes()
    if a.selftest in ("all", "counter"):
        print("selftest counter")
        ok &= selftest_counter()
    if a.selftest in ("all", "enum"):
        print("selftest enumeration")
        ok &= selftest_enum()
    if a.selftest == "cost":
        print(measure_costs())
    print("SELFTEST", "GREEN" if ok else "RED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
