"""M5.72, test 8 read at the desk: the exponent s of E proportional to J^s along the uniform clock branch.

EQUATIONS, in the numbering of M5.71.1's task page. The chart (E1), Q = diag(S, -S/2 + d/2, -S/2 - d/2), with the
textbook potential V = -tr(Q^2)/2 - tr(Q^3)/3 + tr(Q^2)^2/4, whose static vacuum is (S, d) = (1, 0); the energy at fixed
charge (E2), E_J(S, d) = V(S, d) + J^2 / (4 d^2); on the clock branch, the local minimum of E_J continuous with the
static vacuum, the rate is Omega = dE/dJ = J / (2 d^2). With the energy counted from a reference E_0,
    s(J) = d ln(E - E_0) / d ln J = J Omega / (E_J - E_0) .
Here E_0 = V(1, 0), the static vacuum. A static energy E_s added to the state gives s = J Omega / (E_J - E_0 + E_s).
For a potential k d^p along the split alone, E_J - E_0 is proportional to J^(2p/(p+2)).

CODE: chart_V (E1), branch (the minimum followed in J by Newton steps from the previous point), the exponent by the
identity above (path 1) and by a central difference of ln E in ln J (path 2), power_law (sympy).

COMMAND: python3 -I m5_72_clock_exponent.py [--out ../data/m5_72_clock_exponent.json]
"""
import argparse
import json

import sympy as sp
from mpmath import diff, findroot, log, mp, mpf, nstr, sqrt

mp.dps = 40
CHARGES = ["1e-6", "1e-4", "1e-2", "0.1", "0.3", "0.5", "0.7", "0.78", "0.7866"]


def chart_V(S, d):
    q = (S, -S / 2 + d / 2, -S / 2 - d / 2)
    t2 = sum(x * x for x in q)
    t3 = sum(x ** 3 for x in q)
    return -t2 / 2 - t3 / 3 + t2 * t2 / 4


def energy(S, d, J):
    return chart_V(S, d) + J * J / (4 * d * d)


E0 = chart_V(mpf(1), mpf(0))
OMEGA_C = sqrt(mpf(3) / 8)          # sqrt(V_dd / 2) with V_dd = 3/4


def minimum(J, guess):
    f = (lambda S, d: diff(lambda x: energy(x, d, J), S), lambda S, d: diff(lambda x: energy(S, x, J), d))
    r = findroot(lambda S, d: (f[0](S, d), f[1](S, d)), guess)
    return r[0], r[1]


def branch(Jmax=mpf("0.7866")):
    """the clock's minimum followed in J; each step moves the point by less than 0.05"""
    J, pt, pts = mpf("1e-6"), None, {}
    grid = sorted({mpf(10) ** (mpf(k) / 4) for k in range(-24, 0)} | {mpf(k) / 100 for k in range(10, 79)}
                  | {mpf(c) for c in CHARGES})
    for J in [g for g in grid if g <= Jmax]:
        guess = (mpf(1), sqrt(J / (2 * OMEGA_C))) if pt is None or J < mpf("0.01") else pt
        new = minimum(J, guess)
        if pt is not None and max(abs(new[0] - pt[0]), abs(new[1] - pt[1])) > mpf("0.05") and J > mpf("0.2"):
            raise ValueError(f"the branch jumped at J = {nstr(J, 6)}")
        pt = new
        pts[J] = pt
    return pts


def exponents(J, pt):
    S, d = pt
    om = J / (2 * d * d)
    s1 = J * om / (energy(S, d, J) - E0)
    h = mpf("1e-8")
    ln = []
    for sg in (1, -1):
        Jh = J * (1 + sg * h)
        p = minimum(Jh, pt)
        ln.append((log(energy(p[0], p[1], Jh) - E0), log(Jh)))
    s2 = (ln[0][0] - ln[1][0]) / (ln[0][1] - ln[1][1])
    return om, s1, s2


def power_law():
    k, p, J = sp.symbols("k p J", positive=True)
    # minimum of k d^p + J^2/(4 d^2): d^(p+2) = J^2 / (2 k p)
    d0 = (J ** 2 / (2 * k * p)) ** (1 / (p + 2))
    E = sp.simplify(k * d0 ** p + J ** 2 / (4 * d0 ** 2))
    s = sp.simplify(J * sp.diff(E, J) / E)
    # the stationarity condition times d^3: k p d^(p+2) - J^2/2 = 0
    return dict(stationary=sp.simplify(sp.powsimp(k * p * d0 ** (p + 2) - J ** 2 / 2, force=True)) == 0,
                s=str(sp.factor(s)), s_at={str(v): str(sp.simplify(s.subs(p, v))) for v in (2, 4, sp.Rational(2, 3))})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    pts = branch()
    rows = []
    for c in CHARGES:
        om, s1, s2 = exponents(mpf(c), pts[mpf(c)])
        S, d = pts[mpf(c)]
        static = J_half(mpf(c), om, energy(S, d, mpf(c)) - E0)
        rows.append(dict(J=c, S=nstr(S, 10), delta=nstr(d, 10), rate_over_Omega_c=nstr(om / OMEGA_C, 10),
                         E_minus_E0=nstr(energy(S, d, mpf(c)) - E0, 10), s=nstr(s1, 10), s_by_difference=nstr(s2, 10),
                         paths_apart=nstr(abs(s1 - s2), 3), static_energy_for_one_half_over_E=nstr(static, 8)))
    out = dict(E0=nstr(E0, 10), Omega_c=nstr(OMEGA_C, 12), rows=rows, power_law=power_law(),
               smallest_s_on_the_grid=nstr(min(mpf(r["s"]) for r in rows), 10))
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")


def J_half(J, om, E):
    """the static energy that would make s one half, over the state's own energy above the vacuum"""
    return (2 * J * om - E) / E


if __name__ == "__main__":
    main()
