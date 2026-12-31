"""M5.82, the maintainers' two-body program for the released pair of part A.

Written for the review of the plan (pull request #867) by an AI agent working for the maintainers.
Nothing of the author's code is imported or run. Three things are taken from the contribution, as data:
the stored distances of the released pair and the stored rest energy M of its record in
data/m5_82_author_record.json, and the first two entries of the table REST of
scripts/m5_82/two_body17.py (strengths of resting equal pairs).

Two equal point charges on a line, let go from rest, in the units of the plan (c = 1, c4 = 1): the
pair energy is 16 pi c4 / d and the inertia is M. The charge at +x(t) feels the retarded field of the
one at -x(s), with t - s = x(t) + x(s) = R:

    F = 16 pi (1 - b) / ((1 + b) R^2),   b = speed of the source at the time s

Six readings of the prediction are printed, for the three stored times of the line (20, 30, 40 a/c):

    the force      Coulomb alone, or Coulomb times a factor built from the two resting pairs
    the reaction   none; first order with no step at the release; first order with the step

"With the step" is the rapidity y = (P + tau0 F) / M from the first instant, tau0 = (2/3) 16 pi / M,
with P the integral of F over proper time. "No step" takes tau0 (F - F(0)) in its place. The last of
the six readings is what the reader of the plan computes.

    python3 m5_82_maintainer_release.py [RECORD.json]

The recorded output is data/m5_82_maintainer_release.txt. The exit code is 0 only if the three checks
of the program itself hold (printed last).
"""

import json
import os
import sys

import numpy as np

G = 16 * np.pi
BAR = 0.01
TIMES = (20, 30, 40)

# strengths of two resting equal pairs, copied as data from the table REST of two_body17.py
REST_D = np.array([8.429, 10.326])
REST_S = np.array([0.9783, 0.9954])


def strength(D):
    """s(D) with pair energy 16 pi s(D) / D: an exponential approach to 1 through the two pairs"""
    e = REST_S - 1
    k = np.log(e[0] / e[1]) / (REST_D[1] - REST_D[0])
    return 1 + e[0] * np.exp(-k * (D - REST_D[0])), -k * e[0] * np.exp(-k * (D - REST_D[0]))


def factor(D):
    """the force over 16 pi / D^2: s - D s'"""
    s, ds = strength(D)
    return s - D * ds


def run(D0, M, T, dt=0.005, table=False, mode="step"):
    """distance of the pair on the grid of times k dt; mode is "none", "nostep" or "step" """
    n = int(round(T / dt))
    x = np.empty(n + 1)
    w = np.empty(n + 1)
    x[0] = D0 / 2
    tau0 = (2.0 / 3.0) * G / M if mode != "none" else 0.0
    tt = np.arange(n + 1) * dt

    def force(k, xk):
        t = k * dt
        if t - xk - x[0] <= 0:
            R, b = xk + x[0], 0.0
        else:
            lo, hi = 0.0, t
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if t - mid - xk - np.interp(mid, tt[: k + 1], x[: k + 1]) > 0:
                    lo = mid
                else:
                    hi = mid
            s = 0.5 * (lo + hi)
            R = t - s
            b = np.interp(s, tt[: k + 1], w[: k + 1])
        return G * (1 - b) / ((1 + b) * R * R) * (factor(R) if table else 1.0)

    f0 = force(0, x[0])
    f = f0
    P = 0.0
    off = 0.0 if mode == "step" else f0
    w[0] = np.tanh(tau0 * (f - off) / M)
    for k in range(1, n + 1):
        x[k] = x[k - 1] + w[k - 1] * dt
        w[k] = w[k - 1]
        f1 = force(k, x[k])
        P += 0.5 * (f + f1) * np.sqrt(1 - w[k - 1] ** 2) * dt
        f = f1
        w[k] = np.tanh((P + tau0 * (f - off)) / M)
        x[k] = x[k - 1] + 0.5 * (w[k] + w[k - 1]) * dt
    return 2 * x


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(here, "..", "data", "m5_82_author_record.json")
    )
    with open(path) as fh:
        res = json.load(fh)["files"]["release_h5_L26"]["result"]
    st = {int(round(y["t"])): y["D"] for y in res["rec"]}
    D0, M = st[0], res["M"]
    dt = 0.005
    print(
        "stored: D(0) %.5f a, M %.5f, D(20, 30, 40) = %.4f %.4f %.4f a"
        % ((D0, M) + tuple(st[t] for t in TIMES))
    )
    print("the bar of the line on stored over predicted: 1 +- %.2f at all three times" % BAR)
    print()
    print("%-18s %-10s %8s %8s %8s   %s" % ("force", "reaction", "20", "30", "40", "the line"))
    keep = {}
    for table in (False, True):
        for mode in ("none", "nostep", "step"):
            D = run(D0, M, 40.0, dt=dt, table=table, mode=mode)
            keep[(table, mode)] = D
            ratio = [st[t] / D[int(round(t / dt))] for t in TIMES]
            worst = max(abs(r - 1) for r in ratio)
            word = "met, by %.4f" % (BAR - worst) if worst <= BAR else "not met"
            name = "Coulomb x factor" if table else "Coulomb alone"
            print("%-18s %-10s %8.4f %8.4f %8.4f   %s" % ((name, mode) + tuple(ratio) + (word,)))
    print()
    print(
        "the factor at D = %.2f, 12, 14, 16 a: %s"
        % (D0, " ".join("%.4f" % factor(d) for d in (D0, 12, 14, 16)))
    )
    tau = (2.0 / 3.0) * G / M
    f0 = G / D0**2
    print(
        "the step of the speed at the release, tau0 F(0) / M: %.4f c with Coulomb alone, %.4f c with the factor"
        % (tau * f0 / M, tau * f0 * factor(D0) / M)
    )
    print(
        "the first a/c, D - D(0): stored %.4f a, with the step %.4f a, with no step %.4f a (both with the factor)"
        % (
            st[1] - D0,
            keep[(True, "step")][int(round(1 / dt))] - D0,
            keep[(True, "nostep")][int(round(1 / dt))] - D0,
        )
    )
    print()
    print("checks of this program:")
    ok = True
    # 1. a known limit: before any signal arrives the force is 16 pi / D^2, so D - D(0) = a t^2 at small times
    T1 = 2.0
    D = run(D0, M, T1, dt=0.001, table=False, mode="none")
    a = f0 / M
    r1 = (D[-1] - D0) / (a * T1 * T1)
    ok1 = abs(r1 - 1) < 0.01
    print(
        "  1. no reaction, t = %.0f a/c: D - D(0) over a t^2 = %.5f (within 0.01 of 1: %s)"
        % (T1, r1, "yes" if ok1 else "NO")
    )
    # 2. the time step halved
    D = run(D0, M, 40.0, dt=dt / 2, table=True, mode="step")
    r2 = D[-1] / keep[(True, "step")][-1]
    ok2 = abs(r2 - 1) < 1e-3
    print(
        "  2. the time step halved, D(40) of the last reading: ratio %.6f (within 0.001 of 1: %s)"
        % (r2, "yes" if ok2 else "NO")
    )
    # 3. the fitted strength returns the two pairs it was built from
    s = [strength(d)[0] for d in REST_D]
    ok3 = max(abs(s[i] - REST_S[i]) for i in range(2)) < 1e-12
    print(
        "  3. the strength at the two resting pairs: %.4f %.4f (the table: %.4f %.4f: %s)"
        % (s[0], s[1], REST_S[0], REST_S[1], "yes" if ok3 else "NO")
    )
    ok = ok1 and ok2 and ok3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
