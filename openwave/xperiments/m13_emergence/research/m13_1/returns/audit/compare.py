"""Step two only: compares solver/ with the saved step-one files. Writes nothing."""
import json
import mpmath as mp
import numpy as np
import solve as S

def load(p):
    with open(p) as fh: return json.load(fh)
a, b = load("results.json"), load("solver/results.json")
for st in ("A", "B", "control"):
    for k, v in a[st].items():
        if k in ("meshes", "boxes", "verdict"): continue
        x, y = float(v), float(b[st][k])
        print("%-8s %-4s mine %.14g other %.14g diff %.2e" % (st, k, x, y, y - x))
pa, pb = load("profiles.json"), load("solver/profiles.json")
r = 20 * (np.arange(4001) / 4000) ** 2
for st in "AB":
    print(st, "keys equal:", list(pa[st]) == list(pb[st]))
    for k in pa[st]:
        x, y = np.array(pa[st][k], float), np.array(pb[st][k], float)
        j = np.abs(x - y).argmax()
        ok = np.abs(y) > 0
        rel = np.abs(x - y)[ok] / np.abs(y[ok])
        i = rel.argmax()
        print("  %-3s max diff %.2e at r=%.4g, max relative %.1e at r=%.4g, lengths %d %d" % (
            k, abs(x - y)[j], r[j], rel[i], r[ok][i], len(x), len(y)))

# The other solver's K: 7-point difference of E(t). Repeat it on MY solution of set B.
o = S.level("B", 80, 80)
G = o["G"]
dens = -2 / S.PI * G.q(G.der(o["F"])) * np.sin(G.q(G.nod(o["F"]))) ** 2 * G.wq
q = (np.arange(60)[:, None] + (S.xg + 1) / 2).ravel(); wq = np.tile(S.wg / 2, 60)
nq = np.array([np.sum(dens * np.sinc(k * G.rq / S.PI)) for k in q])
ct, wct = np.polynomial.legendre.leggauss(24)
ph = (np.arange(16) + .5) * 2 * np.pi / 16
sx = ((1 - ct**2)[:, None] * np.cos(ph)**2).ravel(); sy = ((1 - ct**2)[:, None] * np.sin(ph)**2).ravel()
sz = np.repeat(ct**2, 16); wa = np.repeat(wct / 32, 16)
pre = .5 * S.g**2 / (2 * np.pi**2) * wq * q**2 * nq**2
def E(t):
    k2 = q[:, None]**2 * (np.exp(-2*t) * sx + np.exp(2*t) * sy + sz)
    return o["T1"] / 3 * (1 + 2 * np.cosh(2*t)) + np.sum(pre * ((1 / (k2 + 3)) @ wa))
cf = [1/90, -3/20, 3/2, -49/18, 3/2, -3/20, 1/90]
print("analytic K, two routes: %.12f %.12f" % (o["K"], o["KF"]))
for h in (.02, .04, .08, .16):
    K = np.dot(cf, [E(j * h) for j in range(-3, 4)]) / h**2
    print("h=%.2f  differenced K %.12f  minus analytic %.3e  over h^6 %.4g" % (h, K, K - o["K"], (K - o["K"]) / h**6))
print("other K - mine: %.3e" % (float(b["B"]["K"]) - float(a["B"]["K"])))

# size of the set-B tail of T5 left without its surface term (solver/solve.py line 231)
w = np.interp(12.0, r, np.array(pb["B"]["w"], float))
print("w(12) %.3e, surface term 4 pi R^2 |w w'| = 36 pi R w^2 = %.1e" % (w, 36 * np.pi * 12 * w * w))
