"""Step two only: size of the outside parts that step one left out, at its smallest box."""
import json
import numpy as np
with open("profiles.json") as fh: p = json.load(fh)
r = 20 * (np.arange(4001) / 4000) ** 2
R, M, c = 12.2113, 3 ** .5, 15 / (2 * np.pi**2)
o = r >= R
for st in "AB":
    F, dF, w, dw = (np.array(p[st][k], float) for k in ("F", "dF", "w", "dw"))
    I = lambda f: 4 * np.pi * np.trapezoid(f[o], r[o])
    print(st, "T3 %.1e T4 %.1e T5 %.1e" % (I(r**2 * dw**2 / 2), I(1.5 * r**2 * w**2), I(-c * w * dF * np.sin(F)**2)))
s, ds = (np.array(p["A"][k], float) for k in ("s", "ds"))
rr = np.maximum(r, 1e-9)
print("A I_b %.1e" % (8 * np.pi / 3 * np.trapezoid((ds**2 + (2 / rr**2 + 3) * s**2)[o], r[o])))
