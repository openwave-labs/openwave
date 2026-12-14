import json
import numpy as np

mine = json.load(open("results.json"))
other = json.load(open("solver/results.json"))
sm = json.load(open("d_series.json"))
so = json.load(open("solver/d_series.json"))
dm = np.array([float(x) for x in sm])
do = np.array([float(x) for x in so])
print("lengths", len(dm), len(do))
print("min sig digits in other d:", min(len(s.split('e')[0].replace('-', '').replace('.', '')) for s in so))
print("omega diff other-mine: %.6e" % (float(other["omega_hat"]) - float(mine["omega_hat"])))
print("control omega diff other-mine: %.6e" % (float(other["control"]["omega_hat"]) - float(mine["control"]["omega_hat"])))
dd = np.abs(do - dm)
print("max |d diff| = %.6e at n=%d; max|d| = %.3e" % (dd.max(), dd.argmax(), np.abs(dm).max()))
for n in (0, 1, 1000, 2000, 3000, 4000):
    print(n, "%.3e" % dd[n])
