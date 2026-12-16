"""M5.74, a read made after the words: the stored starts and stops of the kicked runs on more angles. It touches no
word, no run file and no record; it is the one evaluation of the energy on stored states outside the frozen set.

EQUATION. For a stored field X (a start X0 or a stop X of a run, sampled on its run's N_phi = N angles) and n in
(N, 2N, 4N):
    Delta_n(X) = E_PG^(n)[ I_n X ] - E_PG^(n)[ X_line^(n) ]      summed per sample (E1's X_ref form)
where E_PG^(n) is (E1) of the plan on the run's own radial grid with n angles, X_line^(n) the stored line sampled on
n angles, and I_n the exact spectral interpolation in angle (m5_74_kick.interp_angles): the field's co-rotating numbers
on the N-angle grid are kept as they are, none is added (periodic entries |m| < N/2, the Nyquist number zero;
antiperiodic entries |nu| <= (N - 1)/2). Printed as Delta_n / E_line, with E_line the line's (E1) energy on N angles.
Also the line's own energy by M5.73's lab-frame density on 96 lab angles (m5_74_kick.lab_energy), as
(E_lab[line] - E_line) / E_line, and the stop's, (E_lab[X] - E_line) / E_line.

HELD FIXED: the radial grid, the functional and its constants, the wall ring at the line's values, the axis node's
constant lab matrix (carried exactly by the interpolation), the stored fields themselves. Nothing is relaxed.

CODE: m5_74_kick.PG.energy (E1), interp_angles, line_samples, load_line, lab_energy (imported unchanged; their frozen
copies ran the record).

COMMAND (from research/scripts; the run folder defaults to ../checkpoints/m5_74/run):
    python3 -I -B m5_74_angles.py --out ../checkpoints/m5_74/run/after_words/angles.json
"""
import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import m5_74_kick as KK  # noqa: E402

RUNS = ["I_A48_dir+_s2", "I_A48_time+_s2", "I_A48_dir-_s2", "I_B24_dir+_s2", "I_B24_time+_s2", "I_B24_dir-_s2",
        "I_A24_dir+_s2", "I_A24_time+_s2", "I_A24_dir-_s2", "I_A24_dir+_s2_n0", "I_A24_dir-_s2_n0",
        "I_A24_dir+_s2_n7475", "I_A24_time+_s2_n7475", "I_A24_dir+_s1", "I_A24_time+_s1", "II_A24_dir+_s2",
        "II_A24_time+_s2"]


def one(kdir, rid, lines):
    grid = "B" if "_B24_" in rid else "A"
    if grid not in lines:
        lines[grid] = KK.load_line(grid)
    L = lines[grid]
    z = np.load(Path(kdir) / "items" / rid / "end.npz", allow_pickle=False)
    X, X0 = z["X"], z["X0"]
    N = X.shape[1]
    line = KK.line_samples(L["X10"], N)
    pg = KK.PG(L["r"], N, KK.CFG, line)
    E_line = pg.energy(line, need_grad=False)
    out = dict(N=N, E_line=E_line, start={}, stop={})
    for n in (N, 2 * N, 4 * N):
        ln = KK.line_samples(L["X10"], n)
        p2 = pg if n == N else KK.PG(L["r"], n, KK.CFG, ln)
        for key, Y in (("start", X0), ("stop", X)):
            Yn = Y if n == N else KK.interp_angles(pg, Y, n)
            out[key][str(n)] = float(p2.energy(Yn, need_grad=False, X_ref=ln) / E_line)
    out["lab_line_rel"] = float((KK.lab_energy(pg, line) - E_line) / E_line)
    out["lab_stop_rel"] = float((KK.lab_energy(pg, X) - E_line) / E_line)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kdir", default=str(HERE.parent / "checkpoints" / "m5_74" / "run"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines = {}
    res = {}
    for rid in RUNS:
        res[rid] = one(a.kdir, rid, lines)
        r = res[rid]
        print(rid, r["N"], " ".join(f"{k}:{v:+.4e}" for k, v in r["stop"].items()), f"lab {r['lab_stop_rel']:+.4e}",
              flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(note="a read made after the words; no word rests on it", runs=res),
                                      indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
