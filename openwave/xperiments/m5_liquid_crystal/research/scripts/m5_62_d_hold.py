"""M5.62 part D (the plan of M5.60): the one-ring moment along a direction, the moved copies, the hybrid starts and the
synthetic rings, with the fixed-field controls C1 to C6 under --selftest.

The action, the pair moment D' and its regime, the hold and the readers are those of M5.57 (m5_57_hold.py and
m5_56_turn.py, imported unchanged). New here, with x the node position, nu a unit vector and the sums over the inner
nodes (off the faces):

    w = exp(-g12^2 / g0^2),  g0 = 0.2,      D'_nu = sum (x . nu) w / sum w
    dD'_nu/dM = sum_n ((x_n . nu) - D'_nu) / sum w  *  dw_n/dM,    dw/dM = -2 w g12 / g0^2 (e1 e1^T - e2 e2^T)

    moved by b along nu:  M'(x) = M(x - b nu)   (map_coordinates order 3, edge padding, faces reset)
    each half moved toward the mid-plane by b:  M'(x) = M(x + b x^) for x > 0, M(x - b x^) for x < 0, M'(x) = M(x) on x = 0
    synthetic ring of width w:  ring_field of M5.51 on the coordinates scaled by 1/w, plus delta phi phi^T (M5.56)

Controls (plan section 3): C1 to C4 are M5.57's C1 to C4 and C5 is M5.57's C9 (the functions of m5_57_hold.py,
called unchanged); C6 is the response reader: (a) a ring moved along its normal and a pair moved apart, (b) a ring
turned 36 degrees moved along x, (c) a ring with one isotropic node (the failing input of clause (ii)).

Usage:
  python m5_62_d_hold.py --selftest [--only C1 ... C6] [--try N]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_51_action as A  # noqa: E402
import m5_51_reads as RD  # noqa: E402
import m5_56_turn as T  # noqa: E402
import m5_57_hold as H  # noqa: E402

KD = HERE.parent / "checkpoints" / "m5_62" / "d"
CK57 = HERE.parent / "checkpoints" / "m5_57" / "chains"
DELTA = H.DELTA
G0 = H.G0
GRIDS = dict(H1=(12.0, 0.5, 49), H2=(12.0, 0.375, 65), P=(18.0, 0.5, 73), P375=(18.0, 0.375, 97))
RING_R = 2.95


# ----------------------------------------------------------------------------- grids and fields

def axis_of(grid):
    hb, h, N = GRIDS[grid]
    return np.linspace(-hb, hb, N)


def far_of(grid, x):
    """The field the faces hold: the biaxial hedgehog of M5.56 section 10 on the one-ring grids, the far field of
    M5.57 section 1 (two hedgehogs 14 apart) on half-box 18."""
    if grid in ("H1", "H2"):
        return T.seed_bi(x)
    return H.far_field(x)


def load57(name):
    """A stored end of M5.57 (read-only)."""
    rec = json.loads((CK57 / f"{name}.json").read_text())
    z = np.load(CK57 / name / rec["end_file"], allow_pickle=False)
    return np.asarray(z["m6"], float), np.asarray(z["x"], float), rec


def reset_faces(m6, hold6):
    face = T.faces_mask(m6.shape[0])
    return np.where(face[..., None], hold6, m6)


def translate(m6, x, bvec, hold6):
    """The field translated by the vector bvec: M'(x) = M(x - bvec), order 3, edge padding, faces reset."""
    h = x[1] - x[0]
    X = T.mesh(x)
    I = [(X[..., a] - bvec[a] - x[0]) / h for a in range(3)]
    out = np.stack([map_coordinates(m6[..., k], I, order=3, mode="nearest") for k in range(6)], -1)
    return reset_faces(out, hold6)


def halves_toward(m6, x, b, hold6):
    """Each half moved toward the mid-plane by b: a node of the + half takes the field at the point b farther along
    +x, a node of the - half the point b farther along -x; the node plane x = 0 keeps its own value; faces reset."""
    h = x[1] - x[0]
    X = T.mesh(x)
    out = m6.copy()
    for side in (+1, -1):
        sel = X[..., 0] * side > 1e-9
        I = [(X[..., a] + (side * b if a == 0 else 0.0) - x[0]) / h for a in range(3)]
        moved = np.stack([map_coordinates(m6[..., k], I, order=3, mode="nearest") for k in range(6)], -1)
        out[sel] = moved[sel]
    return reset_faces(out, hold6)


def hybrid(plus6, minus6, x, hold6):
    """x > 0 from plus6, x <= 0 from minus6, faces reset."""
    X = T.mesh(x)
    out = np.where((X[..., 0] > 1e-9)[..., None], plus6, minus6)
    return reset_faces(out, hold6)


# ----------------------------------------------------------------------------- the one-ring moment along nu

def dprime_nu(m6, x, nu, grad=False, g0=G0, eig=None):
    """D'_nu over the inner nodes, its weight in node-equivalents, and with grad its gradient over the six components
    (faces zero). With nu = x this is dprime(one=True) of m5_57_hold.py."""
    nu = np.asarray(nu, float) / np.linalg.norm(nu)
    inner = ~T.faces_mask(len(x))
    X = T.mesh(x)
    w_, V = T.eigs(m6) if eig is None else eig
    g12 = w_[..., 0] - w_[..., 1]
    wt = np.exp(-g12 * g12 / (g0 * g0))
    a = X @ nu
    W = wt[inner].sum()
    D = float((a * wt)[inner].sum() / W)
    out = dict(value=D, D_nu=D, W=float(W))
    if grad:
        coef = np.zeros(wt.shape)
        coef[inner] = ((a - D) / W)[inner]
        e1 = V[..., :, 0]
        e2 = V[..., :, 1]
        P = np.einsum("...i,...j->...ij", e1, e1) - np.einsum("...i,...j->...ij", e2, e2)
        dw = (-2.0 * wt * g12 / (g0 * g0))[..., None, None] * P
        out["grad"] = A.grad_to6(coef[..., None, None] * dw) * inner[..., None]
    return out


class Held(H.Held):
    """M5.57's hold with one more form: 'nu', the one-ring moment D'_nu along a fixed unit vector nu."""

    def __init__(self, mod, x, target=None, mu=None, form="pair", nu=None):
        super().__init__(mod, x, target, mu, form)
        self.nu = None if nu is None else np.asarray(nu, float) / np.linalg.norm(nu)

    def evaluate(self, m6, need_grad=True):
        if self.form != "nu" or not self.held:
            return super().evaluate(m6, need_grad)
        p = self.mod.evaluate(m6, need_grad=need_grad)
        out = dict(U=p["U"], U4=p["U4"], UV=p["UV"], ULV=p["ULV"], E=p["U"])
        N = len(self.x)
        dp = dprime_nu(np.asarray(m6).reshape(N, N, N, 6), self.x, self.nu, grad=need_grad)
        Dv = dp["value"]
        f = self.mu * (self.target - Dv)
        out.update(Dprime=Dv, f=f, hold_energy=0.5 * self.mu * (Dv - self.target) ** 2)
        out["E"] = p["U"] + out["hold_energy"]
        if need_grad:
            out["grad"] = p["grad"] - f * dp["grad"]
            out["F"] = float(np.abs(f * dp["grad"]).max() / self.h ** 3)
        return out


def axis_snap(nu):
    """The free ring's fitted normal, replaced by the nearest box axis when within 1 degree of it (plan section 1);
    a snapped axis is taken with its positive sign."""
    nu = np.asarray(nu, float) / np.linalg.norm(nu)
    for i in range(3):
        if RD.angle(nu, np.eye(3)[i]) <= 1.0:
            return np.eye(3)[i].copy(), True
    return nu, False


# ----------------------------------------------------------------------------- synthetic rings

def syn_ring(x, c=(0.0, 0.0, 0.0), nu=(1.0, 0, 0), R=RING_R, width=1.0, delta=DELTA):
    """ring_field of M5.51 evaluated on coordinates scaled by 1/width, plus the delta term of M5.56's constructed_pair."""
    nu = np.asarray(nu, float) / np.linalg.norm(nu)
    c = np.asarray(c, float)
    r6 = RD.ring_field(x / width, R / width, list(nu), None, c=tuple(c / width))
    if delta:
        X = T.mesh(x)
        Y = X - c
        zt = Y @ nu
        rp = Y - zt[..., None] * nu
        ph = np.cross(nu, rp) / np.maximum(np.linalg.norm(rp, axis=-1), 1e-300)[..., None]
        r6 = A.to6(A.from6(r6) + delta * np.einsum("...i,...j->...ij", ph, ph))
    return r6


def syn_pair(x, centers, nu=(1.0, 0, 0), R=RING_R, width=1.0, delta=DELTA):
    """Two synthetic rings, each node taking the ring whose center is nearer (M5.56's constructed_pair)."""
    X = T.mesh(x)
    f0 = syn_ring(x, centers[0], nu, R, width, delta)
    f1 = syn_ring(x, centers[1], nu, R, width, delta)
    d0 = np.linalg.norm(X - np.asarray(centers[0]), axis=-1)
    d1 = np.linalg.norm(X - np.asarray(centers[1]), axis=-1)
    return np.where((d0 <= d1)[..., None], f0, f1)


def ring_fit(m6, x):
    """The fitted circle of one ring as the two-ring reader of M5.56 section 2 fits each ring (plan section 1): the
    components of {g12 < 0.5, r < 0.93 L} of at least 4 nodes, each fitted by two meridian passes; the ring is the fit
    of the largest component (None when the reader fits none)."""
    tr = T.two_ring_reader(m6, x)
    if not tr["rings"]:
        return None
    rg = max(tr["rings"], key=lambda q: q["nodes"])
    return dict(c=np.asarray(rg["c"], float), nu=np.asarray(rg["nu"], float), RL=float(rg["RL"]), regime=bool(rg["regime"]),
                components=tr["components"], word=tr["word"])


# ----------------------------------------------------------------------------- C6, the response reader

def _c6a_ring(grid):
    x = axis_of(grid)
    h = x[1] - x[0]
    rows = []
    for k in range(17):
        c = k * h / 8
        m6 = syn_ring(x, (c, 0, 0), (1.0, 0, 0))
        fit = ring_fit(m6, x)
        d = dprime_nu(m6, x, (1.0, 0, 0))["value"]
        rows.append(dict(c=c, k=k, fit_c=fit["c"].tolist(), fit_RL=fit["RL"], fit_err=float(abs(fit["c"][0] - c)),
                         transverse=float(np.hypot(fit["c"][1], fit["c"][2])), D1=d, D1_err=float(abs(d - c))))
    nodes = [r for r in rows if r["k"] % 4 == 0]
    gam = [(b["fit_c"][0] - a["fit_c"][0]) / (b["D1"] - a["D1"]) for a, b in zip(nodes[:-1], nodes[1:])]
    slopes = [(b["D1"] - a["D1"]) / (b["c"] - a["c"]) for a, b in zip(rows[:-1], rows[1:])]
    steps = [b["fit_c"][0] - a["fit_c"][0] for a, b in zip(rows[:-1], rows[1:])]
    ok = bool(all(r["fit_err"] <= 0.01 and r["transverse"] < 1e-6 for r in rows) and all(r["D1_err"] <= 1e-3 for r in nodes)
              and all(abs(g - 1) <= 0.02 for g in gam))
    return dict(grid=grid, h=h, rows=rows, gains_between_multiples_of_half_h=gam, slopes_dD1_dc=dict(min=min(slopes), max=max(slopes), all=slopes),
                fitted_steps=dict(min=min(steps), max=max(steps)), passed=ok)


def _c6a_pair():
    x = axis_of("P")
    rows = []
    for k in range(9):
        s = 20.0 + 0.125 * k
        m6 = syn_pair(x, [(s / 2, 0, 0), (-s / 2, 0, 0)])
        tr = T.two_ring_reader(m6, x)
        dp = H.dprime(m6, x)
        rows.append(dict(s=s, word=tr["word"], fit_s=tr.get("separation"), err=None if tr.get("separation") is None else float(abs(tr["separation"] - s)),
                         Dprime=dp["D"]))
    ok = bool(all(r["word"] == "TWO RINGS" and r["err"] is not None and r["err"] <= 0.01 for r in rows))
    steps = [b["fit_s"] - a["fit_s"] for a, b in zip(rows[:-1], rows[1:])] if ok else []
    gam = [(b["fit_s"] - a["fit_s"]) / (b["Dprime"] - a["Dprime"]) for a, b in zip(rows[:-1], rows[1:])] if ok else []
    return dict(grid="P", rows=rows, fitted_steps=dict(min=min(steps), max=max(steps)) if steps else None,
                gains_descriptor=gam, passed=ok)


def _c6b(grid, g0=G0):
    x = axis_of(grid)
    h = x[1] - x[0]
    th = np.radians(36.0)
    nu = (np.cos(th), np.sin(th), 0.0)
    rows = []
    for k in range(9):
        c = k * h / 4
        m6 = syn_ring(x, (c, 0, 0), nu)
        fit = ring_fit(m6, x)
        d = dprime_nu(m6, x, (1.0, 0, 0), g0=g0)["value"]
        ang = RD.angle(fit["nu"], [1.0, 0, 0])
        rows.append(dict(c_x=c, D1=d, D1_err=float(abs(d - c)), fit_c=fit["c"].tolist(), fit_err=float(np.linalg.norm(fit["c"] - [c, 0, 0])),
                         normal_deg_from_x=ang))
    ok = bool(all(r["D1_err"] <= 0.06 and abs(r["normal_deg_from_x"] - 36.0) <= 0.1 for r in rows))
    return dict(grid=grid, g0=g0, rows=rows, worst_D1_err=max(r["D1_err"] for r in rows), passed=ok)


def _c6c():
    x = axis_of("H1")
    h = x[1] - x[0]
    ic = (len(x) - 1) // 2
    m0 = syn_ring(x, (0, 0, 0), (1.0, 0, 0))
    f0 = ring_fit(m0, x)
    d0 = dprime_nu(m0, x, (1.0, 0, 0))["value"]
    rows = []
    for px in (7.0, 8.0, 9.0):
        m6 = m0.copy()
        m6[ic + int(round(px / h)), ic, ic] = A.to6((1 + DELTA) / 3 * np.eye(3))
        f = ring_fit(m6, x)
        d = dprime_nu(m6, x, (1.0, 0, 0))["value"]
        g = (f["c"][0] - f0["c"][0]) / (d - d0)
        rows.append(dict(node=[px, 0, 0], D1=d, dD1=d - d0, fit_c=f["c"].tolist(), gain=float(g)))
    ok = bool(all(abs(r["gain"]) <= 0.01 for r in rows))
    return dict(grid="H1", free=dict(D1=d0, fit_c=f0["c"].tolist()), rows=rows, passed=ok)


def control_c6():
    a = [_c6a_ring("H1"), _c6a_ring("H2")]
    ap = _c6a_pair()
    b = [_c6b("H1"), _c6b("H2")]
    c = _c6c()
    fail = [_c6b("H1", g0=0.1), _c6b("H2", g0=0.1)]
    ok = bool(all(r["passed"] for r in a) and ap["passed"] and all(r["passed"] for r in b) and c["passed"])
    return dict(control="C6 the response reader", passed=ok, a_ring=a, a_pair=ap, b=b, c=c,
                failing_inputs=[dict(input="(b) at g0 = 0.1", grid=r["grid"], worst_D1_err=r["worst_D1_err"], fails_as_planned=bool(not r["passed"]))
                                for r in fail] + [dict(input="(c) itself, a reader that returned the moment's motion as the line's would read gain 1",
                                                       gains=[r["gain"] for r in c["rows"]], fails_as_planned=bool(c["passed"]))])


def control_c5():
    """C5 of this plan = M5.57's C9 (M5.56's C6 and C17 pair part), unchanged."""
    return H.control_c9()


def write_control(name, res, tryn):
    KD.mkdir(parents=True, exist_ok=True)
    f = KD / f"control_{name}_try{tryn}.json"
    f.write_text(json.dumps(res, indent=1, default=T._jsonable) + "\n")
    print(f"{name}: {'MET' if res['passed'] else 'NOT MET'} -> {f.name}", flush=True)
    return res["passed"]


def selftest(tryn, only=None):
    jobs = [("C1", H.control_c1), ("C2", H.control_c2), ("C3", H.control_c3), ("C4", H.control_c4), ("C5", control_c5), ("C6", control_c6)]
    out = {}
    for nm, fn in jobs:
        if only and nm not in only:
            continue
        t0 = time.time()
        res = fn()
        res["seconds"] = time.time() - t0
        out[nm] = write_control(nm, res, tryn)
    (KD / f"controls_try{tryn}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--try", dest="tryn", type=int, default=1)
    a = ap.parse_args()
    if not a.selftest:
        ap.print_help()
        return
    r = selftest(a.tryn, a.only)
    sys.exit(0 if all(r.values()) else 1)


if __name__ == "__main__":
    main()
