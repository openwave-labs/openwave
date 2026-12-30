"""M12.2, the maintainers' recomputation: a separate implementation of the eleven-stage step.

Written from the equations of the task page (tasks/m12_2_task_details.md) by an AI agent working for
the maintainers. The column order of the input table and the layout of the stored arrays are the
author's storage format.
Each axis stage is advanced by Hermitian diagonalization of every cyclic line matrix, and the
integrated current is taken analytically from the eigen-decomposition: no FFT and no Taylor series.
Nothing of the author's code is imported or run.

Two modes:

  python3 m12_2_maintainer_recompute.py --out own.json
      Rebuild the four input cases from the recipe of section 3 (the digests must match the page),
      run our map and print the readouts of sections 5 and 6 for D4, D5, C4 and C5.

  python3 m12_2_maintainer_recompute.py --record <results>/work/m12-primary --out record.json
      Also read the author's stored arrays as data (NPZ members, allow_pickle=False) and report
      (1) the distance of every stored state from our map, the twelve snapshots of each faulted
      step included, (2) the readouts of the plan recomputed from the stored arrays with the
      functions of this file, set beside every number of the author's stored summary, (3) the
      verdict of section 7 from those readouts by our own reading of the rules, with the 22
      receipts of the author's summary read as stored, and (4) what ten single edits of copies of
      the stored arrays do to those readouts.

<results> is the folder openwave/m12_2/results of fiedorowiczsz-eng/torus-physics at commit
82168197286da0a1f4623cf31c9b045d98e5d1d8. Reproduction route and the recorded output:
findings/m12_2_maintainer_review.md section 7 and data/m12_2_maintainer_recompute.json.
"""

import argparse
import copy
import hashlib
import json
import math
import os

import numpy as np

H = {6: 1.0 / 40, 12: 1.0 / 80, 24: 1.0 / 160}
STAGES = ["entry", "P", "B", "X", "Y", "Z", "S", "Z", "Y", "X", "B", "P"]
ORDER = ["PASS", "INCONCLUSIVE", "FAIL", "INVALID"]
VISITS = [0, 1, 2, 2, 1, 0]

KAPPA = LAM = Q = 0.5
GRIDS = {"D4": (4, 5, 6), "D5": (5, 6, 7), "C4": (4, 5, 6), "C5": (5, 6, 7)}
COLS = ["u0", "v0", "u1", "v1", "ax", "ay", "az", "ex", "ey", "ez", "chi"]
HEADER = "case,x,y,z," + ",".join(COLS)
PINS = {
    "D4": "42bfb0dfc7c2639faaeca67393e47abe28336d05daa9dcd9d3ab3dc096807c12",
    "D5": "830d64fd5d4227bbf427182887c22ee7d22064bdc6ac901b65ae6aea56035378",
    "C4": "205640e07ba63f5b1bd620ea95e92f6ef896e8dffef85aeefaadee27f972c49a",
    "C5": "51153b2ffc977a7685977a6cece2dd1fa63e9277827d4a9547482c53b38b9296",
}


def word(tag, x, y, z, f):
    d = hashlib.sha256(f"M12-3D-v1/{tag}/{x}/{y}/{z}/{f}".encode("ascii")).digest()[0]
    return 2 * (d % 32) - 31


def build(tag):
    """Integers of the recipe, the CSV digest, and the decoded binary64 fields."""
    shape = GRIDS[tag]
    V = shape[0] * shape[1] * shape[2]
    w = {f: np.zeros(shape, dtype=object) for f in COLS}
    for x in range(shape[0]):
        for y in range(shape[1]):
            for z in range(shape[2]):
                for f in COLS:
                    w[f][x, y, z] = word(tag, x, y, z, f)
    s = w["u0"] ** 2 + w["v0"] ** 2 + w["u1"] ** 2 + w["v1"] ** 2
    M = [V * s]
    for a in range(3):
        tot = M[a].sum(axis=a, keepdims=True)
        n = shape[a]
        assert all(int(t) % n == 0 for t in tot.ravel()), "line average is not an integer"
        M.append(np.broadcast_to(tot // n, shape).copy())
    e = {}
    for a, f in enumerate(["ex", "ey", "ez"]):
        idx = [slice(None)] * 3
        idx[a] = slice(0, 1)
        w0 = np.broadcast_to(w[f][tuple(idx)], shape)
        e[f] = 128 * V * w0 + np.cumsum(M[a] - M[a + 1], axis=a)
    lines = [HEADER]
    for x in range(shape[0]):
        for y in range(shape[1]):
            for z in range(shape[2]):
                vals = (
                    [w[f][x, y, z] for f in COLS[:7]]
                    + [e[f][x, y, z] for f in ("ex", "ey", "ez")]
                    + [w["chi"][x, y, z]]
                )
                lines.append(",".join([tag, str(x), str(y), str(z)] + [str(int(v)) for v in vals]))
    digest = hashlib.sha256(("\n".join(lines) + "\n").encode("ascii")).hexdigest()
    zf = np.empty((2,) + shape, dtype=np.complex128)
    for c in range(2):
        zf[c] = (w[f"u{c}"].astype(np.float64) + 1j * w[f"v{c}"].astype(np.float64)) / 128.0
    A = np.stack([w[f].astype(np.float64) / 64.0 for f in ("ax", "ay", "az")])
    E = np.stack(
        [
            np.array([[[int(v) / (32768 * V) for v in row] for row in pl] for pl in e[f]])
            for f in ("ex", "ey", "ez")
        ]
    )
    chi = w["chi"].astype(np.float64) / 32.0
    rho_bar = int(s.sum()) / (16384 * V)
    # integer Gauss identity before rounding: sum_a D^-_a e_a = V s - sum s
    div = sum(e[f] - np.roll(e[f], 1, axis=a) for a, f in enumerate(("ex", "ey", "ez")))
    gauss_int = bool(np.all(div == V * s - int(s.sum())))
    return dict(
        tag=tag,
        shape=shape,
        V=V,
        z=zf,
        A=A,
        E=E,
        chi=chi,
        rho_bar=rho_bar,
        digest=digest,
        gauss_int=gauss_int,
    )


def dplus(f, a):
    return np.roll(f, -1, axis=a) - f


def dminus(f, a):
    return f - np.roll(f, 1, axis=a)


def plaq(A):
    return {(a, b): dplus(A[b], a) - dplus(A[a], b) for a in range(3) for b in range(3) if a != b}


def force(A):
    F = plaq(A)
    return np.stack([sum(dminus(F[(a, b)], b) for b in range(3) if b != a) for a in range(3)])


def density(z):
    return (z.real**2 + z.imag**2).sum(axis=0)


def gauss(z, E, rho_bar):
    return sum(dminus(E[a], a) for a in range(3)) - Q * (density(z) - rho_bar)


def norm(z):
    return math.fsum(density(z).ravel().tolist())


def energy(z, A, E):
    F = plaq(A)
    terms = [0.5 * math.fsum((E**2).ravel().tolist())]
    terms.append(
        0.5
        * math.fsum(
            sum((F[(a, b)] ** 2) for a in range(3) for b in range(a + 1, 3)).ravel().tolist()
        )
    )
    hop = 0.0
    for a in range(3):
        U = np.exp(1j * Q * A[a])
        diff = np.roll(z, -1, axis=a + 1) - U[None] * z
        hop += math.fsum((diff.real**2 + diff.imag**2).ravel().tolist())
    terms.append(KAPPA * hop)
    terms.append(0.5 * LAM * math.fsum((density(z) ** 2).ravel().tolist()))
    return math.fsum(terms)


def axis_flow(z, A, a, tau):
    """z <- exp(-i tau L_a) z on every line of axis a, and Q_a = int_0^tau j_a dt."""
    shape = A[a].shape
    n = shape[a]
    zl = np.moveaxis(z, a + 1, -1).copy()  # (2, m1, m2, n)
    Al = np.moveaxis(A[a], a, -1)  # (m1, m2, n)
    Qa = np.zeros(Al.shape)
    idx = np.arange(n)
    for i in range(Al.shape[0]):
        for j in range(Al.shape[1]):
            U = np.exp(1j * Q * Al[i, j])
            L = np.zeros((n, n), dtype=np.complex128)
            L[idx, idx] = 2 * KAPPA
            L[idx, (idx + 1) % n] += -KAPPA * np.conj(U)
            L[(idx + 1) % n, idx] += -KAPPA * U
            lam, W = np.linalg.eigh(L)
            om = lam[:, None] - lam[None, :]  # lam_m - lam_n
            with np.errstate(divide="ignore", invalid="ignore"):
                I = np.where(np.abs(om) < 1e-300, tau, np.expm1(1j * om * tau) / (1j * om))
            q = np.zeros(n)
            for c in range(2):
                coef = W.conj().T @ zl[c, i, j]
                P = W * coef[None, :]  # P[r, m] = W[r, m] c_m
                Pn = np.roll(P, -1, axis=0)  # site r+1
                # int z_r(t)^* U_r^* z_{r+1}(t) dt = sum_{m,n} conj(P[r,m]) Pn[r,n] conj(U_r) I[m,n]
                val = np.einsum("rm,rn,mn->r", P.conj(), Pn, I) * np.conj(U)
                q += 2 * KAPPA * val.imag
                zl[c, i, j] = W @ (np.exp(-1j * lam * tau) * coef)
            Qa[i, j] = q
    return np.moveaxis(zl, -1, a + 1), np.moveaxis(Qa, -1, a)


def step(z, A, E, h, fault=None, trace=None, rec=None):
    """One step P B X Y Z S Z Y X B P. fault in {None,'B','BS','X','Y','Z','S2','P'}."""
    tau = h / 2
    z, A, E = z.copy(), A.copy(), E.copy()

    def snap(name):
        if trace is not None:
            trace.append((name, z.copy(), A.copy(), E.copy()))

    snap("entry")
    A = A - tau * E
    snap("P1")
    b = force(A)
    if rec is not None:
        rec["b_mid"] = b.copy()
        rec["A_mid"] = A.copy()
        rec["Q"] = []
    k1 = {None: 1.0, "B": -1.0, "BS": 0.5}.get(fault, 1.0)
    k2 = {None: 1.0, "B": -1.0, "BS": 1.5}.get(fault, 1.0)
    E = E + k1 * tau * b
    snap("B1")
    for visit, order in enumerate(((0, 1, 2), (2, 1, 0))):
        for a in order:
            z, Qa = axis_flow(z, A, a, tau)
            sign = -1.0
            if visit == 0 and fault == "XYZ"[a]:
                sign = +1.0
            E = E.copy()
            E[a] = E[a] + sign * Q * Qa
            if rec is not None:
                rec["Q"].append((a, Qa.copy()))
            snap("XYZ"[a] + str(visit + 1))
        if visit == 0:
            rho = density(z)
            ph = np.exp(-1j * h * LAM * rho)
            z = z.copy()
            if fault == "S2":
                z[0] = z[0] * ph
            else:
                z = z * ph[None]
            snap("S")
    E = E + k2 * tau * force(A)
    snap("B2")
    if fault != "P":
        A = A - tau * E
    snap("P2")
    return z, A, E


def dist(v, w):
    vals = [float(np.abs(v[i] - w[i]).max()) for i in range(3)]
    return float("nan") if any(math.isnan(x) for x in vals) else max(vals)


def gauge(z, A, E, chi):
    return (np.exp(1j * Q * chi)[None] * z, A + np.stack([dplus(chi, a) for a in range(3)]), E)


def trajectory(z, A, E, h, m):
    out = [(z, A, E)]
    for _ in range(m):
        out.append(step(*out[-1], h))
    return out


def peak(a):
    return float(np.abs(a).max())


def own_scalars(tag):
    inp = build(tag)
    z0, A0, E0, chi, rb = inp["z"], inp["A"], inp["E"], inp["chi"], inp["rho_bar"]
    out = dict(digest_ok=inp["digest"] == PINS[tag], gauss_int=inp["gauss_int"], V=inp["V"])
    H0, N0 = energy(z0, A0, E0), norm(z0)
    out["elig"] = dict(
        H0=H0,
        N0=N0,
        gauss0=peak(gauss(z0, E0, rb)),
        amplitude=min(peak(z0[c]) for c in range(2)),
        gauge_gradient=min(peak(dplus(chi, a)) for a in range(3)),
    )
    # first coarse step, traced
    h = 1.0 / 40
    tr, rec = [], {}
    z1, A1, E1 = step(z0, A0, E0, h, trace=tr, rec=rec)
    names = [t[0] for t in tr]
    F = plaq(rec["A_mid"])
    out["elig"]["flux"] = min(peak(F[(a, b)]) for a in range(3) for b in range(a + 1, 3))
    out["elig"]["force"] = min(peak(rec["b_mid"][a]) for a in range(3))
    out["force_max"] = peak(rec["b_mid"])
    pshift, kick, matter = [], [], []
    for i in range(1, len(tr)):
        nm = names[i]
        dz, dA, dE = tr[i][1] - tr[i - 1][1], tr[i][2] - tr[i - 1][2], tr[i][3] - tr[i - 1][3]
        if nm in ("P1", "P2"):
            pshift += [peak(dA[a]) for a in range(3)]
        if nm[0] in "XYZ" and nm != "S":
            a = "XYZ".index(nm[0])
            kick.append(peak(dE[a]))
            matter += [peak(dz[c]) for c in range(2)]
        if nm == "S":
            matter += [peak(dz[c]) for c in range(2)]
    out["elig"].update(p_shift=min(pshift), axis_kick=min(kick), matter_change=min(matter))
    out["stage_names"] = names
    K = (h / 2) * rec["b_mid"]
    iB1, iB2 = names.index("B1"), names.index("B2")
    out["clean_B"] = dict(
        b1=peak(tr[iB1][3] - tr[iB1 - 1][3] - K), b2=peak(tr[iB2][3] - tr[iB2 - 1][3] - K)
    )

    # faults on the first coarse step
    faults = {}
    zb, Ab, Eb = step(z0, A0, E0, h, fault="B")
    faults["B"] = dict(
        gap=peak(Eb - E1),
        residual=peak((Eb - E1) - (-2 * h * rec["b_mid"])),
        gauss=peak(gauss(zb, Eb, rb)),
    )
    trs = []
    zs, As, Es = step(z0, A0, E0, h, fault="BS", trace=trs)
    d1 = trs[iB1][3] - trs[iB1 - 1][3]
    d2 = trs[iB2][3] - trs[iB2 - 1][3]
    c1 = tr[iB1][3] - tr[iB1 - 1][3]
    c2 = tr[iB2][3] - tr[iB2 - 1][3]
    faults["BS"] = dict(
        b1_gap=peak(d1 - K),
        b2_gap=peak(d2 - K),
        b1_residual=peak((d1 - c1) + K / 2),
        b2_residual=peak((d2 - c2) - K / 2),
        endpoint=dist((zs, As, Es), (z1, A1, E1)),
    )
    firstQ = {a: Qa for a, Qa in rec["Q"][:3]}
    for a, nm in enumerate("XYZ"):
        zm, Am, Em = step(z0, A0, E0, h, fault=nm)
        faults[nm] = dict(
            gap=peak(Em[a] - E1[a]),
            residual=peak((Em - E1)[a] - 2 * Q * firstQ[a]),
            other=max(peak((Em - E1)[b]) for b in range(3) if b != a),
        )
    zm, Am, Em = step(z0, A0, E0, h, fault="S2")
    faults["S2"] = dict(gap=peak(zm[1] - z1[1]))
    zm, Am, Em = step(z0, A0, E0, h, fault="P")
    faults["P"] = dict(gap=peak(Am - A1))
    out["faults"] = faults

    # trajectories
    levels, ends = {}, {}
    zg, Ag, Eg = gauge(z0, A0, E0, chi)
    for m in (6, 12, 24):
        h = H[m]
        traj = trajectory(z0, A0, E0, h, m)
        tg = trajectory(zg, Ag, Eg, h, m)
        back = step(*traj[1], -h)
        levels[str(m)] = dict(
            energy=abs(energy(*traj[-1]) / H0 - 1.0),
            gauss=max(peak(gauss(s[0], s[2], rb)) for s in traj),
            norm=max(abs(norm(s[0]) / N0 - 1.0) for s in traj),
            reverse=dist(back, traj[0]),
            gauge=max(dist(tg[n], gauge(*traj[n], chi)) for n in range(m + 1)),
        )
        ends[m] = traj[-1]
    out["levels"] = levels
    out["state_diff"] = {"6": dist(ends[6], ends[12]), "12": dist(ends[12], ends[24])}
    e = [levels[str(m)]["energy"] for m in (6, 12, 24)]
    out["ratios"] = dict(
        e6_e12=e[0] / e[1],
        e12_e24=e[1] / e[2],
        d6_d12=out["state_diff"]["6"] / out["state_diff"]["12"],
    )
    return out


def load(W, fam, tag, name):
    with np.load(
        os.path.join(W, "record", "raw", fam, tag, name + ".npz"), allow_pickle=False
    ) as d:
        return {k: d[k] for k in d.files}


def st(d, i, pre=""):
    """Stored snapshot i as (z, A, E) in the layout of this file (component axis first)."""
    return (
        np.moveaxis(d[pre + "z"][i], -1, 0),
        np.moveaxis(d[pre + "A"][i], -1, 0),
        np.moveaxis(d[pre + "E"][i], -1, 0),
    )


def st1(d, pre):
    return (
        np.moveaxis(d[pre + "z"], -1, 0),
        np.moveaxis(d[pre + "A"], -1, 0),
        np.moveaxis(d[pre + "E"], -1, 0),
    )


def rate(x, y):
    if not (math.isfinite(x) and math.isfinite(y)):
        return "INVALID"
    if y > 1e-11:
        r = x / y
        if not math.isfinite(r):
            return "INVALID"
        return "PASS" if 3.5 <= r <= 4.5 else "FAIL"
    return "FAIL" if x > 4.5e-11 else "INCONCLUSIVE"


def readouts(tag, C, R12, R16, MUT, chi, rb):
    """Sections 5.1, 5.2, 5.3 and 6 from the stored arrays, with the functions of this file."""
    out = dict(levels={}, elig={}, faults={})
    z0, A0, E0 = st(C[6], 0)
    H0, N0 = energy(z0, A0, E0), norm(z0)
    ends, rends = {}, {}
    refgap = refgauss = refnorm = 0.0
    for m in (6, 12, 24):
        c, r, r16, h = C[m], R12[m], R16[m], H[m]
        cs = [st(c, n) for n in range(m + 1)]
        rs = [st(r, n) for n in range(m + 1)]
        r6 = [st(r16, n) for n in range(m + 1)]
        gs = [st(c, n, "gauge_") for n in range(m + 1)]
        tc = [st(c, i, "trace_") for i in range(12)]
        trr = [st(r, i, "trace_") for i in range(12)]
        K = (h / 2) * force(trr[1][1])  # own force on the stored potential after the first P
        d1 = np.moveaxis(c["B_after"][0] - c["B_before"][0], -1, 0)
        d2 = np.moveaxis(c["B_after"][1] - c["B_before"][1], -1, 0)
        Nr0 = norm(rs[0][0])
        lv = dict(
            first=dist(cs[1], rs[1]),
            stages=max(dist(tc[i], trr[i]) for i in range(1, 12)),
            b1=peak(d1 - K),
            b2=peak(d2 - K),
            track=max(dist(cs[n], rs[n]) for n in range(m + 1)),
            reverse=dist(st1(c, "return_"), cs[0]),
            gauge=max(dist(gs[n], gauge(*cs[n], chi)) for n in range(m + 1)),
            gauss=max(peak(gauss(s[0], s[2], rb)) for s in cs),
            norm=max(abs(norm(s[0]) / N0 - 1.0) for s in cs),
            gauge0=dist(gs[0], gauge(*cs[0], chi)),
            energy=abs(energy(*cs[-1]) / H0 - 1.0),
            ref_energy=abs(energy(*rs[-1]) / energy(*rs[0]) - 1.0),
            trace_exit_equals_ordinary=bool(
                all(np.array_equal(tc[11][i], cs[1][i]) for i in range(3))
            ),
            trace_B_copies=bool(
                np.array_equal(c["B_before"][0], c["trace_E"][1])
                and np.array_equal(c["B_after"][0], c["trace_E"][2])
                and np.array_equal(c["B_before"][1], c["trace_E"][9])
                and np.array_equal(c["B_after"][1], c["trace_E"][10])
            ),
            starts_equal=bool(
                all(
                    np.array_equal(cs[0][i], rs[0][i]) and np.array_equal(cs[0][i], r6[0][i])
                    for i in range(3)
                )
            ),
            snapshots=[len(c["z"]), len(r["z"]), len(r16["z"]), len(c["gauge_z"])],
        )
        out["levels"][str(m)] = lv
        refgap = max(refgap, max(dist(rs[n], r6[n]) for n in range(m + 1)))
        refgauss = max(refgauss, max(peak(gauss(s[0], s[2], rb)) for s in rs + r6))
        refnorm = max(refnorm, max(abs(norm(s[0]) / Nr0 - 1.0) for s in rs + r6))
        ends[m], rends[m] = cs[-1], rs[-1]
    out["state_diff"] = {"6": dist(ends[6], ends[12]), "12": dist(ends[12], ends[24])}
    out["ref_state_diff"] = {"6": dist(rends[6], rends[12]), "12": dist(rends[12], rends[24])}
    # eligibility, first coarse R12 step
    tr = [st(R12[6], i, "trace_") for i in range(12)]
    names = [str(s) for s in R12[6]["stages"]]
    F = plaq(tr[1][1])
    pshift, kick, matter = [], [], []
    visit_axes = [int(a) for a in R12[6]["axes"]]
    k = 0
    for i in range(1, 12):
        dz, dA, dE = tr[i][0] - tr[i - 1][0], tr[i][1] - tr[i - 1][1], tr[i][2] - tr[i - 1][2]
        if names[i] == "P":
            pshift += [peak(dA[a]) for a in range(3)]
        elif names[i] in "XYZ":
            a = "XYZ".index(names[i])
            assert visit_axes[k] == a
            k += 1
            kick.append(peak(dE[a]))
            matter += [peak(dz[c]) for c in range(2)]
        elif names[i] == "S":
            matter += [peak(dz[c]) for c in range(2)]
    out["elig"] = dict(
        H0=H0,
        N0=N0,
        gauss0=peak(gauss(z0, E0, rb)),
        amplitude=min(peak(z0[c]) for c in range(2)),
        gauge_gradient=min(peak(dplus(chi, a)) for a in range(3)),
        flux=min(peak(F[(a, b)]) for a in range(3) for b in range(a + 1, 3)),
        force=min(peak(force(tr[1][1])[a]) for a in range(3)),
        p_shift=min(pshift),
        axis_kick=min(kick),
        matter_change=min(matter),
        reference_gap=refgap,
        reference_gauss=refgauss,
        reference_norm=refnorm,
    )
    # faults, first coarse step
    h = H[6]
    c, r = C[6], R12[6]
    c1, r1 = st(c, 1), st(r, 1)
    bmid = force(tr[1][1])
    K = (h / 2) * bmid
    Qref = np.asarray(r["Q"])  # six visits, the reference's signed integrated currents
    f = {}
    b = st(MUT["B"], 1)
    f["B"] = dict(
        gap=peak(b[2] - r1[2]),
        residual=peak((b[2] - c1[2]) + 2 * h * bmid),
        gauss=peak(gauss(b[0], b[2], rb)),
    )
    for a, nm in enumerate("XYZ"):
        x = st(MUT[nm], 1)
        f[nm] = dict(
            gap=peak(x[2][a] - r1[2][a]), residual=peak((x[2] - c1[2])[a] - 2 * Q * Qref[a])
        )
    f["S2"] = dict(gap=peak(st(MUT["S2"], 1)[0][1] - r1[0][1]))
    f["P"] = dict(gap=peak(st(MUT["P"], 1)[1] - r1[1]))
    bs = MUT["BS"]
    cb = [np.moveaxis(c["B_after"][i] - c["B_before"][i], -1, 0) for i in range(2)]
    mb = [np.moveaxis(bs["B_after"][i] - bs["B_before"][i], -1, 0) for i in range(2)]
    f["BS"] = dict(
        b1_gap=peak(mb[0] - K),
        b2_gap=peak(mb[1] - K),
        b1_residual=peak((mb[0] - cb[0]) + K / 2),
        b2_residual=peak((mb[1] - cb[1]) - K / 2),
        endpoint=dist(st(bs, 1), c1),
        reference=dist(st(bs, 1), r1),
    )
    out["faults"] = f
    out["fault_traces_equal"] = {
        k: bool(all(np.array_equal(st(v, 11, "trace_")[i], st(v, 1)[i]) for i in range(3)))
        for k, v in MUT.items()
    }
    return out


def record_checks(tag, C, R12, R16, MUT, inp):
    """What section 7 asks of the record before any number.

    Finite arrays; types and shapes of the field arrays; the labels of every file (case, step size,
    step indices, degree, fault name, background density); the stage order of every traced file;
    every stored start and every trace entry equal to the decoded inputs; the copies of E around
    each B stage equal to the trace, for the candidate and for the seven faults.
    """
    grid = GRIDS[tag]
    start = (inp["z"], inp["A"], inp["E"])
    finite = layout = labels = order = starts = copies = True
    files = [(C[m], "C", m) for m in C] + [(R12[m], "R12", m) for m in R12]
    files += [(R16[m], "R16", m) for m in R16] + [(v, k, 6) for k, v in MUT.items()]
    for d, kind, m in files:
        for k, a in d.items():
            if a.dtype.kind in "fc":
                finite &= bool(np.isfinite(a).all())
                if k == "Q":
                    layout &= a.dtype == np.float64 and a.shape == (6,) + grid
                elif k == "chi":
                    layout &= a.dtype == np.float64 and a.shape == grid
                elif a.ndim >= 4:
                    last = 2 if k.endswith("z") else 3
                    layout &= a.dtype == (np.complex128 if k.endswith("z") else np.float64)
                    layout &= a.shape[-4:-1] == grid and a.shape[-1] == last
        count = 2 if kind in MUT else m + 1
        labels &= (
            str(d["tag"]) == tag
            and float(d["h"]) == H[m]
            and float(d["rho_bar"]) == inp["rho_bar"]
        )
        labels &= [int(x) for x in d["n"]] == list(range(count)) and len(d["z"]) == count
        if kind in ("R12", "R16"):
            labels &= int(d["degree"]) == int(kind[1:])
        if kind in MUT:
            labels &= str(d["fault"]) == kind
        starts &= all(np.array_equal(st(d, 0)[i], start[i]) for i in range(3))
        if kind == "C":
            starts &= bool(np.array_equal(d["chi"], inp["chi"]))
        if kind != "R16":
            order &= "stages" in d and [str(x) for x in d["stages"]] == STAGES
            order &= "axes" in d and [int(x) for x in d["axes"]] == VISITS
            starts &= all(np.array_equal(st(d, 0, "trace_")[i], start[i]) for i in range(3))
        if kind == "C" or kind in MUT:
            pairs = (
                (d["B_before"][0], 1),
                (d["B_after"][0], 2),
                (d["B_before"][1], 9),
                (d["B_after"][1], 10),
            )
            copies &= all(np.array_equal(a, d["trace_E"][i]) for a, i in pairs)
    return dict(
        finite=bool(finite),
        layout=bool(layout),
        labels=bool(labels),
        stage_order=bool(order),
        starts_equal_inputs=bool(starts),
        b_copies_equal_trace=bool(copies),
    )


def verdict(ro, record, receipts):
    """Section 7 by our own reading. Returns the word and every reason found.

    `record` is the result of record_checks. `receipts` are the 22 flags of the author's stored summary:
    they are the author's record of the reader's demonstrations and record checks (section 6 and the
    summary contract of section 7) and enter here as given.
    """
    e, L, f = ro["elig"], ro["levels"], ro["faults"]
    invalid, fail, open_ = [], [], []
    invalid += [f"record: {k}" for k, ok in record.items() if not ok]
    if not (len(receipts) == 22 and all(v is True for v in receipts.values())):
        invalid.append("receipts")
    low = dict(
        H0=0,
        N0=0,
        amplitude=1e-2,
        gauge_gradient=1e-3,
        flux=1e-3,
        force=1e-3,
        p_shift=1e-6,
        axis_kick=1e-6,
        matter_change=1e-6,
    )
    high = dict(gauss0=2e-13, reference_gap=3e-13, reference_gauss=2e-11, reference_norm=1e-11)
    invalid += [k for k in low if not e[k] > low[k]] + [k for k in high if not e[k] < high[k]]
    for m, lv in L.items():
        if not lv["gauge0"] < 2e-11:
            invalid.append(f"gauge0@{m}")
        if not (lv["trace_exit_equals_ordinary"] and lv["trace_B_copies"] and lv["starts_equal"]):
            invalid.append(f"trace or start@{m}")
        if lv["snapshots"] != [int(m) + 1] * 4:
            invalid.append(f"counts@{m}")
        if not all(math.isfinite(v) for v in lv.values() if isinstance(v, float)):
            invalid.append(f"nonfinite@{m}")
    small = dict(B=1e-6, X=1e-7, Y=1e-7, Z=1e-7, P=1e-7, S2=1e-8)
    invalid += [f"witness {k} gap" for k in small if not f[k]["gap"] > small[k]]
    invalid += [f"witness {k} residual" for k in "BXYZ" if not f[k]["residual"] < 3e-11]
    bs = f["BS"]
    invalid += [
        f"witness BS {i}"
        for i in ("b1", "b2")
        if not (bs[i + "_gap"] > 1e-7 and bs[i + "_residual"] < 3e-11)
    ]
    if not bs["endpoint"] < 3e-12:
        invalid.append("witness BS endpoint")
    if L["6"]["first"] < 3e-12 and not bs["reference"] < 3e-12:
        invalid.append("witness BS reference")
    if not all(ro["fault_traces_equal"].values()):
        invalid.append("fault trace")
    lim = dict(
        first=3e-12,
        stages=3e-12,
        b1=3e-12,
        b2=3e-12,
        track=3e-11,
        reverse=3e-12,
        gauge=2e-11,
        gauss=2e-11,
        norm=1e-11,
    )
    fail += [f"{k}@{m}" for m, lv in L.items() for k, b in lim.items() if not lv[k] < b]
    x, y, z = (L[str(m)]["energy"] for m in (6, 12, 24))
    votes = dict(
        e6_e12=rate(x, y),
        e12_e24=rate(y, z),
        d6_d12=rate(ro["state_diff"]["6"], ro["state_diff"]["12"]),
    )
    invalid += [k for k, v in votes.items() if v == "INVALID"]
    fail += [k for k, v in votes.items() if v == "FAIL"]
    open_ += [k for k, v in votes.items() if v == "INCONCLUSIVE"]
    x, y, z = (L[str(m)]["ref_energy"] for m in (6, 12, 24))
    ref_votes = dict(
        e6_e12=rate(x, y),
        e12_e24=rate(y, z),
        d6_d12=rate(ro["ref_state_diff"]["6"], ro["ref_state_diff"]["12"]),
    )
    word = "INVALID" if invalid else "FAIL" if fail else "INCONCLUSIVE" if open_ else "PASS"
    return word, dict(
        invalid=invalid,
        fail=fail,
        unresolved=open_,
        votes=votes,
        reference_votes=ref_votes,
        sensitive_to_the_implementation=votes != ref_votes,
    )


def against_summary(ro, summ):
    """Every number of the author's stored summary beside the same readout recomputed here."""
    pairs = []
    for m, lv in summ["levels"].items():
        for k, v in lv.items():
            if k == "snapshots":
                pairs += [
                    (
                        f"snapshots.{kk}@{m}",
                        ro["levels"][m]["snapshots"][["C", "R12", "R16", "gauge"].index(kk)],
                        vv,
                    )
                    for kk, vv in v.items()
                ]
            else:
                pairs.append((f"{k}@{m}", ro["levels"][m][k], v))
    pairs += [(k, ro["elig"][k], v) for k, v in summ["eligibility"].items()]
    pairs += [(f"state_diff.{k}", ro["state_diff"][k], v) for k, v in summ["state_diff"].items()]
    pairs += [
        (f"{k}.{kk}", ro["faults"][k][kk], v)
        for k, d in summ["faults"].items()
        for kk, v in d.items()
    ]
    differ = {
        name: dict(here=a, stored=b, difference=abs(a - b)) for name, a, b in pairs if a != b
    }
    return dict(
        numbers=len(pairs),
        identical=len(pairs) - len(differ),
        differ=differ,
        largest_difference=max((d["difference"] for d in differ.values()), default=0.0),
    )


def own_against_summary(own, summ):
    """The readouts of our map, run from our decoded inputs, beside the author's stored summary (relative)."""
    rel = lambda a, b: abs(a - b) / abs(b)
    out = dict(
        H0=rel(own["elig"]["H0"], summ["eligibility"]["H0"]),
        N0=rel(own["elig"]["N0"], summ["eligibility"]["N0"]),
        energy=max(
            rel(own["levels"][m]["energy"], summ["levels"][m]["energy"]) for m in ("6", "12", "24")
        ),
        state_diff=max(rel(own["state_diff"][k], summ["state_diff"][k]) for k in ("6", "12")),
        activity=max(
            rel(own["elig"][k], summ["eligibility"][k])
            for k in (
                "amplitude",
                "gauge_gradient",
                "flux",
                "force",
                "p_shift",
                "axis_kick",
                "matter_change",
            )
        ),
    )
    gaps = [
        (own["faults"][k]["gap"], summ["faults"][k]["gap"])
        for k in ("B", "X", "Y", "Z", "S2", "P")
    ]
    gaps += [(own["faults"]["BS"][k], summ["faults"]["BS"][k]) for k in ("b1_gap", "b2_gap")]
    out["fault_sizes"] = max(rel(a, b) for a, b in gaps)
    return out


def own_distances(tag, C, R12, R16, MUT, inp):
    """Every stored state against our map, started from our decoded inputs."""
    z0, A0, E0, chi = inp["z"], inp["A"], inp["E"], inp["chi"]
    out = {}
    worst = dict(C=0.0, R12=0.0, R16=0.0, gauge=0.0, ret=0.0, traceC=0.0, traceR=0.0, Q=0.0, b=0.0)
    exact_start = True
    for m in (6, 12, 24):
        h = H[m]
        traj = trajectory(z0, A0, E0, h, m)
        tg = trajectory(*gauge(z0, A0, E0, chi), h, m)
        c, r, r16 = C[m], R12[m], R16[m]
        exact_start &= all(
            np.array_equal(st(c, 0)[i], (z0, A0, E0)[i]) for i in range(3)
        ) and np.array_equal(c["chi"], chi)
        worst["C"] = max(worst["C"], max(dist(st(c, n), traj[n]) for n in range(m + 1)))
        worst["R12"] = max(worst["R12"], max(dist(st(r, n), traj[n]) for n in range(m + 1)))
        worst["R16"] = max(worst["R16"], max(dist(st(r16, n), traj[n]) for n in range(m + 1)))
        worst["gauge"] = max(
            worst["gauge"], max(dist(st(c, n, "gauge_"), tg[n]) for n in range(m + 1))
        )
        worst["ret"] = max(worst["ret"], dist(st1(c, "return_"), step(*st(c, 1), -h)))
        tr, rec = [], {}
        step(z0, A0, E0, h, trace=tr, rec=rec)
        worst["traceC"] = max(
            worst["traceC"], max(dist(st(c, i, "trace_"), tr[i][1:]) for i in range(12))
        )
        worst["traceR"] = max(
            worst["traceR"], max(dist(st(r, i, "trace_"), tr[i][1:]) for i in range(12))
        )
        worst["b"] = max(worst["b"], peak(np.moveaxis(r["b"], -1, 0) - rec["b_mid"]))
        worst["Q"] = max(
            worst["Q"], max(peak(np.asarray(r["Q"])[k] - rec["Q"][k][1]) for k in range(6))
        )
    out["states"] = worst
    out["starts_equal_own_decoded_inputs"] = bool(exact_start)
    out["faults"] = {k: dist(st(v, 1), step(z0, A0, E0, H[6], fault=k)) for k, v in MUT.items()}
    out["fault_traces"] = {}
    for k, v in MUT.items():
        tr = []
        step(z0, A0, E0, H[6], fault=k, trace=tr)
        out["fault_traces"][k] = max(dist(st(v, i, "trace_"), tr[i][1:]) for i in range(12))
    return out


def challenges(tag, C, R12, R16, MUT, chi, rb, record, receipts):
    """Arm our reader: single edits of copies of the stored arrays must move the named readouts across their limits."""
    base = readouts(tag, C, R12, R16, MUT, chi, rb)
    res = {}

    def run(edit):
        c, r, r6 = copy.deepcopy(C), copy.deepcopy(R12), copy.deepcopy(R16)
        edit(c, r, r6)
        ro = readouts(tag, c, r, r6, MUT, chi, rb)
        return ro, verdict(ro, record, receipts)[0]

    def e_link(n, which="C"):
        def f(c, r, r6):
            (c if which == "C" else r6)[6]["E"][n][0, 0, 0, 0] += 1e-5

        return f

    ro, w = run(e_link(1))
    L = ro["levels"]["6"]
    res["E link, n=1"] = dict(
        word=w, first=L["first"] > 3e-12, track=L["track"] > 3e-11, gauss=L["gauss"] > 2e-11
    )
    for n in (3, 6):
        ro, w = run(e_link(n))
        L = ro["levels"]["6"]
        res[f"E link, n={n}"] = dict(
            word=w,
            track=L["track"] > 3e-11,
            gauss=L["gauss"] > 2e-11,
            first_unchanged=L["first"] == base["levels"]["6"]["first"],
        )
    ro, w = run(e_link(3, "R16"))
    res["R16 E link, n=3"] = dict(word=w, reference_gap=ro["elig"]["reference_gap"] > 3e-13)

    def ret(c, r, r6):
        c[6]["return_A"][0, 0, 0, 0] += 1e-5

    ro, w = run(ret)
    res["return A"] = dict(word=w, reverse=ro["levels"]["6"]["reverse"] > 3e-12)

    def gau(c, r, r6):
        c[6]["gauge_A"][1][0, 0, 0, 0] += 1e-5

    ro, w = run(gau)
    res["gauged A, n=1"] = dict(word=w, gauge=ro["levels"]["6"]["gauge"] > 2e-11)

    def nrm(c, r, r6):
        c[6]["z"][1] *= 1.001

    ro, w = run(nrm)
    res["norm x 1.001, n=1"] = dict(word=w, norm=ro["levels"]["6"]["norm"] > 1e-11)

    def b1(c, r, r6):
        c[6]["B_after"][0][0, 0, 0, 0] += 1e-5

    ro, w = run(b1)
    L = ro["levels"]["6"]
    res["B1 after-copy"] = dict(
        word=w, b1=L["b1"] > 3e-12, b2_unchanged=L["b2"] == base["levels"]["6"]["b2"]
    )

    def stg(c, r, r6):
        c[6]["trace_z"][5][0, 0, 0, 1] += 1e-5

    ro, w = run(stg)
    res["stage 5 snapshot"] = dict(word=w, stages=ro["levels"]["6"]["stages"] > 3e-12)

    def gstart(c, r, r6):
        c[6]["gauge_A"][0][0, 0, 0, 0] += 1e-5

    ro, w = run(gstart)
    res["gauged start"] = dict(word=w, gauge0=ro["levels"]["6"]["gauge0"] > 2e-11)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--record", help="the folder work/m12-primary of the author's results")
    ap.add_argument("--out", required=True, help="where to write the JSON result")
    args = ap.parse_args()
    result = {"own_map": {tag: own_scalars(tag) for tag in ("D4", "D5", "C4", "C5")}}
    if args.record:
        W = args.record
        result["record"] = {}
        for tag in ("C4", "C5"):
            C = {m: load(W, "candidate", tag, f"C_m{m}") for m in (6, 12, 24)}
            R12 = {m: load(W, "reference", tag, f"R12_m{m}") for m in (6, 12, 24)}
            R16 = {m: load(W, "reference", tag, f"R16_m{m}") for m in (6, 12, 24)}
            MUT = {
                k: load(W, "candidate", tag, "M_" + k)
                for k in ("B", "BS", "X", "Y", "Z", "S2", "P")
            }
            inp = build(tag)
            assert (
                inp["digest"] == PINS[tag]
            ), "the rebuilt input does not have the digest of the page"
            chi, rb = inp["chi"], inp["rho_bar"]
            ro = readouts(tag, C, R12, R16, MUT, chi, rb)
            with open(os.path.join(W, "analysis", tag + "_summary.json"), encoding="utf-8") as fh:
                summ = json.load(fh)
            record = record_checks(tag, C, R12, R16, MUT, inp)
            word, why = verdict(ro, record, summ["receipts"])
            result["record"][tag] = dict(
                readouts=ro,
                record_checks=record,
                receipts_read_as_stored=len(summ["receipts"]),
                verdict=word,
                reasons=why,
                stored_against_own_map=own_distances(tag, C, R12, R16, MUT, inp),
                summary_against_readouts=against_summary(ro, summ),
                own_map_against_summary=own_against_summary(result["own_map"][tag], summ),
                edits=challenges(tag, C, R12, R16, MUT, chi, rb, record, summ["receipts"]),
            )
        result["record"]["pair"] = max(
            (result["record"][t]["verdict"] for t in ("C4", "C5")), key=ORDER.index
        )
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
        fh.write("\n")
    for tag, r in result["own_map"].items():
        print(
            tag,
            "input digest",
            r["digest_ok"],
            "| integer Gauss",
            r["gauss_int"],
            "| H0",
            repr(r["elig"]["H0"]),
        )
    for tag in ("C4", "C5"):
        if "record" in result:
            r = result["record"][tag]
            print(tag, "verdict from the stored arrays:", r["verdict"], r["reasons"])
    if "record" in result:
        print("pair:", result["record"]["pair"])


if __name__ == "__main__":
    main()
