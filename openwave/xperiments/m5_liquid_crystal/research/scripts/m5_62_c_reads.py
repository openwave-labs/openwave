"""M5.62 part C: the readers, the errors, the end words, the start rule, the words; the selftests and the summary
(plan: tasks/m5_59_task_details.md, §§ 3 to 6).

  python3 -I m5_62_c_reads.py --selftest [--try N]   C1 to C7 and C12, each beside its failing input
  python3 -I m5_62_c_reads.py --stage0 [--try N]     C8 to C11 and the aligning row, from the stage-0 chains
  python3 -I m5_62_c_queue.py --words                 the stage-1 point words (prints; the queue script uses them)
  python3 -I m5_62_c_reads.py --summary               the summary JSON and the plots

R1, the order:   P_t = (1/L^3) sum_x z z^dagger,  Omega_t = ( (4/3) || P_t - I/4 ||_F^2 )^(1/2),  chi = L^3 <Omega_t^2>   (6)
R2, the charge:  rho_m = mean |q| over the 4 |Lambda| cubes, and per orientation
R3, the static flux: B_1 = f_23, B_2 = -f_13, B_3 = f_12 summed over direction 0 and transformed in the three short
                 directions; T(k) = <sum_i |B_i|^2 - |sum_i p_i B_i|^2 / sum_i |p_i|^2> / |Lambda|,
                 L_par(k) = <|sum_i p_i B_i|^2 / sum_i |p_i|^2> / |Lambda|, p_i = exp(i k_i) - 1          (7), (8)
R4, the sectors: W_{mu nu} = sum_x f_{x, mu nu} / (2 pi L_rho L_sigma)                                        (10)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_c_lattice as LT  # noqa: E402

R = HERE.parent
DATA = R / "data"
PLOTS = R / "plots"
CK = R / "checkpoints" / "m5_62" / "c"
CHAINS = DATA / "m5_62_c_chains"
ENDS = CK / "ends"
ROWS_FILE = DATA / "m5_62_c_rows.json"
GEN_FILE = DATA / "m5_62_c_rows_generated.json"
SUMMARY = DATA / "m5_62_c_summary.json"

# the momenta of R3 in units of 2 pi / L, with their cubic images (3, 3, 6)
K_IMAGES = [[(1, 0, 0), (0, 1, 0), (0, 0, 1)],
            [(2, 0, 0), (0, 2, 0), (0, 0, 2)],
            [(1, 1, 0), (1, 0, 1), (0, 1, 1), (1, -1, 0), (1, 0, -1), (0, 1, -1)]]
K_FLAT = [k for grp in K_IMAGES for k in grp]          # 12 images
K_GROUP = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2])


# ----------------------------------------------------------------------------- R1 to R4 on one field

@nb.njit
def order_read(z, L3, nsl):
    """(6) per slice of fixed x_0: returns the slice means of Omega_t^2 and of Omega_t."""
    s2 = 0.0
    s1 = 0.0
    P = np.empty((4, 4), np.complex128)
    for t in range(nsl):
        for a in range(4):
            for b in range(4):
                P[a, b] = 0j
        for i in range(L3):
            x = t * L3 + i
            for a in range(4):
                za = z[x, a]
                for b in range(a, 4):
                    P[a, b] += za * np.conj(z[x, b])
        fro = 0.0
        for a in range(4):
            v = P[a, a].real / L3
            fro += v * v
            for b in range(a + 1, 4):
                c = P[a, b] / L3
                fro += 2.0 * (c.real * c.real + c.imag * c.imag)
        om2 = (4.0 / 3.0) * (fro - 0.25)
        if om2 < 0.0:
            om2 = 0.0
        s2 += om2
        s1 += np.sqrt(om2)
    return s2 / nsl, s1 / nsl


def order_read_nofactor(z, L):
    """C6's failing input: the reader without the factor 4/3."""
    om2, _ = order_read(z, L ** 3, 2 * L)
    return 0.75 * om2


def charge_read(cq, cube_orient):
    a = np.abs(cq)
    return float(a.mean()), np.array([a[cube_orient == j].mean() for j in range(4)])


def static_ft(pf, L, N0=None):
    """(7): the static spatial flux transformed at the 12 images; returns (12, 3) complex."""
    N0 = 2 * L if N0 is None else N0
    f = pf.reshape(N0, L, L, L, 6)
    B = np.stack([f[..., 5].sum(0), -f[..., 4].sum(0), f[..., 3].sum(0)])  # B_1 = f_23, B_2 = -f_13, B_3 = f_12
    F = np.fft.fftn(B, axes=(1, 2, 3))
    out = np.empty((12, 3), np.complex128)
    for j, (a, b, c) in enumerate(K_FLAT):
        out[j] = F[:, a % L, b % L, c % L]
    return out


def pvec(L):
    return np.array([[np.exp(2j * np.pi * k / L) - 1.0 for k in kk] for kk in K_FLAT])  # (12, 3)


def sector_read(pf, dims):
    """(10): the plane flux of each of the six orientations, in quanta, averaged over the parallel planes."""
    V = int(np.prod(dims))
    f = pf.reshape(V, 6)
    pairs = [(m, n) for m in range(4) for n in range(m + 1, 4)]
    return np.array([f[:, k].sum() / (2 * np.pi * V / (dims[m] * dims[n])) for k, (m, n) in enumerate(pairs)])


def tl_per_read(Bt, L, V):
    """Per read and image: the transverse and longitudinal parts of (8), unconnected. Bt (n, 12, 3)."""
    p = pvec(L)
    pp = np.sum(np.abs(p) ** 2, axis=1)
    div = np.einsum("ji,nji->nj", p, Bt)
    lon = np.abs(div) ** 2 / pp / V
    tot = np.sum(np.abs(Bt) ** 2, axis=2) / V
    return tot - lon, lon


def tl_connected(Bt, L, V):
    """(8) with the square of the ensemble mean subtracted: returns T and L_par per image group (3,), (3,)."""
    tr, lo = tl_per_read(Bt, L, V)
    m = Bt.mean(0, keepdims=True)
    trm, lom = tl_per_read(m, L, V)
    Tg = np.array([(tr.mean(0) - trm[0])[K_GROUP == g].mean() for g in range(3)])
    Lg = np.array([(lo.mean(0) - lom[0])[K_GROUP == g].mean() for g in range(3)])
    return Tg, Lg


def group_series(x):
    """Image average per group of a (n, 12) per-read array: (n, 3)."""
    return np.stack([x[:, K_GROUP == g].mean(1) for g in range(3)], axis=1)


# ----------------------------------------------------------------------------- errors

def tau_int(x, c=6.0):
    """Integrated autocorrelation time by automatic windowing: the first W >= c tau(W)."""
    x = np.asarray(x, float)
    n = len(x)
    v = x.var()
    if n < 4 or v <= 0.0 or not np.isfinite(v):
        return 0.5, 0
    y = x - x.mean()
    m = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(y, m)
    ac = np.fft.irfft(f * np.conj(f), m)[:n] / (v * n)
    tau = 0.5
    for W in range(1, n // 2):
        tau += ac[W]
        if W >= c * tau:
            return float(max(tau, 0.5)), W
    return float(max(tau, 0.5)), n // 2


def series_stats(x):
    x = np.asarray(x, float)
    n = len(x)
    tau, W = tau_int(x)
    var = float(x.var())
    neff = n / (2 * tau)
    err = float(np.sqrt(2 * tau * var / n)) if n else float("nan")
    return dict(mean=float(x.mean()), var=var, tau=tau, window=W, n=n, neff=float(neff), err=err)


def quarter_test(x):
    n = len(x)
    q = n // 4
    a, b = series_stats(x[:q]), series_stats(x[n - q:])
    d = abs(a["mean"] - b["mean"])
    s = np.hypot(a["err"], b["err"])
    return bool(d <= 3 * s), dict(first=a["mean"], last=b["mean"], diff=float(d), sigma=float(s))


def jack_bins(n, nb=20):
    edges = np.linspace(0, n, nb + 1).astype(int)
    return [(edges[i], edges[i + 1]) for i in range(nb)]


def jackknife(fun, arrays, nb=20):
    """Delete-one-bin jackknife over 20 bins per chain. arrays: list (per chain) of tuples of equal-length series
    aligned in time (bins cut in the same fraction of each series). fun(list of per-chain tuples) -> value."""
    full = fun(arrays)
    est = []
    for ci, arrs in enumerate(arrays):
        for b in range(nb):
            sub = []
            for cj, a2 in enumerate(arrays):
                if cj != ci:
                    sub.append(a2)
                    continue
                parts = []
                for s in a2:
                    e = np.linspace(0, len(s), nb + 1).astype(int)
                    parts.append(np.concatenate([s[:e[b]], s[e[b + 1]:]]))
                sub.append(tuple(parts))
            est.append(fun(sub))
    est = np.array(est, float)
    N = len(est)
    if N < 2 or not np.all(np.isfinite(est)):
        return float(full), float("nan")
    err = np.sqrt((N - 1) / N * np.sum((est - est.mean()) ** 2))
    return float(full), float(err)


# ----------------------------------------------------------------------------- one chain

def load_series(name):
    d = np.load(CHAINS / f"{name}.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def scored_series(s, kind, L):
    """The scored series of § 5: rho_m, Omega^2 (CP^3) or <cos f> (U(1)), T(k1), T(k2), L_par(k1)."""
    V = 2 * L * L ** 3
    tr, lo = tl_per_read(s["Bt"], L, V)
    Tg, Lg = group_series(tr), group_series(lo)
    out = {"rho": s["rho"]}
    if kind == "cp3":
        out["om2"] = s["om2"]
    else:
        out["cosf"] = s["cosf"]
    out["T1"] = Tg[:, 0]
    out["T2"] = Tg[:, 1]
    out["Lpar1"] = Lg[:, 0]
    return out


def sector_state(s):
    """C12's rule on the reads of the last half of the measured sweeps."""
    W = s["W"]
    n = len(W)
    if n == 0:
        return dict(state="no reads")
    half = W[n // 2:]
    rho = s["rho"][len(s["rho"]) // 2:]
    secs = [tuple(int(v) for v in np.rint(w)) for w in half]
    zero = (0,) * 6
    vals, counts = np.unique(np.array(secs), axis=0, return_counts=True)
    j = int(np.argmax(counts))
    modal, share = tuple(int(v) for v in vals[j]), float(counts[j] / len(secs))
    zshare = float(sum(1 for t in secs if t == zero) / len(secs))
    changes = int(sum(1 for a, b in zip(secs[:-1], secs[1:]) if a != b))
    allsecs = [tuple(int(v) for v in np.rint(w)) for w in W]
    changes_all = int(sum(1 for a, b in zip(allsecs[:-1], allsecs[1:]) if a != b))
    if rho.mean() > 0.05:
        st = "no state"
    elif zshare >= 0.9:
        st = "ZERO"
    elif modal != zero and share >= 0.9:
        st = "TRAPPED"
    else:
        st = "UNSETTLED"
    ungated = "ZERO" if zshare >= 0.9 else ("TRAPPED" if (modal != zero and share >= 0.9) else "UNSETTLED")
    return dict(state=st, ungated=ungated, modal=list(modal), modal_share=share, zero_share=zshare,
                rho_last_half=float(rho.mean()), sector_changes_last_half=changes, sector_changes=changes_all)


def end_word(s, kind, L):
    """The end word of § 5 from the measured series of one chain."""
    sc = scored_series(s, kind, L)
    rep = {}
    drift = short = False
    for k, x in sc.items():
        st = series_stats(x)
        ok, qt = quarter_test(x)
        st.update(quarter_ok=ok, quarter=qt)
        rep[k] = st
        drift |= not ok
        short |= st["neff"] < 100
    word = "DRIFTING" if drift else ("SHORT" if short else "EQUILIBRATED")
    sec = sector_state(s)
    return word, bool(sec["state"] == "TRAPPED"), rep, sec


# ----------------------------------------------------------------------------- sets of chains (per start, per size)

def chain_values(s, kind, L, nb=20):
    """Per-chain values with errors: rho_m, chi or <cos f>, T1, T2, Lambda_1 (and R21, R31 printed)."""
    V = 2 * L * L ** 3
    return set_values([s], kind, L, nb)


def set_values(series, kind, L, nb=20):
    """The scored quantities of a set of chains (one start, or the compared chains of a size).

    Means (rho_m, <cos f>, T1, T2 unconnected per read): the mean of the chain means, error sqrt(sum err^2)/n with
    each chain's error from its autocorrelation time. chi, Lambda_1, R21, R31 and the connected T: a delete-one-bin
    jackknife over 20 bins of every chain of the set."""
    V = 2 * L * L ** 3
    n = len(series)
    out = {}

    def comb(key_fn):
        st = [series_stats(key_fn(s)) for s in series]
        return float(np.mean([a["mean"] for a in st])), float(np.sqrt(sum(a["err"] ** 2 for a in st)) / n)

    out["rho"] = comb(lambda s: s["rho"])
    if kind == "cp3":
        out["om2"] = comb(lambda s: s["om2"])
        out["om_sqrtN"] = comb(lambda s: s["om"] * np.sqrt(L ** 3))
    out["cosf"] = comb(lambda s: s["cosf"])
    out["T1u"] = comb(lambda s: group_series(tl_per_read(s["Bt"], L, V)[0])[:, 0])
    out["T2u"] = comb(lambda s: group_series(tl_per_read(s["Bt"], L, V)[0])[:, 1])
    if kind == "cp3":
        out["chi"] = jackknife(lambda arrs: L ** 3 * np.mean([a[0].mean() for a in arrs]), [(s["om2"],) for s in series], nb)

    def conn(arrs):
        Bt = np.concatenate([a[0] for a in arrs])
        return tl_connected(Bt, L, V)

    out["T1"] = jackknife(lambda a: conn(a)[0][0], [(s["Bt"],) for s in series], nb)
    out["T2"] = jackknife(lambda a: conn(a)[0][1], [(s["Bt"],) for s in series], nb)
    out["Lam1"] = jackknife(lambda a: conn(a)[1][0] / conn(a)[0][0], [(s["Bt"],) for s in series], nb)
    out["R21"] = jackknife(lambda a: conn(a)[0][1] / conn(a)[0][0], [(s["Bt"],) for s in series], nb)
    out["R31"] = jackknife(lambda a: conn(a)[0][2] / conn(a)[0][0], [(s["Bt"],) for s in series], nb)
    return out


def agree(a, b):
    (x, sx), (y, sy) = a, b
    return bool(abs(x - y) <= 3 * np.hypot(sx, sy))


def ratio(a, b):
    (x, sx), (y, sy) = a, b
    r = x / y
    return float(r), float(abs(r) * np.hypot(sx / x if x else np.inf, sy / y if y else np.inf))


# ----------------------------------------------------------------------------- the selftests C1 to C7 and C12

def _near_ordered(rng, V, s=0.3):
    g = rng.standard_normal((V, 4)) + 1j * rng.standard_normal((V, 4))
    z = np.zeros((V, 4), np.complex128)
    z[:, 0] = 1.0
    z = z + s * g
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def _local_delta(z, T, x, zn, cpl, omit=0):
    args = LT.cp3_args(T)
    lth, lu2, pf, pn, pc, cq = LT.init_caches(z, *args[:5])
    ml, mp, mc = T["site_links"].shape[1], T["site_plaqs"].shape[1], T["site_cubes"].shape[1]
    buf = (np.empty(ml), np.empty(ml), np.empty(mp), np.empty(mp, np.int64), np.empty(mp), np.empty(mc, np.int64))
    return LT.cp3_local(x, zn, z, lth, lu2, pn, pc, cq, *args, *cpl, *buf, omit)


def c1_c2_c3(rng):
    cpl = (0.7, 1.1, 2.3, 0.31)
    lat = [(3, 3, 3, 3), (4, 3, 3, 3), (5, 4, 3, 3)]
    out = dict(C1=dict(), C2=dict(), C3=dict())
    worst, worst_rel, fail_cube, fail_plaq = 0.0, 0.0, 0.0, 0.0
    c2_dev, c2_net, c2_rho, c2_fail = 0.0, 0, [], 0.0
    c3_worst, c3_fail = 0.0, 0.0
    fields = []
    for dims in lat:
        T = LT.build_tables(dims)
        for i in range(40):
            near = i >= 20
            z = _near_ordered(rng, T["V"]) if near else LT.haar(rng, T["V"])
            x = int(rng.integers(T["V"]))
            zn = (_near_ordered(rng, 1) if near else LT.haar(rng, 1))[0]
            S0 = LT.action_full(z, T, *cpl)[0]
            z1 = z.copy()
            z1[x] = zn
            S1 = LT.action_full(z1, T, *cpl)[0]
            d = _local_delta(z, T, x, zn, cpl)
            dev = abs(d - (S1 - S0))
            worst = max(worst, dev)
            worst_rel = max(worst_rel, dev / max(1.0, abs(S0)))
            fail_cube = max(fail_cube, abs(_local_delta(z, T, x, zn, cpl, omit=1) - (S1 - S0)) / max(1.0, abs(S0)))
            fail_plaq = max(fail_plaq, abs(_local_delta(z, T, x, zn, cpl, omit=2) - (S1 - S0)) / max(1.0, abs(S0)))
            fields.append((T, z))
    out["C1"] = dict(n=120, max_abs=worst, max_rel=worst_rel, met=bool(worst_rel <= 1e-9),
                     failing_input=dict(cube_left_out_max_rel=fail_cube, plaquette_left_out_max_rel=fail_plaq,
                                        fails=bool(fail_cube > 1e-9 and fail_plaq > 1e-9)))
    # C2 at the toy sizes and at 12 x 6^3
    T6 = LT.lattice(6)
    c2fields = [(T, z) for (T, z) in fields] + [(T6, LT.haar(rng, T6["V"])), (T6, _near_ordered(rng, T6["V"]))]
    for T, z in c2fields:
        _, u, f, q = LT.action_full(z, T, *cpl)
        c2_dev = max(c2_dev, float(np.max(np.abs(q - np.rint(q)))))
        qi = np.rint(q).astype(int)
        for j in range(4):
            c2_net = max(c2_net, abs(int(qi[T["cube_orient"] == j].sum())))
        c2_rho.append(float(np.abs(qi).mean()))
        cs = T["cube_sign"].copy()
        cs[:, 0] *= -1
        qb = LT.cube_charge(f, T["cube_plaqs"], cs)
        c2_fail = max(c2_fail, float(np.max(np.abs(qb - np.rint(qb)))))
        # the cached integer charges agree with (3)
        cache = LT.init_caches(z, *LT.cp3_args(T)[:5])
        assert np.array_equal(cache[5], qi)
    out["C2"] = dict(n=len(c2fields), max_off_integer=c2_dev, max_net_charge=c2_net, rho_range=[min(c2_rho), max(c2_rho)],
                     met=bool(c2_dev <= 1e-9 and c2_net == 0),
                     failing_input=dict(one_face_reversed_max_off_integer=c2_fail, fails=bool(c2_fail > 1e-9)))
    for T, z in fields:
        S0 = LT.action_full(z, T, *cpl)[0]
        ph = np.exp(1j * rng.uniform(-np.pi, np.pi, T["V"]))[:, None]
        Q, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
        for z2 in (ph * z, z @ Q.T, np.conj(z)):
            c3_worst = max(c3_worst, abs(LT.action_full(z2, T, *cpl)[0] - S0) / max(1.0, abs(S0)))
        Sre = LT.action_full(z, T, *cpl, third="re")[0]
        c3_fail = max(c3_fail, abs(LT.action_full(ph * z, T, *cpl, third="re")[0] - Sre) / max(1.0, abs(Sre)))
    out["C3"] = dict(n=120, max_rel=c3_worst, met=bool(c3_worst <= 1e-9),
                     failing_input=dict(re_u_third_term_max_rel=c3_fail, fails=bool(c3_fail > 1e-9)))
    return out


def toy_chain(T, cpl, seed, meas, mode=0, therm=10000):
    """A chain on a toy table with the run's update and step rule; per measured sweep: mean cos f, mean |u|^2,
    mean |q| and the first link's |u|^2."""
    rng = LT.seed_state(seed)
    g = np.random.default_rng(seed)
    z = LT.haar(g, T["V"])
    args = LT.cp3_args(T)
    caches = list(LT.init_caches(z, *args[:5]))
    eps = 0.3
    out = np.empty((meas, 4))
    accw = 0
    for s in range(1, therm + meas + 1):
        a = LT.cp3_sweep(z, *caches, *args, *cpl, eps, rng, mode)
        accw += a
        if s <= 5000 and s % 100 == 0:
            eps = float(np.clip(eps * np.exp(accw / (100.0 * T["V"]) - 0.5), 0.01, 2.0))
        if s % 100 == 0:
            accw = 0
        if s > therm:
            m = s - therm - 1
            out[m, 0] = caches[4].mean() if len(caches[4]) else np.nan
            out[m, 1] = caches[1].mean()
            out[m, 2] = np.abs(caches[5]).mean() if len(caches[5]) else np.nan
            out[m, 3] = caches[1][0]
    ok, dev = LT.cache_check(z, T, tuple(caches), *cpl)
    return out, ok


def c4(seed0=101):
    from scipy.integrate import quad
    T = LT.build_tables((2,), periodic=False)
    w, c0 = 2.3, 0.31
    cpl = (0.0, 0.0, w, c0)

    def dens(t):
        return 3 * (1 - t) ** 2 * np.exp(-w * (t - c0) ** 2)
    Z = quad(dens, 0, 1, epsabs=1e-14)[0]
    mean_exact = quad(lambda t: t * dens(t), 0, 1, epsabs=1e-14)[0] / Z
    edges = np.linspace(0, 1, 11)
    pbin = np.array([quad(dens, edges[i], edges[i + 1], epsabs=1e-14)[0] / Z for i in range(10)])

    def judge(t):
        st = series_stats(t)
        zmean = (st["mean"] - mean_exact) / st["err"]
        zb = []
        for i in range(10):
            ind = ((t >= edges[i]) & (t < edges[i + 1])).astype(float)
            sb = series_stats(ind)
            zb.append((sb["mean"] - pbin[i]) / sb["err"] if sb["err"] > 0 else np.inf)
        return zmean, zb
    res = []
    for c in range(2):
        out, ok = toy_chain(T, cpl, seed0 + c, 400000)
        zm, zb = judge(out[:, 3])
        res.append(dict(z_mean=float(zm), max_abs_z_bin=float(np.max(np.abs(zb))), cache_ok=ok))
    outf, _ = toy_chain(T, cpl, seed0 + 9, 400000, mode=1)
    zmf, zbf = judge(outf[:, 3])
    met = all(abs(r["z_mean"]) <= 3 and r["max_abs_z_bin"] <= 3 and r["cache_ok"] for r in res)
    return dict(exact_mean=mean_exact, chains=res, met=bool(met),
                failing_input=dict(drift_z_mean=float(zmf), drift_max_abs_z_bin=float(np.max(np.abs(zbf))),
                                   fails=bool(abs(zmf) > 3 or np.max(np.abs(zbf)) > 3)))


def toy_reweight(T, cpl, n, seed, batch=100000):
    """Exact means of <cos f>, <t>, <|q|> under exp(-S) by reweighting n independent Haar samples."""
    g = np.random.default_rng(seed)
    bf, mm, w, c0 = cpl
    ls, pl, ps, cp, cs = T["link_site"], T["plaq_links"], T["plaq_sign"], T["cube_plaqs"], T["cube_sign"]
    sw = np.zeros(3)
    sw0 = 0.0
    rows = []
    for b0 in range(0, n, batch):
        B = min(batch, n - b0)
        Z = g.standard_normal((B, T["V"], 4)) + 1j * g.standard_normal((B, T["V"], 4))
        Z /= np.linalg.norm(Z, axis=2, keepdims=True)
        u = np.sum(np.conj(Z[:, ls[:, 0]]) * Z[:, ls[:, 1]], axis=2)
        uu = np.where(ps[None] > 0, u[:, pl], np.conj(u[:, pl]))
        f = np.angle(np.prod(uu, axis=2))
        q = np.rint(np.sum(cs[None] * f[:, cp], axis=2) / (2 * np.pi)) if len(cp) else np.zeros((B, 0))
        S = bf * np.sum(1 - np.cos(f), 1) + mm * np.sum(np.abs(q), 1) + w * np.sum((np.abs(u) ** 2 - c0) ** 2, 1)
        O = np.stack([np.cos(f).mean(1) if f.shape[1] else np.zeros(B), (np.abs(u) ** 2).mean(1),
                      np.abs(q).mean(1) if q.shape[1] else np.zeros(B)], 1)
        rows.append((np.exp(-S), O))
    W = np.concatenate([r[0] for r in rows])
    O = np.concatenate([r[1] for r in rows])
    mean = (W[:, None] * O).sum(0) / W.sum()
    err = np.sqrt(np.sum((W[:, None] * (O - mean)) ** 2, 0)) / W.sum()
    return mean, err


def c5(seed0=201):
    res = {}
    allmet = True
    fails = False
    for nm, dims, cpl in (("plaquette", (2, 2), (0.7, 0.0, 1.0, 0.4)), ("cube", (2, 2, 2), (0.4, 1.0, 0.8, 0.3))):
        T = LT.build_tables(dims, periodic=False)
        ex, exe = toy_reweight(T, cpl, 10 ** 6, seed0 + 50)
        out, ok = toy_chain(T, cpl, seed0, 400000)
        outf, _ = toy_chain(T, cpl, seed0 + 9, 400000, mode=1)
        obs = ["cos f", "t", "|q|"] if nm == "cube" else ["cos f", "t"]
        r = dict(exact=dict(zip(obs, ex.tolist())), exact_err=dict(zip(obs, exe.tolist())), cache_ok=ok)
        zz, zf = {}, {}
        for i, o in enumerate(obs):
            st = series_stats(out[:, i])
            zz[o] = (st["mean"] - ex[i]) / np.hypot(st["err"], exe[i])
            sf = series_stats(outf[:, i])
            zf[o] = (sf["mean"] - ex[i]) / np.hypot(sf["err"], exe[i])
            r.setdefault("chain", {})[o] = st["mean"]
        r["z"] = {k: float(v) for k, v in zz.items()}
        r["failing_z"] = {k: float(v) for k, v in zf.items()}
        allmet &= all(abs(v) <= 3 for v in zz.values()) and ok
        fails |= any(abs(v) > 3 for v in zf.values())
        res[nm] = r
    res["met"] = bool(allmet)
    res["failing_input"] = dict(drift_fails=bool(fails))
    return res


def _blocks_haar(rng, L):
    dims = (2 * L, L, L, L)
    zb = LT.haar(rng, int(np.prod([n // 2 for n in dims])))
    c = np.array(np.unravel_index(np.arange(int(np.prod(dims))), dims)).T // 2
    bi = np.ravel_multi_index(c.T, tuple(n // 2 for n in dims))
    return zb[bi]


def c6(rng):
    counts = {6: 400, 8: 200, 10: 100}
    chi = {}
    for L, nf in counts.items():
        V = 2 * L * L ** 3
        acc = {k: [] for k in ("haar", "uniform", "blocks", "noise", "haar_nofactor")}
        for i in range(nf):
            z = LT.haar(rng, V)
            acc["haar"].append(order_read(z, L ** 3, 2 * L)[0])
            acc["haar_nofactor"].append(order_read_nofactor(z, L))
            if i == 0:
                zu = np.zeros((V, 4), np.complex128)
                zu[:, 0] = 1
                acc["uniform"].append(order_read(zu, L ** 3, 2 * L)[0])
            acc["blocks"].append(order_read(_blocks_haar(rng, L), L ** 3, 2 * L)[0])
            zn = np.zeros((V, 4), np.complex128)
            zn[:, 0] = 1
            zn = zn + 0.5 * (rng.standard_normal((V, 4)) + 1j * rng.standard_normal((V, 4)))
            zn /= np.linalg.norm(zn, axis=1, keepdims=True)
            acc["noise"].append(order_read(zn, L ** 3, 2 * L)[0])
        chi[L] = {k: float(L ** 3 * np.mean(v)) for k, v in acc.items()}
        chi[L].update({k + "_err": float(L ** 3 * np.std(v) / np.sqrt(len(v))) for k, v in acc.items() if len(v) > 1})
    r_noise = chi[8]["noise"] / chi[6]["noise"]
    met = all(abs(chi[L]["haar"] - 1) <= 0.03 and abs(chi[L]["uniform"] - L ** 3) <= 1e-9 * L ** 3 and
              abs(chi[L]["blocks"] - 8) <= 0.03 * 8 for L in counts) and abs(r_noise / (512 / 216) - 1) <= 0.05
    fails = any(abs(chi[L]["haar_nofactor"] - 1) > 0.03 for L in counts)
    return dict(chi=chi, noise_ratio_8_6=r_noise, target_ratio=512 / 216, met=bool(met),
                failing_input=dict(haar_without_4_3={L: chi[L]["haar_nofactor"] for L in counts}, fails=bool(fails)))


def photon_angles(rng, dims, beta, m2=0.0):
    k = [2 * np.pi * np.fft.fftfreq(n) for n in dims]
    K = np.meshgrid(*k, indexing="ij")
    kh2 = sum(4 * np.sin(kk / 2) ** 2 for kk in K)
    den = beta * (kh2 + m2)
    amp = np.where(den > 0, 1 / np.sqrt(np.where(den > 0, den, 1)), 0.0)
    if m2 == 0:
        amp.flat[0] = 0.0
    th = np.empty(dims + (4,))
    for mu in range(4):
        xi = rng.standard_normal(dims)
        th[..., mu] = np.real(np.fft.ifftn(np.fft.fftn(xi) * amp))
    return th.reshape(-1)  # link index 4 x + mu


def add_quantum_01(th, dims):
    """One flux quantum through every (0, 1) plane: 2 pi / (L0 L1) added to each (0, 1) plaquette (Landau gauge)."""
    L0, L1 = dims[0], dims[1]
    t = th.reshape(dims + (4,)).copy()
    x0 = np.arange(L0)[:, None, None, None]
    x1 = np.arange(L1)[None, :, None, None]
    t[..., 1] += 2 * np.pi * x0 / (L0 * L1) * np.ones(dims)
    t[L0 - 1, :, :, :, 0] += (-2 * np.pi * x1[0] / L1) * np.ones(dims[1:])
    return t.reshape(-1)


def synth_flux(case, rng, T, L, nobranch=0):
    """Fluxes and charges of one synthetic field of C7 and C12."""
    dims = T["dims"]
    a = (T["plaq_links"], T["plaq_sign"], T["cube_plaqs"], T["cube_sign"])
    if case == "haar":
        z = LT.haar(rng, T["V"])
        lth, lu2, pf, pn, pc, cq = LT.init_caches(z, *LT.cp3_args(T)[:5])
        if nobranch:
            pf, pn, pc, cq = LT.u1_flux(lth, *a, 1)
        return pf, cq
    if case == "uniform":
        th = rng.uniform(-np.pi, np.pi, T["link_site"].shape[0])
    elif case == "white":
        th = 0.3 * rng.standard_normal(T["link_site"].shape[0])
    elif case in ("photon_c", "photon_nc", "photon_q"):
        th = photon_angles(rng, dims, 2.0)
        if case == "photon_q":
            th = add_quantum_01(th, dims)
    elif case == "massive":
        th = photon_angles(rng, dims, 2.0, m2=2.0)
    if case == "photon_nc":
        nobranch = 1
    else:
        th = th - 2 * np.pi * np.ceil((th - np.pi) / (2 * np.pi))  # compact link angles in (-pi, pi]
    pf, pn, pc, cq = LT.u1_flux(th, *a, nobranch)
    return pf, cq


def cube_reference(case, n=10 ** 6, seed=303, batch=200000):
    """rho_m of an isolated cube with independent entries (uniform links or Haar sites): the exact density of the
    synthetic plasmas, by direct sampling."""
    T = LT.build_tables((2, 2, 2), periodic=False)
    g = np.random.default_rng(seed)
    ls, pl, ps, cp, cs = T["link_site"], T["plaq_links"], T["plaq_sign"], T["cube_plaqs"], T["cube_sign"]
    vals = []
    for b0 in range(0, n, batch):
        B = min(batch, n - b0)
        if case == "haar":
            Z = g.standard_normal((B, 8, 4)) + 1j * g.standard_normal((B, 8, 4))
            u = np.sum(np.conj(Z[:, ls[:, 0]]) * Z[:, ls[:, 1]], axis=2)
            th = np.angle(u)
        else:
            th = g.uniform(-np.pi, np.pi, (B, len(ls)))
        s = np.sum(ps[None] * th[:, pl], axis=2)
        nn = np.ceil((s - np.pi) / (2 * np.pi))
        q = -np.sum(cs[None] * nn[:, cp], axis=2)
        vals.append(np.abs(q[:, 0]))
    v = np.concatenate(vals)
    return float(v.mean()), float(v.std() / np.sqrt(len(v)))


def synth_set(case, L, nf, rng, nobranch=0):
    T = LT.lattice(L)
    V = T["V"]
    rho, Bt = [], []
    for i in range(nf):
        pf, cq = synth_flux(case, rng, T, L, nobranch)
        rho.append(np.abs(cq).mean())
        Bt.append(static_ft(pf, L))
    rho, Bt = np.array(rho), np.array(Bt)
    conn = lambda a: tl_connected(np.concatenate([x[0] for x in a]), L, V)  # noqa: E731
    out = dict(rho=(float(rho.mean()), float(rho.std() / np.sqrt(nf))))
    out["T1"] = jackknife(lambda a: conn(a)[0][0], [(Bt,)])
    out["R21"] = jackknife(lambda a: conn(a)[0][1] / conn(a)[0][0], [(Bt,)])
    out["Lam1"] = jackknife(lambda a: conn(a)[1][0] / conn(a)[0][0], [(Bt,)])
    return out


def c7(rng):
    counts = {6: 400, 8: 200, 10: 100}
    res = {}
    for case in ("photon_nc", "photon_c", "white", "massive", "uniform", "haar"):
        res[case] = {L: synth_set(case, L, nf, rng) for L, nf in counts.items()}
    ref = {"uniform": cube_reference("uniform"), "haar": cube_reference("haar")}
    m2 = 2.0
    target = {}
    for L in counts:
        k1, k2 = 4 * np.sin(np.pi / L) ** 2, 4 * np.sin(2 * np.pi / L) ** 2
        target[L] = dict(white=k2 / k1, massive=(k2 / (k2 + m2)) / (k1 / (k1 + m2)))
    checks = {}
    for case in ("photon_nc", "photon_c"):
        r = res[case]
        checks[case] = all(0.85 <= r[L]["R21"][0] <= 1.15 and r[L]["rho"][0] == 0.0 and abs(r[L]["Lam1"][0]) <= 1e-9 for L in counts) \
            and 0.85 <= r[10]["T1"][0] / r[6]["T1"][0] <= 1.15
    for case in ("white", "massive"):
        checks[case] = all(abs(res[case][L]["R21"][0] / target[L][case] - 1) <= 0.15 for L in counts)
    for case in ("uniform", "haar"):
        checks[case] = all(res[case][L]["Lam1"][0] >= 0.3 and
                           abs(res[case][L]["rho"][0] - ref[case][0]) <= 3 * np.hypot(res[case][L]["rho"][1], ref[case][1]) for L in counts)
    # the identity (7): the longitudinal flux is the charge (one Haar field at L = 6)
    T = LT.lattice(6)
    pf, cq = synth_flux("haar", rng, T, 6)
    Bt = static_ft(pf, 6)
    q123 = cq.reshape(12, 6, 6, 6, 4)[..., 3].sum(0).astype(float)
    Q = np.fft.fftn(q123)
    p = pvec(6)
    idv = max(abs(np.dot(p[j], Bt[j]) - 2 * np.pi * Q[tuple(np.array(K_FLAT[j]) % 6)]) for j in range(12))
    # the failing input: plaquettes summed from link angles without the branch
    fail = {case: {L: synth_set(case, L, 40, rng, nobranch=1) for L in (6,)} for case in ("uniform", "haar")}
    fails = all(fail[c][6]["rho"][0] == 0.0 and abs(fail[c][6]["Lam1"][0]) < 0.3 for c in fail)
    flat = lambda d: {str(L): {k: list(v) for k, v in d[L].items()} for L in d}  # noqa: E731
    return dict(values={c: flat(res[c]) for c in res}, targets={str(L): v for L, v in target.items()},
                cube_reference={k: list(v) for k, v in ref.items()}, checks=checks, identity_7_max_dev=float(idv),
                T1_ratio_10_6_photon={c: res[c][10]["T1"][0] / res[c][6]["T1"][0] for c in ("photon_nc", "photon_c")},
                met=bool(all(checks.values()) and idv < 1e-8),
                failing_input=dict(values={c: flat(fail[c]) for c in fail}, fails=bool(fails)))


def sector_rule(W, rho):
    secs = [tuple(int(v) for v in np.rint(w)) for w in W]
    zero = (0,) * 6
    vals, counts = np.unique(np.array(secs), axis=0, return_counts=True)
    j = int(np.argmax(counts))
    modal, share = tuple(int(v) for v in vals[j]), float(counts[j] / len(secs))
    zshare = sum(1 for t in secs if t == zero) / len(secs)
    ung = "ZERO" if zshare >= 0.9 else ("TRAPPED" if (modal != zero and share >= 0.9) else "UNSETTLED")
    st = "no state" if np.mean(rho) > 0.05 else ung
    return dict(state=st, ungated=ung, modal=list(modal), modal_share=share, zero_share=zshare, rho=float(np.mean(rho)),
                last_read_rule="TRAPPED" if secs[-1] != zero else "ZERO", nonzero_share=1 - zshare)


def c12(rng):
    T = LT.lattice(6)
    out = {}
    for case in ("haar", "uniform", "photon_c", "photon_q"):
        W, rho = [], []
        for i in range(100):
            pf, cq = synth_flux(case, rng, T, 6)
            W.append(sector_read(pf, T["dims"]))
            rho.append(np.abs(cq).mean())
        out[case] = sector_rule(np.array(W), np.array(rho))
    met = out["haar"]["state"] == "no state" and out["uniform"]["state"] == "no state" and \
        out["haar"]["ungated"] != "TRAPPED" and out["uniform"]["ungated"] != "TRAPPED" and \
        out["photon_c"]["state"] == "ZERO" and out["photon_q"]["state"] == "TRAPPED" and out["photon_q"]["modal"] == [1, 0, 0, 0, 0, 0]
    # the failing input: a rule on the last read alone reads a plasma TRAPPED whenever that read is nonzero
    fails = out["haar"]["nonzero_share"] > 0.2 and out["uniform"]["nonzero_share"] > 0.2
    return dict(cases=out, met=bool(met), failing_input=dict(
        last_read_rule_trapped_share={c: out[c]["nonzero_share"] for c in ("haar", "uniform")}, fails=bool(fails)))


def selftest(try_n):
    import time
    rng = np.random.default_rng(6200 + try_n)
    res = {}
    t0 = time.time()
    res.update(c1_c2_c3(rng))
    res["C4"] = c4()
    res["C5"] = c5()
    res["C6"] = c6(rng)
    res["C7"] = c7(rng)
    res["C12"] = c12(rng)
    res["try"] = try_n
    res["all_met"] = bool(all(res[k]["met"] for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C12")))
    res["all_failing_inputs_fail"] = bool(all(res[k]["failing_input"].get("fails", res[k]["failing_input"].get("drift_fails"))
                                               for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C12")))
    out = CK / f"controls_selftest_try{try_n}.json"
    out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    (CK / f"selftest_try{try_n}.wall.txt").write_text(f"{time.time() - t0:.0f} s\n")
    for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C12"):
        fi = res[k]["failing_input"]
        print(k, "met" if res[k]["met"] else "NOT MET", "| failing input fails:", fi.get("fails", fi.get("drift_fails")))
    return res



# ----------------------------------------------------------------------------- rows, ends, start rule, words

def all_rows():
    rows = json.loads(ROWS_FILE.read_text())["chains"]
    if GEN_FILE.exists():
        rows += json.loads(GEN_FILE.read_text())["chains"]
    return rows


def load_end(name):
    f = ENDS / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def chain_status(r):
    """NOT RUN, CAPPED, FAILED, or the end word with TRAPPED appended."""
    e = load_end(r["name"])
    if e is None:
        return dict(end="NOT RUN", trapped=False, finished=False, extended=False)
    if not e.get("finished"):
        return dict(end=e.get("end", "CAPPED"), trapped=False, finished=False, extended=bool(e.get("extended")))
    return dict(end=e["end"], trapped=bool(e["trapped"]), finished=True, extended=bool(e.get("extended")),
                sector=e.get("sector"), eps=e.get("eps"), acc=e.get("acceptance_measured"),
                cache_ok=e.get("cache_check", {}).get("ok", True))


QUANTS = {"cp3": ("rho", "chi", "T1u", "T2u", "Lam1"), "u1": ("rho", "cosf", "T1u", "T2u", "Lam1")}


def start_rule(chs, kind, L):
    """chs: list of (row, status). The start rule of § 5 at one size."""
    hot = [(r, st) for r, st in chs if r["start"] == "hot"]
    cold = [(r, st) for r, st in chs if r["start"] == "cold"]
    comp = lambda grp: [(r, st) for r, st in grp if st["end"] == "EQUILIBRATED" and not st["trapped"]]  # noqa: E731
    ch_, cc_ = comp(hot), comp(cold)
    hot_trapped = len(hot) > 0 and all(st["trapped"] for _, st in hot)
    cold_trapped = len(cold) > 0 and all(st["trapped"] for _, st in cold)
    ser = {r["name"]: load_series(r["name"]) for r, _ in ch_ + cc_}
    vals = {}
    within_ok = True
    within = []
    for lab, grp in (("hot", ch_), ("cold", cc_)):
        if grp:
            vals[lab] = set_values([ser[r["name"]] for r, _ in grp], kind, L)
            per = [set_values([ser[r["name"]]], kind, L) for r, _ in grp]
            for i in range(len(per)):
                for j in range(i + 1, len(per)):
                    for q in QUANTS[kind]:
                        ok = agree(per[i][q], per[j][q])
                        within.append((lab, grp[i][0]["name"], grp[j][0]["name"], q, ok))
                        within_ok &= ok
    between = {}
    if ch_ and cc_:
        for q in QUANTS[kind]:
            between[q] = agree(vals["hot"][q], vals["cold"][q])
    rho_agree = ("AGREE" if between.get("rho") else "DISAGREE") if between else "not compared"
    if ch_ and cc_ and all(between.values()) and within_ok:
        state, readset = "MET", ch_ + cc_
    elif ch_ and cc_:
        state, readset = "STARTS DISAGREE", []
    elif hot_trapped and not cold_trapped:
        state, readset = "COLD ONLY", (cc_ if within_ok else [])
    elif cold_trapped:
        state, readset = "FLUX TRAPPED", []
    else:
        state, readset = "NO COMPARISON", []
    read = set_values([ser[r["name"]] for r, _ in readset], kind, L) if readset else None
    return dict(state=state, hot_trapped=hot_trapped, cold_trapped=cold_trapped, n_hot_compared=len(ch_),
                n_cold_compared=len(cc_), between=between, within_ok=within_ok,
                within_fail=[w for w in within if not w[4]], rho_agreement=rho_agree, values=vals, read=read,
                read_chains=[r["name"] for r, _ in readset])


def cold_read(chs, kind, L):
    cold = [(r, st) for r, st in chs if r["start"] == "cold" and st["end"] == "EQUILIBRATED" and not st["trapped"]]
    if not cold:
        return None
    return set_values([load_series(r["name"]) for r, _ in cold], kind, L)


def subwords(rd, kind):
    """The sub-words of § 6 from the reads at L = 6 and 8 (rd[6], rd[8]: set values or None)."""
    out = dict(charge=None, line=None, flux=None, numbers={})
    if rd.get(6) is None or rd.get(8) is None:
        return out
    a, b = rd[6], rd[8]
    n = out["numbers"]
    n.update(rho6=a["rho"], rho8=b["rho"], Lam6=a["Lam1"], Lam8=b["Lam1"], R21_6=a["R21"], R21_8=b["R21"],
             R31_6=a["R31"], R31_8=b["R31"], T1_6=a["T1"], T1_8=b["T1"])
    if a["rho"][0] <= 0.05 and b["rho"][0] <= 0.05 and a["Lam1"][0] <= 0.10 and b["Lam1"][0] <= 0.10:
        out["charge"] = "DILUTE"
    elif a["rho"][0] >= 0.10 or b["rho"][0] >= 0.10 or a["Lam1"][0] >= 0.25 or b["Lam1"][0] >= 0.25:
        out["charge"] = "PLASMA"
    if kind == "cp3":
        n.update(chi6=a["chi"], chi8=b["chi"])
        r = ratio(b["chi"], a["chi"])
        n["chi_ratio"] = r
        prec = a["chi"][1] <= 0.10 * abs(a["chi"][0]) and b["chi"][1] <= 0.10 * abs(b["chi"][0])
        if prec and r[0] <= 1.3 and b["chi"][0] <= 64:
            out["line"] = "DISORDERED"
        elif prec and r[0] >= 2.0:
            out["line"] = "ORDERED"
    tr = ratio(b["T1"], a["T1"])
    n["T1_ratio"] = tr
    if (0.77 <= a["R21"][0] <= 1.30 and 0.77 <= b["R21"][0] <= 1.30 and 0.77 <= tr[0] <= 1.30 and
            a["R21"][1] <= 0.10 and b["R21"][1] <= 0.10 and tr[1] <= 0.10):
        out["flux"] = "FLAT"
    elif (a["R21"][0] >= 1.6 and a["R21"][1] <= 0.10) or (b["R21"][0] >= 1.6 and b["R21"][1] <= 0.10):
        out["flux"] = "SCREENED"
    return out


def point_word(rows, kind="cp3", required_ext=True):
    """The word of a point (§ 6) from its chains at L = 6 and 8 (L = 10 rows printed beside)."""
    by = {}
    for r in rows:
        by.setdefault(r["L"], []).append((r, chain_status(r)))
    res = dict(chains={r["name"]: dict(end=(st["end"] + (" TRAPPED" if st["trapped"] else "")) if st["finished"] else st["end"],
                                       extended=st["extended"]) for L in by for r, st in by[L]})
    main = {L: by.get(L, []) for L in (6, 8)}
    # CUT: a chain at L = 6 or 8, or a required extension or replacement, not run or capped
    cut = []
    for L, chs in main.items():
        for r, st in chs:
            if not st["finished"]:
                cut.append(r["name"])
            elif required_ext and st["end"] in ("DRIFTING", "SHORT") and not st["extended"]:
                cut.append(r["name"] + " (extension)")
        hot = [st for r, st in chs if r["start"] == "hot"]
        if required_ext and hot and all(st["trapped"] for st in hot) and not any(r["c"] in (4, 5) for r, _ in chs):
            cut.append(f"L{L} replacements")
    res["cut"] = cut
    sr = {L: start_rule(chs, kind, L) for L, chs in main.items() if chs}
    res["start_rule"] = {L: {k: v for k, v in s.items() if k not in ("values", "read")} for L, s in sr.items()}
    res["start_values"] = {L: s["values"] for L, s in sr.items()}
    res["rho_agreement"] = {L: s["rho_agreement"] for L, s in sr.items()}
    # the restricted-sector weight from the cold chains: beta_eff = 2 / T1, weight 6 exp(-pi^2 beta_eff)
    wts = {}
    for L, chs in main.items():
        cr = cold_read(chs, kind, L)
        if cr is not None and cr["T1"][0] > 0:
            be = 2.0 / cr["T1"][0]
            wts[L] = dict(beta_eff=be, weight=6 * np.exp(-np.pi ** 2 * be))
    res["sector_weight"] = wts
    res["restricted_sector"] = bool(any(v["weight"] > 0.05 for v in wts.values()))
    noteq = [r["name"] for L, chs in main.items() for r, st in chs
             if st["finished"] and not st["trapped"] and st["end"] in ("DRIFTING", "SHORT", "FAILED")]
    noteq += [r["name"] for L, chs in main.items() for r, st in chs if st["end"] == "FAILED"]
    res["not_equilibrated"] = sorted(set(noteq))
    rd = {L: (sr[L]["read"] if L in sr else None) for L in (6, 8)}
    res["sub"] = subwords(rd, kind)
    hot_trapped_any = any(sr[L]["hot_trapped"] for L in sr)
    cold_sub = None
    if hot_trapped_any:
        cold_sub = subwords({L: cold_read(main[L], kind, L) for L in (6, 8)}, kind)
        res["cold_sub"] = cold_sub
    coulomb3 = lambda sw: sw is not None and sw["charge"] == "DILUTE" and sw["line"] == "DISORDERED" and sw["flux"] == "FLAT"  # noqa: E731
    if cut:
        w = "CUT"
    elif res["not_equilibrated"]:
        w = "NOT EQUILIBRATED"
    elif hot_trapped_any and coulomb3(cold_sub):
        w = "COULOMB ON COLD STARTS"
    elif any(sr[L]["state"] == "FLUX TRAPPED" for L in sr) or hot_trapped_any:
        w = "FLUX TRAPPED"
    elif any(sr[L]["state"] == "STARTS DISAGREE" for L in sr):
        w = "STARTS DISAGREE"
    elif coulomb3(res["sub"]):
        w = "COULOMB CANDIDATE"
    elif res["sub"]["charge"] == "PLASMA" or res["sub"]["line"] == "ORDERED" or res["sub"]["flux"] == "SCREENED":
        w = "NOT COULOMB"
    else:
        w = "no label"
    res["word"] = w
    if w == "NOT EQUILIBRATED":
        # the reading of the review of 2026-11-30: a point with a compared chain DRIFTING, SHORT or FAILED withholds its
        # sub-words; their values on the equilibrated chains are printed beside, never read
        res["sub_printed_beside"] = res["sub"]
        res["sub"] = dict(charge=None, line=None, flux=None, numbers={}, withheld="NOT EQUILIBRATED")
    # L = 10 rows, printed beside
    if 10 in by:
        st10 = start_rule(by[10], kind, 10)
        res["L10"] = dict(start_rule={k: v for k, v in st10.items() if k not in ("values", "read")})
        if st10["read"] is not None and rd.get(6) is not None:
            res["L10"]["chi10_over_chi6"] = ratio(st10["read"]["chi"], rd[6]["chi"])
            res["L10"]["read"] = {k: st10["read"][k] for k in ("rho", "chi", "Lam1", "R21", "T1")}
    return res


def c8_c11_stage0(try_n, amended=False, out_file=None):
    """C8 to C11 from the stage-0 chains. amended=True reads C10 and C11 by the amendment of 2026-11-30 (C10 at
    beta = 1.1 in the form of beta = 1.5; C10 at beta = 0.9 PLASMA at either size whose start rule is met; C11 against
    the fixed 20000-field reference); amended=False is the rule of § 4 as read at try 1."""
    from scipy.special import iv
    rows = [r for r in all_rows() if r["stage"] in ("0", "0f")]
    grp = {}
    for r in rows:
        grp.setdefault(r["p"], []).append(r)
    out = dict(rows={}, chains={})
    for p, rs in grp.items():
        for r in rs:
            st = chain_status(r)
            out["chains"][r["name"]] = dict(end=st["end"], trapped=st["trapped"], eps=st.get("eps"), acc=st.get("acc"),
                                            sector=(st.get("sector") or {}).get("state"))

    def cold_mean(p, key, Ls=(6, 8)):
        v = {}
        for L in Ls:
            cs = [r for r in grp[p] if r["L"] == L and r["start"] == "cold" and chain_status(r)["finished"]]
            if len(cs) == 0:
                v[L] = None
                continue
            vals = set_values([load_series(r["name"]) for r in cs], "u1", L)
            v[L] = vals[key]
        return v
    u = iv(1, 0.5) / iv(0, 0.5)
    t8 = u + 4 * u ** 5
    c8 = cold_mean(900, "cosf")
    c8f = cold_mean(990, "cosf", (6,))
    out["C8"] = dict(target=t8, values=c8, met=bool(all(v is not None and abs(v[0] - t8) <= 0.004 for v in c8.values())),
                     failing_input=dict(values=c8f, fails=bool(abs(c8f[6][0] - t8) > 0.004)))
    c9 = cold_mean(904, "cosf")
    c9f = cold_mean(991, "cosf", (6,))
    out["C9"] = dict(target=1 - 1 / 16, values=c9,
                     met=bool(all(v is not None and abs((1 - v[0]) - 0.0625) <= 0.004 for v in c9.values())),
                     failing_input=dict(values=c9f, fails=bool(abs((1 - c9f[6][0]) - 0.0625) > 0.004)))
    c10 = {}
    need = {901: ("PLASMA", None, False), 902: ("DILUTE", "FLAT", bool(amended)), 903: ("DILUTE", "FLAT", True), 905: ("DILUTE", "SCREENED", True)}
    ok10 = True
    for p, (ch, fl, trap_ok) in need.items():
        pw = point_word(grp[p], "u1", required_ext=False)
        sr = pw["start_rule"]
        rd_ok = all(sr[L]["state"] == "MET" or (trap_ok and sr[L]["state"] == "COLD ONLY") for L in sr)
        if any(sr[L]["state"] == "COLD ONLY" for L in sr):
            sub = subwords({L: (cold_read([(r, chain_status(r)) for r in grp[p] if r["L"] == L], "u1", L)
                                if sr[L]["state"] == "COLD ONLY" else start_rule([(r, chain_status(r)) for r in grp[p] if r["L"] == L], "u1", L)["read"])
                            for L in (6, 8)}, "u1")
        else:
            sub = pw["sub"]
        plasma_sizes = []
        if p == 901 and amended:
            for L in (6, 8):
                if sr[L]["state"] == "MET":
                    rdL = start_rule([(r, chain_status(r)) for r in grp[p] if r["L"] == L], "u1", L)["read"]
                    if rdL["rho"][0] >= 0.10 or rdL["Lam1"][0] >= 0.25:
                        plasma_sizes.append(L)
            met = len(plasma_sizes) > 0
        elif p == 901:
            met = sub["charge"] == "PLASMA"
        else:
            met = rd_ok and sub["charge"] == ch and sub["flux"] == fl
        ok10 &= met
        c10[p] = dict(required=[ch, fl, "start rule met" + (" or every hot chain TRAPPED" if trap_ok else "")],
                      sub=dict(charge=sub["charge"], flux=sub["flux"]), numbers=sub["numbers"],
                      start_rule={L: sr[L]["state"] for L in sr}, rho_agreement=pw["rho_agreement"],
                      hot_trapped={L: sr[L]["hot_trapped"] for L in sr}, met=bool(met), **_detail(grp[p], sr, pw))
        if p == 901 and amended:
            c10[p]["plasma_at_sizes_with_start_rule_met"] = plasma_sizes
    # rows read but not in C10's list: beta = 0.5 and 4 (printed)
    for p in (900, 904):
        pw = point_word(grp[p], "u1", required_ext=False)
        c10[p] = dict(sub=dict(charge=pw["sub"]["charge"], flux=pw["sub"]["flux"]), numbers=pw["sub"]["numbers"],
                      start_rule={L: pw["start_rule"][L]["state"] for L in pw["start_rule"]},
                      hot_trapped={L: pw["start_rule"][L]["hot_trapped"] for L in pw["start_rule"]}, printed_only=True,
                      **_detail(grp[p], pw["start_rule"], pw))
    # failing input: the readers without the branch at beta = 0.9
    fr = [r for r in grp[992]]
    fsub = {}
    for r in fr:
        s = load_series(r["name"]) if chain_status(r)["finished"] else None
        if s is not None:
            v = set_values([s], "u1", 6)
            fsub[r["name"]] = dict(rho=v["rho"], Lam1=v["Lam1"])
    fails10 = all(v["rho"][0] < 0.10 and v["Lam1"][0] < 0.25 for v in fsub.values()) and len(fsub) > 0
    out["C10"] = dict(rows={str(k): v for k, v in c10.items()}, met=bool(ok10),
                      failing_input=dict(values=fsub, fails=bool(fails10), reads="not PLASMA at beta = 0.9"))
    # C11: the CP3 null row
    st = json.loads((CK / "controls_selftest_try1.json").read_text()) if not (CK / f"controls_selftest_try{try_n}.json").exists() \
        else json.loads((CK / f"controls_selftest_try{try_n}.json").read_text())
    hv = st["C7"]["values"]["haar"]
    if amended:
        hv = json.loads(REF_FILE.read_text())["reference"]
    pw = point_word(grp[906], "cp3", required_ext=False)
    c11 = {}
    ok11 = True
    for L in (6, 8):
        s_ = pw["start_rule"][L]["state"]
        rd = start_rule([(r, chain_status(r)) for r in grp[906] if r["L"] == L], "cp3", L)["read"]
        if rd is None:
            c11[L] = dict(start_rule=s_, met=False)
            ok11 = False
            continue
        chi = rd["chi"]
        m = s_ == "MET" and abs(chi[0] - 1) <= 3 * chi[1] and chi[1] <= 0.03
        for q, key in (("rho", "rho"), ("R21", "R21"), ("Lam1", "Lam1")):
            ref = hv[str(L)][key]
            m &= abs(rd[q][0] - ref[0]) <= 3 * np.hypot(rd[q][1], ref[1])
        c11[L] = dict(start_rule=s_, chi=chi, rho=rd["rho"], R21=rd["R21"], Lam1=rd["Lam1"],
                      synthetic_haar={k: hv[str(L)][k] for k in ("rho", "R21", "Lam1")}, met=bool(m))
        ok11 &= bool(m)
    ff = {}
    for r in grp[993]:
        if chain_status(r)["finished"]:
            v = set_values([load_series(r["name"])], "cp3", 6)
            ff[r["name"]] = v["chi"]
    out["C11"] = dict(sizes={str(k): v for k, v in c11.items()}, met=bool(ok11),
                      failing_input=dict(chi=ff, fails=bool(len(ff) > 0 and all(abs(v[0] - 1) > 3 * max(v[1], 1e-12) for v in ff.values()))))
    # the aligning row (X7): its line sub-word on the cold chains
    al = subwords({L: cold_read([(r, chain_status(r)) for r in grp[907] if r["L"] == L], "cp3", L) for L in (6, 8)}, "cp3")
    pwa = point_word(grp[907], "cp3", required_ext=False)
    out["aligning"] = dict(cold_sub=al, point=dict(word=pwa["word"], sub=pwa["sub"], start_rule={L: pwa["start_rule"][L]["state"] for L in pwa["start_rule"]}))
    out["try"] = try_n
    out["rules"] = "amended 2026-11-30" if amended else "§ 4 as written"
    out["all_met"] = bool(out["C8"]["met"] and out["C9"]["met"] and out["C10"]["met"] and out["C11"]["met"])
    of = Path(out_file) if out_file else CK / f"controls_stage0_try{try_n}.json"
    assert out_file or not of.exists(), "a control record is never written over"
    of.write_text(json.dumps(out, indent=1, default=_js) + "\n")
    for k in ("C8", "C9", "C10", "C11"):
        print(k, "met" if out[k]["met"] else "NOT MET", "| failing input fails:", out[k]["failing_input"]["fails"])
    print("aligning row, cold chains:", al["charge"], al["line"], al["flux"])
    return out


def _detail(rows, sr, pw):
    """Printed beside a stage-0 row: per size and start, the set values; the failed agreements; each chain's end."""
    d = dict(start_values=pw["start_values"], within_fail={L: sr[L]["within_fail"] for L in sr},
             between={L: sr[L]["between"] for L in sr})
    ch = {}
    for r in rows:
        st = chain_status(r)
        if st["finished"]:
            v = set_values([load_series(r["name"])], r["kind"], r["L"])
            ch[r["name"]] = dict(end=st["end"], trapped=st["trapped"], sector=(st.get("sector") or {}).get("modal"),
                                 values={k: v[k] for k in ("rho", "cosf", "T1u", "T2u", "Lam1", "R21")})
    d["chain_values"] = ch
    return d


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)



# ----------------------------------------------------------------------------- summary and plots

WORDS = ["COULOMB CANDIDATE", "COULOMB ON COLD STARTS", "NOT COULOMB", "STARTS DISAGREE", "FLUX TRAPPED",
         "NOT EQUILIBRATED", "no label", "CUT"]
WCOL = dict(zip(WORDS, ["#257de0", "#00b894", "#f47230", "#ee7fac", "#6a4ce2", "#f2a600", "#bdbdbd", "#ffffff"]))
CANDS = ("COULOMB CANDIDATE", "COULOMB ON COLD STARTS")


def latest(prefix):
    fs = sorted(CK.glob(f"{prefix}_try*.json"), key=lambda f: int(f.stem.split("try")[1]))
    return json.loads(fs[-1].read_text()) if fs else None


def _round(o, n=6):
    if isinstance(o, float):
        return float(f"{o:.{n}g}") if np.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _round(v, n) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, n) for v in o]
    if isinstance(o, (np.floating,)):
        return _round(float(o), n)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


SUMMARY_RERUN = DATA / "m5_62_c_summary_rerun.json"


def summary(rerun=False):
    """The summary of the first run (stage-0 controls at try 1, m5_62_c_summary.json) or of the rerun under the
    amendment of 2026-11-30 (try 2, amended rules, m5_62_c_summary_rerun.json); the selftests stand at try 1."""
    rows = all_rows()
    st0 = json.loads((CK / f"controls_stage0_try{2 if rerun else 1}.json").read_text())
    sft = json.loads((CK / "controls_selftest_try1.json").read_text())
    pts = json.loads(ROWS_FILE.read_text())["meta"]["points"]
    chains = []
    for r in rows:
        st = chain_status(r)
        sec = st.get("sector") or {}
        chains.append(dict(name=r["name"], stage=r["stage"], p=r["p"], L=r["L"], c=r["c"], start=r["start"], seed=r["seed"],
                           end=st["end"], trapped=st["trapped"], extended=st["extended"], sector_state=sec.get("state"),
                           modal_sector=sec.get("modal"), sector_changes=sec.get("sector_changes"),
                           eps=st.get("eps"), acceptance=st.get("acc"),
                           couplings={k: r[k] for k in ("bf", "mm", "w", "c0", "beta", "kappa", "mode", "nobranch") if k in r}))
    controls_met = bool(sft and sft["all_met"] and st0 and st0["all_met"])
    unmet = [k for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C12") if sft and not sft[k]["met"]] + \
        [k for k in ("C8", "C9", "C10", "C11") if st0 and not st0[k]["met"]]
    sampler_guards = [k for k in unmet if k in ("C1", "C2", "C3", "C4", "C5", "C11")]
    gate = None if not sampler_guards else ("not run: by the rule of § 4 (" + ", ".join(sampler_guards) + " not met; "
                                            "C1 to C5 and C11 guard the CP3 sampler, so no CP3 row runs)")
    withheld = {k: dict(C6="the line sub-words", C7="the charge and flux sub-words", C8="the charge and flux sub-words",
                        C9="the charge and flux sub-words", C10="the charge and flux sub-words",
                        C12="the sector state").get(k) for k in unmet if k not in sampler_guards}
    for c in chains:
        if c["stage"] not in ("0", "0f") and c["end"] == "NOT RUN" and gate:
            c["reason"] = gate
    points = []
    for pt in pts:
        prs = [r for r in rows if r["stage"] in ("1", "1b", "2a", "2c") and r["p"] == pt["p"]]
        if gate:
            points.append(dict(p=pt["p"], mm=pt["mm"], bf=pt["bf"], w=pt["w"], c0=pt["c0"], word="NOT RUN", reason=gate,
                               sub=dict(charge=None, line=None, flux=None, numbers={}), restricted_sector=False))
            continue
        pw = point_word(prs, "cp3")
        points.append(dict(p=pt["p"], mm=pt["mm"], bf=pt["bf"], w=pt["w"], c0=pt["c0"], word=pw["word"],
                           sub=pw["sub"], sub_printed_beside=pw.get("sub_printed_beside"), cold_sub=pw.get("cold_sub"), start_rule=pw["start_rule"],
                           rho_agreement=pw["rho_agreement"], sector_weight=pw["sector_weight"],
                           restricted_sector=pw["restricted_sector"], cut=pw["cut"], not_equilibrated=pw["not_equilibrated"],
                           chains=pw["chains"], L10=pw.get("L10"), start_values=pw["start_values"]))
    ladder = []
    lps = sorted({r["p"] for r in rows if r["stage"] in ("2b",)})
    for p in lps:
        prs = [r for r in rows if r["p"] == p and r["stage"] in ("2b", "2c", "2d")]
        r0 = prs[0]
        pw = point_word(prs, "cp3")
        ladder.append(dict(p=p, mm=r0["mm"], bf=r0["bf"], w=r0["w"], c0=r0["c0"], word=pw["word"], sub=pw["sub"],
                           start_rule=pw["start_rule"], rho_agreement=pw["rho_agreement"],
                           restricted_sector=pw["restricted_sector"], chains=pw["chains"], L10=pw.get("L10")))
    # the run word
    from collections import Counter
    wc = Counter(x["word"] for x in points)
    lc = Counter(x["word"] for x in ladder)
    n_nc = wc.get("NOT COULOMB", 0)
    if not controls_met:
        rw = "NOT READ"
    elif wc.get("COULOMB CANDIDATE", 0) or lc.get("COULOMB CANDIDATE", 0):
        rw = "A WINDOW CANDIDATE IN THE SCANNED GRID"
    elif wc.get("COULOMB ON COLD STARTS", 0) or lc.get("COULOMB ON COLD STARTS", 0):
        rw = "COULOMB ON COLD STARTS ONLY"
    elif n_nc == 48:
        rw = "NO WINDOW IN THE SCANNED GRID"
    else:
        rw = f"NO WINDOW AMONG THE {n_nc} POINTS READ"
    run = dict(word=rw, controls_not_met=unmet, rows_withheld_by=sampler_guards, other_controls_withhold=withheld, n_read_not_coulomb=n_nc, of=48, point_words=dict(wc), ladder_words=dict(lc),
               restricted_sector_points=sum(1 for x in points if x["restricted_sector"]),
               restricted_sector_ladder=sum(1 for x in ladder if x["restricted_sector"]))
    # the expectations of § 8
    tries = []
    if sft:
        tries.append(sft["try"])
    if st0:
        tries.append(st0["try"])
    x = {}
    x["X1"] = dict(met=bool(controls_met and all(t == 1 for t in tries)), tries=dict(selftest=sft and sft["try"], stage0=st0 and st0["try"]))
    ncand = wc.get("COULOMB CANDIDATE", 0) + lc.get("COULOMB CANDIDATE", 0)
    x["X2"] = dict(met=(ncand == 0) if controls_met else None, candidates=ncand, scored=bool(controls_met))
    m38 = [q for q in points if q["mm"] == 3.8]
    reached = [q for q in m38 if q["word"] not in ("CUT", "NOT EQUILIBRATED") and q["sub"]["numbers"]]
    contra = [q["p"] for q in reached if q["sub"]["charge"] != "DILUTE"]
    x["X3"] = dict(met=(len(contra) == 0) if reached else None, reached=len(reached), contradicting=contra,
                   scored=len(reached) > 0)
    x4 = [q for q in points if q["c0"] == 0.5 and q["bf"] >= 2]
    lines = {q["p"]: q["sub"]["line"] for q in x4}
    x["X4"] = dict(lines=lines, contradicted=any(v == "DISORDERED" for v in lines.values()),
                   met=all(v == "ORDERED" for v in lines.values()) if any(v is not None for v in lines.values()) else None,
                   scored=any(v is not None for v in lines.values()))
    n5 = sum(wc.get(k, 0) for k in ("STARTS DISAGREE", "NOT EQUILIBRATED", "FLUX TRAPPED", "COULOMB ON COLD STARTS"))
    x["X5"] = dict(met=(n5 >= 12) if controls_met else None, count=n5, scored=bool(controls_met))
    trapped_u1 = [c["name"] for c in chains if c["stage"] == "0" and c["p"] in (903, 904) and c["start"] == "hot" and c["trapped"]]
    x["X6"] = dict(met=len(trapped_u1) > 0, trapped_hot_chains=trapped_u1)
    al = st0["aligning"]["cold_sub"]["line"] if st0 else None
    x["X7"] = dict(met=al == "ORDERED", line_on_cold_chains=al)
    x["X8"] = dict(met=rw.startswith("NO WINDOW AMONG THE") and n_nc < 48, run_word=rw)
    if rerun:
        x = rerun_scores(points, ladder, chains, st0, rw, n_nc, wc, lc)
    led = json.loads((CK / "queued_ledger.json").read_text())
    done_units = dict(cp3=0, u1=0)
    for r in rows:
        e = load_end(r["name"])
        if e is not None and e.get("units_updated"):
            done_units[r["kind"]] += e["units_updated"]
    out = dict(plan="tasks/m5_59_task_details.md (part C of M5.62)" + (", rerun under the amendment of 2026-11-30" if rerun else ""), scripts=["m5_62_c_lattice.py", "m5_62_c_reads.py",
               "m5_62_c_chain.py", "m5_62_c_queue.py"], rows=[f.name for f in (ROWS_FILE, GEN_FILE) if f.exists()],
               controls=dict(selftest=_slim_selftest(sft), stage0=_slim_stage0(st0), all_met=controls_met),
               run=run, points=points, ladder=ladder, expectations=x,
               counts=dict(queued_cp3_site_updates=led["cp3"], queued_u1_link_updates=led["u1"],
                           completed_cp3_site_updates=done_units["cp3"], completed_u1_link_updates=done_units["u1"],
                           cap_each=1.2e11, not_run_by_count_cap=led.get("not_run_cap", [])),
               chains=chains)
    if rerun:
        ref = json.loads(REF_FILE.read_text())
        out["amended_reference"] = {k: ref[k] for k in ("seed", "fields", "blocks", "reference", "jackknife_err",
                                                         "cube_reference", "check")}
        out["amended_reference"]["failing_input"] = dict(what=ref["failing_input"]["what"], fails=ref["failing_input"]["fails"])
        out["stage0_try1_outcome"] = dict(C10="not met", C11="not met", record="m5_62_c_summary.json")
    target = SUMMARY_RERUN if rerun else SUMMARY
    target.write_text(json.dumps(_round(out), indent=None, separators=(",", ":"), default=_js) + "\n")
    print("summary", target.name, target.stat().st_size, "bytes;", rw, dict(wc), dict(lc))
    plots(out, suffix="_rerun" if rerun else "")
    return out


def rerun_scores(points, ladder, chains, st0, rw, n_nc, wc, lc):
    """The expectations of § 8 under one rule (the review of 2026-11-30): "wrong" when the event of the Contradicted By
    column occurred; "right" when the expectation's sentence holds on every point it names; otherwise "not
    contradicted", with the counts. X1 is scored on the first try."""
    rule = ("wrong when the event of the Contradicted By column occurred; right when the sentence holds on every point "
            "it names; otherwise not contradicted, with the counts; X1 on the first try")
    x = {}
    x["X1"] = dict(outcome="wrong", event="C10 and C11 met only at try 2 under the amended rules")
    allp = points + ladder
    cand = [q["p"] for q in allp if q["word"] == "COULOMB CANDIDATE"]
    x["X2"] = dict(outcome="wrong" if cand else "right", candidates=cand)
    m38 = [q for q in points if q["mm"] == 3.8]
    ev3 = [q["p"] for q in m38 if q["sub"]["charge"] in ("PLASMA", None)]
    x["X3"] = dict(outcome="wrong" if ev3 else "right", event_points=ev3,
                   withheld=[q["p"] for q in m38 if q["sub"]["charge"] is None],
                   plasma=[q["p"] for q in m38 if q["sub"]["charge"] == "PLASMA"], of=len(m38))
    x4 = [q for q in points if q["c0"] == 0.5 and q["bf"] >= 2]
    lines = {q["p"]: q["sub"]["line"] for q in x4}
    dis = [p for p, v in lines.items() if v == "DISORDERED"]
    allord = all(v == "ORDERED" for v in lines.values())
    x["X4"] = dict(outcome="wrong" if dis else ("right" if allord else "not contradicted"), lines=lines,
                   ordered=sum(1 for v in lines.values() if v == "ORDERED"), of=len(lines),
                   withheld=[p for p, v in lines.items() if v is None])
    n5 = sum(wc.get(k, 0) for k in ("STARTS DISAGREE", "NOT EQUILIBRATED", "FLUX TRAPPED", "COULOMB ON COLD STARTS"))
    x["X5"] = dict(outcome="wrong" if n5 < 12 else "right", count=n5)
    tr = [c["name"] for c in chains if c["stage"] == "0" and c["p"] in (903, 904) and c["start"] == "hot" and c["trapped"]]
    x["X6"] = dict(outcome="right" if tr else "wrong", trapped_hot_chains=tr)
    al = st0["aligning"]["cold_sub"]["line"]
    x["X7"] = dict(outcome="right" if al == "ORDERED" else ("wrong" if al is not None else "not contradicted"),
                   line_on_cold_chains=al)
    ok8 = rw.startswith("NO WINDOW AMONG THE") and n_nc < 48
    x["X8"] = dict(outcome="right" if ok8 else "wrong", run_word=rw)
    for k in x:
        x[k]["met"] = {"right": True, "wrong": False}.get(x[k]["outcome"])
    x["rule"] = rule
    return x


def _slim_selftest(s):
    if not s:
        return None
    k7 = s["C7"]
    return dict(try_=s["try"], all_met=s["all_met"], C1=s["C1"], C2=s["C2"], C3=s["C3"], C4=s["C4"], C5=s["C5"],
                C6=dict(chi=s["C6"]["chi"], noise_ratio_8_6=s["C6"]["noise_ratio_8_6"], met=s["C6"]["met"],
                        failing_input=s["C6"]["failing_input"]),
                C7=dict(values=k7["values"], targets=k7["targets"], cube_reference=k7["cube_reference"], checks=k7["checks"],
                        identity_7_max_dev=k7["identity_7_max_dev"], T1_ratio_10_6_photon=k7["T1_ratio_10_6_photon"],
                        met=k7["met"], failing_input=k7["failing_input"]), C12=s["C12"])


def _slim_stage0(s):
    if not s:
        return None
    return {k: s[k] for k in ("C8", "C9", "C10", "C11", "aligning", "try", "all_met", "chains")}


def plots(out, suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    PLOTS.mkdir(exist_ok=True)
    if out["run"]["word"] == "NOT READ":
        print("no grid plot: no stage-1 point was run")
    else:
        grid_plot(out, plt, Patch)
    controls_plot(out, plt, suffix)
    fields_plot(out, suffix)


def grid_plot(out, plt, Patch):
    fig, axs = plt.subplots(1, 4, figsize=(17, 5.6), constrained_layout=True)
    combos = [(1.0, 0.25), (1.0, 0.5), (4.0, 0.25), (4.0, 0.5)]
    for ax, (w, c0) in zip(axs, combos):
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(-0.5, 2.5)
        for q in out["points"]:
            if q["w"] != w or q["c0"] != c0:
                continue
            i = [0.5, 1.0, 2.0, 4.0].index(q["bf"])
            j = [1.4, 2.6, 3.8].index(q["mm"])
            ax.add_patch(plt.Rectangle((i - 0.48, j - 0.48), 0.96, 0.96, fc=WCOL[q["word"]], ec="#555555", lw=0.6,
                                       alpha=0.55))
            sw = q["sub"]
            beside = q.get("sub_printed_beside")
            if beside:
                sw = beside
            n = sw.get("numbers") or {}
            lines = [f"p{q['p']}", q["word"].replace("COULOMB ", "C. ").replace("NOT EQUILIBRATED", "NOT EQUIL.")]
            ab = dict(DILUTE="DIL", PLASMA="PLA", DISORDERED="DIS", ORDERED="ORD", FLAT="FLAT", SCREENED="SCR")
            if beside:
                lines.append("[beside]")
            lines.append(" / ".join(ab.get(sw.get(k), "-") for k in ("charge", "line", "flux")))
            if n:
                lines.append(f"rho {n['rho6'][0]:.3f}, {n['rho8'][0]:.3f}")
                if "chi_ratio" in n:
                    lines.append(f"chi8/chi6 {n['chi_ratio'][0]:.2f}")
                lines.append(f"R21 {n['R21_6'][0]:.2f}, {n['R21_8'][0]:.2f}")
            ax.text(i, j, "\n".join(lines), ha="center", va="center", fontsize=6.3)
        ax.set_xticks(range(4), ["0.5", "1", "2", "4"])
        ax.set_yticks(range(3), ["1.4", "2.6", "3.8"])
        ax.set_xlabel(r"$\beta_f$")
        ax.set_ylabel(r"$\mu_m$")
        ax.set_title(f"w = {w:g}, c0 = {c0:g}")
    fig.legend(handles=[Patch(fc=WCOL[k], ec="#555555", alpha=0.55, label=k) for k in WORDS], loc="lower center",
               ncol=8, fontsize=8, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"Part C of M5.62: the word of each stage-1 point; sub-words charge / line / flux (DIL dilute, PLA plasma, "
                 f"DIS disordered, ORD ordered, SCR screened; [beside]: withheld, printed beside); rho and R21 at L = 6, 8. "
                 f"Run word: {out['run']['word']}", fontsize=10)
    fig.savefig(PLOTS / "m5_62_c_grid.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def controls_plot(out, plt, suffix=""):
    st0 = out["controls"]["stage0"]
    if st0:
        fig, axs = plt.subplots(1, 5, figsize=(21, 4.2), constrained_layout=True)
        ax = axs[0]
        for k, (key, tgt) in enumerate((("C8", st0["C8"]["target"]), ("C9", st0["C9"]["target"]))):
            for L, mk in ((6, "o"), (8, "s")):
                v = st0[key]["values"].get(str(L)) or st0[key]["values"].get(L)
                if v:
                    ax.errorbar(k + (L - 7) * 0.08, v[0] - tgt, yerr=v[1], fmt=mk, color="#257de0", ms=8, label=f"L = {L}" if k == 0 else None)
        ax.axhspan(-0.004, 0.004, color="#bdbdbd", alpha=0.4, label="the band")
        ax.set_xticks([0, 1], ["C8 (beta 0.5)", "C9 (beta 4)"])
        ax.set_ylabel(r"$\langle \cos f \rangle$ minus the reference")
        ax.legend(fontsize=8)
        ax.set_title("C8, C9: U(1) plaquette, cold chains")
        rws = st0["C10"]["rows"]
        order = [("900", 0.5), ("901", 0.9), ("902", 1.1), ("903", 1.5), ("904", 4.0), ("905", 1.5)]
        cols = {"cold": "#257de0", "hot": "#f47230"}
        for ax, key, lab, band in ((axs[1], "rho", r"$\rho_m$ per chain", (0.05, 0.10)),
                                   (axs[2], "R21", r"$R_{21}$ per chain", (0.77, 1.30, 1.6))):
            seen = set()
            for i, (p, b) in enumerate(order):
                for nm, cv in rws[p]["chain_values"].items():
                    L = int(nm.split("_L")[1].split("_")[0])
                    c = int(nm.rsplit("_c", 1)[1])
                    stt = "cold" if c in (0, 1) else "hot"
                    v = cv["values"][key]
                    lab_ = f"{stt}, L = {L}" + (", TRAPPED" if cv["trapped"] else "")
                    ax.errorbar(i + (L - 7) * 0.15 + (c - 2.5) * 0.025, v[0], yerr=v[1], fmt="o" if L == 6 else "s",
                                mfc=cols[stt] if not cv["trapped"] else "white", mec=cols[stt], ecolor=cols[stt], ms=6,
                                label=lab_ if lab_ not in seen else None)
                    seen.add(lab_)
            ax.set_xticks(range(6), [f"b {b:g}" + (", k 8" if p == "905" else "") for p, b in order], fontsize=8)
            for y in band:
                ax.axhline(y, color="#777777", lw=0.8, ls="--")
            ax.set_ylabel(lab)
            if key == "rho":
                ax.set_yscale("symlog", linthresh=1e-3)
            ax.legend(fontsize=6.5, ncol=2)
        axs[1].set_title(r"C10: $\rho_m$ of every U(1) chain (bands 0.05, 0.10)", fontsize=9)
        axs[2].set_title(r"C10: $R_{21}$ of every chain (FLAT 0.77 to 1.30, SCREENED from 1.6)", fontsize=9)
        ax = axs[3]
        c11 = st0["C11"]["sizes"]
        for i, L in enumerate(("6", "8")):
            if "chi" in c11[L]:
                ax.errorbar(i, c11[L]["chi"][0], yerr=c11[L]["chi"][1], fmt="o", color="#257de0", ms=8,
                            label=r"C11: $\chi$ of the null row" if i == 0 else None)
        al = st0["aligning"]["cold_sub"]["numbers"]
        if al and "chi6" in al:
            ax.errorbar([0, 1], [al["chi6"][0], al["chi8"][0]], yerr=[al["chi6"][1], al["chi8"][1]], fmt="s", color="#f47230",
                        ms=8, label=r"aligning row, cold chains: $\chi$")
        ax.axhline(1, color="#777777", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_xticks([0, 1], ["L = 6", "L = 8"])
        ax.set_ylabel(r"$\chi = L^3 \langle \Omega_t^2 \rangle$")
        ax.legend(fontsize=8)
        ax.set_title("C11 and the aligning row")
        ax = axs[4]
        for i, L in enumerate(("6", "8")):
            if "R21" not in c11[L]:
                continue
            for j, (q, mk) in enumerate((("R21", "o"), ("Lam1", "s"))):
                v, ref = c11[L][q], c11[L]["synthetic_haar"][q]
                ax.errorbar(i + j * 0.3 - 0.05, v[0], yerr=v[1], fmt=mk, color="#257de0", ms=7,
                            label=f"null row: {q}" if i == 0 else None)
                ax.errorbar(i + j * 0.3 + 0.05, ref[0], yerr=ref[1], fmt=mk, mfc="white", mec="#f47230", ecolor="#f47230",
                            ms=7, label=(f"fixed reference, 20000 fields: {q}" if suffix else f"synthetic Haar (selftest): {q}") if i == 0 else None)
        ax.set_xticks([0.15, 1.15], ["L = 6", "L = 8"])
        ax.legend(fontsize=7)
        ax.set_title(r"C11: $R_{21}$ and $\Lambda_1$ against " + ("the amended reference" if suffix else "the synthetic Haar values"), fontsize=9)
        fig.savefig(PLOTS / f"m5_62_c_controls{suffix}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)


def _field_maps(name, L, kind="cp3"):
    """Cross-sections on the plane x0 = 0, x1 = 0 of an end field: the order |z . n|^2 against the slice's leading
    direction, and the flux f_23."""
    ck = CK / "ckpt" / f"{name}.ckpt.npz"
    d = np.load(ck, allow_pickle=False)
    z = d["field"]
    return _maps_of(z, L)


def _maps_of(z, L):
    T = LT.lattice(L)
    V = T["V"]
    zz = z.reshape(2 * L, L, L, L, 4)
    sl = zz[0].reshape(-1, 4)
    P = sl.T @ sl.conj() / len(sl)
    ev, evec = np.linalg.eigh(P)
    n = evec[:, -1]
    ordm = np.abs(zz[0, 0] @ n.conj()) ** 2
    lth, lu2, pf, pn, pc, cq = LT.init_caches(z, *LT.cp3_args(T)[:5])
    f23 = pf.reshape(2 * L, L, L, L, 6)[0, 0, :, :, 5]
    return ordm, f23


def fields_plot(out, suffix=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    picks = []
    g = np.random.default_rng(100906012)
    picks.append(("null row, hot chain c2, start", _maps_of(LT.haar(g, 2 * 8 * 8 ** 3), 8)))
    for nm, lab in (("0_906_cp3_L8_c2", "null row, hot chain c2, end"), ("0_907_cp3_L8_c0", "aligning row, cold chain, end")):
        if (CK / "ckpt" / f"{nm}.ckpt.npz").exists():
            picks.append((lab, _field_maps(nm, 8)))
    seen = set()
    for q in out["points"]:
        if q["word"] in seen or q["word"] == "CUT":
            continue
        nm = f"1_{q['p']:03d}_L8_c2"
        if (CK / "ckpt" / f"{nm}.ckpt.npz").exists() and load_end(nm) and load_end(nm).get("finished"):
            seen.add(q["word"])
            picks.append((f"p{q['p']} ({q['word']}), hot chain, end", _field_maps(nm, 8)))
    n = len(picks)
    fig, axs = plt.subplots(2, n, figsize=(2.6 * n, 5.4), constrained_layout=True)
    axs = np.array(axs).reshape(2, n)
    for k, (lab, (om, f)) in enumerate(picks):
        a = axs[0, k].imshow(om, vmin=0, vmax=1, cmap="Blues", origin="lower")
        axs[0, k].set_title(lab, fontsize=7)
        b = axs[1, k].imshow(f, vmin=-np.pi, vmax=np.pi, cmap="RdBu_r", origin="lower")
        for ax in axs[:, k]:
            ax.set_xticks([])
            ax.set_yticks([])
    axs[0, 0].set_ylabel(r"$|z \cdot \bar n|^2$", fontsize=8)
    axs[1, 0].set_ylabel(r"flux $f_{23}$", fontsize=8)
    fig.colorbar(a, ax=axs[0, :], shrink=0.8)
    fig.colorbar(b, ax=axs[1, :], shrink=0.8)
    fig.suptitle(r"Cross-sections $x_0 = 0$, $x_1 = 0$ (the plane of directions 2, 3): the overlap with the slice's leading direction, and the flux", fontsize=9)
    fig.savefig(PLOTS / f"m5_62_c_fields{suffix}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)



# ----------------------------------------------------------------------------- the amendment of 2026-11-30 (new code)

REF_SEED = 20261130
REF_FIELDS = 20000
REF_BLOCKS = 40
REF_FILE = CK / "c11_reference_20261130.json"


def haar_reference(n=REF_FIELDS, seed=REF_SEED, nblocks=REF_BLOCKS, sizes=(6, 8), nobranch=0):
    """The amended reference of C11: rho_m, R21 and Lambda_1 on n independent Haar fields per size, drawn with one
    generator seeded `seed` (L = 6 first, then L = 8); each value the estimate on all fields, its error the standard
    deviation of the block estimates (n / nblocks fields each) over sqrt(nblocks). Also printed: a 20-bin jackknife
    error of the same estimates, and the 40 block values. nobranch=1 is the failing input of its check."""
    g = np.random.default_rng(seed)
    out = {}
    for L in sizes:
        T = LT.lattice(L)
        V = T["V"]
        rho = np.empty(n)
        Bt = np.empty((n, 12, 3), np.complex128)
        for i in range(n):
            pf, cq = synth_flux("haar", g, T, L, nobranch)
            rho[i] = np.abs(cq).mean()
            Bt[i] = static_ft(pf, L)

        def est(rh, bt):
            Tg, Lg = tl_connected(bt, L, V)
            return np.array([rh.mean(), Tg[1] / Tg[0], Lg[0] / Tg[0]])
        full = est(rho, Bt)
        m = n // nblocks
        blk = np.array([est(rho[k * m:(k + 1) * m], Bt[k * m:(k + 1) * m]) for k in range(nblocks)])
        err = blk.std(0, ddof=1) / np.sqrt(nblocks)
        jk = [jackknife(lambda a, j=j: est(a[0][0], a[0][1])[j], [(rho, Bt)])[1] for j in range(3)]
        out[str(L)] = {q: [float(full[j]), float(err[j])] for j, q in enumerate(("rho", "R21", "Lam1"))}
        out[str(L)]["jackknife_err"] = {q: float(jk[j]) for j, q in enumerate(("rho", "R21", "Lam1"))}
        out[str(L)]["blocks"] = {q: blk[:, j].tolist() for j, q in enumerate(("rho", "R21", "Lam1"))}
    return out


def reference_check(ref, cube):
    """Known-answer check of the amended reference: (a) rho_m within 3 sigma of the isolated-cube density of Haar
    sites (both errors combined) at each size; (b) the printed block error within a factor 1.5 of the 20-bin jackknife
    error of the same estimate, for each value and size."""
    res = {}
    ok = True
    for L, v in ref.items():
        a = abs(v["rho"][0] - cube[0]) <= 3 * np.hypot(v["rho"][1], cube[1])
        b = {q: (v[q][1] / v["jackknife_err"][q]) if v["jackknife_err"][q] > 0 else float("inf") for q in ("rho", "R21", "Lam1")}
        bok = all(1 / 1.5 <= x <= 1.5 for x in b.values())
        res[L] = dict(rho=v["rho"], cube=list(cube), a=bool(a), block_over_jackknife=b, b=bool(bok))
        ok &= bool(a and bok)
    return dict(sizes=res, met=bool(ok))


def build_reference():
    import time
    t0 = time.time()
    cube = cube_reference("haar")
    ref = haar_reference()
    chk = reference_check(ref, cube)
    # the failing input of the check: the reference drawn with fluxes without the branch (a smaller draw)
    bad = haar_reference(n=2000, seed=REF_SEED + 1, nblocks=40, nobranch=1)
    chk_bad = reference_check(bad, cube)
    out = dict(seed=REF_SEED, fields=REF_FIELDS, blocks=REF_BLOCKS, reference={L: {q: ref[L][q] for q in ("rho", "R21", "Lam1")} for L in ref},
               jackknife_err={L: ref[L]["jackknife_err"] for L in ref}, blocks_values={L: ref[L]["blocks"] for L in ref},
               cube_reference=list(cube), check=chk,
               failing_input=dict(what="fluxes without the branch, 2000 fields per size", check=chk_bad,
                                  fails=bool(not chk_bad["met"])))
    REF_FILE.write_text(json.dumps(out, indent=1, default=_js) + "\n")
    (CK / "c11_reference.wall.txt").write_text(f"{time.time() - t0:.0f} s\n")
    print("reference", {L: out["reference"][L] for L in out["reference"]})
    print("check met:", chk["met"], "| failing input fails:", out["failing_input"]["fails"])
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stage0", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reference", action="store_true", help="the amended reference of C11 (2026-11-30) and its check")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--amended", action="store_true", help="the control rules of the amendment of 2026-11-30")
    ap.add_argument("--rerun", action="store_true", help="with --summary: the summary of the rerun under the amendment")
    ap.add_argument("--out", default=None, help="write the control record here (a reproduction check)")
    a = ap.parse_args()
    if a.selftest:
        selftest(a.try_n)
    if a.stage0:
        c8_c11_stage0(a.try_n, amended=a.amended, out_file=a.out)
    if a.summary:
        summary(rerun=a.rerun)
    if a.reference:
        build_reference()
