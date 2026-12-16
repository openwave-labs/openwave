"""M5.74, the controls, the timing unit and the launcher of the kicked relaxation (m5_74_task_details.md, TASK PLANNING
sections 7 and 8); the instruments, the paths, the readers and the words are in m5_74_kick.py.

EQUATIONS FIRST
---------------
C-1  (E1) on a field independent of the angle equals IE-G by the read's code: |E_PG - E_IE-G| <= 1e-13 E.
C-2  the gradient of (E1) against central differences: max_i |g_i - (E(x + h e_i) - E(x - h e_i)) / 2h| <= 1e-6
     max |g|, on toy fields with gaps of order one.
C-3  the local Hessian h (30 x 30) of the density at a general point: (a) at sector points against the read's
     local_hessians (1e-12 of the largest entry); (b) at points with gaps of order one against central differences
     of the density's gradient in 40 digits (1e-6); (c) at points with the weak half-gap 1e-2 to 1e-10 against the
     read's hessian_projector in 40 digits (1e-8); and every entry above 1e-10 of the largest within 1e-6 of itself.
C-4  (a) H v against central differences of the gradient of (E1), within 1e-6 of max |H v|, at a toy point;
     (b) at the closed form, v^T H v on v = Re[Z e^{i nu phi}] against z^H H_nu z of the read's block, 1e-10
     relative, nu = 1/2, 3/2, 7/2 and n = 0, 1, 3, on grids A and B at 24 angles.
C-5  the read's continuation on constructed chains: E = sum k (phi_{i+1} - phi_i)^2 / 2h + sum h (c phi^4 / 4 -
     m phi^2 / 2) + tilt h sum phi; (i) mirror endpoints, |E+ - E-| <= 1e-9 |E|, ||x- + x+|| / ||x+|| <= 1e-4;
     (ii) tilt 1e-5: the energies 8.4e-5 relative apart (to the two digits printed at plan time); (iii) a stable
     chain returns; (iv) continuation_paths: every outcome its own word.
C-8  the count over ring blocks: A = Q^T L Lambda L^T Q (L unit block bidiagonal, Q ring-wise orthogonal, Lambda
     diagonal with a known number of negative entries, its spectrum away from the shifts): N(sigma) = that number at
     sigma = -1e-6, -1e-5, -1e-4; with the line's L5 on A24 and B24.
C-9  the readers on synthetic fields: (a) the line: Sigma = 0, A_ps = 0; (b) the line with a13 = d tan(2 theta(rho))
     (d = (1 + e3 - s - u) / 2): its weak eigenvector turned toward the director by theta, lambda_(3) in closed form
     m + sqrt(d^2 + c^2), m = (s + u + 1 + e3) / 2: S_d, S_t, P_c within 1e-10 relative, the tilt (1/2) sin^2 theta;
     (c) planted fractions at the top numbers, at rho < 1e-5 and at rho >= 4, within 1e-10; (d) (E7) on a field and
     its spectral shift by a known alpha: alpha within 1e-8 of a step, d below 1e-12; (e) two drops 1e-5 apart:
     DIFFERENT.
C-10 sha256 listings of every file under research/checkpoints/m5_70/ and m5_73/run/ and of the imported scripts,
     before the first control and after the last process: identical; the caches under the run folder.
The timing unit and the projection (section 8): per resolution, the wall time of an energy, an energy with its
gradient, a ring assembly, a banded factorization and its copy; a run of path I at its caps is 231 assemblies,
6431 factorizations, 6200 copies and energies; the projection is the larger of the slowest run (with the serial part
before the pool) and the total over 12 slots under the memory rule.

EQUATION-TO-CODE MAP
--------------------
    C-1 ... C-9 (C-10 in m5_74_kick.py)              control_C1 ... control_C9, ChainEvals (C-5 (v))
    a control's tries                                run_control (m5_74_kick.try_state, record_try)
    the timing unit, the projection, the cut order   timing_unit, energy_roundoff, unit_costs, run_seconds,
                                                     serial_seconds, declared, simulate_pool, projection, cut_order
    the serial process                               serial, c6_failing
    the launcher (the memory rule, the pool)         driver, pool_jobs, GUARD_RUNS, Pool, run_pool
    the freeze, a new read, the refusals             freeze, new_read, log_change, mem_rule, refusals
    the selftest                                     selftest_* (parts core, paths, readers, words, launcher,
                                                     controls, e2e, fixes)

MODES
-----
    python3 -I -B m5_74_run.py --selftest [PART]       (parts: core, paths, readers, words, launcher, controls, e2e,
                                                         fixes)
    python3 -I -B m5_74_run.py --timing --out DIR [--mem-rule VALUES]
    python3 -I -B m5_74_run.py --freeze --run DIR --mem-rule VALUES
    python3 -I -B m5_74_run.py --new-read --run DIR
    python3 -I -B m5_74_run.py --log-change CONTROL TEXT --run DIR
    python3 -I -B m5_74_run.py --driver --run DIR [--accept-misses]   (from the frozen copy)
    python3 -I -B m5_74_run.py --serial --run DIR       (the launcher starts it)
    python3 -I -B m5_74_run.py --item ID --run DIR      (one run of the pool; the launcher starts it)
    python3 -I -B m5_74_run.py --final --run DIR        (the readers, the words, C-10's second listing)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_74_kick as KK  # noqa: E402

KK.own_dirs()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

HX, C73, LT = KK.HX, KK.C73, KK.LT
CFG = KK.CFG
HERE = KK.HERE
KDIR = KK.KDIR
OWN = ("m5_74_kick.py", "m5_74_run.py")
CONTROLS_SERIAL = ("C-1", "C-2", "C-3", "C-4", "C-5", "C-8", "C-9")
TRIES = KK.TRIES


# ============================================================================= toys of the controls (not the plan's inputs)
def toy_grid(n=20, rmin=1e-2, R=2.0):
    return np.concatenate([[0.0], np.geomspace(rmin, R, n)])


def toy_field(r, nphi, rng, amp=0.01):
    """a toy with gaps of order one: a uniform lab matrix (weak half-gap 0.3) on every node, the wall at it, plus a
    random perturbation of every unknown; the grid holds it (axis a constant lab matrix, no Nyquist content)"""
    lab = np.zeros(10)
    lab[0], lab[1], lab[3], lab[4] = 0.3, 0.3, 0.2, -0.2
    pg0 = KK.PG(r, nphi, CFG, np.zeros((len(r), nphi, 10)))
    Xb = np.broadcast_to((pg0.Phi @ lab)[None], (len(r), nphi, 10)).copy()
    pg = KK.PG(r, nphi, CFG, Xb)
    x = pg.pack(Xb) + amp * rng.standard_normal(pg.n) * np.where(np.arange(pg.n) < 10, 0.0, 1.0)
    return pg, x


def gauss_min_gap(pg, X):
    """the smallest eigenvalue gap over the Gauss points (a toy's 'order one')"""
    out = 1e300
    for t in KK.GX6:
        M = pg.base + np.einsum("kje,eab->kjab", (1 - t) * X[:-1] + t * X[1:], KK.EMAT)
        lam = np.linalg.eigvalsh(M)
        out = min(out, float(np.min(np.diff(lam, axis=-1))))
    return out


def _ctl(cid, met, **kw):
    d = dict(control=cid, met=bool(met))
    d.update(kw)
    return d


# ============================================================================= C-1 to C-9
def control_C1(grids=(("A", 24), ("A", 48), ("B", 24), ("B", 48))):
    rows = []
    for g, N in grids:
        r = HX.grid_r(g)
        X10 = HX.closed_X10(r, 0.03)
        line = KK.line_samples(X10, N)
        pg = KK.PG(r, N, CFG, line)
        E = pg.energy(line, need_grad=False)
        hs = HX.local_hessians(X10, r, CFG, sel=HX.SEL_NONE, order=1)
        Eg = HX.energy_G(r, hs["e"])[0]
        Ef = pg.energy(line, need_grad=False, Kc=np.zeros((10, 10)))
        rows.append(dict(grid=g, nphi=N, E=E, IE_G=Eg, rel=abs(E - Eg) / abs(Eg), fail_rel=abs(Ef - Eg) / abs(Eg)))
    met = all(r_["rel"] <= KK.L1_BAR for r_ in rows)
    fails = all(r_["fail_rel"] > KK.L1_BAR for r_ in rows)
    return _ctl("C-1", met, rows=rows, bar=KK.L1_BAR, failing_input="D_phi without (1/2)[J, .]",
                failing_input_fails=fails)


def control_C2(seed=21, nphi=12, nchk=60, h=1e-6):
    rng = np.random.default_rng(seed)
    r = toy_grid()
    pg, x = toy_field(r, nphi, rng)
    X = pg.unpack(x)
    gap = gauss_min_gap(pg, X)
    E, gX = pg.energy(X)
    g = pg.adj(gX)
    _, gXf = pg.energy(X, adj_drop_kc=True)
    gf = pg.adj(gXf)
    idx = rng.choice(pg.n, size=nchk, replace=False)
    fd = np.array([(pg.energy_x(x + h * np.eye(1, pg.n, i)[0]) - pg.energy_x(x - h * np.eye(1, pg.n, i)[0])) / (2 * h)
                   for i in idx])
    sc = float(np.max(np.abs(g)))
    err = float(np.max(np.abs(fd - g[idx])) / sc)
    errf = float(np.max(np.abs(fd - gf[idx])) / sc)
    return _ctl("C-2", err <= 1e-6, err=err, bar=1e-6, min_gap=gap, checked=int(nchk),
                failing_input="the adjoint of D_phi without its [J, .] part", failing_err=errf,
                failing_input_fails=bool(errf > 1e-6))


def _grad40(vin, prm, mp, digits=40):
    """the density's gradient by first-order hyper-dual numbers in 40 digits (the read's dens_projector)"""
    mp.mp.dps = digits
    g = []
    for i in range(30):
        v = [HX.HD(x_) for x_ in vin]
        v[i] = HX.HD(vin[i], mp.mpf(1), 0, 0)
        g.append(HX.dens_projector(v, prm, num=mp.mpf, sq=mp.sqrt).b)
    return g


def _hess_diff40(vin, prm, mp, h="1e-12", digits=40):
    """the Hessian by central differences of the 40-digit gradient"""
    mp.mp.dps = digits
    v0 = [mp.mpf(float(x_)) for x_ in vin]
    hh = mp.mpf(h)
    H = np.zeros((30, 30))
    for j in range(30):
        vp = list(v0)
        vm = list(v0)
        vp[j] += hh
        vm[j] -= hh
        gp = _grad40(vp, prm, mp, digits)
        gm = _grad40(vm, prm, mp, digits)
        for i in range(30):
            H[i, j] = float((gp[i] - gm[i]) / (2 * hh))
    return 0.5 * (H + H.T)


def _cmp(h, ref, bar):
    sc = float(np.max(np.abs(ref)))
    big = np.abs(ref) > 1e-10 * sc
    rel = float(np.max(np.abs(h - ref)[big] / np.abs(ref)[big])) if np.any(big) else 0.0
    ab = float(np.max(np.abs(h - ref)) / sc)
    return dict(abs_over_largest=ab, per_entry=rel, met=bool(ab <= bar and rel <= 1e-6))


def gen_point(b, rng, mix=0.3, dscale=0.3):
    """a general point: the weak pair split by 2b, the frame turned by a random rotation of size mix that mixes the
    weak pair with the time and director axes; derivative inputs random"""
    from scipy.linalg import expm
    lam = np.array([3.0 + 0.1, 0.015 - b, 0.015 + b, 1.0 - 0.05])
    Wk = rng.normal(size=(4, 4))
    Wk = Wk - Wk.T
    R = expm(mix * Wk)
    M = R @ np.diag(lam) @ R.T
    x = np.einsum("eab,ab->e", KK.EMAT, M - np.diag([3.0, 0.0, 0.0, 1.0])) / KK.FRO
    return np.concatenate([x, dscale * rng.normal(size=10), dscale * rng.normal(size=10)])


def control_C3(seed=31, bs=(1e-2, 1e-4, 1e-6, 1e-8, 1e-10), n_b=2, quick=False):
    import mpmath
    rng = np.random.default_rng(seed)
    prm = HX.dens_prm(CFG)
    out = dict(a=[], b=[], c=[])
    # (a) sector points: the closed form on grid A, every Gauss point of the first 40 elements and of 10 far ones
    r = HX.grid_r("A")
    X10 = HX.closed_X10(r, 0.03)
    Kc = HX.kc_matrix()
    ks = list(range(40)) + list(range(300, 750, 45))
    worst = dict(abs_over_largest=0.0, per_entry=0.0, met=True)
    for k in ks:
        hs = HX.local_hessians(X10[k:k + 2], r[k:k + 2], CFG)
        for q in range(6):
            t = KK.GX6[q]
            L = r[k + 1] - r[k]
            rho = r[k] + t * L
            xt = (1 - t) * X10[k] + t * X10[k + 1]
            vin = np.concatenate([xt, (X10[k + 1] - X10[k]) / L, Kc @ xt / rho])
            h, g, e3 = KK.point_hessian(vin, prm)
            c = _cmp(h, hs["h"][0, q], 1e-12)
            worst = dict(abs_over_largest=max(worst["abs_over_largest"], c["abs_over_largest"]),
                         per_entry=max(worst["per_entry"], c["per_entry"]), met=worst["met"] and c["met"])
    out["a"] = dict(points=6 * len(ks), **worst)
    # (b) general points with gaps of order one: central differences of the 40-digit gradient
    for i in range(0 if quick else n_b):
        vin = gen_point(0.3, rng)
        h, g, e3 = KK.point_hessian(vin, prm)
        ref = _hess_diff40(vin, prm, mpmath)
        out["b"].append(_cmp(h, ref, 1e-6))
    # (c) weak half-gaps 1e-2 to 1e-10 against hessian_projector in 40 digits
    fail = None
    for b in (bs[:1] if quick else bs):
        vin = gen_point(b, rng)
        h, g, e3 = KK.point_hessian(vin, prm)
        ref = HX.hessian_projector(vin, prm, list(range(30)), mp=mpmath, digits=40)
        c = _cmp(h, ref, 1e-8)
        c["b"] = b
        out["c"].append(c)
        if fail is None:
            hf, _, _ = KK.point_hessian(vin, prm, mode=1)
            fail = _cmp(hf, ref, 1e-8)
    met = bool(out["a"]["met"] and all(c["met"] for c in out["b"]) and all(c["met"] for c in out["c"]))
    return _ctl("C-3", met, parts=out, failing_input="the weak-strong blocks of the derivative inputs left out",
                failing=fail, failing_input_fails=bool(fail is not None and not fail["met"]))


def control_C4(seed=41, grids=("A", "B"), nphi=24):
    rng = np.random.default_rng(seed)
    # (a) H v against central differences of the gradient at a toy point with gaps of order one
    r = toy_grid()
    pg, x = toy_field(r, 12, rng)
    X = pg.unpack(x)
    ab = KK.assemble(pg, X)
    rows_a = []
    for i in range(3):
        v = rng.normal(size=pg.n)
        Hv = KK.band_matvec(ab, pg.kd, v)
        h = 1e-6
        fd = (pg.grad_x(x + h * v)[1] - pg.grad_x(x - h * v)[1]) / (2 * h)
        rows_a.append(float(np.max(np.abs(Hv - fd)) / np.max(np.abs(Hv))))
    met_a = all(e <= 1e-6 for e in rows_a)
    # (b) the closed form: v^T H v against the read's blocks
    rows_b = []
    fail_b = []
    nums = ((0.5, KK.ANTI, True), (1.5, KK.ANTI, True), (3.5, KK.ANTI, True), (0.0, KK.PERIODIC, False),
            (1.0, KK.PERIODIC, True), (3.0, KK.PERIODIC, True))
    for g in grids:
        r = HX.grid_r(g)
        X10 = HX.closed_X10(r, 0.03)
        line = KK.line_samples(X10, nphi)
        pg = KK.PG(r, nphi, CFG, line)
        x_line = pg.pack(line)
        ab = KK.assemble(pg, line)
        abf = KK.assemble(pg, line, dst_periodic=True)
        hs = HX.local_hessians(X10, r, CFG)
        for nu, ents, cplx in nums:
            bm = HX.block_matrices(hs, r, ents, nu, cplx)
            nb_, mb = bm["G"].shape
            z = rng.normal(size=(nb_, mb)) + (1j * rng.normal(size=(nb_, mb)) if cplx else 0.0)
            z = z * (bm["G"] > 0)
            q_read = float(np.real(np.einsum("ki,kij,kj->", np.conj(z), bm["D"], z)
                                   + 2 * np.einsum("ki,kij,kj->", np.conj(z[:-1]), bm["C"], z[1:])))
            Z = np.zeros((len(r), mb), complex)
            Z[1:nb_] = z[1:]
            if bm["k0"]:
                Z[0] = bm["P0"] @ z[0, :bm["k0"]]
            V = np.zeros_like(line)
            V[:, :, list(ents)] = np.real(Z[:, None, :] * np.exp(1j * nu * pg.phi)[None, :, None])
            xv = pg.pack(line + V) - x_line
            q = float(xv @ KK.band_matvec(ab, pg.kd, xv))
            qf = float(xv @ KK.band_matvec(abf, pg.kd, xv))
            rows_b.append(dict(grid=g, number=nu, rel=abs(q - q_read) / abs(q_read)))
            fail_b.append(abs(qf - q_read) / abs(q_read))
        del ab, abf
    met_b = all(r_["rel"] <= 1e-10 for r_ in rows_b)
    fails = any(f_ > 1e-10 for f_ in fail_b)
    return _ctl("C-4", met_a and met_b, a=rows_a, b=rows_b, failing_input="the antiperiodic rows of D_phi replaced "
                "by the periodic matrix", failing=fail_b, failing_input_fails=bool(fails))


def chain_problem(n=200, k=1.0, m=1.0, c=1.0, tilt=0.0, L=40.0):
    """the constructed chain of the plan's P5 (and its broken and stable versions)"""
    h = L / (n + 1)

    def ev(x):
        p_ = np.concatenate([[0.0], x, [0.0]])
        return float(np.sum(0.5 * k * np.diff(p_) ** 2 / h) + np.sum(h * (0.25 * c * x ** 4 - 0.5 * m * x ** 2))
                     + tilt * h * np.sum(x))

    def evh(x):
        p_ = np.concatenate([[0.0], x, [0.0]])
        g = k * (2 * x - p_[:-2] - p_[2:]) / h + h * (c * x ** 3 - m * x) + tilt * h
        ab = np.zeros((2, n))
        ab[1] = 2 * k / h + h * (3 * c * x ** 2 - m)
        ab[0, 1:] = -k / h
        return ev(x), g, ab
    return ev, evh


def _lowest(evh, n):
    E, g, ab = evh(np.zeros(n))
    Hm = np.diag(ab[1]) + np.diag(ab[0, 1:], 1) + np.diag(ab[0, 1:], -1)
    w, V = np.linalg.eigh(Hm)
    return w[0], V[:, 0]


def control_C5():
    caps = dict(damp=KK.CAPS["damp"], exact=KK.CAPS["exact"], dec=KK.CAPS["dec"])
    none = np.array([], dtype=np.int64)
    rng = np.random.default_rng(4)
    res = {}
    n = 200
    for name, kw in (("i", dict(m=1.0)), ("ii_1e-3", dict(m=1.0, tilt=1e-3)), ("ii", dict(m=1.0, tilt=1e-5)),
                     ("iii", dict(m=-0.2))):
        ev, evh = chain_problem(n=n, **kw)
        if name.startswith("ii"):
            mu, v = _lowest(chain_problem(n=n, m=1.0)[1], n)
        else:
            mu, v = _lowest(evh, n)
        noise = 1e-6 * 0.01 * rng.normal(size=n)
        ends = {}
        for sg in (1, -1):
            x0 = sg * 0.01 * v + noise
            x, rec = HX.continuation(x0, ev, evh, none, none, 1.0, caps=caps)
            ends[sg] = (x, rec, ev(x), x0)
        (xp, rp, Ep, x0p), (xm, rm, Em, x0m) = ends[1], ends[-1]
        res[name] = dict(words=[rp["word"], rm["word"]], E_plus=Ep, E_minus=Em, dE_rel=abs(Ep - Em) / abs(Ep) if Ep else
                         abs(Ep - Em), mirror=float(np.linalg.norm(xm + xp) / max(np.linalg.norm(xp), 1e-300)),
                         steps=[(rp["damped_steps"], rp["exact_steps"]), (rm["damped_steps"], rm["exact_steps"])],
                         returns=bool(rp["word"] is None and np.linalg.norm(xp) <= 1e-3 * np.linalg.norm(x0p)))
    i_ok = bool(res["i"]["words"] == [None, None] and res["i"]["dE_rel"] <= 1e-9 and res["i"]["mirror"] <= 1e-4)
    ii_ok = bool(res["ii"]["words"] == [None, None] and not (res["ii"]["dE_rel"] <= 1e-9)
                 and f"{res['ii']['dE_rel']:.1e}" == "8.4e-05")
    iii_ok = bool(res["iii"]["returns"])
    paths = HX.continuation_paths()
    expect = {"met": (None, None), "raises spent": ("NOT CONTINUED", "raises"),
              "damped cap": ("NOT CONTINUED", "damped phase spent"),
              "exact failed factorization": ("NOT CONTINUED", "failed factorization"),
              "exact cap": ("NOT CONTINUED", "steps spent"),
              "half-gap not kept positive": ("NOT CONTINUED", "half-gap could not be kept positive"),
              "moved away": ("NOT CONTINUED", "moved away")}
    iv = {}
    for k_, (w_, why, _nd, _ne) in paths.items():
        ew, er = expect[k_]
        iv[k_] = dict(word=w_, reason=why, met=bool(w_ == ew and (er is None or (why and er in why))))
    iv_ok = all(v_["met"] for v_ in iv.values())
    # the segmented path the runs use (path_one), on (i), against one call of the read's driver
    ev, evh = chain_problem(n=n, m=1.0)
    mu, v = _lowest(evh, n)
    x0 = 0.01 * v + 1e-8 * np.random.default_rng(5).normal(size=n)
    xs, rs = HX.continuation(x0, ev, evh, none, none, 1.0, caps=dict(KK.CAPS))
    work = KK.KDIR / "cache" / "tmp" / f"c5_seg_{os.getpid()}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    try:
        seg = KK.path_one(None, x0, work, evals=ChainEvals(ev, evh))
    finally:
        shutil.rmtree(work)
    v_ok = bool(np.array_equal(seg["x"], xs) and seg["word"] is None and rs["word"] is None
                and seg["state"]["damped"] == rs["damped_steps"] and seg["state"]["exact"] == rs["exact_steps"])
    res["v_segmented"] = dict(equal_to_the_bit=v_ok, damped=rs["damped_steps"], exact=rs["exact_steps"],
                              segments=seg["state"]["segments"])
    return _ctl("C-5", i_ok and ii_ok and iii_ok and iv_ok and v_ok, problems=res, i=i_ok, ii=ii_ok, iii=iii_ok,
                iv=iv, v=v_ok,
                failing_input="(i) to (iii) are each other's failing inputs",
                failing_input_fails=bool(not (res["ii"]["dE_rel"] <= 1e-9 and res["ii"]["mirror"] <= 1e-4)))


class ChainEvals:
    """the interface of KK.Evals for a constructed problem (ev, evh, the log)"""

    def __init__(self, ev, evh):
        self._ev, self._evh = ev, evh
        self.log, self.last_x, self.last_E = [], None, None

    def ev(self, x):
        E = self._ev(x)
        self.log.append(dict(kind="ev", E=E, h=KK.sha_arr(x)))
        return E

    def evh(self, x):
        E, g, ab = self._evh(x)
        self.last_x, self.last_E = np.array(x, copy=True), E
        self.log.append(dict(kind="evh", E=E, h=KK.sha_arr(x)))
        return E, g, ab


def _count_no_schur(D, C, G, sigma):
    c = 0
    for k in range(D.shape[0]):
        s = 1.0 / np.sqrt(np.abs(np.diag(D[k])) + abs(sigma) * G[k])
        w = np.linalg.eigvalsh(s[:, None] * (D[k] - sigma * np.diag(G[k])) * s[None, :])
        c += int(np.sum(w < 0))
    return c


def control_C8(seed=81, nrings=10, sizes=(234, 474)):
    from scipy.stats import ortho_group
    rng = np.random.default_rng(seed)
    rows = []
    fails = []
    for mb in sizes:
        lam = rng.uniform(1.0, 2.0, size=(nrings, mb)) * np.where(rng.random((nrings, mb)) < 0.3, -1.0, 1.0)
        known = int(np.sum(lam < 0))
        E = [1.5 * rng.normal(size=(mb, mb)) / np.sqrt(mb) for _ in range(nrings - 1)]
        Dk = np.zeros((nrings, mb, mb))
        Ck = np.zeros((nrings - 1, mb, mb))
        for k in range(nrings):
            Dk[k] = np.diag(lam[k])
            if k > 0:
                Dk[k] += E[k - 1] @ np.diag(lam[k - 1]) @ E[k - 1].T
            if k < nrings - 1:
                Ck[k] = np.diag(lam[k]) @ E[k].T
        Q = [ortho_group.rvs(mb, random_state=int(rng.integers(1 << 30))) for _ in range(nrings)]
        D = np.array([Q[k].T @ Dk[k] @ Q[k] for k in range(nrings)])
        C = np.array([Q[k].T @ Ck[k] @ Q[k + 1] for k in range(nrings - 1)])
        D = 0.5 * (D + np.transpose(D, (0, 2, 1)))
        G = rng.uniform(0.5, 1.5, size=(nrings, mb))
        for s_ in KK.SHIFTS:
            c, sing = KK.count_rings(dict(D=D, C=C, G=G), s_)
            rows.append(dict(block=mb, shift=s_, count=c, known=known, singular=sing))
            fails.append(_count_no_schur(D, C, G, s_) != known)
    met = all(r_["count"] == r_["known"] and not r_["singular"] for r_ in rows)
    return _ctl("C-8", met, rows=rows, failing_input="the count without the Schur update",
                failing_input_fails=bool(any(fails)), note="with L5 on A24 and B24 (the carries)")


def control_C9():
    rng = np.random.default_rng(91)
    r = np.concatenate([[0.0], np.geomspace(1e-6, 8.0, 48)])
    N = 24
    X10 = HX.closed_X10(r, 0.03)
    line = KK.line_samples(X10, N)
    pg = KK.PG(r, N, CFG, line)
    b0 = 0.015
    rho09 = float(np.interp(0.9 * b0, X10[:, 1], r))
    out = {}
    # a start with pair-to-spectator entries (for A_ps) and a common field (for A_other)
    X0 = line.copy()
    X0[:, :, 6] += 1e-3 * np.exp(-0.5 * (np.log(np.maximum(r, 1e-300)) - np.log(0.06)) ** 2)[:, None] * \
        np.cos(1.5 * pg.phi)[None, :]
    X0[0] = line[0]
    X0[-1] = line[-1]
    nf = 1e-9 * KK.common_field(pg, 7)
    # (a) the line
    rd = KK.readouts(pg, line, X0, line, rho09, "dir", nf, 1.0)
    out["a"] = dict(Sigma=rd["Sigma"], A_ps=rd["A_ps"], met=bool(rd["Sigma"] == 0.0 and rd["A_ps"] == 0.0))
    # (b) the weak pair turned toward the director by theta(rho)
    th = 0.3 * np.exp(-0.5 * (np.log(np.maximum(r, 1e-300)) - np.log(0.06)) ** 2) * (r > 0)
    th[-1] = 0.0
    s_, u_, e3 = X10[:, 0], X10[:, 1], X10[:, 4]
    d = 0.5 * (1.0 + e3 - s_ - u_)
    c = d * np.tan(2.0 * th)
    Xb = line.copy()
    Xb[:, :, 6] = c[:, None]
    Xb[0] = line[0]
    mm = 0.5 * (s_ + u_ + 1.0 + e3)
    up = mm + np.sqrt(d * d + c * c)
    dev = up - (1.0 + e3)
    wk = (2.0 * np.pi / N) * pg.ga * (r <= rho09)
    Sd_k = float(np.sum(wk * dev) / np.sum(wk))
    P3_k = float(np.max(np.abs(dev)))
    tilt_k = float(np.max((0.5 * np.sin(th) ** 2)[r <= rho09]))
    rd = KK.readouts(pg, Xb, X0, line, rho09, "dir", nf, 1.0)
    rf = KK.readouts(pg, Xb, X0, line, rho09, "dir", nf, 1.0, swap_cols=True)

    def rel(a_, b_):
        return abs(a_ - b_) / max(abs(b_), 1e-300)
    okb = bool(rel(rd["S_d"], Sd_k) <= 1e-10 and abs(rd["S_t"]) <= 1e-10 * abs(Sd_k) and rel(rd["P_3"], P3_k) <= 1e-10
               and rd["P_4"] <= 1e-10 * P3_k and rel(rd["tilt_max"], tilt_k) <= 1e-10 and rd["A_ps"] > 1e-3)
    out["b"] = dict(S_d=rd["S_d"], S_d_known=Sd_k, S_t=rd["S_t"], P_3=rd["P_3"], P_3_known=P3_k, P_4=rd["P_4"],
                    tilt=rd["tilt_max"], tilt_known=tilt_k, A_ps=rd["A_ps"], met=okb,
                    failing_S_d=rf["S_d"], failing_fails=bool(rel(rf["S_d"], Sd_k) > 1e-10))
    # (c) planted fractions: at the top numbers, at rho < 1e-5, at rho >= 4
    base = np.zeros_like(line)
    prof = np.exp(-0.5 * (np.log(np.maximum(r, 1e-300)) - np.log(0.3)) ** 2) * (r >= 1e-5) * (r < 4.0)
    prof[-1] = 0.0
    for e in range(10):
        nu0 = 1.0 if e < 6 else 0.5
        base[1:-1, :, e] = prof[1:-1, None] * np.cos(nu0 * pg.phi + e)[None, :]
    top = np.zeros_like(line)
    for e in range(10):
        nt = (N // 2 - 1) if e < 6 else (N - 1) / 2.0
        top[1:-1, :, e] = prof[1:-1, None] * np.cos(nt * pg.phi + 0.3 * e)[None, :]
    nb2, nt2 = pg.gnorm2(base), pg.gnorm2(top)
    f_t = 1e-2
    Dt = base + np.sqrt(f_t / (1 - f_t) * nb2 / nt2) * top
    fr = KK.number_fractions(pg, Dt)
    cut = np.zeros_like(line)
    cut[r < 1e-5] = 1.0
    cut[0] = 0.0
    cut[:, :, 6:] = 0.0
    cut[:, :, :6] *= 1.0
    nc2 = pg.gnorm2(cut)
    Dc = base + np.sqrt(f_t / (1 - f_t) * nb2 / nc2) * cut
    Dw = base.copy()
    wl = np.zeros_like(line)
    wl[(r >= 4.0) & (r < r[-1])] = 1.0
    nw2 = pg.gnorm2(wl)
    Dw = base + np.sqrt(f_t / (1 - f_t) * nb2 / nw2) * wl
    rc = KK.readouts(pg, line + Dc, X0, line, rho09, "dir", nf, 1.0)
    rw = KK.readouts(pg, line + Dw, X0, line, rho09, "dir", nf, 1.0)
    ft_read = fr["top_periodic"] + fr["top_anti"]
    out["c"] = dict(top=ft_read, cut=rc["cut_fraction"], wall=rw["wall_fraction"], known=f_t,
                    met=bool(abs(ft_read - f_t) <= 1e-10 and abs(rc["cut_fraction"] - f_t) <= 1e-10
                             and abs(rw["wall_fraction"] - f_t) <= 1e-10))
    # (d) (E7) finds a known shift (section 14, item 2): on a point of the scan, alpha within 1e-8 of a step and d
    # below 1e-12; off the scan's points, alpha within 1e-8 of a step and d at most C9D_D_BAR_OFF_SCAN; printed also
    # against the reading as first written (d below 1e-12 at both)
    Xd = line + 1e-3 * base
    rows_d = []
    for a_st, on_scan in ((0.375, True), (0.37, False)):
        a0 = a_st * (2 * np.pi / N)
        Yd = KK.shift_spectral(pg, Xd, a0)
        dd = KK.dist_e7(pg, Xd, Yd, line)
        dbar = 1e-12 if on_scan else KK.C9D_D_BAR_OFF_SCAN
        rows_d.append(dict(known=a_st, on_scan=on_scan, alpha_steps=dd["alpha_steps"], d=dd["d"],
                           alpha_ok=bool(abs(dd["alpha_steps"] - a_st) <= 1e-8), d_bar=dbar,
                           d_ok=bool(dd["d"] < 1e-12 if on_scan else dd["d"] <= dbar),
                           d_ok_as_first_written=bool(dd["d"] < 1e-12),
                           d_first_turn=dd.get("d_first_turn")))
    Ydf = KK.shift_spectral(pg, Xd, -0.375 * (2 * np.pi / N))
    df = KK.dist_e7(pg, Xd, Ydf, line)
    out["d"] = dict(rows=rows_d, met=bool(all(r_["alpha_ok"] and r_["d_ok"] for r_ in rows_d)),
                    met_as_first_written=bool(all(r_["alpha_ok"] and r_["d_ok_as_first_written"] for r_ in rows_d)),
                    failing_alpha=df["alpha_steps"], failing_fails=bool(abs(df["alpha_steps"] - 0.375) > 1e-8))
    # (e) two drops 1e-5 apart (synthetic records): DIFFERENT
    ctx = synthetic_ctx(drops=dict(dir=(1.0e-5, 1.0e-5, 1.0e-5), time=(2.0e-5, 2.0e-5, 2.0e-5)), E_line=1.0)
    w = KK.words(ctx)
    out["e"] = dict(word=w["choices"]["word"], met=bool(w["choices"]["word"] == "DIFFERENT"))
    met = all(v_["met"] for v_ in out.values())
    fails = bool(out["b"]["failing_fails"] and out["d"]["failing_fails"])
    return _ctl("C-9", met, parts=out, failing_input="the time and director columns swapped; the shift's sign "
                "reversed", failing_input_fails=fails)


def synthetic_ctx(drops, E_line=1.0, split=True, A_ps=1e-6, flags=None, endpoints=None, pre="MET", seed_state="same",
                  route_state="same", amp_state="same", controls_met=True, rose=None, Sigma=None, sector="stays in its "
                  "sector", carried=True):
    """a synthetic context for the words: drops[vec] = (A24, B24, A48) drops; the rest per the arguments"""
    ctx = dict(carry={}, controls={}, runs={}, prints={}, cut={})
    for res in KK.RES_ORDER:
        vv = {}
        for vec in ("dir", "time"):
            vv[vec] = dict(carried=carried, pretest=dict(word=pre), pretest_lab=dict(word=pre))
        ctx["carry"][res] = dict(word=None, vectors=vv, E_line=E_line)
    for c in ("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-7", "C-8", "C-9", "C-10"):
        ctx["controls"][c] = dict(met=controls_met if not isinstance(controls_met, dict) else controls_met.get(c, True))
    for vec in ("dir", "time"):
        for i, res in enumerate(KK.RES_ORDER):
            ep = True if endpoints is None else endpoints[vec][i]
            sig = (1e-3 if split else 1e-8) if Sigma is None else Sigma[vec][i]
            rd = dict(Sigma=sig, Sigma_start=1e-7, carrier="director-like (lambda_(3))", carrier_signs=[1, 1],
                      A_ps=A_ps, tilt_max=1e-2, zero_radius=0.0, sector=sector,
                      flags=list((flags or {}).get((vec, res), [])))
            ctx["runs"][f"I_{res}_{vec}+_s2"] = dict(final=True, word=None if ep else "NOT CONVERGED",
                                                     E_end=E_line - drops[vec][i], dE_end_vs_line=-drops[vec][i],
                                                     energy=dict(energy_rose=(rose or {}).get((vec, res), [])),
                                                     readout=rd)
        ctx["prints"][f"seed_{vec}"] = dict(state=seed_state)
        ctx["prints"][f"route_{vec}"] = dict(state=route_state)
        ctx["prints"][f"amp_{vec}"] = dict(state=amp_state)
    return ctx


# ============================================================================= the timing unit, the projection, the cut order
def _toy_line(res, rng):
    grid, N = KK.RES[res]
    r = HX.grid_r(grid)
    X10 = HX.closed_X10(r, 0.03)
    line = KK.line_samples(X10, N)
    pg = KK.PG(r, N, CFG, line)
    x = pg.pack(line) + 1e-4 * rng.standard_normal(pg.n)
    return pg, x


def _pd_band(ab, kd):
    """a positive definite copy for timing: the diagonal raised to the absolute row sums"""
    n = ab.shape[1]
    rs = np.abs(ab[kd]).copy()
    for d in range(1, kd + 1):
        a = np.abs(ab[kd - d, d:])
        rs[:n - d] += a
        rs[d:] += a
    out = ab.copy()
    out[kd] = rs + 1.0
    return out


def timing_unit(res_list=("A24", "A48"), n_eg=20, n_h=2, n_f=20, extras=True, seed=1):
    """section 8's timing unit on toy fields of the planned sizes (the closed form at zero coupling with a random
    perturbation; nothing read, the state discarded): wall times and counts only. Beside it (for the serial part
    and the endpoints' prints): an energy alone, one solve with the factor, a count over a tenth of the ring blocks
    (scaled), one 40-digit local Hessian."""
    from scipy.linalg import cholesky_banded, cho_solve_banded
    rng = np.random.default_rng(seed)
    out = {}
    for res in res_list:
        pg, x = _toy_line(res, rng)
        X = pg.unpack(x)
        t = time.perf_counter()
        for _ in range(n_eg):
            pg.grad_x(x)
        t_eg = (time.perf_counter() - t) / n_eg
        t = time.perf_counter()
        for _ in range(max(2, n_eg // 4)):
            pg.energy(X, need_grad=False)
        t_e = (time.perf_counter() - t) / max(2, n_eg // 4)
        t = time.perf_counter()
        for _ in range(n_h):
            ab = KK.assemble(pg, X, sigma_g=KK.SIG_B)
        t_h = (time.perf_counter() - t) / n_h
        abp = _pd_band(ab, pg.kd)
        del ab
        t_c = t_f = 0.0
        c = None
        for _ in range(n_f):
            t = time.perf_counter()
            cp = abp.copy()
            t_c += time.perf_counter() - t
            t = time.perf_counter()
            c = cholesky_banded(cp, lower=False)
            t_f += time.perf_counter() - t
            del cp
        t = time.perf_counter()
        cho_solve_banded((c, False), rng.standard_normal(pg.n))
        t_s = time.perf_counter() - t
        del c, abp
        row = dict(nodes=pg.Nr * pg.N, n=pg.n, kd=pg.kd, banded_values=(pg.kd + 1) * pg.n, energy_grad=t_eg, energy=t_e,
                   hessian=t_h, factorization=t_f / n_f, copy=t_c / n_f, solve=t_s, counts=dict(energy_grad=n_eg,
                                                                                              hessians=n_h,
                                                                                              factorizations=n_f))
        if extras:
            sub = 75
            blk = KK.assemble(pg, X, out="blocks")
            small = dict(D=np.ascontiguousarray(blk["D"][:sub]), C=np.ascontiguousarray(blk["C"][:sub - 1]),
                         G=np.ascontiguousarray(blk["G"][:sub]))
            del blk
            t = time.perf_counter()
            KK.count_rings(small, -1e-5)
            row["count"] = (time.perf_counter() - t) * (pg.nfree + 1) / sub
            del small
            row["energy_roundoff"] = energy_roundoff(res)
            t = time.perf_counter()
            r_ = pg.r
            X10 = HX.closed_X10(r_, 0.03)
            hs_ = HX.local_hessians(X10, r_, CFG)
            bm_ = HX.block_matrices(hs_, r_, KK.ANTI, KK.NU, True)
            HX.inverse_vector(bm_, -5.0)
            row["vector_recompute"] = time.perf_counter() - t
            Z_ = np.zeros((len(r_), 4), complex)
            Z_[1:-1, 0] = np.exp(-0.5 * (np.log(r_[1:-1]) - np.log(0.06)) ** 2)
            t = time.perf_counter()
            C73.lab_change(r_, X10, C73.prm_of(CFG), KK.NU, KK.ANTI, Z_, np.array([1e-6]))
            row["lab_change_amplitude"] = time.perf_counter() - t
        out[res] = row
    if extras:
        import mpmath
        vin = gen_point(1e-6, rng)
        t = time.perf_counter()
        HX.hessian_projector(vin, HX.dens_prm(CFG), list(range(30)), mp=mpmath, digits=40)
        out["hessian40"] = time.perf_counter() - t
    return out


def energy_roundoff(res, chunks=(8, 13, 50, 170, 400)):
    """the round-off of the energy's evaluation on a toy of the resolution's size (the closed form at zero coupling
    kicked by a smooth 3/2 harmonic): the spread of (E1) under a reordering of its sum (the chunk of elements),
    relative to |E|"""
    grid, N = KK.RES[res]
    r = HX.grid_r(grid)
    X10 = HX.closed_X10(r, 0.03)
    line = KK.line_samples(X10, N)
    pg = KK.PG(r, N, CFG, line)
    prof = np.exp(-0.5 * (np.log(np.maximum(r, 1e-300)) - np.log(0.06)) ** 2) * (r > 0)
    prof[-1] = 0.0
    X = line.copy()
    X[:, :, 6] += 3e-4 * prof[:, None] * np.real((0.7 + 0.2j) * np.exp(1.5j * pg.phi))[None, :]
    X[:, :, 7] += 3e-4 * prof[:, None] * np.real((-0.3 + 0.9j) * np.exp(1.5j * pg.phi))[None, :]
    vals = []
    for ch in chunks:
        pg.chunk = ch
        vals.append(pg.energy(X, need_grad=False))
    vals = np.array(vals)
    return float((vals.max() - vals.min()) / abs(vals[0]))


def unit_costs(tm):
    """per resolution: the unit costs, B24 from A24 by its twice as many nodes and rings (the same bandwidth)"""
    u = {"A24": dict(tm["A24"]), "A48": dict(tm["A48"])}
    b = dict(tm["A24"])
    for k_ in ("energy_grad", "energy", "hessian", "factorization", "copy", "solve", "count", "vector_recompute",
               "lab_change_amplitude"):
        if k_ in b:
            b[k_] = 2.0 * b[k_]
    b["n"] = 2 * tm["A24"]["n"]
    b["banded_values"] = 2 * tm["A24"]["banded_values"]
    u["B24"] = b
    return u


def run_seconds(u, kind, damp=200):
    """a run at its caps (section 8): path I, path II or C-7"""
    ex = KK.CAPS["exact"]
    tries = KK.CAPS["raises"] + 1
    prints = u["hessian"] + 3 * u.get("count", 0.0) + 5 * u["energy"] + 3 * u["energy_grad"]

    def p1(D):
        nh = D + ex + 1 + (D + ex) // KK.SEG + 1
        return (nh * (u["hessian"] + u["energy_grad"] + u["factorization"])
                + tries * D * (u["copy"] + u["factorization"] + u["solve"] + u["energy"]) + ex * u["solve"])
    if kind in ("I", "C7F"):
        return p1(damp) + prints
    if kind == "II":
        return (KK.LBFGS_CAP * (u["energy_grad"] + u["solve"]) + u["hessian"] + u["factorization"]
                + p1(KK.II_DAMP) + prints)
    if kind == "C7":
        nh = damp + ex + 1 + (damp + ex) // KK.SEG + 1
        return nh * (u["hessian"] + u["energy_grad"]) + tries * damp * u["energy"]
    raise ValueError(kind)


def serial_seconds(u, tm):
    """the serial part before the pool: C-10's listing, the controls, the carries, C-6 (a)'s failing input"""
    h40 = tm["hessian40"]
    c8 = 3 * (10.0 / 750.0) * (u["A24"]["count"] + u["A48"]["count"])
    ctl = 13.0 * h40 + 2 * (u["A24"]["hessian"] + u["B24"]["hessian"]) + c8 + 10 * u["A24"]["energy_grad"]
    car = 0.0
    for res in KK.RES_ORDER:
        uu = u[res]
        car += (3 * uu["hessian"] + uu["factorization"] + uu["count"] + 30 * uu["energy"] + 2 * uu["vector_recompute"]
                + 12 * uu["lab_change_amplitude"])
    c6f = 2 * (2 * u["A24"]["hessian"] + (KK.CAPS["raises"] + 1) * (u["A24"]["factorization"] + u["A24"]["energy"]))
    return ctl + car + c6f


def declared(res, kind):
    """the declared arrays of a run (values): four banded arrays of its resolution at once (the unchanged driver holds
    the matrix, its shifted copy and two factors at a damped try) and the ring blocks of the endpoint's counts"""
    grid, N = KK.RES[res]
    nb = 6 * (N - 1) + 4 * N
    nfree = (751 if grid == "A" else 1501) - 2
    n = 10 + nfree * nb
    kd = 2 * nb - 1
    return 4.0 * (kd + 1) * n + 2.0 * (nfree + 1) * nb * nb


def simulate_pool(jobs, slots=12, mem=KK.MEM_RULE):
    """list scheduling in the given order under the slots and the memory rule; jobs: (id, seconds, declared)"""
    t = 0.0
    running = []
    queue = list(jobs)
    done = 0.0
    while queue or running:
        started = True
        while started and queue and len(running) < slots:
            started = False
            jid, sec, dec = queue[0]
            if sum(r_[2] for r_ in running) + dec <= mem or not running:
                running.append((jid, t + sec, dec))
                queue.pop(0)
                started = True
        running.sort(key=lambda r_: r_[1])
        jid, tend, dec = running.pop(0)
        t = tend
        done = max(done, t)
    return done


def projection(tm, cut, mem=KK.MEM_RULE):
    """the slowest run (with the serial part before it) and the total over 12 slots, in hours"""
    u = unit_costs(tm)
    ser = serial_seconds(u, tm)
    jobs = []
    for sp in KK.run_specs():
        if sp["kind"] in cut.get("cut_kinds", []) or (sp["kind"] == "second_sign" and sp["res"] in
                                                    cut.get("second_sign_cut", [])):
            continue
        damp = 100 if sp["res"] in cut.get("damp100", []) else KK.CAPS["damp"]
        sec = run_seconds(u[sp["res"]], sp["path"], damp)
        jobs.append((sp["id"], sec, declared(sp["res"], sp["path"])))
    slowest = max(j[1] for j in jobs)
    total = simulate_pool(jobs, mem=mem)
    final = sum(u[r_]["energy"] * 40 for r_ in KK.RES_ORDER) * 6
    return dict(serial_h=ser / 3600.0, slowest_h=(ser + slowest) / 3600.0, total_h=(ser + total + final) / 3600.0,
                projection_h=max(ser + slowest, ser + total + final) / 3600.0,
                runs={j[0]: j[1] / 3600.0 for j in jobs})


def cut_order(tm, mem=KK.MEM_RULE):
    """section 8's cut order, once, before the controls: (A) the damped cap to 100 on A48, (B) on B24, while the
    slowest-run term passes 30 hours; then (1) the second sign on B24 and A48, (2) the second seed, (3) the s = 1e-1
    runs, (4) path II, while the total passes 30 hours; past 48 hours with the list spent the go does not start"""
    cut = dict(damp100=[], cut_kinds=[], second_sign_cut=[], steps=[])
    p = projection(tm, cut, mem)
    cut["before"] = p
    for res, tag in (("A48", "A"), ("B24", "B")):
        if p["slowest_h"] > 30.0:
            cut["damp100"].append(res)
            cut["steps"].append(f"({tag}) the damped cap to 100 on {res}")
            p = projection(tm, cut, mem)
    for step, tag in (("second_sign", "(1)"), ("second_seed", "(2)"), ("big_amp", "(3)"), ("path2", "(4)")):
        if p["total_h"] <= 30.0:
            break
        if step == "second_sign":
            cut["second_sign_cut"] = ["B24", "A48"]
        else:
            cut["cut_kinds"].append(step)
        cut["steps"].append(f"{tag} {step}")
        p = projection(tm, cut, mem)
    cut["after"] = p
    cut["go"] = bool(p["projection_h"] <= 48.0)
    return cut


# ============================================================================= the serial process
def _env(kdir):
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMBA_NUM_THREADS"):
        env[v] = "1"
    cache = Path(kdir) / "cache"
    env.update(NUMBA_CACHE_DIR=str(cache / "numba"), PYTHONPYCACHEPREFIX=str(cache / "pycache"),
               TMPDIR=str(cache / "tmp"), MPLCONFIGDIR=str(cache / "mpl"), PYTHONDONTWRITEBYTECODE="1")
    return env


def run_control(cid, kdir, fn, record=True):
    """one try of a control under this frozen identity (section 7): a try of this identity already there is reused
    (a resume); after a miss a try needs a change of the control's script logged under this identity (else it is
    refused); a miss at the third try is final. Every control runs again under a new identity, met ones included."""
    kdir = Path(kdir)
    st, last = KK.try_state(kdir, cid)
    if st == "reuse":
        f = kdir / "items" / "controls" / f"{cid}.json"
        if f.exists():
            return dict(KK.read_json(f), state="reused")
        st = "run"
    if st == "refused":
        return dict(control=cid, met=False, state="refused", reason="a try after a miss with no change of the "
                    "control's script logged under this identity", tries=len(KK.check_tries(kdir).get(cid, [])))
    if st == "final":
        return dict(control=cid, met=False, state="final", reason="not met at its third try",
                    tries=len(KK.check_tries(kdir).get(cid, [])))
    t0 = time.time()
    rec = fn()
    rec.update(wall_s=time.time() - t0, state="run")
    if record:
        tries = KK.record_try(kdir, cid, rec["met"])
        rec.update(try_n=len(tries))
        KK.write_json(kdir / "items" / "controls" / f"{cid}.json", rec)
    return rec


def test_control(cid):
    """the end-to-end test's stand-in for a control (test mode only): met unless the switch names it; one number,
    moved by the planted-difference switch"""
    plant = KK.test_switch("M574_TEST_PLANT") == cid
    return dict(control=cid, met=bool(KK.test_switch("M574_TEST_MISS") != cid), value=1.0 + (1e-9 if plant else 0.0),
                failing_input_fails=True, test_stand_in=True)


def test_timing():
    """the end-to-end test's timing (test mode only): small fixed units, nothing cut"""
    row = dict(nodes=1, n=1, kd=1, banded_values=1, energy_grad=1e-3, energy=1e-3, hessian=1e-2, factorization=1e-3,
               copy=1e-4, solve=1e-4, count=1e-2, energy_roundoff=1e-15, vector_recompute=1e-2,
               lab_change_amplitude=1e-2)
    return {"A24": dict(row), "A48": dict(row), "hessian40": 1e-2, "test_stand_in": True}


def c6_failing(kdir, steps=1):
    """C-6 (a)'s failing input: a term breaking the director flip (1e-12 of the energy, linear in a13 at one node)
    added to (E1); the two signs with n = 0 run one damped step: their iterates part"""
    L, line, pg, Zs = KK.setup_res("A24", kdir)
    car = KK.read_json(Path(kdir) / "items" / "carry_A24.json")
    a = car["vectors"]["dir"]["a"]["1e-2"]
    V = KK.kick_field(pg, Zs["dir"])
    E_line = pg.energy(line, need_grad=False)
    xp = pg.pack(line + a * V)
    ring = int(np.argmax(np.max(np.abs(V[1:-1, :, 6]), axis=1))) + 1
    i = 10 + (ring - 1) * pg.nb + pg.off[6] + int(np.argmax(np.abs(V[ring, :, 6])))
    c = 1e-12 * abs(E_line) / abs(xp[i])

    def extra(x):
        g = np.zeros_like(x)
        g[i] = c
        return c * x[i], g
    flip = KK.flip_signs(KK.FLIP_D, pg)
    logs = {}
    work = Path(kdir) / "cache" / "tmp" / "c6_failing"
    for sg in (1, -1):
        sd = work / ("p" if sg > 0 else "m")
        if sd.exists():
            shutil.rmtree(sd)
        sd.mkdir(parents=True)
        x0 = pg.pack(line + sg * a * V)
        res = KK.path_one(pg, x0, sd, caps=dict(damp=steps, exact=0), flip=flip, extra=extra, tag="F")
        logs[sg] = res["log"]
    shutil.rmtree(work)
    hp = [(d["kind"], d["hf"]) for d in logs[1]]
    hm = [(d["kind"], d["h"]) for d in logs[-1]]
    m = min(len(hp), len(hm))
    part = any(hp[k] != hm[k] for k in range(m)) or len(hp) != len(hm)
    return dict(iterates_plus=len(hp), iterates_minus=len(hm), part=bool(part), term_over_E=1e-12, node=ring)


def serial(kdir):
    """one single-threaded process: C-10's first listing (against the first listing of the go, before anything else),
    the timing unit with the projection and the cut order, C-1 to C-5, C-8 and C-9, the carries and pre-tests on the
    three resolutions, C-6 (a)'s failing input"""
    kdir = Path(kdir)
    (kdir / "items").mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, KK._on_term)
    rec = dict(item="serial", code_fault=False, started_epoch=time.time(), steps=[])
    try:
        l1 = KK.control_C10(kdir, 1)
        rec["steps"].append("C-10 listing 1")
        states = {}
        states["C-10"] = dict(met=bool(l1["met"]), listing_1=dict(files=l1["files"], digest=l1["digest"],
                                                                  differences=l1["differences"]))
        if not l1["identical"]:
            states["C-10"]["reason"] = "the stored folders differ from the first listing of the go"
            KK.record_try(kdir, "C-10", False, "the stored folders differ from the first listing")
            KK.write_json(kdir / "items" / "controls_state.json", dict(controls=states, epoch=time.time()))
            rec["stopped"] = "C-10: the stored folders differ from the first listing: " + ", ".join(
                l1["differences"][:20])
            return rec
        if KK.cut_file(kdir).exists():
            cut = KK.read_json(KK.cut_file(kdir))
            rec["steps"].append("timing unit and cut order")
            rec["cut_read_from_go"] = True
        else:
            tm = test_timing() if KK.TEST is not None else timing_unit()
            KK.write_json(KK.timing_file(kdir), tm)
            cut = cut_order(tm, mem_rule(kdir))
            KK.write_json(KK.cut_file(kdir), cut)
            rec["steps"].append("timing unit and cut order")
        if not cut.get("go", True):
            (kdir / "PROJECTION_OVER_48").write_text(json.dumps(KK.jsonable(cut["after"])))
            rec["stopped"] = "the projection passes 48 hours with the cut list spent"
            return rec
        fns = dict(zip(CONTROLS_SERIAL, (control_C1, control_C2, control_C3, control_C4, control_C5, control_C8,
                                         control_C9)))
        if KK.TEST is not None:
            fns = {c: (lambda c_=c: test_control(c_)) for c in CONTROLS_SERIAL}
        for cid in CONTROLS_SERIAL:
            states[cid] = run_control(cid, kdir, fns[cid], record=(cid != "C-8"))
            rec["steps"].append(cid)
        for res in KK.RES_ORDER:
            f = kdir / "items" / f"carry_{res}.json"
            if not f.exists():
                car = KK.carry(res, kdir / "carry")
                KK.write_json(f, car)
            rec["steps"].append(f"carry {res}")
        cars = {res: KK.read_json(kdir / "items" / f"carry_{res}.json") for res in KK.RES_ORDER}
        f6 = kdir / "items" / "c6_failing.json"
        if not f6.exists():
            if KK.not_run_reason(dict(res="A24", vec="dir"), cars) is None:
                KK.write_json(f6, c6_failing(kdir))
            else:
                KK.write_json(f6, dict(part=False, reason="A24 or its vector not carried: not run"))
        c6f = KK.read_json(f6)
        l5 = {res: (cars[res].get("checks") or {}).get("L5", dict(met=False)) for res in KK.RES_ORDER}
        if states["C-8"].get("state") == "run":
            c8 = dict(states["C-8"])
            c8["L5"] = {res: bool(l5[res].get("met")) for res in ("A24", "B24")}
            c8["met"] = bool(states["C-8"]["met"] and all(c8["L5"].values()))
            tries = KK.record_try(kdir, "C-8", c8["met"], "with L5 on A24 and B24")
            c8["try_n"] = len(tries)
            KK.write_json(kdir / "items" / "controls" / "C-8.json", c8)
            states["C-8"] = c8
        states["C-6"] = dict(met=bool(c6f.get("part")), failing_input=c6f, note="the bit-level comparison of the "
                             "two code-control runs is read after the pool")
        states["C-7"] = dict(met=True, note="C-7 and its failing input (the run C7F_A24_s2) are read after the pool")
        KK.write_json(kdir / "items" / "controls_state.json", dict(controls=states, epoch=time.time()))
        rec["steps"].append("controls state")
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        KK.write_json(kdir / "items" / "serial.json", rec)
    return rec


# ============================================================================= the freeze, the refusals, the launcher
def identity_of(hashes):
    lines = "".join(f"{h}  {n}\n" for n, h in sorted(hashes.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


READ_PARTS = ("items", "carry", "scripts_frozen", "SERIAL_DONE", "CHECKS_NOT_MET", "CODE_FAULT", "REFUSED",
              "ALL_DONE", "PROJECTION_OVER_48", "logs_serial.txt", "logs_final.txt", "driver_log.txt", "driver_pid.txt")


def freeze(kdir, src=None, mem=None):
    """the scripts copied and hashed before a launch (K/scripts_frozen): the identity is the sha256 over the sorted
    per-file sha256 lines, the imported scripts included; the memory rule given at the launch recorded with them.
    It refuses to replace a frozen set that produced records (that read is moved whole first: new_read)."""
    kdir = Path(kdir)
    src = Path(src) if src else KK.SCRIPTS
    fz = kdir / "scripts_frozen"
    if fz.exists():
        if (kdir / "items").exists() and any((kdir / "items").iterdir()):
            raise SystemExit("refused: the frozen set produced a read; move it whole first (--new-read)")
        shutil.rmtree(fz)
    fz.mkdir(parents=True)
    hashes = {}
    for nm in OWN + KK.IMPORTED:
        shutil.copy2(src / nm, fz / nm)
        hashes[nm] = KK.sha_file(fz / nm)
    ident = identity_of(hashes)
    (fz / "hashes.json").write_text(json.dumps(dict(hashes=hashes), indent=1, sort_keys=True))
    (fz / "IDENTITY.txt").write_text(ident + "\n")
    KK.write_json(fz / "launch.json", dict(identity=ident, mem_rule_values=float(mem if mem else KK.MEM_RULE),
                                         source=str(src), epoch=time.time()), stamp=False)
    f = kdir / "control_changes.json"
    if f.exists():
        ch = KK.read_json(f)
        for cid in ch:
            for c in ch[cid]:
                if c.get("identity") is None:
                    c["identity"] = ident
        KK.write_json(f, ch, stamp=False)
    return ident


def new_read(kdir):
    """after a code fault, on a message: the whole earlier read moved to K/read_<n>/ (nothing deleted; its identity
    kept beside it); the next read starts from the start. The first listing of the go and the tries stay."""
    kdir = Path(kdir)
    f = kdir / "control_changes.json"
    pending = [c for cs in (KK.read_json(f).values() if f.exists() else []) for c in cs if c.get("identity") is None]
    if not ((kdir / "CODE_FAULT").exists() or pending):
        raise SystemExit("refused: a new read needs a recorded code fault or a logged change of a control's script "
                         "(a complete read is never set aside)")
    n = 1 + max([int(p_.name.split("_")[1]) for p_ in kdir.glob("read_*")] or [0])
    dest = kdir / f"read_{n}"
    dest.mkdir()
    fz = kdir / "scripts_frozen" / "IDENTITY.txt"
    (dest / "IDENTITY.txt").write_text(fz.read_text() if fz.exists() else "none\n")
    for nm in READ_PARTS:
        if (kdir / nm).exists():
            shutil.move(str(kdir / nm), str(dest / nm))
    return dest


def log_change(kdir, cid, text):
    """a change of a control's script, logged before the freeze that carries it (the freeze writes its identity in)"""
    kdir = Path(kdir)
    f = kdir / "control_changes.json"
    ch = KK.read_json(f) if f.exists() else {}
    ch.setdefault(cid, []).append(dict(identity=None, change=text, epoch=time.time()))
    KK.write_json(f, ch, stamp=False)
    return ch[cid][-1]


def mem_rule(kdir):
    f = Path(kdir) / "scripts_frozen" / "launch.json"
    return float(KK.read_json(f)["mem_rule_values"]) if f.exists() else KK.MEM_RULE


def refusals(kdir, src=None):
    """the launcher's refusals: a script changed after the freeze (frozen copy or tracked script against the
    frozen hashes), a stored profile whose hash differs from its end file"""
    kdir = Path(kdir)
    fz = kdir / "scripts_frozen"
    if src is None and (fz / "launch.json").exists():
        src = KK.read_json(fz / "launch.json").get("source")
    src = Path(src) if src else KK.SCRIPTS
    why = []
    if not (fz / "hashes.json").exists():
        return ["no frozen scripts"]
    hs = json.loads((fz / "hashes.json").read_text())["hashes"]
    for nm, h in hs.items():
        if KK.sha_file(fz / nm) != h:
            why.append(f"the frozen copy of {nm} differs from its hash")
        if not (src / nm).exists() or KK.sha_file(src / nm) != h:
            why.append(f"{nm} changed after the freeze")
    if identity_of(hs) != (fz / "IDENTITY.txt").read_text().strip():
        why.append("the identity differs")
    for grid in ("A", "B"):
        if not KK.load_line(grid)["ok"]:
            why.append(f"the stored profile on grid {grid}: its hash differs from its end file")
    return why


class Pool:
    """at most `slots` processes; a job starts only while the sum of the declared values of the running jobs stays
    under `mem` (the first job of an empty pool always starts); longest first in the given order"""

    def __init__(self, slots=12, mem=KK.MEM_RULE, log=print):
        self.slots, self.mem, self.log = slots, mem, log
        self.running = {}

    def used(self):
        return sum(j["declared"] for j in self.running.values())

    def can_start(self, dec):
        return len(self.running) < self.slots and (not self.running or self.used() + dec <= self.mem)

    def start(self, jid, cmd, dec, env, logf):
        fh = open(logf, "a")
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, process_group=0)
        self.running[jid] = dict(proc=p, declared=dec, fh=fh, started=time.time())
        self.log(f"start {jid} pid {p.pid} declared {dec:.3e} used {self.used():.3e}")
        return p

    def reap(self):
        done = []
        for jid, j in list(self.running.items()):
            rc = j["proc"].poll()
            if rc is not None:
                j["fh"].close()
                done.append((jid, rc))
                del self.running[jid]
        return done


def run_pool(jobs, launch, result_of, kdir, slots=12, mem=KK.MEM_RULE, cap_epoch=None, poll=5.0, log=print):
    """the pool: jobs (id, declared) in order; launch(id) -> (cmd, env, logfile); result_of(id) -> the result
    record or None. A code fault stops the launching; the running jobs end and save; returns (faults, not_started)."""
    pool = Pool(slots, mem, log)
    queue = list(jobs)
    faults = []
    stop_launch = False
    not_started = []
    while queue or pool.running:
        now = time.time()
        if cap_epoch is not None and now >= cap_epoch and queue:
            not_started += [q[0] for q in queue]
            queue = []
        while queue and not stop_launch and pool.can_start(queue[0][1]):
            jid, dec = queue.pop(0)
            cmd, env, lf = launch(jid)
            pool.start(jid, cmd, dec, env, lf)
        for jid, rc in pool.reap():
            rr = result_of(jid)
            log(f"end {jid} rc {rc} word {None if rr is None else rr.get('word')}")
            if rr is None or rr.get("code_fault") or rc != 0:
                faults.append(dict(id=jid, rc=rc, error=(rr or {}).get("error"),
                                   traceback=(rr or {}).get("traceback")))
                stop_launch = True
        if stop_launch and queue:
            not_started += [q[0] for q in queue]
            queue = []
        if pool.running:
            time.sleep(poll)
    return faults, not_started


# what a control not met after its tries guards (section 7's Guards column), as the runs it leaves without a word
GUARD_RUNS = {"C-1": "all", "C-2": ("I", "II", "C7", "C7F"), "C-3": ("I", "II", "C7", "C7F"),
              "C-4": ("I", "II", "C7", "C7F"), "C-5": ("I", "II", "C7", "C7F"), "C-6": (), "C-7": (), "C-8": ("I", "II"),
              "C-9": "all", "C-10": "all"}


def pool_jobs(cut, carries=None, guarded=(), mem=None):
    """the pool's runs in order, with the runs not started: removed by the cut order, guarded by a control not met
    after its tries, or on a resolution not carried (section 2): (jobs, not_run {id: reason})"""
    jobs, not_run = [], {}
    for sp in KK.run_specs():
        if sp["kind"] in cut.get("cut_kinds", []):
            continue
        if sp["kind"] == "second_sign" and sp["res"] in cut.get("second_sign_cut", []):
            continue
        g = [c for c in guarded if GUARD_RUNS.get(c) == "all" or sp["path"] in GUARD_RUNS.get(c, ())]
        if g:
            not_run[sp["id"]] = "not run: guarded by " + ", ".join(g) + " (not met after its tries)"
            continue
        if carries is not None:
            why = KK.not_run_reason(sp, carries)
            if why:
                not_run[sp["id"]] = f"not run: {sp['res']} {why}"
                continue
        jobs.append((sp["id"], declared(sp["res"], sp["path"])))
    return jobs, not_run


def driver(kdir, accept_misses=False):
    """the launcher, from the frozen copy: the refusals (a changed script, a stored file whose hash differs, records
    of another identity, a code fault under this identity); the serial process; SERIAL_DONE; the pool (at most 12
    single-threaded processes, longest first, under the launch's memory rule); the final process; ALL_DONE.
    CODE_FAULT on a code fault (the launching stops, the running runs end and save); CHECKS_NOT_MET when a control
    is not met (with tries left the launcher stops, unless the relaunch accepts the misses: then, as after the third
    try, the pool runs what those controls do not guard)."""
    kdir = Path(kdir)

    def log(msg):
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)
    if HERE.name != "scripts_frozen":
        log("refused: the launcher runs from the frozen copy only")
        return 2
    (kdir / "driver_pid.txt").write_text(str(os.getpid()))
    why = refusals(kdir)
    if (kdir / "CODE_FAULT").exists():
        why.append("a code fault under this identity: a faulted item is never resumed (a new identity and a new read)")
    ids = KK.record_identities(kdir) if (kdir / "items").exists() else {}
    other = sorted({str(v) for v in ids.values()} - {str(KK.IDENTITY)})
    if other:
        why.append("records of another frozen identity in this read: " + ", ".join(other))
    if why:
        log("refused: " + "; ".join(why))
        (kdir / "REFUSED").write_text("\n".join(why) + "\n")
        return 2
    cap_epoch = float((kdir / "cap_epoch.txt").read_text().strip())
    mem = mem_rule(kdir)
    py = sys.executable
    me = str(HERE / "m5_74_run.py")
    env = _env(kdir)
    if not (kdir / "SERIAL_DONE").exists():
        log("serial process")
        with open(kdir / "logs_serial.txt", "a") as fh:
            rc = subprocess.call([py, "-I", "-B", me, "--serial", "--run", str(kdir)], stdout=fh,
                                 stderr=subprocess.STDOUT, env=env)
        sr = KK.read_json(kdir / "items" / "serial.json") if (kdir / "items" / "serial.json").exists() else None
        if sr is None or sr.get("code_fault") or rc != 0:
            KK.write_json(kdir / "CODE_FAULT", dict(item="serial", rc=rc, error=(sr or {}).get("error"),
                                                    traceback=(sr or {}).get("traceback")))
            log("code fault in the serial process")
            return 1
        if (kdir / "PROJECTION_OVER_48").exists():
            log("the projection passes 48 hours: the go does not start")
            return 3
        if sr.get("stopped") and "C-10" in sr["stopped"]:
            KK.write_json(kdir / "CHECKS_NOT_MET", dict(controls={"C-10": sr["stopped"]}))
            log(sr["stopped"])
            return 4
        st = KK.read_json(kdir / "items" / "controls_state.json")["controls"]
        bad = {c: s_ for c, s_ in st.items() if not s_.get("met")}
        if bad:
            tries = KK.check_tries(kdir)
            final = {c for c, s_ in bad.items() if s_.get("state") == "final" or KK.misses(kdir, c) >= TRIES}
            left = sorted(set(bad) - final)
            KK.write_json(kdir / "CHECKS_NOT_MET", dict(controls={c: dict(tries=len(tries.get(c, [])),
                                                                          misses=KK.misses(kdir, c),
                                                                          final=c in final, record=s_)
                                                                  for c, s_ in bad.items()},
                                                        accepted=bool(accept_misses)))
            if left and not accept_misses:
                log("a control not met with tries left: " + ", ".join(left) + " (the launcher stops)")
                return 4
            log("controls not met (final or accepted): " + ", ".join(sorted(bad)) + "; the pool runs what they do "
                "not guard")
        (kdir / "SERIAL_DONE").write_text(str(time.time()))
    cut = KK.read_json(KK.cut_file(kdir))
    st = KK.read_json(kdir / "items" / "controls_state.json")["controls"]
    guarded = sorted(c for c, s_ in st.items() if not s_.get("met"))
    carries = {res: KK.read_json(kdir / "items" / f"carry_{res}.json") for res in KK.RES_ORDER
               if (kdir / "items" / f"carry_{res}.json").exists()}
    jobs, not_run = pool_jobs(cut, carries, guarded)
    for jid, reason in not_run.items():
        f = kdir / "items" / jid / "result.json"
        if not f.exists():
            KK.write_json(f, dict(item=jid, word="NOT RUN", final=True, reason=reason))
    done = []
    for j in jobs:
        f = kdir / "items" / j[0] / "result.json"
        if f.exists():
            r_ = KK.read_json(f)
            if r_.get("code_fault"):
                log(f"refused: {j[0]} faulted under this identity")
                return 2
            if r_.get("final"):
                done.append(j[0])
    jobs = [j for j in jobs if j[0] not in done]

    def launch(jid):
        (kdir / "items" / jid).mkdir(parents=True, exist_ok=True)
        return [py, "-I", "-B", me, "--item", jid, "--run", str(kdir)], env, str(kdir / "items" / jid / "log.txt")

    def result_of(jid):
        f = kdir / "items" / jid / "result.json"
        return KK.read_json(f) if f.exists() else None
    log(f"pool: {len(jobs)} runs ({len(done)} done before, {len(not_run)} not run), memory rule {mem:.3e}")
    faults, not_started = run_pool(jobs, launch, result_of, kdir, mem=mem, cap_epoch=cap_epoch, log=log)
    for jid in not_started:
        if not faults:
            KK.write_json(kdir / "items" / jid / "result.json", dict(item=jid, word="CUT", final=True,
                                                                    reason="past the wall cap (not started)"))
    if faults:
        KK.write_json(kdir / "CODE_FAULT", dict(faults=faults, not_started=not_started))
        log("code fault: " + ", ".join(f["id"] for f in faults))
        return 1
    log("final process")
    with open(kdir / "logs_final.txt", "a") as fh:
        rc = subprocess.call([py, "-I", "-B", me, "--final", "--run", str(kdir)], stdout=fh, stderr=subprocess.STDOUT,
                             env=env)
    wr = KK.read_json(kdir / "items" / "words.json") if (kdir / "items" / "words.json").exists() else None
    if wr is None or wr.get("code_fault") or wr.get("refused") or rc != 0:
        KK.write_json(kdir / "CODE_FAULT", dict(item="final", rc=rc, error=(wr or {}).get("error") or
                                                (wr or {}).get("reason"), traceback=(wr or {}).get("traceback")))
        log("code fault in the final process")
        return 1
    (kdir / "ALL_DONE").write_text(str(time.time()))
    log("all done")
    return 0


# ============================================================================= the selftest (toys of its own)
class Check:
    def __init__(self):
        self.rows = []

    def __call__(self, name, ok, info=""):
        self.rows.append((name, bool(ok), info))
        print(f"  {'ok  ' if ok else 'FAIL'} {name} {info}", flush=True)

    def all_ok(self):
        return all(r_[1] for r_ in self.rows)


def toy_polar(nphi=6, n=24, rmin=1e-3, delta=0.03):
    r = np.concatenate([[0.0], np.geomspace(rmin, 8.0, n)])
    X10 = HX.closed_X10(r, delta)
    line = KK.line_samples(X10, nphi)
    pg = KK.PG(r, nphi, CFG, line)
    prof = np.exp(-0.5 * (np.log(np.maximum(r, 1e-300)) - np.log(0.06)) ** 2) * (r > 0)
    prof[-1] = 0.0
    K = np.zeros_like(line)
    K[:, :, 6] = prof[:, None] * np.real((0.7 + 0.2j) * np.exp(1.5j * pg.phi))[None, :]
    K[:, :, 7] = prof[:, None] * np.real((-0.3 + 0.9j) * np.exp(1.5j * pg.phi))[None, :]
    return pg, line, K, X10


def selftest_core(ck):
    rng = np.random.default_rng(101)
    pg, line, K, X10 = toy_polar(nphi=12, n=30)
    hs = HX.local_hessians(X10, pg.r, CFG, sel=HX.SEL_NONE, order=1)
    E, Eg = pg.energy(line, need_grad=False), HX.energy_G(pg.r, hs["e"])[0]
    ck("(E1) on the angle-independent toy line equals IE-G", abs(E - Eg) <= 1e-13 * abs(Eg), f"{abs(E - Eg) / Eg:.1e}")
    ck("pack and unpack are inverse on the line (round-off)", np.max(np.abs(pg.unpack(pg.pack(line)) - line))
       <= 1e-15 * np.max(np.abs(line)))
    try:
        bad = line.copy()
        bad[3, :, 0] += (-1.0) ** np.arange(pg.N)
        pg.pack(bad)
        ck("a field with Nyquist content is refused by pack", False)
    except ValueError:
        ck("a field with Nyquist content is refused by pack", True)
    r_ = toy_grid()
    pgt, x = toy_field(r_, 12, rng)
    Et, gt = pgt.grad_x(x)
    idx = rng.choice(pgt.n, 30, replace=False)
    h = 1e-6
    fd = np.array([(pgt.energy_x(x + h * np.eye(1, pgt.n, i)[0]) - pgt.energy_x(x - h * np.eye(1, pgt.n, i)[0]))
                   / (2 * h) for i in idx])
    err = float(np.max(np.abs(fd - gt[idx])) / np.max(np.abs(gt)))
    ck("the gradient of (E1) against central differences (toy, gaps of order one)", err <= 1e-6, f"{err:.1e}")
    ab = KK.assemble(pgt, pgt.unpack(x))
    v = rng.normal(size=pgt.n)
    Hv = KK.band_matvec(ab, pgt.kd, v)
    fdv = (pgt.grad_x(x + h * v)[1] - pgt.grad_x(x - h * v)[1]) / (2 * h)
    e2 = float(np.max(np.abs(Hv - fdv)) / np.max(np.abs(Hv)))
    ck("the assembled Hessian times a vector against differences of the gradient", e2 <= 1e-6, f"{e2:.1e}")
    blk = KK.assemble(pgt, pgt.unpack(x), out="blocks")
    vb = np.zeros((pgt.nfree + 1, pgt.nb))
    vb[0, :10] = v[:10]
    vb[1:] = v[10:].reshape(pgt.nfree, pgt.nb)
    q1 = np.einsum("ki,kij,kj->", vb, blk["D"], vb) + 2 * np.einsum("ki,kij,kj->", vb[:-1], blk["C"], vb[1:])
    ck("the ring blocks and the band hold one matrix", abs(q1 - v @ Hv) <= 1e-12 * abs(v @ Hv))
    prm = HX.dens_prm(CFG)
    Kc = HX.kc_matrix()
    hsr = HX.local_hessians(X10[:3], pg.r[:3], CFG)
    t = KK.GX6[0]
    L = pg.r[1] - pg.r[0]
    xt = (1 - t) * X10[0] + t * X10[1]
    vin = np.concatenate([xt, (X10[1] - X10[0]) / L, Kc @ xt / (pg.r[0] + t * L)])
    hh, _, _ = KK.point_hessian(vin, prm)
    c = _cmp(hh, hsr["h"][0, 0], 1e-12)
    ck("the local Hessian at a sector point equals the read's jets", c["met"], f"{c['abs_over_largest']:.1e}")
    import mpmath
    vin = gen_point(1e-10, rng)
    hh, _, _ = KK.point_hessian(vin, prm)
    ref = HX.hessian_projector(vin, prm, list(range(30)), mp=mpmath, digits=40)
    c = _cmp(hh, ref, 1e-8)
    ck("the local Hessian at a general point, weak half-gap 1e-10, against 40 digits", c["met"],
       f"{c['abs_over_largest']:.1e} {c['per_entry']:.1e}")
    hf, _, _ = KK.point_hessian(vin, prm, mode=1)
    ck("  its failing input (the read's sector form forced) fails", not _cmp(hf, ref, 1e-8)["met"])
    # the director flip at the bit level: energy, gradient, banded Hessian
    Xp = pg.unpack(pg.pack(line + 0.003 * K) + 1e-5 * rng.standard_normal(pg.n))
    Xm = Xp.copy()
    Xm[..., list(KK.FLIP_D)] *= -1.0
    fl = KK.flip_signs(KK.FLIP_D, pg)
    xp_, xm_ = pg.pack(Xp), pg.pack(Xm)
    ck("the director flip maps the packed unknowns to the bit", np.array_equal(xp_ * fl, xm_))
    Ep, gp = pg.grad_x(xp_)
    Em, gm = pg.grad_x(xm_)
    ck("the director flip leaves (E1) unchanged to the bit", Ep == Em)
    ck("the director flip maps the gradient to the bit", np.array_equal(gp * fl, gm))
    abp = KK.assemble(pg, Xp, sigma_g=KK.SIG_B)
    abm = KK.assemble(pg, Xm, sigma_g=KK.SIG_B)
    kd = pg.kd
    flb = np.zeros_like(abp)
    for d in range(kd + 1):
        flb[kd - d, d:] = fl[:pg.n - d] * fl[d:]
    ck("the director flip maps the banded Hessian to the bit", np.array_equal(abp * flb, abm))
    tn = KK.turn_samples(Xp, pg.N // 3)
    Et_ = pg.energy(tn, need_grad=False)
    ck("the turn by 2 pi / 3 leaves (E1) unchanged (round-off)", abs(Et_ - Ep) <= 1e-13 * abs(Ep),
       f"{abs(Et_ - Ep) / abs(Ep):.1e}")


def selftest_paths(ck):
    pg, line, K, X10 = toy_polar(nphi=6, n=20)
    a = 3e-3
    x0 = pg.pack(line + a * K)
    empty = np.array([], dtype=np.int64)
    caps = dict(damp=25, exact=30)
    work = KK.KDIR / "cache" / "tmp" / "selftest_paths"
    if work.exists():
        shutil.rmtree(work)
    (work / "seg").mkdir(parents=True)
    (work / "res").mkdir(parents=True)
    ev = KK.Evals(pg)
    cp = dict(KK.CAPS)
    cp.update(caps)
    xs, rs = HX.continuation(x0, ev.ev, ev.evh, empty, empty, 1.0, caps=cp)
    out = KK.path_one(pg, x0, work / "seg", caps=caps)
    ck("the driver in segments of 10 equals one call to the bit", np.array_equal(out["x"], xs)
       and (out["word"] is None) == (rs["word"] is None) and out["state"]["damped"] == rs["damped_steps"],
       f"damped {rs['damped_steps']} exact {rs['exact_steps']} word {rs['word']}")
    # a stop after 13 Hessians, then a resume
    calls = dict(n=0)
    orig = KK.check_cb

    def stopper():
        calls["n"] += 1
        return "stopped by a signal" if calls["n"] == 14 else None
    KK.check_cb = stopper
    try:
        o1 = KK.path_one(pg, x0, work / "res", caps=caps)
    finally:
        KK.check_cb = orig
    o2 = KK.path_one(pg, x0, work / "res", caps=caps)
    ck("a stop saves its state and reads CUT", o1["word"] == "CUT" and (work / "res" / "stop_I.npz").exists())
    ck("the resume continues with the same arithmetic (the end to the bit)", np.array_equal(o2["x"], xs),
       f"resumes {o2['state']['resumes']}")
    # C-6 (a) on the toy: the - sign's iterates the director images of the + sign's, to the bit
    fl = KK.flip_signs(KK.FLIP_D, pg)
    logs = {}
    for sg in (1, -1):
        d_ = work / f"c6_{sg}"
        d_.mkdir()
        logs[sg] = KK.path_one(pg, pg.pack(line + sg * a * K), d_, caps=dict(damp=12, exact=5), flip=fl)
    hp = [(d["kind"], d["hf"]) for d in logs[1]["log"]]
    hm = [(d["kind"], d["h"]) for d in logs[-1]["log"]]
    ck("C-6 (a) on a toy: every iterate of the - sign the D image of the + sign's, to the bit", hp == hm and len(hp) > 10,
       f"{len(hp)} calls")
    i_ = 10 + 5 * pg.nb + pg.off[6] + 1
    xp_ = pg.pack(line + a * K)
    cc = 1e-12 * abs(pg.energy(line, need_grad=False)) / abs(xp_[i_])

    def extra(x):
        g = np.zeros_like(x)
        g[i_] = cc
        return cc * x[i_], g
    lf = {}
    for sg in (1, -1):
        d_ = work / f"c6f_{sg}"
        d_.mkdir()
        lf[sg] = KK.path_one(pg, pg.pack(line + sg * a * K), d_, caps=dict(damp=2, exact=0), flip=fl, extra=extra)
    hp = [(d["kind"], d["hf"]) for d in lf[1]["log"]]
    hm = [(d["kind"], d["h"]) for d in lf[-1]["log"]]
    ck("  its failing input (a term breaking the flip, 1e-12 of the energy): the iterates part", hp != hm)
    # path II on the toy (a short cap)
    d_ = work / "p2"
    d_.mkdir()
    o = KK.path_two(pg, pg.pack(line), x0, d_, cap=40, shift=400.0)
    ck("path II runs its L-BFGS-B and then the driver", "lbfgs" in o and o["lbfgs"]["evaluations"] <= 40 + 2,
       f"{o['lbfgs']['message'][:40]}; driver word {o['word']}")
    # C-7's subspace on the toy: a return from a bump of the trace in the line's own sector at zero coupling
    pz, linez, Kz, X10z = toy_polar(nphi=6, n=20)
    cfg0 = HX.key_cfg("EC-d0.03")
    pz = KK.PG(pz.r, 6, cfg0, linez)
    hsz = HX.local_hessians(X10z, pz.r, cfg0, sel=HX.SEL_SECTOR, order=2)
    sub = KK.SectorSub(pz, linez)
    yl = sub.pack(linez)
    Xs = linez.copy()
    Xs[1:-1, :, 0] += 1e-4 * np.exp(-0.5 * (np.log(pz.r[1:-1]) - np.log(0.3)) ** 2)[:, None]
    ys = sub.pack(Xs)
    evs = KK.Evals(pz, sub=sub)
    E0, g0, ab0 = evs.evh(yl)
    ck("C-7's subspace: its band is the restriction of the full assembly (symmetric, positive at the toy line)",
       ab0.shape[0] == 8, f"n {sub.n}")
    d_ = work / "c7"
    d_.mkdir()
    o7 = KK.path_one(pz, ys, d_, caps=dict(damp=50, exact=30), sub=sub, tag="C7")
    dist = np.sqrt(pz.gnorm2(sub.X(o7["x"]) - linez))
    ck("C-7's path on a toy at zero coupling ends (the end test on the subspace)", o7["word"] is None,
       f"word {o7['word']} damped {o7['state']['damped']} exact {o7['state']['exact']} distance {dist:.1e}")
    shutil.rmtree(work)


def selftest_readers(ck):
    rec = control_C9()
    for k_, v_ in rec["parts"].items():
        ck(f"C-9 ({k_})", v_["met"], json.dumps(KK.jsonable({kk: vv for kk, vv in v_.items() if kk in
                                                                 ("S_d", "tilt", "top", "cut", "wall", "word")}))[:120])
    ck("C-9's failing inputs fail", rec["failing_input_fails"])
    pg, line, K, X10 = toy_polar(nphi=24, n=40)
    X = line + 1e-3 * K
    X[0] = line[0]
    E1 = pg.energy(X, need_grad=False)
    El = KK.lab_energy(pg, X)
    ck("the lab-frame energy on 96 lab angles agrees with (E1) on a smooth toy", abs(El - E1) <= 1e-8 * abs(E1),
       f"{abs(El - E1) / abs(E1):.1e}")
    rho09 = float(np.interp(0.9 * 0.015, X10[:, 1], pg.r))
    rd = KK.readouts(pg, X, X, line, rho09, "dir", None, 1e-6)
    ck("the readouts run on a kicked toy (A_ps = 1 at the start)", abs(rd["A_ps"] - 1.0) < 1e-15, rd["carrier"])
    se = KK.sections(pg, X, line)
    ck("the sections hold the nodes within 0.5", se["l3"].shape[0] == int(np.sum(pg.r <= 0.5)))


def selftest_words(ck):
    d1 = dict(dir=(1e-6, 1e-6, 1e-6), time=(1e-6, 1e-6, 1e-6))
    w = KK.words(synthetic_ctx(d1))
    ck("FALLS on resolved equal drops", w["kicks"]["dir"]["energy"]["word"] == "FALLS")
    ck("SPLITS THE SPECTATOR PAIR, the amplitude decayed", w["kicks"]["dir"]["endpoint"]["word"] ==
       "SPLITS THE SPECTATOR PAIR" and w["kicks"]["dir"]["endpoint"]["reading"].startswith("the pair-to-spectator"))
    ck("EQUAL on equal resolved drops", w["choices"]["word"] == "EQUAL")
    ck("against the registered expectation: agrees in full", w["against"]["registered"] == "agrees in full")
    ck("against the dated opinion: differs", w["against"]["dated_opinion"] == "differs")
    w = KK.words(synthetic_ctx(d1, A_ps=0.5))
    ck("SPLITS with a tilted core", w["kicks"]["dir"]["endpoint"]["reading"] == "with a tilted core")
    w = KK.words(synthetic_ctx(d1, split=False))
    ck("ANOTHER ENDPOINT without a split", w["kicks"]["dir"]["endpoint"]["word"] == "ANOTHER ENDPOINT")
    ck("  against the expectation: differs", w["against"]["registered"] == "differs")
    w = KK.words(synthetic_ctx(d1, rose={("dir", "B24"): [dict(step=3, rise=1e-12)]}))
    ck("ENERGY ROSE blocks FALLS (an input that must not reach the word)", w["kicks"]["dir"]["energy"]["word"] ==
       "NOT DECIDED")
    w = KK.words(synthetic_ctx(d1, pre="NOT MET"))
    ck("a pre-test NOT MET blocks FALLS", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED")
    w = KK.words(synthetic_ctx(dict(dir=(1e-6, 1.5e-6, 0.4e-6), time=d1["time"])))
    ck("a drop not above its spread blocks FALLS", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED")
    w = KK.words(synthetic_ctx(dict(dir=(1e-6, 1.15e-6, 1e-6), time=d1["time"])))
    ck("FALLS not resolved when the spread passes 0.1 of the drop", w["kicks"]["dir"]["energy"]["word"] == "FALLS"
       and not w["kicks"]["dir"]["energy"]["resolved"] and w["choices"]["word"] == "NOT DECIDED")
    w = KK.words(synthetic_ctx(d1, endpoints=dict(dir=(True, False, True), time=(True, True, True))))
    ck("NOT CONVERGED without an endpoint on a resolution", w["kicks"]["dir"]["endpoint"]["word"] == "NOT CONVERGED"
       and w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED")
    w = KK.words(synthetic_ctx(d1, flags={("dir", "A48"): ["AT THE ANGULAR LIMIT"]}))
    ck("a flag at the angular limit gives NOT RESOLVED IN THE GRID", w["kicks"]["dir"]["endpoint"]["word"] ==
       "NOT RESOLVED IN THE GRID")
    w = KK.words(synthetic_ctx(d1, Sigma=dict(dir=(1e-3, 1.2e-3, 1e-3), time=(1e-3, 1e-3, 1e-3))))
    ck("Sigma off by 20 percent on B24: NOT RESOLVED IN THE GRID", w["kicks"]["dir"]["endpoint"]["word"] ==
       "NOT RESOLVED IN THE GRID")
    w = KK.words(synthetic_ctx(d1, flags={("dir", r_): ["REACHES THE WALL"] for r_ in KK.RES_ORDER}))
    ck("REACHES THE WALL carried in the sentence, the word stands", w["kicks"]["dir"]["endpoint"]["word"] ==
       "SPLITS THE SPECTATOR PAIR" and any("WALL" in q for q in w["kicks"]["dir"]["endpoint"]["qualifiers"]))
    w = KK.words(synthetic_ctx(d1, route_state="differs"))
    ck("path II at another endpoint: NOT DECIDED (the route)", w["kicks"]["dir"]["endpoint"]["word"] == "NOT DECIDED")
    w = KK.words(synthetic_ctx(d1, seed_state="depends"))
    ck("the second seed's endpoint differs: the qualifier, and the choices NOT DECIDED",
       w["choices"]["word"] == "NOT DECIDED" and any("family" in q for q in w["kicks"]["dir"]["endpoint"]["qualifiers"]))
    w = KK.words(synthetic_ctx(d1, controls_met=dict({"C-3": False})))
    ck("a guarding control not met gives NOT DECIDED", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED" and
       w["kicks"]["dir"]["endpoint"]["word"] == "NOT DECIDED")
    w = KK.words(synthetic_ctx(d1, controls_met=dict({"C-7": False})))
    ck("C-7 not met does not reach the record words", w["kicks"]["dir"]["energy"]["word"] == "FALLS")
    w = KK.words(synthetic_ctx(dict(dir=(2e-6,) * 3, time=(1e-6,) * 3)))
    ck("DIFFERENT, the pair-to-director drop the larger: the dated opinion agrees", w["choices"]["word"] ==
       "DIFFERENT" and w["against"]["dated_opinion"] == "agrees")
    w = KK.words(synthetic_ctx(dict(dir=(1e-6,) * 3, time=(2e-6,) * 3)))
    ck("DIFFERENT the other way: differs in the direction", w["against"]["dated_opinion"] == "differs in the direction")
    w = KK.words(synthetic_ctx(dict(dir=(1e-6,) * 3, time=(1.05e-6,) * 3)))
    ck("a difference between the two bars: NOT DECIDED", w["choices"]["word"] == "NOT DECIDED")
    w = KK.words(synthetic_ctx(d1, carried=False))
    ck("a resolution not carried: NOT DECIDED", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED")
    w = KK.words(synthetic_ctx(dict(dir=(1e-6, 3e-6, 0.2e-6), time=d1["time"])))
    ck("the audit's record: drops that disagree across resolutions do not read SPLITS",
       w["kicks"]["dir"]["endpoint"]["word"] == "NOT RESOLVED IN THE GRID" and w["kicks"]["dir"]["energy"]["word"]
       == "NOT DECIDED", w["kicks"]["dir"]["endpoint"]["word"])
    w = KK.words(synthetic_ctx(d1, rose={("dir", "B24"): [dict(step=5, rise="1e-11")]}))
    ck("ENERGY ROSE on one resolution only: the flags differ, NOT RESOLVED IN THE GRID",
       w["kicks"]["dir"]["endpoint"]["word"] == "NOT RESOLVED IN THE GRID")


def selftest_launcher(ck):
    work = KK.KDIR / "cache" / "tmp" / "selftest_launcher"
    if work.exists():
        shutil.rmtree(work)
    (work / "items").mkdir(parents=True)
    py = sys.executable
    seen = []

    def launch(jid):
        code = ("import time,json,sys; time.sleep(%s); open(sys.argv[1],'w').write(json.dumps(dict(word=None,"
                "final=True,code_fault=%s)))" % ("0.8", "True" if jid == "fault" else "False"))
        return [py, "-I", "-B", "-c", code, str(work / "items" / f"{jid}.json")], _env(work), str(work / f"{jid}.log")

    def result_of(jid):
        f = work / "items" / f"{jid}.json"
        return KK.read_json(f) if f.exists() else None

    def logf(msg):
        seen.append(msg)
    jobs = [(f"j{i}", 3.0e9) for i in range(5)]
    t0 = time.time()
    faults, ns = run_pool(jobs, launch, result_of, work, slots=12, mem=6.0e9, poll=0.1, log=logf)
    peak = 0
    cur = 0
    for m_ in seen:
        if m_.startswith("start"):
            cur += 1
        elif m_.startswith("end"):
            cur -= 1
        peak = max(peak, cur)
    ck("the memory rule: two jobs of 3e9 at once under 6e9", peak == 2 and not faults, f"peak {peak}")
    seen.clear()
    faults, ns = run_pool([(f"k{i}", 1.0) for i in range(15)], launch, result_of, work, slots=12, poll=0.1, log=logf)
    peak = cur = 0
    for m_ in seen:
        cur += 1 if m_.startswith("start") else (-1 if m_.startswith("end") else 0)
        peak = max(peak, cur)
    ck("the pool: at most 12 processes", peak == 12, f"peak {peak}")
    seen.clear()
    faults, ns = run_pool([("fault", 1.0), ("after1", 1.0e10), ("after2", 1.0)], launch, result_of, work, slots=12,
                          mem=6.0e9, poll=0.1, log=logf)
    ck("a code fault stops the launching; the rest is not started", len(faults) == 1 and "after1" in ns)
    faults, ns = run_pool([("c1", 1.0)], launch, result_of, work, cap_epoch=time.time() - 1, poll=0.1, log=logf)
    ck("past the wall cap nothing starts", ns == ["c1"])
    # the freeze and the refusals
    kd = work / "K"
    kd.mkdir()
    src = work / "src"
    src.mkdir()
    for nm in OWN + KK.IMPORTED:
        shutil.copy2(KK.SCRIPTS / nm, src / nm)
    freeze(kd, src)
    ck("the freeze: no refusal on unchanged scripts", refusals(kd, src) == [])
    with open(src / "m5_74_kick.py", "ab") as fh:
        fh.write(b"\n")
    why = refusals(kd, src)
    ck("a script changed after the freeze is refused", any("changed after the freeze" in w_ for w_ in why))
    freeze(kd, src)
    orig = KK.load_line
    KK.load_line = lambda grid: dict(ok=False)
    try:
        why = refusals(kd, src)
    finally:
        KK.load_line = orig
    ck("a stored file whose hash differs is refused", any("hash differs" in w_ for w_ in why))
    ck("the frozen identity is read by the read's module the same way",
       HX.frozen_identity(kd / "scripts_frozen") is not None)
    shutil.rmtree(work)


def selftest_controls(ck):
    for fn, kw in ((control_C1, dict(grids=(("A", 24),))), (control_C2, {}), (control_C5, {}), (control_C8, {}),
                   (control_C3, dict(quick=True))):
        rec = fn(**kw)
        ck(f"{rec['control']} met on its inputs", rec["met"])
        ck(f"  {rec['control']}'s failing input fails", rec.get("failing_input_fails"))
    t = timing_unit(res_list=("A24",), n_eg=2, n_h=1, n_f=2, extras=False)
    ck("the timing unit runs on a toy of A24's size", t["A24"]["n"] == 175276, f"kd {t['A24']['kd']}")


def _fake_backgrounds(root, grids=(("A", 40), ("B", 60))):
    """a fake stored folder of toys (never the stored line): per grid the closed form of zero coupling at delta
    0.03 on a short radial grid, its end file with the two lowest values at 3/2 of each pair found by the read's
    code, and the profile's hash"""
    out = {}
    for g, nr in grids:
        r = np.concatenate([[0.0], np.geomspace(1e-7, 8.0, nr)])
        X10 = HX.closed_X10(r, 0.03)
        d = Path(root) / "run_h" / "backgrounds" / f"H_{KK.KEY}_g{g}"
        d.mkdir(parents=True)
        KK.save_npz(d / "profile_continued.npz", r=r, X=X10)
        hs = HX.local_hessians(X10, r, CFG)
        bm = HX.block_matrices(hs, r, KK.ANTI, KK.NU, True)
        cs, sg = HX.ladder_counts(bm)
        vals = HX.values_block(bm, cs, sg, n_below=6, n_above=0)["below"]
        rho09 = float(np.interp(0.9 * 0.015, X10[:, 1], r))
        below = []
        for v in vals:
            if v["value"] is None:
                continue
            z = HX.inverse_vector(bm, v["value"])
            v["content"] = HX.vector_content(bm, z, rho09)
            below.append(v)
        hsE = HX.local_hessians(X10, r, CFG, sel=HX.SEL_NONE, order=1)
        end = dict(continuation=dict(profile_sha256=KK.sha_file(d / "profile_continued.npz"),
                                     E_continued=HX.energy_G(r, hsE["e"])[0]), rho_0_9=rho09,
                   blocks=dict(h3=dict(values=dict(below=below))))
        end["rho_0.9"] = rho09
        KK.write_json(d / "end.json", end)
        out[g] = r
    return out


def selftest_e2e(ck):
    """the carry, two runs and the final process end to end on a fake stored folder of toys, the caps cut to a few
    steps (the code paths only: no number of the plan)"""
    work = KK.KDIR / "cache" / "tmp" / "selftest_e2e"
    if work.exists():
        shutil.rmtree(work)
    fake = work / "m5_70"
    kd = work / "K"
    (kd / "items").mkdir(parents=True)
    (kd / "cap_epoch.txt").write_text(str(time.time() + 3600))
    _fake_backgrounds(fake)
    save = (KK.M570, KK.M573, dict(KK.CAPS), dict(KK.RES), KK.RES_ORDER)
    KK.M570, KK.M573 = fake, fake
    KK.CAPS.update(damp=2, exact=2)
    try:
        for res in KK.RES_ORDER:
            car = KK.carry(res, kd / "carry")
            KK.write_json(kd / "items" / f"carry_{res}.json", car)
        ck("the carry runs on a fake folder (L1, L2, L3, L4, L5, the pre-tests)", all(
            "L1" in KK.read_json(kd / "items" / f"carry_{r_}.json")["checks"] for r_ in KK.RES_ORDER),
           json.dumps({r_: KK.read_json(kd / "items" / f"carry_{r_}.json")["checks"]["L1"]["met"]
                       for r_ in KK.RES_ORDER}))
        c0 = KK.read_json(kd / "items" / "carry_A24.json")
        ck("  the fake's vectors reproduce their stored contents (L3)", all(c0["vectors"][v]["L3"]["met"]
                                                                            for v in ("dir", "time")))
        ck("  the quotient along each vector equals its value (L4)", all(c0["vectors"][v]["L4"]["met"]
                                                                         for v in ("dir", "time")),
           f"{c0['vectors']['dir']['L4']['rel']:.1e}")
        KK.write_json(KK.cut_file(kd), dict(damp100=[], cut_kinds=[], second_sign_cut=[]))
        for rid in ("I_A24_dir+_s2", "I_A24_dir+_s2_n0", "I_A24_dir-_s2_n0"):
            rr = KK.run_item(rid, kd / "items" / rid, kd)
            ck(f"the run {rid} ends and writes its record", rr.get("final") and not rr.get("code_fault"),
               f"{rr.get('word')} {rr.get('reason') or ''}"[:80])
        states = {c: dict(met=True) for c in ("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-7", "C-8", "C-9", "C-10")}
        KK.write_json(kd / "items" / "controls_state.json", dict(controls=states))
        KK.control_C10(kd, 1, roots=((fake, "m5_70"),))
        orig = KK.control_C10
        KK.control_C10 = lambda kdir, n: orig(kdir, n, roots=((fake, "m5_70"),))
        try:
            fr = KK.final_process(kd)
        finally:
            KK.control_C10 = orig
        ck("the final process reads the runs and gives the words", not fr.get("code_fault") and "words" in fr,
           (fr.get("error") or "")[:100])
        if "words" in fr:
            w = fr["words"]
            ck("  the words read NOT DECIDED where runs are missing (the toy)", w["kicks"]["time"]["energy"]["word"]
               == "NOT DECIDED")
            ck("  C-6 (a) is read on the two code-control runs", "iterates" in fr["controls"]["C-6"],
               json.dumps(KK.jsonable({k_: fr["controls"]["C-6"].get(k_) for k_ in ("met", "iterates",
                                                                                  "first_difference")})))
            ck("  C-10's second listing is identical", fr["controls"]["C-10"]["listing"]["identical"])
    finally:
        KK.M570, KK.M573 = save[0], save[1]
        KK.CAPS.clear()
        KK.CAPS.update(save[2])
    shutil.rmtree(work)


def selftest_fixes(ck):
    """the fixes of the code audit and the plan's section 14, each with an input that must fail"""
    work = KK.KDIR / "cache" / "tmp" / "selftest_fixes"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    save_id = KK.IDENTITY
    try:
        # a faulted item is never resumed
        it = work / "K" / "items" / "I_A24_dir+_s2"
        it.mkdir(parents=True)
        KK.write_json(it / "result.json", dict(item="I_A24_dir+_s2", code_fault=True, final=False))
        try:
            KK.run_item("I_A24_dir+_s2", it, work / "K")
            ck("a faulted item is not resumed", False)
        except SystemExit as e:
            ck("a faulted item is not resumed", "never resumed" in str(e))
        # a read of mixed identities refused by the final process
        kd = work / "K2"
        (kd / "items").mkdir(parents=True)
        KK.IDENTITY = "aaa"
        KK.write_json(kd / "items" / "carry_A24.json", dict(x=1))
        KK.IDENTITY = "bbb"
        KK.write_json(kd / "items" / "carry_B24.json", dict(x=1))
        fr = KK.final_process(kd)
        ck("records of mixed identities are refused by the final process", fr.get("refused") is True)
        KK.IDENTITY = save_id
        # a state of another identity is not resumed
        pg, line, K, X10 = toy_polar(nphi=6, n=12)
        sd = work / "st"
        sd.mkdir()
        KK.save_state(sd / "state_I.npz", pg.pack(line), dict(identity="another", lam=1e-6, damped=0, exact=0,
                                                              history=[], segments=0, resumes=0, log=[]))
        try:
            KK.path_one(pg, pg.pack(line), sd)
            ck("a state of another identity is not resumed", False)
        except RuntimeError:
            ck("a state of another identity is not resumed", True)
        # the tries: a miss with no logged change refused, then allowed after a change, final at the third
        kt = work / "K3"
        kt.mkdir()
        KK.IDENTITY = "id1"
        KK.record_try(kt, "C-8", False)
        KK.IDENTITY = "id2"
        ck("a try after a miss with no logged change is refused", KK.try_state(kt, "C-8")[0] == "refused")
        ch = dict(KK.read_json(kt / "control_changes.json")) if (kt / "control_changes.json").exists() else {}
        ch["C-8"] = [dict(identity="id2", change="a defect of the control's script")]
        KK.write_json(kt / "control_changes.json", ch, stamp=False)
        ck("  allowed with a change logged under the new identity", KK.try_state(kt, "C-8")[0] == "run")
        KK.record_try(kt, "C-8", False)
        KK.IDENTITY = "id3"
        ch["C-8"].append(dict(identity="id3", change="another"))
        KK.write_json(kt / "control_changes.json", ch, stamp=False)
        KK.record_try(kt, "C-8", False)
        KK.IDENTITY = "id4"
        ck("  a miss at the third try is final (no stall)", KK.try_state(kt, "C-8")[0] == "final")
        KK.IDENTITY = save_id
        cut = dict(cut_kinds=[], second_sign_cut=[])
        jobs, nr = pool_jobs(cut, None, guarded=("C-8",))
        ck("a control final at its tries: the pool runs what it does not guard (C-8: C-7's runs)",
           sorted(j[0] for j in jobs) == ["C7F_A24_s2", "C7_A24_s0", "C7_A24_s2"] and len(nr) == len(KK.run_specs()) - 3)
        # a missed carry check starts no run
        good = dict(word=None, missed=[], vectors={v: dict(carried=True, missed=[]) for v in ("dir", "time")})
        bad = dict(word="NOT CARRIED", missed=["L2"], vectors={v: dict(carried=False, missed=["L2"])
                                                               for v in ("dir", "time")})
        badv = dict(word=None, missed=[], vectors=dict(dir=dict(carried=False, missed=["L3"]),
                                                       time=dict(carried=True, missed=[])))
        jobs, nr = pool_jobs(cut, dict(A24=badv, B24=good, A48=bad))
        ids = [j[0] for j in jobs]
        ck("a missed carry check starts no run there", not any("A48" in i_ for i_ in ids)
           and "L2" in nr["I_A48_dir+_s2"] and "I_A24_dir+_s2" not in ids and "I_A24_time+_s2" in ids
           and "L3" in nr["I_A24_dir+_s2"])
        # a changed stored file caught against the first listing (a hidden file too)
        kc = work / "K4"
        (kc / "items").mkdir(parents=True)
        tf = work / "toy_stored"
        tf.mkdir()
        (tf / "a.json").write_text("{}\n")
        (tf / ".hidden").write_text("x\n")
        r1 = KK.control_C10(kc, 1, roots=((tf, "toy"),))
        (tf / ".hidden").write_text("y\n")
        r2 = KK.control_C10(kc, 1, roots=((tf, "toy"),))
        ck("a changed stored file is caught against the first listing (named)", r1["identical"] and not r2["identical"]
           and r2["differences"] == ["toy/.hidden"] and not r2["met"])
        # a non-finite energy is a code fault before the driver sees it
        ev = KK.Evals(pg)
        orig = pg.energy
        pg.energy = lambda X, need_grad=False, **kw: float("nan")
        try:
            ev.ev(pg.pack(line))
            ck("a non-finite energy is raised as a fault", False)
        except FloatingPointError:
            ck("a non-finite energy is raised as a fault", True)
        finally:
            pg.energy = orig
        # H1 (section 14, item 1): a rise below the bound recorded without a flag, above it flagged
        E_line = 6.2e-5
        for size, flag in ((1e-13, False), (1e-11, True)):
            hist = [dict(phase="damped", E=E_line), dict(phase="exact", E=E_line * 0.9)]
            rr = dict(history=hist, log=[dict(kind="evh", E=E_line), dict(kind="evh", E=E_line * 0.9),
                                         dict(kind="evh", E=E_line * 0.9 + size * E_line)])
            tr = KK.energy_trail(rr, E_line, E_line, 3e-15)
            ck(f"a rise of {size:.0e} |E_line| in an exact step: flag {flag}", bool(tr["energy_rose"]) == flag
               and len(tr["rises"]) == 1 and tr["rose_as_first_written"])
        # H3 (section 14, item 3): a full turn reverses the antiperiodic entries; a copy through the second turn
        pgt, linet, Kt, X10t = toy_polar(nphi=24, n=30)
        Xa = linet + 1e-3 * Kt
        Xa[:, :, 0] += 1e-4 * np.cos(2 * pgt.phi)[None, :] * (pgt.r > 0)[:, None] * (pgt.r < pgt.r[-1])[:, None]
        R1 = KK.shift_spectral(pgt, Xa, 2 * np.pi)
        Xn = Xa.copy()
        Xn[..., 6:] *= -1.0
        ck("the shift by one turn reverses the antiperiodic entries", np.max(np.abs(R1 - Xn)) <= 1e-15,
           f"{np.max(np.abs(R1 - Xn)):.1e}")
        Yb = KK.shift_spectral(pgt, Xa, 2 * np.pi + 0.25 * 2 * np.pi / 24)
        d2 = KK.dist_e7(pgt, Xa, Yb, linet)
        d1 = KK.dist_e7(pgt, Xa, Yb, linet, turns=1)
        ck("a copy through the second turn is found by the two-turn scan only", d2["d"] < 1e-12 and d1["d"] > 1e-3
           and abs(d2["alpha_steps"] - (24.25 - 48)) < 1e-8 and abs(d2["d_first_turn"] - d1["d"]) < 1e-15,
           f"two turns {d2['d']:.1e}, one turn {d1['d']:.1e}")
    finally:
        KK.IDENTITY = save_id
        shutil.rmtree(work)
    # H2 (section 14, item 2): C-9 (d) on and off the scan
    rec = control_C9()
    rows = rec["parts"]["d"]["rows"]
    ck("C-9 (d): on the scan alpha and d below 1e-12; off the scan alpha and d at most 1e-8",
       rec["parts"]["d"]["met"] and not rows[1]["on_scan"] and rows[1]["d"] <= 1e-8,
       f"off-scan d {rows[1]['d']:.1e}; as first written met {rec['parts']['d']['met_as_first_written']}")


# ============================================================================= the frozen chain end to end on toys
def go_setup(name, fake_from=None):
    """a go on a fake stored folder of toys, under a real frozen identity: the folder, its test_mode.json, a source
    copy of the scripts, the run folder with its cap and the freeze (memory rule 6e9); fake_from: a go whose fake
    folder is copied (the same stored files, byte for byte)"""
    root = KK.KDIR / "cache" / "tmp" / "selftest_go" / name
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    fake = root / "fake"
    if fake_from is not None:
        shutil.copytree(fake_from["fake"], fake)
        rs = {g: KK.load_npz(fake / "run_h" / "backgrounds" / f"H_{KK.KEY}_g{g}" / "profile_continued.npz")["r"]
              for g in ("A", "B")}
    else:
        rs = _fake_backgrounds(fake)
    l5 = {}
    for res, g in (("A24", "A"), ("B24", "B")):
        X10 = KK.load_npz(fake / "run_h" / "backgrounds" / f"H_{KK.KEY}_g{g}" / "profile_continued.npz")["X"]
        line = KK.line_samples(X10, 24)
        pg = KK.PG(rs[g], 24, CFG, line)
        l5[res] = KK.count_rings(KK.assemble(pg, line, out="blocks"), -1e-5)[0]
    (root / "test_mode.json").write_text(json.dumps(dict(m570=str(fake), l5_expect=l5, l2_bar=1.0,
                                                         caps=dict(damp=3, exact=3), lbfgs_cap=20,
                                                         precond_shift=400.0)))
    src = root / "src"
    src.mkdir()
    for nm in OWN + KK.IMPORTED:
        shutil.copy2(KK.SCRIPTS / nm, src / nm)
    kd = root / "K"
    (kd / "items").mkdir(parents=True)
    (kd / "cap_epoch.txt").write_text(str(time.time() + 7200))
    ident = freeze(kd, src, mem=6.0e9)
    return dict(root=root, fake=fake, src=src, K=kd, identity=ident)


def go_launch(g, switches=None, kill_when=None, timeout=1500):
    """the frozen driver as the launch starts it (-I -B, one thread per process); kill_when(K) -> True kills the
    driver and every process of the run folder (a restart of the machine). Returns the driver's exit code."""
    env = _env(g["K"])
    env["M574_TEST_ROOT"] = str(g["root"])
    for k_ in ("M574_TEST_FAULT", "M574_TEST_MISS", "M574_TEST_PLANT"):
        env.pop(k_, None)
    env.update(switches or {})
    me = g["K"] / "scripts_frozen" / "m5_74_run.py"
    with open(g["K"] / "driver_log.txt", "a") as fh:
        p = subprocess.Popen([sys.executable, "-I", "-B", str(me), "--driver", "--run", str(g["K"])], stdout=fh,
                             stderr=subprocess.STDOUT, env=env, process_group=0)
        t0 = time.time()
        while p.poll() is None and time.time() - t0 < timeout:
            if kill_when is not None and kill_when(g["K"]):
                subprocess.call(["pkill", "-9", "-f", str(g["K"])])
                p.wait()
                return "killed"
            time.sleep(1.0)
        if p.poll() is None:
            subprocess.call(["pkill", "-9", "-f", str(g["K"])])
            p.wait()
            return "timeout"
    return p.returncode


def go_cli(g, *args):
    me = g["K"] / "scripts_frozen" / "m5_74_run.py"
    env = _env(g["K"])
    env["M574_TEST_ROOT"] = str(g["root"])
    return subprocess.run([sys.executable, "-I", "-B", str(me), *args, "--run", str(g["K"])], env=env,
                          capture_output=True, text=True)


def go_refreeze(g, note):
    """a change of the source (a comment line: no arithmetic), then the freeze of a new identity"""
    with open(g["src"] / "m5_74_kick.py", "a") as fh:
        fh.write(f"# {note}\n")
    g["identity"] = freeze(g["K"], g["src"], mem=6.0e9)
    return g["identity"]


def go_numbers(K):
    w = KK.read_json(Path(K) / "items" / "words.json")
    return KK._numbers({k_: w.get(k_) for k_ in ("words", "controls", "prints", "runs")})


def selftest_go(ck, which="abcd"):
    if "a" in which:
        ga = go_setup("a")
        rc = go_launch(ga)
        w = KK.read_json(ga["K"] / "items" / "words.json") if (ga["K"] / "items" / "words.json").exists() else {}
        ck("(a) a clean go on toys under a frozen identity ends ALL_DONE with words", rc == 0 and
           (ga["K"] / "ALL_DONE").exists() and "words" in w and not w.get("refused"),
           f"rc {rc}; record {w.get('record')}; {(w.get('error') or w.get('reason') or '')[:80]}")
        ids = KK.record_identities(ga["K"])
        ck("  every record of the read carries the frozen identity", ids and all(v == ga["identity"]
                                                                                 for v in ids.values()))
    if "b" in which:
        gb = go_setup("b", fake_from=ga if "a" in which else None)

        def kill_when(K):
            res = list((K / "items").glob("I_*/result.json"))
            sts = list((K / "items").glob("I_*/state_I.npz"))
            return (K / "SERIAL_DONE").exists() and len(sts) >= 3 and len(res) >= 2
        rc1 = go_launch(gb, kill_when=kill_when)
        rc2 = go_launch(gb)
        ck("(b) a go killed in the pool and relaunched resumes to ALL_DONE", rc1 == "killed" and rc2 == 0 and
           (gb["K"] / "ALL_DONE").exists(), f"{rc1}, {rc2}")
        if "a" in which and (gb["K"] / "ALL_DONE").exists() and (ga["K"] / "ALL_DONE").exists():
            na, nb = go_numbers(ga["K"]), go_numbers(gb["K"])
            diff = sorted(k_ for k_ in set(na) | set(nb) if na.get(k_, "<absent>") != nb.get(k_, "<absent>"))
            ck("  its words and every number equal the clean go's", not diff and gb["identity"] == ga["identity"],
               f"{len(diff)} differ: {diff[:4]}")
    if "c" in which:
        for plant in (False, True):
            gc = go_setup("c2" if plant else "c1")
            rc1 = go_launch(gc, dict(M574_TEST_FAULT="I_A24_time+_s2"))
            rc2 = go_launch(gc)
            ok1 = rc1 == 1 and (gc["K"] / "CODE_FAULT").exists() and rc2 == 2 and (gc["K"] / "REFUSED").exists()
            ck(f"(c{2 if plant else 1}) a planted code fault: CODE_FAULT, the relaunch refused", ok1, f"{rc1}, {rc2}")
            KK.write_json(gc["K"] / "guards.json", dict(guards=[dict(change="a guard (a comment)",
                                                                     epoch=time.time())]), stamp=False)
            r = go_cli(gc, "--new-read")
            go_refreeze(gc, "a guard")
            rc3 = go_launch(gc, dict(M574_TEST_PLANT="C-2") if plant else None)
            w = KK.read_json(gc["K"] / "items" / "words.json") if (gc["K"] / "items" / "words.json").exists() else {}
            cmpf = gc["K"] / "items" / "read_comparison.json"
            cm = KK.read_json(cmpf) if cmpf.exists() else {}
            want = "read_1" if plant else "this read"
            ck(f"  a new read from the start, the comparison written, the record {want}", r.returncode == 0 and
               rc3 == 0 and (gc["K"] / "read_1" / "items").exists() and cm and (w.get("record") or {}).get("read")
               == want and (("second_read_not_the_record" in w) == plant),
               f"rc {rc3}; differences {cm.get('differences')}; record {w.get('record')}")
    if "d" in which:
        gd = go_setup("d")
        rc1 = go_launch(gd, dict(M574_TEST_MISS="C-2"))
        r0 = go_cli(gd, "--new-read")
        r1 = go_cli(gd, "--log-change", "C-2", "a defect of the control's script (test)")
        r2 = go_cli(gd, "--new-read")
        go_refreeze(gd, "the fix of C-2")
        rc2 = go_launch(gd)
        tr = KK.check_tries(gd["K"]).get("C-2", [])
        ck("(d) a control missed, fixed with a logged change, met under the new identity; one miss counted",
           rc1 == 4 and r0.returncode != 0 and r1.returncode == 0 and r2.returncode == 0 and rc2 == 0
           and [t["met"] for t in tr] == [False, True] and KK.misses(gd["K"], "C-2") == 1
           and tr[1]["change"] is not None, f"{rc1}, {rc2}; tries {[(t['met'], t['identity'][:8]) for t in tr]}")


def selftest_go_part(part):
    def f(ck):
        selftest_go(ck, part)
    return f


PARTS = dict(core=selftest_core, paths=selftest_paths, readers=selftest_readers, words=selftest_words,
             launcher=selftest_launcher, controls=selftest_controls, e2e=selftest_e2e, fixes=selftest_fixes)
GO_PARTS = dict(go_ab=selftest_go_part("ab"), go_c=selftest_go_part("c"), go_d=selftest_go_part("d"))


def selftest(part="all"):
    """the selftest, by parts (each a short process); 'all' runs every part in its own process"""
    if part == "all":
        bad = []
        for p_ in PARTS:
            rc = subprocess.call([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--selftest", p_],
                                 env=_env(KK.KDIR))
            if rc != 0:
                bad.append(p_)
        print("SELFTEST", "GREEN" if not bad else "RED: " + ", ".join(bad), flush=True)
        return 1 if bad else 0
    ck = Check()
    print(f"selftest {part}", flush=True)
    t0 = time.time()
    (PARTS.get(part) or GO_PARTS[part])(ck)
    print(f"selftest {part}: {'GREEN' if ck.all_ok() else 'RED'} ({sum(r_[1] for r_ in ck.rows)}/{len(ck.rows)}) "
          f"{time.time() - t0:.0f} s", flush=True)
    return 0 if ck.all_ok() else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", nargs="?", const="all")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--mem-rule", type=float, default=None, help="the memory rule's number of values (the freeze)")
    ap.add_argument("--new-read", action="store_true")
    ap.add_argument("--log-change", nargs=2, metavar=("CONTROL", "TEXT"))
    ap.add_argument("--driver", action="store_true")
    ap.add_argument("--accept-misses", action="store_true")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--item")
    ap.add_argument("--run")
    ap.add_argument("--out")
    a = ap.parse_args()
    kdir = Path(a.run) if a.run else KDIR
    if a.selftest:
        sys.exit(selftest(a.selftest))
    if a.timing:
        out = Path(a.out) if a.out else kdir / "timing"
        tm = timing_unit()
        KK.write_json(out / "timing.json", tm)
        cut = cut_order(tm, a.mem_rule or KK.MEM_RULE)
        KK.write_json(out / "projection.json", cut)
        print(json.dumps(KK.jsonable(dict(before=cut["before"], after=cut["after"], steps=cut["steps"])), indent=1))
        return
    if a.freeze:
        print(freeze(kdir, mem=a.mem_rule))
        return
    if a.new_read:
        print(new_read(kdir))
        return
    if a.log_change:
        print(json.dumps(KK.jsonable(log_change(kdir, *a.log_change))))
        return
    if a.driver:
        sys.exit(driver(kdir, accept_misses=a.accept_misses))
    if a.serial:
        r = serial(kdir)
        sys.exit(1 if r.get("code_fault") else 0)
    if a.final:
        r = KK.final_process(kdir)
        sys.exit(1 if (r.get("code_fault") or r.get("refused")) else 0)
    if a.item:
        r = KK.run_item(a.item, kdir / "items" / a.item, kdir)
        sys.exit(1 if r.get("code_fault") else 0)
    ap.print_help()


if __name__ == "__main__":
    main()
