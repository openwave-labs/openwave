"""M5.77, part 3: the three short reads (m5_77_task_details.md, TASK PLANNING section 12): the separable ansatz at
zero coupling (G11), the quadratic term on the minor block (G12), and the sign of the kinetic operator of record on
the two stored vectors of one background (G13), (G14).

EQUATIONS FIRST
---------------
(G11) mu_nu = -(2 nu - 1)^2 / (8 nu^2) = -(1/2) (l / nu)^2, l = nu - 1/2; the second variation of (E1) at zero coupling
     (K_lambda = 0: kappa ||[A, B / rho]||^2 and the pin) along Re(f(rho) Z e^{i nu phi}) on the four antiperiodic
     entries, written pi int ( Z'^H A Z' + 2 Re(Z^H Gamma Z') + Z^H B Z ) rho d rho with Z(rho) in C^4 (the read's
     convention: complex amplitudes, the factor pi). Derived in symbols (sympy) at a sector point (s, u, s', u', rho):
     the commutator's second derivative 2 kappa (||[dA, B0] + [A0, dB]||^2 + 2 <[A0, B0], [dA, dB]>) with A0 = s' E_s
     + u' E_u, B0 = (u / rho) E_v; the pin's 4 H sum_i (mu_i - d_i) sum_{j != i} dM_ij^2 / (mu_i - mu_j) (the first
     derivatives vanish on the antiperiodic entries at a sector point; mu_i the diagonal of the background, d_i by
     their order); the inputs b = (i nu + Kc) Z / rho. For a constant unit vector c (in the entries' Frobenius
     weights), Z = f c: alpha = pi c^H A c, gamma = 2 pi Re(c^H Gamma c), beta = pi c^H B c, g = pi (the weight of
     G); the residual beta / g - mu_nu. The family's two entry structures: c on the pair-to-time entries (a01, a02) and
     on the pair-to-director entries (a13, a23), each (1, i) / 2 (the lab number nu - 1/2), the other polarization
     (1, -i) printed beside. The closure of the family (Z free along rho): linear elements, six Gauss points, the
     node blocks reduced by the read's axis and wall rule, the values by the read's count and bisection.
     (ii) the gap mu_stored - mu_nu of the lowest stored value at nu = 3/2 ... 23/2, keys delta = 0.03, 0.01, 0.003,
     grids A, B, C, B', C'; extrapolated in the grid from A, B, C with the order p = log2((g_A - g_B) / (g_B - g_C)),
     g_inf = g_C - (g_B - g_C) / (2^p - 1), the step |g_inf - g_C|; in the split by a power fitted over the three keys.
(G12) Q_mb: (G6) with Pi A Pi, Pi B Pi, Pi = diag(0, 1, 1, 0); K_mb,* = sqrt(3 a b) / Q_mb[X_line] on H0-1's stored line
     on grid A; the line solved again with K_mb Q_mb (section 9's sector solve) at 0.1, 0.3, 1 of it on grids A and B;
     its blocks at nu = 3/2 ... 23/2 with the term's block; the lowest two values bisected; the count below -1e-5.
(G13) T[V] = kappa sum_{i = rho, phi} int <[V, A_i]_eta, [V, A_i]_eta>_eta dA, [X, Y]_eta = X eta Y - Y eta X,
     <F, G>_eta = tr(eta F eta G^T), eta = diag(-1, 1, 1, 1); T_F the same with eta replaced by the identity. The
     field read as the record's covariant tensor with its time-time entry negated (the velocity alike); the gradients
     A_rho = d_rho M, A_phi = rho^-1 d_phi M; the lab frame M = U(phi/2) Mt U(phi/2)^T leaves T unchanged (U acts on
     the pair plane and commutes with eta), so T is evaluated in the co-rotating frame on 3N angles with (E1)'s
     measure. POSITIVE when T > 1e-8 T_F, NEGATIVE when T < -1e-8 T_F, NULL between.
(G14) under the premises (gradients in the pair block, each velocity pure in its kind): T[V_time] < 0,
     T[V_dir] > 0, T[V_time + V_dir] = T[V_time] + T[V_dir].
The registry's kinetic operator: k_apply(M)[X] = 2 sum_i (eta X W_i + W_i X eta - 2 Y_i X Y_i), W_i = eta A_i eta
     A_i eta, Y_i = eta A_i eta; per gradient <F, F>_eta = (1/2) tr(V k_apply[V]) (C-28 (b)).

EQUATION-TO-CODE MAP
--------------------
    (G11) in symbols: the 12 x 12 Hessian of the zero-coupling density on the antiperiodic inputs  density_hessian
    A, Gamma, B at a point; alpha, gamma, beta, the residual                  coefficient_mats, separable
    the closure of the family on a radial grid, its values                    closure_blocks, closure_values
    (ii) the stored gaps, their extrapolations                                stored_gaps, grid_extrapolate, split_fit
    the place where the residual fails, the limit it names, the words          residual_place,
                                                                               limit_of_places, words_separable
    (G12) the coefficient, the solves, the blocks, the words                  minor_block_read, words_minor
    (G13), (G14), the premises, the words; k_apply                            kinetic_T, kinetic_read, k_apply,
                                                                               words_kinetic

MODES
-----
    Imported by m5_77_run.py (one process per item: m5_77_run.py --item P3_separable|P3_minor|P3_kinetic --run DIR);
    it runs only from a frozen copy under the run folder.
"""

import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if HERE.name != "scripts_frozen":
    raise SystemExit("m5_77_reads.py runs only from a frozen copy under the run folder (m5_77_run.py --freeze)")
sys.path.insert(0, str(HERE))

import m5_77_plain as PL  # noqa: E402

EN, KK, HX, LT = PL.EN, PL.KK, PL.HX, PL.LT
KK.own_dirs()

import numpy as np  # noqa: E402

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
NUS = tuple(0.5 + k for k in range(1, 12))          # 3/2 ... 23/2
ZERO_KEYS = (("EC-d0.03", 0.03), ("EC-d0.01", 0.01), ("EC-d0.003", 0.003))
GRIDS5 = ("A", "B", "C", "Bp", "Cp")
LADDER_MB = (0.1, 0.3, 1.0)


def mu_desc(nu):
    return -((2.0 * nu - 1.0) ** 2) / (8.0 * nu ** 2)


# ============================================================================= (G11) in symbols
_HESS = None


def density_hessian():
    """the 12 x 12 Hessian (in symbols, then lambdified) of the zero-coupling density at a sector point on the inputs
    (x_e, a_e, b_e), e over the four antiperiodic entries (a13, a23, a01, a02): returns f(s, u, sp, up, rho, delta,
    kappa, H, g) -> (12, 12)"""
    global _HESS
    if _HESS is not None:
        return _HESS
    import sympy as sp
    s, u, spp, upp, rho, delta, kappa, H, g = sp.symbols("s u sp up rho delta kappa H g", real=True)
    E = [sp.Matrix(KK.EMAT[e]) for e in range(10)]
    ANTI = (6, 7, 8, 9)
    xi = sp.symbols("x0:4", real=True)
    al = sp.symbols("a0:4", real=True)
    be = sp.symbols("b0:4", real=True)
    dX = sum((xi[i] * E[e] for i, e in enumerate(ANTI)), sp.zeros(4, 4))
    dA = sum((al[i] * E[e] for i, e in enumerate(ANTI)), sp.zeros(4, 4))
    dB = sum((be[i] * E[e] for i, e in enumerate(ANTI)), sp.zeros(4, 4))
    A0 = spp * E[0] + upp * E[1]
    B0 = (u / rho) * E[2]

    def com(P, Q):
        return P * Q - Q * P

    def fro(P, Q):
        return (P.T * Q).trace()
    C0 = com(A0, B0)
    C1 = com(dA, B0) + com(A0, dB)
    C2 = com(dA, dB)
    q_comm = 2 * kappa * (fro(C1, C1) + 2 * fro(C0, C2))
    mu = [g, s + u, s - u, sp.Integer(1)]          # the background's diagonal (indices 0 time, 1, 2 pair, 3 director)
    dd = [g, delta, sp.Integer(0), sp.Integer(1)]   # d of the ordered eigenvalues (s - u <= s + u < 1 < g)
    q_pin = 0
    for i in range(4):
        for j in range(4):
            if i != j:
                q_pin += 4 * H * (mu[i] - dd[i]) * dX[i, j] ** 2 / (mu[i] - mu[j])
    q = sp.expand(q_comm + q_pin)
    vars_ = list(xi) + list(al) + list(be)
    Hm = sp.hessian(q, vars_) / 2
    _HESS = sp.lambdify((s, u, spp, upp, rho, delta, kappa, H, g), Hm, "numpy")
    return _HESS


def coefficient_mats(s, u, sp_, up_, rho, nu, cfg):
    """A, Gamma, B (4 x 4 complex) of (G11) at a point: q(Z, Z') = Z'^H A Z' + 2 Re(Z^H Gamma Z') + Z^H B Z; the
    density Hessian h on (x, a, b) mapped by x = Z, a = Z', b = (i nu + Kc) Z / rho (Kc on the antiperiodic entries)"""
    h = np.array(density_hessian()(s, u, sp_, up_, rho, float(cfg["delta"]), float(cfg["kappa"]), float(cfg["H"]),
                                   float(cfg["t0"])), float)
    Kc = HX.kc_matrix()[6:, 6:]
    Tb = (1j * nu * np.eye(4) + Kc) / rho
    hxx, haa, hbb = h[0:4, 0:4], h[4:8, 4:8], h[8:12, 8:12]
    hab = h[4:8, 8:12]
    A = haa.astype(complex)
    Gam = Tb.conj().T @ hab.T                    # Z^H Tb^H h_ba Z'
    B = Tb.conj().T @ hbb @ Tb + hxx
    return A, Gam, B


def structures():
    """the family's constant unit vectors (Frobenius weight 2 per antiperiodic entry): pair-to-time and
    pair-to-director, each (1, i) / 2 and the other polarization (1, -i) / 2"""
    out = {}
    for kind, cols in (("time", (2, 3)), ("dir", (0, 1))):
        for pol, sgn in (("l = nu - 1/2", 1.0), ("other", -1.0)):
            c = np.zeros(4, complex)
            c[cols[0]], c[cols[1]] = 0.5, 0.5j * sgn
            out[(kind, pol)] = c
    return out


def separable(r, X10, nu, cfg, c):
    """alpha, gamma, beta, the residual beta / g - mu_nu at the Gauss points of a radial grid on the background X10
    (s, u interpolated linearly, s', u' the element's difference): arrays over the points"""
    r = np.asarray(r, float)
    L = np.diff(r)
    s, u = X10[:, 0], X10[:, 1]
    out = dict(rho=[], alpha=[], gamma=[], gamma_imag=[], beta=[])
    for k in range(len(r) - 1):
        sp_, up_ = (s[k + 1] - s[k]) / L[k], (u[k + 1] - u[k]) / L[k]
        for t in KK.GX6:
            rho = r[k] + t * L[k]
            sv, uv = (1 - t) * s[k] + t * s[k + 1], (1 - t) * u[k] + t * u[k + 1]
            A, Gm, B = coefficient_mats(sv, uv, sp_, up_, rho, nu, cfg)
            out["rho"].append(rho)
            out["alpha"].append(np.pi * float(np.real(c.conj() @ A @ c)))
            gc = c.conj() @ Gm @ c
            out["gamma"].append(2.0 * np.pi * float(np.real(gc)))
            out["gamma_imag"].append(2.0 * np.pi * float(np.imag(gc)))
            out["beta"].append(np.pi * float(np.real(c.conj() @ B @ c)))
    out = {k_: np.array(v_) for k_, v_ in out.items()}
    out["residual"] = out["beta"] / np.pi - mu_desc(nu)
    return out


def closure_blocks(r, X10, nu, cfg, drop_corot=False):
    """the closure of the family on a radial grid: node blocks (D, C) of pi int (Z'^H A Z' + 2 Re(Z^H Gamma Z') +
    Z^H B Z) rho d rho with linear elements and six Gauss points, then the read's axis and wall reduction.
    drop_corot: C-26's failing input (Kc dropped from b)"""
    r = np.asarray(r, float)
    L = np.diff(r)
    s, u = X10[:, 0], X10[:, 1]
    N = len(r)
    D = np.zeros((N, 4, 4), complex)
    C = np.zeros((N - 1, 4, 4), complex)
    Kc0 = HX.kc_matrix()
    for k in range(N - 1):
        sp_, up_ = (s[k + 1] - s[k]) / L[k], (u[k + 1] - u[k]) / L[k]
        for t, wt in zip(KK.GX6, KK.GW6):
            rho = r[k] + t * L[k]
            w = np.pi * wt * L[k] * rho
            sv, uv = (1 - t) * s[k] + t * s[k + 1], (1 - t) * u[k] + t * u[k + 1]
            h = np.array(density_hessian()(sv, uv, sp_, up_, rho, float(cfg["delta"]), float(cfg["kappa"]),
                                           float(cfg["H"]), float(cfg["t0"])), float)
            Kc = np.zeros((4, 4)) if drop_corot else Kc0[6:, 6:]
            Tb = (1j * nu * np.eye(4) + Kc) / rho
            # the inputs as maps of the two nodes' amplitudes (8): x = (1 - t) Z_k + t Z_k+1, a = (Z_k+1 - Z_k) / L
            Px = np.hstack([(1 - t) * np.eye(4), t * np.eye(4)])
            Pa = np.hstack([-np.eye(4) / L[k], np.eye(4) / L[k]])
            T = np.vstack([Px, Pa, Tb @ Px]).astype(complex)
            M = w * (T.conj().T @ h @ T)
            D[k] += M[:4, :4]
            D[k + 1] += M[4:, 4:]
            C[k] += M[:4, 4:]
    return HX._reduce(D, C, r, KK.ANTI, nu, True, HX.kc_matrix())


def lowest_values(bm, n=2, lo=-1e3, hi=-1e-6):
    """the lowest n values of a reduced block by the read's count and bisection (complex count); a singular pivot at
    either end, a value below the lower end, or a value not settled is a failure (each value then None or named)"""
    c_lo, s_lo, ok = HX._count(bm["D"], bm["C"], bm["G"], float(lo), 1)
    c_hi, s_hi, ok2 = HX._count(bm["D"], bm["C"], bm["G"], float(hi), 1)
    if not (ok and ok2):
        raise FloatingPointError("a count met a value that is not finite")
    out = []
    failed = []
    if s_lo or s_hi:
        failed.append("a singular pivot at a bracket's end")
    if c_lo != 0:
        failed.append(f"values below {lo}")
    for kk in range(1, min(n, c_hi) + 1):
        v, used, note = (None, 0, "not read: a failed count") if failed else HX.bisect_value(bm, kk, lo, hi, c_lo, c_hi)
        out.append(dict(k=kk, value=v, note=note))
        if v is None and not failed:
            failed.append(f"the value k = {kk} not settled ({note})")
    return out, int(c_hi), failed


def count_below(bm, sigma):
    """the complex count below sigma and its singular flag"""
    c, s, ok = HX._count(bm["D"], bm["C"], bm["G"], float(sigma), 1)
    if not ok:
        raise FloatingPointError("a count met a value that is not finite")
    return int(c), bool(s)


def closure_values(r, X10, cfg, nus=(1.5, 3.5, 11.5), drop_corot=False):
    out = {}
    for nu in nus:
        vals, c, failed = lowest_values(closure_blocks(r, X10, nu, cfg, drop_corot), 1)
        out[str(nu)] = None if (failed or not vals) else vals[0]["value"]
    return out


# ============================================================================= (ii) the stored gaps
def stored_lowest(key, grid, nu):
    d = KK.M570 / "run_h" / "backgrounds" / f"H_{key}_g{grid}"
    e = KK.read_json(d / "end.json")
    b = e["blocks"].get(f"h{int(round(2 * nu))}") or {}
    below = (b.get("values") or {}).get("below") or []
    vals = [v["value"] for v in below if v.get("value") is not None]
    return (min(vals) if vals else None), sorted(vals)


def grid_extrapolate(gA, gB, gC):
    """the gap extrapolated in the grid from A, B, C (each twice the radial density of the one before)"""
    if any(v is None for v in (gA, gB, gC)) or (gB - gC) == 0 or (gA - gB) / (gB - gC) <= 0:
        return dict(g_inf=None, p=None, step=None, ratio=None)
    ratio = (gA - gB) / (gB - gC)
    p = float(np.log2(ratio))
    g_inf = gC - (gB - gC) / (2.0 ** p - 1.0)
    return dict(g_inf=float(g_inf), p=p, step=float(abs(g_inf - gC)), ratio=float(ratio))


def split_fit(deltas, gaps):
    """a power fitted over the keys: g = c delta^q on the signed gaps (no fit where the gaps change sign or one is
    missing or zero); extrapolated to the split zero (0 when q > 0); the step the smallest key's gap"""
    m = [(d, g) for d, g in zip(deltas, gaps)]
    if len(m) < 2 or any(g is None or g == 0 for _, g in m):
        return dict(q=None, c=None, at_zero=None, step=None, note="a gap missing or zero")
    sg = {np.sign(g) for _, g in m}
    if len(sg) != 1:
        return dict(q=None, c=None, at_zero=None, step=None, note="the gaps change sign over the splits")
    s = float(sg.pop())
    x = np.log([d for d, _ in m])
    y = np.log([s * g for _, g in m])
    q, lc = np.polyfit(x, y, 1)
    return dict(q=float(q), c=float(s * np.exp(lc)), sign=s, at_zero=(0.0 if q > 0 else None),
                step=float(abs(m[int(np.argmin([d for d, _ in m]))][1])))


def stored_gaps(nus=NUS):
    rows = {}
    for key, dl in ZERO_KEYS:
        for nu in nus:
            gaps = {}
            for g in GRIDS5:
                v, allv = stored_lowest(key, g, nu)
                gaps[g] = None if v is None else float(v - mu_desc(nu))
            ex = grid_extrapolate(gaps["A"], gaps["B"], gaps["C"])
            cut = {g: (None if gaps[g] is None or gaps[{"Bp": "B", "Cp": "C"}[g]] is None
                       else gaps[g] - gaps[{"Bp": "B", "Cp": "C"}[g]]) for g in ("Bp", "Cp")}
            rows[f"{key}|{nu}"] = dict(key=key, delta=dl, nu=nu, gaps=gaps, grid=ex, inner_cut_move=cut)
    split = {}
    for nu in nus:
        split[str(nu)] = split_fit([dl for _, dl in ZERO_KEYS], [rows[f"{k}|{nu}"]["grid"]["g_inf"]
                                                                  for k, _ in ZERO_KEYS])
    return dict(rows=rows, split=split)


RESIDUAL_BAR = 1e-8      # "vanishes": at most 1e-8 in absolute value (the plan gives no bar; this value is the code's)
PLACE_LIMIT = {"nowhere": "none", "the core": "the split to zero", "the wall": "the wall to infinity"}


def residual_place(res, rho, rho09, R_w, bar=RESIDUAL_BAR):
    """section 12 (i): where the description fails (|residual| above the bar): 'the core' (rho <= rho_0.9), 'the wall'
    (rho >= 0.9 R_w), 'nowhere', or 'elsewhere' (between them, or in more than one region); with the largest value
    in each region"""
    res, rho = np.asarray(res), np.asarray(rho)
    reg = dict(core=rho <= rho09, wall=rho >= 0.9 * R_w)
    reg["between"] = ~(reg["core"] | reg["wall"])
    mx = {k_: (float(np.max(np.abs(res[m_]))) if np.any(m_) else 0.0) for k_, m_ in reg.items()}
    fails = [k_ for k_ in ("core", "between", "wall") if mx[k_] > bar]
    if not fails:
        place = "nowhere"
    elif fails == ["core"]:
        place = "the core"
    elif fails == ["wall"]:
        place = "the wall"
    else:
        place = "elsewhere"
    return dict(place=place, largest=mx, bar=bar)


def limit_of_places(places):
    """the limit the residual names over the splits read: the place's limit when every split names the same place,
    'none' otherwise"""
    ps = set(places)
    if len(ps) == 1:
        return PLACE_LIMIT.get(ps.pop(), "none")
    return "none"


def words_separable(identity, places, grid_rows, split_rows, residual_max=None, author_limit="the grid alone"):
    """section 12's word for the first read, at the author's limit (2026-12-20: the grid alone at fixed split and
    wall): AN IDENTITY when the reduction is the identity; EXACT IN THE LIMIT only when both parts hold, the residual of
    (i) vanishing in that limit (a quantity of the continuum, it vanishes in the grid's limit only where it vanishes:
    the place 'nowhere') and the gap of (ii) extrapolated in the grid within the extrapolation's own step at every
    number and key; NOT EXACT otherwise. The split to zero, the wall to infinity and the limit the residual names (the
    default of section 16) are prints, not words. The residual's largest values and the gaps are printed beside."""
    named = limit_of_places(places)

    def at(limit):
        if identity:
            return dict(word="AN IDENTITY", limit=None)
        if limit == "the grid alone":
            res_ok = all(p_ == "nowhere" for p_ in places)
            gap_ok = bool(grid_rows) and all(
                r_["grid"]["g_inf"] is not None and r_["grid"]["step"] is not None
                and abs(r_["grid"]["g_inf"]) <= r_["grid"]["step"] for r_ in grid_rows.values())
        elif limit == "the split to zero":
            res_ok = named == "the split to zero"
            gap_ok = bool(split_rows) and all(s_.get("at_zero") is not None for s_ in split_rows.values())
        elif limit == "the wall to infinity":
            return dict(word="not readable", limit=limit, why="no zero-coupling line at another wall in the record")
        else:
            res_ok, gap_ok = False, False
        if res_ok and gap_ok:
            return dict(word="EXACT IN THE LIMIT", limit=limit)
        return dict(word="NOT EXACT", limit=limit, residual_vanishes=bool(res_ok), gap_within_step=bool(gap_ok))
    rec = at(author_limit)
    gaps = {k_: (r_["grid"]["g_inf"], r_["grid"]["step"]) for k_, r_ in (grid_rows or {}).items()}
    return dict(word=rec["word"], limit=author_limit, reading=rec, residual_largest=residual_max, places=list(places),
                gaps_in_the_grid=gaps,
                prints=dict(split_to_zero=at("the split to zero"), wall_to_infinity=at("the wall to infinity"),
                            residual_names=dict(at(named), limit_named=named,
                                                note="the default of section 16, printed: not the word of record")))


# ============================================================================= (G12)
def zero_line(grid, key="EC-d0.03"):
    d = KK.M570 / "run_h" / "backgrounds" / f"H_{key}_g{grid}"
    end = KK.read_json(d / "end.json")
    prof = d / "profile_continued.npz"
    sha = KK.sha_file(prof)
    due = (end.get("continuation") or {}).get("profile_sha256")
    if sha != due:
        return None
    z = KK.load_npz(prof)
    return dict(r=np.asarray(z["r"], float), X10=np.asarray(z["X"], float), end=end, sha=sha)


def mb_coefficient(r, X10, cfg):
    hsE = HX.local_hessians(X10, r, cfg, sel=HX.SEL_NONE, order=1)
    E, parts = HX.energy_G(r, hsE["e"])
    a, b = float(parts[0]), float(parts[2])
    Qmb = PL.q1(r, X10, PL.GM_PI)
    return dict(PL.coefficients(a, b, Qmb, LADDER_MB), Q_full=PL.q1(r, X10, PL.GM), E=E)


def minor_block_read(grids=("A", "B"), key="EC-d0.03", nus=NUS, check=KK.stop_reason, lines=None, cfg=None):
    """(G12): the coefficient on grid A's line, the solves on each grid (a continuation in the coefficient), the
    blocks with the term's block, the words; lines and cfg: a toy in place of the stored lines (the selftest)"""
    cfg = HX.key_cfg(key) if cfg is None else cfg
    out = dict(key=key, grids={})

    def line_of(g):
        if lines is not None:
            return dict(r=lines[g][0], X10=lines[g][1])
        return zero_line(g, key)
    LA = line_of(grids[0])
    if LA is None:
        return dict(word=None, reason="the stored zero-coupling line's hash differs")
    co = mb_coefficient(LA["r"], LA["X10"], cfg)
    out["coefficient"] = co
    for g in grids:
        Lg = line_of(g)
        if Lg is None:
            out["grids"][g] = dict(reason="hash")
            continue
        X = Lg["X10"]
        rows = {}
        for f, K in zip(co["ladder"], co["K"]):
            sol = PL.solve_line(Lg["r"], X, cfg, K, gm=PL.GM_PI, check=check)
            row = dict(K=K, fraction=f, solve={k_: v_ for k_, v_ in sol.items() if k_ != "X10"})
            if sol["word"] != "SOLVED":
                rows[str(f)] = row
                break
            X = sol["X10"]
            hs = HX.local_hessians(X, Lg["r"], cfg)
            blk = {}
            for nu in nus:
                bm = HX.block_matrices_extra(hs, Lg["r"], KK.ANTI, nu, True,
                                             PL.node_blocks(Lg["r"], KK.ANTI, nu, True, K, PL.GM_PI))
                vals, cb6, failed = lowest_values(bm, 2)
                cb, sing5 = count_below(bm, -1e-5)
                if sing5:
                    failed.append("a singular pivot in the count at -1e-5")
                blk[str(nu)] = dict(values=[v["value"] for v in vals], count_below=cb, count_below_1e6=cb6,
                                    mu_desc=mu_desc(nu), failed=failed,
                                    ratios=[(None if v["value"] is None else v["value"] / mu_desc(nu)) for v in vals])
            row["blocks"] = blk
            rows[str(f)] = row
        out["grids"][g] = rows
    out["words"] = words_minor(out, grids)
    return out


def words_minor(out, grids=("A", "B")):
    """KEEPS THE TREND: at every coefficient, number and grid |mu / mu_nu - 1| <= 1e-2 (the lowest two values);
    REMOVES THE TREND: at K_mb,* no value below -1e-5 at any half-integer number on both grids; CHANGES THE TREND
    otherwise, the values printed"""
    ladder = [str(f) for f in LADDER_MB]
    allrows = [(g, f) for g in grids for f in ladder]
    have = all((out["grids"].get(g) or {}).get(f, {}).get("blocks") for g, f in allrows)
    if not have:
        return dict(word="NOT DECIDED", note="a solve or a block missing")
    bad = [f"{g} {f} nu {nu}: " + "; ".join(b["failed"]) for g, f in allrows
           for nu, b in out["grids"][g][f]["blocks"].items() if b.get("failed")]
    if bad:
        return dict(word="NOT DECIDED", note="a count or a bisection failed: " + " | ".join(bad[:6]))
    keeps = all(all(rv is not None and abs(rv - 1.0) <= 1e-2 for rv in b["ratios"]) and len(b["ratios"]) == 2
                for g, f in allrows for b in out["grids"][g][f]["blocks"].values())
    if keeps:
        return dict(word="KEEPS THE TREND")
    removes = all(b["count_below"] == 0 for g in grids for b in out["grids"][g]["1.0"]["blocks"].values())
    if removes:
        return dict(word="REMOVES THE TREND")
    return dict(word="CHANGES THE TREND")


# ============================================================================= (G13), (G14)
def eta_bracket(X, Y, eta=ETA):
    return X @ eta @ Y - Y @ eta @ X


def eta_inner(F, G, eta=ETA):
    return np.einsum("...ij,...ij->...", eta @ F @ eta, G)


def k_apply(V, grads, eta=ETA):
    """the registry's closed form: 2 sum_i (eta V W_i + W_i V eta - 2 Y_i V Y_i), W_i = eta A_i eta A_i eta,
    Y_i = eta A_i eta"""
    out = np.zeros_like(V)
    for A in grads:
        W = eta @ A @ eta @ A @ eta
        Y = eta @ A @ eta
        out = out + 2.0 * (eta @ V @ W + W @ V @ eta - 2.0 * Y @ V @ Y)
    return out


def point_T(V, grads, eta=ETA, frob=False):
    """sum_i <[V, A_i]_eta, [V, A_i]_eta>_eta at a point (frob: the Frobenius contraction, C-28's failing input)"""
    tot = 0.0
    for A in grads:
        F = eta_bracket(V, A, eta)
        tot = tot + (np.einsum("...ij,...ij->...", F, F) if frob else eta_inner(F, F, eta))
    return tot


def covariant(M4):
    """the record's covariant tensor: the time-time entry negated, every other entry as stored"""
    M = np.array(M4, float, copy=True)
    M[..., 0, 0] *= -1.0
    return M


def kinetic_T(pg, X, V, kappa=1.0, mult=3, eta=ETA, frob=False, entries=None):
    """T[V] of (G13) on mult N angles with (E1)'s measure: the gradients A_rho (the element's difference) and
    A_phi = (D_phi Mt) / rho at the Gauss points, the velocity interpolated linearly; entries: V restricted to these
    entries (the parts by entry)"""
    S = EN.Sampled(pg, np.zeros((pg.Nr, 10)), mult)
    Y = S.to_n(np.asarray(X, float))
    Vn = S.to_n(np.asarray(V, float))
    if entries is not None:
        mask = np.zeros(10)
        mask[list(entries)] = 1.0
        Vn = Vn * mask
    pgE = S.pgE
    Zf = pgE.dphi(Y) + np.einsum("ef,kjf->kje", pgE.Kc, Y)
    n = S.n
    E = KK.EMAT
    tot = 0.0
    totF = 0.0
    out_w = 0.0
    all_w = 0.0
    L = np.diff(pg.r)
    for k in range(pg.Nr - 1):
        a = (Y[k + 1] - Y[k]) / L[k]
        Ar = covariant(np.einsum("je,eab->jab", a, E))
        for t, wt in zip(KK.GX6, KK.GW6):
            rho = pg.r[k] + t * L[k]
            w = wt * L[k] * rho * (2.0 * np.pi / n)
            b = ((1.0 - t) * Zf[k] + t * Zf[k + 1]) / rho
            Ap = covariant(np.einsum("je,eab->jab", b, E))
            Vm = covariant(np.einsum("je,eab->jab", (1.0 - t) * Vn[k] + t * Vn[k + 1], E))
            tot += w * float(np.sum(point_T(Vm, (Ar, Ap), eta, frob)))
            totF += w * float(np.sum(point_T(Vm, (Ar, Ap), np.eye(4), True)))
            for Ai in (Ar, Ap):
                blk = Ai.copy()
                blk[..., 1:3, 1:3] = 0.0
                out_w += w * float(np.sum(blk * blk))
                all_w += w * float(np.sum(Ai * Ai))
    return dict(T=kappa * tot, T_F=kappa * totF, grad_outside_pair=(out_w / all_w if all_w > 0 else 0.0))


def words_kinetic(T, T_F, premises_hold, premise_names):
    if T > 1e-8 * T_F:
        w = "POSITIVE"
    elif T < -1e-8 * T_F:
        w = "NEGATIVE"
    else:
        w = "NULL"
    if premises_hold:
        return dict(word=w, note="fixed by the block structure")
    return dict(word=w, note="read as computed; a premise not met: " + ", ".join(premise_names))


def kinetic_read(pg, X_line, vectors, other_weights, kappa=1.0):
    """the third read: T and T_F on each stored vector (lab frame by (E2), read in the co-rotating frame), the parts
    by entry, the overlap with eta, the premises (i) and (ii), the words"""
    out = {}
    for which, V in vectors.items():
        t = kinetic_T(pg, X_line, V, kappa)
        parts = {str(e): kinetic_T(pg, X_line, V, kappa, entries=(e,))["T"] for e in KK.ANTI}
        prem_i = t["grad_outside_pair"] <= 1e-12
        prem_ii = other_weights[which] <= 1e-6
        names = ([] if prem_i else ["(i) the gradients in the pair block"]) + \
            ([] if prem_ii else ["(ii) the velocity pure in its kind"])
        Vc = covariant(np.einsum("kje,eab->kjab", V, KK.EMAT))
        eta_overlap = float(np.sum(Vc * ETA[None, None]) / max(np.sqrt(np.sum(Vc ** 2) * np.sum(ETA ** 2)) *
                                                               np.sqrt(Vc.shape[0] * Vc.shape[1]), 1e-300))
        out[which] = dict(T=t["T"], T_F=t["T_F"], ratio=t["T"] / t["T_F"] if t["T_F"] else None, parts=parts,
                          premise_i=t["grad_outside_pair"], premise_ii=other_weights[which], eta_overlap=eta_overlap,
                          words=words_kinetic(t["T"], t["T_F"], prem_i and prem_ii, names))
    if len(vectors) == 2:
        Vs = sum(vectors.values())
        tt = kinetic_T(pg, X_line, Vs, kappa)["T"]
        out["cross"] = float(tt - out["dir"]["T"] - out["time"]["T"])
    return out
