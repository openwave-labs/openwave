"""M5.62 part C: the lattice, the action and the sampler kernels of the Coulomb-phase test (plan: tasks/m5_59_task_details.md, §§ 1 and 2).

The field: one unit vector z_x of C^4 per site of a lattice, up to its phase (CP^3). With the link overlap, the
plaquette flux and the cube charge

    u_{x mu}      = z_x^dagger z_{x+mu}                                                         (2)
    f_{x, mu nu}  = arg( u_{x mu} u_{x+mu, nu} conj(u_{x+nu, mu}) conj(u_{x nu}) ),  branch (-pi, pi]   (2)
    q_{x, mu nu rho} = (1/2pi) ( f_{x+mu,nu rho} - f_{x,nu rho} - f_{x+nu,mu rho} + f_{x,mu rho}
                                 + f_{x+rho,mu nu} - f_{x,mu nu} )                              (3)

the action is

    S[z] = beta_f sum_plaq (1 - cos f) + mu_m sum_cubes |q| + w sum_links (|u|^2 - c0)^2       (4)

and the U(1) control, with independent link angles theta,

    S_U1[theta] = beta sum_plaq (1 - cos f) + kappa sum_links (1 - cos theta)                  (5)

Every kernel acts on index tables (links: two sites; plaquettes: four links with signs; cubes: six plaquettes with
signs), so the periodic lattice and the toys of the controls C4 and C5 run on one code path.

The sampler keeps caches: per link its phase theta = arg u and |u|^2; per plaquette the integer n with
f = theta_1 + theta_2 - theta_3 - theta_4 - 2 pi n in (-pi, pi], f itself and cos f; per cube the integer charge
q = -sum_faces sign * n (the link phases cancel around a closed cube, so q is an integer by construction). The full
recomputation `action_full` follows (2) and (3) literally (the argument of the product of the four overlaps, the
float sum of (3)), and the end of every chain compares the caches with it.

Site index: C order of the coordinates, direction 0 slowest (the long direction of a 2L x L^3 lattice).
Plaquette (x, mu<nu): links (x,mu)+, (x+mu,nu)+, (x+nu,mu)-, (x,nu)-.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools  # noqa: E402

import numba as nb  # noqa: E402
import numpy as np  # noqa: E402

TWO_PI = 2.0 * np.pi
PI = np.pi


# ----------------------------------------------------------------------------- tables

def build_tables(dims, periodic=True):
    """Index tables of a box of the given extents (periodic or open in every direction)."""
    dims = tuple(int(n) for n in dims)
    d = len(dims)
    V = int(np.prod(dims))
    coords = np.array(np.unravel_index(np.arange(V), dims)).T  # (V, d)

    def shift(c, mu, s=1):
        c = list(c)
        c[mu] += s
        if periodic:
            c[mu] %= dims[mu]
        elif not (0 <= c[mu] < dims[mu]):
            return None
        return tuple(c)

    def idx(c):
        return int(np.ravel_multi_index(c, dims))

    links, lkey = [], {}
    for x in range(V):
        c = tuple(coords[x])
        for mu in range(d):
            y = shift(c, mu)
            if y is None:
                continue
            lkey[(x, mu)] = len(links)
            links.append((x, idx(y)))
    pairs = [(m, n) for m in range(d) for n in range(m + 1, d)]
    triples = list(itertools.combinations(range(d), 3))
    plaqs, psg, pkey, porient = [], [], {}, []
    for x in range(V):
        c = tuple(coords[x])
        for k, (mu, nu) in enumerate(pairs):
            cm, cn = shift(c, mu), shift(c, nu)
            if cm is None or cn is None or shift(cm, nu) is None:
                continue
            ls = [lkey[(x, mu)], lkey[(idx(cm), nu)], lkey[(idx(cn), mu)], lkey[(x, nu)]]
            pkey[(x, mu, nu)] = len(plaqs)
            plaqs.append(ls)
            psg.append([1, 1, -1, -1])
            porient.append(k)
    cubes, csg, corient = [], [], []
    for x in range(V):
        c = tuple(coords[x])
        for j, (mu, nu, rho) in enumerate(triples):
            cm, cn, cr = shift(c, mu), shift(c, nu), shift(c, rho)
            if cm is None or cn is None or cr is None:
                continue
            try:
                faces = [pkey[(idx(cm), nu, rho)], pkey[(x, nu, rho)], pkey[(idx(cn), mu, rho)],
                         pkey[(x, mu, rho)], pkey[(idx(cr), mu, nu)], pkey[(x, mu, nu)]]
            except KeyError:
                continue
            cubes.append(faces)
            csg.append([1, -1, -1, 1, 1, -1])
            corient.append(j)
    T = dict(dims=dims, d=d, V=V, periodic=periodic, pairs=pairs, triples=triples)
    T["link_site"] = np.array(links, dtype=np.int64).reshape(-1, 2)
    T["plaq_links"] = np.array(plaqs, dtype=np.int64).reshape(-1, 4)
    T["plaq_sign"] = np.array(psg, dtype=np.int64).reshape(-1, 4)
    T["plaq_orient"] = np.array(porient, dtype=np.int64)
    T["cube_plaqs"] = np.array(cubes, dtype=np.int64).reshape(-1, 6)
    T["cube_sign"] = np.array(csg, dtype=np.int64).reshape(-1, 6)
    T["cube_orient"] = np.array(corient, dtype=np.int64)
    _incidence(T)
    return T


def _incidence(T):
    V = T["V"]
    ls, pl, cp = T["link_site"], T["plaq_links"], T["cube_plaqs"]
    s_l = [[] for _ in range(V)]
    for l, (a, b) in enumerate(ls):
        s_l[a].append(l)
        if b != a:
            s_l[b].append(l)
    pcorn = [sorted(set(ls[pl[p]].ravel().tolist())) for p in range(len(pl))]
    s_p = [[] for _ in range(V)]
    for p, cs in enumerate(pcorn):
        for x in cs:
            s_p[x].append(p)
    s_c = [[] for _ in range(V)]
    for c in range(len(cp)):
        cs = sorted(set(itertools.chain.from_iterable(pcorn[p] for p in cp[c])))
        for x in cs:
            s_c[x].append(c)
    ml, mp, mc = max(1, max(map(len, s_l))), max(1, max(map(len, s_p))), max(1, max(map(len, s_c)))
    SL = -np.ones((V, ml), np.int64)
    SP = -np.ones((V, mp), np.int64)
    SC = -np.ones((V, mc), np.int64)
    PSL = -np.ones((V, mp, 4), np.int64)   # for incident plaquette j, link k: its slot in SL[x] (or -1)
    CSF = -np.ones((V, mc, 6), np.int64)   # for incident cube j, face k: its slot in SP[x] (or -1)
    for x in range(V):
        SL[x, :len(s_l[x])] = s_l[x]
        SP[x, :len(s_p[x])] = s_p[x]
        SC[x, :len(s_c[x])] = s_c[x]
        lslot = {l: i for i, l in enumerate(s_l[x])}
        pslot = {p: i for i, p in enumerate(s_p[x])}
        for j, p in enumerate(s_p[x]):
            for k in range(4):
                PSL[x, j, k] = lslot.get(int(pl[p, k]), -1)
        for j, c in enumerate(s_c[x]):
            for k in range(6):
                CSF[x, j, k] = pslot.get(int(cp[c, k]), -1)
    T["site_links"], T["n_sl"] = SL, np.array([len(a) for a in s_l], np.int64)
    T["site_plaqs"], T["n_sp"] = SP, np.array([len(a) for a in s_p], np.int64)
    T["site_cubes"], T["n_sc"] = SC, np.array([len(a) for a in s_c], np.int64)
    T["psl"], T["csf"] = PSL, CSF
    # link -> plaquettes (U(1) update)
    l_p = [[] for _ in range(len(ls))]
    for p in range(len(pl)):
        for k in range(4):
            l_p[int(pl[p, k])].append((p, k))
    mlp = max(1, max(map(len, l_p))) if len(l_p) else 1
    LP = -np.ones((len(ls), mlp), np.int64)
    LPK = -np.ones((len(ls), mlp), np.int64)
    for l, lst in enumerate(l_p):
        for j, (p, k) in enumerate(lst):
            LP[l, j], LPK[l, j] = p, k
    T["link_plaqs"], T["link_plaq_k"], T["n_lp"] = LP, LPK, np.array([len(a) for a in l_p], np.int64)


def lattice(L):
    """The periodic 2L x L^3 lattice of the rows."""
    return build_tables((2 * L, L, L, L), periodic=True)


# ----------------------------------------------------------------------------- random numbers (xoshiro256**)

def seed_state(seed):
    """splitmix64 expansion of an integer seed into the four words of xoshiro256**."""
    m = (1 << 64) - 1
    x = int(seed) & m
    out = []
    for _ in range(4):
        x = (x + 0x9E3779B97F4A7C15) & m
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
        out.append(z ^ (z >> 31))
    return np.array(out, dtype=np.uint64)


@nb.njit(inline="always")
def _rotl(x, k):
    return (x << np.uint64(k)) | (x >> np.uint64(64 - k))


@nb.njit
def next_u64(s):
    r = _rotl(s[1] * np.uint64(5), 7) * np.uint64(9)
    t = s[1] << np.uint64(17)
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = _rotl(s[3], 45)
    return r


@nb.njit
def uniform(s):
    return float(next_u64(s) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@nb.njit
def normal2(s):
    u1 = 1.0 - uniform(s)
    u2 = uniform(s)
    r = np.sqrt(-2.0 * np.log(u1))
    return r * np.cos(TWO_PI * u2), r * np.sin(TWO_PI * u2)


# ----------------------------------------------------------------------------- shared helpers

@nb.njit(inline="always")
def _ovl(za, zb):
    """u = za^dagger zb."""
    return (za[0].conjugate() * zb[0] + za[1].conjugate() * zb[1]) + (za[2].conjugate() * zb[2] + za[3].conjugate() * zb[3])


@nb.njit(inline="always")
def _wrapn(s):
    """The integer n with s - 2 pi n in (-pi, pi]."""
    return np.ceil((s - PI) / TWO_PI)


@nb.njit
def init_caches(z, link_site, plaq_links, plaq_sign, cube_plaqs, cube_sign):
    nL, nP, nC = link_site.shape[0], plaq_links.shape[0], cube_plaqs.shape[0]
    lth = np.empty(nL)
    lu2 = np.empty(nL)
    for l in range(nL):
        u = _ovl(z[link_site[l, 0]], z[link_site[l, 1]])
        lth[l] = np.arctan2(u.imag, u.real)
        lu2[l] = u.real * u.real + u.imag * u.imag
    pf = np.empty(nP)
    pn = np.empty(nP, np.int64)
    pc = np.empty(nP)
    for p in range(nP):
        s = (plaq_sign[p, 0] * lth[plaq_links[p, 0]] + plaq_sign[p, 1] * lth[plaq_links[p, 1]]) + \
            (plaq_sign[p, 2] * lth[plaq_links[p, 2]] + plaq_sign[p, 3] * lth[plaq_links[p, 3]])
        n = _wrapn(s)
        pn[p] = np.int64(n)
        pf[p] = s - TWO_PI * n
        pc[p] = np.cos(s)
    cq = np.empty(nC, np.int64)
    for c in range(nC):
        q = 0
        for k in range(6):
            q -= cube_sign[c, k] * pn[cube_plaqs[c, k]]
        cq[c] = q
    return lth, lu2, pf, pn, pc, cq


@nb.njit
def cp3_local(x, zn, z, lth, lu2, pn, pc, cq, link_site, plaq_links, plaq_sign, cube_plaqs, cube_sign,
              site_links, n_sl, site_plaqs, n_sp, site_cubes, n_sc, psl, csf,
              bf, mm, w, c0, nth, nu2, ns, nn, nc, nq, omit):
    """The change of (4) when z_x -> zn, from the 8 links, 24 plaquettes and 32 cubes that contain z_x (periodic
    lattice; fewer on a toy); fills the new local values (nth, nu2 per incident link; ns, nn, nc per incident
    plaquette; nq per incident cube). omit 1 or 2 leaves the last incident cube or plaquette out (C1's failing input)."""
    dS = 0.0
    for j in range(n_sl[x]):
        l = site_links[x, j]
        a, b = link_site[l, 0], link_site[l, 1]
        if a == x:
            u = _ovl(zn, z[b])
        else:
            u = _ovl(z[a], zn)
        nth[j] = np.arctan2(u.imag, u.real)
        nu2[j] = u.real * u.real + u.imag * u.imag
        dS += w * ((nu2[j] - c0) ** 2 - (lu2[l] - c0) ** 2)
    npl = n_sp[x] - (1 if omit == 2 else 0)
    for j in range(n_sp[x]):
        p = site_plaqs[x, j]
        sl0, sl1, sl2, sl3 = psl[x, j, 0], psl[x, j, 1], psl[x, j, 2], psl[x, j, 3]
        t0 = nth[sl0] if sl0 >= 0 else lth[plaq_links[p, 0]]
        t1 = nth[sl1] if sl1 >= 0 else lth[plaq_links[p, 1]]
        t2 = nth[sl2] if sl2 >= 0 else lth[plaq_links[p, 2]]
        t3 = nth[sl3] if sl3 >= 0 else lth[plaq_links[p, 3]]
        s = (plaq_sign[p, 0] * t0 + plaq_sign[p, 1] * t1) + (plaq_sign[p, 2] * t2 + plaq_sign[p, 3] * t3)
        n = _wrapn(s)
        nn[j] = np.int64(n)
        ns[j] = s - TWO_PI * n
        nc[j] = np.cos(s)
        if j < npl:
            dS += bf * (pc[p] - nc[j])
    ncb = n_sc[x] - (1 if omit == 1 else 0)
    for j in range(n_sc[x]):
        c = site_cubes[x, j]
        q = 0
        for k in range(6):
            sl = csf[x, j, k]
            if sl >= 0:
                q -= cube_sign[c, k] * nn[sl]
            else:
                q -= cube_sign[c, k] * pn[cube_plaqs[c, k]]
        nq[j] = q
        if j < ncb:
            dS += mm * (abs(q) - abs(cq[c]))
    return dS


@nb.njit
def cp3_sweep(z, lth, lu2, pf, pn, pc, cq, link_site, plaq_links, plaq_sign, cube_plaqs, cube_sign,
              site_links, n_sl, site_plaqs, n_sp, site_cubes, n_sc, psl, csf,
              bf, mm, w, c0, eps, rng, mode):
    """One sweep: every site once in index order, z' = (z + eps eta)/|.|, Metropolis on exp(-S).

    mode 0: the plan's update; mode 1: a drift toward e_1 of 0.5 eps in the proposal (the failing input of C4, C5, C11).
    Returns the number of accepted proposals."""
    V = z.shape[0]
    ml, mp, mc = site_links.shape[1], site_plaqs.shape[1], site_cubes.shape[1]
    nth = np.empty(ml)
    nu2 = np.empty(ml)
    ns = np.empty(mp)
    nn = np.empty(mp, np.int64)
    nc = np.empty(mp)
    nq = np.empty(mc, np.int64)
    zn = np.empty(4, np.complex128)
    sq = np.sqrt(0.5)
    acc = 0
    for x in range(V):
        nrm = 0.0
        for a in range(4):
            g1, g2 = normal2(rng)
            zn[a] = z[x, a] + eps * sq * (g1 + 1j * g2)
        if mode == 1:
            zn[0] += 0.5 * eps
        for a in range(4):
            nrm += zn[a].real * zn[a].real + zn[a].imag * zn[a].imag
        nrm = np.sqrt(nrm)
        for a in range(4):
            zn[a] /= nrm
        dS = cp3_local(x, zn, z, lth, lu2, pn, pc, cq, link_site, plaq_links, plaq_sign, cube_plaqs, cube_sign,
                       site_links, n_sl, site_plaqs, n_sp, site_cubes, n_sc, psl, csf,
                       bf, mm, w, c0, nth, nu2, ns, nn, nc, nq, 0)
        if dS <= 0.0 or uniform(rng) < np.exp(-dS):
            acc += 1
            for a in range(4):
                z[x, a] = zn[a]
            for j in range(n_sl[x]):
                l = site_links[x, j]
                lth[l] = nth[j]
                lu2[l] = nu2[j]
            for j in range(n_sp[x]):
                p = site_plaqs[x, j]
                pf[p] = ns[j]
                pn[p] = nn[j]
                pc[p] = nc[j]
            for j in range(n_sc[x]):
                cq[site_cubes[x, j]] = nq[j]
    return acc


@nb.njit
def u1_link_update(th, plaq_links, plaq_sign, link_plaqs, link_plaq_k, n_lp, beta, kappa, eps, rng, mode):
    """One U(1) sweep of (5): every link once, theta' = theta + eps xi, xi uniform on (-1, 1), Metropolis.

    mode 0: the plan's update; mode 2: the sign of Delta S reversed (the failing input of C8, C9)."""
    nL = th.shape[0]
    acc = 0
    for l in range(nL):
        old = th[l]
        new = old + eps * (2.0 * uniform(rng) - 1.0)
        new -= TWO_PI * _wrapn(new)
        dS = kappa * (np.cos(old) - np.cos(new))
        for j in range(n_lp[l]):
            p = link_plaqs[l, j]
            k = link_plaq_k[l, j]
            s = (plaq_sign[p, 0] * th[plaq_links[p, 0]] + plaq_sign[p, 1] * th[plaq_links[p, 1]]) + \
                (plaq_sign[p, 2] * th[plaq_links[p, 2]] + plaq_sign[p, 3] * th[plaq_links[p, 3]])
            sn = s + plaq_sign[p, k] * (new - old)
            dS += beta * (np.cos(s) - np.cos(sn))
        if mode == 2:
            dS = -dS
        if dS <= 0.0 or uniform(rng) < np.exp(-dS):
            th[l] = new
            acc += 1
    return acc


@nb.njit
def u1_flux(th, plaq_links, plaq_sign, cube_plaqs, cube_sign, nobranch):
    """Plaquette fluxes (2) of link angles and the cube charges (3); nobranch=1 sums the angles without the branch
    (the failing input of C7 and C10)."""
    nP, nC = plaq_links.shape[0], cube_plaqs.shape[0]
    pf = np.empty(nP)
    pn = np.empty(nP, np.int64)
    pc = np.empty(nP)
    for p in range(nP):
        s = (plaq_sign[p, 0] * th[plaq_links[p, 0]] + plaq_sign[p, 1] * th[plaq_links[p, 1]]) + \
            (plaq_sign[p, 2] * th[plaq_links[p, 2]] + plaq_sign[p, 3] * th[plaq_links[p, 3]])
        if nobranch == 1:
            pn[p] = 0
            pf[p] = s
        else:
            n = _wrapn(s)
            pn[p] = np.int64(n)
            pf[p] = s - TWO_PI * n
        pc[p] = np.cos(s)
    cq = np.empty(nC, np.int64)
    for c in range(nC):
        q = 0
        for k in range(6):
            q -= cube_sign[c, k] * pn[cube_plaqs[c, k]]
        cq[c] = q
    return pf, pn, pc, cq


# ----------------------------------------------------------------------------- the literal full computation

@nb.njit
def overlap(z, link_site):
    """(2): u_l = z_a^dagger z_b for every link."""
    nL = link_site.shape[0]
    u = np.empty(nL, np.complex128)
    for l in range(nL):
        a, b = link_site[l, 0], link_site[l, 1]
        acc = 0j
        for k in range(4):
            acc += np.conj(z[a, k]) * z[b, k]
        u[l] = acc
    return u


@nb.njit
def plaq_flux(u, plaq_links, plaq_sign):
    """(2): f_p = arg of the product of the four overlaps (conjugated where the sign is -1), branch (-pi, pi]."""
    nP = plaq_links.shape[0]
    f = np.empty(nP)
    for p in range(nP):
        prod = 1.0 + 0j
        for k in range(4):
            v = u[plaq_links[p, k]]
            prod *= v if plaq_sign[p, k] > 0 else np.conj(v)
        a = np.arctan2(prod.imag, prod.real)
        if a <= -PI:
            a += TWO_PI
        f[p] = a
    return f


@nb.njit
def cube_charge(f, cube_plaqs, cube_sign):
    """(3): q_c = (1/2pi) sum_faces sign f, in floating point."""
    nC = cube_plaqs.shape[0]
    q = np.empty(nC)
    for c in range(nC):
        s = 0.0
        for k in range(6):
            s += cube_sign[c, k] * f[cube_plaqs[c, k]]
        q[c] = s / TWO_PI
    return q


def action_full(z, T, bf, mm, w, c0, third="abs2"):
    """(4) from the field, literally: overlaps, fluxes by the argument of the product, charges by (3) rounded.

    third="re" puts Re u in place of |u|^2 in the third term (C3's failing input)."""
    u = overlap(z, T["link_site"])
    f = plaq_flux(u, T["plaq_links"], T["plaq_sign"])
    q = cube_charge(f, T["cube_plaqs"], T["cube_sign"])
    t = (u.real if third == "re" else np.abs(u) ** 2)
    S = bf * np.sum(1.0 - np.cos(f)) + mm * np.sum(np.abs(np.rint(q))) + w * np.sum((t - c0) ** 2)
    return float(S), u, f, q


def action_cached(lu2, pc, cq, bf, mm, w, c0):
    return float(bf * np.sum(1.0 - pc) + mm * np.sum(np.abs(cq)) + w * np.sum((lu2 - c0) ** 2))


def cp3_args(T):
    return (T["link_site"], T["plaq_links"], T["plaq_sign"], T["cube_plaqs"], T["cube_sign"],
            T["site_links"], T["n_sl"], T["site_plaqs"], T["n_sp"], T["site_cubes"], T["n_sc"], T["psl"], T["csf"])


def u1_args(T):
    return (T["plaq_links"], T["plaq_sign"], T["link_plaqs"], T["link_plaq_k"], T["n_lp"])


def haar(rng, V):
    """Independent Haar lines: complex Gaussian vectors, normalized (NumPy generator)."""
    g = rng.standard_normal((V, 4)) + 1j * rng.standard_normal((V, 4))
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def cache_check(z, T, caches, bf, mm, w, c0):
    """Compare the sampler's caches with the literal recomputation: fluxes and action within 1e-9 relative,
    charges exactly. Returns (ok, dict of the deviations)."""
    lth, lu2, pf, pn, pc, cq = caches
    S_full, u, f, q = action_full(z, T, bf, mm, w, c0)
    S_c = action_cached(lu2, pc, cq, bf, mm, w, c0)
    df = np.abs(((pf - f) + PI) % TWO_PI - PI)  # a flux on the branch cut at +-pi counts as equal
    dfl = float(np.max(np.abs(pf - f))) if len(f) else 0.0
    qi = np.rint(q)
    dq_int = float(np.max(np.abs(q - qi))) if len(q) else 0.0
    nq_bad = int(np.sum(qi.astype(np.int64) != cq))
    dS = abs(S_full - S_c)
    ok = (dfl <= 1e-9 * max(1.0, float(np.max(np.abs(f))) if len(f) else 1.0)) and nq_bad == 0 and dq_int <= 1e-9 and \
        dS <= 1e-9 * max(1.0, abs(S_full))
    return bool(ok), dict(max_dflux=dfl, max_dflux_mod2pi=float(np.max(df)) if len(df) else 0.0, max_q_off_integer=dq_int,
                          n_charge_mismatch=nq_bad, S_full=S_full, S_cache=S_c, dS=dS)
