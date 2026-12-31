"""The runs behind the rows on Eq. (17), kappa = 0.35, in three dimensions, no symmetry imposed.

ladder        a charge held open as a ring by its own half-turn line; then let go
leave         a charge leaves a box with free faces: the degree of every surface round it
stability     a charge shaken in all components, then cooled
annihilation  opposite charges let go at rest
coulomb       the interaction energy of two resting charges
tail          the energy density of one relaxed charge far out
release       two charges let go at rest, no friction inside
lorentz       a thrown charge: speed, widths, energy
"""

import re
import time

import numpy as np

from eq17 import FP, KAPPA, Box, charge, lib, outside, pair, rad, ring, sol

KAP = KAPPA
T0 = time.time()
lap = lambda: "%.0fs" % (time.time() - T0)


def ladder(h, L, radii, tube=0.8, letgo=None):
    out = []
    b = Box(h, L, KAP)
    e0 = outside([[0, 0, 0]], [1], b.L)
    charge(b)
    E1, _ = b.relax(1e-6)
    E1 += e0
    print("ball %.4f" % E1, lap(), flush=True)
    for a in radii:
        T = ring(b, a)
        b.mask = (b.dline > tube).astype(float)
        x, t = b.relax(3e-6, 240.0)
        c = [(n - 1) // 2 for n in b.sh]
        inn = [m for m in range(2, int(0.6 * a / h)) if (m * h) * np.sqrt(2) < a - 1.2]
        outw = [m for m in range(int((a + 1.5) / h) + 1, min(b.sh) // 2)]
        di = b.read(inn, c)
        do = b.read(outw, c)
        w, _ = b.axes()
        gap = w[..., 2] - w[..., 1]
        rho = np.hypot(b.X[..., 0], b.X[..., 1])
        i = np.argsort(gap.ravel())[:12]
        line_r = float(rho.ravel()[i].mean())
        line_z = float(np.abs(b.X[..., 2]).ravel()[i].max())
        out.append(
            dict(
                h=h,
                L=L,
                a=a,
                E=x + e0,
                over=x + e0 - E1,
                time=t,
                inside="".join(di),
                outside="".join(do),
                line_radius=line_r,
                line_z=line_z,
            )
        )
        print(
            "ring %.1f: E %.3f, above the ball %.3f, surfaces inside %s outside %s, thinnest gaps at radius %.2f |z| %.2f"
            % (a, x + e0, x + e0 - E1, "".join(di), "".join(do), line_r, line_z),
            "%g a/c" % t,
            lap(),
            flush=True,
        )
        if letgo == a:
            b.mask = None
            x, t = b.relax(1e-6, 400.0)
            out[-1]["let_go"] = dict(E=x + e0, time=t, degree=b.read([0, 4, 8]))
            print(
                "   let go: E %.4f after %g a/c, degree %s"
                % (x + e0, t, out[-1]["let_go"]["degree"]),
                lap(),
                flush=True,
            )
        b.mask = None
    d = np.diff([o["E"] for o in out]) / np.diff([o["a"] for o in out])
    print(
        "T %.4f, 2 pi T %.4f; slopes" % (T, 2 * np.pi * T),
        np.round(d, 3),
        "over 2 pi T",
        np.round(d / (2 * np.pi * T), 3),
    )
    return dict(rows=out, ball=E1, T=T, slopes=d.tolist())


def leave(h, L, off, every=2.0, tmax=1500.0):
    b = Box(h, L, KAP)
    charge(b, off)
    n = min(b.sh) // 2
    ms = list(range(1, n - 2))
    rec = []
    t = 0
    lib().freewall(b.Q, b.u, b.V, b.E)
    while t < tmax:
        w, _ = b.axes()
        gap = w[..., 2] - w[..., 1]
        r = b.read(ms)
        i = np.unravel_index(gap.argmin(), gap.shape)
        rec.append((t, b.en()[:3].sum(), r, b.X[i].tolist(), float(gap.min())))
        if len(rec) % 8 == 1:
            print(
                "t %.0f E %.3f core %s gap %.3f %s"
                % (t, rec[-1][1], np.round(b.X[i], 2), gap.min(), "".join(r)),
                lap(),
                flush=True,
            )
        if gap.min() > 0.5 and set(r) == {"0"}:
            break
        b.go(every, free=True, fr=0.6, dt=0.4 * h)
        t += every
    print("last: t %.0f E %.4f %s" % (t, rec[-1][1], "".join(rec[-1][2])))
    ok = True
    around = 0  # surfaces that are round the core at the start
    for k, m in enumerate(ms):
        s = "".join(x[2][k] if len(x[2][k]) == 1 else "#" for x in rec)
        g = bool(re.fullmatch("1+L+0+", s))
        start = s[0] == "1"
        ok &= g or not start
        around += start
        print(
            "  surface %.1f a inside the faces: 1 x %d, pierced x %d, 0 x %d  %s"
            % (
                m * h,
                s.count("1"),
                s.count("L"),
                s.count("0"),
                (
                    "held"
                    if g
                    else ("not around the core at the start" if not start else "NOT HELD " + s)
                ),
            )
        )
    ok &= around >= 3
    print("exit clause", "HELD" if ok else "NOT HELD", "(%d surfaces)" % around, lap())
    return dict(
        h=h,
        L=L,
        off=list(off),
        held=bool(ok),
        steps=[(x[0], x[1], "".join(x[2]), x[3], x[4]) for x in rec],
    )


def stability(h, L, parts, T=20.0, rng=1):
    out = []
    for p in parts:
        b = Box(h, L, KAP)
        charge(b)
        E, _ = b.relax(1e-6)
        r = np.random.default_rng(rng)
        g = np.exp(-((rad(b.X) / 4.0) ** 2))
        b.V[:] = r.normal(size=b.V.shape) * g[..., None]
        b.V[..., 2] -= b.V[..., :3].sum(-1)
        b.E[:] = r.normal(size=b.E.shape) * g[..., None, None]
        b.zero(b.V)
        b.zero(b.E)
        for _ in range(3):  # smooth the kick over two spacings: waves the grid can carry
            for X in (b.V, b.E):
                for ax in range(3):
                    X[:] = 0.5 * X + 0.25 * (np.roll(X, 1, ax) + np.roll(X, -1, ax))
            b.zero(b.V)
            b.zero(b.E)
        b.gauss(1e-8)
        k = b.en()[3:].sum()
        f = np.sqrt(p * E / k)
        b.V *= f
        b.E *= f
        e0 = b.en()
        edge = np.maximum(np.abs(b.X) - (np.array(b.L) - 3.0), 0).max(-1)
        b.fr = 0.8 * (edge / 3.0) ** 2
        num = []
        for i in range(int(T)):
            b.go(1.0, dt=0.25 * h)
            w, _ = b.axes()
            gap = w[..., 2] - w[..., 1]
            num.append(("".join(b.read([0, 2], None)), float(gap.min()), b.en().sum(), b.loss))
        z = b.centre((0, 0, 0), 4.0)
        b.fr = None
        x, t = b.relax(1e-6, 300.0)
        d = b.read([0, 4])
        led = [n[2] + n[3] for n in num]
        out.append(
            dict(
                h=h,
                kick=p,
                E=E,
                E0=float(e0.sum()),
                degrees=[n[0] for n in num],
                ledger=[min(led) / e0.sum(), max(led) / e0.sum()],
                after=x,
                back=x / E - 1,
                centre=z.tolist(),
                end="".join(d),
            )
        )
        print(
            "kick +%d %%: E %.3f -> %.3f; degree at every a/c: %s; energy + absorbed %.4f to %.4f of the start; cooled %.5f of the ball, degree %s, centre %s"
            % (
                100 * p,
                E,
                e0.sum(),
                " ".join(sorted(set(n[0] for n in num))),
                *out[-1]["ledger"],
                x / E,
                "".join(d),
                np.round(z, 2),
            ),
            lap(),
            flush=True,
        )
    return out


def annihilation(h, L, d, ax=(1, 2, 2), T=40.0, dt=0.15):
    """opposite charges let go at rest, d apart on the line ax; friction in the outer 4 a only"""
    b = Box(h, L, KAP)
    p = pair(b, d, -1, ax)
    b.go(3.0, fr=1.0)
    b.V[:] = 0
    b.E[:] = 0
    # degree of a surface round each of the two, and of one round both
    at = [[int(round((x[k] + b.L[k]) / h)) for k in range(3)] for x in (b.centre(y) for y in p)]
    start = [b.read([int(round(2.0 / h))], c)[0] for c in at] + b.read([2])
    edge = np.maximum(np.abs(b.X) - (np.array(b.L) - 4.0), 0).max(-1)
    b.fr = 0.7 * (edge / 4.0) ** 2
    b.loss = 0
    e0 = b.en().sum()
    mid = rad(b.X) < 5.0
    rec = []
    t = 0
    while t <= T:
        u = b.U() * 27
        e = b.en()
        n, _ = b.points()
        near = float(b.en(dens=True)[1][mid].sum() * h**3)
        rec.append((t, float(u.max()), int(n), float(e.sum()), float(b.loss), near))
        if len(rec) % 8 == 1:
            print(
                "t %3.0f point charges %d melt %.3f in the box %.3f absorbed %.3f sum %.4f"
                % (t, n, u.max(), e.sum(), b.loss, (e.sum() + b.loss) / e0),
                lap(),
                flush=True,
            )
        b.go(1.0, dt=dt * h)
        t += 1.0
    s = [(x[3] + x[4]) / e0 for x in rec]
    met = next((x[0] for x in rec if x[2] == 0), None)
    last = max([x[0] for x in rec if x[2] > 0] + [-1])
    low = next((x[0] for i, x in enumerate(rec) if max(y[1] for y in rec[i:]) < 0.5), None)
    print(
        "point charges gone first at t = %s, last seen at %s; melt below a half for good from %s; energy + absorbed: %.4f to %.4f of the start; left in the box at the end %.3f of %.3f, within 5 a of the middle %.3f"
        % (met, last, low, min(s), max(s), rec[-1][3], e0, rec[-1][5]),
        lap(),
    )
    return dict(
        h=h,
        L=L,
        d=d,
        ax=list(ax),
        met=met,
        last=last,
        low=low,
        ledger=[min(s), max(s)],
        left=rec[-1][3] / e0,
        middle=rec[-1][5] / e0,
        start="".join(start),
        rec=rec,
    )


def coulomb(h, L, ds, signs=(-1, 1), ax=(1, 0, 0), T=8.0):
    b = Box(h, L, KAP)
    r_ = sol(KAP)[0]["E"]
    out = []

    def rest():
        e = []
        for _ in range(int(T / 2)):
            b.go(2.0, fr=1.0, dt=0.4 * h)
            e.append(b.en()[:3].sum())
        return e

    a_ = np.asarray(ax, float) / np.linalg.norm(ax)
    for d in ds:
        S = []
        for z in (-d / 2, d / 2):
            charge(b, z * a_)
            e = rest()
            S.append(e[-1])
            so = outside([z * a_], [1], b.L)
            S[-1] = (S[-1], so)
        for q in signs:
            p = pair(b, d, q, ax)
            e = rest()
            c = [b.centre(x) for x in p]
            D = float(np.linalg.norm(c[1] - c[0]))
            po = outside(c, [1, q], b.L)
            raw = e[-1] - S[0][0] - S[1][0]
            full = raw + po - S[0][1] - S[1][1]
            out.append(
                dict(
                    h=h,
                    L=L,
                    d=d,
                    D=D,
                    q=q,
                    raw=raw,
                    full=full,
                    E1=S[0][0] + S[0][1],
                    strength=q * full * D / FP,
                    strength_raw=q * raw * D / FP,
                    drift=e[-1] - e[-2],
                )
            )
            print(
                "%s d %.1f (%.3f): E_int box alone %.4f, with the outside %.4f; times d/16 pi: %.4f, %.4f  (one charge %.4f, radial %.4f)"
                % (
                    "opposite" if q < 0 else "equal",
                    d,
                    D,
                    raw,
                    full,
                    q * raw * D / FP,
                    q * full * D / FP,
                    S[0][0] + S[0][1],
                    r_,
                ),
                lap(),
                flush=True,
            )
    return out


def lorentz(h, v, ax=(1, 2, 2), dist=6.0, L=None, margin=8.5):
    """margin: distance of the faces from the ends of the path; what the faces do reaches the charge after margin/c"""
    a = np.asarray(ax, float) / np.linalg.norm(ax)
    g = 1 / np.sqrt(1 - v * v)
    L = L or [np.ceil((dist / 2 * abs(x) + margin) / h) * h for x in a]
    b = Box(h, L, KAP)
    z0 = -dist / 2 * a
    charge(b, z0)
    c0 = b.centre(z0)
    s0 = b.shape(c0)
    E1 = b.en()[:3].sum() + outside(
        [z0], [1], b.L
    )  # at rest on the same grid, not relaxed further
    charge(b, z0, v * a)
    b.move(v * a)
    c = [b.centre(z0)]
    e = b.en()
    Es = e.sum() + outside([c[0]], [1], b.L, v * a)
    S = [b.shape(c[0])]
    T = dist / v
    n = 6
    for i in range(n):
        b.go(T / n, dt=0.3 * h)
        c.append(b.centre(c[-1] + v * a * T / n))
        S.append(b.shape(c[-1]))
    c = np.array(c)
    t = np.arange(n + 1) * T / n
    sp = np.polyfit(t, c @ a, 1)[0]
    off = float(np.abs(c - c[:1] - ((c - c[:1]) @ a)[:, None] * a).max())
    al = lambda s: float(np.sqrt(a @ s @ a))
    ac = lambda s: float(np.sqrt((np.trace(s) - a @ s @ a) / 2))
    w = [al(s) / al(s0) * g for s in S]
    x = [ac(s) / ac(s0) for s in S]
    e2 = b.en().sum() + outside([c[-1]], [1], b.L, v * a)
    o = dict(
        h=h,
        v=v,
        ax=list(ax),
        speed=sp / v,
        off_line=off,
        along=w,
        across=x,
        E_start=Es / (g * E1),
        E_end=e2 / (g * E1),
        E1=E1,
        margin=margin,
        t=t.tolist(),
        path=((c - c[0]) @ a / v).tolist(),
    )
    print(
        "v %.2f h %.3f grid %s: speed %.4f of v, off the line %.4f, width along x gamma %.4f (start %.4f), across %.4f, E/(gamma M) %.4f -> %.4f"
        % (v, h, b.sh, sp / v, off, w[-1], w[0], x[-1], o["E_start"], o["E_end"]),
        lap(),
        flush=True,
    )
    return o


def tail(h, L, radii):
    """energy density of one relaxed charge far out, times r^4 / 2 c4: 1 for a Coulomb charge"""
    b = Box(h, L, KAP)
    charge(b)
    E, _ = b.relax(1e-6)
    _, dens = b.en(dens=True)
    r = rad(b.X + 0.5 * h)  # the energies of a site stand on its forward links and plaquettes
    out = []
    for R in radii:
        m = np.abs(r - R) < 0.5
        out.append(float((dens[m] * r[m] ** 4).mean() / 2))
        print("r %.1f a: density x r^4 / 2 c4 = %.4f" % (R, out[-1]), lap(), flush=True)
    return dict(h=h, L=L, E=float(E), radii=list(radii), density=out)


def release(h, L, d, q, T, ax=(1, 2, 2), dt=0.15):
    a = np.asarray(ax, float) / np.linalg.norm(ax)
    b = Box(h, L, KAP)
    p = pair(b, d, int(q), ax)
    b.go(6.0, fr=1.0, dt=0.4 * h)
    b.V[:] = 0
    b.E[:] = 0
    z = [b.centre(x) for x in p]
    M = sol(KAP)[0]["E"]
    edge = np.maximum(np.abs(b.X) - (np.array(b.L) - 4.0), 0).max(-1)
    b.fr = 0.7 * (edge / 4.0) ** 2
    b.loss = 0
    e0 = b.en().sum()
    rec = []
    for i in range(int(T) + 1):
        z = [b.centre(x) for x in z]
        D = z[1] - z[0]
        e = b.en()
        m = int(round(2.0 / h))
        dg = (
            ["".join(b.read([m], [int(round((x[k] + b.L[k]) / h)) for k in range(3)])) for x in z]
            if i % 5 == 0
            else None
        )
        rec.append(
            dict(
                t=i,
                D=float(np.linalg.norm(D)),
                off=float(np.linalg.norm(D - (D @ a) * a)),
                mid=np.round((z[0] + z[1]) / 2, 4).tolist(),
                E=float(e.sum()),
                loss=float(b.loss),
                kin=float(e[3:].sum()),
                degree=dg,
            )
        )
        if i % 5 == 0:
            print(
                "t %3d apart %.3f off the line %.3f middle %s energy + absorbed %.5f of the start, degrees %s"
                % (
                    i,
                    rec[-1]["D"],
                    rec[-1]["off"],
                    np.round(rec[-1]["mid"], 3),
                    (e.sum() + b.loss) / e0,
                    dg,
                ),
                lap(),
                flush=True,
            )
        if min(b.L) - np.abs(z).max() < 4.5 or rec[-1]["D"] < 4.0:
            break
        b.go(1.0, dt=dt * h)
    led = [(r["E"] + r["loss"]) / e0 for r in rec]
    return dict(h=h, L=L, d=d, q=q, M=M, ledger=[min(led), max(led)], rec=rec)
