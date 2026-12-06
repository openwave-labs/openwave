"""M5.68 part a, the lattice instrument IC: the rows C1, CH1, CB, C23, CH23 at K = sqrt(10) and C1-0, CH1-0, C23-0, CB-0,
CH23-0 at K = 0 (m5_68_task_details.md, TASK PLANNING sections 4.3, 4.4, 9 and PLAN AMENDMENT 1 sections II, III,
VII); both optimizers, the kicked arms, the core classes, the lattice words and the C23 words; the Hessian reader
shared with the polar rows; controls C9, C10, C11, C15, C16.

EQUATIONS FIRST
---------------
Action (i), equation (1), on the lattice of IC (m5_68_terms): a uniform square grid of half-side 2.1, spacing h, the
line at a cell center, the symmetrized forward and backward stencil, nodes with rho >= R_d = 2 held at the
one-dimensional solution (beyond its wall: b = b0, theta = phi/2, the other entries at the vacuum).
The seeds: S, the one-dimensional profile at R = 2 (the R1-i row at K = sqrt(10)) or the closed form of (4) at K = 0;
U, b = b0 at every node. The arms (section 4.3): plain L-BFGS on the raw upper-triangle variables; the preconditioned
L-BFGS on y with x = x_base + A^(-1/2) y per component, A = OFF h^2 (2 c (-Delta_h) + 2H) applied by a sine
transform on the square (c = K, and c = kappa delta at K = 0, amendment 1 section III); a kick v - P_flat v sized to a
2 percent excess of the energy. Every arm closes with the continuation test: 1000 more plain L-BFGS iterations,
CONVERGED if the energy moves by at most 1e-6 relative and the core class is unchanged, else FALLING.
The core class (section 4.4): v = the least b/b0 over the four nodes nearest the energy centroid, v_S the same read on
the S seed; MELTED if v <= (v_S + 1)/2, UNMELTED otherwise, CORE NOT RESOLVED if v_S > 0.8.
The Hessian reader (section 4.4, the reader of M5.64 amendment 4 section III with the plan's changes):
    H u = omega^2 G u, G the area weight per node and component (Frobenius count),
    H v = (grad E(x + eps v) - grad E(x - eps v)) / (2 eps), eps = 1e-6 / max|v|,
the floor phi and the vector noise nu from three smoothed random vectors at steps 1e-5, 1e-6, 1e-7, LOBPCG with a block
of 12, the lowest 8 Ritz pairs read, two starts (generators 6811, 6812), the end rule every residual <= tau = 20 nu
recomputed, caps 250 iterations and 3000 products per start, the preconditioner the inverse of 2 c (-Delta) + 2H.

EQUATION-TO-CODE MAP
--------------------
    the arms, the chunk loop of M5.32 R26-2   lbfgs_run (the R26-2 loop: chunks of 500, memory 20, ftol 1e-18,
                                              gtol 1e-16, a chunk of fewer than 3 iterations stops), relax_block_precond
    the preconditioner                        precond_transform (sine transform)
    the kick                                  size_kick
    the core class, the energy centroid       core_read
    Hessian products, solver, classes         hess_products, lobpcg_read, classes, hessian_label
    the lattice word, the crossover, C23      lattice_word, crossover_read, c23_word (mode --words)

MODES
-----
    python3 m5_68_lattice.py --list-rows
    python3 m5_68_lattice.py --row ID --out ../checkpoints/m5_68/rows/ID
    python3 m5_68_lattice.py --timing pa_c1|pa_c23 --out ../checkpoints/m5_68/timing/CLS.json
    python3 m5_68_lattice.py --control C9|C10|C10-0|C11|C15|C15-0|C16 --out ../checkpoints/m5_68/controls/ID
    python3 m5_68_lattice.py --words --out FILE
    python3 m5_68_lattice.py --selftest
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.fft import dstn  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_68_terms as TM  # noqa: E402

KDIR = HERE.parent / "checkpoints" / "m5_68"
ROWS_DIR = KDIR / "rows"
CTRL_DIR = KDIR / "controls"

CAP_PLAIN = 20000
CAP_PRE = 20000
CAP_KICK = 10000
CONT_ITERS = 1000
CONT_TOL = 1e-6
KICK_EXCESS = 0.02
LBFGS_CHUNK = 500


# ============================================================================= run infrastructure
def cap_epoch():
    try:
        return float((KDIR / "cap_epoch.txt").read_text().strip())
    except Exception:  # noqa: BLE001
        return float("inf")


def power_guard(log):
    try:
        sys.path.insert(0, os.path.expanduser("~/Library/Application Support/UPSSentinel"))
        import ups_guard
        ups_guard.register()
        return ups_guard
    except Exception as e:  # noqa: BLE001
        log(f"no power guard: {e}")
        return None


def make_logger(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def write_json(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(d), indent=1) + "\n")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def end_of(uid):
    p = ROWS_DIR / uid / "end.json"
    return read_json(p) if p.exists() else None


class Cut(Exception):
    def __init__(self, why):
        super().__init__(why)
        self.why = why


class RowCtx:
    """One row's folder, logger, wall cap, power hook, node-evaluation counter and checkpoints."""

    def __init__(self, uid, out, deadline=None):
        self.uid = uid
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = make_logger(self.out / "log.txt")
        self.deadline = cap_epoch() if deadline is None else deadline
        self.guard = None
        self.evals = 0.0
        self.evals_plan = 0.0
        self.t0 = time.time()
        self.resumed = any(self.out.glob("*_state.json")) or any(self.out.glob("*_X.npy"))
        cf = self.out / "counters.json"
        if cf.exists():
            c = read_json(cf)
            self.evals, self.evals_plan = c.get("evals", 0.0), c.get("evals_plan", 0.0)

    def start_guard(self):
        self.guard = power_guard(self.log)

    def check(self):
        """None, or the reason to stop at this checkpoint boundary."""
        if time.time() >= self.deadline:
            return "the wall cap"
        if self.guard is not None:
            try:
                if self.guard.wrap_up():
                    return "power warning"
            except Exception:  # noqa: BLE001
                pass
        return None

    def save_counters(self):
        write_json(self.out / "counters.json", dict(evals=self.evals, evals_plan=self.evals_plan))

    def save_x(self, tag, x, meta):
        np.save(self.out / f"{tag}_x.npy.tmp.npy", x)
        os.replace(self.out / f"{tag}_x.npy.tmp.npy", self.out / f"{tag}_x.npy")
        write_json(self.out / f"{tag}_state.json", meta)
        self.save_counters()

    def load_x(self, tag):
        sf = self.out / f"{tag}_state.json"
        xf = self.out / f"{tag}_x.npy"
        if sf.exists() and xf.exists():
            return np.load(xf, allow_pickle=False), read_json(sf)
        return None, None

    def done(self, tag):
        sf = self.out / f"{tag}_state.json"
        return sf.exists() and read_json(sf).get("finished", False)

    def end(self, d):
        d = dict(d)
        d.setdefault("id", self.uid)
        d["evals"] = self.evals
        d["evals_plan_unit"] = self.evals_plan
        d["wall_s_this_process"] = round(time.time() - self.t0, 1)
        if self.resumed:
            d["resumed"] = ("resumed from a checkpoint: the L-BFGS memory (and the reader's previous direction) is "
                            "lost at a resume, so the end is not bitwise that of an uninterrupted run")
        write_json(self.out / "end.json", d)
        self.log(f"END {d.get('end')} evals {self.evals:.3e}")
        return d


def not_run(uid, out, reason):
    d = dict(id=uid, end="NOT RUN", reason=reason, evals=0)
    write_json(Path(out) / "end.json", d)
    print(f"END NOT RUN: {reason}")
    return d


# ============================================================================= the L-BFGS driver
def lbfgs_run(fun, x0, cap, ctx, tag, nodes, chunk=LBFGS_CHUNK, maxcor=20, ftol=1e-18, gtol=1e-16,
              maxfun_factor=3, transform=None, save_every_s=600.0):
    """The chunk loop of M5.32 R26-2 (`lbfgs` there): L-BFGS-B in chunks of `chunk` iterations from the current
    iterate, memory `maxcor`, a chunk of fewer than 3 iterations (or one that the optimizer ends by its own
    tolerance) stops the run; the cap counts iterations. transform = (fwd, adj, ny): x = base + fwd(y), each chunk
    rebased at the current x (the preconditioned variables). Resumable from ctx/tag; checks the wall cap and the
    power hook every 25 iterations. Returns x and a record (verdict STOPPED, CAPPED or CUT)."""
    x, st = ctx.load_x(tag)
    if st is None:
        x = np.array(x0, float, copy=True)
        st = dict(done=0, nfev=0, chunks=[], finished=False)
    if st.get("finished"):
        return x, st
    verdict = "CAPPED"
    while st["done"] < cap:
        k = min(chunk, cap - st["done"])
        base = x.copy()
        box = dict(its=0, cut=None, x=None)
        if transform is None:
            f_eval = fun
            z0 = x
        else:
            fwd, adj, ny = transform

            def f_eval(y, base=base):
                f, g = fun(base + fwd(y))
                return f, adj(g)
            z0 = np.zeros(ny)

        def make_cb(box):
            def cb(intermediate_result):
                box["its"] += 1
                box["x"] = intermediate_result.x
                if box["its"] % 25 == 0:
                    why = ctx.check()
                    if why:
                        box["cut"] = why
                        raise StopIteration
            return cb
        cb = make_cb(box)

        nfev0 = [0]

        def counted(z):
            nfev0[0] += 1
            return f_eval(z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(counted, z0, jac=True, method="L-BFGS-B", callback=cb,
                           options=dict(maxcor=maxcor, maxiter=k, maxfun=maxfun_factor * k, ftol=ftol, gtol=gtol))
        z = np.asarray(res.x, float)
        x = z if transform is None else base + transform[0](z)
        its = int(res.nit)
        st["done"] += max(1, its)
        st["nfev"] += nfev0[0]
        ctx.evals += nfev0[0] * nodes
        ctx.evals_plan += 1.5 * max(1, its) * nodes
        st["chunks"].append(dict(done=st["done"], its=its, nfev=nfev0[0], f=float(res.fun), msg=str(res.message)))
        if box["cut"]:
            ctx.save_x(tag, x, st)
            raise Cut(box["cut"])
        ctx.save_x(tag, x, st)
        why = ctx.check()
        if why:
            raise Cut(why)
        if its < 3 or (its < k and res.success):
            verdict = "STOPPED"
            break
    st["verdict"] = verdict if st["done"] < cap or verdict == "STOPPED" else "CAPPED"
    st["finished"] = True
    ctx.save_x(tag, x, st)
    return x, st


# ============================================================================= IC: seeds, objective, preconditioner
def far_field(grid, delta):
    return TM.line_field(grid, delta, lambda r: np.full_like(r, delta / 2.0))


def seed_S(grid, delta, K, profile=None):
    """S: the R1 profile at R = 2 (r, b arrays) at K != 0, the closed form at K = 0; held nodes at b0."""
    if K == 0:
        bf = (lambda r: TM.closed_form_b(r, delta))
    else:
        r1, b1 = profile
        bf = (lambda r: np.interp(r, r1, b1, right=delta / 2.0))
    M = TM.line_field(grid, delta, bf)
    M[~grid.free] = far_field(grid, delta)[~grid.free]
    return M


def seed_U(grid, delta):
    return far_field(grid, delta)


class ICObjective:
    """the energy of IC in the raw variables of the stage; at a1 on a frozen-block base the 2 x 2 path works on the
    three pair entries directly (no 4 x 4 arrays), with the same numbers as the 4 x 4 path (selftest)."""

    def __init__(self, grid, cfg, stage, M_base, scale=1.0):
        self.grid, self.cfg, self.stage, self.M_base = grid, cfg, stage, M_base
        self.scale = scale
        self.nodes = grid.nodes
        self.fast = stage == "a1" and TM.block_ok(M_base, cfg)
        if self.fast:
            self.p = [M_base[..., 1, 1].copy(), M_base[..., 1, 2].copy(), M_base[..., 2, 2].copy()]

    def M(self, x):
        return TM.unpack(x, self.M_base, self.grid, self.stage)

    def _fill(self, x):
        nf = self.grid.nfree
        fr = self.grid.free
        for c in range(3):
            self.p[c][fr] = x[c * nf:(c + 1) * nf]
        ok = float(np.max(0.5 * (self.p[0] + self.p[2]) + np.sqrt(0.25 * (self.p[0] - self.p[2]) ** 2
                                                                   + self.p[1] ** 2))) < 1.0
        return ok

    def energy(self, x):
        if self.fast and self._fill(x):
            return TM.energy_block_p(*self.p, self.grid, self.cfg, need_grad=False)
        return TM.energy_any(self.M(x), self.grid, self.cfg, self.stage, need_grad=False)

    def energy_grad(self, x):
        if self.fast and self._fill(x):
            E, (g11, g12, g22) = TM.energy_block_p(*self.p, self.grid, self.cfg)
            fr = self.grid.free
            return E, np.concatenate([g11[fr], g12[fr], g22[fr]])
        E, G = TM.energy_any(self.M(x), self.grid, self.cfg, self.stage)
        return E, TM.grad_pack(G, self.grid, self.stage)

    def __call__(self, x):
        E, g = self.energy_grad(x)
        return E / self.scale, g / self.scale


def precond_transform(grid, stage, c, H=TM.H_PIN):
    """x_free(comp) = (A^(-1/2) y)[free] per component, A = OFF h^2 (2 c (-Delta_h) + 2 H) on the n x n square with
    zero beyond its edges (DST-I, orthonormal, its own inverse)."""
    n, h = grid.n, grid.h
    nc = TM.NCOMP[stage]
    p = np.arange(1, n + 1)
    s2 = np.sin(np.pi * p / (2.0 * (n + 1))) ** 2
    lap = (4.0 / h ** 2) * (s2[:, None] + s2[None, :])
    fr = grid.free
    nf = grid.nfree
    inv_sqrt = [1.0 / np.sqrt(TM.OFF[k] * h * h * (2.0 * c * lap + 2.0 * H)) for k in range(nc)]

    def apply(arr, k):
        return dstn(dstn(arr, type=1, norm="ortho") * inv_sqrt[k], type=1, norm="ortho")

    def fwd(y):
        y = y.reshape(nc, n, n)
        return np.concatenate([apply(y[k], k)[fr] for k in range(nc)])

    def adj(g):
        out = np.empty((nc, n, n))
        for k in range(nc):
            e = np.zeros((n, n))
            e[fr] = g[k * nf:(k + 1) * nf]
            out[k] = apply(e, k)
        return out.ravel()

    def inv_apply(r):
        """A^(-1) per component on the free nodes (embed, solve on the square, restrict): the Hessian reader's
        preconditioner in raw variables."""
        out = np.empty_like(r)
        for k in range(nc):
            e = np.zeros((n, n))
            e[fr] = r[k * nf:(k + 1) * nf]
            out[k * nf:(k + 1) * nf] = apply(apply(e, k), k)[fr]
        return out
    return fwd, adj, nc * n * n, inv_apply


def precond_c(cfg):
    """the stiffness of the preconditioner: K, or kappa delta at K = 0 (amendment 1 section III)."""
    return cfg["K"] if cfg["K"] != 0 else cfg["kappa"] * cfg["delta"]


# ============================================================================= reads on IC
def energy_points(M, grid, cfg):
    """per-cell (both branches, quartic + eigen, at the cell centers) and per-node (pin) energies inside R_d."""
    h = grid.h
    lam = np.linalg.eigvalsh(M)
    d = TM.d_target(cfg)
    ecell = np.zeros(grid.cell_in.shape)
    for br in ("fwd", "bwd"):
        o, a, b, sgn = TM._branch_slices(br)
        C = TM.comm((M[a] - M[o]) / h, (M[b] - M[o]) / h)
        ecell += 0.5 * cfg["kappa"] * h * h * np.einsum("...kl,...kl->...", C, C)
        lx, ly = lam[a] - lam[o], lam[b] - lam[o]
        ecell += 0.5 * cfg["K"] * np.sum(lx * lx + ly * ly, -1)
    ecell *= grid.cell_in
    enode = cfg["H"] * h * h * np.sum((lam - d) ** 2, -1) * grid.node_in
    return ecell, enode


def core_read(M, grid, cfg):
    """the energy centroid, v = the least b/b0 over the four nodes nearest it, the wall count (bonds whose angle 2 theta
    jumps by more than 150 degrees), the least gap of the nodal eigenvalues, Q and Delta_d over the free nodes."""
    ecell, enode = energy_points(M, grid, cfg)
    W = ecell.sum() + enode.sum()
    cx = (np.sum(ecell * grid.xc) + np.sum(enode * grid.X)) / W
    cy = (np.sum(ecell * grid.yc) + np.sum(enode * grid.Y)) / W
    dist = np.hypot(grid.X - cx, grid.Y - cy).ravel()
    near = np.argsort(dist)[:4]
    b = TM.half_gap(M).ravel()
    b0 = cfg["delta"] / 2.0
    v = float(np.min(b[near]) / b0)
    p11, p12, p22 = M[..., 1, 1], M[..., 1, 2], M[..., 2, 2]
    ang = np.arctan2(p12, 0.5 * (p11 - p22))
    walls = 0
    for ax in (0, 1):
        dA = np.diff(ang, axis=ax)
        dA = (dA + np.pi) % (2 * np.pi) - np.pi
        walls += int(np.sum(np.abs(dA) > np.deg2rad(150.0)))
    Q = TM.block_coupling(M)[grid.free]
    Dd = TM.slot_deviation(M, cfg)[grid.free]
    return dict(centroid=[float(cx), float(cy)], centroid_r=float(np.hypot(cx, cy)), v=v, walls=walls,
                least_gap=TM.least_gap(M), Q=float(Q.max()), Delta_d=float(Dd.max()))


def core_class(v, vS):
    if vS > 0.8:
        return "CORE NOT RESOLVED"
    return "MELTED" if v <= 0.5 * (vS + 1.0) else "UNMELTED"


# ============================================================================= kicks
def size_kick(Efun, x0, v, E0, target=KICK_EXCESS, tol=1e-3, max_eval=40):
    """the amplitude a with E(x0 + a v) - E0 = target E0 (within tol of the target), by a ratio iteration on the
    excess (quadratic at small a), doubling while the excess is not positive. Returns the last evaluated amplitude,
    its own excess, and the evaluations (the excess reached is printed and stored with every kick)."""
    nv = float(np.max(np.abs(v)))
    a = 1e-3 / max(nv, 1e-300)
    want = target * abs(E0)
    n = 0
    a_done, exc_done = None, None
    for _ in range(max_eval):
        exc = Efun(x0 + a * v) - E0
        n += 1
        a_done, exc_done = a, exc
        if exc <= 0:
            a *= 2.0
            continue
        if abs(exc / want - 1.0) <= tol:
            break
        a *= float(np.clip(np.sqrt(want / exc), 0.25, 4.0))
    print(f"kick: excess reached {exc_done / abs(E0):.6e} of the energy (target {target:g}) in {n} evaluations",
          flush=True)
    return a_done, float(exc_done), n


# ============================================================================= the Hessian reader
def hess_products(grad_fn, x, step=1e-6):
    """the product H v by central differences of the gradient, the largest change of a component = step."""
    def prod(v, st=step):
        eps = st / max(float(np.max(np.abs(v))), 1e-300)
        return (grad_fn(x + eps * v) - grad_fn(x - eps * v)) / (2.0 * eps)
    return prod


def smoothed_vectors(shape_fn, nvar, seed=6810, n=3):
    """three smoothed random vectors (generator 6810): white noise smoothed over three spacings by shape_fn."""
    rng = np.random.default_rng(seed)
    return [shape_fn(rng.normal(size=nvar)) for _ in range(n)]


def products_control(prod, Gd, vecs, maxdiag):
    """phi and nu (M5.64 amendment 4 section III (2)) on G-unit vectors at steps 1e-5, 1e-6, 1e-7; C9: phi <= 1e-5
    and nu <= 1e-5 of the end's largest diagonal (of G^-1/2 H G^-1/2)."""
    us = [v / np.sqrt(np.sum(Gd * v * v)) for v in vecs]
    Hv = {st: [prod(u, st) for u in us] for st in (1e-5, 1e-6, 1e-7)}
    R = {st: [float(u @ hv) for u, hv in zip(us, Hv[st])] for st in Hv}
    phi = 0.0
    for i in range(len(us)):
        phi = max(phi, abs(R[1e-6][i] - R[1e-5][i]), abs(R[1e-6][i] - R[1e-7][i]))
        for j in range(i + 1, len(us)):
            phi = max(phi, abs(float(us[i] @ Hv[1e-6][j]) - float(us[j] @ Hv[1e-6][i])))
    nu = max(float(np.sqrt(np.sum((Hv[1e-5][i] - Hv[1e-6][i]) ** 2 / Gd))) for i in range(len(us)))
    met = bool(phi <= 1e-5 * maxdiag and nu <= 1e-5 * maxdiag)
    return dict(phi=phi, nu=nu, maxdiag=maxdiag, C9_met=met, quotients={str(k): v for k, v in R.items()},
                products=3 * len(us))


def _orth_against(V, bases, AV=None, Abases=None, passes=2):
    """V minus its components along orthonormal bases (twice), the same combination applied to AV."""
    for _ in range(passes):
        for i, Bm in enumerate(bases):
            c = Bm.T @ V
            V -= Bm @ c
            if AV is not None:
                AV -= Abases[i] @ c
    return V, AV


def _qr_keep(V, AV=None, rtol=1e-10):
    """orthonormalize V by a thin SVD, V = U S Vt, keeping the directions with S above rtol of the largest:
    Q = U_k and, when the images AV are carried, A Q = AV Vt_k^T S_k^-1 (consistent for the kept directions)."""
    if V.shape[1] == 0:
        return V, AV
    U, sv, Vt = np.linalg.svd(V, full_matrices=False)
    keep = sv > rtol * max(float(sv[0]), 1e-300)
    Q = U[:, keep]
    if AV is not None:
        AV = (AV @ Vt[keep].T) / sv[keep]
    return Q, AV


def lean_lobpcg_step(apply_A, T, X, AX, P, AP, nreq):
    """one iteration of the block LOBPCG on the standard form: the Rayleigh-Ritz on [X, W, P] (W the preconditioned
    residual) as a generalized problem with the basis' own Gram matrix, so a loss of orthogonality in the basis does
    not corrupt the Ritz pairs; W and P are orthogonalized against the earlier blocks and orthonormalized twice; P is
    dropped when the Gram matrix is ill-conditioned. Returns the new X, AX, P, AP, the Ritz values, the products."""
    from scipy.linalg import eigh as geigh
    nx = np.sum(X * X, axis=0)
    lam = np.sum(X * AX, axis=0) / nx
    R = AX - X * lam
    W = R if T is None else T(R)
    del R
    for _ in range(2):
        W, _ = _orth_against(W, [X])
        W, _ = _qr_keep(W)
    AW = apply_A(W)
    nprod = W.shape[1]
    blocks, ablocks = [X, W], [AX, AW]
    if P is not None and P.shape[1] > 0:
        for _ in range(2):
            P, AP = _orth_against(P, [X, W], AP, [AX, AW])
            P, AP = _qr_keep(P, AP, rtol=1e-4)
        if P.shape[1] > 0:
            blocks.append(P)
            ablocks.append(AP)

    def rr(nb):
        sizes = [b.shape[1] for b in blocks[:nb]]
        off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        GA = np.zeros((off[-1], off[-1]))
        GB = np.zeros((off[-1], off[-1]))
        for i in range(nb):
            for j in range(nb):
                GA[off[i]:off[i + 1], off[j]:off[j + 1]] = blocks[i].T @ ablocks[j]
                GB[off[i]:off[i + 1], off[j]:off[j + 1]] = blocks[i].T @ blocks[j]
        GA = 0.5 * (GA + GA.T)
        GB = 0.5 * (GB + GB.T)
        eb = np.linalg.eigvalsh(GB)
        if eb[0] <= 1e-10 * eb[-1]:
            return None
        w, C = geigh(GA, GB)
        return w, C, off
    nb = len(blocks)
    out = rr(nb)
    while out is None and nb > 2:
        nb -= 1
        out = rr(nb)
    if out is None:
        out = rr(1)
        nb = 1
    w, C, off = out
    C = C[:, :nreq]
    blocks, ablocks = blocks[:nb], ablocks[:nb]

    def combo(bl, start):
        acc = bl[start] @ C[off[start]:off[start + 1]]
        for i in range(start + 1, nb):
            acc += bl[i] @ C[off[i]:off[i + 1]]
        return acc
    if nb > 1:
        Pn = combo(blocks, 1)
        APn = combo(ablocks, 1)
    else:
        Pn = APn = None
    del W, AW, P, AP
    Xn = X @ C[:off[1]]
    AXn = AX @ C[:off[1]]
    if Pn is not None:
        Xn += Pn
        AXn += APn
    return Xn, AXn, Pn, APn, w[:nreq], nprod


def lobpcg_read(prod, Gd, precond, nvar, ctx, tag, tau, seeds=(6811, 6812), block=12, nread=8, cap_iter=250,
                cap_prod=3000, chunk=25, nodes=1):
    """LOBPCG (a block method, Rayleigh-Ritz on the block, its preconditioned residual and the previous direction)
    on the standard form u = G^(1/2) m, two starts, the end rule every one of the lowest `nread` residuals at most tau
    (recomputed with fresh products every `chunk` iterations), the caps per start. precond: a function of a raw
    residual returning the raw correction, or None. Resumable per start from ctx/tag_<seed> (from its block X)."""
    gs = np.sqrt(Gd)
    out = {}
    for seed in seeds:
        stag = f"{tag}_{seed}"
        sf = ctx.out / f"{stag}.json"
        st = read_json(sf) if sf.exists() else None
        if st is not None and st.get("finished"):
            out[seed] = st
            continue
        xf = ctx.out / f"{stag}_X.npy"
        if st is not None and xf.exists():
            X = np.load(xf, allow_pickle=False)
        else:
            rng = np.random.default_rng(seed)
            X = rng.normal(size=(nvar, block))
            st = dict(iters=0, products=0, checks=[], finished=False, converged=False)
        cnt = dict(p=0)

        def apply_A(U):
            Y = np.empty_like(U)
            for k in range(U.shape[1]):
                Y[:, k] = prod(U[:, k] / gs) / gs
            cnt["p"] += U.shape[1]
            return Y
        def T_pre(Rm):
            for k in range(Rm.shape[1]):
                Rm[:, k] = precond(Rm[:, k] * gs) * gs
            return Rm
        T = None if precond is None else T_pre
        X, _ = _qr_keep(X)
        cnt["p"] = 0
        AX = apply_A(X)
        GA = X.T @ AX
        w, C = np.linalg.eigh(0.5 * (GA + GA.T))
        X, AX = X @ C, AX @ C
        P = AP = None
        st["products"] += cnt["p"]
        since = 0
        while True:
            if st["iters"] >= cap_iter or st["products"] + 2 * block > cap_prod:
                break
            cnt["p"] = 0
            X, AX, P, AP, w, npr = lean_lobpcg_step(apply_A, T, X, AX, P, AP, block)
            st["iters"] += 1
            st["products"] += cnt["p"]
            since += 1
            if since < chunk and st["iters"] < cap_iter and st["products"] + 2 * block <= cap_prod:
                continue
            since = 0
            # a restart: X re-orthonormalized, A X recomputed with fresh products (the carried images drop their
            # accumulated error), the Rayleigh-Ritz on X, the previous direction dropped; the residuals of the lowest
            # nread are read from these fresh products
            cnt["p"] = 0
            X, _ = _qr_keep(X)
            AX = apply_A(X)
            GA = X.T @ AX
            w, C = np.linalg.eigh(0.5 * (GA + GA.T))
            X, AX = X @ C, AX @ C
            P = AP = None
            Xn = X[:, :nread]
            AXr = AX[:, :nread]
            q = np.sum(Xn * AXr, axis=0)
            res = np.linalg.norm(AXr - Xn * q, axis=0)
            st["products"] += cnt["p"]
            st["checks"].append(dict(iters=st["iters"], products=st["products"], values=q.tolist(),
                                     residuals=res.tolist()))
            np.save(ctx.out / f"{stag}_X.tmp.npy", X)
            os.replace(ctx.out / f"{stag}_X.tmp.npy", xf)
            write_json(sf, st)
            ctx.save_counters()
            if np.all(res <= tau):
                st["converged"] = True
                break
            why = ctx.check()
            if why:
                raise Cut(why)
        if not st["checks"] or st["checks"][-1]["iters"] != st["iters"]:
            Xn = X[:, :nread] / np.linalg.norm(X[:, :nread], axis=0)
            cnt["p"] = 0
            AXr = apply_A(Xn)
            q = np.sum(Xn * AXr, axis=0)
            res = np.linalg.norm(AXr - Xn * q, axis=0)
            st["products"] += cnt["p"]
            st["checks"].append(dict(iters=st["iters"], products=st["products"], values=q.tolist(),
                                     residuals=res.tolist()))
            if np.all(res <= tau):
                st["converged"] = True
        ctx.evals += 2.0 * nodes * st["products"]
        ctx.evals_plan += 2.0 * nodes * st["products"]
        ctx.save_counters()
        st["finished"] = True
        st["capped"] = not st["converged"]
        last = st["checks"][-1]
        order = np.argsort(last["values"])
        st["values"] = [last["values"][i] for i in order]
        st["residuals"] = [last["residuals"][i] for i in order]
        Xn = X[:, :nread] / np.linalg.norm(X[:, :nread], axis=0)
        Xn = Xn[:, order]
        np.save(ctx.out / f"{stag}_vectors.npy", Xn / gs[:, None])  # raw-variable vectors, G-unit
        write_json(sf, st)
        out[seed] = st
    return out


def recompute_quotient(prod, Gd, u):
    """the Rayleigh quotient of a raw vector at steps 1e-6 and 1e-5 (fresh products)."""
    un = u / np.sqrt(np.sum(Gd * u * u))
    return float(un @ prod(un, 1e-6)), float(un @ prod(un, 1e-5))


def hessian_label(vecinfo, conv, phi, tau, C9_met, K, started=True, cut=False, capped=None):
    """the labels of section 4.4 (and amendment 1 section III at K = 0). vecinfo: per start, a list of dicts with
    q (recomputed quotient at 1e-6), cls, w_sub (weight in T_tw at K != 0, in T_sd at K = 0), and at K = 0
    off_w, off_q (the part off (10): its weight and its recomputed quotient). conv: per start, converged (bool).
    capped: per start, ended at its cap (default: not converged, as LOBPCG ends only at its end rule or its caps);
    a start not converged and not capped (the direct reader with a residual above tau) is test 7, not test 6."""
    if capped is None:
        capped = {k: not v for k, v in conv.items()}
    if not started:
        return "NOT RUN"
    if cut:
        return "CUT"
    if not C9_met:
        return "PRODUCTS NOT CONTROLLED"
    thr = -10.0 * phi
    allv = [v for s in vecinfo.values() for v in s]
    neg = [v for v in allv if v["q"] < thr]
    both = all(conv.values())
    if K != 0:
        if any(v["cls"] == "OTHER" for v in neg):
            return "NEGATIVE DIRECTION"
        if neg and both and all(v["cls"] == "FLAT" and v["w_sub"] >= 0.5 for v in neg):
            return "NEGATIVE ALONG THE TWIST ONLY"
    else:
        if any(v.get("off_w", 0.0) >= 0.1 and v.get("off_q", 0.0) < thr for v in allv):
            return "NEGATIVE DIRECTION"
        if neg and both and all(v["w_sub"] >= 0.5 for v in neg):
            return "NEGATIVE ALONG AREA-PRESERVING DIRECTIONS ONLY"
    if neg and all(v["cls"] in ("FLAT", "EXTERIOR ANGLE", "TRANSLATION-LIKE") for v in neg):
        return "NEGATIVE ALONG SOFT DIRECTIONS ONLY"
    lows = [min(s_["q"] for s_ in vecinfo[k]) for k in vecinfo if vecinfo[k]]
    if both and lows and max(lows) - min(lows) <= 2 * tau and min(lows) >= thr:
        return "NO NEGATIVE DIRECTION, CONVERGED"
    if (not both) and any(capped.values()) and not neg:
        return "NOT CONVERGED AT CAP"
    return "no label"


GATE_HESS = ("NO NEGATIVE DIRECTION, CONVERGED", "NEGATIVE ALONG THE TWIST ONLY",
             "NEGATIVE ALONG AREA-PRESERVING DIRECTIONS ONLY")


# ============================================================================= the units of IC
def hs_of(delta, K):
    if K != 0:
        return (0.2, 0.1, 0.05, 0.025, 0.0125) if delta == 0.03 else (0.1, 0.05, 0.025, 0.0125, 0.00625)
    return (0.30, 0.15, 0.075) if delta == 0.03 else (0.15, 0.075, 0.0375)


def c23_hs(delta, K):
    if K != 0:
        return (0.05, 0.0125)
    return (0.075,) if delta == 0.03 else (0.0375,)


def nodes_of(h):
    return TM.Grid(h).nodes


def kt(K):
    return "K0" if K == 0 else "Kf"


def r1_dep(delta):
    return f"R1i-Kf-d{delta:g}-R2-n1500"


def arm_id(K, delta, h, arm):
    return f"C1{'-0' if K == 0 else ''}-d{delta:g}-h{h:g}-{arm}"


def units():
    """the queue of IC: one unit per arm (S plain, S pre, S kick, U plain, U pre), CH1, C23 (a2, a3), CB, CH23."""
    U = []
    for K in (TM.SQRT10, 0.0):
        z = K == 0
        for delta in (0.03, 0.01):
            for h in hs_of(delta, K):
                n = nodes_of(h)
                mem = round(0.2 + n * 3.4e-6, 2)
                trim = 0 if z else (2 if (delta == 0.01 and h == 0.00625) else
                                    (8 if (delta == 0.03 and h == 0.0125) else None))
                dep_s = [] if z else [r1_dep(delta)]
                ids = {a: arm_id(K, delta, h, a) for a in ("Splain", "Spre", "Skick", "Uplain", "Upre")}
                per = (CAP_PLAIN + CONT_ITERS) * 1.5 * n
                U.append(dict(id=ids["Splain"], deps=dep_s, cls="pa_c1", cap_evals=per, trim_item=trim, mem_gb=mem))
                U.append(dict(id=ids["Spre"], deps=[ids["Splain"]], cls="pa_c1", cap_evals=(CAP_PRE + CONT_ITERS) * 1.5 * n,
                              trim_item=trim, mem_gb=mem))
                U.append(dict(id=ids["Skick"], deps=[ids["Splain"], ids["Spre"]], cls="pa_c1",
                              cap_evals=(CAP_KICK + CONT_ITERS) * 1.5 * n,
                              trim_item=0 if z else (trim if trim is not None and trim < 5 else 5), mem_gb=mem))
                U.append(dict(id=ids["Uplain"], deps=dep_s, cls="pa_c1", cap_evals=per, trim_item=trim, mem_gb=mem))
                U.append(dict(id=ids["Upre"], deps=[ids["Uplain"]], cls="pa_c1",
                              cap_evals=(CAP_PRE + CONT_ITERS) * 1.5 * n, trim_item=trim, mem_gb=mem))
                U.append(dict(id=f"CH1{'-0' if z else ''}-d{delta:g}-h{h:g}", deps=list(ids.values()), cls="pa_c1",
                              cap_evals=n * (2 * 3000 * 2 + 2 * (4 * 3 + 9 + 64)), trim_item=trim,
                              mem_gb=round(0.4 + n * 3.3e-6, 2)))
            for h in c23_hs(delta, K):
                n = nodes_of(h)
                trim = 0 if z else (1 if h == 0.0125 else None)
                src = arm_id(K, delta, h, "Splain")
                cb = f"CB{'-0' if z else ''}-d{delta:g}-h{h:g}"
                U.append(dict(id=cb, deps=[src], cls="pa_c1", cap_evals=(CAP_PRE + CONT_ITERS) * 1.5 * n, trim_item=trim,
                              mem_gb=round(0.2 + n * 3.4e-6, 2)))
                for stg in ("a2", "a3"):
                    cid = f"C23{'-0' if z else ''}-{stg}-d{delta:g}-h{h:g}"
                    U.append(dict(id=cid, deps=[src], cls="pa_c23", cap_evals=(CAP_PRE + CONT_ITERS) * 1.5 * n,
                                  trim_item=trim, mem_gb=round(0.2 + n * 1.25e-5, 2)))
                    U.append(dict(id=f"CH23{'-0' if z else ''}-{stg}-d{delta:g}-h{h:g}", deps=[cid], cls="pa_c23",
                                  cap_evals=n * (2 * 3000 * 2 + 2 * (4 * TM.NCOMP[stg] + 9 + 64)), trim_item=trim,
                                  mem_gb=round(0.4 + n * 1.35e-5, 2)))
    for u in U:
        u["part"] = "a"
        u["argv"] = ["--row", u["id"], "--out", f"../checkpoints/m5_68/rows/{u['id']}"]
    return U


def parse_unit(uid):
    """the parameters of a unit from its id."""
    z = "-0-" in uid or uid.endswith("-0")
    parts = uid.split("-")
    d = {}
    for p in parts:
        if p.startswith("d") and p[1:2].isdigit():
            d["delta"] = float(p[1:])
        elif p.startswith("h") and p[1:2].isdigit():
            d["h"] = float(p[1:])
        elif p in ("a2", "a3"):
            d["stage"] = p
        elif p in ("Splain", "Spre", "Skick", "Uplain", "Upre"):
            d["arm"] = p
    d["K"] = 0.0 if z else TM.SQRT10
    d["kind"] = parts[0]
    return d


# ============================================================================= the C1 arms
def r1_profile(delta):
    e = end_of(r1_dep(delta))
    if e is None or e.get("end") not in ("CONVERGED", "CAPPED"):
        return None, e
    Z = np.load(ROWS_DIR / r1_dep(delta) / "profile.npz", allow_pickle=False)
    return (Z["r"], Z["b"]), e


def make_grid_cfg(p):
    grid = TM.Grid(p["h"])
    cfg = TM.cfg_i(p["delta"], "0" if p["K"] == 0 else "f")
    return grid, cfg


def seeds_for(p, grid, ctx=None):
    prof = None
    if p["K"] != 0:
        prof, e = r1_profile(p["delta"])
        if prof is None:
            return None, None, f"the R1-i row at R = 2 has no usable end ({None if e is None else e.get('end')})"
    MS = seed_S(grid, p["delta"], p["K"], prof)
    MU = seed_U(grid, p["delta"])
    if prof is not None:
        MU[~grid.free] = MS[~grid.free]
    return MS, MU, None


def continuation(obj, x, ctx, tag, vS, cfg, grid):
    """1000 more plain L-BFGS iterations; CONVERGED if the energy moves by at most 1e-6 relative and the core class
    is unchanged."""
    E1 = obj.energy(x)
    c1 = core_read(obj.M(x), grid, cfg)
    x2, st = lbfgs_run(obj, x, CONT_ITERS, ctx, tag, obj.nodes)
    E2 = obj.energy(x2)
    c2 = core_read(obj.M(x2), grid, cfg)
    k1, k2 = core_class(c1["v"], vS), core_class(c2["v"], vS)
    rel = abs(E2 - E1) / abs(E1)
    word = "CONVERGED" if (rel <= CONT_TOL and k1 == k2) else "FALLING"
    return x2, dict(E_before=E1, E_after=E2, rel_change=rel, class_before=k1, class_after=k2, word=word,
                    iterations=st["done"])


def run_arm(uid, out):
    p = parse_unit(uid)
    ctx = RowCtx(uid, out)
    if time.time() >= ctx.deadline and not any(ctx.out.glob("*_state.json")):
        return ctx.end(dict(end="CUT", reason="not started before the wall cap"))
    grid, cfg = make_grid_cfg(p)
    MS, MU, why = seeds_for(p, grid)
    if MS is None:
        return not_run(uid, out, why)
    ctx.start_guard()
    vS = core_read(MS, grid, cfg)["v"]
    arm = p["arm"]
    c = precond_c(cfg)
    stage = "a1"
    # the start of the arm
    if arm in ("Splain", "Uplain"):
        M0 = MS if arm == "Splain" else MU
        start_info = dict(start="seed S" if arm == "Splain" else "seed U")
    elif arm in ("Spre", "Upre"):
        src = arm_id(p["K"], p["delta"], p["h"], "Splain" if arm == "Spre" else "Uplain")
        e = end_of(src)
        if e is None or e.get("end") in ("CUT", "NOT RUN", "ABNORMAL"):
            return not_run(uid, out, f"its plain arm {src} ended {None if e is None else e.get('end')}")
        M0 = np.load(ROWS_DIR / src / "end_field.npy", allow_pickle=False)
        start_info = dict(start=f"the end of {src}")
    else:  # Skick: from the lower end of the plain and preconditioned S arms
        cands = []
        for a in ("Splain", "Spre"):
            s_id = arm_id(p["K"], p["delta"], p["h"], a)
            e = end_of(s_id)
            if e is not None and e.get("end") in ("CONVERGED", "FALLING"):
                cands.append((e["E"], s_id))
        if not cands:
            return not_run(uid, out, "no S arm ended with a field")
        cands.sort()
        M0 = np.load(ROWS_DIR / cands[0][1] / "end_field.npy", allow_pickle=False)
        start_info = dict(start=f"the lower end, {cands[0][1]}", candidates=cands)
    E_seed = TM.energy_any(M0, grid, cfg, stage, need_grad=False)
    obj = ICObjective(grid, cfg, stage, M0, scale=abs(E_seed))
    x0 = TM.pack(M0, grid, stage)
    rec = dict(id=uid, params=p, h=grid.h, n=grid.n, nodes=grid.nodes, nfree=grid.nfree, vS=vS, E_start=E_seed,
               **start_info)
    try:
        if arm == "Skick":
            if not ctx.done("kick"):
                fp = TM.flat_tangents(M0, grid, stage, cfg["K"])
                rng = np.random.default_rng(6802)
                v = rng.normal(size=x0.size)
                v = v - fp.project(v)
                a, exc, ne = size_kick(obj.energy, x0, v, E_seed)
                ctx.evals += ne * grid.nodes
                xk = x0 + a * v
                ctx.save_x("kick", xk, dict(finished=True, amplitude=a, excess_rel=exc / E_seed, evals=ne,
                                            overlap_flat=fp.max_cos(v)))
            xk, kst = ctx.load_x("kick")
            rec["kick"] = kst
            x0 = xk
        pre = arm in ("Spre", "Upre", "Skick")
        cap = CAP_KICK if arm == "Skick" else (CAP_PRE if pre else CAP_PLAIN)
        tr = None
        if pre:
            fwd, adj, ny, _ = precond_transform(grid, stage, c)
            tr = (fwd, adj, ny)
        x1, st = lbfgs_run(obj, x0, cap, ctx, "arm", grid.nodes, transform=tr)
        rec["arm"] = dict(iterations=st["done"], verdict=st["verdict"], nfev=st["nfev"], optimizer="preconditioned"
                          if pre else "plain", E_arm_end=obj.energy(x1))
        x2, cont = continuation(obj, x1, ctx, "cont", vS, cfg, grid)
        rec["continuation"] = cont
    except Cut as e:
        return ctx.end(dict(rec, end="CUT", reason=f"{e.why}; state saved"))
    M2 = obj.M(x2)
    np.save(ctx.out / "end_field.npy", M2)
    E, parts = TM.energy_any(M2, grid, cfg, stage, need_grad=False, parts=True)
    cr = core_read(M2, grid, cfg)
    rec.update(end=cont["word"], E=E, parts=parts, core=cr, core_class=core_class(cr["v"], vS),
               optimizer=rec["arm"]["optimizer"], bound4=TM.bound4(cfg["delta"]),
               E_over_bound=E / TM.bound4(cfg["delta"]),
               E_closed_form_same_grid=TM.energy_i(seed_S(grid, p["delta"], 0.0), grid, cfg, need_grad=False))
    return ctx.end(rec)


def run_c23(uid, out):
    """C23 (stage a2 or a3, the new components kicked) and CB (the in-block reference), from the plain S end."""
    p = parse_unit(uid)
    is_cb = p["kind"] == "CB"
    ctx = RowCtx(uid, out)
    if time.time() >= ctx.deadline and not any(ctx.out.glob("*_state.json")):
        return ctx.end(dict(end="CUT", reason="not started before the wall cap"))
    grid, cfg = make_grid_cfg(p)
    src = arm_id(p["K"], p["delta"], p["h"], "Splain")
    e = end_of(src)
    if e is None or e.get("end") not in ("CONVERGED", "FALLING"):
        return not_run(uid, out, f"the plain S arm {src} ended {None if e is None else e.get('end')}")
    ctx.start_guard()
    M0 = np.load(ROWS_DIR / src / "end_field.npy", allow_pickle=False)
    vS = e["vS"]
    stage = "a1" if is_cb else p["stage"]
    E_start = TM.energy_i(M0, grid, cfg, need_grad=False)
    obj = ICObjective(grid, cfg, stage, M0, scale=abs(E_start))
    x0 = TM.pack(M0, grid, stage)
    rec = dict(id=uid, params=p, stage=stage, h=grid.h, nodes=grid.nodes, start=f"the end of {src}", E_start=E_start,
               vS=vS)
    try:
        if not is_cb:
            if not ctx.done("kick"):
                fp = TM.flat_tangents(M0, grid, stage, cfg["K"])
                rng = np.random.default_rng(6803)
                v = rng.normal(size=x0.size)
                v[:3 * grid.nfree] = 0.0  # the new components only
                v = v - fp.project(v)
                a, exc, ne = size_kick(obj.energy, x0, v, E_start)
                ctx.evals += ne * grid.nodes
                Mk = obj.M(x0 + a * v)
                ctx.save_x("kick", x0 + a * v, dict(finished=True, amplitude=a, excess_rel=exc / E_start, evals=ne,
                                                    overlap_flat=fp.max_cos(v),
                                                    Q0=float(TM.block_coupling(Mk)[grid.free].max()),
                                                    Dd0=float(TM.slot_deviation(Mk, cfg)[grid.free].max())))
            x0, kst = ctx.load_x("kick")
            rec["kick"] = kst
        fwd, adj, ny, _ = precond_transform(grid, stage, precond_c(cfg))
        x1, st = lbfgs_run(obj, x0, CAP_PRE, ctx, "arm", grid.nodes, transform=(fwd, adj, ny))
        rec["arm"] = dict(iterations=st["done"], verdict=st["verdict"], nfev=st["nfev"], optimizer="preconditioned")
        x2, cont = continuation(obj, x1, ctx, "cont", vS, cfg, grid)
        rec["continuation"] = cont
    except Cut as ex:
        return ctx.end(dict(rec, end="CUT", reason=f"{ex.why}; state saved"))
    M2 = obj.M(x2)
    np.save(ctx.out / "end_field.npy", M2)
    E, parts = TM.energy_i(M2, grid, cfg, need_grad=False, parts=True)
    cr = core_read(M2, grid, cfg)
    rec.update(end=cont["word"], E=E, parts=parts, core=cr, Q=cr["Q"], Delta_d=cr["Delta_d"])
    return ctx.end(rec)


# ============================================================================= the Hessian rows of IC
def ic_classes(M, grid, cfg, stage, K, Gd):
    """the class machinery of an IC end: the flat projector, the sub-projector of test 4a, the translations, rho_0.9."""
    fp = TM.flat_tangents(M, grid, stage, K)
    sub = TM.flat_tangents(M, grid, stage, K, mode="sd" if K == 0 else "tw")
    tx = TM.tangent_vec(TM.centered_diff(M, grid.h, 0), grid, stage)
    ty = TM.tangent_vec(TM.centered_diff(M, grid.h, 1), grid, stage)
    import scipy.sparse as sp
    tp = TM.FlatProjector(sp.csc_matrix(np.column_stack([tx, ty])), Gd)
    b = TM.half_gap(M)
    k = np.floor(grid.rho / grid.h).astype(int)
    r9 = None
    for kk in range(int(k.max()) + 1):
        sel = k == kk
        if sel.any() and np.mean(b[sel]) >= 0.9 * cfg["delta"] / 2:
            r9 = kk * grid.h
            break
    tpair = TM.comm(TM.J_PAIR, M)
    return dict(fp=fp, sub=sub, tp=tp, rho09=r9 if r9 is not None else float("inf"), tpair=tpair)


def classify(u, info, grid, stage, Gd, ext_mask):
    """FLAT (weight in the span at least 0.5), EXTERIOR ANGLE (at least half the weight beyond rho_0.9 in the angle
    components), TRANSLATION-LIKE (IC, overlap with the translations at least 0.5), OTHER; first that holds."""
    wf = info["fp"].weight(u)
    if wf >= 0.5:
        return "FLAT", wf
    nc = TM.NCOMP[stage]
    t = info["tang_vec"]
    tn = info["tang_norm2"]
    U = u.reshape(nc, -1)
    T = t.reshape(nc, -1)
    w = Gd.reshape(nc, -1)
    proj = np.sum(w * U * T, axis=0)
    ang_w = np.where(tn > 0, proj * proj / np.where(tn > 0, tn, 1.0), 0.0)
    tot = float(np.sum(Gd * u * u))
    if float(np.sum(ang_w[ext_mask])) >= 0.5 * tot:
        return "EXTERIOR ANGLE", wf
    if info.get("tp") is not None and info["tp"].weight(u) >= 0.5:
        return "TRANSLATION-LIKE", wf
    return "OTHER", wf


def read_vectors(prod, Gd, ctx, tag, reads, info, grid, stage, K, ext_mask, extra=None):
    """per start: the recomputed quotient, class, sub-span weight and, at K = 0, the part off (10)."""
    vecinfo, conv = {}, {}
    for seed, st in reads.items():
        V = np.load(ctx.out / f"{tag}_{seed}_vectors.npy", allow_pickle=False)
        lst = []
        for k in range(V.shape[1]):
            u = V[:, k]
            q6, q5 = recompute_quotient(prod, Gd, u)
            cls, wf = classify(u, info, grid, stage, Gd, ext_mask)
            d = dict(q=q6, q_1e5=q5, cls=cls, w_flat=wf, w_sub=info["sub"].weight(u), value=st["values"][k],
                     residual=st["residuals"][k])
            if K == 0:
                uo = u - info["fp"].project(u)
                ow = float(np.sum(Gd * uo * uo) / np.sum(Gd * u * u))
                d["off_w"] = ow
                d["off_q"] = recompute_quotient(prod, Gd, uo)[0] if ow > 1e-14 else 0.0
            if extra is not None:
                d.update(extra(u))
            lst.append(d)
            ctx.evals += 2 * 2 * grid.nodes
        vecinfo[seed] = lst
        conv[seed] = bool(st.get("converged"))
    return vecinfo, conv


def ic_diag(grad_fn, x, grid, stage, Gd):
    """the diagonal of H by colored products (period 2 in x and y, per component): 4 x ncomp products."""
    nc = TM.NCOMP[stage]
    nf = grid.nfree
    idx = grid.fidx
    col = (idx[:, 0] % 2) * 2 + (idx[:, 1] % 2)
    prod = hess_products(grad_fn, x)
    diag = np.zeros(nc * nf)
    for c in range(nc):
        for cc in range(4):
            v = np.zeros(nc * nf)
            sel = np.where(col == cc)[0]
            v[c * nf + sel] = 1.0
            hv = prod(v)
            diag[c * nf + sel] = hv[c * nf + sel]
    return diag, 4 * nc


def ic_smooth_fn(grid, stage):
    nc = TM.NCOMP[stage]
    nf = grid.nfree

    def f(w):
        out = np.empty(nc * nf)
        for c in range(nc):
            e = np.zeros((grid.n, grid.n))
            e[grid.free] = w[c * nf:(c + 1) * nf]
            out[c * nf:(c + 1) * nf] = gaussian_filter(e, 3.0)[grid.free]
        return out
    return f


def run_hessian_ic(uid, out, precond_override=None, M_override=None, grid_override=None, cfg_override=None,
                   stage_override=None, cap_iter=250, cap_prod=3000, ctx=None):
    """CH1 (the lowest MELTED end of each (delta, h)) and CH23 (the end of its C23 row)."""
    p = parse_unit(uid) if M_override is None else dict(K=cfg_override["K"])
    ctx = ctx or RowCtx(uid, out)
    if M_override is None:
        if time.time() >= ctx.deadline and not (ctx.out / "pick.json").exists():
            return ctx.end(dict(end="CUT", reason="not started before the wall cap"))
        grid, cfg = make_grid_cfg(p)
        if p["kind"].startswith("CH1"):
            ends = []
            for a in ("Splain", "Spre", "Skick", "Uplain", "Upre"):
                aid = arm_id(p["K"], p["delta"], p["h"], a)
                e = end_of(aid)
                if e is not None and e.get("end") in ("CONVERGED", "FALLING"):
                    ends.append((e["E"], aid, e["core_class"]))
            melted = sorted([x for x in ends if x[2] == "MELTED"])
            if not melted:
                return not_run(uid, out, "no MELTED end at this (delta, h)")
            src = melted[0][1]
            stage = "a1"
        else:
            src = f"C23{'-0' if p['K'] == 0 else ''}-{p['stage']}-d{p['delta']:g}-h{p['h']:g}"
            e = end_of(src)
            if e is None or e.get("end") not in ("CONVERGED", "FALLING"):
                return not_run(uid, out, f"{src} ended {None if e is None else e.get('end')}")
            stage = p["stage"]
        M = np.load(ROWS_DIR / src / "end_field.npy", allow_pickle=False)
        write_json(ctx.out / "pick.json", dict(source=src))
        # the preconditioner at K = 0: a constant (none), or the second try of C10-0 (2 kappa delta (-Delta) + 2H)
        if p["K"] == 0:
            c10 = CTRL_DIR / "C10-0" / "result.json"
            use = None
            if c10.exists():
                r = read_json(c10)
                use = r.get("preconditioner_used")
            precond_override = use or "none"
    else:
        grid, cfg, stage, M, src = grid_override, cfg_override, stage_override, M_override, "synthetic"
    ctx.start_guard()
    obj = ICObjective(grid, cfg, stage, M)
    x = TM.pack(M, grid, stage)
    Gd = TM.metric_diag(grid, stage)

    def grad_fn(xx):
        return obj.energy_grad(xx)[1]
    prod = hess_products(grad_fn, x)
    nvar = x.size
    rec = dict(id=uid, source=src, stage=stage, h=grid.h, nodes=grid.nodes, nvar=nvar)
    try:
        g = grad_fn(x)
        rec["grad_G_inv_norm"] = float(np.sqrt(np.sum(g * g / Gd)))
        dg, ndp = ic_diag(grad_fn, x, grid, stage, Gd)
        maxdiag = float(np.max(dg / Gd))
        sm = smoothed_vectors(ic_smooth_fn(grid, stage), nvar)
        pc = products_control(prod, Gd, sm, maxdiag)
        ctx.evals += 2 * grid.nodes * (ndp + pc["products"])
        rec["products_control"] = pc
        tau = 20.0 * pc["nu"]
        rec["tau"] = tau
        mode = precond_override or "plan"
        if mode == "none":
            pre = None
        else:
            cc = precond_c(cfg) if (cfg["K"] == 0 and mode != "plan") else cfg["K"]
            if cfg["K"] == 0 and mode == "plan":
                pre = None
            else:
                inv = precond_transform(grid, stage, cc)[3]
                pre = inv
        rec["preconditioner"] = mode
        reads = lobpcg_read(prod, Gd, pre, nvar, ctx, "lob", tau, cap_iter=cap_iter, cap_prod=cap_prod,
                            nodes=grid.nodes)
        info = ic_classes(M, grid, cfg, stage, cfg["K"], Gd)
        info["tang_vec"] = TM.tangent_vec(info["tpair"], grid, stage)
        info["tang_norm2"] = np.sum(Gd.reshape(TM.NCOMP[stage], -1) * info["tang_vec"].reshape(TM.NCOMP[stage], -1)
                                    ** 2, axis=0)
        ext = (grid.rho[grid.free] > info["rho09"])

        ext_all = np.tile(ext, TM.NCOMP[stage])

        def extra(u):
            un = u / np.sqrt(np.sum(Gd * u * u))
            return dict(o_tx_ty=info["tp"].weight(u), g_dot_v=float(g @ un),
                        weight_beyond_rho09=float(np.sum((Gd * un * un)[ext_all])))
        vecinfo, conv = read_vectors(prod, Gd, ctx, "lob", reads, info, grid, stage, cfg["K"], ext, extra)
        label = hessian_label(vecinfo, conv, pc["phi"], tau, pc["C9_met"], cfg["K"])
        rec.update(end="READ", label=label, vectors={str(k): v for k, v in vecinfo.items()},
                   converged={str(k): v for k, v in conv.items()},
                   starts={str(k): dict(iters=v["iters"], products=v["products"], values=v["values"],
                                        residuals=v["residuals"]) for k, v in reads.items()},
                   rho09=info["rho09"], phi=pc["phi"], nu=pc["nu"])
    except Cut as ex:
        return ctx.end(dict(rec, end="CUT", label="CUT", reason=f"{ex.why}; state saved"))
    return ctx.end(rec)


# ============================================================================= the row dispatcher
def run_row(uid, out):
    kind = uid.split("-")[0]
    if kind == "C1":
        return run_arm(uid, out)
    if kind in ("C23", "CB"):
        return run_c23(uid, out)
    if kind in ("CH1", "CH23"):
        return run_hessian_ic(uid, out)
    sys.exit(f"unknown unit {uid}")


# ============================================================================= timing
def timing(cls, outfile):
    """the items of the timing unit: 200 iterations of the C1 S chain at delta 0.01, h 0.00625 (pa_c1) or of a C23 row
    at delta 0.01, h 0.0125 (pa_c23); the seed is the closed form (the R1 row has not run), the state is discarded,
    nothing but wall time and counts is kept."""
    if cls == "pa_c1":
        h, stage = 0.00625, "a1"
    elif cls == "pa_c23":
        h, stage = 0.0125, "a3"
    else:
        sys.exit(f"unknown timing class {cls}")
    grid = TM.Grid(h)
    cfg = TM.cfg_i(0.01, "f")
    M = seed_S(grid, 0.01, 0.0)
    if stage == "a3":
        rng = np.random.default_rng(1)
        P = TM.sym(rng.normal(size=M.shape)) * 1e-4
        P[~grid.free] = 0.0
        M = M + P
    obj = ICObjective(grid, cfg, stage, M, scale=1.0)
    x0 = TM.pack(M, grid, stage)
    E0 = obj.energy(x0)
    obj.scale = abs(E0)
    cnt = dict(f=0)

    def f(x):
        cnt["f"] += 1
        return obj(x)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = minimize(f, x0, jac=True, method="L-BFGS-B",
                       options=dict(maxcor=20, maxiter=200, maxfun=10000, ftol=0.0, gtol=0.0))
    wall = time.time() - t0
    its = int(res.nit)
    d = dict(cls=cls, nodes=grid.nodes, iterations=its, evals=1.5 * its * grid.nodes,
             function_evaluations=cnt["f"], wall_s=wall)
    write_json(outfile, d)
    print(json.dumps(d))
    return d


# ============================================================================= controls
def _ctrl_write(out, d):
    write_json(Path(out) / "result.json", d)
    return d


def synthetic_ctx(out, tag):
    o = Path(out) / tag
    o.mkdir(parents=True, exist_ok=True)
    for f in o.glob("*"):
        if f.is_file():
            f.unlink()
    return RowCtx(tag, o, deadline=float("inf"))


def dense_hessian(grad_fn, x, step=1e-6):
    n = x.size
    Hm = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        eps = step
        Hm[:, i] = (grad_fn(x + eps * e) - grad_fn(x - eps * e)) / (2 * eps)
    return 0.5 * (Hm + Hm.T)


def c10_case(out, tag, grid, cfg, M, stage, mode, cap_iter, nread=5):
    """the reader against a matrix built column by column: the lowest five of both starts against the dense solve."""
    from scipy.linalg import eigh
    ctx = synthetic_ctx(out, tag)
    rec = run_hessian_ic(tag, ctx.out, precond_override=mode, M_override=M, grid_override=grid, cfg_override=cfg,
                         stage_override=stage, cap_iter=cap_iter, cap_prod=3000, ctx=ctx)
    obj = ICObjective(grid, cfg, stage, M)
    x = TM.pack(M, grid, stage)
    Gd = TM.metric_diag(grid, stage)
    Hm = dense_hessian(lambda xx: obj.energy_grad(xx)[1], x)
    w = eigh(Hm, np.diag(Gd), eigvals_only=True)
    maxdiag = float(np.max(np.diag(Hm) / Gd))
    errs = []
    for s in rec.get("starts", {}).values():
        vals = np.sort(np.array(s["values"]))[:nread]
        errs.append(float(np.max(np.abs(vals - w[:nread]))))
    reader_lowest = min(min(s["values"]) for s in rec.get("starts", {}).values()) if rec.get("starts") else None
    return dict(label=rec.get("label"), dense_lowest=w[:8].tolist(), reader_lowest=reader_lowest, errors=errs,
                maxdiag=maxdiag,
                rel_errors=[e / maxdiag for e in errs], phi=rec.get("phi"),
                converged=rec.get("converged"), n_zero_dense=int(np.sum(np.abs(w) <= 10 * (rec.get("phi") or 0))),
                starts={k: dict(iters=v["iters"]) for k, v in rec.get("starts", {}).items()})


def control_C10(out, try_n=1, K0=False):
    """the reader against a dense matrix: IC at h = 0.2 (sqrt(10)) on the vacuum and the unrelaxed S seed; at K = 0 in
    addition IC at eta = 1.2 and 0.6 (delta = 1 units, R_d = 2/sqrt(0.03)). Bar: the lowest five of both starts within
    1e-6 (of the largest diagonal) of the dense solve, the vacuum's angle family read as zero within 10 phi, no
    negative value. Failing: no preconditioner at 400 iterations (sqrt(10)); the reader stopped at 10 iterations
    (K = 0). The polar part of C10 is in m5_68_radial."""
    import m5_68_radial as RAD
    res = {}
    ok = True
    if not K0:
        grid = TM.Grid(0.2)
        cfg = TM.cfg_i(0.03, "f")
        prof = RAD.profile_R2(0.03, TM.SQRT10)
        for kind in ("vacuum", "S"):
            if kind == "vacuum":
                M = TM.line_field(grid, 0.03, lambda r: np.full_like(r, 0.015), winding=0.0)
            else:
                M = seed_S(grid, 0.03, TM.SQRT10, prof)
            r = c10_case(out, f"c10_{kind}", grid, cfg, M, "a1", "plan", 250)
            r_bad = c10_case(out, f"c10_{kind}_fail", grid, cfg, M, "a1", "none", 400)
            good = all(e <= 1e-6 * r["maxdiag"] for e in r["errors"]) and len(r["errors"]) == 2
            if kind == "vacuum":
                good = good and r["reader_lowest"] is not None and r["reader_lowest"] >= -10 * (r["phi"] or 0)
            res[kind] = dict(read=r, fail=r_bad, met=good,
                             fail_fails=not all(e <= 1e-6 * r_bad["maxdiag"] for e in r_bad["errors"]))
            ok = ok and good
        poles = RAD.control_C10_polar(out, try_n)
        res["polar"] = poles
        ok = ok and poles["met"]
        # the control is unmet when any case is unmet, so its failing input fails when it fails any case
        fail_ok = any(res[k]["fail_fails"] for k in ("vacuum", "S")) or poles["fail_input_fails"]
        d = dict(id="C10", met=bool(ok), **{"try": try_n}, cases=res, fail_input="no preconditioner, 400 iterations",
                 fail_input_fails=bool(fail_ok))
        return _ctrl_write(out, d)
    sc = np.sqrt(0.03)
    used = "none" if try_n == 1 else "c_kappa_delta"
    for eta in (1.2, 0.6):
        grid = TM.Grid(eta, Rd=2.0 / sc, half=2.1 / sc)
        cfg = TM.cfg_i(1.0, "0")
        for kind in ("vacuum", "S"):
            if kind == "vacuum":
                M = TM.line_field(grid, 1.0, lambda r: np.full_like(r, 0.5), winding=0.0)
            else:
                M = seed_S(grid, 1.0, 0.0)
            r = c10_case(out, f"c10_0_{kind}_{eta}", grid, cfg, M, "a1", used, 250)
            r_bad = c10_case(out, f"c10_0_{kind}_{eta}_fail", grid, cfg, M, "a1", used, 10)
            good = all(e <= 1e-6 * r["maxdiag"] for e in r["errors"]) and len(r["errors"]) == 2
            if kind == "vacuum":
                good = good and r["reader_lowest"] is not None and r["reader_lowest"] >= -10 * (r["phi"] or 0)
            res[f"{kind}_eta{eta}"] = dict(read=r, fail=r_bad, met=good,
                                           fail_fails=not all(e <= 1e-6 * r_bad["maxdiag"] for e in r_bad["errors"]))
            ok = ok and good
    d = dict(id="C10-0", met=bool(ok), **{"try": try_n}, cases=res, preconditioner_used=used,
             fail_input="the reader stopped at 10 iterations",
             fail_input_fails=bool(any(v["fail_fails"] for v in res.values())))
    return _ctrl_write(out, d)


def control_C9(out, try_n=1):
    """the products' control on synthetic ends (the S seed on IC at h = 0.2): phi <= 1e-5 and nu <= 1e-5 of the largest
    diagonal at the plan's step; failing: a step of 1e-2. Within the rows the same control runs on each end."""
    import m5_68_radial as RAD
    grid = TM.Grid(0.2)
    cfg = TM.cfg_i(0.03, "f")
    M = seed_S(grid, 0.03, TM.SQRT10, RAD.profile_R2(0.03, TM.SQRT10))
    obj = ICObjective(grid, cfg, "a1", M)
    x = TM.pack(M, grid, "a1")
    Gd = TM.metric_diag(grid, "a1")

    def gf(xx):
        return obj.energy_grad(xx)[1]
    dg, _ = ic_diag(gf, x, grid, "a1", Gd)
    md = float(np.max(dg / Gd))
    sm = smoothed_vectors(ic_smooth_fn(grid, "a1"), x.size)
    good = products_control(hess_products(gf, x), Gd, sm, md)

    def prod_bad(v, st=1e-6):
        return hess_products(gf, x, 1e-2)(v, st * 1e4)
    bad = products_control(prod_bad, Gd, sm, md)
    pol = RAD.control_C9_polar()
    d = dict(id="C9", met=bool(good["C9_met"] and pol["met"]), **{"try": try_n}, ic=good, ic_fail=bad, polar=pol,
             fail_input="a step of 1e-2", fail_input_fails=bool((not bad["C9_met"]) and pol["fail_input_fails"]))
    return _ctrl_write(out, d)


def control_C11(out, try_n=1, _dev_iters=None):
    """the reader on a known saddle: R26-2's block strand of action (ii) at delta 0.03, h 1, L 48, relaxed by its own
    plain L-BFGS (m5_32_r26_2_ladder.py unchanged, its arrays redirected to this control's folder); a value below
    -10 phi inside the block sector (record: -2.6e-3). Failing: the reader restricted to the director row."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("m5_32_r26_2_ladder", HERE / "m5_32_r26_2_ladder.py")
    R26 = importlib.util.module_from_spec(spec)
    sys.modules["m5_32_r26_2_ladder"] = R26
    spec.loader.exec_module(R26)
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    R26.OUT_NPZ = str(outp / "r26_2_arrays")
    job = {"delta": 0.03, "w1s": 25.0, "n": 48, "L": 48.0, "arm": "h", "sector": "block", "precond": "plain"}
    row = R26.run_job(job) if _dev_iters is None else R26.run_job(job, lbfgs_iters=_dev_iters)
    tag = R26.job_tag(job)
    Z = np.load(Path(R26.OUT_NPZ) / f"{tag}.npz", allow_pickle=False)
    D = Z["D"]
    delta = 0.03
    w = R26.W1 * 25.0
    cfg = R26.slab_cfg(48, 48.0, delta)
    free = R26.free_mask_slab(48, R26.NZ, cfg["h"])
    blk = [(1, 1), (1, 2), (2, 2), (0, 0), (3, 3)]
    dirr = [(1, 3), (2, 3)]

    def make(entries):
        I = np.array([a for a, b in entries])
        Jx = np.array([b for a, b in entries])
        off = np.where(I == Jx, 1.0, 2.0)

        def unpack(x):
            Dx = D.copy()
            vals = x.reshape(-1, len(entries))
            blkv = Dx[free].copy()
            blkv[:, I, Jx] = vals
            blkv[:, Jx, I] = vals
            Dx[free] = blkv
            return Dx

        def grad(x):
            eu, ev, G = R26.energy_grad_M(unpack(x), cfg, delta, w)
            return (delta * G[free][:, I, Jx] * off).ravel()
        x0 = D[free][:, I, Jx].ravel()
        Gd = np.tile(off * cfg["h"] ** 3, int(free.sum()))
        return grad, x0, Gd
    res = {}
    for name, ent in (("block", blk), ("director_row", dirr)):
        grad, x0, Gd = make(ent)
        prod = hess_products(grad, x0)
        rng = np.random.default_rng(6810)
        sm = [rng.normal(size=x0.size) for _ in range(3)]
        diag_est = float(np.max([np.abs(prod(np.eye(1, x0.size, i).ravel())[i]) / Gd[i] for i in
                                 rng.choice(x0.size, 20, replace=False)]))
        pc = products_control(prod, Gd, sm, diag_est)
        ctx = synthetic_ctx(out, f"c11_{name}")
        reads = lobpcg_read(prod, Gd, None, x0.size, ctx, "lob", 20 * pc["nu"], nodes=48 * 48 * 4)
        low = min(min(s["values"]) for s in reads.values() if s["values"])
        res[name] = dict(lowest=low, phi=pc["phi"], nu=pc["nu"], below=bool(low < -10 * pc["phi"]),
                         starts={k: dict(iters=v["iters"], converged=v["converged"], values=v["values"]) for k, v in
                                 reads.items()})
    d = dict(id="C11", met=bool(res["block"]["below"]), **{"try": try_n}, relaxed_row=dict(
        verdict=row.get("verdict"), T_over_T_bps=row.get("T_over_T_bps")), reads=res, record=-2.6e-3,
        fail_input="the reader restricted to the director row",
        fail_input_fails=bool(not res["director_row"]["below"]))
    return _ctrl_write(out, d)


def _s_seed_any(grid, delta, K):
    import m5_68_radial as RAD
    if K == 0:
        return seed_S(grid, delta, 0.0)
    return seed_S(grid, delta, K, RAD.profile_R2(delta, K))


def _field_dirs(grid, delta, Mbase, g=TM.G_TIME):
    """the named directions of section 4.1 on a line field (rotation and bare entry of the (time, director) plane,
    the twist with the window w, the director-pair entry, the core angle mode of angular number 1)."""
    X, Y, R, PH = grid.X, grid.Y, grid.rho, grid.phi
    win = np.where(R < grid.Rd, (1 - (R / grid.Rd) ** 2) ** 2, 0.0)
    f = np.sin(1.7 * X + 0.4) * np.cos(2.3 * Y) * win
    b = TM.half_gap(Mbase)
    s0 = delta / 2

    def pair(th):
        M = Mbase.copy()
        M[..., 1, 1] = s0 + b * np.cos(2 * th)
        M[..., 2, 2] = s0 - b * np.cos(2 * th)
        M[..., 1, 2] = M[..., 2, 1] = b * np.sin(2 * th)
        return M

    def rot(a):
        al = a * f
        Rm = np.tile(np.eye(4), X.shape + (1, 1))
        Rm[..., 0, 0] = Rm[..., 3, 3] = np.cos(al)
        Rm[..., 0, 3], Rm[..., 3, 0] = -np.sin(al), np.sin(al)
        return Rm @ Mbase @ np.swapaxes(Rm, -1, -2)

    def entry(a, i, j):
        M = Mbase.copy()
        M[..., i, j] += a * f
        M[..., j, i] += a * f
        return M
    th0 = 0.5 * PH
    return dict(td_rotation=rot, td_entry=lambda a: entry(a, 0, 3), director_pair=lambda a: entry(a, 1, 3),
                twist=lambda a: pair(th0 + a * win),
                core_l1=lambda a: pair(th0 + a * np.cos(PH) * np.exp(-(R / 0.07) ** 2))), win


def control_C15(out, try_n=1, K0=False):
    """the flat span, the projector, the measures and the class rule (section 5 C15; amendment 1 section III at K = 0)."""
    K = 0.0 if K0 else TM.SQRT10
    delta = 0.03
    cfg = TM.cfg_i(delta, "0" if K0 else "f")
    res = dict(a={}, a_prime={}, b={}, c={}, d={})
    ok = True
    fails = {}
    for h in (0.05, 0.025):
        grid = TM.Grid(h)
        M0 = _s_seed_any(grid, delta, K)
        dirs, win = _field_dirs(grid, delta, M0)
        E0 = TM.energy_i(M0, grid, cfg, need_grad=False)
        orders = {}
        for name in ("td_rotation", "td_entry", "twist", "director_pair"):
            dE = [TM.energy_i(dirs[name](a), grid, cfg, need_grad=False) - E0 for a in (0.025, 0.0125)]
            orders[name] = float(np.log2(abs(dE[0] / dE[1]))) if dE[1] != 0 else None
        res["a"][str(h)] = orders
        good = (orders["td_rotation"] is not None and abs(orders["td_rotation"] - 6) <= 0.1
                and abs(orders["td_entry"] - 4) <= 0.1 and abs(orders["twist"] - 2) <= 0.1)
        ok = ok and good
        fails[f"a_director_pair_{h}"] = orders["director_pair"]
    # (a') the twist's coefficient against h and against the core angle mode of number 1
    cs, cl = {}, {}
    for h in (0.1, 0.05, 0.025):
        grid = TM.Grid(h)
        M0 = _s_seed_any(grid, delta, K)
        dirs, _ = _field_dirs(grid, delta, M0)
        E0 = TM.energy_i(M0, grid, cfg, need_grad=False)
        a = 0.0125
        cs[h] = (TM.energy_i(dirs["twist"](a), grid, cfg, need_grad=False) - E0) / (E0 * a * a)
        cl[h] = (TM.energy_i(dirs["core_l1"](a), grid, cfg, need_grad=False) - E0) / (E0 * a * a)
    falls = [abs(cs[0.1]) / abs(cs[0.05]), abs(cs[0.05]) / abs(cs[0.025])]
    ratio = abs(cs[0.025]) / abs(cl[0.025])
    bar = 1e-3 if K0 else 1e-4
    good = all(f >= 2 for f in falls) and ratio <= bar
    ok = ok and good
    res["a_prime"] = dict(c_twist=cs, c_core_l1=cl, falls=falls, ratio=ratio, bar=bar)
    fails["a_prime_core_mode_rises"] = [abs(cl[0.05]) / abs(cl[0.1]), abs(cl[0.025]) / abs(cl[0.05])]
    # (b), (c), (d) at h = 0.05 on stage a3
    h = 0.05
    grid = TM.Grid(h)
    M0 = _s_seed_any(grid, delta, K)
    dirs, win = _field_dirs(grid, delta, M0)
    base = dict(S=TM.shell_asymmetry(M0, grid), Q=float(TM.block_coupling(M0)[grid.free].max()),
                Dd=float(TM.slot_deviation(M0, cfg)[grid.free].max()))
    worst = 0.0
    raw_worst = 0.0
    for name in ("td_rotation", "twist"):
        Mx = dirs[name](0.0125)
        vals = dict(S=TM.shell_asymmetry(Mx, grid), Q=float(TM.block_coupling(Mx)[grid.free].max()),
                    Dd=float(TM.slot_deviation(Mx, cfg)[grid.free].max()))
        worst = max(worst, max(abs(vals[k] - base[k]) for k in vals))
        raw_worst = max(raw_worst, float(np.max(np.abs(Mx - M0))))
    res["b"] = dict(base=base, worst_change=worst)
    ok = ok and worst <= 1e-12
    fails["b_raw_entry_measure_change"] = raw_worst
    fp = TM.flat_tangents(M0, grid, "a3", K)
    rng = np.random.default_rng(6815)
    v = rng.normal(size=TM.metric_diag(grid, "a3").size)
    w = v - fp.project(v)
    res["c"] = dict(max_cos_after=fp.max_cos(w), weight_after=fp.weight(w))
    ok = ok and res["c"]["max_cos_after"] < 1e-12
    R, PH = grid.rho, grid.phi
    tp = TM.comm(TM.J_PAIR, M0)

    def angvec(wt):
        return TM.tangent_vec(tp * wt[..., None, None], grid, "a3")
    v1 = angvec(np.cos(PH) * np.exp(-(R / 0.07) ** 2))
    v0 = angvec(np.exp(-(R / 0.07) ** 2))
    if not K0:
        w1, w0 = fp.weight(v1), fp.weight(v0)
        good = w1 < 0.5 and w0 >= 0.5
        pw = TM.flat_tangents(M0, grid, "a3", K, mode="pointwise")
        fails["d_pointwise_number1"] = pw.weight(v1)
        fails["d_fails"] = bool(pw.weight(v1) >= 0.5)
        res["d"] = dict(number1=w1, number0=w0)
    else:
        sd = TM.flat_tangents(M0, grid, "a3", K, mode="sd")
        Wn = win
        tx = TM.tangent_vec(TM.centered_diff(M0, h, 0) * Wn[..., None, None], grid, "a3")
        eps = 1e-6
        bp = (TM.closed_form_b(R + eps, delta) - TM.closed_form_b(np.maximum(R - eps, 0), delta)) / (2 * eps)
        dbv = R * bp * Wn
        Mb = np.zeros_like(M0)
        Mb[..., 1, 1] = dbv * np.cos(PH)
        Mb[..., 2, 2] = -dbv * np.cos(PH)
        Mb[..., 1, 2] = Mb[..., 2, 1] = dbv * np.sin(PH)
        vb = TM.tangent_vec(Mb, grid, "a3")
        w0, wt, wb = sd.weight(v0), sd.weight(tx), sd.weight(vb)
        off1 = 1.0 - fp.weight(v1)
        good = w0 >= 0.98 and wt >= 0.8 and wb <= 0.01 and off1 >= 0.2
        sda = TM.flat_tangents(M0, grid, "a3", K, mode="sd_area")
        pw = TM.flat_tangents(M0, grid, "a3", K, mode="pointwise")
        fails["d_area_changing"] = dict(breathing=sda.weight(vb), number0=sda.weight(v0))
        fails["d_pointwise_number1_off"] = 1.0 - pw.weight(v1)
        fails["d_fails"] = bool(sda.weight(vb) > 0.01 or (1.0 - pw.weight(v1)) < 0.2)
        res["d"] = dict(number0_in_sd=w0, translation_in_sd=wt, breathing_in_sd=wb, number1_off=off1)
    ok = ok and good
    a_fail = all(abs(fails[f"a_director_pair_{hh}"] - 2) > 0.1 and abs(fails[f"a_director_pair_{hh}"] - 4) > 0.1
                 and abs(fails[f"a_director_pair_{hh}"] - 6) > 0.1 for hh in (0.05, 0.025))
    ap_fail = not all(f >= 2 for f in [1 / x for x in fails["a_prime_core_mode_rises"]])
    d = dict(id="C15-0" if K0 else "C15", met=bool(ok), **{"try": try_n}, reads=res, fail_reads=fails,
             plan_time=dict(a=[6.0, 4.0, 2.0], a_prime=dict(falls=[3.96, 3.99] if K0 else [3.9, 4.3],
                                                            ratio=7.6e-5 if K0 else 3.2e-6)),
             fail_inputs_named=("(a') the core angle mode in place of the twist, (d) the area-changing or pointwise span "
                                "(amendment 1 section III names no failing input of (a) at K = 0: the director-pair "
                                "entry reads order 2 there)") if K0 else
             "(a) the director-pair entry, (a') the core angle mode, (b) a measure on raw entries, (d) the pointwise span",
             a_at_0="the plan names no failing input; shown able to fail: no" if K0 else None,
             fail_input_fails=bool((a_fail or K0) and ap_fail and fails["b_raw_entry_measure_change"] > 1e-12
                                   and fails["d_fails"]),
             fail_input_fails_scope="(a'), (b), (d) only; (a) at 0 not shown able to fail" if K0 else "(a) to (d)")
    return _ctrl_write(out, d)


def flow_back(X, Y, vfun, a, steps=60):
    """the exact flow of a velocity field, integrated backward over time a by RK4 (the inverse map's points)."""
    x, y = X.copy(), Y.copy()
    dt = -a / steps
    for _ in range(steps):
        k1 = vfun(x, y)
        k2 = vfun(x + 0.5 * dt * k1[0], y + 0.5 * dt * k1[1])
        k3 = vfun(x + 0.5 * dt * k2[0], y + 0.5 * dt * k2[1])
        k4 = vfun(x + dt * k3[0], y + dt * k3[1])
        x = x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        y = y + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return x, y


def control_C16(out, try_n=1):
    """the area-preserving family on IC: the closed form, delta 0.03, R_d 2, the exact flow of psi = y w at amplitudes
    h/8 and h/16, h = 0.1 to 0.0125: (a) order within 0.1 of 2; (b) c falls by at least 1.5 per halving. Failing:
    (a) the radial dilation; (b) the same flow at K = sqrt(10) (c rises)."""
    import m5_68_radial as RAD
    delta = 0.03
    res = {}

    def vel(x, y):
        R2 = (x * x + y * y) / 4.0
        wv = np.where(R2 < 1, (1 - R2) ** 2, 0.0)
        dw = np.where(R2 < 1, -2 * (1 - R2) / 4.0 * 2, 0.0)  # d w / d(rho^2) * 2 -> times x or y
        psi_x = y * dw * x
        psi_y = wv + y * dw * y
        return psi_y, -psi_x
    out_c = {}
    for K in (0.0, TM.SQRT10):
        cfg = TM.cfg_i(delta, "0" if K == 0 else "f")
        prof = None if K == 0 else RAD.profile_R2(delta, K)
        cs, orders, dil = [], [], []
        for h in (0.1, 0.05, 0.025, 0.0125):
            grid = TM.Grid(h)
            if K == 0:
                bf = (lambda r: TM.closed_form_b(r, delta))
            else:
                bf = (lambda r, p=prof: np.interp(r, p[0], p[1], right=delta / 2))
            M0 = TM.line_field(grid, delta, bf)
            M0[~grid.free] = far_field(grid, delta)[~grid.free]
            E0 = TM.energy_i(M0, grid, cfg, need_grad=False)
            dE = []
            for a in (h / 8, h / 16):
                xb, yb = flow_back(grid.X, grid.Y, vel, a)
                Mf = TM.line_field((xb, yb), delta, bf)
                Mf[~grid.free] = M0[~grid.free]
                dE.append(TM.energy_i(Mf, grid, cfg, need_grad=False) - E0)
            orders.append(float(np.log2(abs(dE[0] / dE[1]))))
            cs.append(dE[1] / (E0 * (h / 16) ** 2))
            if K == 0:
                dd = []
                for a in (h / 8, h / 16):
                    R2 = grid.rho ** 2 / 4.0
                    wv = np.where(R2 < 1, (1 - R2) ** 2, 0.0)
                    Mf = TM.line_field((grid.X / (1 + a * wv), grid.Y / (1 + a * wv)), delta, bf)
                    Mf[~grid.free] = M0[~grid.free]
                    dd.append(TM.energy_i(Mf, grid, cfg, need_grad=False) - E0)
                dil.append(float(np.log2(abs(dd[0] / dd[1]))))
        out_c[str(K)] = dict(c=cs, orders=orders, dilation_orders=dil,
                             falls=[abs(cs[i]) / abs(cs[i + 1]) for i in range(3)])
    r0 = out_c["0.0"]
    ok = all(abs(o - 2) <= 0.1 for o in r0["orders"]) and all(f >= 1.5 for f in r0["falls"])
    rs = out_c[str(TM.SQRT10)]
    fail = any(abs(o - 2) > 0.1 for o in r0["dilation_orders"]) and not all(f >= 1.5 for f in rs["falls"])
    res = dict(id="C16", met=bool(ok), **{"try": try_n}, reads=out_c, plan_time=dict(order=1.95, falls=[1.94, 1.95,
                                                                                                      1.98]),
               fail_input_fails=bool(fail))
    return _ctrl_write(out, res)


CONTROLS = {"C9": control_C9, "C10": control_C10, "C10-0": lambda o, t=1: control_C10(o, t, K0=True),
            "C11": control_C11, "C15": control_C15, "C15-0": lambda o, t=1: control_C15(o, t, K0=True),
            "C16": control_C16}


# ============================================================================= the words of IC
def control_result(cid):
    p = CTRL_DIR / cid / "result.json"
    return read_json(p) if p.exists() else None


def control_met(cid, part=None, get=None):
    """True when the control's result file exists and reads met (or the named part of it met); False when unmet;
    None when there is no result file. Only True lets a guarded word through."""
    if cid.endswith(":polar"):
        # a control of the polar instrument counts only from a result of the amended form (amendments 2 and 3)
        r = (get or control_result)(cid[:-len(":polar")])
        if r is None:
            return None
        if r.get("form") != "amended polar instrument (amendments 2 and 3)":
            return False
        if part is not None:
            pm = r.get("parts_met", {})
            return bool(pm.get(part)) if part in pm else None
        return bool(r.get("met"))
    if cid == "C10:lattice":
        # C10 read per instrument (amendment 2 section IV): its lattice cases stand, its polar part is void
        r = (get or control_result)("C10")
        if r is None:
            return None
        cases = {k: v for k, v in r.get("cases", {}).items() if k != "polar"}
        return bool(cases) and all(bool(v.get("met")) for v in cases.values())
    r = (get or control_result)(cid)
    if r is None:
        return None
    if part is not None:
        pm = r.get("parts_met", {})
        return bool(pm.get(part)) if part in pm else None
    return bool(r.get("met"))


def withheld_by(guards, get=None):
    """the guards (control ids, or (id, part)) that withhold a word: unmet or without a result file."""
    out = []
    for g in guards:
        cid, part = (g, None) if isinstance(g, str) else g
        if control_met(cid, part, get) is not True:
            out.append(cid if part is None else f"{cid} ({part})")
    return out


def withhold(rec, guards, get=None):
    """replace the word by "WITHHELD (control <ID> not met)" when a guard withholds it (the read numbers stay)."""
    w = withheld_by(guards, get)
    rec = dict(rec)
    rec["guards"] = [g if isinstance(g, str) else f"{g[0]} ({g[1]})" for g in guards]
    if w:
        rec["word_unguarded"] = rec.get("word")
        rec["word"] = f"WITHHELD (control {', '.join(w)} not met)"
        rec["withheld"] = True
    return rec


# the guard table: section 5's "Guards" column and section 8's consumers, as amended (amendment 1 sections III, VIII)
# C11 added by the audit of the record of part a (its blocker B1): section 8, Consumers, row "C1 crossover" lists
# C10, C11, C14, and C11 guards the C1 words and the crossover reads as C10 does
GUARDS_C1 = {"Kf": ["C4", "C5", "C6", "C7", "C14", "C10:lattice", "C11", "C15"],
             "K0": ["C4", "C6-0", "C7", "C14", "C18", "C10-0", "C11", "C15-0", "C16"]}
GUARDS_CROSSOVER = {"Kf": ["C10:lattice", "C11", "C14"], "K0": ["C10-0", "C11", "C14"]}
GUARDS_C23 = {"Kf": ["C4", "C5", "C6", "C7", "C13", "C15"], "K0": ["C4", "C6-0", "C7", "C18", "C13-0", "C15-0", "C16"]}
GUARDS_CH = {"Kf": ["C10:lattice"], "K0": ["C10-0"]}
GUARD_NEGATIVE_IC = "C11"   # NEGATIVE DIRECTION on IC


def trimmed(e):
    return e is not None and e.get("end") == "CUT" and "trimmed at launch" in str(e.get("reason", ""))


def lattice_word(arms, ch1, K):
    """the lattice word of section 4.4 for one (delta, h). arms: {arm: end dict}; ch1: the CH1 end dict or None.
    Every arm of the rung must have a live end (CONVERGED or FALLING), except arms removed by the launch trim (named);
    every live end enters the comparisons."""
    trims = [a for a, e in arms.items() if trimmed(e)]
    note = dict(trimmed=("kicked arms trimmed" if trims == ["Skick"] else f"trimmed at launch: {', '.join(trims)}")
                ) if trims else {}
    if trims and len(trims) == len(arms):
        return dict(note, word="CUT", reason="trimmed at launch")
    for a, e in arms.items():
        if a in trims:
            continue
        if e is None:
            return dict(note, word=f"no label, {a} has no end file")
        if e.get("end") == "CUT":
            return dict(note, word="CUT", reason=f"{a} cut: {e.get('reason')}")
        if e.get("end") == "ABNORMAL":
            return dict(note, word=f"no label, {a} ABNORMAL")
        if e.get("end") not in ("CONVERGED", "FALLING"):
            return dict(note, word=f"no label, {a} {e.get('end')}", reason=e.get("reason"))
    live = [e for a, e in arms.items() if a not in trims]
    vS = live[0]["vS"]
    if vS > 0.8:
        return dict(note, word="CORE NOT RESOLVED", vS=vS)
    if any(e["core"]["centroid_r"] > TM.RD / 2 for e in live):
        return dict(note, word="LINE LEFT", vS=vS)
    low = min(live, key=lambda e: e["E"])
    if low["end"] == "FALLING":
        return dict(note, word="NOT CONVERGED", lowest=low["id"], vS=vS)
    cls = low["core_class"]
    other = [e for e in live if e["core_class"] != cls and e["core_class"] in ("MELTED", "UNMELTED")]
    base = dict(note, lowest=low["id"], E=low["E"], optimizer=low["optimizer"], core_class=cls, vS=vS,
                E_over_bound=low["E_over_bound"], E_over_closed_form=low["E"] / low["E_closed_form_same_grid"],
                walls=low["core"]["walls"],
                others=[dict(id=e["id"], end=e["end"], E=e["E"], core_class=e["core_class"]) for e in live])
    if not other:
        return dict(base, word="no label", reason="no end of the other class at this rung: the plan's tests 4 to 6 "
                    "compare with every end of the other class and give this case no word")
    ties = [e for e in other if not low["E"] < e["E"] * (1 - 1e-3)]
    if ties:
        return dict(base, word="no label", reason="a tie within 1e-3: " + ", ".join(
            f"{e['id']} ({e['end']}, {e['E']:.9e})" for e in ties))
    if cls == "UNMELTED":
        return dict(base, word="LOWEST UNMELTED")
    if cls == "MELTED":
        lab = None if ch1 is None else ch1.get("label")
        base["CH1"] = lab
        if lab == "NEGATIVE DIRECTION":
            return dict(base, word="LOWEST MELTED, NEGATIVE DIRECTION", uses_negative_direction=True)
        ok = ("NO NEGATIVE DIRECTION, CONVERGED", "NEGATIVE ALONG SOFT DIRECTIONS ONLY",
              "NEGATIVE ALONG THE TWIST ONLY" if K != 0 else "NEGATIVE ALONG AREA-PRESERVING DIRECTIONS ONLY")
        if lab in ok:
            return dict(base, word="LOWEST MELTED")
    return dict(base, word="no label")


def crossover_read(words_by_h):
    """words_by_h: list of (h, word) or (h, word, skip_reason). Rungs trimmed at launch or withheld are skipped and
    named; the words are matched exactly: "LOWEST UNMELTED" at every h above h1 and "LOWEST MELTED" at every h below
    h2 (section 4.4)."""
    skipped = []
    seq = []
    for t in sorted(words_by_h, key=lambda t: -t[0]):
        if len(t) > 2 and t[2]:
            skipped.append(f"h {t[0]:g} ({t[2]})")
        else:
            seq.append(t[:2])
    sfx = f" (skipped: {'; '.join(skipped)})" if skipped else ""
    ws = [w for _, w in seq]
    if not ws:
        return "no rung read" + sfx
    if all(w == "LOWEST UNMELTED" for w in ws):
        return "no crossover above the finest spacing" + sfx
    if all(w == "LOWEST MELTED" for w in ws):
        return "no crossover below the coarsest" + sfx
    for k in range(1, len(ws)):
        if all(w == "LOWEST UNMELTED" for w in ws[:k]) and all(w == "LOWEST MELTED" for w in ws[k:]):
            return f"crossover bracket [{seq[k][0]:g}, {seq[k - 1][0]:g}]" + sfx
    return "not monotone" + sfx


def c23_word(e, cb):
    if e is None or cb is None:
        return "no label, no end file"
    for x in (e, cb):
        if x.get("end") == "CUT":
            return "CUT"
        if x.get("end") not in ("CONVERGED", "FALLING"):
            return f"no label, {x.get('id')} {x.get('end')}"
    if e["end"] != "CONVERGED" or cb["end"] != "CONVERGED":
        return "NOT CONVERGED"
    E, Ecb, delta = e["E"], cb["E"], e["params"]["delta"]
    Q, Dd = e["Q"], e["Delta_d"]
    Q0, Dd0 = e["kick"]["Q0"], e["kick"]["Dd0"]
    if E < Ecb * (1 - 1e-4) and Q > 1e-3 * delta:
        return "LEAVES BLOCK"
    if E < Ecb * (1 - 1e-4) and Q <= 1e-3 * delta and Dd > 1e-3 * delta:
        return "SLOTS MOVE"
    if abs(E - Ecb) <= 1e-5 * Ecb and Q <= 0.2 * Q0 and Dd <= 0.2 * Dd0:
        return "STAYS IN BLOCK"
    if E > Ecb * (1 + 1e-5):
        return "HELD ABOVE THE IN-BLOCK END"
    return "no label"


def hess_label_guarded(ch, kt_, get=None):
    lab = None if ch is None else ch.get("label")
    rec = dict(word=lab)
    g = list(GUARDS_CH[kt_]) + ([GUARD_NEGATIVE_IC] if lab == "NEGATIVE DIRECTION" else [])
    return withhold(rec, g, get)


def words(outfile, end_get=None, ctl_get=None):
    """the lattice words, the crossover reads and the C23 words from the end files; a guard (section 5, section 8 as
    amended) unmet or without a result file withholds the words it guards, and a withheld word does not feed the
    crossover read."""
    eg = end_get or end_of
    res = dict(C1={}, crossover={}, C23={}, guards={})
    for cid in sorted(set(sum(GUARDS_C1.values(), []) + sum(GUARDS_C23.values(), []) + ["C10:lattice", "C10-0",
                                                                                         "C11"])):
        res["guards"][cid] = control_met(cid, get=ctl_get)
    notes = {"C15-0": "(a) at 0: the plan names no failing input; shown able to fail: no",
             "C13": "(guard not shown able to fail on a broken stage mask)",
             "C13-0": "(guard not shown able to fail on a broken stage mask)"}
    res["guard_notes"] = notes
    for K in (TM.SQRT10, 0.0):
        z = K == 0
        k_ = kt(K)
        for delta in (0.03, 0.01):
            seq = []
            for h in hs_of(delta, K):
                arms = {a: eg(arm_id(K, delta, h, a)) for a in ("Splain", "Spre", "Skick", "Uplain", "Upre")}
                ch1 = eg(f"CH1{'-0' if z else ''}-d{delta:g}-h{h:g}")
                w = lattice_word(arms, ch1, K)
                g = list(GUARDS_C1[k_]) + ([GUARD_NEGATIVE_IC] if w.get("uses_negative_direction") else [])
                if w["word"] != "CUT":
                    # every word but CUT is withheld by an unmet guard, "no label" included (the audit's ruling)
                    w = withhold(w, g, ctl_get)
                res["C1"][f"{k_}-d{delta:g}-h{h:g}"] = w
                wu = w.get("word_unguarded", w["word"])
                skip = "trimmed at launch" if (w["word"] == "CUT" and w.get("reason") == "trimmed at launch") else None
                seq.append((h, wu, skip))
            # the crossover read from the ordered tests' words, then withheld by its own guards (section 8,
            # Consumers); the unguarded read is kept as a print
            res["crossover"][f"{k_}-d{delta:g}"] = withhold(dict(word=crossover_read(seq)), GUARDS_CROSSOVER[k_],
                                                            ctl_get)
            for h in c23_hs(delta, K):
                for stg in ("a2", "a3"):
                    e = eg(f"C23{'-0' if z else ''}-{stg}-d{delta:g}-h{h:g}")
                    cb = eg(f"CB{'-0' if z else ''}-d{delta:g}-h{h:g}")
                    ch = eg(f"CH23{'-0' if z else ''}-{stg}-d{delta:g}-h{h:g}")
                    rec = dict(word=c23_word(e, cb))
                    if rec["word"] != "CUT" and not rec["word"].startswith("no label"):
                        rec = withhold(rec, GUARDS_C23[k_], ctl_get)
                    rec["CH23"] = hess_label_guarded(ch, k_, ctl_get)
                    res["C23"][f"{k_}-{stg}-d{delta:g}-h{h:g}"] = rec
        if z:
            allw = []
            for delta in (0.03, 0.01):
                for h in hs_of(delta, K):
                    w = res["C1"][f"K0-d{delta:g}-h{h:g}"]
                    skip = "trimmed at launch" if (w["word"] == "CUT" and w.get("reason") == "trimmed at launch") \
                        else None
                    allw.append((h / np.sqrt(delta), w.get("word_unguarded", w["word"]), skip))
            merged = crossover_read(allw)
            note = "not monotone in eta" if merged.startswith("not monotone") else "consistent in eta"
            res["crossover"]["K0-eta-note"] = withhold(dict(word=note), GUARDS_CROSSOVER["K0"], ctl_get)
    if outfile:
        write_json(outfile, res)
    return res


# ============================================================================= selftest
def selftest():
    res = {}
    rng = np.random.default_rng(3)
    # the preconditioned transform: adjoint identity and the inverse operator
    grid = TM.Grid(0.3)
    fwd, adj, ny, inv = precond_transform(grid, "a1", TM.SQRT10)
    y = rng.normal(size=ny)
    gx = rng.normal(size=3 * grid.nfree)
    res["precond_adjoint"] = abs(float(fwd(y) @ gx) - float(y @ adj(gx))) / abs(float(fwd(y) @ gx))
    # the driver: a short plain and preconditioned descent on the closed form (toy grid), resumable
    cfg = TM.cfg_i(0.03, "0")
    M0 = seed_S(grid, 0.03, 0.0)
    obj = ICObjective(grid, cfg, "a1", M0, scale=abs(TM.energy_i(M0, grid, cfg, need_grad=False)))
    tmp = KDIR / "pa" / "selftest_tmp"
    if tmp.exists():
        for f in tmp.glob("*"):
            f.unlink()
    ctx = RowCtx("selftest", tmp, deadline=float("inf"))
    x0 = TM.pack(M0, grid, "a1")
    x1, st = lbfgs_run(obj, x0, 30, ctx, "t1", grid.nodes, chunk=10)
    x2, st2 = lbfgs_run(obj, x0, 30, ctx, "t2", grid.nodes, chunk=10, transform=(fwd, adj, ny))
    res["driver_plain_drop"] = float(obj.energy(x1) / obj.energy(x0))
    res["driver_pre_drop"] = float(obj.energy(x2) / obj.energy(x0))
    x1b, stb = lbfgs_run(obj, x0, 30, ctx, "t1", grid.nodes, chunk=10)
    res["driver_resume_same"] = float(np.max(np.abs(x1b - x1)))
    # the fast 2 x 2 objective against the 4 x 4 path (raw variables)
    g3 = TM.Grid(0.3)
    c3 = TM.cfg_i(0.03, "f")
    M3 = seed_S(g3, 0.03, 0.0)
    of = ICObjective(g3, c3, "a1", M3)
    x3 = TM.pack(M3, g3, "a1") + 1e-3 * rng.normal(size=3 * g3.nfree)
    Ef, gf = of.energy_grad(x3)
    E4, G4 = TM.energy_i(of.M(x3), g3, c3)
    res["fast_vs_4x4"] = max(abs(Ef - E4) / abs(E4), float(np.max(np.abs(gf - TM.grad_pack(G4, g3, "a1"))) /
                                                           np.max(np.abs(gf))))
    # the kick: sized to 2 percent
    v = rng.normal(size=x0.size)
    a, exc, ne = size_kick(obj.energy, x0, v, obj.energy(x0))
    res["kick_excess_rel"] = exc / obj.energy(x0)
    # the reader on a toy: LOBPCG against the dense solve (vacuum, K = sqrt(10), h = 0.6)
    g2 = TM.Grid(0.6, Rd=1.5, half=1.6)
    c2 = TM.cfg_i(0.03, "f")
    Mv = TM.line_field(g2, 0.03, lambda r: np.full_like(r, 0.015), winding=0.0)
    ob2 = ICObjective(g2, c2, "a1", Mv)
    xv = TM.pack(Mv, g2, "a1")
    Gd = TM.metric_diag(g2, "a1")

    def gfn(xx):
        return ob2.energy_grad(xx)[1]
    Hm = dense_hessian(gfn, xv)
    from scipy.linalg import eigh
    w = eigh(Hm, np.diag(Gd), eigvals_only=True)
    ctx2 = RowCtx("selftest2", tmp / "lob", deadline=float("inf"))
    dg, _ = ic_diag(gfn, xv, g2, "a1", Gd)
    res["diag_vs_dense"] = float(np.max(np.abs(dg - np.diag(Hm))) / np.max(np.abs(np.diag(Hm))))
    pc = products_control(hess_products(gfn, xv), Gd, smoothed_vectors(ic_smooth_fn(g2, "a1"), xv.size),
                          float(np.max(dg / Gd)))
    res["toy_phi_nu"] = [pc["phi"], pc["nu"], pc["C9_met"]]
    rd = lobpcg_read(hess_products(gfn, xv), Gd, precond_transform(g2, "a1", c2["K"])[3], xv.size, ctx2, "lob",
                     20 * pc["nu"], block=6, nread=4, cap_iter=200, cap_prod=3000, chunk=20)
    errs = [float(np.max(np.abs(np.sort(s["values"])[:4] - w[:4]))) for s in rd.values()]
    res["reader_vs_dense"] = max(errs)
    res["reader_converged"] = all(s["converged"] for s in rd.values())
    # the labels on synthetic reads
    vi = {1: [dict(q=-1.0, cls="OTHER", w_sub=0.0)], 2: [dict(q=0.1, cls="OTHER", w_sub=0.0)]}
    res["label_negative"] = hessian_label(vi, {1: True, 2: True}, 1e-6, 1e-4, True, TM.SQRT10)
    vi = {1: [dict(q=-1.0, cls="FLAT", w_sub=0.9)], 2: [dict(q=-1.0, cls="FLAT", w_sub=0.9)]}
    res["label_twist"] = hessian_label(vi, {1: True, 2: True}, 1e-6, 1e-4, True, TM.SQRT10)
    vi = {1: [dict(q=1.0, cls="OTHER", w_sub=0.0)], 2: [dict(q=1.0 + 1e-6, cls="OTHER", w_sub=0.0)]}
    res["label_positive"] = hessian_label(vi, {1: True, 2: True}, 1e-6, 1e-4, True, TM.SQRT10)
    res["label_cap"] = hessian_label(vi, {1: False, 2: True}, 1e-6, 1e-4, True, TM.SQRT10)
    vi = {1: [dict(q=-1.0, cls="OTHER", w_sub=0.6, off_w=0.05, off_q=-1.0)],
          2: [dict(q=-1.0, cls="OTHER", w_sub=0.6, off_w=0.05, off_q=-1.0)]}
    res["label_area0"] = hessian_label(vi, {1: True, 2: True}, 1e-6, 1e-4, True, 0.0)
    res["crossover_bracket"] = crossover_read([(0.2, "LOWEST UNMELTED"), (0.1, "LOWEST UNMELTED"),
                                               (0.05, "LOWEST MELTED"), (0.025, "LOWEST MELTED")])
    # the folds of the code audit (words, kick, labels, Q), on synthetic inputs
    a_k, e_k, _ = size_kick(obj.energy, x0, v, obj.energy(x0))
    res["kick_returns_evaluated"] = abs((obj.energy(x0 + a_k * v) - obj.energy(x0)) - e_k) <= 1e-15 * abs(e_k)
    vi = {0: [dict(q=0.5, cls="OTHER", w_sub=0.0)]}
    res["label_direct_not_capped"] = hessian_label(vi, {0: False}, 1e-6, 1e-4, True, TM.SQRT10, capped={0: False})
    Mq = np.zeros((1, 4, 4))
    Mq[0, 1, 0] = Mq[0, 0, 1] = 0.3
    res["Q_full_matrix"] = float(TM.block_coupling(Mq)[0])

    def arm(i, E, cls, end="CONVERGED", **kw):
        d = dict(id=i, end=end, E=E, vS=0.5, core=dict(centroid_r=0.0, walls=0), core_class=cls, optimizer="plain",
                 E_over_bound=1.0, E_closed_form_same_grid=E)
        d.update(kw)
        return d

    def rung(**over):
        A = dict(Splain=arm("Sp", 1.0, "MELTED"), Spre=arm("Sr", 1.0005, "MELTED"), Skick=arm("Sk", 1.001, "MELTED"),
                 Uplain=arm("Up", 1.1, "UNMELTED"), Upre=arm("Ur", 1.05, "UNMELTED"))
        A.update(over)
        return A
    ch_ok = dict(label="NO NEGATIVE DIRECTION, CONVERGED")
    res["lw_melted"] = lattice_word(rung(), ch_ok, TM.SQRT10)["word"]
    w_tr = lattice_word(rung(Skick=dict(end="CUT", reason="trimmed at launch")), ch_ok, TM.SQRT10)
    res["lw_kick_trimmed"] = [w_tr["word"], w_tr.get("trimmed")]
    res["lw_arm_cut"] = lattice_word(rung(Spre=dict(end="CUT", reason="the wall cap")), ch_ok, TM.SQRT10)["word"]
    res["lw_abnormal"] = lattice_word(rung(Uplain=dict(end="ABNORMAL")), ch_ok, TM.SQRT10)["word"]
    res["lw_tie_falling"] = lattice_word(rung(Upre=arm("Ur", 1.0004, "UNMELTED", end="FALLING")), ch_ok,
                                         TM.SQRT10)["word"]
    res["lw_no_other_class"] = lattice_word(rung(Uplain=arm("Up", 1.1, "MELTED"), Upre=arm("Ur", 1.2, "MELTED")),
                                            ch_ok, TM.SQRT10)["word"]
    res["cx_exact"] = crossover_read([(0.2, "LOWEST UNMELTED"), (0.1, "LOWEST MELTED, NEGATIVE DIRECTION"),
                                      (0.05, "LOWEST MELTED")])
    res["cx_skip"] = crossover_read([(0.2, "LOWEST UNMELTED"), (0.1, "CUT", "trimmed at launch"),
                                     (0.05, "LOWEST MELTED")])
    ends = {arm_id(TM.SQRT10, 0.03, 0.2, k): dict(v, id=arm_id(TM.SQRT10, 0.03, 0.2, k)) for k, v in rung().items()}
    ends["CH1-d0.03-h0.2"] = ch_ok
    all_met = {c: dict(met=True) for c in set(sum(GUARDS_C1.values(), []) + ["C10-0", "C11", "C13", "C13-0"])}
    all_met["C10"] = dict(met=False, cases=dict(vacuum=dict(met=True), S=dict(met=True), polar=dict(met=False)))
    w_ok = words(None, end_get=ends.get, ctl_get=all_met.get)["C1"]["Kf-d0.03-h0.2"]["word"]
    missing = dict(all_met)
    missing.pop("C14")
    w_miss = words(None, end_get=ends.get, ctl_get=missing.get)["C1"]["Kf-d0.03-h0.2"]["word"]
    res["words_guarded"] = [w_ok, w_miss]
    c10_bad = dict(all_met)
    c10_bad["C10"] = dict(met=False, cases=dict(vacuum=dict(met=True), S=dict(met=False), polar=dict(met=True)))
    res["words_C10_lattice_case_unmet"] = words(None, end_get=ends.get, ctl_get=c10_bad.get)["C1"]["Kf-d0.03-h0.2"][
        "word"]
    # C11 unmet withholds the C1 word and the crossover read (the audit of part a, B1), the unguarded read kept
    c11_bad = dict(all_met)
    c11_bad["C11"] = dict(met=False)
    w11 = words(None, end_get=ends.get, ctl_get=c11_bad.get)
    res["words_C11_unmet"] = [w11["C1"]["Kf-d0.03-h0.2"]["word"], w11["C1"]["Kf-d0.03-h0.2"].get("word_unguarded"),
                              w11["crossover"]["Kf-d0.03"]["word"]]
    # list-rows consistency
    U = units()
    ids = [u["id"] for u in U]
    res["units"] = len(U)
    res["units_unique"] = len(set(ids)) == len(ids)
    ok = (res["precond_adjoint"] < 1e-12 and res["fast_vs_4x4"] < 1e-12 and res["driver_plain_drop"] < 1 and res["driver_pre_drop"] < 1
          and res["driver_resume_same"] == 0 and abs(res["kick_excess_rel"] - 0.02) < 0.02 * 1e-3 + 1e-12
          and res["reader_vs_dense"] < 1e-6 and res["reader_converged"] and res["diag_vs_dense"] < 1e-6
          and res["label_negative"] == "NEGATIVE DIRECTION" and res["label_twist"] == "NEGATIVE ALONG THE TWIST ONLY"
          and res["label_positive"] == "NO NEGATIVE DIRECTION, CONVERGED" and res["label_cap"] == "NOT CONVERGED AT CAP"
          and res["label_area0"] == "NEGATIVE ALONG AREA-PRESERVING DIRECTIONS ONLY"
          and res["crossover_bracket"] == "crossover bracket [0.05, 0.1]" and res["units_unique"]
          and res["kick_returns_evaluated"] and res["label_direct_not_capped"] == "no label"
          and abs(res["Q_full_matrix"] - 0.3 * np.sqrt(2.0)) < 1e-15 and res["lw_melted"] == "LOWEST MELTED"
          and res["lw_kick_trimmed"] == ["LOWEST MELTED", "kicked arms trimmed"] and res["lw_arm_cut"] == "CUT"
          and res["lw_abnormal"] == "no label, Uplain ABNORMAL" and res["lw_tie_falling"] == "no label"
          and res["lw_no_other_class"] == "no label" and res["cx_exact"] == "not monotone"
          and res["cx_skip"].startswith("crossover bracket [0.05, 0.2]")
          and res["words_guarded"] == ["LOWEST MELTED", "WITHHELD (control C14 not met)"]
          and res["words_C10_lattice_case_unmet"] == "WITHHELD (control C10:lattice not met)"
          and res["words_C11_unmet"] == ["WITHHELD (control C11 not met)", "LOWEST MELTED",
                                         "WITHHELD (control C11 not met)"])
    res["pass"] = bool(ok)
    for f in sorted(tmp.rglob("*"), reverse=True):
        if f.is_file():
            f.unlink()
        else:
            f.rmdir()
    tmp.rmdir()
    print(json.dumps(jsonable(res), indent=1))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--row")
    ap.add_argument("--timing")
    ap.add_argument("--control")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.out and not Path(a.out).is_absolute():
        a.out = str((HERE / a.out).resolve())
    if a.list_rows:
        print(json.dumps(units()))
    elif a.row:
        out = a.out or str(ROWS_DIR / a.row)
        try:
            run_row(a.row, out)
        except Exception as e:  # noqa: BLE001
            import traceback
            d = dict(id=a.row, end="ABNORMAL", reason=repr(e), traceback=traceback.format_exc())
            ef = Path(out) / "end.json"
            write_json(ef, d)
            raise
    elif a.timing:
        timing(a.timing, a.out)
    elif a.control:
        if a.control not in CONTROLS:
            sys.exit(f"control {a.control} is not in this file")
        t0 = time.time()
        d = CONTROLS[a.control](a.out, a.try_n)
        print(json.dumps(dict(id=d["id"], met=d["met"], fail_input_fails=d["fail_input_fails"],
                              wall_s=round(time.time() - t0, 1))))
    elif a.words:
        words(a.out)
    elif a.selftest:
        sys.exit(0 if selftest() else 1)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
