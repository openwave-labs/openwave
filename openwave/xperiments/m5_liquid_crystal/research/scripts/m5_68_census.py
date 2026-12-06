"""M5.68 part 0: the census on one wall (m5_68_task_details.md, section 3, and the controls of section 5 that guard it).

THE OBJECT (section 3.1). The instrument I0 of M5.21.2b, unchanged: a 3 x 3 real symmetric field M on a cubic grid,
the symmetrized stencil, Dirichlet weight eps = 0, the T1 or T2 potential, a pinned shell of physical depth 1.6, FIRE
with the census's plateau rule. The X seed on the A wall is the graft

    M_0 = w(r) M_X + (1 - w(r)) M_A,    w(r) = 1/2 [1 - tanh((r - R_g) / l_b)],    l_b = 1          (6)

with M_X = seed3(X) and M_A = seed3(A) at the row's delta (core smoothing r_c = 4), and every node of the pinned shell
set to M_A exactly, for every row (the twin A2, seeded with r_c = 2.5, included), so the shell is A's far field
bitwise for every seed.

THE ROWS (section 3.2; box L = 48 unless stated; f_tol 1e-8, plateau (2000, 1e-10), cap 30000 iterations):
    P0T1  T1, seeds A, A2, B7, C7, B19, C19, delta 0.3, 0.1, 0.03, N = 48        18 rows
    P0T2  T2 (w2 = 0.002758100 at every delta), seeds A, A2, B7, C7, same deltas  12 rows
    P0R   T1, seeds A, A2, B7, C7, delta 0.03, N = 64 (h = 0.75)                    4 rows
    P0L   T1, seeds A, A2, B19, C19, delta 0.3, N = 72, L = 72 (h = 1)              4 rows
A group is (row set, delta): its A row is the reference and its A2 row the twin of every graft of the group.

THE END OF A ROW (section 3.3). At f_tol or the plateau, r = 0. At the cap, with D1 and D2 the energy drops over the
second-last and the last 2000 iterations, r = D2^2 / (D1 - D2) when 0 <= D2 < D1, else infinite; TAIL if r <= 1e-6 E,
else FALLING. Non-finite forces: ABNORMAL. The wall cap or a power warning at a checkpoint boundary: CUT.
Every comparison widens the energy floor by (r_X + r_A) / E_A (the distance floor is not an energy and is not widened).

THE CONTINUATIONS (section 3.3). When every row of a group has ended and one or more grafts lie below E_A by more than
the floor, the A row and the twin are continued by 10000 iterations (the FIRE state carried on), the floors are
recomputed from the continued pair, every graft still below the continued A end by more than the floor is continued by
10000 iterations once, and every graft is read against the continued A end. No row is continued twice.

THE MEASURES. eps = |E_X - E_A| / E_A; D = ||M_X - M_A|| / ||M_A - diag(1, delta, 0)|| over the free nodes (the census
audit's measure); the floors eps_AA, D_AA from the twin; f_eps = max(10 eps_AA, 1e-6), f_D = max(10 D_AA, 1e-3).
Control C2: eps_AA <= 1e-6 and D_AA <= 1e-2, else the floors are not set and no word past test 2 is given.

THE WORDS (section 3.4, per graft, the first test that holds):
    1  not started, or the wall cap passed                                      CUT
    2  the X row, its A reference or the twin FALLING                           NOT CONVERGED
    3  eps <= f_eps and D <= f_D                                                ONTO A
    4  eps > 1e-3 and D > 0.10; the kicked arm (2 percent excess, 5000 iterations) ends within 1e-5 of E_X (relative)
       and within D = 0.02 of the X end (relative to ||M_X - vac||)            DISTINCT, HELD, lower or higher than A
    5  as 4, the kicked arm ends lower by more than 1e-5                        DISTINCT, LEFT ON A KICK
    6  any other case: BELOW, LEVEL WITH or ABOVE THE A END (signed (E_X - E_A) / E_A against +-f_eps), and NEAR A
       (D <= 0.10) or FAR FROM A
A word carries "(tail)" when the X end, the A end or the twin's end is TAIL.

EQUATION-TO-CODE MAP:
    (6), the graft and the shell override              graft_seed
    I0 energy, gradient, stencils                      m5_21_2b_a_instrument.e_parts, grad (imported, unchanged)
    FIRE of the census (the same update, with a checkpoint every 500 iterations and a resume)   fire_resumable
    the end rule of section 3.3                         end_rule
    the continuation rule of section 3.3                continuation_plan
    eps, D, the floors and C2                           compare, floors_of
    the kick of test 4 (sized as in M5.32 R25-K)        kick_field
    the words of section 3.4                            decide_graft, word_of
    the reads (parts, virial, xstencil_ratio, retention, r_half, least gap)   reads
    controls C1, C2, C3                                 control_c1, control_c2, control_c3

MODES (run from this folder with the one-thread interpreter):
    python3 -I m5_68_census.py --list-rows
    python3 -I m5_68_census.py --row ID --out ../checkpoints/m5_68/rows/ID
    python3 -I m5_68_census.py --timing P0_FIRE_T1 --out ../checkpoints/m5_68/timing/P0_FIRE_T1.json
    python3 -I m5_68_census.py --control C1 --out ../checkpoints/m5_68/controls/C1
        (C1, C2, C3; C2 again with --post after the rows, from their end files)
    python3 -I m5_68_census.py --selftest
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import resource  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_21_2b_a_instrument as I0  # noqa: E402

K_DIR = HERE.parent / "checkpoints" / "m5_68"
CAP_FILE = K_DIR / "cap_epoch.txt"
CENSUS_JSON = HERE.parent / "data" / "m5_21_2b_all.json"

# ----------------------------------------------------------------------------- the plan's numbers
W2_T2 = 0.002758100          # the census's T2 weight, held at every delta
F_TOL = 1e-8
PLATEAU = (2000, 1e-10)
LOG_EVERY = 500
DT0, DT_MAX = 0.02, 0.2
CAP_ROW, CAP_CONT, CAP_KICK = 30000, 10000, 5000
WINDOW = 2000
TAIL_REL = 1e-6
L_B = 1.0
RC_A, RC_A2 = 4.0, 2.5
FLOOR_EPS_MIN, FLOOR_D_MIN = 1e-6, 1e-3
C2_EPS, C2_D = 1e-6, 1e-2
DISTINCT_EPS, MERGER_D = 1e-3, 0.10
KICK_EXCESS, KICK_AMP0 = 0.02, 0.02
KICK_E_REL, KICK_D = 1e-5, 0.02
SHELL_STEP = 4.0

SETS = {
    "P0T1": dict(term="T1", N=48, L=48.0, deltas=(0.3, 0.1, 0.03), seeds=("A", "A2", "B7", "C7", "B19", "C19")),
    "P0T2": dict(term="T2", N=48, L=48.0, deltas=(0.3, 0.1, 0.03), seeds=("A", "A2", "B7", "C7")),
    "P0R": dict(term="T1", N=64, L=48.0, deltas=(0.03,), seeds=("A", "A2", "B7", "C7")),
    "P0L": dict(term="T1", N=72, L=72.0, deltas=(0.3,), seeds=("A", "A2", "B19", "C19")),
}
GRAFTS = ("B7", "C7", "B19", "C19")
CLASS_OF_TERM = {"T1": "P0_FIRE_T1", "T2": "P0_FIRE_T2"}
VALID_ENDS = ("F_TOL", "PLATEAU", "TAIL", "FALLING")
SETTLED_ENDS = ("F_TOL", "PLATEAU", "TAIL")


def trim_item(set_name, tok):
    """the trim list of section 9 (items 3, 4, 6, 7); P0T1 at R_g = 7 with A and A2 is never trimmed."""
    if set_name == "P0R":
        return 3
    if set_name == "P0T2":
        return 4
    if set_name == "P0L":
        return 6
    if set_name == "P0T1" and tok in ("B19", "C19"):
        return 7
    return None


def parse_token(tok):
    """A, A2 or a graft (B7, C7, B19, C19): (seed letter, r_c, R_g)."""
    if tok == "A":
        return "A", RC_A, None
    if tok == "A2":
        return "A", RC_A2, None
    return tok[0], RC_A, float(tok[1:])


def group_id(set_name, delta):
    return f"{set_name}_d{delta:g}"


def mem_gb(N):
    """the process's peak at N^3 nodes: about 2.2 kB per node in the gradient and the reads (measured on toy grids),
    taken at 3 kB per node with 0.15 GB of interpreter."""
    return round(0.15 + 3.0e-6 * N ** 3, 3)


def build_units():
    U = {}
    for s, S in SETS.items():
        for d in S["deltas"]:
            G = group_id(s, d)
            base_ids = [f"{G}_{t}" for t in S["seeds"]]
            nodes = S["N"] ** 3
            for t in S["seeds"]:
                common = dict(set=s, group=G, tok=t, term=S["term"], N=S["N"], L=S["L"], delta=d,
                              cls=CLASS_OF_TERM[S["term"]], trim=trim_item(s, t), mem=mem_gb(S["N"]))
                rid = f"{G}_{t}"
                U[rid] = dict(common, kind="row", cap=CAP_ROW, deps=[], evals=float(nodes * CAP_ROW))
                deps_c = list(base_ids)
                if t in GRAFTS:
                    deps_c += [f"{G}_A_cont", f"{G}_A2_cont"]
                U[rid + "_cont"] = dict(common, kind="cont", cap=CAP_CONT, deps=deps_c, evals=float(nodes * CAP_CONT))
            for t in S["seeds"]:
                if t in GRAFTS:
                    common = dict(U[f"{G}_{t}"])
                    U[f"{G}_{t}_kick"] = dict(common, kind="kick", cap=CAP_KICK,
                                              deps=list(base_ids) + [f"{G}_A_cont", f"{G}_A2_cont", f"{G}_{t}_cont"],
                                              evals=float(nodes * CAP_KICK))
    return U


UNITS = build_units()


def list_rows():
    out = []
    for uid, u in UNITS.items():
        out.append({"id": uid, "part": "0", "cls": u["cls"], "deps": u["deps"], "cap_evals": u["evals"],
                    "trim_item": u["trim"], "mem_gb": u["mem"], "argv": ["--row", uid]})
    return out


def plan_table_check():
    """the sums of cap_evals per unit of the table of section 9 against its printed digits."""
    sums = {"P0-T1, P0-T2 at N = 48": 0.0, "P0-R at N = 64": 0.0, "P0-L at N = 72": 0.0,
            "kicks of DISTINCT rows": 0.0, "continuations of section 3.3": 0.0}
    counts = dict.fromkeys(sums, 0)
    for u in UNITS.values():
        if u["kind"] == "kick":
            k = "kicks of DISTINCT rows"
        elif u["kind"] == "cont":
            k = "continuations of section 3.3"
        elif u["set"] in ("P0T1", "P0T2"):
            k = "P0-T1, P0-T2 at N = 48"
        elif u["set"] == "P0R":
            k = "P0-R at N = 64"
        else:
            k = "P0-L at N = 72"
        sums[k] += u["evals"]
        counts[k] += 1
    plan = {"P0-T1, P0-T2 at N = 48": (30, 1.0e11), "P0-R at N = 64": (4, 3.1e10), "P0-L at N = 72": (4, 4.5e10),
            "kicks of DISTINCT rows": (22, 1.6e10), "continuations of section 3.3": (38, 5.9e10)}
    rows = []
    for k in sums:
        pc, pv = plan[k]
        rows.append(dict(unit=k, count=counts[k], plan_count=pc, evals=sums[k], plan_evals=pv,
                         agrees=(counts[k] == pc and f"{sums[k]:.1e}" == f"{pv:.1e}")))
    tot = sum(sums.values())
    rows.append(dict(unit="part 0", count=sum(counts.values()), plan_count=None, evals=tot, plan_evals=2.5e11,
                     agrees=f"{tot:.1e}" == "2.5e+11"))
    return rows


# ----------------------------------------------------------------------------- the object
def cfg_of(u):
    cfg = I0.base_cfg(seed="A", term=u["term"], stencil="sym", eps=0.0, n=u["N"], L=u["L"], delta=u["delta"],
                      bc="pinned", w2=(W2_T2 if u["term"] == "T2" else I0.W1))
    return cfg


def graft_seed(n, h, delta, tok, override=True):
    """equation (6); every node of the pinned shell set to M_A (r_c = 4) exactly when override is True."""
    X, r_c, Rg = parse_token(tok)
    M_A = I0.seed3(n, h, delta, "A", r_c=RC_A)
    if Rg is None:
        M0 = M_A.copy() if r_c == RC_A else I0.seed3(n, h, delta, "A", r_c=r_c)
    else:
        M_X = I0.seed3(n, h, delta, X, r_c=RC_A)
        Xc, Yc, Zc = I0.coords(n, h)
        r = np.sqrt(Xc * Xc + Yc * Yc + Zc * Zc)
        w = (0.5 * (1.0 - np.tanh((r - Rg) / L_B)))[..., None, None]
        M0 = w * M_X + (1.0 - w) * M_A
    if override:
        shell = I0.pin_shell(n, h)
        M0[shell] = M_A[shell]
    return M0, M_A


def vac_of(delta):
    return np.diag([1.0, delta, 0.0])


def dist(Ma, Mb, Mref, delta, free):
    """||Ma - Mb|| / ||Mref - diag(1, delta, 0)|| over the free nodes."""
    num = float(np.sqrt(np.sum((Ma[free] - Mb[free]) ** 2)))
    den = float(np.sqrt(np.sum((Mref[free] - vac_of(delta)) ** 2)))
    return num / max(den, 1e-300)


# ----------------------------------------------------------------------------- FIRE with checkpoints
class Halt:
    def __init__(self, cap_epoch, guard):
        self.cap_epoch = cap_epoch
        self.guard = guard
        self.term = False

    def reason(self):
        if self.term:
            return "terminated by a signal, state saved"
        if self.cap_epoch is not None and time.time() >= self.cap_epoch:
            return "the wall cap passed, state saved"
        if self.guard is not None:
            try:
                if self.guard.wrap_up():
                    return "power warning, state saved"
            except Exception:  # noqa: BLE001
                pass
        return None


def _save_npz(path, **arrs):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrs)
    os.replace(tmp, path)


def fire_resumable(M_init, cfg, free_mask, max_iter, work, halt=None, state0=None, stops=True, ckpt_every=LOG_EVERY):
    """the FIRE of m5_21_2b_a_instrument.fire, the same update and stop rules line by line (f_tol 1e-8, plateau
    (2000, 1e-10) on the energies logged every 500 iterations, dt0 0.02, dt_max 0.2), with the full state saved to
    work/ckpt.npz every ckpt_every iterations and resumed from it. state0 = (v, dt, alpha, n_up) carries a FIRE
    state on (a continuation). stops=False runs exactly max_iter iterations with no energy (the timing item).
    Returns (M, state, info) with info: stop (f_tol, plateau, max_iter, non-finite, cut), iterations, hist,
    grad_calls, energy_calls, reason."""
    grad, e_parts = I0.grad, I0.e_parts
    f_tol, plateau, log_every, dt_max = F_TOL, PLATEAU, LOG_EVERY, DT_MAX
    ck = None if work is None else Path(work) / "ckpt.npz"
    if ck is not None:
        ck.parent.mkdir(parents=True, exist_ok=True)
    free = free_mask[..., None, None].astype(float)
    resumed = False
    if ck is not None and ck.exists():
        c = np.load(ck, allow_pickle=False)
        M = np.array(c["M"], dtype=float)
        v = np.array(c["v"], dtype=float)
        dt, alpha, n_up = float(c["dt"]), float(c["alpha"]), int(c["n_up"])
        it0 = int(c["it"])
        hist = json.loads(str(c["hist"]))
        n_grad, n_en = int(c["n_grad"]), int(c["n_en"])
        resumes = int(c["resumes"]) + 1
        resumed = True
    else:
        M = np.array(M_init, dtype=float, copy=True)
        if state0 is None:
            v = np.zeros_like(M)
            dt, alpha, n_up = DT0, 0.1, 0
        else:
            v = np.array(state0[0], dtype=float, copy=True)
            dt, alpha, n_up = float(state0[1]), float(state0[2]), int(state0[3])
        it0, hist, n_grad, n_en, resumes = 0, [], 0, 0, 0

    def save(it):
        if ck is not None:
            _save_npz(ck, M=M, v=v, dt=dt, alpha=alpha, n_up=n_up, it=it, hist=np.array(json.dumps(hist)),
                      n_grad=n_grad, n_en=n_en, resumes=resumes)

    F = -grad(M, cfg) * free
    n_grad += 1
    stop = "max_iter"
    reason = None
    it = it0
    if halt is not None and it0 < max_iter:
        reason = halt.reason()
        if reason is not None:
            save(it0)
            return M, (v, dt, alpha, n_up), dict(stop="cut", iterations=it0, hist=hist, grad_calls=n_grad,
                                                  energy_calls=n_en, reason=reason, resumes=resumes, resumed=resumed)
    for it in range(it0 + 1, max_iter + 1):
        P = float(np.sum(F * v))
        if P > 0.0:
            n_up += 1
            vn = np.sqrt(np.sum(v * v))
            fn = np.sqrt(np.sum(F * F))
            v = (1 - alpha) * v + alpha * (F / max(fn, 1e-300)) * vn
            if n_up > 5:
                dt = min(dt * 1.1, dt_max)
                alpha *= 0.99
        else:
            v[:] = 0.0
            dt *= 0.5
            alpha = 0.1
            n_up = 0
        v += dt * F
        M += dt * v
        F = -grad(M, cfg) * free
        n_grad += 1
        if not stops:
            continue
        fmax = float(np.max(np.abs(F)))
        if not np.isfinite(fmax):
            stop = "non-finite"
            break
        if it % log_every == 0 or it == max_iter:
            e_u, e_d, e_v = e_parts(M, cfg)
            n_en += 1
            E = e_u + e_d + e_v
            hist.append({"it": it, "E": float(E), "E_u": float(e_u), "E_d": float(e_d), "E_v": float(e_v),
                         "fmax": fmax, "dt": dt})
            back = plateau[0] // max(log_every, 1)
            if len(hist) > back and abs(E - hist[-1 - back]["E"]) < plateau[1]:
                stop = "plateau"
                break
        if fmax < f_tol:
            stop = "f_tol"
            break
        if it % ckpt_every == 0 and it < max_iter:
            save(it)
            if halt is not None:
                reason = halt.reason()
                if reason is not None:
                    stop = "cut"
                    break
    info = dict(stop=stop, iterations=it, hist=hist, grad_calls=n_grad, energy_calls=n_en, reason=reason,
                resumes=resumes, resumed=resumed)
    return M, (v, dt, alpha, n_up), info


def end_rule(info, E):
    """section 3.3: (word, r, r_infinite)."""
    st = info["stop"]
    if st == "f_tol":
        return "F_TOL", 0.0, False
    if st == "plateau":
        return "PLATEAU", 0.0, False
    if st == "non-finite":
        return "ABNORMAL", None, True
    if st == "cut":
        return "CUT", None, True
    Eit = {h["it"]: h["E"] for h in info["hist"]}
    c = info["iterations"]
    if not all(k in Eit for k in (c, c - WINDOW, c - 2 * WINDOW)):
        return "FALLING", None, True
    d1 = Eit[c - 2 * WINDOW] - Eit[c - WINDOW]
    d2 = Eit[c - WINDOW] - Eit[c]
    if 0.0 <= d2 < d1:
        r = d2 * d2 / (d1 - d2)
        return ("TAIL" if r <= TAIL_REL * E else "FALLING"), float(r), False
    return "FALLING", None, True


def r_of(end):
    """the projected remaining drop of an end file (0 at f_tol or the plateau; inf when infinite or absent)."""
    if end.get("r_infinite", True):
        return math.inf
    return float(end.get("r_proj", math.inf))


# ----------------------------------------------------------------------------- reads
def retention_shells(M, cfg, letter, L):
    c = dict(cfg)
    c["seed"] = letter
    out = []
    lo = 0.0
    Xc, Yc, Zc = I0.coords(cfg["n"], cfg["h"])
    r = np.sqrt(Xc * Xc + Yc * Yc + Zc * Zc)
    del Xc, Yc, Zc
    while lo < L / 2.0:
        hi = lo + SHELL_STEP
        if np.any((r >= lo) & (r <= hi)):
            out.append({"r_lo": lo, "r_hi": hi, **I0.retention(M, c, r_lo=lo, r_hi=hi)})
        lo = hi
    return out


def reads(M, cfg, u, M_seed=None):
    letter = parse_token(u["tok"])[0]
    e_u, e_d, e_v = I0.e_parts(M, cfg)
    E = e_u + e_d + e_v
    cons = I0.consistency(M, cfg)
    cX = dict(cfg)
    cX["seed"] = letter
    cA = dict(cfg)
    cA["seed"] = "A"
    d = dict(E=float(E), E_u=float(e_u), E_d=float(e_d), E_v=float(e_v),
             virial_resid=float((-e_u + e_d + 3 * e_v) / max(E, 1e-300)), u_over_3v=float(e_u / max(3 * e_v, 1e-300)),
             consistency=cons, xstencil_ratio=float(cons["xstencil_ratio"]),
             retention_own=I0.retention(M, cX), retention_A=I0.retention(M, cA),
             retention_own_shells=retention_shells(M, cfg, letter, u["L"]),
             retention_A_shells=retention_shells(M, cfg, "A", u["L"]),
             r_half=float(I0.r_half(M, cfg)), min_gap=float(I0.min_gap(M)), ring=I0.ring_read(M, cfg))
    if M_seed is not None:
        d["E_seed"] = float(I0.e_total(M_seed, cfg))
    return d


# ----------------------------------------------------------------------------- end files
def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else ("inf" if x > 0 else ("-inf" if x < 0 else "nan"))
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    return x


def write_json(path, d):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(jsonable(d), indent=1) + "\n")
    os.replace(tmp, path)


def read_end(rows_dir, uid):
    p = Path(rows_dir) / uid / "end.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def load_field(rows_dir, uid):
    p = Path(rows_dir) / uid / "end_state.npz"
    c = np.load(p, allow_pickle=False)
    return np.array(c["M"], dtype=float), (np.array(c["v"], dtype=float), float(c["dt"]), float(c["alpha"]),
                                           int(c["n_up"]))


def free_of(u):
    return ~I0.pin_shell(u["N"], u["L"] / u["N"])


# ----------------------------------------------------------------------------- section 3.3 and 3.4 logic
def final_id(rows_dir, uid):
    """the row's final end: its continuation when that ran, else the row itself."""
    c = read_end(rows_dir, uid + "_cont")
    if c is not None and c.get("end") not in ("NOT RUN", None) and c.get("ran", False):
        return uid + "_cont"
    return uid


def floors_of(E_A, E_A2, D_AA):
    eps_AA = abs(E_A2 - E_A) / E_A
    return dict(eps_AA=eps_AA, D_AA=D_AA, f_eps=max(10 * eps_AA, FLOOR_EPS_MIN), f_D=max(10 * D_AA, FLOOR_D_MIN),
                c2_met=bool(eps_AA <= C2_EPS and D_AA <= C2_D))


def compare(rows_dir, G, tok, final=True, fields=None):
    """eps, D, the floors and the r of the X row against the A row and the twin of group G. final=True reads the
    final ends (continuations when they ran); False reads the base rows."""
    ids = {}
    for t in ("A", "A2", tok):
        b = f"{G}_{t}"
        ids[t] = final_id(rows_dir, b) if final else b
    ends = {t: read_end(rows_dir, i) for t, i in ids.items()}
    out = dict(ids=ids, ends={t: (e or {}).get("end") for t, e in ends.items()})
    if final:
        # a continuation of the chain that never ended, or that reads CUT (with ran false: from the launcher or
        # from the unit at the cap), makes the word CUT (section 3.4 test 1): never a read against the uncontinued A
        cut = []
        for t in ("A", "A2", tok):
            c = read_end(rows_dir, f"{G}_{t}_cont")
            if c is None or c.get("end") == "CUT":
                cut.append(f"{G}_{t}_cont")
        out["chain_cut"] = cut
    if any(e is None or e.get("end") not in VALID_ENDS for e in ends.values()):
        out["complete"] = False
        return out
    u = UNITS[f"{G}_A"]
    free = free_of(u)
    if fields is None:
        fields = {}
    for t, i in ids.items():
        if i not in fields:
            fields[i] = load_field(rows_dir, i)[0]
    MA, MA2, MX = fields[ids["A"]], fields[ids["A2"]], fields[ids[tok]]
    E_A, E_A2, E_X = ends["A"]["E"], ends["A2"]["E"], ends[tok]["E"]
    D_AA = dist(MA2, MA, MA, u["delta"], free)
    fl = floors_of(E_A, E_A2, D_AA)
    rX, rA, rA2 = r_of(ends[tok]), r_of(ends["A"]), r_of(ends["A2"])
    widen = (rX + rA) / E_A
    out.update(complete=True, E_A=E_A, E_A2=E_A2, E_X=E_X, eps=abs(E_X - E_A) / E_A, signed=(E_X - E_A) / E_A,
               D=dist(MX, MA, MA, u["delta"], free), floors=fl, r_X=rX, r_A=rA, r_A2=rA2, widen=widen,
               f_eps_widened=fl["f_eps"] + widen)
    return out


def continuation_plan(rows_dir, G):
    """section 3.3, step one: which grafts of group G lie below E_A by more than the floor (base ends)."""
    S = SETS[G.split("_d")[0]]
    grafts = [t for t in S["seeds"] if t in GRAFTS]
    fields = {}
    below, cmp_all = [], {}
    for t in grafts:
        c = compare(rows_dir, G, t, final=False, fields=fields)
        cmp_all[t] = {k: c.get(k) for k in ("complete", "ends", "eps", "signed", "D", "widen", "f_eps_widened")}
        if c.get("complete") and (-c["signed"]) > c["f_eps_widened"]:
            below.append(t)
    return dict(triggered=bool(below), below=below, compared=cmp_all)


def cont_decision(rows_dir, uid):
    """whether the continuation unit uid runs, by section 3.3, from its deps' end files."""
    u = UNITS[uid]
    G, tok = u["group"], u["tok"]
    plan = continuation_plan(rows_dir, G)
    if not plan["triggered"]:
        return False, "no graft of the group lies below E_A by more than the floor", plan
    if tok in ("A", "A2"):
        base = read_end(rows_dir, f"{G}_{tok}")
        if base is None or base.get("end") not in VALID_ENDS:
            return False, f"the base row ended {None if base is None else base.get('end')}", plan
        return True, "grafts below E_A: " + ", ".join(plan["below"]), plan
    base = read_end(rows_dir, f"{G}_{tok}")
    if base is None or base.get("end") not in VALID_ENDS:
        return False, f"the base row ended {None if base is None else base.get('end')}", plan
    ca, ca2 = read_end(rows_dir, f"{G}_A_cont"), read_end(rows_dir, f"{G}_A2_cont")
    if ca is None or not ca.get("ran") or ca.get("end") not in VALID_ENDS or \
            ca2 is None or not ca2.get("ran") or ca2.get("end") not in VALID_ENDS:
        return False, "the continued A pair has no usable end", plan
    # the floors from the continued pair; the graft's base end against the continued A end
    MA = load_field(rows_dir, f"{G}_A_cont")[0]
    MA2 = load_field(rows_dir, f"{G}_A2_cont")[0]
    free = free_of(u)
    fl = floors_of(ca["E"], ca2["E"], dist(MA2, MA, MA, u["delta"], free))
    E_X = base["E"]
    widen = (r_of(base) + r_of(ca)) / ca["E"]
    signed = (E_X - ca["E"]) / ca["E"]
    plan["against_continued_A"] = dict(floors=fl, signed=signed, widen=widen)
    if -signed > fl["f_eps"] + widen:
        return True, "still below the continued A end by more than the recomputed floor", plan
    return False, "not below the continued A end by more than the recomputed floor", plan


def word_of(cmp, kick=None):
    """section 3.4 from a compare() result and the kick unit's end (None when not available)."""
    ends = cmp["ends"]
    tags = [ends.get("A"), ends.get("A2")] + [v for k, v in ends.items() if k not in ("A", "A2")]
    if any(e in (None, "CUT", "NOT RUN") for e in tags):
        return dict(test=1, word="CUT")
    if cmp.get("chain_cut"):
        return dict(test=1, word="CUT", note="a continuation of the chain reads CUT: " + ", ".join(cmp["chain_cut"]))
    if any(e == "ABNORMAL" for e in tags):
        return dict(test=None, word="ABNORMAL: no word (a row of the comparison ended with non-finite forces)")
    if any(e == "FALLING" for e in tags):
        return dict(test=2, word="NOT CONVERGED")
    tail = " (tail)" if any(e == "TAIL" for e in tags) else ""
    fl = cmp["floors"]
    if not fl["c2_met"]:
        return dict(test=None, word="no label (control C2 not met: the floors are not set)" + tail)
    eps, D, fe = cmp["eps"], cmp["D"], cmp["f_eps_widened"]
    if eps <= fe and D <= fl["f_D"]:
        return dict(test=3, word="ONTO A" + tail)
    if eps - cmp["widen"] > DISTINCT_EPS and D > MERGER_D:
        if kick is None or kick.get("end") in (None, "CUT", "NOT RUN"):
            return dict(test=1, word="CUT", note="the kicked continuation of test 4 did not run to an end",
                        needs_kick=True)
        ke = kick.get("end")
        if ke == "ABNORMAL" or "kick_E" not in kick:
            return dict(test=None, word="ABNORMAL: no word (the kicked arm ended with non-finite forces)")
        Ek, Dk, EX = kick["kick_E"], kick["kick_D"], cmp["E_X"]
        ktail = " (tail)" if (tail or ke == "TAIL") else ""
        if Ek < EX * (1 - KICK_E_REL):
            return dict(test=5, word="DISTINCT, LEFT ON A KICK" + ktail)
        if ke == "FALLING":
            return dict(test=None, word="no label (the kicked arm FALLING)" + tail)
        if ke in SETTLED_ENDS and abs(Ek - EX) <= KICK_E_REL * EX and Dk <= KICK_D:
            side = "lower than A" if cmp["E_X"] < cmp["E_A"] else "higher than A"
            return dict(test=4, word=f"DISTINCT, HELD, {side}" + ktail)
    s = cmp["signed"]
    e_w = "BELOW THE A END" if s < -fe else ("ABOVE THE A END" if s > fe else "LEVEL WITH THE A END")
    d_w = "NEAR A" if D <= MERGER_D else "FAR FROM A"
    return dict(test=6, word=f"{e_w}, {d_w}" + tail)


def needs_kick(cmp):
    if not cmp.get("complete"):
        return False
    return bool(word_of(cmp, kick=None).get("needs_kick"))


def decide_graft(rows_dir, G, tok):
    """the word of one graft row from the end files and fields (the reader of the report)."""
    cmp = compare(rows_dir, G, tok, final=True)
    kick = read_end(rows_dir, f"{G}_{tok}_kick")
    base = read_end(rows_dir, f"{G}_{tok}")
    if base is None or base.get("end") in ("CUT", "NOT RUN", None):
        return dict(compare=cmp, word="CUT", test=1)
    if not cmp.get("complete"):
        w = word_of(cmp)
        return dict(compare=cmp, **w)
    w = word_of(cmp, kick=kick)
    return dict(compare=cmp, **w)


# ----------------------------------------------------------------------------- the kick of test 4
IU3 = np.triu_indices(3)


def kick_field(M, free_mask, cfg, seed, excess=KICK_EXCESS, amp=KICK_AMP0):
    """N(0, 1) on the six upper entries of every free node, symmetrized, scaled by three secant steps on the
    quadratic scaling so that E(M + kick) - E(M) = excess * max(1, |E(M)|) (the sizing of M5.32 R25-K)."""
    rng = np.random.default_rng(seed)
    nf = int(free_mask.sum())
    noise = amp * rng.standard_normal((nf, 6))

    def build(nz):
        blk = np.zeros((nf, 3, 3))
        blk[:, IU3[0], IU3[1]] = nz
        blk = blk + blk.swapaxes(-1, -2) - np.einsum("...ii->...i", blk)[..., None] * np.eye(3)
        Mk = M.copy()
        Mk[free_mask] = Mk[free_mask] + blk
        return Mk

    E0 = float(I0.e_total(M, cfg))
    target = excess * max(1.0, abs(E0))
    Mk = build(noise)
    scale = 1.0
    for _ in range(3):
        exc = float(I0.e_total(Mk, cfg)) - E0
        if exc <= 0:
            break
        f = math.sqrt(target / exc)
        noise, scale = noise * f, scale * f
        Mk = build(noise)
    Ek = float(I0.e_total(Mk, cfg))
    return Mk, dict(E0=E0, E_kicked=Ek, excess_rel=(Ek - E0) / max(1.0, abs(E0)), amp=amp * scale, seed=int(seed))


# ----------------------------------------------------------------------------- one unit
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
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        f.write(line + "\n")
        f.flush()
    return log


def read_cap(cap_file=CAP_FILE):
    return float(Path(cap_file).read_text().split()[0])


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on this platform


def finish_fire(uid, u, out, cfg, M, state, info, log, extra, t0, M_seed=None):
    E_now = None
    if info["stop"] not in ("non-finite", "cut"):
        E_now = float(I0.e_total(M, cfg))
    word, r, rinf = end_rule(info, E_now if E_now is not None else 0.0)
    nodes = u["N"] ** 3
    d = dict(id=uid, part="0", unit=u["kind"], set=u["set"], group=u["group"], seed_token=u["tok"], term=u["term"],
             delta=u["delta"], n=u["N"], L=u["L"], h=u["L"] / u["N"], w2=cfg["w2"], cap=u["cap"],
             end=word, stop=info["stop"], iterations=info["iterations"], evals=float(info["grad_calls"] * nodes),
             grad_calls=info["grad_calls"], energy_calls=info["energy_calls"], r_proj=r, r_infinite=rinf,
             tail_bar=(TAIL_REL * E_now if E_now is not None else None), hist_tail=info["hist"][-9:],
             resumes=info["resumes"], ran=True, **extra)
    if word == "CUT":
        d["reason"] = info["reason"]
        d["checkpoint"] = "ckpt.npz"
    if word not in ("CUT", "ABNORMAL"):
        d.update(reads(M, cfg, u, M_seed=M_seed))
    if word != "CUT":
        _save_npz(out / "end_state.npz", M=M, v=state[0], dt=state[1], alpha=state[2], n_up=state[3])
        d["field"] = "end_state.npz"
    d["wall_s_this_process"] = time.time() - t0
    d["peak_rss_gb"] = peak_gb()
    return d


def run_unit(uid, out, cap_epoch):
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ef = out / "end.json"
    if ef.exists():
        print("already ended:", json.loads(ef.read_text()).get("end"))
        return
    u = UNITS[uid]
    rows_dir = out.parent
    log = make_logger(out / "log.txt")
    log(f"starts {uid} kind {u['kind']} set {u['set']} delta {u['delta']} seed {u['tok']} N {u['N']} L {u['L']}")
    base = dict(id=uid, part="0", unit=u["kind"], set=u["set"], group=u["group"], seed_token=u["tok"],
                term=u["term"], delta=u["delta"], n=u["N"], L=u["L"], evals=0.0, ran=False)
    if time.time() >= cap_epoch and not (out / "ckpt.npz").exists():
        write_json(ef, dict(base, end="CUT", reason="not started before the wall cap"))
        log("END CUT (not started before the wall cap)")
        return
    guard = power_guard(log)
    halt = Halt(cap_epoch, guard)

    def on_term(signum, frame):
        halt.term = True
    signal.signal(signal.SIGTERM, on_term)
    cfg = cfg_of(u)
    free = free_of(u)
    try:
        extra = {}
        state0 = None
        M_seed = None
        if u["kind"] == "row":
            M_init, _ = graft_seed(u["N"], cfg["h"], u["delta"], u["tok"])
            M_seed = M_init
            X, r_c, Rg = parse_token(u["tok"])
            extra.update(seed=X, r_c=r_c, R_g=Rg, l_b=L_B)
        elif u["kind"] == "cont":
            dec_path = out / "decision.json"
            if dec_path.exists():
                dec = json.loads(dec_path.read_text())
                go, why = dec["go"], dec["why"]
            else:
                go, why, plan = cont_decision(rows_dir, uid)
                write_json(dec_path, dict(go=go, why=why, plan=plan))
            if not go:
                write_json(ef, dict(base, end="NOT RUN", reason=why))
                log(f"END NOT RUN: {why}")
                return
            base_id = uid[:-len("_cont")]
            M_init, state0 = load_field(rows_dir, base_id)
            extra.update(continues=base_id, why=why)
        else:   # kick
            G, tok = u["group"], u["tok"]
            dec_path = out / "decision.json"
            if dec_path.exists():
                dec = json.loads(dec_path.read_text())
            else:
                cmp = compare(rows_dir, G, tok, final=True)
                base_end = read_end(rows_dir, f"{G}_{tok}")
                dec = dict(compare=cmp, go=bool(base_end is not None and base_end.get("end") in VALID_ENDS
                                                and needs_kick(cmp)))
                if not dec["go"]:
                    dec["word_without_kick"] = word_of(cmp) if cmp.get("complete") else \
                        {"word": "CUT" if base_end is None or base_end.get("end") in ("CUT", "NOT RUN") else
                         word_of(cmp)["word"]}
                write_json(dec_path, dec)
            if not dec["go"]:
                why = "test 4 does not apply: " + str(dec.get("word_without_kick", {}).get("word"))
                write_json(ef, dict(base, end="NOT RUN", reason=why, decision=dec))
                log(f"END NOT RUN: {why}")
                return
            src = dec["compare"]["ids"][tok]
            MX = load_field(rows_dir, src)[0]
            if (out / "ckpt.npz").exists():
                M_init, kinfo = None, json.loads((out / "kick.json").read_text())
            else:
                M_init, kinfo = kick_field(MX, free, cfg, seed=zlib.crc32(uid.encode()))
                write_json(out / "kick.json", kinfo)
            extra.update(kicked_from=src, kick=kinfo, decision=dec)
        M, state, info = fire_resumable(M_init, cfg, free, u["cap"], out, halt=halt, state0=state0)
        if info["resumed"]:
            log(f"resumed from the checkpoint (resume {info['resumes']})")
        d = finish_fire(uid, u, out, cfg, M, state, info, log, extra, t0, M_seed=M_seed)
        if u["kind"] == "kick" and d["end"] in VALID_ENDS:
            src = extra["kicked_from"]
            MX = load_field(rows_dir, src)[0]
            d["kick_E"] = d["E"]
            d["kick_D"] = dist(M, MX, MX, u["delta"], free)
            d["kick_E_rel"] = (d["E"] - extra["decision"]["compare"]["E_X"]) / extra["decision"]["compare"]["E_X"]
        write_json(ef, d)
        log(f"END {d['end']} it {d['iterations']} E {d.get('E')} r {d.get('r_proj')} stop {d['stop']}")
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        log(tb)
        write_json(ef, dict(base, end="ABNORMAL", reason=f"exception: {e!r}", traceback=tb))


# ----------------------------------------------------------------------------- the timing item
def timing(cls, out):
    """200 FIRE iterations of the class's item; wall time and counts only, the state discarded."""
    if cls == "P0_FIRE_T1":
        uid = "P0L_d0.3_B19"
    elif cls == "P0_FIRE_T2":
        uid = "P0T2_d0.3_B7"
    else:
        raise SystemExit(f"unknown class {cls}")
    u = UNITS[uid]
    cfg = cfg_of(u)
    free = free_of(u)
    t0 = time.time()
    M_init, _ = graft_seed(u["N"], cfg["h"], u["delta"], u["tok"])
    t1 = time.time()
    _, _, info = fire_resumable(M_init, cfg, free, 200, None, halt=None, stops=False)
    t2 = time.time()
    nodes = u["N"] ** 3
    write_json(out, dict(cls=cls, nodes=nodes, iterations=200, evals=float(nodes * info["grad_calls"]),
                         wall_s=t2 - t1, setup_s=t1 - t0, item=uid, grad_calls=info["grad_calls"]))


# ----------------------------------------------------------------------------- controls
def _bad_grad_factory(good):
    def bad(M, cfg):
        G = good(M, cfg)
        off = ~np.eye(3, dtype=bool)
        G = G.copy()
        G[..., off] *= 0.5
        return G
    return bad


def control_c1(out):
    """the census gates of M5.21.2b rerun (their own thresholds), the output redirected to this control's folder;
    the failing input: a gradient whose off-diagonal entries lack their factor 2."""
    out = Path(out)
    res = {"id": "C1"}
    good_data, good_grad = I0.DATA, I0.grad
    try:
        (out / "gates").mkdir(parents=True, exist_ok=True)
        I0.DATA = str(out / "gates")
        with contextlib.redirect_stdout(io.StringIO()):
            g = I0.gates()
        (out / "fail").mkdir(parents=True, exist_ok=True)
        I0.DATA = str(out / "fail")
        I0.grad = _bad_grad_factory(good_grad)
        with contextlib.redirect_stdout(io.StringIO()):
            gb = I0.gates()
    finally:
        I0.DATA, I0.grad = good_data, good_grad
    def num(d, pre=None, suf=None):
        """the numeric entries only (the gates' own *_pass flags excluded)."""
        return [v for k, v in d.items() if not k.endswith("_pass") and not isinstance(v, (bool, list))
                and (pre is None or k.startswith(pre)) and (suf is None or k.endswith(suf))]
    g0 = max(num(g, "g0_"))
    g0b = max(num(gb, "g0_"))
    res.update(met=bool(g["g0_pass"] and g["adj_pass"] and g["g1_pass"] and g["g2_pass"]),
               gates={k: g[k] for k in ("g0_pass", "adj_pass", "g1_pass", "g2_pass")}, g0_max=g0,
               adj_max=max(num(g, "adj_")), so3_max=max(num(g, suf="_so3")),
               negctrl_min=min(num(g, suf="_negctrl")), vac_max=max(abs(v) for v in num(g, "g2_")),
               bars=dict(adj=1e-12, g0=5e-6, so3=1e-10, negctrl_above=1e-6, vac=1e-12),
               fail_input="gradient with the off-diagonal entries halved", fail_g0_max=g0b,
               fail_input_fails=bool(not gb["g0_pass"]))
    return res


def control_c2(out, post=False, rows_dir=None):
    """C2 before the rows: in every group the twin's start differs from A's (the failing input, a twin seeded with
    r_c = 4, starts identical and gives zero floors). With post=True: eps_AA <= 1e-6 and D_AA <= 1e-2 per group on
    the final ends (the plan's known answer), from the end files."""
    res = {"id": "C2", "post": bool(post)}
    groups = {}
    for s, S in SETS.items():
        for d in S["deltas"]:
            G = group_id(s, d)
            u = UNITS[f"{G}_A"]
            h = u["L"] / u["N"]
            free = free_of(u)
            MA, _ = graft_seed(u["N"], h, d, "A")
            MA2, _ = graft_seed(u["N"], h, d, "A2")
            cu = cfg_of(u)
            g = dict(seed_D=dist(MA2, MA, MA, d, free), seed_dE=float(I0.e_total(MA2, cu) - I0.e_total(MA, cu)))
            if post:
                ia, ia2 = final_id(rows_dir, f"{G}_A"), final_id(rows_dir, f"{G}_A2")
                ea, ea2 = read_end(rows_dir, ia), read_end(rows_dir, ia2)
                if ea and ea2 and ea.get("end") in VALID_ENDS and ea2.get("end") in VALID_ENDS:
                    fl = floors_of(ea["E"], ea2["E"], dist(load_field(rows_dir, ia2)[0], load_field(rows_dir, ia)[0],
                                                           load_field(rows_dir, ia)[0], d, free))
                    g.update(ends=[ea["end"], ea2["end"]], **fl)
                else:
                    g.update(ends=[(ea or {}).get("end"), (ea2 or {}).get("end")], c2_met=False)
            groups[G] = g
    # the failing input: a twin seeded with r_c = 4
    u = UNITS["P0T1_d0.3_A"]
    free = free_of(u)
    MA, _ = graft_seed(u["N"], 1.0, 0.3, "A")
    MA2bad = I0.seed3(u["N"], 1.0, 0.3, "A", r_c=4.0)
    MA2bad[~free] = MA[~free]
    bad_D = dist(MA2bad, MA, MA, 0.3, free)
    pre_met = all(g["seed_D"] > 0.0 for g in groups.values())
    res.update(groups=groups, pre_met=bool(pre_met), fail_input="twin seeded with r_c = 4", fail_seed_D=bad_D,
               fail_input_fails=bool(not bad_D > 0.0))
    res["met"] = bool(pre_met and (not post or all(g.get("c2_met") for g in groups.values())))
    return res


def check_graft(M0, M_A, M_X, r, Rg, shell, tol=1e-5):
    inner = r < Rg - 6.0
    outer = r > Rg + 6.0
    dX = float(np.max(np.sqrt(np.sum((M0[inner] - M_X[inner]) ** 2, axis=(-1, -2))))) if inner.any() else 0.0
    dA = float(np.max(np.sqrt(np.sum((M0[outer] - M_A[outer]) ** 2, axis=(-1, -2))))) if outer.any() else 0.0
    bitwise = bool(np.array_equal(M0[shell], M_A[shell]))
    return dict(n_inner=int(inner.sum()), n_outer=int(outer.sum()), inner_max=dX, outer_max=dA, shell_bitwise=bitwise,
                met=bool(dX <= tol and dA <= tol and bitwise))


def control_c3(out):
    """the graft (6) on every graft row's start: at r < R_g - 6 equal to M_X within 1e-5 (Frobenius per node), at
    r > R_g + 6 equal to M_A within 1e-5, the shell equal to M_A bitwise; for A and A2 the shell bitwise. The failing
    input: the shell of R_g = 19 in the box of 48 taken from M_0 without the override."""
    res = {"id": "C3", "rows": {}}
    ok = True
    for uid, u in UNITS.items():
        if u["kind"] != "row":
            continue
        n, h, d = u["N"], u["L"] / u["N"], u["delta"]
        M0, M_A = graft_seed(n, h, d, u["tok"])
        shell = I0.pin_shell(n, h)
        X, r_c, Rg = parse_token(u["tok"])
        if Rg is None:
            c = dict(shell_bitwise=bool(np.array_equal(M0[shell], M_A[shell])))
            c["met"] = c["shell_bitwise"]
        else:
            M_X = I0.seed3(n, h, d, X, r_c=RC_A)
            Xc, Yc, Zc = I0.coords(n, h)
            r = np.sqrt(Xc * Xc + Yc * Yc + Zc * Zc)
            c = check_graft(M0, M_A, M_X, r, Rg, shell)
        res["rows"][uid] = c
        ok = ok and c["met"]
    u = UNITS["P0T1_d0.3_B19"]
    n, h = u["N"], 1.0
    M0b, M_A = graft_seed(n, h, 0.3, "B19", override=False)
    shell = I0.pin_shell(n, h)
    M_X = I0.seed3(n, h, 0.3, "B", r_c=RC_A)
    Xc, Yc, Zc = I0.coords(n, h)
    r = np.sqrt(Xc * Xc + Yc * Yc + Zc * Zc)
    cb = check_graft(M0b, M_A, M_X, r, 19.0, shell)
    cb["shell_max_dev"] = float(np.max(np.abs(M0b[shell] - M_A[shell])))
    res.update(met=bool(ok), fail_input="P0T1_d0.3_B19 with the shell taken from M_0 (no override)", fail=cb,
               fail_input_fails=bool(not cb["met"]))
    return res


def run_control(cid, out, post=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    prev = out / "result.json"
    tries = 1
    if prev.exists():
        tries = int(json.loads(prev.read_text()).get("try", 0)) + 1
    if cid == "C1":
        res = control_c1(out)
    elif cid == "C2":
        res = control_c2(out, post=post, rows_dir=K_DIR / "rows")
    elif cid == "C3":
        res = control_c3(out)
    else:
        raise SystemExit(f"unknown control {cid} (part 0 owns C1, C2, C3)")
    res["try"] = tries
    res["wall_s"] = time.time() - t0
    res["finished_epoch"] = time.time()
    write_json(out / "result.json", res)
    hist = out / "tries.jsonl"
    with open(hist, "a") as f:
        f.write(json.dumps(jsonable(res)) + "\n")
    print(json.dumps(jsonable({k: res[k] for k in ("id", "met", "try", "fail_input_fails")})))


# ----------------------------------------------------------------------------- self-test (toy sizes only)
def selftest():
    results = {}
    rng = np.random.default_rng(5)

    def rec(name, ok, **kw):
        results[name] = dict(ok=bool(ok), **kw)
        print(f"{'PASS' if ok else 'FAIL'} {name} {json.dumps(jsonable(kw))}", flush=True)

    # 1. FIRE: the same trajectory as the instrument's fire, bitwise (toy n = 12, 1200 iterations)
    n, L = 12, 12.0
    cfg = I0.base_cfg(n=n, L=L, delta=0.3)
    M0, _ = graft_seed(n, 1.0, 0.3, "B7")
    free = ~I0.pin_shell(n, 1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        Mi, _, ii = I0.fire(M0, cfg, free, max_iter=1200, log_every=500)
    Mm, _, im = fire_resumable(M0, cfg, free, 1200, None)
    rec("fire_bitwise", np.array_equal(Mi, Mm) and ii["stop"] == im["stop"], stop=im["stop"],
        maxdiff=float(np.max(np.abs(Mi - Mm))))
    # 2. checkpoint and resume reproduce the trajectory bitwise
    import tempfile
    with tempfile.TemporaryDirectory(dir=str(K_DIR / "b0")) as td:
        td = Path(td)
        class HaltAfter(Halt):
            def __init__(self, k):
                super().__init__(None, None)
                self.k = k

            def reason(self):
                self.k -= 1
                return "test cut" if self.k <= 0 else None

        # the toy reaches f_tol near 460 iterations: checkpoints every 100 there (500 in the rows)
        Ma, _, ia = fire_resumable(M0, cfg, free, 1000, td / "a", ckpt_every=100)
        (td / "c").mkdir()
        Mc1, _, ic1 = fire_resumable(M0, cfg, free, 1000, td / "c", halt=HaltAfter(3), ckpt_every=100)
        Mc2, _, ic2 = fire_resumable(M0, cfg, free, 1000, td / "c", halt=Halt(None, None), ckpt_every=100)
        rec("resume_bitwise", ic1["stop"] == "cut" and ic1["iterations"] == 200 and ic2["resumed"]
            and np.array_equal(Ma, Mc2) and ic2["iterations"] == ia["iterations"],
            cut_at=ic1["iterations"], end_it=ic2["iterations"], stop=ic2["stop"])
        # T2 path too (eigh in the potential): resume bitwise
        cfg2 = I0.base_cfg(n=n, L=L, delta=0.1, term="T2", w2=W2_T2)
        Mt, _, _ = fire_resumable(M0, cfg2, free, 700, td / "t1")
        (td / "t2").mkdir()
        _, _, ict = fire_resumable(M0, cfg2, free, 700, td / "t2", halt=HaltAfter(2), ckpt_every=100)
        Mt2, _, _ = fire_resumable(M0, cfg2, free, 700, td / "t2", ckpt_every=100)
        rec("resume_bitwise_T2", ict["iterations"] == 100 and np.array_equal(Mt, Mt2), it=ict["iterations"])
        # a continuation carries the FIRE state: two halves equal one run
        Mh, sh, ih = fire_resumable(M0, cfg, free, 200, None)
        Mh2, _, _ = fire_resumable(Mh, cfg, free, 200, None, state0=sh)
        Mf, _, _ = fire_resumable(M0, cfg, free, 400, None)
        rec("continuation_carries_state", np.array_equal(Mh2, Mf),
            maxdiff=float(np.max(np.abs(Mh2 - Mf))))
    # 3. the graft (6) and the shell override (toy n = 24, R_g = 7 and 4)
    n3 = 24
    for tok in ("B7", "C7"):
        Mg, MA = graft_seed(n3, 1.0, 0.3, tok)
        X, _, Rg = parse_token(tok)
        MX = I0.seed3(n3, 1.0, 0.3, X)
        Xc, Yc, Zc = I0.coords(n3, 1.0)
        r = np.sqrt(Xc * Xc + Yc * Yc + Zc * Zc)
        shell = I0.pin_shell(n3, 1.0)
        c = check_graft(Mg, MA, MX, r, Rg, shell)
        Mb, _ = graft_seed(n3, 1.0, 0.3, tok, override=False)
        cb = check_graft(Mb, MA, MX, r, Rg, shell)
        w7 = 0.5 * (1 - np.tanh(0.0))
        rec(f"graft_{tok}", c["met"] and not cb["shell_bitwise"] and abs(w7 - 0.5) < 1e-15, **c)
    Ma2, MA = graft_seed(n3, 1.0, 0.3, "A2")
    shell = I0.pin_shell(n3, 1.0)
    rec("twin_shell_is_A", np.array_equal(Ma2[shell], MA[shell]) and not np.array_equal(Ma2, MA))
    # 4. the end rule
    def mk(E):
        return dict(stop="max_iter", iterations=6000, hist=[{"it": 2000, "E": E[0]}, {"it": 4000, "E": E[1]},
                                                             {"it": 6000, "E": E[2]}])
    w1 = end_rule(mk([10.0, 9.0, 8.99999]), 9.0)            # d1 1, d2 1e-5: r = 1e-10 / (1 - 1e-5) -> TAIL
    w2 = end_rule(mk([10.0, 9.99, 9.98]), 9.98)              # d2 = d1: infinite -> FALLING
    w3 = end_rule(mk([10.0, 9.0, 8.5]), 8.5)                 # r = 0.25 / 0.5 = 0.5 > 8.5e-6 -> FALLING
    w4 = end_rule(mk([10.0, 9.0, 9.1]), 9.1)                 # rising: infinite
    w5 = end_rule(dict(stop="f_tol", iterations=10, hist=[]), 1.0)
    rec("end_rule", w1[0] == "TAIL" and w2[0] == "FALLING" and w2[2] and w3[0] == "FALLING" and abs(w3[1] - 0.5) < 1e-12
        and w4[2] and w5 == ("F_TOL", 0.0, False), w=[w1, w2, w3, w4, w5])
    # 5. the words on synthetic comparisons
    def cmpd(eX=5.0, eA=5.0, eA2=5.0, D=0.0, DAA=0.0, ends=("F_TOL", "F_TOL", "F_TOL"), rX=0.0, rA=0.0):
        fl = floors_of(eA, eA2, DAA)
        return dict(complete=True, ends={"A": ends[0], "A2": ends[1], "B7": ends[2]}, E_A=eA, E_X=eX,
                    eps=abs(eX - eA) / eA, signed=(eX - eA) / eA, D=D, floors=fl, widen=(rX + rA) / eA,
                    f_eps_widened=fl["f_eps"] + (rX + rA) / eA)
    cases = [
        (cmpd(ends=("CUT", "F_TOL", "F_TOL")), None, "CUT"),
        (cmpd(ends=("F_TOL", "FALLING", "F_TOL")), None, "NOT CONVERGED"),
        (cmpd(eX=5.0000001, D=1e-4), None, "ONTO A"),
        (cmpd(eX=5.0000001, D=1e-4, ends=("TAIL", "F_TOL", "F_TOL")), None, "ONTO A (tail)"),
        (cmpd(eA2=5.1), None, "no label (control C2 not met: the floors are not set)"),
        (cmpd(eX=4.9, D=0.3), {"end": "F_TOL", "kick_E": 4.9, "kick_D": 0.001}, "DISTINCT, HELD, lower than A"),
        (cmpd(eX=5.1, D=0.3), {"end": "PLATEAU", "kick_E": 5.1, "kick_D": 0.001}, "DISTINCT, HELD, higher than A"),
        (cmpd(eX=5.1, D=0.3), {"end": "F_TOL", "kick_E": 5.0, "kick_D": 0.2}, "DISTINCT, LEFT ON A KICK"),
        (cmpd(eX=5.1, D=0.3), {"end": "F_TOL", "kick_E": 5.2, "kick_D": 0.2}, "ABOVE THE A END, FAR FROM A"),
        (cmpd(eX=5.1, D=0.3), None, "CUT"),
        (cmpd(eX=4.99, D=0.05), None, "BELOW THE A END, NEAR A"),
        (cmpd(eX=5.0000001, D=0.5), None, "LEVEL WITH THE A END, FAR FROM A"),
        (cmpd(eX=4.999, D=0.01, rX=0.01), None, "LEVEL WITH THE A END, NEAR A"),
        (cmpd(ends=("ABNORMAL", "F_TOL", "F_TOL")), None,
         "ABNORMAL: no word (a row of the comparison ended with non-finite forces)"),
        (cmpd(eX=5.1, D=0.3), {"end": "TAIL", "kick_E": 5.1, "kick_D": 0.001}, "DISTINCT, HELD, higher than A (tail)"),
        (cmpd(eX=5.1, D=0.3), {"end": "FALLING", "kick_E": 5.1, "kick_D": 0.001}, "no label (the kicked arm FALLING)"),
        (cmpd(eX=5.1, D=0.3), {"end": "FALLING", "kick_E": 5.0, "kick_D": 0.2}, "DISTINCT, LEFT ON A KICK"),
        (cmpd(eX=5.1, D=0.3), {"end": "ABNORMAL"}, "ABNORMAL: no word (the kicked arm ended with non-finite forces)"),
        (cmpd(eX=5.1, D=0.3), {"end": "CUT", "ran": True}, "CUT"),
        (dict(cmpd(eX=5.0000001, D=1e-4), chain_cut=["P0T1_d0.3_A_cont"]), None, "CUT"),
    ]
    bad = []
    for c, k, want in cases:
        got = word_of(c, kick=k)["word"]
        if got != want:
            bad.append((want, got))
    rec("words", not bad, n=len(cases), wrong=bad)
    # 6. the kick sizing (toy, a relaxed-ish field) and the distance
    Mr, _, _ = fire_resumable(M0, cfg, free, 300, None)
    Mk, kinfo = kick_field(Mr, free, cfg, seed=7)
    rec("kick_size", abs(kinfo["excess_rel"] - KICK_EXCESS) < 2e-3 and np.array_equal(Mk[~free], Mr[~free])
        and np.allclose(Mk, Mk.swapaxes(-1, -2)), **kinfo)
    rec("distance", dist(Mr, Mr, Mr, 0.3, free) == 0.0 and dist(Mk, Mr, Mr, 0.3, free) > 0.0)
    # 7. the failing gradient of C1 differs on a toy (the gates themselves are the control, not run here)
    Mt = rng.normal(size=(6, 6, 6, 3, 3))
    Mt = 0.5 * (Mt + Mt.swapaxes(-1, -2))
    ct = I0.base_cfg(n=6, L=9.0)
    Vt = rng.normal(size=Mt.shape)
    Vt = 0.5 * (Vt + Vt.swapaxes(-1, -2))
    t = 1e-30
    de = I0.e_total(Mt + 1j * t * Vt, ct).imag / t
    good = float(np.sum(I0.grad(Mt, ct) * Vt))
    badv = float(np.sum(_bad_grad_factory(I0.grad)(Mt, ct) * Vt))
    rec("c1_fail_input_differs", abs(good - de) / abs(de) < 1e-10 and abs(badv - de) / abs(de) > 1e-3,
        good=abs(good - de) / abs(de), bad=abs(badv - de) / abs(de))
    # 8. the continuation rule and the decision on synthetic end files and toy fields
    with tempfile.TemporaryDirectory(dir=str(K_DIR / "b0")) as td:
        rd = Path(td)
        ok8 = _selftest_decisions(rd)
        rec("continuation_and_kick_rules", ok8[0], detail=ok8[1])
    # 9. the row list against the plan's table of section 9
    tab = plan_table_check()
    rec("row_list_vs_plan", all(r["agrees"] for r in tab), table=tab)
    ids = [r["id"] for r in list_rows()]
    deps_ok = all(d in UNITS for u in UNITS.values() for d in u["deps"])
    rec("row_list_shape", len(ids) == len(set(ids)) == 38 + 38 + 22 and deps_ok, units=len(ids))
    # 10. the instrument gradient on a toy graft (central differences, T1 and T2)
    for term in ("T1", "T2"):
        cg = I0.base_cfg(n=10, L=10.0, delta=0.1, term=term, w2=W2_T2)
        Mq, _ = graft_seed(10, 1.0, 0.1, "C7")
        Mq = Mq + 1e-3 * rng.normal(size=Mq.shape)
        Mq = 0.5 * (Mq + Mq.swapaxes(-1, -2))
        Vq = rng.normal(size=Mq.shape)
        Vq = 0.5 * (Vq + Vq.swapaxes(-1, -2))
        s = 1e-5
        fd = (I0.e_total(Mq + s * Vq, cg) - I0.e_total(Mq - s * Vq, cg)) / (2 * s)
        an = float(np.sum(I0.grad(Mq, cg) * Vq))
        rec(f"grad_fd_{term}", abs(fd - an) / abs(fd) < 1e-6, rel=abs(fd - an) / abs(fd))
    # 11. the unit runner end to end on a toy group (N = 12, short caps): rows, continuations, kicks, end files
    with tempfile.TemporaryDirectory(dir=str(K_DIR / "b0")) as td:
        ok11, det11 = _selftest_units(Path(td))
        rec("units_end_to_end_toy", ok11, detail=det11)
    allok = all(v["ok"] for v in results.values())
    print("SELFTEST", "GREEN" if allok else "RED", flush=True)
    return allok, results


def _selftest_units(rd):
    """run_unit on the group P0T1_d0.3 shrunk to N = 12, L = 12 with caps 1200, 600, 600 (a toy, not a row)."""
    G = "P0T1_d0.3"
    saved = {k: dict(v) for k, v in UNITS.items()}
    det = {}
    try:
        for uid in list(UNITS):
            if UNITS[uid]["group"] == G:
                cap = {"row": 1200, "cont": 600, "kick": 600}[UNITS[uid]["kind"]]
                UNITS[uid] = dict(UNITS[uid], N=12, L=12.0, cap=cap)
        rows = rd / "rows"
        order = [u for u in UNITS if UNITS[u]["group"] == G and UNITS[u]["kind"] == "row"]
        order += [u for u in UNITS if UNITS[u]["group"] == G and UNITS[u]["kind"] == "cont" and
                  UNITS[u]["tok"] in ("A", "A2")]
        order += [u for u in UNITS if UNITS[u]["group"] == G and UNITS[u]["kind"] == "cont" and
                  UNITS[u]["tok"] not in ("A", "A2")]
        order += [u for u in UNITS if UNITS[u]["group"] == G and UNITS[u]["kind"] == "kick"]
        with contextlib.redirect_stdout(io.StringIO()):
            for uid in order:
                run_unit(uid, rows / uid, time.time() + 3600)
            run_unit(order[0], rows / order[0], time.time() + 3600)      # already ended: no change
            run_unit("P0T1_d0.1_A", rd / "cut" / "P0T1_d0.1_A", time.time() - 1)
        ends = {u: read_end(rows, u) for u in order}
        det["ends"] = {u: (e or {}).get("end") for u, e in ends.items()}
        # the run paths of a continuation and a kick, forced by a stored decision (the toy collapses onto A)
        for uid in (f"{G}_B7_cont", f"{G}_B7_kick"):
            (rows / uid / "end.json").unlink()
        write_json(rows / f"{G}_B7_cont" / "decision.json", dict(go=True, why="forced in the toy", plan={}))
        with contextlib.redirect_stdout(io.StringIO()):
            run_unit(f"{G}_B7_cont", rows / f"{G}_B7_cont", time.time() + 3600)
            write_json(rows / f"{G}_B7_kick" / "decision.json",
                       dict(go=True, compare=compare(rows, G, "B7", final=True)))
            run_unit(f"{G}_B7_kick", rows / f"{G}_B7_kick", time.time() + 3600)
        ec, ek = read_end(rows, f"{G}_B7_cont"), read_end(rows, f"{G}_B7_kick")
        det["forced"] = dict(cont=ec["end"], cont_from=ec.get("continues"), kick=ek["end"], kick_D=ek.get("kick_D"),
                             kick_excess=ek.get("kick", {}).get("excess_rel"), final=final_id(rows, f"{G}_B7"))
        det["forced_word"] = decide_graft(rows, G, "B7")["word"]
        det["cut_not_started"] = read_end(rd / "cut", "P0T1_d0.1_A")["end"]
        det["words"] = {t: decide_graft(rows, G, t)["word"] for t in GRAFTS}
        e_A = ends[f"{G}_A"]
        need = ("E", "E_u", "E_v", "virial_resid", "xstencil_ratio", "retention_own", "retention_A", "r_half",
                "min_gap", "evals", "r_proj")
        det["missing_reads"] = [k for k in need if k not in e_A]
        ok = (all(v is not None for v in det["ends"].values()) and not det["missing_reads"]
              and det["cut_not_started"] == "CUT" and all(isinstance(w, str) for w in det["words"].values())
              and ec["end"] in VALID_ENDS and ek["end"] in VALID_ENDS and ek.get("kick_D") is not None
              and det["forced"]["final"] == f"{G}_B7_cont")
    finally:
        UNITS.clear()
        UNITS.update(saved)
    return ok, det


def _selftest_decisions(rd):
    """toy end files for one group shaped like P0T1_d0.3 but with n = 8 fields (a synthetic check of the logic)."""
    detail = {}
    G = "P0T1_d0.3"
    n = 8
    rng = np.random.default_rng(3)
    base = np.zeros((n, n, n, 3, 3))
    base[:] = np.diag([1.0, 0.3, 0.0])
    base = base + 0.1 * rng.normal(size=base.shape)
    base = 0.5 * (base + base.swapaxes(-1, -2))

    def put(uid, E, end="F_TOL", M=None, r=0.0, ran=True):
        p = rd / uid
        p.mkdir(parents=True, exist_ok=True)
        write_json(p / "end.json", dict(id=uid, end=end, E=E, r_proj=r, r_infinite=False, ran=ran))
        if M is not None:
            _save_npz(p / "end_state.npz", M=M, v=np.zeros_like(M), dt=0.02, alpha=0.1, n_up=0)

    saved = dict(UNITS)
    try:
        # shrink the group to the toy grid for this check
        for uid in list(UNITS):
            if UNITS[uid]["group"] == G:
                UNITS[uid] = dict(UNITS[uid], N=n, L=8.0)
        put(f"{G}_A", 5.0, M=base)
        put(f"{G}_A2", 5.0 + 1e-7, M=base + 1e-6)
        put(f"{G}_B7", 4.9, M=base + 0.5)                 # below A by 2 percent: triggers
        put(f"{G}_C7", 5.0 + 1e-8, M=base + 1e-6)
        put(f"{G}_B19", 6.0, M=base + 0.4)
        put(f"{G}_C19", 5.0, end="CUT")
        plan = continuation_plan(rd, G)
        detail["below"] = plan["below"]
        goA, _, _ = cont_decision(rd, f"{G}_A_cont")
        # the continued pair lands below the graft: the graft is no longer below
        put(f"{G}_A_cont", 4.85, M=base + 0.49)
        put(f"{G}_A2_cont", 4.85 + 1e-7, M=base + 0.49 + 1e-6)
        goB, whyB, _ = cont_decision(rd, f"{G}_B7_cont")
        goB19, _, _ = cont_decision(rd, f"{G}_B19_cont")
        detail.update(goA=goA, goB=goB, whyB=whyB, goB19=goB19)
        put(f"{G}_B7_cont", None, end="NOT RUN", ran=False)
        put(f"{G}_B19_cont", None, end="NOT RUN", ran=False)
        cmp = compare(rd, G, "B7", final=True)
        detail["B7_ids"] = cmp["ids"]
        wB = word_of(cmp)
        cmp19 = compare(rd, G, "B19", final=True)
        detail.update(wB=wB, nk19=needs_kick(cmp19), D19=cmp19.get("D"))
        ok = (plan["below"] == ["B7"] and goA and not goB and not goB19 and cmp["ids"]["A"] == f"{G}_A_cont"
              and wB["word"].startswith("ABOVE THE A END") and needs_kick(cmp19))
    finally:
        UNITS.clear()
        UNITS.update(saved)
    return ok, detail


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-rows", action="store_true")
    ap.add_argument("--row")
    ap.add_argument("--timing")
    ap.add_argument("--control")
    ap.add_argument("--post", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--cap-file", default=str(CAP_FILE))
    ap.add_argument("--plan-table", action="store_true")
    a = ap.parse_args()
    if a.list_rows:
        sys.stdout.write(json.dumps(list_rows()) + "\n")
    elif a.plan_table:
        print(json.dumps(plan_table_check(), indent=1))
    elif a.row:
        if a.row not in UNITS:
            raise SystemExit(f"unknown row {a.row}")
        out = Path(a.out) if a.out else K_DIR / "rows" / a.row
        run_unit(a.row, out, read_cap(a.cap_file))
    elif a.timing:
        out = Path(a.out) if a.out else K_DIR / "timing" / f"{a.timing}.json"
        timing(a.timing, out)
    elif a.control:
        out = Path(a.out) if a.out else K_DIR / "controls" / a.control
        run_control(a.control, out, post=a.post)
    elif a.selftest:
        ok, _ = selftest()
        sys.exit(0 if ok else 1)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
