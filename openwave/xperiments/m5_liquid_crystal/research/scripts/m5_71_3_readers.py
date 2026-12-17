"""M5.71.3, the readers (m5_71_3_task_details.md, TASK PLANNING sections 4 to 6, 10 and 14): the shared tools of the
run, the checker of steps (the three kinds of section 5), the routes of section 14 as data, the law rule, the
block-average reader, the readers of the conditions B1 to B5, of the terms and of the count, the guards of section 10,
and the one function that gives the words of sections 4, 5 and 6 from the result files.

EQUATIONS FIRST
---------------
    (F9)  T_bar = diag(-1/3, -1/3, 2/3) + lam [[Re z, Im z, 0], [Im z, -Re z, 0], [0, 0, 0]],  z = <exp(2 i theta_k)>,
          the split 2 lam |z|, the angle arg(z) / 2; read from the averaged tensor itself (block_average).
    (F5)  I(T) = (1/2) tr([G_L, T]^2); a rigid collective turn has the kinetic energy c I(T_bar) Omega^2 on the
          family for one nonzero constant c, or B2 reads LACKS (read_B2).
    The law (section 4): the split's leading exponent 1/2 and the rate tending to a nonzero constant, read on the
          selected set at J from 1e-10 to 1e-3, the exponent over the lowest decade (11 points, bar EXP_BAR) and,
          where a closed form exists, its sympy leading power (law_rule).
    The words of section 4 (MET, MET BY A STATED PIN, LACKS, NOT READ, NOT SHOWN, no word), of section 5
          (REPRODUCES, DIFFERS, UNDERDETERMINED, NOT SHOWN, no word) and of section 6 (REPLACED, REMOVED, UNTOUCHED,
          NOT PRODUCED; FIXES AN INPUT, PREDICTS A DIFFERENCE, REBUILDS WITH MORE FREEDOM, DOES NOT GIVE THE LAW,
          NOT DECIDED), by the rules of the plan's tables.

EQUATION-TO-CODE MAP
--------------------
    shared tools                        KDIR, RDIR, FROZEN, own_dirs, CodeFault, need_finite, jsonable, write_json,
                                        sha256_file, md5_file, load_frozen, PINS, REVIEW_PATH, REVIEW_MD5
    the steps of section 5              FACTS, check_step, check_steps, sym_zero
    the routes of section 14 (frozen)   ROUTES, route_status
    the law rule (C-11)                 leading_exponent, slope_float, law_rule
    (F9), the block average (C-21)      block_average, block_average_angles (the failing input)
    B1 to B5 (C-10)                     read_B1, read_B2, read_B3, read_B4, read_B5, read_conditions
    section 5 (C-12)                    reduce_term, read_term, read_term_no_coeff (the failing input)
    section 6 (C-13)                    read_count, read_count_single (the failing input)
    the guards of section 10            GUARDS, CLAIM_OF, guards_for
    the words (one function)            words_from_files, with_expected (the expected words, data, beside)

MODES
-----
    python3 -I m5_71_3_readers.py --selftest
    (the words are read only by the driver m5_71_3_run.py and by the checks C-10, C-12, C-13)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
FROZEN = HERE.name == "scripts_frozen"
KDIR = HERE.parent if FROZEN else HERE.parent / "checkpoints" / "m5_71_3" / "run"
RDIR = KDIR.parents[2]


def own_dirs():
    """caches, bytecode and temporary files under the run folder"""
    cache = KDIR / "cache"
    for sub in ("tmp", "mpl", "pycache"):
        (cache / sub).mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(cache / "pycache")
    os.environ["TMPDIR"] = str(cache / "tmp")
    os.environ["MPLCONFIGDIR"] = str(cache / "mpl")
    os.environ["PYTHONPYCACHEPREFIX"] = str(cache / "pycache")
    tempfile.tempdir = str(cache / "tmp")


own_dirs()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
from fractions import Fraction  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

# ============================================================================ pins (section 10, C-15)
REVIEW_PATH = RDIR.parent / "theory" / "duda_2026-12-14_superfluid_liquid_crystals_v2_0" / "SuperfluidLC_v2.0.pdf"
REVIEW_TEXT = REVIEW_PATH.parent / "article.txt"
REVIEW_MD5 = "62a105d64881c1bd6820085535a92505"
PINS = {"m5_71_1_ldg.py": "be22fcd38c6dfd88636153242fff4cbf1da7657b0cc678d1c48478a1ed58effd",
        "m5_71_1_maier_saupe.py": "5d36c537e3e20e13bd8a2e06c2be72c04d168696e63f2faf4ff32e9060fdda39"}
SEED_NUM = 71311  # section 10: every numerical side at random points
STEP_POINTS = 200
STEP_REL = 1e-10


# ============================================================================ shared tools
class CodeFault(Exception):
    """a value not finite where a finite one is required, or a state the code does not handle"""


def need_finite(x, name):
    a = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(a)):
        raise CodeFault(f"{name}: not finite ({x!r})")
    return x


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else f"non-finite {v!r}"
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, mp.mpf):
        return mp.nstr(x, 30)
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, (Fraction, sp.Basic)):
        return str(x)
    return str(x)


def write_json(path, obj):
    """atomic: a temporary file, flushed, then renamed"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(jsonable(obj), f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _hash(p, h):
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_file(p):
    return _hash(p, hashlib.sha256())


def md5_file(p):
    return _hash(p, hashlib.md5())


def load_frozen(name, folder=None, pin=None):
    """import one of M5.71.1's two frozen scripts unchanged, after its sha256 is checked against the pin of C-15. The
    file is read from the frozen set when the run is frozen; otherwise it is copied under the run folder's cache into a
    folder named scripts_frozen (so that its own folder logic writes under this run folder only) and imported there"""
    pin = PINS[name] if pin is None else pin
    src = Path(folder) / name if folder is not None else HERE / name
    got = sha256_file(src)
    if got != pin:
        raise CodeFault(f"{name}: sha256 {got} is not the pin {pin}")
    if not FROZEN or folder is not None:
        dst = KDIR / "cache" / "import" / "scripts_frozen"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / name)
        src = dst / name
        if sha256_file(src) != pin:
            raise CodeFault(f"{name}: the copy differs from the pin")
    modname = "frozen_" + name[:-3]
    if modname in sys.modules:
        return sys.modules[modname]
    spec = importlib.util.spec_from_file_location(modname, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    own_dirs()
    return mod


def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(cond)


# ============================================================================ the steps of section 5
FACTS = {
    "f1": "a rotation-invariant bilinear form on an irreducible representation is unique up to a factor",
    "f2": "a Lagrangian invariant under a one-parameter group conserves the group's Noether charge",
    "f3": ("a torque-free rigid body with three distinct positive moments turns steadily about each principal axis, "
           "stably about the axes of the largest and the smallest moment and unstably about the middle one"),
    "f4": "Taylor's theorem, and summation by parts on a periodic lattice",
    "f5": "the Gaussian integral",
    "f6": "an average under a weight invariant under a group is invariant under that group",
    "f7": "the triangle and Cauchy-Schwarz inequalities, and Lagrange's identity",
}
ALT = (sp.Rational(9, 7), sp.Rational(1, 11))  # the altered claimed side of the selftest: rhs * 9/7 + 1/11


def sym_zero(d):
    """True only when sympy reduces d to the integer zero; an unevaluated result or an exception is never zero"""
    try:
        if isinstance(d, sp.MatrixBase):
            return all(sym_zero(e) for e in d)
        d = sp.sympify(d)
        if d == 0:
            return True
        e = sp.expand(d)
        if e == 0:
            return True
        e = sp.simplify(sp.trigsimp(sp.expand(sp.expand_trig(e))))
        return bool(e == 0)
    except Exception:  # noqa: BLE001  (a caught exception is never "verified")
        return False


def _alt(rhs):
    if isinstance(rhs, sp.MatrixBase):
        return rhs.applyfunc(lambda e: e * ALT[0] + ALT[1])
    return rhs * ALT[0] + ALT[1]


def check_step(st, rng, alter=False):
    """one step of section 5. identity (i): the definition's side against the claimed side, built independently, on
    general symbols, by sympy; and, wherever the step has numbers, an independent numerical side from the definitions
    at STEP_POINTS random points (numpy or mpmath, sharing no expression object or helper with the symbolic side),
    within STEP_REL relative. fact (ii): a fact of the list with its hypotheses written out, with a numerical
    evaluation where given. link (iii): resolved by check_steps from the steps it rests on. alter: the claimed side
    altered (the selftest), so that the step must fail."""
    kind = st["kind"]
    if kind == "identity":
        try:
            lhs, rhs = st["sym"]()
            if alter:
                rhs = _alt(rhs)
            d = (sp.Matrix(lhs) - sp.Matrix(rhs)) if isinstance(lhs, sp.MatrixBase) else (lhs - rhs)
            sym_ok = sym_zero(d)
            sym_err = None
        except Exception as exc:  # noqa: BLE001
            sym_ok, sym_err = False, f"{type(exc).__name__}: {exc}"
        worst, num_ok = None, None
        if st.get("num") is not None:
            worst = 0.0
            for _ in range(st.get("n", STEP_POINTS)):
                out = st["num"](rng)
                l, r = np.asarray(out[0], complex), np.asarray(out[1], complex)
                if alter:
                    r = r * float(ALT[0]) + float(ALT[1])
                scale = out[2] if len(out) > 2 else max(float(np.max(np.abs(l))), float(np.max(np.abs(r))), 1e-300)
                worst = max(worst, float(np.max(np.abs(l - r))) / max(scale, 1e-300))
            num_ok = bool(worst <= st.get("rel", STEP_REL))
        ok = bool(sym_ok and (num_ok is None or num_ok))
        return dict(sym_ok=bool(sym_ok), sym_error=sym_err, num_worst_rel=worst, num_ok=num_ok, ok=ok,
                    numbers=st.get("num") is not None)
    if kind == "fact":
        named = st.get("fact") in FACTS
        hyp = bool(st.get("hypotheses"))
        num_ok, worst = None, None
        if st.get("num") is not None:
            num_ok, worst = st["num"](rng, alter)
        ok = bool(named and hyp and (num_ok is None or num_ok))
        return dict(fact=st.get("fact"), fact_text=FACTS.get(st.get("fact")), hypotheses=st.get("hypotheses"),
                    num_ok=num_ok, num_worst=worst, ok=ok)
    if kind == "link":
        return dict(rests_on=list(st["rests_on"]), ok=None)
    if kind == "computed":
        r = st["fn"]()
        return dict(r, ok=bool(r.get("ok")))
    return dict(ok=False, why="a step neither of kind (i), (ii), (iii) nor a computed state")


def check_steps(steps, seed=SEED_NUM, alter=False):
    """every step; each step's numerical side draws from its own generator seeded with SEED_NUM (a choice of the code:
    the order of the steps does not change a draw); a link reads checked when every step it rests on is, and a step it
    names that is not in the list is reported missing"""
    out = []
    for st in steps:
        rng = np.random.default_rng(seed)
        r = check_step(st, rng, alter=alter)
        out.append(dict(name=st["name"], kind=st["kind"], scope=st.get("scope", ""), **r))
    byname = {s["name"]: s for s in out}
    missing = []
    for _ in range(len(out)):
        for s in out:
            if s["kind"] == "link":
                miss = [n for n in s["rests_on"] if n not in byname]
                missing += [(s["name"], n) for n in miss]
                s["ok"] = bool(not miss and all(byname[n].get("ok") for n in s["rests_on"]))
    return dict(steps=out, all_checked=all(s["ok"] for s in out), not_closed=[s["name"] for s in out if not s["ok"]],
                missing_links=sorted(set(missing)))


# ============================================================================ the routes of section 14 (frozen data)
# Each claim's step names, with the kind of section 5 ("identity" (i), "fact" (ii), "link" (iii), "computed" for a
# computed state). A part must produce every listed step under the same name; a step listed and not produced reads
# missing, and the claim NOT SHOWN.
ROUTES = {
    "Ua": [("Ua.inertia_general", "identity"), ("Ua.proj_bound", "identity"), ("Ua.global_five", "computed"),
           ("Ua.EJ_five", "link"), ("Ua.clock_frozen", "link"), ("Ua.hessian_exact", "identity"),
           ("Ua.hessian_leading", "identity"),
           ("Ua.hessian_numeric", "computed"), ("Ua.tilt_directions", "identity")],
    "Ub": [("Ub.sector", "identity"), ("Ub.least_sector_chart", "computed"), ("Ub.item1_partB", "link"),
           ("Ub.U3_U4", "link"), ("Ub.rotor", "link")],
    "Uc": [("Uc.primary_constraint", "link")],
    "Da": [("Da.G5", "identity"), ("Da.charge", "fact"), ("Da.kinetic_bound", "fact"), ("Da.coupling_least", "fact"),
           ("Da.selected_set", "link"), ("Da.rigid_turn_F9", "identity")],
    "Db": [("Db.Ra_signs", "identity"), ("Db.invariance", "identity"), ("Db.Ra_step1", "identity"), ("Db.Ra_step2", "identity"),
           ("Db.mean_squares", "fact"), ("Db.coupling_bound", "fact"), ("Db.rotor_attains", "identity"),
           ("Db.projected_energy", "identity")],
    "Dc": [("Dc.taylor", "identity"), ("Dc.by_parts", "fact"), ("Dc.G7", "link"), ("Dc.structural", "link")],
    "Dd": [("Dd.turn_mean", "identity"), ("Dd.slow_equations", "link"), ("Dd.C16", "computed")],
    "Ha": [("Ha.free_item5", "link"), ("Ha.pinned_threshold", "identity")],
    # a claim of its own for the Landau quartic of V(E1) on E-mf: a step section 1 needs and section 14's routes do not
    # list (logged); read only by V(E1) on E-mf and through it by the count
    "Hl": [("Hl.landau_quartic", "identity")],
    "Hb": [("Hb.G8", "fact"), ("Hb.pinned_inertia", "identity"), ("Hb.static_weight", "link")],
    "Hc": [("Hc.G8", "fact"), ("Hc.invariance", "fact"), ("Hc.nematic_root", "computed"), ("Hc.derivatives", "computed"), ("Hc.finite_rates", "computed"),
           ("Hc.curvature_bound", "computed"), ("Hc.branches", "computed")],
    "Hd": [("Hd.G7_Q", "link")],
}


# the three changes of the plan held for the user's word: each has the plan as written ("as_written", the default)
# and the proposed reading; the run is frozen with the setting it carries
HELD = dict(H1="from_U_five",  # amended (section 16, point 1); "as_written": no tilt clause on U-chart
            H2="added",        # amended (point 2); "as_written": route (Hc) without its two steps
            H3="ladder")       # amended (point 3); "as_written": the one reading at the smallest rate
H2_STEPS = [("Hc.tilt_curvature", "computed"), ("Hc.held_family", "computed")]


def routes_table():
    r = {k: list(v) for k, v in ROUTES.items()}
    if HELD["H2"] == "added":
        r["Hc"] = r["Hc"] + H2_STEPS
    return r


def route_status(claim, checked):
    """the route's steps against the part's checked steps: every listed step present with its kind and checked"""
    by = {s["name"]: s for s in (checked or {}).get("steps", [])}
    rows, missing, bad = [], [], []
    for name, kind in routes_table()[claim]:
        s = by.get(name)
        if s is None:
            missing.append(name)
            continue
        if s["kind"] != kind:
            bad.append(f"{name}: kind {s['kind']}, the route lists {kind}")
        rows.append(dict(name=name, kind=kind, ok=bool(s.get("ok"))))
    # a route closes only when every listed step is present and checked AND every step of the part's list has closed
    others = [s_["name"] for s_ in (checked or {}).get("steps", []) if not s_.get("ok")]
    closed = not missing and not bad and all(r["ok"] for r in rows) and not others
    return dict(claim=claim, closed=bool(closed), missing=missing, wrong_kind=bad,
                not_closed=sorted(set([r["name"] for r in rows if not r["ok"]] + missing + others)))


# ============================================================================ the law rule (section 4, C-11)
EXP_BAR = 0.005      # the bar on a slope (M5.71.2's C-12)
RATE_FLOOR = 1e-6    # a rate tending to a nonzero constant: the smallest rate above this
ZERO_SPLIT = 1e-12   # a split at or below this, relative to the member's scale, is zero
FIXED_SPREAD = 1e-9  # a split whose relative spread over the charges is at or below this does not move
LAW_JS = tuple(float(10.0 ** (-10 + i / 10)) for i in range(11)) + tuple(float(10.0 ** e) for e in (-8, -7, -6, -5, -4, -3))


def leading_exponent(expr, J):
    expr = sp.sympify(expr)
    lt = sp.simplify(expr.as_leading_term(J))
    coeff, p = lt.as_coeff_exponent(J)
    return dict(power=p, coeff=coeff, has_log=bool(coeff.has(J) or lt.has(sp.log)))


def slope_float(Js, ys):
    Js, ys = np.asarray(Js, float), np.asarray(ys, float)
    if np.any(ys <= 0) or not np.all(np.isfinite(ys)):
        return None
    return float(np.polyfit(np.log(Js), np.log(ys), 1)[0])


def law_rule(Js, splits, rates, scale=1.0, closed=None, exponent_alone=False):
    """the law rule of section 4 on the branch's selected set: ZERO AT EVERY CHARGE when every split is zero; FIXED AT
    EVERY CHARGE when the split does not move with the charge; otherwise the split's and the rate's exponents over the
    lowest decade (the charges in [1e-10, 1e-9]) and, where a closed form is given, its sympy leading power. THE LAW
    only for 1/2 and 0 with the rate tending to a nonzero constant. exponent_alone: the failing input of C-11 (a rule
    that reads the exponent alone)"""
    Js, ds, Ws = np.asarray(Js, float), np.abs(np.asarray(splits, float)), np.asarray(rates, float)
    need_finite(ds, "law_rule splits")
    if np.all(ds <= ZERO_SPLIT * scale):
        return dict(word="ZERO AT EVERY CHARGE", exponent=None)
    if np.min(ds) > ZERO_SPLIT * scale and (np.max(ds) - np.min(ds)) <= FIXED_SPREAD * np.max(ds):
        return dict(word="FIXED AT EVERY CHARGE", exponent=None, split=float(ds[0]))
    low = (Js >= 1e-10 * (1 - 1e-12)) & (Js <= 1e-9 * (1 + 1e-12))
    if low.sum() < 11:
        return dict(word="NOT SHOWN", why=f"{int(low.sum())} charges in the lowest decade, 11 needed")
    s_d, s_W = slope_float(Js[low], ds[low]), slope_float(Js[low], np.abs(Ws[low]))
    out = dict(split_slope=s_d, rate_slope=s_W, exponent=s_d)
    half = s_d is not None and abs(s_d - 0.5) <= EXP_BAR
    flat = s_W is not None and abs(s_W) <= EXP_BAR
    nonzero = bool(np.min(np.abs(Ws)) > RATE_FLOOR)
    sym_half = sym_flat = True
    if closed is not None and closed.get("split") is not None:
        le = leading_exponent(closed["split"], closed["J"])
        out["split_power"] = str(le["power"])
        sym_half = bool(le["power"] == sp.Rational(1, 2) and not le["has_log"])
    if closed is not None and closed.get("rate") is not None:
        le = leading_exponent(closed["rate"], closed["J"])
        out["rate_power"] = str(le["power"])
        sym_flat = bool(le["power"] == 0 and not le["has_log"])
    law = bool(half and sym_half) if exponent_alone else bool(half and flat and nonzero and sym_half and sym_flat)
    out["word"] = "THE LAW" if law else "NOT THE LAW"
    return out


# ============================================================================ (F9), the block average (C-21)
def block_average(Ts, eL=(0.0, 0.0, 1.0)):
    """the average tensor of the block, its split about eL (the in-plane eigenvalue difference, no subtraction of
    eigenvalues: sqrt((B11 - B22)^2 + 4 B12^2)) and the angle of its in-plane frame (half the argument), in the plane
    basis (e1, e2) with e1 x e2 = eL"""
    Ts = np.asarray(Ts, float)
    T = np.array([[math.fsum(Ts[:, i, j]) / len(Ts) for j in range(3)] for i in range(3)])  # correctly rounded sums
    eL = np.asarray(eL, float) / np.linalg.norm(eL)
    t = np.array([1.0, 0.0, 0.0]) if abs(eL[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = t - eL * (t @ eL)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(eL, e1)
    B11, B22, B12 = e1 @ T @ e1, e2 @ T @ e2, e1 @ T @ e2
    return dict(T=T, split=float(math.hypot(B11 - B22, 2 * B12)), angle=float(0.5 * math.atan2(2 * B12, B11 - B22)),
                uniaxial_residual=float(math.hypot(B11 - B22, 2 * B12)))


def block_average_angles(thetas, lam):
    """the failing input of C-21: the angles averaged in place of exp(2 i theta)"""
    th = float(np.mean(thetas))
    return dict(split=2 * lam, angle=th)


# ============================================================================ the readers of B1 to B5 (section 4)
TOL_RIGID = 1e-8      # a tensor turns rigidly when its frame-turning residual is at or below this (relative)
TOL_UNIAX = 1e-12     # uniaxial about e_L: the in-plane split at or below this (relative to the tensor's scale)
TOL_RATIO = 1e-9      # B2: the ratios equal within this (relative)
TOL_KE = 1e-14        # B2: a kinetic energy or an I W^2 at or below this (relative to the family's scale) is inside the
                      # resolution of its computation
REL_CURV = 1e-10      # B3, B5: a curvature within REL_CURV times its stated scale (or within its stated resolution
                      # "res") is inside the resolution of its own computation: neither sign is read (NOT SHOWN)
# B5's MET column ("every tilt has a nonnegative curvature at fixed charge") on a variant with no tilt coordinate (the
# chart U-chart): with HELD["H1"] = "as_written" the tilt clause is not read there (NOT SHOWN, the stricter reading);
# with "from_U_five" member U's part hands U-chart the tilt curvatures of U-five's Hessian at the same clock point under
# the same kinetic term.


def _sign_read(values, scales=None, res=None):
    """each curvature read as positive, negative, or inside its resolution (None); the resolution is res[i] when given,
    else REL_CURV times scales[i]; with neither, inside"""
    out = []
    for i, v in enumerate(values):
        r = res[i] if res is not None else (REL_CURV * scales[i] if scales is not None else None)
        if r is None:
            out.append(None)
        elif v > r:
            out.append(1)
        elif v < -r:
            out.append(-1)
        else:
            out.append(None)
    return out


def read_B1(rec):
    rows = rec.get("rows") or []
    if not rows:
        return dict(word="NOT SHOWN", why="no row on the selected set")
    uni = [r["J"] for r in rows if r["split"] <= TOL_UNIAX * r.get("scale", 1.0)]
    nonrigid = [r["J"] for r in rows if not (r["rigid_residual"] <= TOL_RIGID)]
    if uni or nonrigid:
        return dict(word="LACKS", uniaxial_at=uni[:20], not_rigid_at=nonrigid[:20], n=len(rows))
    return dict(word="MET", n=len(rows), smallest_split=min(r["split"] for r in rows),
                largest_rigid_residual=max(r["rigid_residual"] for r in rows))


def read_B2(rec, exact_ratio_one=False):
    """the rule of section 4: MET when on the whole family the kinetic energy of a rigid collective turn equals one
    positive constant times I(T_bar) Omega^2; a kinetic energy that vanishes is LACKS; NOT READ when the family's split
    takes one value; a point where both the kinetic energy and I Omega^2 lie inside the resolution (TOL_KE of the
    family's scale) is undecided: the word is LACKS if the other points already give it, else NOT SHOWN. The subset on
    which the ratio equals its value at the family's largest split is printed (a choice of the code). A family whose
    step is not in the frozen route (step_routed False) reads NOT SHOWN"""
    if rec.get("step_routed") is False:
        return dict(word="NOT SHOWN", why=f"the family rests on {rec.get('needs_step')}, a step not in the route")
    fam = rec.get("family") or []
    if not fam:
        return dict(word="NOT SHOWN", why="no family")
    splits = np.array([f["split"] for f in fam], float)
    if np.max(splits) - np.min(splits) <= TOL_UNIAX * max(np.max(np.abs(splits)), 1e-300):
        return dict(word="NOT READ", why="the split takes one value")
    ke = np.array([f["KE"] for f in fam], float)
    ref = np.array([f["I"] * f["Omega"] ** 2 for f in fam], float)
    need_finite(ke, "B2 kinetic energies")
    need_finite(ref, "B2 I Omega^2")
    scale = max(float(np.max(np.abs(ke))), float(np.max(np.abs(ref))), 1e-300)
    if np.all(np.abs(ke) <= TOL_KE * scale):
        return dict(word="LACKS", why="the kinetic energy vanishes on the family", subset=[])
    zero_ref = np.abs(ref) <= TOL_KE * scale
    zero_ke = np.abs(ke) <= TOL_KE * scale
    undecided = zero_ref & zero_ke
    ratios = np.where(zero_ref, np.nan, ke / np.where(zero_ref, 1.0, ref))
    imax = int(np.argmax(splits))
    c0 = ratios[imax]
    same = np.isfinite(ratios) & (np.abs(ratios - c0) <= TOL_RATIO * abs(c0))
    subset = [float(splits[i]) for i in range(len(fam)) if same[i]]
    bad_points = bool(np.any(zero_ref & ~zero_ke) or np.any(~zero_ref & zero_ke))
    decided = ~undecided
    fin = ratios[np.isfinite(ratios)]
    diff = dict(ratio_min=float(np.min(fin)) if fin.size else None, ratio_max=float(np.max(fin)) if fin.size else None,
                points_with_zero_I_and_nonzero_KE=int(np.sum(zero_ref & ~zero_ke)),
                points_with_zero_KE_and_nonzero_I=int(np.sum(~zero_ref & zero_ke)),
                points_inside_resolution=int(np.sum(undecided)))
    const = bool(np.all(same[decided]) and not bad_points and np.isfinite(c0) and c0 > 0)
    if exact_ratio_one:
        const = const and abs(c0 - 1) <= TOL_RATIO
    if not const:
        return dict(word="LACKS", difference=diff, subset=subset[:50], subset_size=len(subset), n=len(fam),
                    why=("the constant is not positive" if np.isfinite(c0) and c0 <= 0 else "the ratio varies or a "
                         "point vanishes on one side only"))
    if np.any(undecided):
        return dict(word="NOT SHOWN", why="points inside the resolution of both sides", difference=diff)
    return dict(word="MET", constant=float(c0), n=len(fam))


def read_B3(rec):
    """the least value at J = 0: its split (zero within TOL_UNIAX of its scale) and the curvature along the split
    computed there (sign read against its resolution)"""
    sp0, scale = rec.get("split_at_J0"), rec.get("scale")
    if sp0 is None or scale is None:
        return dict(word="NOT SHOWN", why="no least value at J = 0, or no scale, recorded")
    if abs(sp0) > TOL_UNIAX * scale:
        return dict(word="LACKS", why="the least value at J = 0 has a nonzero split", split=sp0,
                    curvature=rec.get("curvature"))
    curv = rec.get("curvature")
    if curv is None:
        return dict(word="NOT SHOWN", why="no curvature along the split computed", reason=rec.get("curvature_why"))
    if rec.get("curvature_exact"):   # an exact value (sympy): its sign is read as it is, zero included
        return dict(word="MET", curvature=curv) if curv > 0 else \
            dict(word="LACKS", why="the curvature along the split is zero or negative (exact)", curvature=curv)
    if rec.get("curvature_res") is None and rec.get("curvature_scale") is None:
        raise CodeFault("read_B3: a computed curvature without its scale or resolution")
    s = _sign_read([curv], None if rec.get("curvature_scale") is None else [rec["curvature_scale"]],
                   None if rec.get("curvature_res") is None else [rec["curvature_res"]])[0]
    if s is None:
        return dict(word="NOT SHOWN", why="the curvature lies inside the resolution of its computation", curvature=curv)
    if s < 0:
        return dict(word="LACKS", why="the curvature along the split is negative", curvature=curv)
    return dict(word="MET", curvature=curv)


def read_B4(rec):
    if rec.get("noether") and rec.get("least_energy_fixed_charge_rate_free"):
        return dict(word="MET", by="the definitions")
    return dict(word="LACKS", noether=rec.get("noether"),
                selection=rec.get("least_energy_fixed_charge_rate_free"))


def read_B5(rec):
    """MET: every tilt curvature at fixed charge positive or zero beyond its resolution... read as: none negative
    beyond its resolution, none inside it, with no constraint, and the global least-energy state at fixed charge on
    the branch. MET BY A STATED PIN: the variant's constraint, within which the least-energy state at fixed charge is
    on the branch. LACKS: a saddle along a tilt (a curvature negative beyond its resolution), or the global state turns
    about another axis. A tilt clause whose step is not in the frozen route (step_routed False) cannot give MET"""
    if rec.get("pinned"):
        if rec.get("constrained_least_on_branch") is None:
            return dict(word="NOT SHOWN", why="the least state within the constraint was not read")
        if rec["constrained_least_on_branch"]:
            return dict(word="MET BY A STATED PIN")
        return dict(word="LACKS", why="within the constraint the least state is off the branch")
    tc = rec.get("tilt_curvatures")
    g = rec.get("global_on_branch")
    if g is None and tc is None:
        return dict(word="NOT SHOWN", why="neither the tilt curvatures nor the global state were read")
    signs = _sign_read(tc, rec.get("tilt_scales"), rec.get("tilt_res")) if tc else []
    if any(s == -1 for s in signs):
        return dict(word="LACKS", why="the selected state is a saddle along a tilt", smallest=min(tc))
    if g is False:
        return dict(word="LACKS", why="the global least-energy state at fixed charge turns about another axis",
                    global_state=rec.get("global_state"))
    if g is None or tc is None:
        return dict(word="NOT SHOWN", why="one of the two readings is missing")
    if not tc:
        return dict(word="NOT SHOWN", why="the variant has no tilt coordinate; the tilt clause of MET is not read "
                    "(HELD H1 as written)", global_on_branch=True)
    if any(s is None for s in signs):
        return dict(word="NOT SHOWN", why="a tilt curvature lies inside the resolution of its computation", values=tc)
    if rec.get("step_routed") is False:
        return dict(word="NOT SHOWN", why=f"the tilt clause rests on {rec.get('needs_step')}, a step not in the route")
    return dict(word="MET", smallest=min(tc), tilts=len(tc))


READERS = dict(B1=read_B1, B2=read_B2, B3=read_B3, B4=read_B4, B5=read_B5)


def read_conditions(rec):
    """every condition and the law of one member, variant, kinetic term and reading, each from its data (no word is
    taken from a record)"""
    out = {}
    for b, fn in READERS.items():
        if b in rec:
            out[b] = fn(rec[b])
    if "law" in rec:
        L = rec["law"]
        closed = L.get("closed")
        if closed is not None:
            Jsym = sp.Symbol("J", positive=True)
            closed = {k: (sp.sympify(v, locals=dict(J=Jsym)) if k != "J" else Jsym) for k, v in closed.items()}
            closed["J"] = Jsym
        out["law"] = law_rule(L["Js"], L["splits"], L["rates"], L.get("scale", 1.0), closed)
        if out["law"]["word"] == "ZERO AT EVERY CHARGE" and L.get("zero_needs_steps"):
            if not L.get("zero_steps_closed"):
                out["law"] = dict(word="NOT SHOWN", why="ZERO AT EVERY CHARGE needs the invariance and the "
                                  "curvature bound; a step is not closed", steps=L.get("zero_steps"))
    return out


# ============================================================================ section 5, the terms
def reduce_term(member_expr, invariant, coeff, positive_symbols=(), required_sign=1):
    """the member's expansion (a sympy expression BUILT from the member's energy, linear in invariant symbols) against
    the term's invariant with its claimed coefficient: the member's coefficient of the invariant minus the claimed
    coefficient reduces to zero as an identity; the sign of the member's coefficient against the field's"""
    member_expr, coeff = sp.sympify(member_expr), sp.sympify(coeff)
    found = sp.expand(member_expr).coeff(invariant)
    identity = sym_zero(found - coeff)
    absent = sym_zero(found)
    sg = sp.sign(sp.simplify(found)) if not absent else 0
    sign_known = sg in (-1, 0, 1)
    others = [str(t) for t in sp.Add.make_args(sp.expand(member_expr)) if not t.has(invariant)]
    return dict(found=str(found), claimed=str(coeff), identity=bool(identity), absent_identity=bool(absent),
                sign=int(sg) if sign_known else None,
                required_sign=None if required_sign is None else int(required_sign), other_terms=others)


def read_term(rec):
    """the words of section 5 from a term's record (one invariant, or several read together: REPRODUCES needs every
    one, DIFFERS any one absent)"""
    if rec.get("not_shown"):
        return dict(word="NOT SHOWN", why=rec["not_shown"])
    parts = rec.get("parts")
    if parts:
        subs = [read_term(dict(p, key=rec["key"])) for p in parts]
        ws = [s["word"] for s in subs]
        if "NOT SHOWN" in ws:
            return dict(word="NOT SHOWN", parts=subs)
        if "DIFFERS" in ws:
            return dict(word="DIFFERS", parts=subs)
        if all(w == "REPRODUCES" for w in ws):
            return dict(word="REPRODUCES", parts=subs)
        return dict(word="NOT SHOWN", parts=subs)
    ch = rec.get("open_choices")
    if ch:
        present = {k: (not v.get("absent_identity")) for k, v in ch.items()}
        coeffs = {k: v.get("found") for k, v in ch.items()}
        if len(set(present.values())) > 1 or len(set(coeffs.values())) > 1:
            return dict(word="UNDERDETERMINED", choices=present, coefficients=coeffs)
    extra = rec.get("extra_terms") or []
    if rec.get("other_invariant"):
        return dict(word="DIFFERS", why="present with another invariant", invariant=rec["other_invariant"],
                    member_terms=extra)
    if rec.get("structural_absent") or rec.get("absent_identity"):
        return dict(word="DIFFERS", why="the term is absent at the stated order" +
                    (" (the structural step, every order)" if rec.get("structural_absent") else " (its coefficient zero "
                     "as an identity)"), member_terms=extra)
    if "required_sign" in rec and rec["required_sign"] is None:
        pass  # the field's coefficient has no fixed sign (its input is free): only the identity is read
    elif rec.get("sign") is None:
        return dict(word="NOT SHOWN", why="the sign of the member's coefficient is not decided")
    elif rec["sign"] != rec.get("required_sign", 1):
        return dict(word="DIFFERS", why="present with a coefficient of the other sign", found=rec.get("found"),
                    member_terms=extra)
    if not rec.get("identity"):
        return dict(word="NOT SHOWN", why="the coefficient written does not reduce against the member's expansion",
                    found=rec.get("found"), claimed=rec.get("claimed"))
    if rec.get("numeric_ok") is False:
        return dict(word="NOT SHOWN", why="the numerical side did not meet its bar")
    if extra and rec.get("extra_is_difference"):
        return dict(word="DIFFERS", why="the member carries at that order a term the field lacks", member_terms=extra,
                    coefficient=rec.get("found"))
    return dict(word="REPRODUCES", coefficient=rec.get("found"), numeric_ok=rec.get("numeric_ok"))


def read_term_no_coeff(rec):
    """the failing input of C-12: invariants compared without coefficients"""
    if rec.get("structural_absent") or rec.get("absent_identity"):
        return dict(word="DIFFERS")
    return dict(word="REPRODUCES")


# the invariants of section 1 and of the review's field, as symbols of the members' expansions
IKIN, IGRAD, ICURV, IRKIN, IPOT8 = sp.symbols("I_kin I_grad I_curv I_rkin I_pot8")
TQ2, TQ3, TQ2SQ = sp.symbols("trQ2 trQ3 trQ2sq")
TERM_INVARIANTS = {"R-curv": ICURV, "R-kin": IRKIN, "R-pot": IPOT8, "R-can": IKIN, "gradient": IGRAD}
V_INVARIANTS = (TQ2, TQ3, TQ2SQ)


def term_record(member, term, member_expr, coeff=0, claims=(), order="", names="", numeric_ok=None,
                structural_absent=False, other_invariant=None, extra_is_difference=False, not_shown=None,
                printed_only=None, field_sign=1):
    """one term of section 5 for one member: the member's built expansion against the term's invariant; field_sign:
    the sign of the field's own coefficient. V(E1) is read on its three invariants together (coeff a triple)"""
    rec = dict(key=f"{member}|{term}", member=member, term=term, claims=list(claims), order=order, names=names)
    if printed_only:
        return dict(rec, printed_only=printed_only)
    if term == "V(E1)":
        cs = coeff if isinstance(coeff, (list, tuple)) else (0, 0, 0)
        fs = field_sign if isinstance(field_sign, (list, tuple)) else (1, 1, 1)
        prts = []
        for inv, c, f in zip(V_INVARIANTS, cs, fs):
            r = reduce_term(member_expr, inv, c, required_sign=f)
            prts.append(dict(r, invariant=str(inv), numeric_ok=numeric_ok, structural_absent=False, other_invariant=None,
                             extra_is_difference=False, extra_terms=r["other_terms"]))
        return dict(rec, parts=prts, not_shown=not_shown)
    r = reduce_term(member_expr, TERM_INVARIANTS[term], coeff, required_sign=field_sign)
    return dict(rec, **r, numeric_ok=numeric_ok, structural_absent=bool(structural_absent),
                other_invariant=other_invariant, extra_is_difference=bool(extra_is_difference), not_shown=not_shown,
                extra_terms=r["other_terms"])


def expansion_from_energy(kin, V, Q, Qd, dQ, syms):
    """the member's expansion in the invariants of section 1, BUILT from its energy: the kinetic part against
    (1/2) tr Qdot^2 (I_kin) and against tr([Qdot, dQ]^2) (I_rkin), the potential against tr Q^2, tr Q^3, (tr Q^2)^2 by
    matching polynomial coefficients; a part that does not reduce to these is reported"""
    a, qd, gq = syms
    out = dict(rest=[])
    allv = list(a) + list(qd) + list(gq)
    if kin is None or kin == 0:
        k_kin, k_rkin = sp.Integer(0), sp.Integer(0)
    else:
        ck, cr = sp.symbols("ck cr")
        Cm = Qd * dQ - dQ * Qd
        resid = sp.expand(kin - ck * (Qd * Qd).trace() / 2 - cr * (Cm * Cm).trace())
        eqs = sp.Poly(resid, *allv).coeffs()
        sol = sp.solve(eqs, [ck, cr], dict=True)
        if not sol:
            out["rest"].append("a kinetic part outside I_kin and I_rkin")
            k_kin, k_rkin = sp.nan, sp.nan
        else:
            k_kin, k_rkin = sol[0].get(ck, sp.Integer(0)), sol[0].get(cr, sp.Integer(0))
    c2, c3, c4 = sp.symbols("c2 c3 c4")
    t2 = (Q * Q).trace()
    if V is None or V == 0:
        v = (sp.Integer(0),) * 3
    else:
        resid = sp.expand(V - c2 * t2 - c3 * (Q**3).trace() - c4 * t2**2)
        sol = sp.solve(sp.Poly(resid, *a).coeffs(), [c2, c3, c4], dict=True)
        if not sol:
            out["rest"].append("a potential outside tr Q^2, tr Q^3, (tr Q^2)^2")
            v = (sp.nan,) * 3
        else:
            v = tuple(sol[0].get(c, sp.Integer(0)) for c in (c2, c3, c4))
    expr = k_kin * IKIN + k_rkin * IRKIN + v[0] * TQ2 + v[1] * TQ3 + v[2] * TQ2SQ
    out.update(expr=expr, potential_nonconstant=bool(any(x != 0 for x in v)))
    return out


# ============================================================================ section 6, the count
def read_count(tally):
    """per input: UNTOUCHED (no counterpart), NOT PRODUCED (its term reads DIFFERS in section 5), REPLACED or REMOVED
    (its term reads REPRODUCES, by its group: REMOVED when two or more inputs are given as functions of fewer, at least
    one, of the member's numbers; REPLACED otherwise, with a note when more numbers than inputs enter), undecided (its
    term reads NOT SHOWN, UNDERDETERMINED or no word, or it sits in no group). The outcomes of the test of value, every
    one that applies; NOT DECIDED when an input or the law word on which the outcome depends is undecided"""
    per, undecided = {}, []
    present = []
    for name, inp in tally["inputs"].items():
        st = inp.get("state")
        if st == "no counterpart":
            per[name] = dict(word="UNTOUCHED")
        elif st == "DIFFERS":
            per[name] = dict(word="NOT PRODUCED", term=inp.get("term"))
        elif st == "REPRODUCES":
            present.append(name)
        else:
            per[name] = dict(word="NOT DECIDED", why=f"its term ({inp.get('term')}) reads {st}")
            undecided.append(name)
    for g in tally.get("groups", []):
        ins = [n for n in g["inputs"] if n in present]
        if len(ins) != len(g["inputs"]):
            continue
        k, m = len(g["inputs"]), len(g["member_numbers"])
        if m == 0:
            w, note = "NOT DECIDED", "no member number given"
        elif k >= 2 and m < k:
            w, note = "REMOVED", None
        else:
            w, note = "REPLACED", (f"{m} numbers of the member enter {k} input{'s' if k > 1 else ''}" if m > k else None)
        for name in ins:
            per[name] = dict(word=w, relation=g.get("relation"), member_numbers=g["member_numbers"], note=note)
            if w == "NOT DECIDED":
                undecided.append(name)
    for name in present:
        if name not in per:
            per[name] = dict(word="NOT DECIDED", why="in no group of the member's numbers")
            undecided.append(name)
    removed = [n for n, v in per.items() if v["word"] == "REMOVED"]
    law = tally.get("law_word")
    diffs = tally.get("differences") or []
    if undecided or law in (None, "no word", "NOT SHOWN"):
        return dict(per_input=per, outcomes=["NOT DECIDED"], removed=removed,
                    why=dict(undecided_inputs=undecided, law_word=law))
    outcomes = []
    if removed:
        outcomes.append("FIXES AN INPUT")
    if law == "THE LAW" and diffs:
        outcomes.append("PREDICTS A DIFFERENCE")
    if law == "THE LAW" and not removed and not diffs:
        outcomes.append("REBUILDS WITH MORE FREEDOM")
    if law != "THE LAW" and not removed:
        outcomes.append("DOES NOT GIVE THE LAW")
    beside = None
    if removed:
        beside = "the member gives the field's law" if law == "THE LAW" else "the member does not give the field's law"
    return dict(per_input=per, outcomes=outcomes, removed=removed, beside=beside,
                printed_when_no_law=tally.get("printed_when_no_law") if law != "THE LAW" else None)


def read_count_single(tally):
    """the failing input of C-13: one outcome printed where two apply"""
    r = read_count(tally)
    return dict(r, outcomes=r["outcomes"][:1])


# ============================================================================ the guards of section 10
GUARDS = {  # claim or section -> the checks that guard it (section 10, the Guards column, every item it names)
    "sec7": ["C-1"], "E": ["C-1"], "Da": ["C-2", "C-5"], "Dd": ["C-2", "C-3", "C-5", "C-16"],
    "Db": ["C-4", "C-5"], "Dc": ["C-6", "C-7"], "Hd": ["C-6"], "R-curv on E": ["C-7"], "Ha": ["C-8", "C-15", "C-18"],
    "Hc": ["C-8", "C-9", "C-15", "C-19"], "Hb": ["C-9", "C-18", "C-19"], "sec4": ["C-10", "C-11"], "law": ["C-11"],
    "R5": ["C-11"], "sec5": ["C-12"], "sec6": ["C-13"], "Ua": ["C-14", "C-15"], "sec8": ["C-15"], "sec9": ["C-17"],
    "law on E-mf": ["C-19"], "R-kin on E": ["C-20"], "s2": ["C-21"], "B1 on E-mech": ["C-21"], "B2 on E-mech": ["C-21"],
}
CHAINED = {"C-5": ["C-4"], "C-16": ["C-4"]}  # C-4 guards C-5 and C-16


def effective_met(checks):
    met = dict(checks)
    for c, pre in CHAINED.items():
        if c in met:
            met[c] = bool(met[c] and all(met.get(p) for p in pre))
    return met


def claim_of(member, variant, term, item):
    """the claims a word of section 4 rests on (fixed here, from section 14's routes); C-10 and C-11 guard every word
    of section 4 ("sec4")"""
    cl = ["sec4"]
    if item == "law":
        cl.append("law")
    if member == "U":
        if term == "R-kin":
            return cl + ["Uc"]
        if variant == "U-five":
            return cl + ["Ua"]
        cl = cl + ["Ub"]
        if (item == "B2" and term == "projected") or (item == "B5" and HELD["H1"] == "from_U_five"):
            cl.append("Ua")  # the projected inertia identity; U-five's Hessian for the tilt clause
        return cl
    if member == "E-mech":
        cl += ["E", "Da" if variant.endswith("pinned") else "Db"]
        if item in ("B1", "B2"):
            cl += ["s2", f"{item} on E-mech"]
        return cl
    if member == "E-mf":
        cl += ["E", "Hb" if variant.endswith("pinned") else "Hc"]
        if item == "B3":
            cl.append("Ha")
        if item == "law":
            cl.append("law on E-mf")
        return cl
    return cl


def guards_for(claims):
    out = []
    for c in claims:
        out += GUARDS.get(c, [])
    return sorted(set(out), key=lambda s: int(s.split("-")[1]))


# ============================================================================ the words, from the result files
def _load(items, name):
    p = Path(items) / name
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if r.get("status") == "done" else None


def _checks_met(items, parts=None):
    """the checks' result files; a check read partly inside a part (C-8's grid half, evaluated in the part E-mf) is
    met only when both halves are"""
    met = {}
    for f in sorted(Path(items).glob("check_C-*.json")):
        r = json.loads(f.read_text())
        met[r["id"]] = bool(r.get("status") == "done" and r.get("met"))
    for p in (parts or {}).values():
        if p:
            for cid, half in (p["result"].get("control_parts") or {}).items():
                met[cid] = bool(met.get(cid) and half.get("met"))
    return effective_met(met)


def _guarded(claims, met, routes, fn):
    g = guards_for(claims)
    failed = [c for c in g if not met.get(c)]
    if failed:
        return dict(word="no word", checks_not_met=failed, guards=g)
    notc = []
    for c in claims:
        if c in routes_table():
            rs = routes.get(c)
            if rs is None or not rs.get("closed"):
                notc.append(dict(claim=c, not_closed=(rs or {}).get("not_closed", ["route not produced"]),
                                 missing=(rs or {}).get("missing", [])))
    if notc:
        return dict(word="NOT SHOWN", steps_not_closed=notc, guards=g)
    r = fn()
    r["guards"] = g
    return r


def _step_routed(name, routes):
    """a step a record names: listed in the frozen route of its claim and checked there"""
    claim = name.split(".")[0]
    listed = any(n == name for n, _ in routes_table().get(claim, []))
    return bool(listed and routes.get(claim, {}).get("closed"))


def words_from_files(items):
    """the words of sections 4, 5 and 6 from the result files; no expected word enters this function"""
    items = Path(items)
    parts = {k: _load(items, f"part_{k}.json") for k in ("U", "Emech", "Emf", "compare", "count")}
    met = _checks_met(items, parts)
    routes = {}
    for p in parts.values():
        if p:
            for c, chk in (p["result"].get("routes") or {}).items():
                if c in routes_table():
                    routes[c] = route_status(c, chk)
    cond = {}
    for k in ("U", "Emech", "Emf"):
        p = parts[k]
        if not p:
            cond[k] = dict(word="no word", why=f"part {k} has no result file with status done")
            continue
        for rec in p["result"].get("conditions", []):
            key = rec["key"]
            words = {}
            for b in [b for b in ("B1", "B2", "B3", "B4", "B5", "law") if b in rec]:
                item = dict(rec[b])
                if item.get("needs_step"):
                    item["step_routed"] = _step_routed(item["needs_step"], routes)
                claims = claim_of(rec["member"], rec["variant"], rec["term"], b)
                words[b] = _guarded(claims, met, routes, lambda b=b, item=item: read_conditions({b: item})[b])
            cond[key] = dict(member=rec["member"], variant=rec["variant"], term=rec["term"],
                             reading=rec.get("reading"), words=words, printed=rec.get("printed"))
    comp = {}
    pc = parts["compare"]
    if pc:
        for rec in pc["result"].get("terms", []):
            if rec.get("printed_only"):
                comp[rec["key"]] = dict(member=rec["member"], term=rec["term"], word=None, printed=rec["printed_only"])
                continue
            claims = ["sec5"] + list(rec.get("claims", []))
            comp[rec["key"]] = dict(member=rec["member"], term=rec["term"], order=rec.get("order"),
                                    names=rec.get("names"), **_guarded(claims, met, routes, lambda r=rec: read_term(r)))
    cnt = {}
    pk = parts["count"]
    if pk:
        for rec in pk["result"].get("tallies", []):
            if rec.get("reference"):
                cnt[rec["key"]] = dict(word=None, printed="the reference: the field's own count", inputs=rec["inputs"])
                continue
            claims = ["sec6"] + list(rec.get("claims", []))
            lw = None
            src = cond.get(rec.get("law_from"), {})
            if isinstance(src, dict) and "words" in src:
                lw = src["words"].get("law", {}).get("word")
            inputs = {}
            for name, inp in rec["inputs"].items():
                t = inp.get("term")
                if t is None:
                    inputs[name] = dict(term=None, state="no counterpart")
                else:
                    w = (comp.get(t) or {}).get("word")
                    inputs[name] = dict(term=t, state=w if w in ("REPRODUCES", "DIFFERS") else (w or "missing"))
            rec = dict(rec, inputs=inputs, law_word=lw)
            cnt[rec["key"]] = _guarded(claims, met, routes, lambda r=rec: read_count(r))
    return dict(conditions=cond, comparison=comp, count=cnt, checks_met=met,
                routes={c: dict(closed=r["closed"], not_closed=r["not_closed"]) for c, r in routes.items()})


def part_compare(state):
    """the terms of section 5 from the members' records (U, E-mech, E-mf), collected"""
    terms = []
    for k in ("U", "Emech", "Emf"):
        terms += (state.get(k) or {}).get("terms", [])
    return dict(terms=terms)


def part_count(state):
    tallies = []
    for k in ("U", "Emech", "Emf"):
        tallies += (state.get(k) or {}).get("tallies", [])
    return dict(tallies=tallies)


# ============================================================================ the expected words (section 14), data
# Printed BESIDE the words; never read by words_from_files or by any reader.
EXPECTED = {
    "U-pin|raw": dict(B1="MET", B2="MET", B3="MET", B4="MET", B5="MET BY A STATED PIN", law="THE LAW"),
    "U-pin|projected": dict(B1="MET", B2="MET", B3="MET", B4="MET", B5="MET BY A STATED PIN", law="THE LAW"),
    "U-chart|raw": dict(B1="MET", B2="MET", B3="MET", B4="MET", B5="LACKS", law="THE LAW"),
    "U-chart|projected": dict(B1="MET", B2="LACKS", B3="MET", B4="MET", B5="MET", law="THE LAW"),
    "U-five|raw": dict(B5="LACKS"), "U-five|projected": dict(B5="MET"), "U|R-kin": dict(B2="LACKS"),
    "E-mech pinned|raw|s2": dict(B1="MET", B2="LACKS", B3="LACKS", B4="MET", B5="MET BY A STATED PIN",
                                 law="FIXED AT EVERY CHARGE"),
    "E-mech pinned|raw|s1": dict(B2="NOT READ"),
    "E-mech free|raw|s2": dict(B1="MET", B2="LACKS", B3="LACKS", B4="MET", B5="LACKS", law="FIXED AT EVERY CHARGE"),
    "E-mech free|projected|s2": dict(B1="MET", B2="LACKS", B3="LACKS", B4="MET", B5="MET", law="FIXED AT EVERY CHARGE"),
    "E-mf pinned|raw": dict(B1="LACKS", B2="LACKS", B3="MET", B4="MET", B5="MET BY A STATED PIN",
                            law="ZERO AT EVERY CHARGE"),
    "E-mf free|raw": dict(B1="LACKS", B2="LACKS", B3="MET", B4="MET", B5="LACKS", law="ZERO AT EVERY CHARGE"),
    "E-mf free|projected": dict(B1="LACKS", B2="LACKS", B3="MET", B4="MET", B5="MET", law="ZERO AT EVERY CHARGE"),
    "terms": {"U|R-curv": "not reached", "U|R-kin": "DIFFERS", "U|R-pot": "DIFFERS", "U|R-can": "REPRODUCES",
              "E-mech|R-curv": "DIFFERS", "E-mech|R-kin": "DIFFERS", "E-mech|R-pot": "DIFFERS",
              "E-mech|R-can": "REPRODUCES", "E-mf|R-curv": "DIFFERS", "E-mf|R-kin": "DIFFERS", "E-mf|R-pot": "DIFFERS",
              "E-mf|R-can": "DIFFERS", "E-mech|gradient": "REPRODUCES", "E-mf|gradient": "REPRODUCES",
              "E-mech|V(E1)": "DIFFERS", "E-mf|V(E1)": "REPRODUCES"},
    "outcomes": {"E-mech": "DOES NOT GIVE THE LAW", "E-mf": "DOES NOT GIVE THE LAW", "U": "the reference"},
}


def with_expected(words):
    """the words with the expected words of section 14 printed beside each (data, after the words are given)"""
    out = json.loads(json.dumps(words))
    for key, rec in out.get("conditions", {}).items():
        exp = EXPECTED.get(key.split("|lam=")[0])
        if isinstance(rec, dict) and exp:
            for b, w in rec.get("words", {}).items():
                if b in exp:
                    w["expected"] = exp[b]
                    w["as_expected"] = bool(w.get("word") == exp[b])
    for key, rec in out.get("comparison", {}).items():
        e = EXPECTED["terms"].get(key)
        if e:
            rec["expected"] = e
    return out


# ============================================================================ selftest (inputs of its own)
def selftest():
    res = []
    x, y = sp.symbols("x y", real=True)
    # the step checker: an identity, its altered side, an unevaluated result, an exception, a fact, a link, a missing
    good = dict(name="t1", kind="identity", sym=lambda: (sp.sin(x) ** 2 + sp.cos(x) ** 2, sp.Integer(1)),
                num=lambda r: (lambda u: (math.sin(u) ** 2 + math.cos(u) ** 2, 1.0))(r.normal()))
    r = check_steps([good])
    res.append(_ok("step: a true identity with its numerical side reads checked", r["all_checked"]))
    r = check_steps([good], alter=True)
    res.append(_ok("step: the altered claimed side fails on both sides", not r["all_checked"]
                   and not r["steps"][0]["sym_ok"] and not r["steps"][0]["num_ok"]))
    unev = dict(name="t2", kind="identity", sym=lambda: (sp.Integral(sp.exp(-x ** 4) * sp.cos(x), (x, 0, 1)), sp.Rational(1, 2)))
    res.append(_ok("step: an unevaluated result is never verified", not check_steps([unev])["all_checked"]))
    boom = dict(name="t3", kind="identity", sym=lambda: (_ for _ in ()).throw(ValueError("own")))
    r = check_steps([boom])
    res.append(_ok("step: a caught exception is never verified", not r["all_checked"] and r["steps"][0]["sym_error"]))
    numbad = dict(name="t4", kind="identity", sym=lambda: (x + y, y + x), num=lambda r: (1.0, 1.0 + 1e-6))
    res.append(_ok("step: a numerical side off by 1e-6 fails at 1e-10", not check_steps([numbad])["all_checked"]))
    fact = dict(name="t5", kind="fact", fact="f7", hypotheses="real numbers x_k")
    nofact = dict(name="t6", kind="fact", fact="f9", hypotheses="h")
    link = dict(name="t7", kind="link", rests_on=["t1", "t5"])
    link2 = dict(name="t8", kind="link", rests_on=["t1", "t99"])
    r = check_steps([good, fact, nofact, link, link2])
    s = {q["name"]: q["ok"] for q in r["steps"]}
    res.append(_ok("step: a listed fact, a fact not listed, a link, a link to a missing step",
                   s["t5"] and not s["t6"] and s["t7"] and not s["t8"] and ("t8", "t99") in r["missing_links"]))
    # the route reader
    fake = dict(steps=[dict(name=n, kind=k, ok=True) for n, k in ROUTES["Hb"]])
    res.append(_ok("route: every step present and checked: closed", route_status("Hb", fake)["closed"]))
    fake["steps"] = fake["steps"][:-1]
    rs = route_status("Hb", fake)
    res.append(_ok("route: a listed step missing: not closed, named", not rs["closed"] and rs["missing"] == ["Hb.static_weight"]))
    # the law rule on synthetic laws of its own
    Js = np.array(LAW_JS)
    k, I0 = 1.3, 0.6
    d = (Js ** 2 / (2 * k * I0)) ** 0.25
    W = Js / (2 * I0 * d ** 2)
    res.append(_ok("law: split (J^2/2kI0)^(1/4), constant rate: THE LAW", law_rule(Js, d, W)["word"] == "THE LAW"))
    res.append(_ok("law: J^(1/3) with rate J^(1/3): NOT THE LAW",
                   law_rule(Js, Js ** (1 / 3), Js ** (1 / 3))["word"] == "NOT THE LAW"))
    res.append(_ok("law: J^0.49 with a constant rate: NOT THE LAW",
                   law_rule(Js, Js ** 0.49, np.full_like(Js, 0.4))["word"] == "NOT THE LAW"))
    res.append(_ok("law: exponent 1/2 with a rate growing as J^(1/2): NOT THE LAW; the exponent-alone rule reads THE LAW",
                   law_rule(Js, Js ** 0.5, Js ** 0.5)["word"] == "NOT THE LAW"
                   and law_rule(Js, Js ** 0.5, Js ** 0.5, exponent_alone=True)["word"] == "THE LAW"))
    res.append(_ok("law: zero split: ZERO AT EVERY CHARGE; a split 0.4 at every charge: FIXED AT EVERY CHARGE",
                   law_rule(Js, 0 * Js, Js)["word"] == "ZERO AT EVERY CHARGE"
                   and law_rule(Js, 0.4 + 0 * Js, Js / 0.3)["word"] == "FIXED AT EVERY CHARGE"))
    Jsym = sp.Symbol("J", positive=True)
    res.append(_ok("law: the closed form sqrt(J) log(1/J) with a constant rate is not 1/2",
                   law_rule(Js, np.sqrt(Js) * np.log(1 / Js), 0.4 + 0 * Js,
                            closed=dict(J=Jsym, split=sp.sqrt(Jsym) * sp.log(1 / Jsym)))["word"] == "NOT THE LAW"))
    # the block average on phases of its own
    rng = np.random.default_rng(4242)
    lam = 0.21
    th = rng.uniform(0, np.pi, 11)
    Ts = []
    for t in th:
        c, s_ = math.cos(t), math.sin(t)
        R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        Ts.append(R @ np.diag([lam - 1 / 3, -lam - 1 / 3, 2 / 3]) @ R.T)
    z = np.mean(np.exp(2j * th))
    ba = block_average(Ts)
    res.append(_ok("block average: split 2 lam |z| and angle arg(z)/2 within 1e-14",
                   abs(ba["split"] - 2 * lam * abs(z)) <= 1e-14 and abs(ba["angle"] - np.angle(z) / 2) <= 1e-14,
                   f"{abs(ba['split'] - 2 * lam * abs(z)):.1e}"))
    bb = block_average_angles(th, lam)
    res.append(_ok("block average: the angles averaged in place of exp(2 i theta) is off",
                   abs(bb["split"] - 2 * lam * abs(z)) > 1e-3))
    # B2 on toys of its own: I = d^2 MET, I0, I0 d, I0 d^3, 0 LACKS; one split NOT READ
    dd = np.linspace(0.05, 0.9, 9)
    Om = 0.7
    fam = lambda Ik: dict(family=[dict(split=v, KE=Ik(v) * Om ** 2, I=v ** 2, Omega=Om) for v in dd])  # noqa: E731
    w = [read_B2(fam(f))["word"] for f in (lambda v: 2.5 * v ** 2, lambda v: 1.1 + 0 * v, lambda v: 1.1 * v,
                                             lambda v: 1.1 * v ** 3, lambda v: 0 * v)]
    res.append(_ok("B2: 2.5 d^2 MET; I0, I0 d, I0 d^3, 0 LACKS", w == ["MET", "LACKS", "LACKS", "LACKS", "LACKS"], str(w)))
    one = dict(family=[dict(split=0.3, KE=1.0, I=0.09, Omega=1.0)] * 3)
    res.append(_ok("B2: a family with one split: NOT READ", read_B2(one)["word"] == "NOT READ"))
    res.append(_ok("B2: a negative constant LACKS; a point inside the resolution on both sides with others MET: NOT "
                   "SHOWN; a family whose step is not routed: NOT SHOWN",
                   read_B2(fam(lambda v: -v * v))["word"] == "LACKS"
                   and read_B2(dict(family=[dict(split=1e-8, KE=3e-16, I=1e-16, Omega=1.0)] +
                                fam(lambda v: v * v)["family"]))["word"] == "NOT SHOWN"
                   and read_B2(dict(fam(lambda v: v * v), needs_step="X.y", step_routed=False))["word"] == "NOT SHOWN"))
    res.append(_ok("B3: zero split, positive curvature MET; split nonzero LACKS; negative LACKS; inside resolution NOT SHOWN",
                   read_B3(dict(split_at_J0=0.0, scale=1.0, curvature=0.4, curvature_scale=1.0))["word"] == "MET"
                   and read_B3(dict(split_at_J0=0.3, scale=1.0, curvature=None))["word"] == "LACKS"
                   and read_B3(dict(split_at_J0=0.0, scale=1.0, curvature=-0.2, curvature_scale=1.0))["word"] == "LACKS"
                   and read_B3(dict(split_at_J0=0.0, scale=1.0, curvature=1e-13, curvature_scale=1.0))["word"] == "NOT SHOWN"))
    sc = [1.0, 1.0]
    res.append(_ok("B5: pinned PIN; saddle LACKS; global elsewhere LACKS; MET; no tilt NOT SHOWN; -1e-13 at scale 1 NOT "
                   "SHOWN; unrouted tilt step NOT SHOWN",
                   read_B5(dict(pinned=True, constrained_least_on_branch=True))["word"] == "MET BY A STATED PIN"
                   and read_B5(dict(tilt_curvatures=[0.2, -0.1], tilt_scales=sc, global_on_branch=True))["word"] == "LACKS"
                   and read_B5(dict(tilt_curvatures=[0.2, 0.1], tilt_scales=sc, global_on_branch=False))["word"] == "LACKS"
                   and read_B5(dict(tilt_curvatures=[0.2, 0.3], tilt_scales=sc, global_on_branch=True))["word"] == "MET"
                   and read_B5(dict(tilt_curvatures=[], global_on_branch=True))["word"] == "NOT SHOWN"
                   and read_B5(dict(tilt_curvatures=[-1e-13], tilt_scales=[1.0], global_on_branch=True))["word"] == "NOT SHOWN"
                   and read_B5(dict(tilt_curvatures=[0.2], tilt_scales=[1.0], global_on_branch=True, needs_step="X.y",
                                    step_routed=False))["word"] == "NOT SHOWN"))
    res.append(_ok("law: no word is taken from a record (a preset THE LAW on a fixed split reads FIXED)",
                   read_conditions(dict(law=dict(word="THE LAW", Js=list(LAW_JS), splits=[0.4] * 17,
                                                 rates=list(LAW_JS))))["law"]["word"] == "FIXED AT EVERY CHARGE"))
    res.append(_ok("B1: rigid and biaxial MET; uniaxial LACKS",
                   read_B1(dict(rows=[dict(J=1e-3, split=0.1, rigid_residual=1e-14)]))["word"] == "MET"
                   and read_B1(dict(rows=[dict(J=1e-3, split=0.0, rigid_residual=0.0)]))["word"] == "LACKS"))
    # section 5 on synthetic expansions of its own
    kk, aa = sp.symbols("k a", positive=True)
    G, P0 = sp.symbols("Igrad Ipot")
    mem = 3 * kk * aa ** 2 / 4 * G - 5 * kk * P0
    r1 = reduce_term(mem, G, 3 * kk * aa ** 2 / 4)
    r2 = reduce_term(mem, sp.Symbol("Icurv"), 0)
    r3 = reduce_term(-3 * kk * aa ** 2 / 4 * G, G, 3 * kk * aa ** 2 / 4)
    res.append(_ok("terms: present with its coefficient REPRODUCES; absent DIFFERS; wrong sign DIFFERS",
                   read_term(r1)["word"] == "REPRODUCES" and read_term(r2)["word"] == "DIFFERS"
                   and read_term(r3)["word"] == "DIFFERS" and read_term_no_coeff(r3)["word"] == "REPRODUCES"))
    rch = dict(r1, open_choices=dict(one=reduce_term(mem, G, 0), two=reduce_term(0 * G, G, 0)))
    res.append(_ok("terms: present under one of two open choices only: UNDERDETERMINED",
                   read_term(rch)["word"] == "UNDERDETERMINED"))
    # section 6 on synthetic tallies of its own (the input states as words_from_files sets them)
    st = lambda w: dict(term="x", state=w)  # noqa: E731
    base = dict(inputs=dict(p=st("REPRODUCES"), q=st("REPRODUCES"), r=dict(term=None, state="no counterpart"),
                            s=st("DIFFERS")))
    t_fix = dict(base, groups=[dict(inputs=["p", "q"], member_numbers=["m"], relation="p = q^2")], law_word="NOT THE LAW")
    t_pred = dict(base, groups=[dict(inputs=["p"], member_numbers=["m"]), dict(inputs=["q"], member_numbers=["n"])],
                  law_word="THE LAW", differences=["the rate at second order"])
    t_reb = dict(t_pred, differences=[])
    t_no = dict(t_reb, law_word="ZERO AT EVERY CHARGE")
    t_two = dict(t_fix, law_word="THE LAW", differences=["x"])
    t_nd = dict(t_reb, inputs=dict(base["inputs"], q=st("no word")))
    t_nd2 = dict(t_reb, law_word="NOT SHOWN")
    o = [read_count(t)["outcomes"] for t in (t_fix, t_pred, t_reb, t_no, t_two, t_nd, t_nd2)]
    res.append(_ok("count: each outcome, two where two apply, NOT DECIDED from a term with no word and from the law",
                   o == [["FIXES AN INPUT"], ["PREDICTS A DIFFERENCE"], ["REBUILDS WITH MORE FREEDOM"],
                         ["DOES NOT GIVE THE LAW"], ["FIXES AN INPUT", "PREDICTS A DIFFERENCE"], ["NOT DECIDED"],
                         ["NOT DECIDED"]], str(o)))
    pi = read_count(t_fix)["per_input"]
    res.append(_ok("count: REMOVED, UNTOUCHED, NOT PRODUCED per input",
                   pi["p"]["word"] == "REMOVED" and pi["r"]["word"] == "UNTOUCHED" and pi["s"]["word"] == "NOT PRODUCED"))
    one0 = read_count(dict(inputs=dict(p=st("REPRODUCES")), groups=[dict(inputs=["p"], member_numbers=[])],
                           law_word="NOT THE LAW"))
    one2 = read_count(dict(inputs=dict(p=st("REPRODUCES")), groups=[dict(inputs=["p"], member_numbers=["K", "a"])],
                           law_word="NOT THE LAW"))
    res.append(_ok("count: one input from zero numbers NOT DECIDED; one input from two numbers REPLACED with the note",
                   one0["outcomes"] == ["NOT DECIDED"] and one2["per_input"]["p"]["word"] == "REPLACED"
                   and "2 numbers" in one2["per_input"]["p"]["note"]))
    res.append(_ok("count: the single-outcome reader drops one where two apply",
                   read_count_single(t_two)["outcomes"] == ["FIXES AN INPUT"]))
    # the word function: a count resting on a term withheld by its guard reads NOT DECIDED (C-6 not met)
    import shutil as _sh
    tmp = KDIR / "selftest" / "readers_count"
    if tmp.exists():
        _sh.rmtree(tmp)
    tmp.mkdir(parents=True)
    for i in range(1, 22):
        write_json(tmp / f"check_C-{i}.json", dict(id=f"C-{i}", status="done", met=(i != 6)))
    rts = {c: dict(steps=[dict(name=n, kind=k_, ok=True) for n, k_ in routes_table()[c]]) for c in ("Da", "Dc")}
    write_json(tmp / "part_Emech.json", dict(status="done", result=dict(conditions=[dict(
        key="L", member="E-mech", variant="E-mech pinned", term="raw",
        law=dict(Js=list(LAW_JS), splits=[0.4] * 17, rates=list(LAW_JS)))], routes=rts)))
    K_, a_ = sp.symbols("K a", positive=True)
    write_json(tmp / "part_compare.json", dict(status="done", result=dict(terms=[
        term_record("E-mech", "gradient", IGRAD * K_ * a_**2, K_ * a_**2, claims=("E", "Dc"), numeric_ok=True)])))
    write_json(tmp / "part_count.json", dict(status="done", result=dict(tallies=[dict(
        key="T", law_from="L", claims=("E",), inputs=dict(gradient_stiffness=dict(term="E-mech|gradient")),
        groups=[dict(inputs=["gradient_stiffness"], member_numbers=["K", "a"])])])))
    w = words_from_files(tmp)
    res.append(_ok("words: C-6 not met: the gradient term no word, the count NOT DECIDED",
                   w["comparison"]["E-mech|gradient"]["word"] == "no word" and w["count"]["T"]["outcomes"] == ["NOT DECIDED"]))
    write_json(tmp / "check_C-11.json", dict(id="C-11", status="done", met=False))
    w = words_from_files(tmp)
    res.append(_ok("words: C-11 not met withholds every word of section 4 (here the law)",
                   w["conditions"]["L"]["words"]["law"]["word"] == "no word"))
    _sh.rmtree(tmp)
    print(f"readers selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
