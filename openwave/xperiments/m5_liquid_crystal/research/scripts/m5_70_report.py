"""M5.70, the reads on the energy rows (m5_70_task_details.md, TASK PLANNING sections 0, 6 and 7; m5_70_amendment_1.md
sections I to VI and IX): RESOLVED per key, the epsilon-resolution rule, the quantities (22) and (23), the registered read
OW70-R parts (a), (b), (c) with their key words and part words, the prints of section V (24) and of section IX, the
first-order prints of part (c), the energy table; controls C-5, C-5 (extended), C-6, C-7, C-20 (which read rows).

EQUATIONS FIRST
---------------
With T_b = (pi/3) sqrt(kappa H) delta^3 the bound (4), T_0 the E0 row and T_C the EC row of the same delta and wall,
T_R a row under reading R (amendment section III):
    s_R = 100 (T_R - T_0) / (T_0 - T_b),  D = T(471) - T(100),  X_R = D_R - D_C,  e_R = |X_R^(1500) - X_R^(3000)|   (22)
    F_19 = pi K delta^2 eps^4 / (delta^4 + eps^4) ln(471/100)                                               (23)
(a) AGREES when |X_A2| <= e_A2 + 1e-12 T_A2(471); read only where
    c* / (pi K delta^2) <= (1 - w(delta)) / 3,  c* = (e_A2 + 1e-12 T_A2(471)) / ln 4.71, 1 - w(delta) = eps^4 / (delta^4 + eps^4).
(b) READABLE when e_B <= 0.05 F_19; MATCHES when |X_B - F_19| <= 0.05 F_19.
(c) WITHIN ONE POINT when |s_R - s_reg| <= 1, s_reg = -2.56 (A2), +2.96 (B, delta 0.03), +2.98 (B, delta 0.01).
The prints (24): p_eps = ln[(T_eps1 - T_0)/(T_eps2 - T_0)] / ln(eps1/eps2), p_delta = ln[Q(delta1)/Q(delta2)] / ln(delta1/delta2),
Q = T or T - T_b. RESOLVED (M5.68 amendment 2 section VI): both ends CONVERGED and within 1e-4 relative.

EQUATION-TO-CODE MAP
--------------------
    RESOLVED, the epsilon rule, the key word       key_status
    (22), (23)                                      diff_X, f19
    OW70-R (a), (b), (c), the part words            part_a, part_b, part_c, part_word
    (24) and the section IX print                   print_eps_trend, print_delta_scaling, print_ix, print_eps_two
    every word, score and print at once             words (one function of the end files and the control results)
    C-5, C-5 (extended), C-6, C-7, C-20             control_C5, control_C5x, control_C6, control_C7, control_C20

MODES
-----
    python3 m5_70_report.py --control C-5|C-5x|C-6|C-7|C-20 --out ../checkpoints/m5_70/run/controls/ID [--try N]
    python3 m5_70_report.py --words --out FILE
    python3 m5_70_report.py --summary ../data/m5_70_summary.json --plots ../plots --from WORDS_FILE
    python3 m5_70_report.py --selftest
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

KDIR = HERE.parent / "checkpoints" / "m5_70" / "run"
DATA = HERE.parent / "data"
SQRT10 = math.sqrt(10.0)
DELTAS = (0.03, 0.01, 0.003)
KTAGS = {"K0.0126": 0.0126, "K0.051": 0.051, "Ksqrt10": SQRT10}
WALLS_E = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 32.0, 100.0, 128.0, 471.0)
M568_WALLS = (0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 32.0, 128.0, 471.0)
LN471 = math.log(471.0 / 100.0)
S_REG = {("A2", 0.03): -2.56, ("A2", 0.01): -2.56, ("B", 0.03): 2.96, ("B", 0.01): 2.98}
S_PLAN = {("A2", 0.03): -2.557, ("A2", 0.01): -2.557, ("B", 0.03): 2.957, ("B", 0.01): 2.976}
S_FIRST_0003 = {"A2": -2.5570, "B": 2.9965}
PASS_W = ("AGREES", "MATCHES", "WITHIN ONE POINT")
FAIL_W = ("A DIFFERENCE BEYOND THE GRID ERROR", "DOES NOT MATCH", "OUTSIDE ONE POINT")
RULE_W = ("NOT SENSITIVE ON THESE GRIDS", "NOT READABLE ON THESE GRIDS")
SENTENCE_TAIL = "; no statement on whether it is a minimum (no Hessian read in this go)"


def bound(delta):
    return math.pi / 3.0 * delta ** 3


def f19(K, delta, eps, R1=100.0, R2=471.0):
    return math.pi * K * delta ** 2 * eps ** 4 / (delta ** 4 + eps ** 4) * math.log(R2 / R1)


def eid(rows, delta, R, n, reading=None, eps_div=None, ktag=None):
    if rows == "E":
        return f"E-{reading}-e{int(eps_div)}-{ktag}-d{delta:g}-R{R:g}-n{n}"
    if rows == "E0":
        return f"E0-{ktag}-d{delta:g}-R{R:g}-n{n}"
    return f"EC-d{delta:g}-R{R:g}-n{n}"


def kid(rows, delta, R, reading=None, eps_div=None, ktag=None):
    return eid(rows, delta, R, 0, reading, eps_div, ktag).rsplit("-n", 1)[0]


def parse_key(key):
    p = key.split("-")
    d = dict(rows=p[0], reading=None, eps_div=None, ktag=None, K=0.0)
    for x in p[1:]:
        if x in ("A2", "B"):
            d["reading"] = x
        elif x.startswith("e") and x[1:].isdigit():
            d["eps_div"] = float(x[1:])
        elif x.startswith("K"):
            d["ktag"], d["K"] = x, KTAGS[x]
        elif x.startswith("d"):
            d["delta"] = float(x[1:])
        elif x.startswith("R"):
            d["R"] = float(x[1:])
    return d


# ============================================================================= guards
def g5x(delta):
    """the id of C-5 (extended) at one delta: it is evaluated per delta, and each delta's result guards only that
    delta (amendment section IV, as ruled)."""
    return f"C-5x@{delta:g}"


def g20(delta):
    return f"C-20@{delta:g}"


def guards_of_key(key):
    """the controls that guard a row key (plan section 5's Guards column, amendment section IV; the readings of the
    run, logged as such): C-3 every row; C-1, C-2, C-17, C-19 the E rows; C-6 the E0 rows at M5.68's walls
    and delta 0.03, 0.01, C-5 (extended) at that delta the other E0 rows; C-5 the EC rows at the wall 8, delta 0.03,
    0.01, C-5 (extended) at that delta the other EC rows; C-5 (extended) at 0.003 every row at delta 0.003."""
    p = parse_key(key)
    g = ["C-3"]
    if p["rows"] == "E":
        g += ["C-1", "C-2", "C-17", "C-19"]
    elif p["rows"] == "E0":
        g += ["C-6"] if (p["delta"] in (0.03, 0.01) and p["R"] in M568_WALLS) else [g5x(p["delta"])]
    else:
        g += ["C-5"] if (p["R"] == 8.0 and p["delta"] in (0.03, 0.01)) else [g5x(p["delta"])]
    if p["delta"] == 0.003 and g5x(0.003) not in g:
        g.append(g5x(0.003))
    return g


def unmet(ctrls, ids):
    """the guarding controls not met (a control with no result counts as not met). An id 'C-5x@0.03' reads the
    per-delta entry of that control's result."""
    out = []
    for c in ids:
        base, _, dl = c.partition("@")
        r = ctrls.get(base)
        if r is None:
            out.append(f"{c} (no result)")
            continue
        if dl:
            pr = (r.get("per_delta") or {}).get(dl)
            if pr is None:
                out.append(f"{c} (no result at this delta)")
            elif not pr.get("met"):
                out.append(f"{c} (not met at this delta)")
        elif not r.get("met"):
            out.append(f"{c} (not met)")
    return out


# ============================================================================= the cap, resumable cuts, numbers
CAP_OVERRIDE = None


def cap_epoch():
    if CAP_OVERRIDE is not None:
        return CAP_OVERRIDE
    try:
        return float((KDIR / "cap_epoch.txt").read_text().strip())
    except Exception:  # noqa: BLE001
        return float("inf")


def _rcut(e):
    """a solve cut by a signal or a power warning before the wall cap (resumable): not a CUT of the plan."""
    import time
    return e is not None and e.get("end") == "CUT" and bool(e.get("resumable")) and time.time() < cap_epoch()


def resumable_before_cap(ends):
    return sorted(u for u, e in ends.items() if _rcut(e))


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ============================================================================= keys
def _cut(e):
    """a CUT of the plan: trimmed at launch, not started before the wall cap, or cut at the wall cap (a resumable cut
    counts as one only once the cap has passed)."""
    return e is not None and e.get("end") == "CUT" and not _rcut(e)


def key_status(ends, ctrls, key):
    """the word of a key: CUT; NOT READ (a guarding control not met); NOT RESOLVED (which end); eps NOT RESOLVED BY THE
    GRID (E keys: the rule of amendment section II on either grid); RESOLVED. With the numbers that decide it."""
    p = parse_key(key)
    e1, e3 = ends.get(key + "-n1500"), ends.get(key + "-n3000")
    st = dict(key=key, T1500=None, T3000=None, guards=guards_of_key(key))
    for nm, e in (("T1500", e1), ("T3000", e3)):
        if e is not None and e.get("end") == "CONVERGED" and _finite(e.get("T")):
            st[nm] = e.get("T")
    if _rcut(e1) or _rcut(e3):
        return dict(st, word="NOT READ", reason="a solve cut by a signal or a power warning before the wall cap "
                                                "(resumable): resume it before any read")
    if _cut(e1) or _cut(e3):
        why = "; ".join(f"{n} {e.get('reason')}" for n, e in (("1500", e1), ("3000", e3)) if _cut(e))
        return dict(st, word="CUT", reason=why, trimmed=any("trimmed at launch" in str((e or {}).get("reason"))
                                                           for e in (e1, e3) if _cut(e)))
    nonfin = [nm for nm, e in (("1500", e1), ("3000", e3))
              if e is not None and e.get("end") == "CONVERGED" and not _finite(e.get("T"))]
    if nonfin:
        return dict(st, word="NOT READ", reason="a non-finite energy in the end of " + ", ".join(nonfin))
    um = unmet(ctrls, st["guards"])
    bad = [f"{nm} {('no end file' if e is None else e.get('end'))}" for nm, e in (("1500", e1), ("3000", e3))
           if e is None or e.get("end") != "CONVERGED"]
    diff = None
    if not bad:
        diff = abs(e3["T"] / e1["T"] - 1)
    st["diff"] = diff
    resolved = (not bad) and diff <= 1e-4
    st["resolved"] = bool(resolved)
    eps_ok = None
    if p["rows"] == "E":
        rules = [None if e is None else e.get("eps_rule") for e in (e1, e3)]
        st["eps_rule"] = rules
        eps_ok = all(r is not None and r.get("eps_resolved") for r in rules)
    st["eps_resolved"] = eps_ok
    if um:
        return dict(st, word="NOT READ", reason="a guarding control: " + ", ".join(um))
    if not resolved:
        return dict(st, word="NOT RESOLVED", reason="; ".join(bad) if bad else f"the two grids differ by {diff:.2e}")
    if eps_ok is False:
        return dict(st, word="ε NOT RESOLVED BY THE GRID", reason="the rule of amendment section II on a grid")
    return dict(st, word="RESOLVED", reason=None)


def sentence(key):
    p = parse_key(key)
    if p["rows"] == "E" and p["reading"] == "A2":
        return "the energy of the symmetric continuous-core line under A2, the author's form, at this ε" + SENTENCE_TAIL
    if p["rows"] == "E":
        return ("the energy of the symmetric continuous-core line under B, a control column (what a turn of the frame "
                "that is not free would cost), at this ε" + SENTENCE_TAIL)
    if p["rows"] == "E0":
        return "the energy of the symmetric continuous-core line under the unweighted term (ε = 0)" + SENTENCE_TAIL
    return "the energy of the symmetric continuous-core line at zero coupling" + SENTENCE_TAIL


def all_keys():
    ks = []
    for d in DELTAS:
        for rd in ("A2", "B"):
            for ed in (10, 30):
                for kt in KTAGS:
                    ks += [kid("E", d, R, rd, ed, kt) for R in WALLS_E]
            ks += [kid("E", d, 8.0, rd, 100, kt) for kt in KTAGS]
        for kt in KTAGS:
            ks += [kid("E0", d, R, ktag=kt) for R in WALLS_E]
        ks += [kid("EC", d, R) for R in (8.0, 100.0, 471.0)]
    return ks


# ============================================================================= (22)
def _T(ends, key, n):
    e = ends.get(f"{key}-n{n}")
    return None if (e is None or e.get("end") != "CONVERGED" or not _finite(e.get("T"))) else e["T"]


def diff_X(ends, krow100, krow471, kc100, kc471):
    """X per grid, X (3000), e, T(471) (3000) of (22); None where an end is missing or not CONVERGED."""
    X = {}
    for n in (1500, 3000):
        v = [_T(ends, k, n) for k in (krow471, krow100, kc471, kc100)]
        if any(x is None for x in v):
            return None
        X[n] = (v[0] - v[1]) - (v[2] - v[3])
    return dict(X=X[3000], X1500=X[1500], e=abs(X[1500] - X[3000]), T471=_T(ends, krow471, 3000))


def _key_gate(ends, ctrls, keys, extra_guards):
    """CUT if a key is CUT; NOT READ (with reasons) if a key is not RESOLVED, reads eps NOT RESOLVED BY THE GRID, or a
    guard (its own or the part's) is not met; None otherwise."""
    sts = [key_status(ends, ctrls, k) for k in keys]
    if any(s["word"] == "CUT" for s in sts):
        return "CUT", [f"{s['key']}: {s['reason']}" for s in sts if s["word"] == "CUT"], sts
    why = [f"{s['key']}: {s['word']} ({s['reason']})" for s in sts if s["word"] != "RESOLVED"]
    um = unmet(ctrls, extra_guards)
    if um:
        why.append("the part's guard: " + ", ".join(um))
    return ("NOT READ", why, sts) if why else (None, [], sts)


def part_a_key(ends, ctrls, ktag, eps_div, delta):
    K = KTAGS[ktag]
    eps = delta / eps_div
    ka = [kid("E", delta, R, "A2", eps_div, ktag) for R in (100.0, 471.0)]
    kc = [kid("EC", delta, R) for R in (100.0, 471.0)]
    rec = dict(part="a", ktag=ktag, K=K, eps_div=eps_div, delta=delta, keys=ka + kc)
    w, why, _ = _key_gate(ends, ctrls, ka + kc, [g20(delta), g5x(delta)])
    if w:
        return dict(rec, word=w, why=why)
    q = diff_X(ends, ka[0], ka[1], kc[0], kc[1])
    tol = q["e"] + 1e-12 * q["T471"]
    cstar = tol / LN471
    sens = cstar / (math.pi * K * delta ** 2)
    thr = (eps ** 4 / (delta ** 4 + eps ** 4)) / 3.0
    rec.update(X=q["X"], X1500=q["X1500"], e=q["e"], T471=q["T471"], tol=tol, cstar=cstar, sensitivity=sens,
               sensitivity_bar=thr, one_minus_w_delta=3 * thr)
    kb = [kid("E", delta, R, "B", eps_div, ktag) for R in (100.0, 471.0)]
    qb = diff_X(ends, kb[0], kb[1], kc[0], kc[1])
    if qb is not None:
        tb = qb["e"] + 1e-12 * qb["T471"]
        rec["B_row_same_test"] = dict(X=qb["X"], e=qb["e"], tol=tb, agrees=bool(abs(qb["X"]) <= tb))
    if sens > thr:
        return dict(rec, word="NOT SENSITIVE ON THESE GRIDS")
    if abs(q["X"]) <= tol:
        return dict(rec, word="AGREES")
    return dict(rec, word="A DIFFERENCE BEYOND THE GRID ERROR", sign="+" if q["X"] > 0 else "-")


def part_b_key(ends, ctrls, ktag, eps_div, delta):
    K = KTAGS[ktag]
    eps = delta / eps_div
    kb = [kid("E", delta, R, "B", eps_div, ktag) for R in (100.0, 471.0)]
    kc = [kid("EC", delta, R) for R in (100.0, 471.0)]
    rec = dict(part="b", ktag=ktag, K=K, eps_div=eps_div, delta=delta, keys=kb + kc)
    g = (["C-7"] if delta in (0.03, 0.01) else ["C-19"]) + [g5x(delta)]
    e471 = {n: ends.get(f"{kb[1]}-n{n}") for n in (1500, 3000)}
    rec["annulus_print"] = {n: (None if e is None else e.get("annulus")) for n, e in e471.items()}
    w, why, _ = _key_gate(ends, ctrls, kb + kc, g)
    if w:
        return dict(rec, word=w, why=why)
    q = diff_X(ends, kb[0], kb[1], kc[0], kc[1])
    F = f19(K, delta, eps)
    rec.update(X=q["X"], X1500=q["X1500"], e=q["e"], F19=F, X_over_F19=q["X"] / F, e_over_F19=q["e"] / F)
    if q["e"] > 0.05 * F:
        return dict(rec, word="NOT READABLE ON THESE GRIDS")
    if abs(q["X"] - F) <= 0.05 * F:
        return dict(rec, word="MATCHES")
    return dict(rec, word="DOES NOT MATCH")


def part_c_key(ends, ctrls, reading, ktag, delta, R, first=None):
    K = KTAGS[ktag]
    kr = kid("E", delta, R, reading, 10, ktag)
    k0 = kid("E0", delta, R, ktag=ktag)
    rec = dict(part="c", reading=reading, ktag=ktag, K=K, K_over_delta=K / delta, delta=delta, R=R, keys=[kr, k0])
    if first is not None:
        rec["first_order_s"] = first(reading, K, delta, R)
    scored = delta in (0.03, 0.01)
    w, why, _ = _key_gate(ends, ctrls, [kr, k0], ["C-19", g5x(delta)])
    if w:
        return dict(rec, word=w if scored else "PRINT ONLY: " + w, why=why, scored=scored)
    Tb = bound(delta)
    s = {n: 100.0 * (_T(ends, kr, n) - _T(ends, k0, n)) / (_T(ends, k0, n) - Tb) for n in (1500, 3000)}
    rec.update(s=s[3000], s1500=s[1500], scored=scored)
    if not scored:
        return dict(rec, word="PRINT ONLY (not scored at delta 0.003)", first_order_reference=S_FIRST_0003[reading])
    sreg = S_REG[(reading, delta)]
    rec.update(s_reg=sreg, s_plan=S_PLAN[(reading, delta)], dev=s[3000] - sreg,
               stricter_within=bool(abs(s[3000] - sreg) <= 0.01 * abs(sreg)))
    return dict(rec, word="WITHIN ONE POINT" if abs(s[3000] - sreg) <= 1.0 else "OUTSIDE ONE POINT")


def part_word(keys):
    """the word of a part (amendment section III), by the first test that holds, with the counts."""
    cnt = {}
    for k in keys:
        cnt[k["word"]] = cnt.get(k["word"], 0) + 1
    failed = [k for k in keys if k["word"] in FAIL_W]
    if failed:
        lst = [dict(keys=k["keys"], R=k.get("R"), K=k.get("K"), K_over_delta=k.get("K_over_delta"),
                    eps_div=k.get("eps_div"), delta=k.get("delta"), reading=k.get("reading")) for k in failed]
        return dict(word="NOT MET", counts=cnt, failing_keys=lst)
    if not any(k["word"] in PASS_W for k in keys):
        return dict(word="NO KEY READ", counts=cnt)
    if any(k["word"] == "NOT READ" for k in keys):
        return dict(word="PARTLY READ", counts=cnt)
    return dict(word="MET", counts=cnt)


PART_SENTENCE = {"a": "the code or the identities fail at the listed keys, by the author's registered read",
                 "b": "the code or the identities fail at the listed keys, by the author's registered read",
                 "c": "the first-order numbers do not describe the relaxed line at the listed keys"}


def part_a(ends, ctrls):
    return [part_a_key(ends, ctrls, kt, ed, d) for d in DELTAS for ed in (10, 30) for kt in KTAGS]


def part_b(ends, ctrls):
    return [part_b_key(ends, ctrls, kt, ed, d) for d in DELTAS for ed in (10, 30) for kt in KTAGS]


def part_c(ends, ctrls, first=None, deltas=(0.03, 0.01)):
    return [part_c_key(ends, ctrls, rd, kt, d, R, first) for d in deltas for rd in ("A2", "B") for kt in KTAGS
            for R in WALLS_E]


# ============================================================================= prints
def _p(a, b, r):
    try:
        return math.log(a / b) / math.log(r)
    except (ValueError, ZeroDivisionError, TypeError):
        return None


def print_eps_two(ends, ctrls):
    """plan section 7: per E key pair at each wall, T(delta/10) - T_0, T(delta/30) - T_0, p (3000 radii; 1500 beside);
    no word; a key that reads eps NOT RESOLVED BY THE GRID gives no read."""
    out = []
    for d in DELTAS:
        for rd in ("A2", "B"):
            for kt in KTAGS:
                for R in WALLS_E:
                    k10, k30, k0 = kid("E", d, R, rd, 10, kt), kid("E", d, R, rd, 30, kt), kid("E0", d, R, ktag=kt)
                    ws = {k: key_status(ends, ctrls, k)["word"] for k in (k10, k30, k0)}
                    rec = dict(reading=rd, ktag=kt, delta=d, R=R, words=ws)
                    if any(w != "RESOLVED" for w in ws.values()):
                        out.append(dict(rec, read=None))
                        continue
                    v = {}
                    for n in (1500, 3000):
                        a, b, z = _T(ends, k10, n), _T(ends, k30, n), _T(ends, k0, n)
                        v[n] = dict(size10=a - z, size30=b - z, p=_p(a - z, b - z, 3.0))
                    out.append(dict(rec, read=v[3000], read1500=v[1500]))
    return out


def print_eps_trend(ends, ctrls):
    """amendment section V: at the wall 8, each reading, coupling and delta, the sizes T_eps - T_0 at delta/10, /30,
    /100 with their change between the grids beside, and p_eps between neighbors."""
    out = []
    for d in DELTAS:
        for rd in ("A2", "B"):
            for kt in KTAGS:
                k0 = kid("E0", d, 8.0, ktag=kt)
                rec = dict(reading=rd, ktag=kt, delta=d, words={})
                sizes = {}
                w0 = key_status(ends, ctrls, k0)["word"]
                rec["words"][k0] = w0
                for ed in (10, 30, 100):
                    k = kid("E", d, 8.0, rd, ed, kt)
                    wk = key_status(ends, ctrls, k)["word"]
                    rec["words"][k] = wk
                    if wk != "RESOLVED" or w0 != "RESOLVED":
                        sizes[ed] = dict(size=None, size1500=None, grid_change=None, T=_T(ends, k, 3000),
                                         no_read=f"{k}: {wk}; {k0}: {w0}")
                        continue
                    vals = {n: _T(ends, k, n) - _T(ends, k0, n) for n in (1500, 3000)}
                    sizes[ed] = dict(size=vals[3000], size1500=vals[1500], grid_change=vals[1500] - vals[3000],
                                     T=_T(ends, k, 3000))
                rec["sizes"] = sizes
                rec["p_10_30"] = _p(sizes[10]["size"], sizes[30]["size"], 3.0)
                rec["p_30_100"] = _p(sizes[30]["size"], sizes[100]["size"], 100.0 / 30.0)
                out.append(rec)
    return out


def print_delta_scaling(ends, ctrls):
    """amendment section V: at the walls 8 and 471, each reading (A2 and B at each eps that runs at the wall, E0, EC)
    and coupling: T, T/T_b, T - T_b, and p_delta of both between 0.03 and 0.01 and between 0.01 and 0.003."""
    out = []
    for R in (8.0, 471.0):
        series = []
        for rd in ("A2", "B"):
            for ed in ((10, 30, 100) if R == 8.0 else (10, 30)):
                for kt in KTAGS:
                    series.append((f"{rd} delta/{ed} {kt}", lambda d, rd=rd, ed=ed, kt=kt: kid("E", d, R, rd, ed, kt)))
        for kt in KTAGS:
            series.append((f"E0 {kt}", lambda d, kt=kt: kid("E0", d, R, ktag=kt)))
        series.append(("EC", lambda d: kid("EC", d, R)))
        for name, f in series:
            v = {}
            for d in DELTAS:
                k = f(d)
                T = _T(ends, k, 3000)
                v[d] = dict(key=k, word=key_status(ends, ctrls, k)["word"], T=T,
                            T_over_Tb=None if T is None else T / bound(d), T_minus_Tb=None if T is None else T - bound(d))
            pd = {}
            for d1, d2 in ((0.03, 0.01), (0.01, 0.003)):
                a, b = v[d1], v[d2]
                pd[f"{d1:g}_{d2:g}"] = dict(T=_p(a["T"], b["T"], d1 / d2) if a["T"] and b["T"] else None,
                                            T_minus_Tb=_p(a["T_minus_Tb"], b["T_minus_Tb"], d1 / d2)
                                            if a["T"] and b["T"] else None)
            out.append(dict(R=R, series=name, by_delta=v, p_delta=pd))
    return out


def print_ix(ends, ctrls, a_keys):
    """amendment section IX: per coupling and eps delta/10, delta/30, at the three delta: X_A2, e_A2,
    X_A2 / (pi K delta^2 ln 4.71) and the word of part (a)."""
    idx = {(k["ktag"], k["eps_div"], k["delta"]): k for k in a_keys}
    out = []
    for kt in KTAGS:
        for ed in (10, 30):
            line = dict(ktag=kt, eps_div=ed, by_delta={})
            for d in DELTAS:
                k = idx[(kt, ed, d)]
                X = k.get("X")
                line["by_delta"][d] = dict(X=X, X1500=k.get("X1500"), e=k.get("e"), word=k["word"],
                                           coefficient=None if X is None else X / (math.pi * KTAGS[kt] * d ** 2 * LN471))
            out.append(line)
    return out


def energy_table(ends, ctrls):
    out = []
    for k in all_keys():
        s = key_status(ends, ctrls, k)
        out.append(dict(key=k, word=s["word"], reason=s["reason"], T=s["T3000"], T1500=s["T1500"], diff=s.get("diff"),
                        eps_rule=s.get("eps_rule"), sentence=sentence(k)))
    return out


# ============================================================================= the one function of the end files
def words(ends, ctrls, first=None):
    """every word, score and print of the energy rows from the end files and the control results (written and
    self-tested before any row; nothing in it changes after a row's end has been read)."""
    a = part_a(ends, ctrls)
    b = part_b(ends, ctrls)
    c = part_c(ends, ctrls, first)
    c3 = part_c(ends, ctrls, first, deltas=(0.003,))
    return dict(energy_table=energy_table(ends, ctrls),
                OW70R=dict(a=dict(keys=a, part=part_word(a), sentence_if_not_met=PART_SENTENCE["a"]),
                           b=dict(keys=b, part=part_word(b), sentence_if_not_met=PART_SENTENCE["b"]),
                           c=dict(keys=c, part=part_word(c), sentence_if_not_met=PART_SENTENCE["c"],
                                  delta_0003_prints=c3)),
                eps_two=print_eps_two(ends, ctrls), eps_trend=print_eps_trend(ends, ctrls),
                delta_scaling=print_delta_scaling(ends, ctrls), ix=print_ix(ends, ctrls, a),
                controls={k: dict(met=v.get("met"), fail_input_fails=v.get("fail_input_fails"),
                                  fail_input_as_plan_says=v.get("fail_input_as_plan_says"), tries=v.get("try"))
                          for k, v in ctrls.items()})


def first_order_fn():
    """the first-order shift of each wall of part (c) on the closed form, both grids (C-19's evaluation)."""
    import m5_70_radial as RD

    def f(reading, K, delta, R):
        return {n: RD.first_order_s(reading, 10, K, delta, R, n) for n in (1500, 3000)}
    return f


# ============================================================================= loaders
def load_ends(rows_dir=None):
    rows_dir = Path(rows_dir or KDIR / "rows")
    out = {}
    if rows_dir.exists():
        for f in rows_dir.glob("*/end.json"):
            out[f.parent.name] = json.loads(f.read_text())
    return out


def load_ctrls(ctrl_dir=None):
    ctrl_dir = Path(ctrl_dir or KDIR / "controls")
    out = {}
    if ctrl_dir.exists():
        for f in ctrl_dir.glob("*/result.json"):
            out[f.parent.name] = json.loads(f.read_text())
    return out


def _write(out, d):
    import m5_68_lattice as LT
    LT.write_json(Path(out) / "result.json", d)
    return d


# ============================================================================= controls that read rows
def c5_read(ends, keys, lo_hi, ref=None):
    """T_C / T_b per key and grid against a band (lo, hi) per (key, n) or a reference (ref, tol)."""
    reads, ok = [], True
    for k in keys:
        for n in (1500, 3000):
            e = ends.get(f"{k}-n{n}")
            p = parse_key(k)
            if e is not None and e.get("end") == "CUT" and "trimmed at launch" in str(e.get("reason")):
                reads.append(dict(id=f"{k}-n{n}", trimmed=True))
                continue
            if e is None or e.get("end") != "CONVERGED":
                reads.append(dict(id=f"{k}-n{n}", end=None if e is None else e.get("end"), ok=False))
                ok = False
                continue
            r = e["T"] / bound(p["delta"])
            lo, hi = lo_hi(k, n)
            good = lo <= r <= hi
            ok = ok and good
            reads.append(dict(id=f"{k}-n{n}", T_over_Tb=r, lo=lo, hi=hi, ok=bool(good)))
    return ok, reads


def control_C5(ends, out=None, try_n=1):
    """C-5: the EC rows at the wall 8, delta 0.03 and 0.01, both grids: T over (4) within 1e-5 of M5.68's 1.0000015.
    Failing input: the coupling read from a default of sqrt(10) (the E0 row at sqrt(10) of the same key read as the EC
    row; plan: 43.04 over (4) at R = 8)."""
    keys = [kid("EC", d, 8.0) for d in (0.03, 0.01)]
    ok, reads = c5_read(ends, keys, lambda k, n: (1.0000015 - 1e-5, 1.0000015 + 1e-5))
    fkeys = [kid("E0", d, 8.0, ktag="Ksqrt10") for d in (0.03, 0.01)]
    fok, freads = c5_read(ends, fkeys, lambda k, n: (1.0000015 - 1e-5, 1.0000015 + 1e-5))
    f03 = [r.get("T_over_Tb") for r in freads if r["id"].startswith("E0-Ksqrt10-d0.03-")]
    fails = (not fok) and all(r.get("T_over_Tb") is not None for r in freads)
    d = {"id": "C-5", "met": bool(ok and len(reads) == 4), "try": try_n, "reads": reads,
         "plan_time": dict(M5_68=1.0000015), "fail_input": "the coupling read from a default of sqrt(10)",
         "fail_reads": freads, "fail_input_fails": bool(fails),
         "fail_input_as_plan_says": bool(fails and all(x is not None and abs(x / 43.04 - 1) <= 1e-3 for x in f03)),
         "reading_of_as_plan": "the E0 row at sqrt(10) read as the EC row reads 43.04 within 1e-3 at delta 0.03"}
    return _write(out, d) if out else d


def control_C5x(ends, q_of, out=None, try_n=1):
    """C-5 (extended), evaluated per delta (as ruled): at delta 0.003 the EC rows at the walls 8, 100, 471; at delta
    0.03 and 0.01 the EC rows at the walls 100 and 471 of that delta: T_C / T_b between 1 - 1e-6 and 1 + q + 1e-6, q
    the closed form's own excess on that grid and wall. One result per delta in per_delta; a delta whose keys were all
    trimmed reads met None. Failing input: the coupling read from a default of sqrt(10) (about 300 times the bound at
    delta 0.003)."""
    def band(k, n):
        p = parse_key(k)
        return (1.0 - 1e-6, 1.0 + q_of(p["delta"], p["R"], n) + 1e-6)
    per = {}
    for dl in DELTAS:
        walls = (8.0, 100.0, 471.0) if dl == 0.003 else (100.0, 471.0)
        keys = [kid("EC", dl, R) for R in walls]
        ok, reads = c5_read(ends, keys, band)
        trimmed = all(r.get("trimmed") for r in reads)
        read_any = any("T_over_Tb" in r for r in reads)
        fkeys = [k.replace("EC-", "E0-Ksqrt10-") for k in keys]
        _, freads = c5_read(ends, fkeys, band)
        fails = any("T_over_Tb" in r for r in freads) and not any(r.get("ok") for r in freads)
        per[f"{dl:g}"] = dict(met=None if trimmed else bool(ok and read_any), trimmed=trimmed, reads=reads,
                              fail_reads=freads, fail_input_fails=None if trimmed else bool(fails))
    run = [v for v in per.values() if v["met"] is not None]
    d = {"id": "C-5x", "met": bool(run and all(v["met"] for v in run)), "try": try_n, "per_delta": per,
         "note": "evaluated per delta; each delta's result guards only that delta; keys trimmed at launch are not read; "
                 "a key not CONVERGED makes its delta not met",
         "fail_input": "the coupling read from a default of sqrt(10)",
         "fail_input_fails": bool(run and all(v["fail_input_fails"] for v in run)),
         "fail_input_as_plan_says": bool(run and all(v["fail_input_fails"] for v in run)),
         "plan_time": dict(fail_delta_0003="about 300 times the bound"),
         "reading_of_as_plan": "derived: the failing input reads outside the band (its ratio at delta 0.003 printed)"}
    return _write(out, d) if out else d


def m568_record():
    d = json.loads((DATA / "m5_68_parta.json").read_text())["R1"]
    rec = {}
    for dl in (0.03, 0.01):
        for R in M568_WALLS:
            ent = d[f"i-Kf-d{dl:g}-R{R:g}"]["ends"]
            for n in (1500, 3000):
                rec[(dl, R, n)] = ent[f"R1i-Kf-d{dl:g}-R{R:g}-n{n}"]["T"]
    return rec


def control_C6(ends, out=None, try_n=1, record=None, half_solve=None):
    """C-6: the eps = 0 column at sqrt(10) against M5.68's R1-i (not blind), within 1e-4 relative at M5.68's nine
    walls, delta 0.03 and 0.01, each grid against the same grid of the record. Failing input: the 1/2 normalization
    (one solve of the E0 functional at sqrt(10)/2, delta 0.03, R = 8, 1500 radii, against the record's 43.04; plan:
    24.20)."""
    rec = record if record is not None else m568_record()
    reads, ok = [], True
    for dl in (0.03, 0.01):
        for R in M568_WALLS:
            k = kid("E0", dl, R, ktag="Ksqrt10")
            for n in (1500, 3000):
                e = ends.get(f"{k}-n{n}")
                if e is not None and e.get("end") == "CUT" and "trimmed at launch" in str(e.get("reason")):
                    reads.append(dict(id=f"{k}-n{n}", trimmed=True))
                    continue
                if e is None or e.get("end") != "CONVERGED":
                    reads.append(dict(id=f"{k}-n{n}", end=None if e is None else e.get("end"), ok=False))
                    ok = False
                    continue
                r = e["T"] / rec[(dl, R, n)] - 1
                good = abs(r) <= 1e-4
                ok = ok and good
                reads.append(dict(id=f"{k}-n{n}", T=e["T"], record=rec[(dl, R, n)], rel=r, ok=bool(good)))
    if half_solve is None:
        half_solve = _half_solve(out)
    Th = half_solve
    rel_f = Th / rec[(0.03, 8.0, 1500)] - 1
    d = {"id": "C-6", "met": bool(ok), "try": try_n, "reads": reads, "bar": 1e-4,
         "fail_input": "the 1/2 normalization (sqrt(10)/2), delta 0.03, R = 8, 1500 radii",
         "fail_T": Th, "fail_T_over_Tb": Th / bound(0.03), "fail_rel": rel_f,
         "fail_input_fails": bool(abs(rel_f) > 1e-4),
         "fail_input_as_plan_says": bool(abs(Th / bound(0.03) - 24.20) <= 0.01),
         "reading_of_as_plan": "the failing line reads 24.20 over (4) within 0.01", "not_blind": True}
    return _write(out, d) if out else d


def _half_solve(out):
    import m5_70_radial as RD
    cfg = RD.cfg70("E0", 0.03, SQRT10 / 2.0, "U")
    X, g1, st = RD.solve_free(cfg, 8.0, 1500, Path(out) / "fail_half")
    return RD.energy70(X, g1, cfg, need_grad=False)


def control_C7(ends, out=None, try_n=1):
    """C-7: the tail (19): B rows at sqrt(10), eps = delta/10: T(471) - T(32) equal to (19) within 1e-2 relative, both
    delta, on each grid. Failing input: reading A2 in place of B (no tail)."""
    def read(rd):
        reads, ok = [], True
        for dl in (0.03, 0.01):
            for n in (1500, 3000):
                k471, k32 = (kid("E", dl, R, rd, 10, "Ksqrt10") for R in (471.0, 32.0))
                a, b = _T(ends, k471, n), _T(ends, k32, n)
                if a is None or b is None:
                    reads.append(dict(delta=dl, n=n, ok=False, reason="an end not CONVERGED or missing"))
                    ok = False
                    continue
                F = f19(SQRT10, dl, dl / 10.0, 32.0, 471.0)
                r = (a - b) / F - 1
                good = abs(r) <= 1e-2
                ok = ok and good
                reads.append(dict(delta=dl, n=n, diff=a - b, F19=F, rel=r, ok=bool(good)))
        return ok, reads
    ok, reads = read("B")
    fok, freads = read("A2")
    fails = (not fok) and all("rel" in r for r in freads)
    d = {"id": "C-7", "met": bool(ok), "try": try_n, "reads": reads, "bar": 1e-2,
         "reading": "met only if both grids meet the bar at both delta (stricter)",
         "fail_input": "reading A2 in place of B", "fail_reads": freads, "fail_input_fails": bool(fails),
         "fail_input_as_plan_says": bool(fails), "reading_of_as_plan": "derived: the A2 rows miss (19)"}
    return _write(out, d) if out else d


def control_C20(ends, out=None, try_n=1):
    """C-20: part (a)'s test applied to the B rows at sqrt(10), eps = delta/10, evaluated per delta that runs (as
    ruled): reads A DIFFERENCE BEYOND THE GRID ERROR, |X_B| > e_B + 1e-12 T_B(471); each delta's result guards the
    part (a) keys at that delta only. Failing input: D formed from one wall twice (X = 0)."""
    per = {}
    for dl in DELTAS:
        kb = [kid("E", dl, R, "B", 10, "Ksqrt10") for R in (100.0, 471.0)]
        kc = [kid("EC", dl, R) for R in (100.0, 471.0)]
        ee = [ends.get(f"{k}-n{n}") for k in kb + kc for n in (1500, 3000)]
        if any(e is not None and e.get("end") == "CUT" and "trimmed at launch" in str(e.get("reason")) for e in ee):
            per[f"{dl:g}"] = dict(met=None, trimmed=True)
            continue
        q = diff_X(ends, kb[0], kb[1], kc[0], kc[1])
        if q is None:
            per[f"{dl:g}"] = dict(met=False, reason="an end not CONVERGED, missing or non-finite")
            continue
        tol = q["e"] + 1e-12 * q["T471"]
        qf = diff_X(ends, kb[1], kb[1], kc[1], kc[1])         # one wall twice: X = 0
        tf = qf["e"] + 1e-12 * qf["T471"]
        per[f"{dl:g}"] = dict(met=bool(abs(q["X"]) > tol), X=q["X"], e=q["e"], tol=tol, ratio=abs(q["X"]) / tol,
                              fail_X=qf["X"], fail_reads_agrees=bool(abs(qf["X"]) <= tf))
    run = [v for v in per.values() if v["met"] is not None]
    fails = bool(run) and all(v.get("fail_reads_agrees") for v in run)
    d = {"id": "C-20", "met": bool(run and all(v["met"] for v in run)), "try": try_n, "per_delta": per,
         "note": "evaluated per delta that runs; each delta's result guards the part (a) keys at that delta only",
         "plan_time": dict(stand_in_ratio=1503), "fail_input": "D formed from one wall twice (X = 0)",
         "fail_input_note": "by construction, as the plan words it: it cannot fail to read AGREES; it shows only that "
                            "the word exists",
         "fail_input_fails": fails, "fail_input_as_plan_says": fails,
         "reading_of_as_plan": "derived: the failing input reads AGREES"}
    return _write(out, d) if out else d


def q_closed(delta, R, n):
    """the closed form's own excess on the grid and wall: T(closed form, K = 0) / T_b - 1."""
    import m5_70_radial as RD
    import m5_68_radial as RAD
    g1 = RAD.grid_1d(R, n, RD.RMIN, "a1")
    return RD.energy70(RD.closed_X(g1, delta), g1, RD.cfg70("EC", delta), need_grad=False) / bound(delta) - 1.0


# ============================================================================= selftest on synthetic records
def _synth(model):
    """synthetic end files for every key from a model T(key, n) (None: no end file), all CONVERGED with the eps rule
    met unless the model says otherwise."""
    ends = {}
    for k in all_keys():
        for n in (1500, 3000):
            v = model(k, n)
            if v is None:
                continue
            if isinstance(v, dict):
                ends[f"{k}-n{n}"] = v
                continue
            e = dict(id=f"{k}-n{n}", end="CONVERGED", T=v)
            if k.startswith("E-"):
                e["eps_rule"] = dict(nodes_under_eps=100, nodes_in_band=50, eps_resolved=True)
            ends[f"{k}-n{n}"] = e
    return ends


def _model(xa=0.0, fb=1.0, grid_err=1e-9, sc=None, ec_err=0.0, grid_tail=0.0):
    """T = T_b (1 + a K/delta (1 + s/100)) plus a wall term: b = b0 beyond the radius 20 in the model, so B carries
    fb times (19) from 20 and A2 xa times (19) on top of EC; a relative grid error grid_err on the 1500 grid, and
    grid_tail pi K delta^2 ln(R/20) added to the E rows on the 1500 grid (an error that does not cancel in X)."""
    def m(k, n):
        p = parse_key(k)
        d, R = p["delta"], p["R"]
        Tb = bound(d)
        base = Tb * (1.0 + 2e-6 + ec_err + 1e-9 * math.log(R))
        lnR = math.log(max(R, 20.0) / 20.0)
        if p["rows"] == "EC":
            T = base
        else:
            K = p["K"]
            ex = 0.87 * K / d * Tb
            if p["rows"] == "E0":
                T = base + ex
            else:
                eps = d / p["eps_div"]
                s = (sc or {}).get((p["reading"], d), -2.557 if p["reading"] == "A2" else 2.96)
                T = base + ex * (1 + s / 100.0)
                tail = math.pi * K * d ** 2 * eps ** 4 / (d ** 4 + eps ** 4) * lnR
                T += (fb if p["reading"] == "B" else xa) * tail
                if n == 1500:
                    T += grid_tail * math.pi * K * d ** 2 * lnR
        return T * (1 + (grid_err if n == 1500 else 0.0))
    return m


def _ctrls_all_met():
    c = {k: dict(met=True) for k in ("C-0", "C-1", "C-2", "C-3", "C-5", "C-6", "C-7", "C-17", "C-19")}
    for k in ("C-5x", "C-20"):
        c[k] = dict(met=True, per_delta={f"{d:g}": dict(met=True) for d in DELTAS})
    return c


def selftest():
    ok = True

    def chk(name, cond, val=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name}: {val}")
    C = _ctrls_all_met()
    # RESOLVED and the key words
    ends = _synth(_model())
    k = kid("E", 0.03, 8.0, "A2", 10, "K0.051")
    chk("key RESOLVED", key_status(ends, C, k)["word"] == "RESOLVED")
    e2 = _synth(_model(grid_err=2e-4))
    chk("key two grids 2e-4 apart: must not read RESOLVED", key_status(e2, C, k)["word"] == "NOT RESOLVED",
        key_status(e2, C, k)["reason"])
    e3 = dict(ends)
    e3[k + "-n3000"] = dict(e3[k + "-n3000"], end="CAPPED")
    chk("key with a CAPPED end: NOT RESOLVED with which", key_status(e3, C, k)["word"] == "NOT RESOLVED"
        and "3000 CAPPED" in key_status(e3, C, k)["reason"], key_status(e3, C, k)["reason"])
    e4 = dict(ends)
    e4[k + "-n1500"] = dict(e4[k + "-n1500"], eps_rule=dict(nodes_under_eps=39, nodes_in_band=50, eps_resolved=False))
    chk("key failing the eps rule", key_status(e4, C, k)["word"] == "ε NOT RESOLVED BY THE GRID")
    e5 = dict(ends)
    e5[k + "-n1500"] = dict(id=k + "-n1500", end="CUT", reason="trimmed at launch")
    chk("key trimmed: CUT", key_status(e5, C, k)["word"] == "CUT" and key_status(e5, C, k)["trimmed"])
    C2 = dict(C)
    C2["C-17"] = dict(met=False)
    chk("key with an unmet guard: NOT READ", key_status(ends, C2, k)["word"] == "NOT READ")
    k0 = kid("E0", 0.03, 8.0, ktag="K0.051")
    chk("an E0 key is not guarded by C-17", key_status(ends, C2, k0)["word"] == "RESOLVED")
    chk("guards of E0 at the wall 100: C-5x at that delta", guards_of_key(kid("E0", 0.03, 100.0, ktag="K0.051"))
        == ["C-3", "C-5x@0.03"])
    chk("guards of EC at the wall 8, delta 0.03: C-5 not C-5x", guards_of_key(kid("EC", 0.03, 8.0)) == ["C-3", "C-5"])
    # part (a)
    a = part_a(ends, C)
    chk("part (a): AGREES on a model with no A2 tail", all(x["word"] in ("AGREES", "NOT SENSITIVE ON THESE GRIDS") for x in a)
        and part_word(a)["word"] == "MET", part_word(a))
    ea = _synth(_model(xa=0.5))
    aa = part_a(ea, C)
    chk("part (a) with an A2 tail of half (19): must read A DIFFERENCE BEYOND THE GRID ERROR at delta/10",
        all(x["word"] == "A DIFFERENCE BEYOND THE GRID ERROR" for x in aa if x["eps_div"] == 10)
        and part_word(aa)["word"] == "NOT MET", part_word(aa)["counts"])
    en = _synth(_model(grid_tail=1e-6))
    an = part_a(en, C)
    chk("part (a) with a grid error 1e-6 pi K delta^2 ln R: NOT SENSITIVE at delta/30, AGREES at delta/10",
        all(x["word"] == ("NOT SENSITIVE ON THESE GRIDS" if x["eps_div"] == 30 else "AGREES") for x in an),
        part_word(an)["counts"])
    # part (b)
    b = part_b(ends, C)
    chk("part (b): MATCHES at delta/10 on the model", all(x["word"] == "MATCHES" for x in b if x["eps_div"] == 10),
        part_word(b)["counts"])
    eb = _synth(_model(fb=1.2))
    bb = part_b(eb, C)
    chk("part (b) with B's tail 1.2 times (19): must read DOES NOT MATCH",
        all(x["word"] in ("DOES NOT MATCH", "NOT READABLE ON THESE GRIDS") for x in bb)
        and any(x["word"] == "DOES NOT MATCH" for x in bb), part_word(bb)["counts"])
    bg = part_b(en, C)
    chk("part (b) with the same grid error: NOT READABLE at delta/30, MATCHES at delta/10",
        all(x["word"] == ("NOT READABLE ON THESE GRIDS" if x["eps_div"] == 30 else "MATCHES") for x in bg),
        part_word(bg)["counts"])
    # part (c)
    c = part_c(ends, C)
    chk("part (c): WITHIN ONE POINT on the model", all(x["word"] == "WITHIN ONE POINT" for x in c)
        and part_word(c)["word"] == "MET", part_word(c)["counts"])
    ec = _synth(_model(sc={("B", 0.01): 4.5}))
    cc = part_c(ec, C)
    pw = part_word(cc)
    chk("part (c) with B at +4.5 at delta 0.01: must read OUTSIDE ONE POINT and NOT MET",
        pw["word"] == "NOT MET" and pw["counts"].get("OUTSIDE ONE POINT") == 30, pw["counts"])
    chk("part (c) failing keys carry wall, coupling and K/delta", all("R" in f and "K_over_delta" in f
                                                                       for f in pw["failing_keys"]))
    # part words: the order
    kw = [dict(word="AGREES", keys=[]), dict(word="NOT READ", keys=[])]
    chk("part word PARTLY READ", part_word(kw)["word"] == "PARTLY READ")
    chk("part word NO KEY READ", part_word([dict(word="NOT READ", keys=[]), dict(word="CUT", keys=[])])["word"] == "NO KEY READ")
    chk("part word MET with CUT and a rule word", part_word([dict(word="AGREES", keys=[]), dict(word="CUT", keys=[]),
                                                             dict(word="NOT SENSITIVE ON THESE GRIDS", keys=[])])["word"] == "MET")
    chk("part word NOT MET before the rest", part_word([dict(word="OUTSIDE ONE POINT", keys=[]),
                                                        dict(word="NOT READ", keys=[])])["word"] == "NOT MET")
    # controls that read rows, on synthetic ends
    r5 = control_C5(ends)
    chk("C-5 on a model at 1 + 2e-6", r5["met"] and r5["fail_input_fails"], r5["reads"][0])
    e6 = _synth(_model(ec_err=3e-5))
    chk("C-5 at 1 + 3.2e-5: must not be met", not control_C5(e6)["met"])
    r5x = control_C5x(ends, lambda d, R, n: 5e-6)
    chk("C-5x on a model at 1 + 2e-6 (q = 5e-6), three deltas", r5x["met"] and r5x["fail_input_fails"]
        and all(v["met"] for v in r5x["per_delta"].values()))
    chk("C-5x with q = 5e-7: must not be met", not control_C5x(ends, lambda d, R, n: 5e-7)["met"])
    rec = {(dl, R, n): ends[f"{kid('E0', dl, R, ktag='Ksqrt10')}-n{n}"]["T"] * (1 + 5e-5)
           for dl in (0.03, 0.01) for R in M568_WALLS for n in (1500, 3000)}
    r6 = control_C6(ends, record=rec, half_solve=24.2 * bound(0.03))
    chk("C-6 on a record 5e-5 apart", r6["met"] and r6["fail_input_fails"] and r6["fail_input_as_plan_says"])
    rec2 = {k: v * (1 + 2e-4) for k, v in rec.items()}
    chk("C-6 on a record 2.5e-4 apart: must not be met", not control_C6(ends, record=rec2, half_solve=1.0)["met"])
    r7 = control_C7(ends)
    chk("C-7 on the model (tail = (19))", r7["met"] and r7["fail_input_fails"], [x["rel"] for x in r7["reads"]])
    chk("C-7 with B's tail 1.2 times: must not be met", not control_C7(eb)["met"])
    r20 = control_C20(ends)
    chk("C-20 on the model, per delta", r20["met"] and r20["fail_input_fails"],
        {k: v.get("ratio") for k, v in r20["per_delta"].items()})
    chk("C-20 with B's tail zero: must not be met", not control_C20(_synth(_model(fb=0.0)))["met"])
    # the trimmed delta 0.003 keys leave C-20 read on the rest
    et = dict(ends)
    for kk in list(et):
        if "-d0.003-" in kk:
            et[kk] = dict(id=kk, end="CUT", reason="trimmed at launch")
    r20t = control_C20(et)
    chk("C-20 with delta 0.003 trimmed reads the two delta", r20t["met"] and r20t["per_delta"]["0.003"]["met"] is None)
    wt = words(et, C)
    chk("words with delta 0.003 trimmed: (a) keys at 0.003 read CUT",
        all(x["word"] == "CUT" for x in wt["OW70R"]["a"]["keys"] if x["delta"] == 0.003))
    # ---- the code audit's cases (phase 2 fixes); each failed before its fix
    global CAP_OVERRIDE
    import time as _time
    q = lambda d, R, n: 5e-6  # noqa: E731

    def pa_words(e, c, part, d):
        return {x["word"] for x in {"a": part_a, "b": part_b, "c": part_c}[part](e, c) if x["delta"] == d}
    kT1 = kid("EC", 0.003, 8.0) + "-n3000"
    e = dict(ends)
    e[kT1] = dict(e[kT1], end="CAPPED")
    c = dict(C)
    c["C-5x"] = control_C5x(e, q)
    chk("T1: an EC end CAPPED at delta 0.003 voids only delta 0.003",
        c["C-5x"]["per_delta"]["0.003"]["met"] is False and c["C-5x"]["per_delta"]["0.03"]["met"]
        and pa_words(e, c, "a", 0.03) == {"AGREES"} and pa_words(e, c, "a", 0.003) == {"NOT READ"},
        (pa_words(e, c, "a", 0.03), pa_words(e, c, "a", 0.003)))
    e = dict(ends)
    e[kT1] = dict(e[kT1], T=e[kT1]["T"] * (1 + 1e-4))
    c = dict(C)
    c["C-5x"] = control_C5x(e, q)
    chk("T1b: an EC key off the band at delta 0.003 voids only delta 0.003",
        pa_words(e, c, "b", 0.01) == {"MATCHES"} and pa_words(e, c, "b", 0.003) == {"NOT READ"},
        (pa_words(e, c, "b", 0.01), pa_words(e, c, "b", 0.003)))
    kT2 = kid("EC", 0.03, 100.0) + "-n3000"
    e = dict(ends)
    e[kT2] = dict(e[kT2], T=e[kT2]["T"] * (1 + 1e-4))
    c = dict(C)
    c["C-5x"] = control_C5x(e, q)
    chk("T2: C-5x not met at delta 0.03: every (c) key at 0.03 reads NOT READ, 0.01 untouched",
        pa_words(e, c, "c", 0.03) == {"NOT READ"} and pa_words(e, c, "c", 0.01) == {"WITHIN ONE POINT"},
        (pa_words(e, c, "c", 0.03), pa_words(e, c, "c", 0.01)))
    c = dict(C)
    c["C-20"] = control_C20(_synth(_model(fb=0.0)))
    chk("C-20 per delta: unmet at every delta voids (a) at each, nothing else",
        pa_words(ends, c, "a", 0.03) == {"NOT READ"} and pa_words(ends, c, "b", 0.03) == {"MATCHES"})
    c["C-20"] = dict(met=False, per_delta={"0.03": dict(met=True), "0.01": dict(met=True), "0.003": dict(met=False)})
    chk("C-20 unmet at 0.003 only: (a) at 0.03 still read", pa_words(ends, c, "a", 0.03) == {"AGREES"}
        and pa_words(ends, c, "a", 0.003) == {"NOT READ"})
    e = dict(ends)
    for d in DELTAS:
        for ed in (10, 30):
            for kt in KTAGS:
                if (d, ed, kt) != (0.03, 10, "K0.051"):
                    kx = kid("E", d, 471.0, "A2", ed, kt) + "-n3000"
                    e[kx] = dict(id=kx, end="CUT", reason="power warning; state saved", resumable=True)
    CAP_OVERRIDE = _time.time() + 1e6
    pw3 = part_word(part_a(e, C))["word"]
    rc3 = resumable_before_cap(e)
    CAP_OVERRIDE = 0.0
    pw3b = part_word(part_a(e, C))["word"]
    rc3b = resumable_before_cap(e)
    CAP_OVERRIDE = None
    chk("T3b: 17 keys cut by a power warning before the cap must not give MET; listed for the refusal",
        pw3 == "PARTLY READ" and len(rc3) == 17, (pw3, len(rc3)))
    chk("T3b after the cap: those cuts are CUT at the cap", pw3b == "MET" and rc3b == [], (pw3b, rc3b))
    kn = kid("E", 0.03, 8.0, "A2", 10, "K0.051")
    for bad in ("nan", float("nan"), float("inf")):
        e = dict(ends)
        e[kn + "-n3000"] = dict(e[kn + "-n3000"], T=bad)
        try:
            ws = key_status(e, C, kn)
            good = ws["word"] == "NOT READ" and "non-finite" in ws["reason"]
        except Exception as ex:  # noqa: BLE001
            good, ws = False, repr(ex)
        chk(f"T8: a non-finite energy ({bad!r}) gives NOT READ, no exception", good)
    e = dict(ends)
    k8 = kid("E", 0.03, 8.0, "A2", 100, "K0.051")
    e[k8 + "-n1500"] = dict(e[k8 + "-n1500"], eps_rule=dict(nodes_under_eps=3, nodes_in_band=2, eps_resolved=False))
    tr9 = [x for x in print_eps_trend(e, C) if x["reading"] == "A2" and x["delta"] == 0.03 and x["ktag"] == "K0.051"][0]
    chk("T9: the eps trend gives no read on a key that fails the eps rule (its energy printed)",
        tr9["sizes"][100]["size"] is None and tr9["sizes"][100]["T"] is not None and tr9["p_30_100"] is None)
    # the prints
    w = words(ends, C, first=lambda rd, K, d, R: {1500: 0.0, 3000: 0.0})
    tr = [x for x in w["eps_trend"] if x["reading"] == "A2" and x["delta"] == 0.03 and x["ktag"] == "K0.051"][0]
    chk("eps trend print: sizes and p", tr["p_10_30"] is not None and tr["sizes"][100]["size"] is not None, tr["p_10_30"])
    ds = [x for x in w["delta_scaling"] if x["series"] == "EC" and x["R"] == 8.0][0]
    chk("delta scaling print: p_delta of EC near 3", abs(ds["p_delta"]["0.03_0.01"]["T"] - 3.0) < 1e-3, ds["p_delta"])
    chk("section IX print: one line per coupling and eps", len(w["ix"]) == 6 and all(len(x["by_delta"]) == 3 for x in w["ix"]))
    chk("energy table: 477 keys with a sentence", len(w["energy_table"]) == 477 and all(x["sentence"] for x in w["energy_table"]))
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


# ============================================================================= phase 3: the summary JSON and the plots
CTRL_ORDER = ("C-0", "C-1", "C-2", "C-3", "C-5", "C-5x", "C-6", "C-7", "C-17", "C-19", "C-20")
SOLVE_FIELDS = ("end", "T", "iterations", "descent_message", "u_min", "rho_0.1", "rho_0.5", "rho_0.9", "T_over_bound",
                "evals_plan_unit", "reason")


def summary(ends, ctrls, wd, record_wd=None):
    """the tracked summary: per solve, per key, the controls, OW70-R, the part words and the prints (keys and
    floats only; no profile arrays, no machine timing)."""
    sol = {}
    for uid in sorted(ends):
        e = ends[uid]
        d = {k: e.get(k) for k in SOLVE_FIELDS if e.get(k) is not None}
        if e.get("parts"):
            d["E4"], d["EK"], d["EP"] = e["parts"]["E4"], e["parts"]["EK"], e["parts"]["EP"]
        pol = e.get("polish") or {}
        if pol:
            d["newton_steps"] = pol.get("newton_steps")
            d["half_decrement_over_T"] = pol.get("half_decrement_over_T")
            d["hessian_positive_definite"] = pol.get("hessian_positive_definite")
        if e.get("eps_rule"):
            d["eps_rule"] = e["eps_rule"]
        if e.get("annulus"):
            d["annulus"] = e["annulus"]
        sol[uid] = d
    ctl = {}
    for c in CTRL_ORDER:
        r = dict(ctrls.get(c) or {})
        r.pop("traceback", None)
        ctl[c] = r
    rec = {}
    if record_wd is not None:
        rec = dict(record="C-6 not met (first try)",
                   record_part_words={p: record_wd["OW70R"][p]["part"] for p in "abc"},
                   tables_are="the supplementary read (after the guard of the kernel; C-6 met at its second try), "
                              "outside the plan's written rules; the record is the read with C-6 not met")
    return dict(**rec, task="M5.70 energy rows (part a of the stub; plan with amendment 1)",
                note="every number as the end files and the control results read; prints carry no word; a key's "
                     "word decides whether its numbers are read",
                bound_formula="T_b = (pi/3) delta^3 (kappa = H = 1)",
                solves=sol, keys={k["key"]: {a: k[a] for a in ("word", "reason", "T", "T1500", "diff", "eps_rule")}
                                  for k in wd["energy_table"]},
                controls=ctl, OW70R=wd["OW70R"], prints=dict(eps_two=wd["eps_two"], eps_trend=wd["eps_trend"],
                                                             delta_scaling=wd["delta_scaling"], ix=wd["ix"]))


INK, INK2 = "#191919", "#666666"
COL = {"A2": "#257de0", "B": "#f47230", "U": "#00b894"}
MRK = {"K0.0126": "o", "K0.051": "s", "Ksqrt10": "^"}
LST = {"K0.0126": ":", "K0.051": "--", "Ksqrt10": "-"}
KLAB = {"K0.0126": "0.0126", "K0.051": "0.051", "Ksqrt10": "√10"}


def _ax_style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def plots(ends, wd, outdir, rows_dir=None, record_note=None):
    """the figures of the findings, from the end files and the words."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows_dir = Path(rows_dir or KDIR / "rows")
    kw = {k["key"]: k["word"] for k in wd["energy_table"]}
    made = []

    def save(fig, name):
        fig.savefig(outdir / name, dpi=110, bbox_inches="tight")
        plt.close(fig)
        made.append(name)
    # (i) the field state: the seed and the end profiles at delta 0.03, wall 8, eps delta/10, 3000 radii
    d0 = 0.03
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for j, kt in enumerate(KTAGS):
        for rd, uid in (("A2", eid("E", d0, 8.0, 3000, "A2", 10, kt)), ("B", eid("E", d0, 8.0, 3000, "B", 10, kt)),
                        ("U", eid("E0", d0, 8.0, 3000, ktag=kt))):
            f = rows_dir / uid / "profile.npz"
            if not f.exists():
                continue
            import numpy as _np
            with _np.load(f, allow_pickle=False) as z:
                r, X = _np.array(z["r"]), _np.array(z["X"])
            b = np.sqrt(X[:, 1] ** 2 + X[:, 2] ** 2)
            lab = {"A2": "A2", "B": "B", "U": "unweighted (E0)"}[rd] + f" ({ends[uid]['end']}; key {kw[uid[:-6]]})"
            lw = {"U": 4.0, "B": 2.4, "A2": 1.1}[rd]
            zo = {"U": 1, "B": 2, "A2": 3}[rd]
            axs[0, j].plot(r[1:], b[1:] / (d0 / 2), color=COL[rd], lw=lw, label=lab, zorder=zo)
            axs[1, j].plot(r[1:], (X[1:, 0] - b[1:]) / d0, color=COL[rd], lw=lw, zorder=zo)
            axs[1, j].plot(r[1:], (X[1:, 0] + b[1:]) / d0, color=COL[rd], lw=lw, ls="--", zorder=zo)
            if rd == "U":
                import m5_68_terms as TM
                bs = TM.closed_form_b(r, d0)
                axs[0, j].plot(r[1:], bs[1:] / (d0 / 2), color=INK2, lw=1.0, ls=":", label="seed: the closed form of (4)")
        axs[0, j].set_title(f"K/√(κH) = {KLAB[kt]}", fontsize=10)
        axs[0, j].legend(fontsize=7, frameon=False, labelcolor=INK)
        axs[1, j].set_xlabel("ρ")
        for a in axs[:, j]:
            a.set_xscale("log")
            _ax_style(a)
    axs[0, 0].set_ylabel("half-gap b / b0")
    axs[1, 0].set_ylabel("weak pair λ(1) (solid), λ(2) (dashed), over δ")
    fig.suptitle("δ = 0.03, wall 8, ε = δ/10, 3000 radii: the seed and the end profiles (line widths differ so that "
                 "coinciding curves stay visible)", color=INK, fontsize=10)
    save(fig, "m5_70_profiles.png")
    # (ii) T over the bound against the wall, eps delta/10 and E0, per delta
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    for j, d in enumerate(DELTAS):
        a = axs[j]
        for rd in ("A2", "B", "U"):
            for kt in KTAGS:
                xs, ys, ok = [], [], []
                for R in WALLS_E:
                    key = kid("E", d, R, rd, 10, kt) if rd != "U" else kid("E0", d, R, ktag=kt)
                    e = ends.get(key + "-n3000")
                    if e and e.get("end") == "CONVERGED":
                        xs.append(R)
                        ys.append(e["T"] / bound(d))
                        ok.append(kw[key] == "RESOLVED")
                if not xs:
                    continue
                a.plot(xs, ys, color=COL[rd], ls=LST[kt], lw=1.2)
                xo = [x for x, o in zip(xs, ok) if o]
                yo = [y for y, o in zip(ys, ok) if o]
                xn = [x for x, o in zip(xs, ok) if not o]
                yn = [y for y, o in zip(ys, ok) if not o]
                a.plot(xo, yo, MRK[kt], color=COL[rd], ms=5,
                       label=f"{'E0' if rd == 'U' else rd}, K = {KLAB[kt]}" if j == 0 else None)
                a.plot(xn, yn, MRK[kt], mfc="none", mec=COL[rd], ms=7 if rd == "U" else 5)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_title(f"δ = {d:g}", fontsize=10)
        a.set_xlabel("wall R")
        _ax_style(a)
    axs[0].set_ylabel("T / T_b")
    axs[0].legend(fontsize=6.5, frameon=False, ncol=1, labelcolor=INK)
    fig.suptitle("T over the bound against the wall (3000 radii, ε = δ/10; filled: key RESOLVED; open: not RESOLVED or "
                 "NOT READ; a solve not CONVERGED is not drawn)", color=INK, fontsize=9)
    save(fig, "m5_70_T_over_bound.png")
    # (iii) part (a): the coefficient X / (pi K delta^2 ln 4.71) with e, A2, and B's same quantity beside
    ka = wd["OW70R"]["a"]["keys"]
    fig, a = plt.subplots(figsize=(12, 4.6))
    labs = []
    for i, k in enumerate(ka):
        labs.append(f"{KLAB[k['ktag']]}\nδ/{int(k['eps_div'])}\n{k['delta']:g}")
        u = math.pi * k["K"] * k["delta"] ** 2 * LN471
        if "X" in k:
            a.errorbar(i - 0.12, abs(k["X"]) / u, yerr=None, fmt="o", color=COL["A2"],
                       label="A2: |X| (part (a))" if i == 0 else None)
            a.plot(i - 0.12, k["e"] / u, "_", color=INK, ms=12, mew=2, label="A2: e, the grid error" if i == 0 else None)
            bt = k.get("B_row_same_test")
            if bt:
                a.plot(i + 0.12, abs(bt["X"]) / u, "s", color=COL["B"], label="B: |X| (beside, the same test)" if i == 0 else None)
        else:
            a.text(i, 3e-9, "NOT READ", rotation=90, fontsize=7, color=INK2, ha="center", va="bottom")
    a.set_yscale("log")
    a.set_xticks(range(len(ka)))
    a.set_xticklabels(labs, fontsize=6.5)
    a.set_ylabel("|X| / (π K δ² ln 4.71)")
    a.set_title("part (a): the A2 exterior difference against the zero-coupling exterior, with B beside (3000 radii)")
    a.legend(fontsize=7, frameon=False, labelcolor=INK)
    _ax_style(a)
    save(fig, "m5_70_part_a.png")
    # (iv) part (b): X_B / F19 with the 5 percent window and e_B / F19
    kb = wd["OW70R"]["b"]["keys"]
    fig, a = plt.subplots(figsize=(12, 4.4))
    a.axhspan(0.95, 1.05, color="#eeeeee", label="the 5 percent window")
    a.axhline(1.0, color=INK2, lw=0.8)
    for i, k in enumerate(kb):
        if "X" in k:
            a.errorbar(i, k["X_over_F19"], yerr=k["e_over_F19"], fmt="o", color=COL["B"], ms=5, capsize=3,
                       label="X_B / F_19, bar: e_B / F_19" if i == 0 else None)
            a.text(i, 0.62, "READABLE" if k["word"] != "NOT READABLE ON THESE GRIDS" else "NOT\nREADABLE",
                   fontsize=6, color=INK2, ha="center")
    a.set_xticks(range(len(kb)))
    a.set_xticklabels([f"{KLAB[k['ktag']]}\nδ/{int(k['eps_div'])}\n{k['delta']:g}" for k in kb], fontsize=6.5)
    a.set_ylim(0.55, 1.45)
    a.set_ylabel("X_B / F_19")
    a.set_title("part (b): B's exterior difference against (23) (3000 radii)")
    a.legend(fontsize=7, frameon=False, labelcolor=INK, loc="upper right")
    _ax_style(a)
    save(fig, "m5_70_part_b.png")
    # (v) part (c): s_R against the registered numbers, keys read
    kc = wd["OW70R"]["c"]["keys"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for j, d in enumerate((0.03, 0.01)):
        a = axs[j]
        for rd in ("A2", "B"):
            sreg = S_REG[(rd, d)]
            a.axhspan(sreg - 1, sreg + 1, color="#f2f2f2")
            a.axhline(sreg, color=COL[rd], lw=0.8, ls=":")
            fo = [(k["R"], k["first_order_s"][3000] if isinstance(k.get("first_order_s"), dict) and 3000 in k["first_order_s"]
                   else (k.get("first_order_s") or {}).get("3000")) for k in kc
                  if k["reading"] == rd and k["delta"] == d and k["ktag"] == "K0.0126"]
            fo = [x for x in fo if x[1] is not None]
            if fo:
                a.plot([x[0] for x in fo], [x[1] for x in fo], color=COL[rd], lw=1.0, ls="--",
                       label=f"{rd}: first order on the closed form, per wall" if j == 0 else None)
            for kt in KTAGS:
                pts = [(k["R"], k["s"]) for k in kc if k["reading"] == rd and k["delta"] == d and k["ktag"] == kt and "s" in k]
                if pts:
                    a.plot([x[0] for x in pts], [x[1] for x in pts], MRK[kt], color=COL[rd], ms=6,
                           label=f"{rd}, K = {KLAB[kt]} (keys read)" if j == 0 else None)
        nread = sum(1 for k in kc if k["delta"] == d and "s" not in k)
        a.set_title(f"δ = {d:g}: shaded, the registered number ± 1 point; {nread} of 60 keys NOT READ", fontsize=8)
        a.set_xscale("log")
        a.set_xlabel("wall R")
        _ax_style(a)
    axs[0].set_ylabel("s_R (percent of the unweighted excess)")
    hs, ls_ = axs[0].get_legend_handles_labels()
    fig.legend(hs, ls_, fontsize=7, frameon=False, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    if record_note:
        fig.suptitle(record_note, color=INK, fontsize=9)
    save(fig, "m5_70_part_c.png")
    # (vi) the eps trend at the wall 8: |T_eps - T_0| where the print reads (both keys RESOLVED)
    fig, a = plt.subplots(figsize=(7.5, 4.6))
    nread = 0
    for x in wd["eps_trend"]:
        sz = x["sizes"]
        pts = [(float(e), abs(sz[str(e)]["size"])) for e in (10, 30, 100) if sz[str(e)]["size"] is not None]
        if len(pts) >= 2:
            nread += 1
            a.plot([1.0 / p[0] for p in pts], [p[1] / bound(x["delta"]) for p in pts], MRK[x["ktag"]] + "-",
                   color=COL[x["reading"]], ms=6, lw=1.0, label=f"{x['reading']}, K = {KLAB[x['ktag']]}, δ = {x['delta']:g}")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("ε / δ")
    a.set_ylabel("|T_ε - T_0| / T_b")
    a.set_title(f"the trend toward ε = 0 at the wall 8 (3000 radii): {nread} of 18 lines read; the others NOT READ", fontsize=9)
    a.legend(fontsize=7, frameon=False, labelcolor=INK, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _ax_style(a)
    save(fig, "m5_70_eps_trend.png")
    # (vii) the delta scaling: T against delta at the walls 8 and 471, keys read RESOLVED
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for j, R in enumerate((8.0, 471.0)):
        a = axs[j]
        dd = np.array(DELTAS)
        a.plot(dd, [bound(x) for x in dd], color=INK2, lw=1.0, ls=":", label="the bound T_b" if j == 0 else None)
        ser = [("EC", lambda d: kid("EC", d, R), "U", "o", "EC (zero coupling)")]
        for rd in ("A2", "B"):
            for kt in KTAGS:
                ser.append((rd + kt, (lambda d, rd=rd, kt=kt: kid("E", d, R, rd, 10, kt)), rd, MRK[kt],
                            f"{rd} δ/10, K = {KLAB[kt]}"))
        for _, f, c, m, lab in ser:
            pts = [(d, ends[f(d) + "-n3000"]["T"]) for d in DELTAS if kw.get(f(d)) == "RESOLVED"]
            if pts:
                a.plot([x[0] for x in pts], [x[1] for x in pts], m + "-", color=COL[c] if c != "U" else INK, ms=5, lw=1.0,
                       mfc="white" if c == "U" else COL[c], label=lab if j == 0 else None)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks(list(DELTAS))
        a.set_xticklabels([f"{x:g}" for x in DELTAS])
        a.minorticks_off()
        a.set_xlabel("δ")
        a.set_title(f"wall R = {R:g}: keys reading RESOLVED (3000 radii)", fontsize=9)
        _ax_style(a)
    axs[0].set_ylabel("T per unit length")
    axs[0].legend(fontsize=6.5, frameon=False, labelcolor=INK)
    save(fig, "m5_70_delta_scaling.png")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control")
    ap.add_argument("--out")
    ap.add_argument("--try", dest="try_n", type=int, default=1)
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--summary", help="phase 3: the tracked summary JSON (reads the words file given by --from)")
    ap.add_argument("--plots", help="phase 3: the plots folder (reads the words file given by --from)")
    ap.add_argument("--from", dest="words_file")
    ap.add_argument("--record-from", dest="record_file", help="the words of the record, when the tables are another read")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.control or a.words:
        rc = resumable_before_cap(load_ends())
        if rc:
            print("REFUSED: solves cut by a signal or a power warning before the wall cap (resume them first):\n"
                  + "\n".join(rc))
            sys.exit(3)
    if a.control:
        ends = load_ends()
        fn = {"C-5": lambda: control_C5(ends, a.out, a.try_n), "C-5x": lambda: control_C5x(ends, q_closed, a.out, a.try_n),
              "C-6": lambda: control_C6(ends, a.out, a.try_n), "C-7": lambda: control_C7(ends, a.out, a.try_n),
              "C-20": lambda: control_C20(ends, a.out, a.try_n)}[a.control]
        import m5_68_lattice as LT
        print(json.dumps(LT.jsonable(fn()), indent=1))
    elif a.words:
        import m5_68_lattice as LT
        LT.write_json(a.out, words(load_ends(), load_ctrls(), first_order_fn()))
    elif a.summary or a.plots:
        rc = resumable_before_cap(load_ends())
        if rc:
            sys.exit("REFUSED: resumable cuts before the cap")
        wd = json.loads(Path(a.words_file).read_text())
        import m5_68_lattice as LT
        if a.summary:
            tmp = Path(a.summary).with_suffix(".tmp")
            rwd = json.loads(Path(a.record_file).read_text()) if a.record_file else None
            tmp.write_text(json.dumps(LT.jsonable(summary(load_ends(), load_ctrls(), wd, rwd)), separators=(",", ":")) + "\n")
            os.replace(tmp, a.summary)
        if a.plots:
            note = ("the supplementary read (after the guard); the record (C-6 not met) reads the wall 100 only at "
                    "δ = 0.03 and 0.01") if a.record_file else None
            print(plots(load_ends(), wd, a.plots, record_note=note))
    elif a.selftest:
        sys.exit(0 if selftest() else 1)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
