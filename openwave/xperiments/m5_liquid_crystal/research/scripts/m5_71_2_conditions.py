"""M5.71.2, Part B, the conditions of the field's law (m5_71_2_task_details.md, TASK PLANNING section 4, with sections 5,
6 and 10): the reduced energy of the field, the one-variable instrument and the law rule (C-9), the toys that drop one
condition each, the symbolic derivations of B2, B3, B5, the toy of B5 (C-28), the statuses on the classes C and R.

EQUATIONS FIRST
---------------
(F6) E_J(d) = V(d) + J^2 / (4 I(d)), the minimum at fixed J; the law: the split's leading exponent 1/2 in J AND the
     rate W = J / 2I tending to a nonzero constant W_c = sqrt(V_dd / 2) as J -> 0 (with I = d^2: d = sqrt(J / 2 W_c)).
     The instrument: least (V + I W^2) / J at fixed J = 2 I W over (ln d, ln W) by SLSQP from 6 starts.
     T-half  V = k d^2 / 2, I = I0 d^2: d = (J^2 / 2 k I0)^(1/4), W = sqrt(k / 2 I0): the law.
     T-third V = kap d^4, I = I0 d^2: d^6 = J^2 / 8 kap I0, W ~ J^(1/3): not the law (B3 dropped).
     T-zero  V = k d^2 / 2, I = I0: the least energy at zero split ("zero at every charge"), W = J / 2 I0 (B2, q = 0).
     B2, q   V = k d^2 / 2, I = I0 d^q: d^(q + 2) = q J^2 / 4 k I0, exponents 2/(q + 2) and (2 - q)/(q + 2) (q = 1, 3).
     cubic   V = k d^3, I = I0 d: d = (J^2 / 12 k I0)^(1/4), W ~ J^(1/2): exponent 1/2 and not the law.
B4   at a fixed rate V - I W^2 = (k/2 - I0 W^2) d^2 is flat at W = W_c, J = 2 I0 W_c d^2 one to one (stated).
B5   E(d, phi) = k d^2 / 2 + J^2 / (4 I0 (d^2 + tau phi^2)) + g_t phi^2 / 2: at the clock point (d^4 = J^2 / 2 k I0,
     phi = 0) E_dd = 4k, E_dphi = 0, E_phiphi = g_t - k tau (C-28).

EQUATION-TO-CODE MAP
--------------------
    the instrument (C-9)                      select_1v, ladder
    the law rule (C-9 with C-12)              law_rule
    the toys                                  TOYS (T-half, T-third, T-zero, B2 q = 1, q = 3, cubic)
    the derivations                           derive_B2, derive_B3, derive_B5, together_give_law, B4_statement
    the toy of B5 (C-28)                      b5_hessian
    the statuses on C and R                   statuses
    the part                                  part_B

MODES
-----
    python3 -I m5_71_2_conditions.py --selftest
    (the part runs only from the driver m5_71_2_run.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import m5_71_2_orbit as ORB  # noqa: E402

import argparse  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

CodeFault = ORB.CodeFault

PLAN_B = dict(k=0.75, I0=0.8, kap=0.4, seed=71292, n_starts=6, Js=tuple(float(10.0 ** (-10 + i / 10)) for i in range(11)),
              lnd_bounds=(-25.0, 5.0), lnW_bounds=(-40.0, 40.0), split_bar=1e-6, rate_bar=1e-6, zero_rate_bar=1e-12,
              exp_bar=ORB.EXP_BAR, rate_floor=1e-6,
              b5=dict(k=0.75, I0=0.8, tau=1.0, J=1e-6, g_min=1.5, g_saddle=0.0))

d_, J_, W_ = sp.symbols("delta J Omega", positive=True)


def toy(name, P=PLAN_B):
    """the toys as (V, I) in sympy, with their closed forms where the plan gives them"""
    k, I0, kap = sp.nsimplify(P["k"]), sp.nsimplify(P["I0"]), sp.nsimplify(P["kap"])
    if name == "T-half":
        return dict(V=k * d_**2 / 2, I=I0 * d_**2, split=(J_**2 / (2 * k * I0)) ** sp.Rational(1, 4),
                    rate=sp.sqrt(k / (2 * I0)))
    if name == "T-third":
        return dict(V=kap * d_**4, I=I0 * d_**2, split=(J_**2 / (8 * kap * I0)) ** sp.Rational(1, 6))
    if name == "T-zero":
        return dict(V=k * d_**2 / 2, I=I0 + 0 * d_, rate=J_ / (2 * I0))
    if name == "B2-q1":
        return dict(V=k * d_**2 / 2, I=I0 * d_)
    if name == "B2-q3":
        return dict(V=k * d_**2 / 2, I=I0 * d_**3)
    if name == "cubic":
        return dict(V=k * d_**3, I=I0 * d_, split=(J_**2 / (12 * k * I0)) ** sp.Rational(1, 4))
    raise CodeFault(f"toy: unknown {name}")


# ============================================================================ the instrument (C-9)
def select_1v(V, I, J, rng, P=PLAN_B):
    """least (V + I W^2) / J at fixed J = 2 I W, over (ln d, ln W) by SLSQP from n_starts starts, bounded; returns
    the best start's d, W, its ln d, and the energy at the lower bound of ln d and one unit above it"""
    fV, fI = sp.lambdify(d_, V, "numpy"), sp.lambdify(d_, I, "numpy")
    lo, hi = P["lnd_bounds"]
    best = None
    for _ in range(P["n_starts"]):
        z0 = [rng.uniform(-12, 0), rng.uniform(-12, 4)]
        fun = lambda z: (fV(math.exp(z[0])) + fI(math.exp(z[0])) * math.exp(2 * z[1])) / J  # noqa: E731
        con = dict(type="eq", fun=lambda z: math.log(2 * fI(math.exp(z[0]))) + z[1] - math.log(J))
        res = minimize(fun, z0, method="SLSQP", constraints=[con], bounds=[P["lnd_bounds"], P["lnW_bounds"]],
                       options=dict(ftol=1e-15, maxiter=2000))
        if not res.success:
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        raise CodeFault("select_1v: no start converged")
    d, W = math.exp(best.x[0]), math.exp(best.x[1])

    def E_at(lnd):
        dd = math.exp(lnd)
        return (fV(dd) + J * J / (4 * fI(dd))) / J

    return dict(d=d, W=W, lnd=float(best.x[0]), at_lower_bound=bool(best.x[0] <= lo + 1e-6),
                falling_toward_bound=bool(E_at(lo) < E_at(lo + 1.0)), E=float(best.fun))


def ladder(name, P=PLAN_B, rng=None):
    t = toy(name, P)
    rng = np.random.default_rng(P["seed"]) if rng is None else rng
    rows = [select_1v(t["V"], t["I"], J, rng, P) for J in P["Js"]]
    return t, rows


def law_rule(Js, rows, closed=None, P=PLAN_B):
    """the law rule: 'zero at every charge' when every minimizer sits on the lower bound of ln d with the energy
    falling toward it, or every row carries zero_split (Part R's toys, whose variables have no such bound) (no
    exponent); otherwise the split's and the rate's exponents by C-12's second path (the slope
    over the lowest decade) and, where a closed form is given, its deciding path; 'the law' only for 1/2 and 0 with
    the rate tending to a nonzero constant"""
    if all(r.get("zero_split") or (r.get("at_lower_bound") and r.get("falling_toward_bound")) for r in rows):
        return dict(reads="zero at every charge", exponent=None, law=False)
    ds = [r["d"] for r in rows]
    Ws = [r["W"] for r in rows]
    s_d, s_W = ORB.slope_float(Js, ds), ORB.slope_float(Js, Ws)
    out = dict(split_slope=s_d, rate_slope=s_W)
    half = s_d is not None and abs(s_d - 0.5) <= P["exp_bar"]
    flat = s_W is not None and abs(s_W) <= P["exp_bar"]
    nonzero = min(Ws) > P["rate_floor"]
    sym_half = sym_flat = True
    if closed is not None and closed.get("split") is not None:
        le = ORB.leading_exponent(closed["split"], J_)
        out["split_power"] = str(le["power"])
        sym_half = bool(le["power"] == sp.Rational(1, 2) and not le["has_log"])
    if closed is not None and closed.get("rate") is not None:
        le = ORB.leading_exponent(closed["rate"], J_)
        out["rate_power"] = str(le["power"])
        sym_flat = bool(le["power"] == 0 and not le["has_log"])
    law = bool(half and flat and nonzero and sym_half and sym_flat)
    out.update(law=law, reads="the law" if law else "not the law", exponent=s_d)
    return out


# ============================================================================ the derivations
def _stationary_exponents(V, I):
    """the stationarity of E_J = V + J^2 / 4I in d, solved for d as a power of J, and W = J / 2I"""
    E = V + J_**2 / (4 * I)
    sol = sp.solve(sp.Eq(sp.diff(E, d_), 0), d_)
    sol = [s for s in sol if s.is_positive is not False]
    if not sol:
        return dict(minimum=False, reason="no stationary point at a positive split")
    s = sp.simplify(sol[0])
    le = ORB.leading_exponent(s, J_)
    W = sp.simplify((J_ / (2 * I)).subs(d_, s))
    lw = ORB.leading_exponent(W, J_)
    second = sp.simplify(sp.diff(E, d_, 2).subs(d_, s))
    return dict(minimum=bool(second.is_positive), split=str(s), split_power=le["power"], rate=str(W),
                rate_power=lw["power"], split_expr=s, rate_expr=W)


def derive_B2(P=PLAN_B):
    """I = I0 d^q with V = k d^2 / 2 kept: the exponents for q = 1, 3, the general power counting, and q = 0"""
    k, I0 = sp.nsimplify(P["k"]), sp.nsimplify(P["I0"])
    q = sp.symbols("q", positive=True)
    E = k * d_**2 / 2 + J_**2 / (4 * I0 * d_**q)
    gen = sp.simplify(sp.diff(E, d_) * d_ ** (q + 1))  # k d^(q+2) - q J^2 / 4 I0
    gen_ok = sp.simplify(gen - (k * d_ ** (q + 2) - q * J_**2 / (4 * I0))) == 0
    rows = {}
    for qq in (1, 3):
        rows[f"q={qq}"] = _stationary_exponents(k * d_**2 / 2, I0 * d_**qq)
    E0 = k * d_**2 / 2 + J_**2 / (4 * I0)
    q0 = dict(dE_dd=str(sp.diff(E0, d_)), positive_for_positive_d=bool(sp.diff(E0, d_).is_positive),
              reads="the least energy sits at zero split: no law")
    lost = all((r["split_power"] != sp.Rational(1, 2)) or (r["rate_power"] != 0) for r in rows.values())
    return dict(step="the stationarity of E_J in the split: k d^(q+2) = q J^2 / 4 I0", general_ok=bool(gen_ok),
                rows={kk: {a: str(b) for a, b in v.items() if not a.endswith("_expr")} for kk, v in rows.items()},
                q0=q0, law_lost=bool(lost and q0["positive_for_positive_d"] and gen_ok),
                q2={a: str(b) for a, b in _stationary_exponents(k * d_**2 / 2, I0 * d_**2).items()
                    if not a.endswith("_expr")})


def derive_B3(P=PLAN_B):
    kap, I0 = sp.nsimplify(P["kap"]), sp.nsimplify(P["I0"])
    r = _stationary_exponents(kap * d_**4, I0 * d_**2)
    # the review's form with I0 = 1: d^6 = J^2 / 8 kap, W = (kap J)^(1/3)
    k_ = sp.symbols("kappa", positive=True)
    r1 = _stationary_exponents(k_ * d_**4, d_**2)
    review_ok = (sp.simplify(r1["split_expr"] ** 6 - J_**2 / (8 * k_)) == 0
                 and sp.simplify(r1["rate_expr"] - (k_ * J_) ** sp.Rational(1, 3)) == 0)
    return dict(step="the stationarity of E_J in the split with V = kap d^4", split_power=str(r["split_power"]),
                rate_power=str(r["rate_power"]), review_form_ok=bool(review_ok),
                law_lost=bool(r["split_power"] != sp.Rational(1, 2) or r["rate_power"] != 0))


def derive_B5(P=PLAN_B):
    k, I0, tau, g, J, ph = sp.symbols("k I_0 tau g_t J phi", positive=True)
    E = k * d_**2 / 2 + J**2 / (4 * I0 * (d_**2 + tau * ph**2)) + g * ph**2 / 2
    dc = (J**2 / (2 * k * I0)) ** sp.Rational(1, 4)
    at = lambda e: sp.simplify(e.subs(ph, 0).subs(d_, dc))  # noqa: E731
    out = dict(E_d=str(at(sp.diff(E, d_))), E_phi=str(sp.simplify(sp.diff(E, ph).subs(ph, 0))),
               E_dd=str(at(sp.diff(E, d_, 2))), E_dphi=str(at(sp.diff(E, d_, ph))),
               E_phiphi=str(at(sp.diff(E, ph, 2))))
    out["tilt_curvature_ok"] = sp.simplify(sp.sympify(out["E_phiphi"], locals=dict(g_t=g, k=k, tau=tau)) - (g - k * tau)) == 0
    out["step"] = "the curvature along the tilt at the clock point, g_t - k tau"
    out["law_lost"] = bool(out["tilt_curvature_ok"])  # at g_t = 0 (tilts not gapped) the clock point is a saddle
    return out


def b5_hessian(k, I0, tau, g, J, drop_tau=False):
    """C-28: the Hessian of the B5 toy at the clock point in (d, phi), numerically by sympy at the numbers"""
    ph = sp.symbols("phi", real=True)
    t = 0 if drop_tau else sp.nsimplify(tau)
    E = sp.nsimplify(k) * d_**2 / 2 + sp.nsimplify(J) ** 2 / (4 * sp.nsimplify(I0) * (d_**2 + t * ph**2)) + \
        sp.nsimplify(g) * ph**2 / 2
    dc = (sp.nsimplify(J) ** 2 / (2 * sp.nsimplify(k) * sp.nsimplify(I0))) ** sp.Rational(1, 4)
    H = sp.hessian(E, (d_, ph)).subs({ph: 0}).subs(d_, dc)
    Hn = np.array(H.evalf(30).tolist(), dtype=float)
    ev = np.linalg.eigvalsh(Hn)
    return dict(H=Hn.tolist(), eig=ev.tolist(), smallest=float(ev.min()),
                reads=("minimum" if ev.min() > 0 else "saddle" if ev.min() < 0 and ev.max() > 0 else "flat"))


def together_give_law(P=PLAN_B):
    """B1 to B5 together: with I = d^2 and V = V_dd d^2 / 2, (F6) at leading order (sympy)"""
    Vdd = sp.symbols("V_dd", positive=True)
    r = _stationary_exponents(Vdd * d_**2 / 2, d_**2)
    Wc = sp.sqrt(Vdd / 2)
    ok = (sp.simplify(r["split_expr"] - sp.sqrt(J_ / (2 * Wc))) == 0
          and sp.simplify(r["rate_expr"] - Wc) == 0)
    return dict(ok=bool(ok), split=r["split"], rate=r["rate"])  # strings only


def B4_statement(P=PLAN_B):
    k, I0, W = sp.symbols("k I_0 Omega", positive=True)
    flat = sp.simplify((k / 2 - I0 * W**2).subs(W, sp.sqrt(k / (2 * I0))))
    return dict(word="STATED, NOT SCORED", flat_at_Wc=bool(flat == 0),
                reason=("at fixed rate, V - I W^2 = (k/2 - I0 W^2) d^2 is flat in the split at W = W_c, and on that flat "
                        "set J = 2 I0 W_c d^2 maps the charge to the split one to one with the exponent 1/2 at a constant "
                        "rate: whether dropping B4 loses the law depends on how that degenerate set is read"))


# ============================================================================ the statuses on C and R
EXPECTED_STATUSES = dict(
    B1_C="in part: a collective angle where the orbital phases cohere, c_h > 0 ((A2b)), none at c_h = 0",
    B2_C="lacks: at least energy the charge is the entities' own at every coherence",
    B3_C="lacks: E_red of (F7) has a cusp |Delta| at zero charge and a curvature 1 / w J at fixed charge, no fixed V_dd",
    B4_C="meets", B5_C="lacks at least energy: (A2b)'s axis holds no long-axis order",
    B1_R="in part: a collective angle where c_theta > 0, none at c_theta = 0",
    B2_R="lacks: J_par = I_c W at every split ((Rb))", B3_R="lacks: no term depends on the phases", B4_R="meets",
    B5_R="R-pin meets it by a constraint, an assumption; R-free only where I_c is the largest moment")


def statuses(claim=None, partR=None):
    """B1 to B5 on C and R, each read from the parts' results (the plan's expected strings printed beside)"""
    st = {}

    def put(key, status, cites, evidence):
        st[key] = dict(status=status, cites=cites, evidence=evidence, expected=EXPECTED_STATUSES[key])

    if claim is not None:
        att = claim.get("A2_attained", [])
        pos = [a for a in att if a["c_h"] > 0]
        zero = [a for a in att if a["c_h"] == 0]
        rigid = bool(pos and all(a["closed"]["turning"] <= 1e-10 for a in pos))
        none0 = bool(zero and all(a["closed"]["Delta_X"] <= 1e-12 for a in zero))
        put("B1_C", "in part" if (rigid and none0) else "not read", "(A2b)",
            dict(X_bar_turns_rigidly_where_c_h_positive=rigid, no_gap_to_turn_at_c_h_zero=none0))
        own = bool(att and all(a["closed"]["E_minus_wJ_rel"] <= 1e-12 for a in att))
        gaps = sorted(a["closed"]["Delta_X"] for a in att)
        varies = bool(gaps and gaps[-1] - gaps[0] > 1e-6)
        put("B2_C", "lacks" if (own and varies) else "not read", "(A2a), (A2b)",
            dict(energy_equals_w_J_at_every_coherence=own, split_varies_with_coherence=varies,
                 reading="the charge is E / w whatever the split: no inertia quadratic in the split"))
        held_eta = [x["eta"] for h in claim.get("A2_held", []) if h["eigvec"] for x in h["starts"]
                    if x.get("reads") == "met"]
        flat = bool(held_eta and max(abs(e) for e in held_eta) <= 1e-12)
        put("B3_C", "lacks" if flat else "not read", "(A1), (A2a)",
            dict(held_met_starts=len(held_eta), least_energy_per_charge_is_w_at_every_charge=flat,
                 reading="E - l_L = w J at least energy: linear in the charge, no term V_dd d^2 / 2"))
        put("B4_C", "meets", "C5", dict(reading="the selection is least energy at fixed J_par (the class's C5)"))
        smallest = []
        for x in claim.get("A2_free", {}).get("starts", []):
            if x.get("reads") == "met" and "member" in x:
                X0 = np.asarray(x["member"]["X0"], float)
                inplane = np.linalg.eigvalsh(X0[:2, :2])
                smallest.append(bool(X0[2, 2] <= inplane.min() + 1e-12 * max(abs(inplane).max(), 1e-300)))
        put("B5_C", "lacks at least energy" if (smallest and all(smallest)) else "not read", "(A2b)",
            dict(met_free_starts=len(smallest), e_L_carries_the_smallest_eigenvalue_of_X_bar=bool(smallest and all(smallest))))
    if partR is not None:
        vs = partR.get("variants", [])
        pins = [s_ for v in vs if v["kind"] == "pin" for s_ in v["starts"] if s_.get("met")]
        rig = [s_["turning_dev"] <= 1e-6 for s_ in pins if (s_.get("c_theta") or 0) > 0]
        put("B1_R", "in part" if (rig and all(rig)) else "not read", "(Ra)",
            dict(met_pin_starts_with_c_theta_positive_turning_rigidly=bool(rig and all(rig)), n=len(rig)))
        ratios = [s_.get("J_kin_over_J_par") for s_ in pins if s_.get("J_kin_over_J_par") is not None]
        own = [s_.get("charge_vs_inertia_rate", 1.0) <= 1e-6 for s_ in pins]
        varies = bool(len(ratios) > 1 and max(ratios) - min(ratios) > 1e-6)
        put("B2_R", "lacks" if (own and all(own) and varies) else "not read", "(Rb)",
            dict(J_par_equals_I_c_W=bool(own and all(own)), J_kin_over_J_par_varies_with_the_split=varies,
                 J_kin_over_J_par=ratios))
        spread = [v["reader"].get("reads") == "not fixed by the selection" for v in vs]
        put("B3_R", "lacks" if (spread and all(spread)) else "not read", "(Ra)",
            dict(splits_of_the_met_starts_spread_at_the_least_energy=spread))
        put("B4_R", "meets", "K6", dict(reading="the selection is least energy at fixed J_par (K6)"))
        free_axes = {str(v["inertia"]): sorted({s_["axis"] for s_ in v["starts"] if s_.get("met")}, key=str)
                     for v in vs if v["kind"] == "free"}
        put("B5_R", "R-pin meets it by a constraint (an assumption); R-free where the axis along e_L is c", "K2, (Ra)",
            dict(free_met_axes_along_e_L=free_axes, note="axis 2 is c, the long axis; 0 is a"))
    return st


# ============================================================================ the part
def part_B(P=PLAN_B, claim=None, partR=None, log=print):
    out = {}
    log("Part B: the derivations")
    out["B2_derivation"] = derive_B2(P)
    out["B3_derivation"] = derive_B3(P)
    out["B5_derivation"] = derive_B5(P)
    out["B4"] = B4_statement(P)
    out["together"] = together_give_law(P)
    log("Part B: the toys, 11 charges each")
    rng = np.random.default_rng(P["seed"])
    toys = {}
    for name in ("T-half", "B2-q1", "B2-q3", "T-zero", "T-third", "cubic"):
        t, rows = ladder(name, P, rng)
        rule = law_rule(P["Js"], rows, closed=t, P=P)
        rec = dict(rows=rows, rule=rule)
        if name == "T-half":
            cl = [float(t["split"].subs(J_, J)) for J in P["Js"]]
            rec["split_rel_dev"] = max(abs(r["d"] / c - 1) for r, c in zip(rows, cl))
            rec["rate_dev"] = max(abs(r["W"] - float(t["rate"])) for r in rows)
        if name == "T-zero":
            rec["rate_rel_dev"] = max(abs(r["W"] / float(t["rate"].subs(J_, J)) - 1) for r, J in zip(rows, P["Js"]))
        toys[name] = rec
    out["toys"] = toys
    log("Part B: the toy of B5")
    b = P["b5"]
    out["B5_toy"] = dict(gapped=b5_hessian(b["k"], b["I0"], b["tau"], b["g_min"], b["J"]),
                         not_gapped=b5_hessian(b["k"], b["I0"], b["tau"], b["g_saddle"], b["J"]))
    out["statuses"] = statuses(claim, partR)
    return out


# ============================================================================ selftest (inputs of its own)
_ok = ORB._ok


def selftest():
    res = []
    P = dict(PLAN_B, k=0.6, I0=1.3, kap=0.27, seed=7701, Js=tuple(float(10.0 ** (-10 + i / 5)) for i in range(6)),
             b5=dict(k=0.6, I0=1.3, tau=0.5, J=1e-5, g_min=0.9, g_saddle=0.0))
    for name, want in (("T-half", "the law"), ("T-third", "not the law"), ("cubic", "not the law"),
                       ("B2-q1", "not the law"), ("B2-q3", "not the law"), ("T-zero", "zero at every charge")):
        t, rows = ladder(name, P)
        r = law_rule(P["Js"], rows, closed=t, P=P)
        extra = ""
        if name == "T-half":
            cl = [float(t["split"].subs(J_, J)) for J in P["Js"]]
            dev = max(abs(x["d"] / c - 1) for x, c in zip(rows, cl))
            rd = max(abs(x["W"] - float(t["rate"])) for x in rows)
            extra = f" dev {dev:.1e} rate {rd:.1e}"
            res.append(_ok("T-half of its own: closed forms within 1e-6", dev < 1e-6 and rd < 1e-6, extra))
        if name == "T-zero":
            rd = max(abs(x["W"] / float(t["rate"].subs(J_, J)) - 1) for x, J in zip(rows, P["Js"]))
            res.append(_ok("T-zero of its own: the rate J / 2 I0 within 1e-12", rd < 1e-12, f"{rd:.1e}"))
        res.append(_ok(f"law rule on {name} (constants of its own) reads '{want}'", r["reads"] == want,
                       f"{r.get('split_slope')} {r.get('rate_slope')}"))
    # a rule that reads the exponent alone would call the cubic toy the law
    t, rows = ladder("cubic", P)
    s = ORB.slope_float(P["Js"], [x["d"] for x in rows])
    res.append(_ok("failing input: the exponent alone reads 1/2 on the cubic toy", abs(s - 0.5) < 0.005, f"{s:.6f}"))
    # the derivations on constants of its own
    d2 = derive_B2(P)
    res.append(_ok("B2 derivation (its constants): q = 1, 3 lose the law, q = 0 has no minimum", d2["law_lost"]
                   and d2["rows"]["q=1"]["split_power"] == "2/3" and d2["rows"]["q=3"]["rate_power"] == "-1/5",
                   str(d2["rows"])))
    d3 = derive_B3(P)
    res.append(_ok("B3 derivation (its constants): exponents 1/3, the review's form", d3["law_lost"]
                   and d3["split_power"] == "1/3" and d3["review_form_ok"]))
    d5 = derive_B5(P)
    res.append(_ok("B5 derivation: E_phiphi = g_t - k tau, E_dd = 4k", d5["tilt_curvature_ok"] and d5["E_dd"] == "4*k"))
    b = P["b5"]
    h1 = b5_hessian(b["k"], b["I0"], b["tau"], b["g_min"], b["J"])
    h2 = b5_hessian(b["k"], b["I0"], b["tau"], b["g_saddle"], b["J"])
    h3 = b5_hessian(b["k"], b["I0"], b["tau"], b["g_saddle"], b["J"], drop_tau=True)
    res.append(_ok("B5 toy of its own: a minimum when gapped, a saddle when not, flat without tau",
                   h1["reads"] == "minimum" and h2["reads"] == "saddle" and h3["reads"] == "flat",
                   f"{h1['eig']} {h2['eig']} {h3['eig']}"))
    res.append(_ok("B1 to B5 together give (F6) at leading order", together_give_law(P)["ok"]))
    res.append(_ok("B4: flat at W_c", B4_statement(P)["flat_at_Wc"]))
    print(f"conditions selftest: {sum(res)} of {len(res)} passed", flush=True)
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
