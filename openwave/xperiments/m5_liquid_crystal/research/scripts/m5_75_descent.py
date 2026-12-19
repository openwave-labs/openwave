"""M5.75, the routes of descent (m5_75_task_details.md, TASK PLANNING section 4): route R1, the trust region with the
exact Hessian and its four rules, the end test in its two grades; route R2, preconditioned L-BFGS-B followed by R1's
trust region. Written against a problem (the record's (F1) and (F2), or a constructed problem of a control) that
gives the change Delta, its gradient, the upper band of its Hessian, the metric G, the metric M and the checks.

EQUATIONS FIRST
---------------
(F6) s = argmin_{||s||_M <= r} (g^T s + s^T H s / 2), q = (Delta[x + s] - Delta[x]) / (g^T s + s^T H s / 2).
     s = -(H + mu M)^{-1} g, mu >= 0 the smallest shift that makes the banded factorization succeed and the step fit
     the radius. Accepted when q > 1e-4; the radius quartered when q < 1/4, doubled when q > 3/4 at the boundary;
     it starts at max(||x_start - x_line||_M / 10, 1e3 nu_0). Cap: 300 steps (100 after R2's first phase).
     M = H_line + 10 G (the record), factorized once per run.
The shift: trial factorizations of H + mu M at mu = 0, 1, 4, 16, 64, 256, then ten times larger; once one succeeds,
     the remaining trials bring mu down by bisection toward the last that failed while the step stays inside the
     radius, or onto the radius by Newton's iteration on phi(mu) = 1/||s||_M - 1/r,
     phi'(mu) = s^T M (H + mu M)^{-1} M s / ||s||_M^3; at most 12 trials per step; none succeeds: FACTORIZATIONS SPENT.
The step along negative curvature: where the step at the final shift lies inside the radius while H + sigma_b G does
     not factorize, it is completed to the radius along the lowest vector v of (H, M): 20 solve pairs of inverse
     iteration v <- (H + mu M)^{-1} M v with the same factor, from s + (x - x_line) + w, ||w||_M = nu_0; then
     s <- s + tau v, ||s + tau v||_M = r, the root of the two that lowers the model (the positive one on a tie).
Round-off: rho = 1e-15 |E_line| (C-5, C-13: 1e-15 times the sum of the absolute values of the per-sample terms).
     A predicted decrease that is not positive where the rule below does not apply (rho = 0) is a rejected step,
     the radius quartered. When the predicted decrease -(g^T s + s^T H s / 2) is below 1e3 rho, q is not read: if H + sigma_b G does not
     factorize the radius is multiplied by 4 (SHALLOW SADDLE AT ROUND-OFF when it reaches 1e4 times its start);
     the lowest value printed is -mu at the least factorizing shift, bisected to three digits;
     if it factorizes, 30 full Newton steps x <- x - (H + sigma_b G)^{-1} g follow with no energy test, and the state
     with the least half decrement dec = g^T (H + sigma_b G)^{-1} g / 2 among them is kept (a step at which the
     factorization fails ends them).
The end test (both routes), sigma_b = 1e-5: H + sigma_b G factorizes, (F4) and (F5) hold, and
     WITHIN THE BAND: 0 <= dec <= 1e-24 |E_line|; AT ROUND-OFF: the 30 Newton steps ran and the least dec kept is at
     most 1e-16 |E_line|; above it STALLED AT ROUND-OFF. A sector's own minimum (the n = 0 runs): the end test read on
     the unknowns even under the flip that fixes the start; passing there and failing over all entries ends the run
     MINIMUM IN ITS SECTOR ONLY, with the count of the other block below -sigma_b (after the sector's Newton steps the
     kept state is read again over all ten entries; a grade met there is an ENDPOINT). A missed check: the last state
     that met it is the record's state, the state that missed saved beside.
R2: L-BFGS-B (memory 50, scipy's; ftol = gtol = 0) in y = U (x - x_line), M = U^T U, on the objective Delta (unscaled),
     cap 10000 evaluations, (F4) at every 10th iterate; then R1's trust region from its last iterate, cap 100 steps.

EQUATION-TO-CODE MAP
--------------------
    the shift rule, Newton's iteration onto the radius             shift_rule, _onto_radius
    the step along negative curvature                              complete_negative
    (F6), the radius, the round-off rule, the end test, the grades  trust_region (_Run, _end_test, _newton_phase,
                                                                   _lowest_value, sector_reread)
    the sector's own minimum                                       _end_test (sector), restrict_band
    R2                                                             route_two
    the saved state and the resume                                 save_state, load_state

MODES
-----
    Imported by m5_75_run.py (no mode of its own); it runs only from the frozen copy under the run folder.
"""

import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if HERE.name != "scripts_frozen":
    raise SystemExit("m5_75_descent.py runs only from the frozen copy under the run folder (m5_75_run.py --freeze)")
sys.path.insert(0, str(HERE))

import m5_75_energy as EN  # noqa: E402

KK, LT = EN.KK, EN.LT
import numpy as np  # noqa: E402

SIG_B = 1e-5
Q_ACCEPT, Q_LOW, Q_HIGH = 1e-4, 0.25, 0.75
TRIALS = 12
MU_SEQ = (0.0, 1.0, 4.0, 16.0, 64.0, 256.0)
INV_IT = 20
ROUND_MULT = 1e3
ROUND_GROW, ROUND_GROW_CAP = 4.0, 1e4
NEWTON_STEPS = 30
BAND_BAR, ROUND_BAR = 1e-24, 1e-16
R1_CAP, R2_TR_CAP, R2_CAP = 300, 100, 10000
SAVE_EVERY = 10
F5_EVERY = 50
RADIUS_TOL = 0.1              # abs(||s||_M - r) <= 0.1 r ends Newton's iteration onto the radius (a reading, logged)
BOUNDARY = 0.9                # a step with ||s||_M >= 0.9 r counts as at the boundary (the same reading)
ROSE_BOUND = 1e-12
O8_STEPS = (10, 30, 100, 300)


def mu_trial(k):
    """the k-th trial shift (k = 0 ... 11) of the escalation"""
    if k < len(MU_SEQ):
        return MU_SEQ[k]
    return MU_SEQ[-1] * 10.0 ** (k - len(MU_SEQ) + 1)


class Lin:
    """the banded operations of one step: H (upper band), M (upper band), G (diagonal). At most one trial array is
    formed at a time: the shifted copy is made in Fortran order and factorized in place (LAPACK dpbtrf), so a step
    holds H, M and at most two factors (the kept one and the trial)."""

    def __init__(self, H, Mb, G):
        self.H, self.Mb, self.G = H, Mb, G
        self.kd = H.shape[0] - 1
        self.nfact = 0
        self.nsolve = 0

    def factor(self, mu=None, sigma_g=None, mask=None):
        if mu is not None and mu != 0.0:
            ab = np.multiply(self.Mb, mu, order="F")
            ab += self.H
        else:
            ab = np.array(self.H, order="F", copy=True)
        if sigma_g is not None:
            ab[self.kd] += sigma_g * self.G
        if mask is not None:
            restrict_band(ab, mask)
        self.nfact += 1
        return EN.band_factor(ab, overwrite=True)

    def solve(self, c, b):
        self.nsolve += 1
        return EN.band_solve(c, b)

    def Hv(self, v):
        return EN.band_matvec(self.H, v)

    def Mv(self, v):
        return EN.band_matvec(self.Mb, v)

    def mnorm(self, v):
        return float(np.sqrt(max(float(v @ self.Mv(v)), 0.0)))

    def model(self, g, s):
        return float(g @ s + 0.5 * (s @ self.Hv(s)))


def restrict_band(ab, mask):
    """the band of P^T A P on the unknowns where mask is True, the others decoupled with a unit diagonal (in place)"""
    kd = ab.shape[0] - 1
    m = mask.astype(float)
    for d in range(1, kd + 1):
        ab[kd - d, d:] *= m[:-d] * m[d:]
    ab[kd] = np.where(mask, ab[kd], 1.0)
    return ab


# ============================================================================= the shift rule
def shift_rule(lin, g, r):
    """returns dict(ok, mu, c (the factor), s, ns, trials [(mu, ok)], boundary, kind); a factor is dropped as soon as
    a later trial succeeds or the trial fails"""
    trials = []
    mu_fail = None
    got = None
    k = 0
    while k < TRIALS:
        mu = mu_trial(k)
        k += 1
        c = lin.factor(mu=mu)
        trials.append((mu, c is not None))
        if c is None:
            mu_fail = mu
            continue
        s = -lin.solve(c, g)
        got = dict(mu=mu, c=c, s=s, ns=lin.mnorm(s))
        del c
        break
    if got is None:
        return dict(ok=False, trials=trials, kind="spent")
    kind = "interior"
    if got["ns"] > r:
        got, k = _onto_radius(lin, g, r, got, k, trials)
        kind = "onto the radius"
    elif got["mu"] > 0.0:
        lo, hi = (mu_fail if mu_fail is not None else 0.0), got["mu"]
        kind = "bisection"
        while k < TRIALS:
            mid = 0.5 * (lo + hi)
            k += 1
            c = lin.factor(mu=mid)
            trials.append((mid, c is not None))
            if c is None:
                lo = mid
                continue
            s = -lin.solve(c, g)
            ns = lin.mnorm(s)
            if ns <= r:
                hi = mid
                got = dict(mu=mid, c=c, s=s, ns=ns)
                del c
                continue
            got = dict(mu=mid, c=c, s=s, ns=ns)
            del c
            got, k = _onto_radius(lin, g, r, got, k, trials)
            kind = "bisection, then onto the radius"
            break
    s = got["s"]
    if got["ns"] > r:
        s = s * (r / got["ns"])
    ns = lin.mnorm(s)
    return dict(ok=True, mu=got["mu"], c=got["c"], s=s, ns=ns, trials=trials, kind=kind,
                boundary=bool(ns >= BOUNDARY * r))


def _onto_radius(lin, g, r, got, k, trials):
    """Newton's iteration on 1/||s||_M - 1/r from a shift whose step lies outside the radius"""
    while k < TRIALS and abs(got["ns"] - r) > RADIUS_TOL * r:
        w = lin.solve(got["c"], lin.Mv(got["s"]))
        den = float(got["s"] @ lin.Mv(w))
        if not den > 0.0:
            break
        mu_new = got["mu"] + (1.0 / r - 1.0 / got["ns"]) * got["ns"] ** 3 / den
        k += 1
        c = lin.factor(mu=mu_new)
        trials.append((mu_new, c is not None))
        if c is None:
            break
        s = -lin.solve(c, g)
        got = dict(mu=mu_new, c=c, s=s, ns=lin.mnorm(s))
        del c
    return got, k


def complete_negative(lin, g, s, c, r, start):
    """the step along negative curvature: the lowest vector of (H, M) by 20 solve pairs of inverse iteration with the
    factor c from `start`, then s + tau v on the radius, the root that lowers the model (the positive one on a tie)"""
    v = np.array(start, float)
    nv = lin.mnorm(v)
    if not nv > 0.0:
        return None
    v = v / nv
    for _ in range(INV_IT):
        v = lin.solve(c, lin.Mv(v))
        nv = lin.mnorm(v)
        if not (nv > 0.0 and np.isfinite(nv)):
            return None
        v = v / nv
    lam = float(v @ lin.Hv(v))           # the Rayleigh quotient in M (v has unit M norm)
    b = float(s @ lin.Mv(v))
    cc = float(s @ lin.Mv(s)) - r * r
    disc = b * b - cc
    if disc < 0.0:
        disc = 0.0
    t1, t2 = -b + np.sqrt(disc), -b - np.sqrt(disc)
    m1, m2 = lin.model(g, s + t1 * v), lin.model(g, s + t2 * v)
    tau = t1 if m1 <= m2 else t2
    return dict(s=s + tau * v, tau=float(tau), lowest=lam, v=v)


# ============================================================================= the saved state
def save_state(f, x, st):
    KK.save_npz(f, x=np.asarray(x, float), state_json=np.array(json.dumps(KK.jsonable(st))))


def load_state(f):
    z = KK.load_npz(f)
    return z["x"], json.loads(str(z["state_json"]))


def _side(sfile, name):
    return Path(sfile).with_name(Path(sfile).stem + f"_{name}.npz")


# ============================================================================= the trust region
class Outcome(Exception):
    def __init__(self, word, **kw):
        super().__init__(word)
        self.word = word
        self.kw = kw


def _decrement(lin, c, g):
    return _finite(0.5 * float(g @ lin.solve(c, g)), "a decrement")


def _finite(v, what):
    """a value that is not finite where a finite one is required is a code fault, never a rejected step"""
    if not np.all(np.isfinite(v)):
        raise FloatingPointError(f"{what} that is not finite (a code fault)")
    return v


class _Run:
    """the committed state of one trust-region run: x with its counters (st); every save writes the pair, so a resume
    continues from a step's boundary with the same arithmetic"""

    def __init__(self, prob, sfile, x, st):
        self.prob, self.sfile, self.x, self.st = prob, Path(sfile), x, st

    def boundary(self):
        """a step's boundary: the iterate hashes of the code control are committed with the state"""
        if getattr(self.prob, "hashes", None) is not None and getattr(self.prob, "flip", None) is not None:
            self.st["hashes"] = [list(h_) for h_ in self.prob.hashes]

    def save(self, lin=None):
        st = self.st if lin is None else dict(self.st, nfact=self.st["nfact"] + lin.nfact,
                                              nsolve=self.st["nsolve"] + lin.nsolve)
        save_state(self.sfile, self.x, st)

    def maybe_save(self, lin):
        if self.st["step"] % SAVE_EVERY == 0:
            self.save(lin)

    def keep_ok(self, which, x):
        """the last state that met a check (F4 or F5)"""
        KK.save_npz(_side(self.sfile, f"last_{which}"), x=x)
        self.st[f"last_{which}_step"] = self.st["step"]

    def miss(self, word, reason, check, which, x_missed):
        """a missed check: the state that missed saved beside; the last state that met the check is the record's
        state (printed; it enters no rule)"""
        KK.save_npz(_side(self.sfile, "missed"), x=x_missed)
        x_ok = KK.load_npz(_side(self.sfile, f"last_{which}"))["x"]
        raise Outcome(word, reason=reason, check=check, x=x_ok, missed_saved=str(_side(self.sfile, "missed")),
                      last_ok_step=self.st.get(f"last_{which}_step"))


def trust_region(prob, x0, sfile, cap=R1_CAP, tag="R1", no_completion=False, end_test_decrement_only=False,
                 on_step=None, r_start=None, E_run_start=None):
    """route R1 (or the end phase of R2) from x0; the state saved every 10 steps and at any stop in sfile; a resume
    continues from the saved state with the same arithmetic (the round-off rule's Newton steps included). Returns the
    record: end (the word or the grade), the state, the history; KK.LT.Cut is raised at a stop after the state is
    saved. E_run_start: the energy of the run's own start (R2's trust region starts at the end of its first phase; a
    fall is counted from the run's start). no_completion and end_test_decrement_only: C-5's failing inputs."""
    sfile = Path(sfile)
    resumed = sfile.exists()
    if resumed:
        x, st = load_state(sfile)
        if st.get("identity") != KK.IDENTITY:
            raise RuntimeError("a saved state of another frozen identity: not resumed")
        st["resumes"] = st.get("resumes", 0) + 1
        if getattr(prob, "flip", None) is not None and getattr(prob, "hashes", None) is not None:
            prob.hashes = [tuple(h_) for h_ in st.get("hashes", [])]
    else:
        x = np.array(x0, float, copy=True)
        E0 = prob.delta(x)
        r0 = (max(0.1 * prob.mnorm(x - prob.x_line), 1e3 * prob.nu0) if r_start is None else float(r_start))
        st = dict(identity=KK.IDENTITY, tag=tag, step=0, accepted=0, r=r0, r_start=r0, E_start=E0, history=[],
                  f4=[], f5=[], negcurv=0, newton=None, resumes=0, outcome=None, nfact=0, nsolve=0, o8={})
    if st.get("outcome"):
        return dict(st["outcome"], state=st, x=x)
    st.setdefault("E_run_start", st["E_start"] if E_run_start is None else float(E_run_start))
    prob.E_start = st["E_run_start"]
    if resumed:
        prob.mute = True              # the recomputation at the saved boundary is not a new iterate
    try:
        E, g = prob.delta_grad(x)
        _finite(E, "an energy")
        _finite(g, "a gradient")
    finally:
        prob.mute = False
    run = _Run(prob, sfile, x, st)
    if not resumed:
        run.keep_ok("F4", x)
        run.keep_ok("F5", x)
        run.boundary()
    H = prob.hess(x)
    _finite(float(np.sum(H)), "a Hessian")
    lin = Lin(H, prob.Mb, prob.G)
    try:
        while True:
            why = KK.stop_reason()
            if why:
                raise LT.Cut(why)
            if st["newton"] is not None:
                # the Newton steps take over H and its operations (the caller keeps no banded array of its own)
                box = [H, lin]
                H = lin = None
                _newton_phase(prob, run, E, g, box, cap, on_step)
                raise RuntimeError("the Newton steps ended with no outcome")
            x = run.x
            if st["step"] >= cap:
                raise Outcome("CAP SPENT", reason=f"the cap of {cap} steps spent")
            # the end test's factorization at x: its yes or no and its decrement are kept, the factor dropped
            c_sig = lin.factor(sigma_g=SIG_B)
            fact_ok = c_sig is not None
            dec = _decrement(lin, c_sig, g) if fact_ok else None
            del c_sig
            et = _end_test(prob, lin, x, E, g, fact_ok, dec, decrement_only=end_test_decrement_only)
            if et is not None:
                if et["word"] in ("SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD"):
                    run.miss(et["word"], et["reason"], et["check"], "F4" if et["word"].startswith("SAMPLING")
                             else "F5", x)
                raise Outcome(et["word"], **{k: v for k, v in et.items() if k != "word"})
            sh = shift_rule(lin, g, st["r"])
            step = dict(step=st["step"] + 1, E=E, r=st["r"], trials=sh["trials"], kind=sh.get("kind"))
            if not sh["ok"]:
                raise Outcome("FACTORIZATIONS SPENT", reason="none of the 12 trial factorizations succeeded",
                              step=step)
            s = sh["s"]
            step.update(mu=sh["mu"], ns=sh["ns"])
            boundary = sh["boundary"]
            negc = False
            if (not no_completion) and sh["ns"] < st["r"] and not fact_ok:
                cm = complete_negative(lin, g, s, sh["c"], st["r"], s + (x - prob.x_line) + prob.w)
                if cm is not None:
                    s = cm["s"]
                    boundary = True
                    negc = True
                    step.update(negative_curvature=dict(tau=cm["tau"], lowest=cm["lowest"]))
                del cm
            del sh
            mdl = _finite(lin.model(g, s), "a predicted decrease")
            pred = -mdl
            step["pred"] = pred
            rho = prob.rho(x)
            if pred < ROUND_MULT * rho:
                step["round_off"] = True
                if not fact_ok and not (prob.sector_mask is not None and
                                        lin.factor(sigma_g=SIG_B, mask=prob.sector_mask) is not None):
                    st["r"] *= ROUND_GROW
                    st["negcurv"] += int(negc)
                    step.update(accepted=False, r_new=st["r"])
                    st["step"] += 1
                    st["history"].append(step)
                    _o8(st, x, on_step)
                    run.boundary()
                    if st["r"] >= ROUND_GROW_CAP * st["r_start"]:
                        raise Outcome("SHALLOW SADDLE AT ROUND-OFF", reason="the radius reached 1e4 times its start "
                                      "with the predicted decrease below 1e3 rho", lowest=_lowest_value(lin),
                                      pred=pred, rho=rho, r=st["r"], r_start=st["r_start"])
                    run.maybe_save(lin)
                    continue
                # the factorization over all entries (or over the run's own sector) succeeded: 30 Newton steps
                st["newton"] = dict(i=0, sector=bool(not fact_ok), best=None, best_dec=None, decs=[], E_at=[])
                st["negcurv"] += int(negc)
                st["step"] += 1
                st["history"].append(step)
                _o8(st, x, on_step)
                run.boundary()
                continue
            if not pred > 0.0:
                # a model change that is not a decrease, with the round-off rule not applying (rho = 0): q is not
                # read, the step is rejected and the radius quartered (the plan-time probe's reading)
                st["r"] *= 0.25
                st["negcurv"] += int(negc)
                step.update(accepted=False, q=None, r_new=st["r"], note="predicted decrease not positive")
                st["step"] += 1
                st["history"].append(step)
                _o8(st, x, on_step)
                run.boundary()
                run.maybe_save(lin)
                continue
            Enew = _finite(prob.delta(x + s), "an energy")
            q = (Enew - E) / mdl
            step.update(E_new=Enew, q=q)
            accepted = bool(q > Q_ACCEPT)
            step["accepted"] = accepted
            r_new = st["r"]
            if q < Q_LOW:
                r_new = st["r"] * 0.25
            elif q > Q_HIGH and boundary:
                r_new = st["r"] * 2.0
            step["r_new"] = r_new
            if accepted:
                # everything of the new state is formed before the state is committed (a stop in between leaves the
                # saved state at the last step's boundary)
                if Enew > E + ROSE_BOUND * prob.escale(x, E):
                    step["energy_rose"] = True
                x_new = x + s
                f4 = prob.check_f4(x_new, Enew)
                if f4 is not None and not f4["held"]:
                    st["f4"].append(dict(step=st["step"] + 1, **f4))
                    st["history"].append(step)
                    run.miss("SAMPLING NOT HELD", "(F4) missed at an accepted step", f4, "F4", x_new)
                f5 = None
                if (st["accepted"] + 1) % F5_EVERY == 0:
                    f5 = prob.check_f5(x_new, Enew)
                    if f5 is not None and not f5["held"]:
                        st["f5"].append(dict(step=st["step"] + 1, **f5))
                        st["history"].append(step)
                        run.miss("RADIAL SAMPLING NOT HELD", "(F5) missed", f5, "F5", x_new)
                g_new = _finite(prob.delta_grad(x_new)[1], "a gradient")
                del H
                lin.H = None
                H_new = prob.hess(x_new)
                _finite(float(np.sum(H_new)), "a Hessian")
                st["nfact"] += lin.nfact
                st["nsolve"] += lin.nsolve
                x, E, g, H = x_new, Enew, g_new, H_new
                del H_new                     # one name per banded array (the Newton steps take H over)
                lin = Lin(H, prob.Mb, prob.G)
                run.x = x
                st["accepted"] += 1
                if f4 is not None:
                    st["f4"].append(dict(step=st["step"] + 1, **f4))
                if f5 is not None:
                    st["f5"].append(dict(step=st["step"] + 1, **f5))
            st["r"] = r_new
            st["negcurv"] += int(negc)
            st["step"] += 1
            if accepted:
                if f4 is not None:
                    run.keep_ok("F4", x)
                if f5 is not None:
                    run.keep_ok("F5", x)
            st["history"].append(step)
            _o8(st, x, on_step)
            run.boundary()
            run.maybe_save(lin)
    except Outcome as o:
        x = run.x
        if lin is not None:
            st["nfact"] += lin.nfact
            st["nsolve"] += lin.nsolve
        out = dict(word=o.word, **{k: v for k, v in o.kw.items() if k != "x"})
        xe = o.kw.get("x", x)
        out["E_end"] = prob.delta(xe)
        out["E_start"] = st["E_start"]
        out["rose_at_end"] = bool(out["E_end"] > st["E_start"] + ROSE_BOUND * prob.escale(xe, out["E_end"]))
        out["last_ok"] = {w_: str(_side(sfile, f"last_{w_}")) for w_ in ("F4", "F5")}
        st["outcome"] = out
        save_state(sfile, xe, st)
        return dict(out, state=st, x=xe)
    except LT.Cut:
        # the committed state: the boundary of the last step (the Newton steps' own x included)
        run.save()
        raise


def _o8(st, x, on_step):
    if on_step is not None and st["step"] in O8_STEPS and str(st["step"]) not in st["o8"]:
        st["o8"][str(st["step"])] = on_step(x)


def _lowest_value(lin):
    """the lowest value of (H, G), printed at a shallow saddle: the least shift mu at which H + mu G factorizes,
    bracketed by decades and bisected to three digits; the value is -mu, with its bracket"""
    prev = None
    hi = None
    for mu in (0.0,) + tuple(10.0 ** k for k in range(-12, 13)):
        if lin.factor(sigma_g=mu) is not None:
            hi = mu
            break
        prev = mu
    if hi is None:
        return dict(value=None, bracket=None)
    if prev is None:
        return dict(value=0.0, bracket=(0.0, 0.0), note="H factorizes")
    lo = prev
    while (hi - lo) > 1e-3 * hi:
        mid = 0.5 * (lo + hi)
        if lin.factor(sigma_g=mid) is not None:
            hi = mid
        else:
            lo = mid
    return dict(value=-0.5 * (lo + hi), bracket=(-hi, -lo))


def _end_test(prob, lin, x, E, g, fact_ok, dec, decrement_only=False):
    """WITHIN THE BAND at x (over all ten entries), or the sector's own minimum; None when neither"""
    esc = prob.escale(x, E)
    if decrement_only:
        dd = 0.5 * float(g @ g) if dec is None else dec
        if 0.0 <= dd <= BAND_BAR * esc:
            return dict(word="ENDPOINT", grade="WITHIN THE BAND", decrement=dd, note="the decrement alone")
        return None
    if fact_ok and dec is not None and 0.0 <= dec <= BAND_BAR * esc:
        ck = _checks_at_end(prob, x, E)
        if ck is not None:
            return ck
        return dict(word="ENDPOINT", grade="WITHIN THE BAND", decrement=dec,
                    decrement_over=(dec / esc if esc > 0 else None))
    if not fact_ok and prob.sector_mask is not None:
        cs = lin.factor(sigma_g=SIG_B, mask=prob.sector_mask)
        if cs is not None:
            gs = np.where(prob.sector_mask, g, 0.0)
            ds = 0.5 * float(gs @ lin.solve(cs, gs))
            del cs
            if 0.0 <= ds <= BAND_BAR * esc:
                ck = _checks_at_end(prob, x, E)
                if ck is not None:
                    return ck
                return dict(word="MINIMUM IN ITS SECTOR ONLY", grade="WITHIN THE BAND", decrement=ds,
                            decrement_over=(ds / esc if esc > 0 else None),
                            other_count=prob.count_other(x, lin.H, -SIG_B))
    return None


def _checks_at_end(prob, x, E):
    f4 = prob.check_f4(x, E)
    if f4 is not None and not f4["held"]:
        return dict(word="SAMPLING NOT HELD", reason="(F4) missed at the end", check=f4)
    f5 = prob.check_f5(x, E)
    if f5 is not None and not f5["held"]:
        return dict(word="RADIAL SAMPLING NOT HELD", reason="(F5) missed at the end", check=f5)
    return None


def _newton_phase(prob, run, E, g, box, cap, on_step=None):
    """the round-off rule's 30 full Newton steps on H + sigma_b G (over the run's own sector where the sector rule
    applies), no energy test; the state with the least half decrement kept; then the grades. Each Newton step is
    committed whole (x, its decrement, the kept state, the counters), so a stop saves the Newton steps' own x."""
    st = run.st
    nw = st["newton"]
    mask = prob.sector_mask if nw["sector"] else None
    H, lin = box
    box.clear()
    while nw.get("ended") is None:
        # (a resume after the steps ended goes straight to the grades: the last decrement is not committed twice)
        why = KK.stop_reason()
        if why:
            raise LT.Cut(why)
        x = run.x
        c = lin.factor(sigma_g=SIG_B, mask=mask)
        if c is None:
            nw["ended"] = "a factorization failed"
            break
        gg = np.where(mask, g, 0.0) if mask is not None else g
        dsol = lin.solve(c, gg)
        del c
        dec = _finite(0.5 * float(gg @ dsol), "a decrement")
        if nw["i"] >= NEWTON_STEPS or st["step"] >= cap:
            _newton_commit(run, nw, dec, E, x)
            nw["ended"] = "30 steps" if nw["i"] >= NEWTON_STEPS else "the cap of steps"
            break
        x_new = x - dsol
        E_new, g_new = prob.delta_grad(x_new)
        _finite(E_new, "an energy")
        _finite(g_new, "a gradient")
        del H
        lin.H = None
        H_new = prob.hess(x_new)
        _finite(float(np.sum(H_new)), "a Hessian")
        _newton_commit(run, nw, dec, E, x)
        st["nfact"] += lin.nfact
        st["nsolve"] += lin.nsolve
        E, g, H = E_new, g_new, H_new
        del H_new
        lin = Lin(H, prob.Mb, prob.G)
        run.x = x_new
        nw["i"] += 1
        st["step"] += 1
        st["history"].append(dict(step=st["step"], E=E, newton=nw["i"], decrement=dec))
        _o8(st, x_new, on_step)
        run.boundary()
        run.maybe_save(lin)
    # the grades at the kept state; the Newton steps' banded arrays are released first
    st["nfact"] += lin.nfact
    st["nsolve"] += lin.nsolve
    lin.H = None
    H = lin = None
    sfile = run.sfile
    xb = KK.load_npz(_side(sfile, "newton_best"))["x"]
    Eb = prob.delta(xb)
    esc = prob.escale(xb, Eb)
    best = nw["best_dec"]
    ran30 = nw["i"] >= NEWTON_STEPS

    def grade_of(d):
        if d is not None and 0.0 <= d <= BAND_BAR * esc:
            return "WITHIN THE BAND"
        if d is not None and ran30 and 0.0 <= d <= ROUND_BAR * esc:
            return "AT ROUND-OFF"
        return None
    grade = grade_of(best)
    word = "MINIMUM IN ITS SECTOR ONLY" if nw["sector"] else "ENDPOINT"
    if grade is None:
        word = "STALLED AT ROUND-OFF" if ran30 or nw.get("ended") == "a factorization failed" else "CAP SPENT"
        raise Outcome(word, reason=f"the least half decrement {best} after the Newton steps "
                      f"({nw.get('ended')})", decrement=best, x=xb, newton=dict(nw))
    ck = _checks_at_end(prob, xb, Eb)
    if ck is not None:
        run.miss(ck["word"], ck["reason"], ck["check"], "F4" if ck["word"].startswith("SAMPLING") else "F5", xb)
    extra = {}
    if nw["sector"]:
        word, grade, best, extra = sector_reread(prob, xb, grade_of, word, grade, best)
    raise Outcome(word, grade=grade, decrement=best, decrement_over=(best / esc if esc > 0 else None), x=xb,
                  newton=dict(nw), **extra)


def sector_reread(prob, xb, grade_of, word, grade, best):
    """after the sector's Newton steps the kept state is read again over all ten entries: where the factorization
    succeeds and the decrement over all entries meets a grade, the end is an ENDPOINT; otherwise MINIMUM IN ITS SECTOR
    ONLY with the other block's count"""
    extra = {}
    Eb_, gb = prob.delta_grad(xb)
    Hb = prob.hess(xb)
    linb = Lin(Hb, prob.Mb, prob.G)
    cb = linb.factor(sigma_g=SIG_B)
    full = None
    if cb is not None:
        full = _decrement(linb, cb, gb)
        del cb
    extra["full_entries"] = dict(factorizes=full is not None, decrement=full, grade=grade_of(full))
    if full is not None and grade_of(full) is not None:
        word, grade, best = "ENDPOINT", grade_of(full), full
    else:
        linb.H = None
        extra["other_count"] = prob.count_other(xb, Hb, -SIG_B, inplace=True)
    return word, grade, best, extra


def _newton_commit(run, nw, dec, E, x):
    nw["decs"].append(dec)
    nw["E_at"].append(E)
    if nw["best_dec"] is None or dec < nw["best_dec"]:
        nw["best_dec"] = dec
        nw["best"] = nw["i"]
        KK.save_npz(_side(run.sfile, "newton_best"), x=x)


# ============================================================================= route R2
class SamplingStop(Exception):
    pass


def route_two(prob, x0, sdir, cap=R2_CAP, tr_cap=R2_TR_CAP, on_step=None):
    """L-BFGS-B in y = U (x - x_line), M = U^T U, on Delta unscaled (ftol = gtol = 0, memory 50), cap 10000
    evaluations, (F4) at every 10th iterate (the last iterate that met it kept; the start where none did); its
    iterate saved every 10 iterations, a resume runs it again from its start; then R1's trust region from its last
    iterate (cap 100 steps). The factor of M is dropped before the trust region."""
    from scipy.optimize import minimize
    import warnings
    sdir = Path(sdir)
    sdir.mkdir(parents=True, exist_ok=True)
    done = sdir / "r2_phase1_done.npz"
    E_run0 = prob.delta(x0)
    if done.exists():
        info = KK.read_json(sdir / "r2_phase1_done.json")
        if info.get("identity") != KK.IDENTITY:
            raise RuntimeError("R2: a saved end of another frozen identity: not resumed")
        x_end = KK.load_npz(done)["x"]
    else:
        U = prob.Mfac
        cnt = dict(nf=0, it=0, f4=[])
        keep = dict(x_ok=np.array(x0, float, copy=True), it_ok=0, x_miss=None)

        def xof(y):
            return prob.x_line + EN.band_upper_solve(U, y)

        def fun(y):
            why = KK.stop_reason()
            if why:
                raise LT.Cut(why)
            cnt["nf"] += 1
            E, g = prob.delta_grad(xof(y))
            if not (np.isfinite(E) and np.all(np.isfinite(g))):
                raise FloatingPointError("an energy or gradient that is not finite in R2")
            return E, EN.band_upper_solve(U, g, trans=1)

        def cb(intermediate_result):
            cnt["it"] += 1
            if cnt["it"] % SAVE_EVERY == 0:
                yy = np.asarray(intermediate_result.x, float)
                xx = xof(yy)
                KK.save_npz(sdir / "r2_iterate.npz", y=yy)
                f4 = prob.check_f4(xx, float(intermediate_result.fun))
                if f4 is not None:
                    cnt["f4"].append(dict(it=cnt["it"], nf=cnt["nf"], **f4))
                    if not f4["held"]:
                        keep["x_miss"] = xx
                        raise SamplingStop()
                    keep["x_ok"], keep["it_ok"] = xx, cnt["it"]
        y0 = EN.band_upper_matvec(U, x0 - prob.x_line)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = minimize(fun, y0, jac=True, method="L-BFGS-B", callback=cb,
                               options=dict(maxcor=50, maxiter=cap, maxfun=cap, ftol=0.0, gtol=0.0))
        except SamplingStop:
            KK.save_npz(sdir / "r2_missed.npz", x=keep["x_miss"])
            info = dict(message="(F4) missed at an iterate", evaluations=cnt["nf"], iterations=cnt["it"],
                        f4=cnt["f4"], last_ok_iteration=keep["it_ok"], missed_saved=str(sdir / "r2_missed.npz"))
            KK.write_json(sdir / "r2_phase1_info.json", info)
            prob.Mfac = None
            return dict(word="SAMPLING NOT HELD", reason="(F4) missed in R2's first phase", phase1=info,
                        x=keep["x_ok"], E_end=prob.delta(keep["x_ok"]), state=None)
        x_end = xof(np.asarray(res.x, float))
        info = dict(message=str(res.message), nit=int(res.nit), nfev=int(res.nfev), evaluations=cnt["nf"],
                    iterations=cnt["it"], E_end=float(res.fun), f4=cnt["f4"])
        KK.save_npz(done, x=x_end)
        KK.write_json(sdir / "r2_phase1_done.json", info)
        del U
    prob.Mfac = None
    out = trust_region(prob, x_end, sdir / "state_R2tr.npz", cap=tr_cap, tag="R2tr", on_step=on_step,
                       E_run_start=E_run0)
    out["phase1"] = KK.read_json(sdir / "r2_phase1_done.json")
    return out
