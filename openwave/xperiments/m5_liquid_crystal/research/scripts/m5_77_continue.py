"""M5.77, the continuation of the stored stops and the wall arm (m5_77_task_details.md, TASK PLANNING sections 2 to 6),
with the descents of R1 that part 2 shares (the same run code, the term added), the line carries and their readouts.

EQUATIONS FIRST
---------------
(G1) Phi(s) = Delta^(nE)[x_kick] - Delta^(nE)[x_s], Phi_c = Delta^(nE)[x_300] - Delta^(nE)[x_end]; s = 300 + k with k
     the continuation's own step. A continued run starts at the stored stop (the state x of M5.75's saved route state,
     its sha256 checked), at the radius the state holds after step 300 (r of the state: the last step's new radius),
     with M5.75's start energy; the round-off bound (1e4 times the run's first radius) read from that radius; the
     counter of (F5) restarts. R1 is M5.75's trust_region unchanged (m5_75_descent.py), called with r_start and
     E_run_start; only the steps at which its readout hook is called are set to the stated steps.
(G2) omega_out = ||P_out (x - x_line)||_G^2 / ||x - x_line||_G^2, P_out the rings at rho >= 0.9 R_w;
     p_k = ||P_k (x - x_line)||_G^2 / ||x - x_line||_G^2 per ring k.
(G4) Phi_12(s*) - Phi_8(s*) > max(2 |Phi_8^(7576)(s*) - Phi_8^(7577)(s*)|, 1e-2 Phi_8(s*)), s* the last stated step
     both runs reached (where one ends at an endpoint, its step, the other run read there from its trail).
(G5) at every stated step and stop: sigma, a print (m5_77_plain.sigma_of).
O13  the angle averages of lambda_(3) - lambda_(3)^line and lambda_(4) - lambda_(4)^line per radius, their largest
     deviation over the angles, p_k per ring; stored at every stated step and at every end or stop.
O14  omega_out at every stated step and at every end or stop. O16 Phi(s), Phi_c, the route's trail from step 301.
The stated steps: 300 (the stored stop), 350, 400, 500, 700 and the cap (from the kick) in part 1; 10, 30, 100 and
     300 (or the cap) in part 2 and in the wall arm's first stage.
The wall at 12: grid A's 751 nodes, 16 more at its ratio q (8 q^k, k = 1 ... 16) and the wall at 12 (768 nodes); the
     line by M5.70's continuation unchanged from the stored A line with its wall values at the 17 new nodes; its
     vectors at 3/2 by the read's code; the kicks (E3) on its own vectors with n at A24's amplitude, unscaled; two
     stages: 300 steps from the kick under M5.75's rules, then a continuation from that stop under the rules above.
A line's carry (the wall arm's and part 2's): L1 the energy on 3N angles against the solve's own (part 2) or IE-G
     (the wall arm) within 1e-13; L2 the half decrement over all entries with H + 10 G at most 1e-24 |E|; L5 the count
     below -1e-5 (printed, no value due); L6 the energy on 3N against N angles within 1e-13; the block at 3/2 (the
     read's block, plus the term's at that number), its values below -1e-5 bisected, inverse_vector (seed 7071) at the
     lowest value with pair-to-director content above 0.5 and at the lowest with pair-to-time content above 0.5; L4
     the quotient of the assembled Hessian along each kick field against its bisected value within 1e-8; the
     pre-test (E4).
Part 2's problem: Delta_K of (G6) (M5.75's (F1) against the line with the term, plus K times the term's change), its
     gradient, the band of (F2) plus K L, the metric M_K = H_line,K + 10 G; (F4) and (F5) read with the term on both
     sides; the round-off, the end test's scale and the checks' floors use |E_line| of the stored line on that grid.

EQUATION-TO-CODE MAP
--------------------
    the stored stops, their sha256, M5.75's problem rebuilt           STOPS, stop_files, load_stop, record_problem
    the continued run, its readouts at the stated steps (G1, O13 to O16)  run_continuation, continue_from, Reader
    (G2), O13                                                         omega_out, o13
    (G4)                                                              rise_g4, delta_at
    the wall grid, its line, its carry, its two stages                wall_grid, wall_line_job, run_wall
    part 2's problem, its kicks and descents                           TermProblem, run_term_kick
    a line's carry (L1, L2, L4, L5, L6, the vectors, the pre-test)    carry_line, block_vectors

MODES
-----
    Imported by m5_77_run.py (the launcher starts one process per run: m5_77_run.py --item ID --run DIR); it runs only
    from a frozen copy under the run folder.
"""

import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
if HERE.name != "scripts_frozen":
    raise SystemExit("m5_77_continue.py runs only from a frozen copy under the run folder (m5_77_run.py --freeze)")
sys.path.insert(0, str(HERE))

import m5_75_run as RUN75  # noqa: E402  (imported unchanged; it points M5.74's module at the research folder)
import m5_75_descent as DS  # noqa: E402
import m5_77_plain as PL  # noqa: E402

EN, KK, HX, LT, C73 = RUN75.EN, RUN75.KK, RUN75.HX, RUN75.LT, RUN75.C73
KK.own_dirs()

import numpy as np  # noqa: E402

RDIR = RUN75.RDIR
M575 = RDIR / "checkpoints" / "m5_75" / "run"
CFG = KK.CFG
IDENTITY = RUN75.IDENTITY
write_json, read_json, save_npz, load_npz = KK.write_json, KK.read_json, KK.save_npz, KK.load_npz

STATED_P1 = (300, 350, 400, 500, 700, 1000)
STATED_P2 = (10, 30, 100, 300)
CAP_P1 = 1000                      # the cap of part 1, from the kick
OUT_EDGE = 0.9                     # (G2): the outer tenth
# section 2: the stored stops and their sha256 (the plan's table, as written)
STOPS = {
    "R1_A24_dir+": ("A24", "5e9df64b38d6008b5605c227791279fc687ee10c53089f43e4b24a86db841a4e", "record"),
    "R1_A36_dir+": ("A36", "9445c31f0c8d4dd732626d6f496eb2dc940383e0dbcb9139c75809244351a705", "record"),
    "R1_A48_dir+": ("A48", "774036658769650556a7e912724af7813b9cdcf1edbc80de71e5f33d6b383104", "record"),
    "R1_B24_dir+": ("B24", "8ee4ba2195ce869bd0471cf437d2a4504b2749ae5acee31736511db69d1815e6", "record"),
    "R1_A24_time+": ("A24", "b313b5e151dc2863e470a2dd8d5e516c1c66c9b041f373bc41d7b89479095405", "record"),
    "R1_A36_time+": ("A36", "3d14d58ae84ef082595b31dffcb50efa612863154fbba507412654574cbbfec2", "record"),
    "R1_A48_time+": ("A48", "a780b8655afc63ef6c8d04275262d429d90ba1a089127c9838ac495a1b229775", "record"),
    "R1_B24_time+": ("B24", "89f9ea8c42a1151e415dd6d53957432b40eaa878554cffed4213a5cdf6160c02", "record"),
    "R1_A24_dir+_n7577": ("A24", "de4945e521f0218e9d7a0a0d74dddbb02fa2e3b5a26fba9abcd243284402939c", "second_seed"),
    "R1_A24_time+_n7577": ("A24", "23c76c263a76dfb52c7638b8e813dc42bedbf77e5675b70aaaed059544396286", "second_seed"),
    "R1_A24_dir-": ("A24", "4888cb728ab76a31fb5d487692d02566bfcc194d560742c2300bca56f34ffd87", "second_sign"),
    "R1_A24_dir+_n0": ("A24", "0a9d598a4a87f08fb57a738ffbb8cc6378ce8922315fad397aad23939190eaee", "n0_pair"),
    "R1_A24_dir-_n0": ("A24", "9e6eb1f2f6dfe2a7f38d023fbe4943dfc4ba6b3d78494c2dc56922fc0d4d5f42", "n0_pair"),
    "R1_A24_time+_n0": ("A24", "313362d05720c264393a5a4add133c1e0b06722a3254364c13e9b4ac08e5ae8a", "n0_time"),
    "R2_A24_dir+": ("A24", "e3e0e57f0c7c332b2f2ca305ccc614e5d1205f004313e8c58fad2caf26edb469", "not continued"),
    "R2_A24_time+": ("A24", "58c70fa3ec01b5d28ce156ca8096f9929d0dfe9c0fa54cc3984a57ded6aae3d1", "not continued"),
}
CONTINUED = [k for k, v in STOPS.items() if v[2] != "not continued"]


def sha_file(p):
    return KK.sha_file(p)


def summary75():
    return read_json(RDIR / "data" / "m5_75_summary.json")


# ============================================================================= the stored stops (C-17's reading)
def stop_files(rid, root=None):
    root = Path(root or M575)
    d = root / "items" / rid
    return dict(end=d / "end.npz", state=d / ("state_R1.npz" if rid.startswith("R1") else "state_R2tr.npz"),
                result=d / "result.json")


def load_stop(rid, root=None, summary=None, due=None, check_only=False):
    """a stored stop, read only after its sha256 is checked: end.npz against the plan's table (and M5.75's summary),
    the saved route state against M5.75's summary; refused (None with the reason) when a hash differs"""
    root = Path(root or M575)
    f = stop_files(rid, root)
    sm = summary if summary is not None else summary75()
    ds = sm["datasets_sha256"]
    h_end = sha_file(f["end"])
    due_end = STOPS[rid][1] if due is None else due
    rec = dict(rid=rid, sha_end=h_end, sha_end_due=due_end,
               sha_end_summary=(ds.get(f"items/{rid}/end.npz") or {}).get("sha256"))
    h_st = sha_file(f["state"])
    rec.update(sha_state=h_st, sha_state_summary=(ds.get(f"items/{rid}/{f['state'].name}") or {}).get("sha256"))
    rec["ok"] = bool(h_end == due_end and h_end == rec["sha_end_summary"] and h_st == rec["sha_state_summary"])
    if not rec["ok"]:
        rec["reason"] = "a stored stop whose sha256 differs from the plan's table or from M5.75's summary"
        return rec, None
    if check_only:
        return rec, None
    z = load_npz(f["end"])
    x, st = DS.load_state(f["state"])
    res = read_json(f["result"])
    return rec, dict(X=z["X"], X0=z["X0"], x=x, st=st, result=res)


def check_carry75(res, root=None, summary=None):
    """M5.75's carry vectors of a resolution, their sha256 against M5.75's summary"""
    root = Path(root or M575)
    sm = summary if summary is not None else summary75()
    f = root / "carry" / f"vectors_{res}.npz"
    due = (sm["datasets_sha256"].get(f"carry/vectors_{res}.npz") or {}).get("sha256")
    h = sha_file(f)
    return dict(path=str(f), sha=h, due=due, ok=bool(h == due))


def record_problem(rid, setup=None, root=None, extra=None, metric_shift=None):
    """M5.75's problem of a run rebuilt from its own carry (read only): the start (E3), the metric M = H_line + 10 G,
    nu_0, the seed w, the flip of the code-control pair, the sector mask of the n = 0 runs. metric_shift: C-16's
    failing input (11 in place of 10)"""
    spec = RUN75.spec_of(rid)
    car = check_carry75(spec["res"], root)
    if not car["ok"]:
        raise RuntimeError(f"M5.75's carry vectors on {spec['res']}: the sha256 differs from its summary")
    st = RUN75.start_of(spec, Path(root or M575), setup=setup)
    pg, F = st["pg"], st["F"]
    Mb = st["Mb"]
    if metric_shift is not None:
        Mb = F.hessian(st["line"], sigma_g=float(metric_shift))
    flip = KK.flip_signs(RUN75.FLIP_D, pg) if spec["kind"] == "code_control" else None
    mask = None
    if spec["seed"] is None:
        mask = KK.flip_signs(RUN75.FLIP_T if spec["vec"] == "dir" else RUN75.FLIP_D, pg) > 0
    prob = RUN75.RecordProblem(F, Mb, st["x_line"], st["nu0"], st["w"], flip=flip, sector_mask=mask, extra=extra)
    return spec, st, prob


# ============================================================================= the readers O13, O14, (G2), (G4)
def ring_shares(pg, D):
    per = np.einsum("kje->k", pg.Gs * D * D)
    tot = float(np.sum(per))
    return per, tot


def omega_out(pg, D, R_w=None, edge=OUT_EDGE):
    """(G2): the share of ||D||_G^2 on the rings at rho >= edge R_w (C-18's failing input: edge 0.8)"""
    per, tot = ring_shares(pg, D)
    R_w = float(pg.r[-1]) if R_w is None else R_w
    return float(np.sum(per[pg.r >= edge * R_w]) / tot) if tot > 0 else 0.0


def o13(pg, X, line):
    """O13: the radial profiles of the change (M5.74's O2 profiles) and p_k of (G2) per ring"""
    lam, _ = KK.node_eigs(pg, X)
    lam_l, _ = KK.node_eigs(pg, line)
    dev3 = lam[..., 2] - lam_l[..., 2]
    dev4 = lam[..., 3] - lam_l[..., 3]
    per, tot = ring_shares(pg, X - line)
    return dict(r=pg.r.copy(), mean3=np.mean(dev3, axis=1), mean4=np.mean(dev4, axis=1),
                max3=np.max(np.abs(dev3), axis=1), max4=np.max(np.abs(dev4), axis=1),
                p=(per / tot if tot > 0 else per * 0.0))


def r_half(pg, D):
    """the radius that holds half of the change (a print)"""
    per, tot = ring_shares(pg, D)
    if not tot > 0:
        return None
    c = np.cumsum(per) / tot
    return float(pg.r[min(int(np.searchsorted(c, 0.5)), pg.Nr - 1)])


def sigma_state(F, X, K=0.0, X10_term=None, line_norm=None):
    """(G5) of a state on n_E angles: E_pin and E_4 of the state (absolute), sigma; norm the line's E_pin + E_4 at an
    endpoint (section 6)"""
    S = F.sampled(F.mult)
    Ep = S.energy(X, absolute=True, prm=EN.term_prm(F.pg.prm, "pin"))
    E4 = S.energy(X, absolute=True, prm=EN.term_prm(F.pg.prm, "quartic"))
    out = PL.sigma_of(Ep, E4, K, float(F.pg.cfg["delta"]), norm=line_norm)
    out.update(E_pin=float(Ep), E_4=float(E4))
    return out


def delta_at(trail, s):
    """the change Delta after step s from a trail [(s, Delta), ...] (the energy after the last step at or before s)"""
    best = None
    for s_, d_ in trail:
        if s_ <= s:
            best = d_
    return best


def rise_g4(phi12, phi8, phi8_seed2):
    """(G4) at s*: a rise when Phi_12 - Phi_8 exceeds both twice the second seed's spread and 1e-2 Phi_8"""
    if any(v is None for v in (phi12, phi8, phi8_seed2)):
        return dict(rise=False, reason="a fall is missing at s*", bar=None)
    spread = abs(phi8 - phi8_seed2)
    bar = max(2.0 * spread, 1e-2 * phi8)
    return dict(rise=bool(phi12 - phi8 > bar), diff=float(phi12 - phi8), bar=float(bar), spread=float(spread))


# ============================================================================= a continued run
class Reader:
    """the readouts at the stated steps of one run: O8, O13 (saved to profiles.npz), O14, Phi, sigma; no energy call
    goes through the problem (a code-control run's iterate record is not touched)"""

    def __init__(self, pg, F, line, delta_fn, E_kick, offset, steps, out, K=0.0):
        self.pg, self.F, self.line, self.delta_fn = pg, F, line, delta_fn
        self.E_kick, self.offset, self.out, self.K = E_kick, int(offset), Path(out), float(K)
        self.steps = tuple(int(s) for s in steps)
        self.prof = {}
        f = self.out / "profiles.npz"
        if f.exists():
            z = load_npz(f)
            for k_, v_ in z.items():
                self.prof[k_] = v_

    def local_steps(self):
        return tuple(s - self.offset for s in self.steps if s - self.offset > 0)

    def read(self, X, s):
        D = X - self.line
        d = float(self.delta_fn(X))
        o = dict(s=int(s), Delta=d, Phi=(float(self.E_kick - d) if self.E_kick is not None else None),
                 o8=RUN75.o8(self.pg, X, self.line), omega_out=omega_out(self.pg, D), r_half=r_half(self.pg, D),
                 sigma=sigma_state(self.F, X, self.K))
        p = o13(self.pg, X, self.line)
        for k_, v_ in p.items():
            self.prof[f"s{int(s)}_{k_}"] = np.asarray(v_)
        save_npz(self.out / "profiles.npz", **self.prof)
        return o


def continue_from(prob, x0, r0, E_run0, sfile, cap, reader=None):
    """R1 unchanged from a stored stop: M5.75's trust_region with the stop's radius and start energy; its readout
    hook called at the stated steps (M5.75's module keeps its steps in O8_STEPS, set here for the call)"""
    keep = DS.O8_STEPS
    on_step = None
    if reader is not None:
        DS.O8_STEPS = reader.local_steps()

        def on_step(x):
            return reader.read(reader.pg.unpack(x), reader.offset + _current_step(sfile, x, reader))
    try:
        return DS.trust_region(prob, x0, sfile, cap=int(cap), tag="R1c", on_step=on_step, r_start=float(r0),
                               E_run_start=float(E_run0))
    finally:
        DS.O8_STEPS = keep


def _current_step(sfile, x, reader):
    """the step at which the hook is called: M5.75's route calls it right after its state's step reached one of the
    stated steps; the step is read from the route's own state in the calling frame"""
    fr = sys._getframe(1)
    while fr is not None:
        st = fr.f_locals.get("st")
        if isinstance(st, dict) and "step" in st and "history" in st:
            return int(st["step"])
        fr = fr.f_back
    raise RuntimeError("the stated step was not found")


def end_record(rec, res, prob, F, pg, line, X0, xe, spec, nfield, E_line, E_kick, out, K=0.0, X10_term=None,
               line_sigma=None):
    """at an end or a stop: the checks at the end (a miss turns the word to the check's word, the last state that met
    it the record's), Phi, Phi_c, M5.75's end readouts, O13, O14, (G5), the counts, the sections, end.npz"""
    Xe = pg.unpack(xe)
    stt = res.get("state") or {}
    if res["word"] not in ("CUT", "SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD"):
        f4e = prob.check_f4(xe, None)
        f5e = prob.check_f5(xe, None)
        rec["checks_at_end"] = dict(f4=f4e, f5=f5e)
        if not (f4e["held"] and f5e["held"]):
            which = "F4" if not f4e["held"] else "F5"
            save_npz(out / "end_missed.npz", X=Xe)
            rec["route_word"] = res["word"]
            res = dict(res, word="SAMPLING NOT HELD" if which == "F4" else "RADIAL SAMPLING NOT HELD",
                       reason=f"missed at the end or stop of the route ({res['word']}); the last state that met the "
                       f"check printed")
            lo = (res.get("last_ok") or {}).get(which)
            xe = load_npz(lo)["x"] if lo and Path(lo).exists() else pg.pack(X0)
            Xe = pg.unpack(xe)
    rec.update(word=res["word"], grade=res.get("grade"), reason=res.get("reason"), decrement=res.get("decrement"),
               E_end=res.get("E_end"), E_start_route=res.get("E_start"), rose_at_end=res.get("rose_at_end"),
               route=dict(steps=stt.get("step"), accepted=stt.get("accepted"), negcurv=stt.get("negcurv"),
                          nfact=stt.get("nfact"), nsolve=stt.get("nsolve"), resumes=stt.get("resumes"),
                          r_start=stt.get("r_start"), history=stt.get("history"), newton=stt.get("newton"),
                          stated=stt.get("o8")),
               f4=stt.get("f4"), f5=stt.get("f5"), other_count=res.get("other_count"))
    rec["energy_rose"] = bool(any(h_.get("energy_rose") for h_ in (stt.get("history") or []))
                              or (res.get("E_end") is not None and res.get("E_start") is not None
                                  and res["E_end"] > res["E_start"] + DS.ROSE_BOUND * abs(E_line)))
    d_end = float(prob.delta_nolog(xe))
    rec.update(Delta_end=d_end, D=-d_end, Phi=(float(E_kick - d_end) if E_kick is not None else None))
    save_npz(out / "end.npz", X=Xe, X0=X0)
    rec["end_sha256"] = KK.sha_file(out / "end.npz")
    if res["word"] != "CUT":
        ce = rec.get("checks_at_end") or {}
        rec["checks_held_every"] = bool(
            rec["word"] not in ("SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD")
            and all(c_["held"] for c_ in (rec["f4"] or [])) and all(c_["held"] for c_ in (rec["f5"] or []))
            and all(c_["held"] for c_ in ce.values()))
        H = prob.hess(xe)
        rec["readouts"] = RUN75.end_readouts(F, Xe, X0, line, spec, nfield, E_line, rec, counts_H=H,
                                             rho09=float(rec.get("rho09", 0.3791)))
        if K != 0.0:
            rec["readouts"]["o10_plain"] = {tag: K * PL.q_change(F, Xe, X10_term, mult=m_, ng=g_)
                                            for tag, m_, g_ in (("3N", F.mult, 6), ("6N", 2 * F.mult, 6),
                                                                ("12N", 4 * F.mult, 6), ("3N_gauss12", F.mult, 12))}
        del H
        D = Xe - line
        rec["omega_out"] = omega_out(pg, D)
        rec["r_half"] = r_half(pg, D)
        rec["sigma"] = sigma_state(F, Xe, K)
        if line_sigma is not None:
            sg = sigma_state(F, Xe, K, line_norm=line_sigma["den"])
            rec["sigma_vs_line"] = dict(sigma=sg["sigma"], sigma_line=line_sigma["sigma"],
                                        diff=float(sg["sigma"] - line_sigma["sigma"]))
        p = o13(pg, Xe, line)
        prof = load_npz(out / "profiles.npz") if (out / "profiles.npz").exists() else {}
        prof.update({f"end_{k_}": np.asarray(v_) for k_, v_ in p.items()})
        save_npz(out / "profiles.npz", **prof)
        sec = KK.sections(pg, Xe, line)
        save_npz(out / "sections.npz", **{k_: np.asarray(v_) for k_, v_ in sec.items()})
    return rec


def _delta_nolog_of(prob):
    def f(x):
        m = prob.mute
        prob.mute = True
        try:
            return prob.delta(x)
        finally:
            prob.mute = m
    return f


def run_continuation(rid, out, kdir, cap_total=CAP_P1, steps=STATED_P1, root=None):
    """one continued run of part 1 (its id C_<M5.75's run id>); ALWAYS ends by writing out/result.json"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = rid[2:] if rid.startswith("C_") else rid
    res_ = STOPS[base][0]
    rec = dict(item=rid, stop=base, res=res_, role=STOPS[base][2], code_fault=False, started_epoch=time.time(),
               final=False, cap_total=int(cap_total))
    try:
        hrec, data = load_stop(base, root)
        rec["c17"] = hrec
        if data is None:
            rec.update(word="NOT RUN", final=True, reason=hrec["reason"])
            return rec
        car = check_carry75(res_, root)
        rec["carry75_sha"] = car
        if not car["ok"]:
            rec.update(word="NOT RUN", final=True, reason="M5.75's carry vectors: the sha256 differs from its summary")
            return rec
        setup = RUN75.setup_res(res_)
        L, line, pg, F = setup
        spec, st, prob = record_problem(base, setup=setup, root=root)
        prob.delta_nolog = _delta_nolog_of(prob)
        rec.update(spec=spec, E_line=F.E_line, nu0=st["nu0"], rho09=float(st["carry"]["rho09"]))
        x0 = np.asarray(data["x"], float)
        st0 = data["st"]
        r75 = data["result"]
        E_kick = float(F.delta_X(data["X0"]))
        c16 = read_json_safe(Path(kdir) / "items" / "controls" / "C-16.json", {}) or {}
        chk = start_checks(prob, pg, st, data, E_kick, another_build=bool(c16.get("another_build")))
        rec["start"] = dict(step_stored=st0["step"], r=st0["r"], r_start75=st0["r_start"],
                            E_run_start=st0["E_run_start"], dE_start=E_kick, dE_start_stored=r75.get("dE_start"),
                            word75=r75["word"], **chk)
        if chk["refused"]:
            rec.update(word="NOT RUN", final=True, reason="the continued run does not start: " + "; ".join(chk["refused"]))
            return rec
        reader = Reader(pg, F, line, F.delta_X, E_kick, 300, steps, out)
        reader_start = reader.read(pg.unpack(x0), 300)
        rec["at_300"] = reader_start
        rec["trail75"] = [(int(h_["step"]), float(h_.get("E_new") if h_.get("accepted") else h_["E"]))
                          for h_ in st0["history"] if "step" in h_]
        rec["offset"] = 300
        cap = int(cap_total) - 300
        res = continue_from(prob, x0, st0["r"], st0["E_run_start"], out / "state_C.npz", cap, reader)
        rec["stated"] = (res.get("state") or {}).get("o8")
        rec["line_sigma"] = sigma_state(F, line)
        rec = end_record(rec, res, prob, F, pg, line, data["X0"], res["x"], spec, st["nfield"], F.E_line, E_kick,
                         out, line_sigma=rec["line_sigma"])
        rec["Phi_300"] = float(E_kick - reader_start["Delta"])
        rec["Phi_c"] = float(reader_start["Delta"] - rec["Delta_end"])
        rec["omega_out_300"] = reader_start["omega_out"]
        rec["checks_held_every_75"] = r75.get("checks_held_every")
        if prob.flip is not None:
            rec["hashes"] = prob.hashes
        rec["final"] = True
    except LT.Cut as c:
        rec.update(word="CUT", reason=str(c.why), final=bool(c.why != "stopped by a signal"))
    except BaseException as e:  # noqa: BLE001  (a code fault: recorded, never decided here)
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        rec["identity"] = IDENTITY
        write_json(out / "result.json", rec)
    return rec


def stored_energy_at_stop(st0):
    """the energy M5.75's route held at its stop: the last step's accepted energy, or the energy before a rejected
    last step (a Newton entry's energy where the route ended inside its Newton steps)"""
    h = [h_ for h_ in (st0.get("history") or []) if "step" in h_]
    if not h:
        return None
    last = h[-1]
    if last.get("newton"):
        return float(last["E"])
    return float(last["E_new"] if last.get("accepted") else last["E"])


def start_checks(prob, pg, st, data, E_kick, another_build=False):
    """section 2's start, checked before the first continued step: the rebuilt kick equal to the stored X0, the saved
    state's x equal to the stored stop, the state outside the round-off rule's Newton steps (the continuation rule of
    section 2 starts a trust-region step), the origin Delta[X0] recomputed against the stored value, and the energy
    the route evaluates at the stop (its gradient call) equal to the bit to the energy M5.75's route held there (the
    print of the first step; a difference stops the run before it starts). On another library build (C-16 read
    so), the origin and the first energy are compared within C-16's bar, 1e-12 relative, and the record carries
    "another build" (the plan's row of C-16); the kick and the state stay equal to the bit (array reads, not
    arithmetic)"""
    bar = 1e-12 if another_build else 0.0

    def same(a, b):
        return a is not None and b is not None and abs(a - b) <= bar * abs(b)
    st0 = data["st"]
    refused = []
    X0_eq = bool(np.array_equal(st["X0"], data["X0"]))
    x_eq = bool(np.array_equal(pg.unpack(np.asarray(data["x"], float)), data["X"]))
    if not X0_eq:
        refused.append("the rebuilt kick differs from the stored X0")
    if not x_eq:
        refused.append("the saved state's x differs from the stored stop")
    if st0.get("newton") is not None:
        refused.append("the stored state lies inside the round-off rule's Newton steps")
    ds = (data.get("result") or {}).get("dE_start")
    if ds is None or not same(E_kick, float(ds)):
        refused.append("the origin Delta[X0] recomputed differs from the stored value")
    m = prob.mute
    prob.mute = True
    try:
        E_g = float(prob.delta_grad(np.asarray(data["x"], float))[0])
    finally:
        prob.mute = m
    E_s = stored_energy_at_stop(st0)
    if E_s is None or not same(E_g, E_s):
        refused.append("the energy at the stop by the route's gradient call differs from M5.75's held energy")
    return dict(X0_rebuilt_equal=X0_eq, x_equals_end=x_eq, newton_at_stop=st0.get("newton") is not None,
                E_first_grad_call=E_g, E_held_by_M575=E_s, first_energy_equal=bool(E_s is not None and E_g == E_s),
                another_build=bool(another_build), bar=bar, refused=refused)


def trail_of(rec):
    """the energies after each step from the kick: M5.75's trail to step 300, then the continuation's (s = 300 + k)"""
    t = list(rec.get("trail75") or [])
    off = int(rec.get("offset", 0))
    for h_ in ((rec.get("route") or {}).get("history") or []):
        if "step" not in h_:
            continue
        if h_.get("newton"):
            t.append((off + int(h_["step"]), float(h_["E"])))
        else:
            t.append((off + int(h_["step"]), float(h_["E_new"] if h_.get("accepted") else h_["E"])))
    return t


# ============================================================================= the wall at 12
def wall_grid():
    """grid A's 751 nodes, 16 more at its ratio (8 q^k), the wall at 12: 768 nodes"""
    rA = HX.grid_r("A")
    q = rA[-1] / rA[-2]
    extra = 8.0 * q ** np.arange(1, 17)
    return np.concatenate([rA, extra, [12.0]]), float(q)


def block_vectors(r, X10, cfg, nu=KK.NU, K=0.0, gm=PL.GM, rho09=None, sigma_band=-1e-5, lo=-1e3):
    """the block at nu of a solved line (the read's block, plus the term's block at that number), its values below
    sigma_band bisected by the read's code, inverse_vector (seed 7071) at the lowest value with pair-to-director
    content above 0.5 and at the lowest with pair-to-time content above 0.5"""
    hs = HX.local_hessians(X10, r, cfg)
    if K != 0.0:
        bm = HX.block_matrices_extra(hs, r, KK.ANTI, nu, True, PL.node_blocks(r, KK.ANTI, nu, True, K, gm))
    else:
        bm = HX.block_matrices(hs, r, KK.ANTI, nu, True)
    c_lo, s_lo, ok = HX._count(bm["D"], bm["C"], bm["G"], float(lo), 1)
    c_b, s_b, ok2 = HX._count(bm["D"], bm["C"], bm["G"], float(sigma_band), 1)
    if not (ok and ok2):
        raise FloatingPointError("a count met a value that is not finite")
    failed = []
    if s_lo or s_b:
        failed.append(f"a singular pivot in the count at {lo if s_lo else sigma_band}")
    if c_lo != 0:
        failed.append(f"values below the bracket's lower end {lo}")
    rho09 = float(rho09 if rho09 is not None else np.interp(0.9 * X10[-1, 1], X10[:, 1], r))
    vals = []
    for kk in range(1, c_b + 1):
        v, used, note = HX.bisect_value(bm, kk, lo, sigma_band, c_lo, c_b)
        cont = None
        if v is not None:
            z = HX.inverse_vector(bm, v, seed=KK.SEED_V)
            cont = HX.vector_content(bm, z, rho09)
        vals.append(dict(k=kk, value=v, note=note, counts=used, content=cont))
        if v is None:
            failed.append(f"the value k = {kk} below {sigma_band} not settled ({note})")
    pick = {}
    for which, grp in (("dir", "pair-director (a13, a23)"), ("time", "pair-time (a01, a02)")):
        for v in vals:
            if v["value"] is not None and (v["content"] or {}).get("f_E", {}).get(grp, 0.0) > 0.5:
                z = HX.inverse_vector(bm, v["value"], seed=KK.SEED_V)
                Z = np.zeros((len(r), 4), complex)
                Z[:z.shape[0]] = z
                pick[which] = dict(value=v["value"], k=v["k"], content=v["content"], Z=KK.sector_Z(Z, which))
                break
    if failed:
        pick = {}
    return dict(count_below=int(c_b), singular=bool(s_b), count_lo=int(c_lo), values=vals, pick=pick, rho09=rho09,
                failed=failed)


def carry_line(tag, r, X10, N, cfg, K=0.0, gm=PL.GM, E_solve=None, E_scale_line=None, out_dir=None, ref=None):
    """a line's carry on one rung (section 4 for the wall arm, section 9 for part 2): L1, L2, L5 (printed), L6, the
    vectors, L4, the pre-test (E4) and its lab-frame twin for K = 0; the vectors saved"""
    rec = dict(item=f"carry {tag}", tag=tag, nphi=N, K=float(K), checks={}, vectors={})
    line = KK.line_samples(X10, N)
    pg = KK.PG(r, N, cfg, line)
    F = EN.F1(pg, X10)
    E3N = F.E_line + (K * PL.q_abs(F, line) if K != 0.0 else 0.0)
    E1N = pg.energy(line, need_grad=False) + (K * PL.q_abs(F, line, mult=1) if K != 0.0 else 0.0)
    if E_solve is None:
        hsE = HX.local_hessians(X10, r, cfg, sel=HX.SEL_NONE, order=1)
        E_solve = HX.energy_G(r, hsE["e"])[0] + (K * PL.q1(r, X10, gm) if K != 0.0 else 0.0)
    rec["E_line"] = float(E3N)
    rec["checks"]["L1"] = dict(E_3N=E3N, E_solve=E_solve, rel=abs(E3N - E_solve) / abs(E_solve), bar=1e-13,
                               met=bool(abs(E3N - E_solve) <= 1e-13 * abs(E_solve)))
    rec["checks"]["L6"] = dict(E_3N=E3N, E_N=E1N, rel=abs(E3N - E1N) / abs(E1N), bar=1e-13,
                               met=bool(abs(E3N - E1N) <= 1e-13 * abs(E1N)))
    x_line = pg.pack(line)
    E, gN = F.delta_grad_X(line)
    g = pg.adj(gN)
    if K != 0.0:
        g = g + K * pg.adj(PL.q_change_grad(F, line, X10, gm)[1])
    ab = F.hessian(line)
    if K != 0.0:
        PL.add_band(pg, ab, K, gm)
    bv = block_vectors(r, X10, cfg, KK.NU, K, gm)
    rec["block"] = {k_: v_ for k_, v_ in bv.items() if k_ != "pick"}
    Zs = {}
    for which in ("dir", "time"):
        p = bv["pick"].get(which)
        vr = dict(found=p is not None)
        if p is not None:
            Zs[which] = p["Z"]
            vr.update(mu=float(p["value"]), k=p["k"], content=p["content"])
            if ref is not None and ref.get(which):
                vr["content_beside"] = ref[which]
            a2, lad = KK.amp_of(p["Z"], X10, RUN75.S_REC)
            vr.update(a=a2, ladder=lad, a_pre=[KK.amp_of(p["Z"], X10, s)[0] for s in RUN75.S_PRE])
            V = KK.kick_field(pg, p["Z"])
            xv = pg.pack(line + V) - x_line
            qv = float(xv @ EN.band_matvec(ab, xv) / (xv @ (pg.Gx * xv)))
            vr["L4"] = dict(quotient=qv, mu=vr["mu"], rel=abs(qv / vr["mu"] - 1.0), bar=1e-8,
                            met=bool(abs(qv / vr["mu"] - 1.0) <= 1e-8))
        rec["vectors"][which] = vr
    cnt, sing = RUN75.count_band(pg, ab, -1e-5)
    rec["checks"]["L5"] = dict(count=cnt, singular=sing, beside=(88, 136, 184), note="printed: no value is due",
                               met=bool(not sing))
    ab[pg.kd] += RUN75.PRECOND_SHIFT * pg.Gx
    c = EN.band_factor(ab, overwrite=True)
    del ab
    if c is None:
        rec["checks"]["L2"] = dict(met=False, reason="the factorization of H + 10 G failed")
    else:
        dec = 0.5 * float(g @ EN.band_solve(c, g))
        rec["checks"]["L2"] = dict(half_decrement=dec, over_E=dec / abs(E3N), bar=1e-24,
                                   met=bool(0.0 <= dec <= 1e-24 * abs(E3N)))
    del c
    for which in ("dir", "time"):
        vr = rec["vectors"][which]
        if not vr["found"]:
            continue
        V = KK.kick_field(pg, Zs[which])
        pre = []
        for s, a in zip(RUN75.S_PRE, vr["a_pre"]):
            dp = F.delta_X(line + a * V) + (K * PL.q_change(F, line + a * V, X10, gm=gm) if K != 0.0 else 0.0)
            dm = F.delta_X(line - a * V) + (K * PL.q_change(F, line - a * V, X10, gm=gm) if K != 0.0 else 0.0)
            pre.append(dict(s=s, a=a, dE_plus=dp, dE_minus=dm, odd=dp - dm, R=(dp + dm) / (vr["mu"] * a * a)))
        vr["pretest"] = dict(rows=pre, word=KK.word_pretest([p_["R"] for p_ in pre]))
        if K == 0.0:
            prm73 = C73.prm_of(cfg)
            amps = np.array(vr["a_pre"])
            g2 = C73.gnorm2(r, KK.ANTI, Zs[which])
            dEl = C73.lab_change(r, X10, prm73, KK.NU, KK.ANTI, Zs[which], np.concatenate([amps, -amps]))
            Rl = (dEl[:3] + dEl[3:]) / (vr["mu"] * g2 * amps ** 2)
            vr["pretest_lab"] = dict(R=Rl, word=KK.word_pretest(Rl))
    if out_dir is not None and Zs:
        save_npz(Path(out_dir) / "vectors.npz", r=r, X10=X10, **{f"Z_{k_}": v_ for k_, v_ in Zs.items()})
    rec["checks"]["block"] = dict(met=not bv["failed"], failed=bv["failed"])
    checks_ok = all(rec["checks"][k_]["met"] for k_ in ("L1", "L2", "L5", "L6", "block"))
    rec["missed"] = [k_ for k_ in ("L1", "L2", "L5", "L6") if not rec["checks"][k_]["met"]] + \
        [f"the block at 3/2: {f_}" for f_ in bv["failed"]]
    for which in ("dir", "time"):
        vr = rec["vectors"][which]
        vm = list(rec["missed"])
        if not vr["found"]:
            vm.append("no vector of this kind below -1e-5 at 3/2")
        else:
            if not vr["L4"]["met"]:
                vm.append("L4")
            if vr["pretest"]["word"] != "MET":
                vm.append("the pre-test")
        vr["missed"] = vm
        vr["carried"] = bool(checks_ok and not vm)
    rec["word"] = None if checks_ok else "NOT CARRIED"
    return rec


def wall_line_job(out, kdir):
    """the wall arm's line: M5.70's continuation unchanged on the wall-12 grid from the stored A line, then its carry
    on A24w12; ALWAYS ends by writing out/result.json"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(item="W12_line", code_fault=False, started_epoch=time.time(), final=False)
    try:
        L = KK.load_line("A")
        if not L["ok"]:
            rec.update(word="NOT CARRIED", final=True, reason="the stored profile's hash differs from its end file")
            return rec
        r12, q = wall_grid()
        X10 = np.concatenate([L["X10"], np.repeat(L["X10"][-1:], len(r12) - len(L["r"]), axis=0)])
        rec.update(nodes=len(r12), ratio=q, inside_equal=bool(np.array_equal(r12[:len(L["r"])], L["r"])))
        sol = PL.solve_line(r12, X10, CFG, 0.0, dec_bar=HX.DEC_BAR, stay_near=True)
        rec["solve"] = {k_: v_ for k_, v_ in sol.items() if k_ != "X10"}
        if sol["word"] != "SOLVED":
            rec.update(word="NOT CARRIED", final=True, reason=f"the wall-12 line was not continued: {sol['reason']}")
            return rec
        save_npz(out / "line.npz", r=r12, X10=sol["X10"])
        ref = {w_: (KK.stored_value(L["end"], w_) or {}).get("content") for w_ in ("dir", "time")}
        car = carry_line("A24w12", r12, sol["X10"], 24, CFG, 0.0, out_dir=out, ref=ref)
        rec["carry"] = car
        rec["line_sigma"] = sigma_state(EN.F1(KK.PG(r12, 24, CFG, KK.line_samples(sol["X10"], 24)), sol["X10"]),
                                        KK.line_samples(sol["X10"], 24))
        rec["word"] = car["word"]
        rec["final"] = True
    except LT.Cut as c:
        rec.update(word="CUT", reason=str(c.why), final=bool(c.why != "stopped by a signal"))
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        rec["identity"] = IDENTITY
        write_json(out / "result.json", rec)
    return rec


def run_wall(rid, out, kdir, cap_total=CAP_P1, steps1=RUN75.DS.O8_STEPS, steps2=STATED_P1, root=None, cap1=300):
    """one wall-arm run (W12_dir+ or W12_time+): the kick (E3) on its own vector with n at A24's amplitude; 300 steps
    under M5.75's rules, the state saved, then the continuation from that stop to the cap (section 2's rules)"""
    out, kdir = Path(out), Path(kdir)
    out.mkdir(parents=True, exist_ok=True)
    vec = "dir" if "dir" in rid else "time"
    rec = dict(item=rid, vec=vec, code_fault=False, started_epoch=time.time(), final=False, cap_total=int(cap_total))
    try:
        lr = read_json(kdir / "items" / "W12_line" / "result.json")
        car = lr.get("carry") or {}
        if lr.get("word") is not None or not (car.get("vectors") or {}).get(vec, {}).get("carried"):
            rec.update(word="NOT RUN", final=True, reason="the wall-12 line or its vector not carried")
            return rec
        z = load_npz(kdir / "items" / "W12_line" / "vectors.npz")
        r12, X10 = z["r"], z["X10"]
        line = KK.line_samples(X10, 24)
        pg = KK.PG(r12, 24, CFG, line)
        F = EN.F1(pg, X10, E_line_abs=None)
        car24 = read_json(Path(root or M575) / "items" / "carry_A24.json")
        a24 = car24["vectors"][vec]["a"]
        scale = RUN75.N_REL * a24 / car24["n_norm"][str(RUN75.SEED_N)]
        nfield = scale * RUN75.common_field(pg, RUN75.SEED_N)
        a = car["vectors"][vec]["a"]
        V = KK.kick_field(pg, z[f"Z_{vec}"])
        X0 = line + a * V + nfield
        Mb = RUN75.metric_band(F, line)
        x_line = pg.pack(line)
        nu0 = RUN75.mnorm(Mb, pg.pack(line + nfield) - x_line)
        w = RUN75.seed_w(pg, line, Mb, vec, False, nu0)
        prob = RUN75.RecordProblem(F, Mb, x_line, nu0, w)
        prob.delta_nolog = _delta_nolog_of(prob)
        E_kick = float(F.delta_X(X0))
        rec.update(a=a, n_scale=scale, nu0=nu0, E_line=F.E_line, dE_start=E_kick, rho09=rho09_of(r12, X10))
        x0 = pg.pack(X0)
        reader1 = Reader(pg, F, line, F.delta_X, E_kick, 0, tuple(steps1), out)
        keep = DS.O8_STEPS
        DS.O8_STEPS = tuple(steps1)
        try:
            res1 = DS.trust_region(prob, x0, out / "state_S1.npz", cap=int(cap1), tag="R1",
                                   on_step=lambda x_: reader1.read(pg.unpack(x_), _current_step(None, x_, reader1)))
        finally:
            DS.O8_STEPS = keep
        st1 = res1.get("state") or {}
        rec["stage1"] = dict(word=res1["word"], reason=res1.get("reason"), stated=st1.get("o8"),
                             history=st1.get("history"), accepted=st1.get("accepted"), r=st1.get("r"))
        rec["trail75"] = [(int(h_["step"]), float(h_.get("E_new") if h_.get("accepted") else h_["E"]))
                          for h_ in (st1.get("history") or []) if "step" in h_]
        rec["offset"] = 0
        if res1["word"] != "CAP SPENT":
            rec["stated"] = st1.get("o8")
            rec = end_record(rec, res1, prob, F, pg, line, X0, res1["x"], dict(vec=vec), nfield, F.E_line, E_kick,
                             out)
            rec["final"] = True
            return rec
        rec["offset"] = int(cap1)
        x1 = np.asarray(res1["x"], float)
        reader2 = Reader(pg, F, line, F.delta_X, E_kick, int(cap1), tuple(steps2), out)
        rec["at_300"] = reader2.read(pg.unpack(x1), int(cap1))
        rec["line_sigma"] = (read_json_safe(kdir / "items" / "W12_line" / "result.json") or {}).get("line_sigma")
        res2 = continue_from(prob, x1, st1["r"], st1["E_run_start"], out / "state_C.npz", int(cap_total) - int(cap1),
                             reader2)
        rec["stated"] = (res2.get("state") or {}).get("o8")
        rec = end_record(rec, res2, prob, F, pg, line, X0, res2["x"], dict(vec=vec), nfield, F.E_line, E_kick, out,
                         line_sigma=rec["line_sigma"])
        rec["Phi_300"] = float(E_kick - rec["at_300"]["Delta"])
        rec["Phi_c"] = float(rec["at_300"]["Delta"] - rec["Delta_end"])
        rec["omega_out_300"] = rec["at_300"]["omega_out"]
        rec["final"] = True
    except LT.Cut as c:
        rec.update(word="CUT", reason=str(c.why), final=bool(c.why != "stopped by a signal"))
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        rec["identity"] = IDENTITY
        write_json(out / "result.json", rec)
    return rec


# ============================================================================= part 2's problem and its runs
class TermProblem(RUN75.RecordProblem):
    """Delta_K of (G6): M5.75's (F1) against the line with the term plus K times the term's change; the band of (F2)
    plus K L; (F4) and (F5) with the term on both sides; the round-off and the scales by |E_line| (the stored line's
    energy on that grid)"""

    def __init__(self, F, Mb, x_line, nu0, w, K, X10_K, E_scale, gm=PL.GM, **kw):
        self.K, self.X10_K, self.gm = float(K), np.asarray(X10_K, float), gm
        self.E_scale = float(E_scale)

        def extra(x):
            X = F.pg.unpack(x)
            e, gN = PL.q_change_grad(F, X, self.X10_K, gm)
            return self.K * e, self.K * F.pg.adj(gN)
        super().__init__(F, Mb, x_line, nu0, w, extra=extra, **kw)
        self.E_line = float(E_scale)

    def hess(self, x):
        ab = self.F.hessian(self.pg.unpack(x))
        return PL.add_band(self.pg, ab, self.K, self.gm)

    def rho(self, x):
        return 1e-15 * abs(self.E_scale)

    def escale(self, x, E):
        return abs(self.E_scale)

    def _with_term(self, X, mult, ng):
        return self.F.delta_X(X, mult, gauss=ng) + self.K * PL.q_change(self.F, X, self.X10_K, mult=mult, ng=ng,
                                                                          gm=self.gm)

    def check_f4(self, x, E):
        X = self.pg.unpack(x)
        d1 = self._with_term(X, self.F.mult, 6) if E is None else E
        d2 = self._with_term(X, 2 * self.F.mult, 6)
        ratio = abs(d2 - d1) / (EN.F4_REL * abs(d1) + EN.F4_FLOOR * abs(self.E_scale))
        return dict(ratio=float(ratio), held=bool(ratio <= 1.0), d_nE=float(d1), d_2nE=float(d2))

    def check_f5(self, x, E):
        X = self.pg.unpack(x)
        d1 = self._with_term(X, self.F.mult, 6) if E is None else E
        d12 = self._with_term(X, self.F.mult, 12)
        ratio = abs(d12 - d1) / (EN.F5_REL * abs(d1) + EN.F5_FLOOR * abs(self.E_scale))
        return dict(ratio=float(ratio), held=bool(ratio <= 1.0), d_6=float(d1), d_12=float(d12))


def run_term_kick(rid, out, kdir, res, grid, K, Ktag, vec, cap=300, steps=STATED_P2, root=None):
    """one kick of part 2 on rung res at the coefficient K: the line with the term (its solve and carry), its vector
    at 3/2, (E3) with n at the amplitude (E3) fixes on A24 at that coefficient, R1 with Delta_K and M_K; ALWAYS ends by
    writing out/result.json"""
    out, kdir = Path(out), Path(kdir)
    out.mkdir(parents=True, exist_ok=True)
    rec = dict(item=rid, res=res, K=float(K), Ktag=Ktag, vec=vec, code_fault=False, started_epoch=time.time(),
               final=False, cap=int(cap))
    try:
        cdir = kdir / "items" / f"P2C_{res}_{Ktag}"
        cr = read_json(cdir / "result.json")
        if cr.get("word") is None and (cr.get("holds_at_3_2") or {}).get(vec):
            rec.update(word="THE LINE HOLDS AT 3/2", final=True, reason="no value below -1e-5 of this kind at 3/2")
            return rec
        if cr.get("word") is not None or not ((cr.get("carry") or {}).get("vectors") or {}).get(vec, {}).get("carried"):
            rec.update(word="NOT RUN", final=True, reason=f"the line with the term on {res} at {Ktag} or its vector "
                       f"not carried: {cr.get('word')} {cr.get('reason')}")
            return rec
        z = load_npz(cdir / "vectors.npz")
        r, X10K = z["r"], z["X10"]
        N = RUN75.RES[res][1]
        L = KK.load_line(grid)
        line_stored = KK.line_samples(L["X10"], N)
        lineK = KK.line_samples(X10K, N)
        pg = KK.PG(r, N, CFG, lineK)
        F = EN.F1(pg, X10K)
        E_scale = EN.F1(KK.PG(L["r"], N, CFG, line_stored), L["X10"]).E_line
        sA = read_json_safe(kdir / "items" / f"S2_A_{Ktag}" / "result.json")
        a24 = (((sA or {}).get("a24") or {}).get(vec) or {}).get("a")
        if a24 is None:
            rec.update(word="NOT RUN", final=True, reason=f"no amplitude of A24's vector at {Ktag} for n (E3)")
            return rec
        rA = HX.grid_r("A")
        pg24 = KK.PG(rA, 24, CFG, KK.line_samples(np.zeros((len(rA), 10)), 24))
        n24 = float(np.sqrt(pg24.gnorm2(RUN75.common_field(pg24, RUN75.SEED_N))))
        scale = RUN75.N_REL * a24 / n24
        nfield = scale * RUN75.common_field(pg, RUN75.SEED_N)
        a = cr["carry"]["vectors"][vec]["a"]
        V = KK.kick_field(pg, z[f"Z_{vec}"])
        X0 = lineK + a * V + nfield
        Mb = F.hessian(lineK)
        PL.add_band(pg, Mb, K)
        Mb[pg.kd] += RUN75.PRECOND_SHIFT * pg.Gx
        if EN.band_factor(EN.band_copy(Mb), overwrite=True) is None:
            rec.update(word="NOT CARRIED", final=True, reason="the metric M_K = H_line,K + 10 G does not factorize")
            return rec
        x_line = pg.pack(lineK)
        nu0 = RUN75.mnorm(Mb, pg.pack(lineK + nfield) - x_line)
        w = RUN75.seed_w(pg, lineK, Mb, vec, False, nu0)
        prob = TermProblem(F, Mb, x_line, nu0, w, K, X10K, E_scale)
        prob.delta_nolog = _delta_nolog_of(prob)
        E_kick = float(prob.delta_nolog(pg.pack(X0)))
        E_lineK = float(cr["carry"]["E_line"])
        rec.update(a=a, n_scale=scale, nu0=nu0, E_line=E_scale, E_line_K=E_lineK, dE_start=E_kick,
                   rho09=rho09_of(r, X10K))
        if not E_kick < 0.0:
            rec.update(word="NOT A DESCENT START", final=True)
            return rec
        reader = Reader(pg, F, lineK, lambda X_: prob._with_term(X_, F.mult, 6), E_kick, 0, steps, out, K=K)
        keep = DS.O8_STEPS
        DS.O8_STEPS = tuple(steps)
        try:
            res1 = DS.trust_region(prob, pg.pack(X0), out / "state_R1.npz", cap=int(cap), tag="R1",
                                   on_step=lambda x_: reader.read(pg.unpack(x_), _current_step(None, x_, reader)))
        finally:
            DS.O8_STEPS = keep
        rec["stated"] = (res1.get("state") or {}).get("o8")
        rec = end_record(rec, res1, prob, F, pg, lineK, X0, res1["x"], dict(vec=vec), nfield, E_scale, E_kick, out,
                         K=K, X10_term=X10K, line_sigma=cr.get("sigma"))
        if rec.get("word") == "ENDPOINT":
            rec["o18_end"] = o18_endpoint(F, pg, pg.unpack(res1["x"]), K)
        rec["final"] = True
    except LT.Cut as c:
        rec.update(word="CUT", reason=str(c.why), final=bool(c.why != "stopped by a signal"))
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        rec["identity"] = IDENTITY
        write_json(out / "result.json", rec)
    return rec


def o18_endpoint(F, pg, Xe, K, cfg=CFG):
    """O18 at an endpoint: r_c of the angle average of the half-gap, S_fit, S, S_tail, B"""
    r = pg.r
    delta = float(cfg["delta"])
    e_el = PL.element_energies(F, Xe, K)
    u = np.mean(Xe[:, :, 1], axis=1)
    core = PL.core_radius(r, u)
    S_fit = PL.slope_fit(r, e_el)[0]
    S_tail = PL.s_tail(r, K, delta, float(cfg["H"]), PL.stiffness_k(cfg, K))
    E_abs = float(np.sum(e_el))
    return dict(core=core, S_fit=S_fit, S=PL.s_closed(K, delta), S_tail=S_tail,
                S_fit_over_S_tail=(S_fit / S_tail if S_tail else None), E_end_abs=E_abs,
                B=PL.core_energy(E_abs, K, delta, float(r[-1]), core["rc"]))


def rho09_of(r, X10):
    """the radius where the half-gap reaches 0.9 of its wall value (the core of M5.74's readouts)"""
    u = np.asarray(X10[:, 1], float)
    i = int(np.argmax(u >= 0.9 * u[-1]))
    return float(r[i - 1] + (0.9 * u[-1] - u[i - 1]) * (r[i] - r[i - 1]) / (u[i] - u[i - 1])) if i > 0 else float(r[0])


def read_json_safe(p, default=None):
    try:
        return read_json(p)
    except Exception:  # noqa: BLE001
        return default


def json_dumps(d):
    return json.dumps(KK.jsonable(d))
