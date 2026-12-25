"""M13.7 maintainer recomputation: the gates of the frozen plan, read from the raw records with a reader of our own.

Written by an AI agent for the maintainers' review of pull request #843. It shares no code with the author's
`m13_7_replay.py`: the estimator, the fits, the receiver observables, the linear reference of the nonlinear residual
and the verdict rule are written here from sections 3 and 4 of `tasks/m13_7_task_details.md`.

Inputs: the two raw records of `vantasnerdan/emergence@0768eb8a`, folder `data/m13_7` (their SHA-256 is checked
against the pull request's receipt), and optionally the pull request's `m13_7_summary.json` for a comparison.
Reads JSON, writes one JSON file when `--out` is given, runs nothing of the author's.

    python3 m13_7_maintainer_recompute.py --full m13_7_results.json --g5 m13_7_g5_results.json \
        [--summary ../data/m13_7_summary.json] [--out ../data/m13_7_maintainer_recompute.json] [--selftest]

What it cannot recompute, because the records hold no series for it, is listed under `taken_as_stored` in the output:
the energy, source-work, Gauss, boundary-plane, eta, defect and E4 scalars, the packet impedance and speed of A2, and
the audit's flags. `--selftest` changes the records in memory in six ways and requires the verdict to change each time.
"""
import argparse
import copy
import hashlib
import json
import math
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal.windows import tukey

SHA = {"full": "c9ad9b8639a626ec2dba56a3d735b62258b24f3259713fcfc407eda77d8a0dc4",
       "g5": "8b16f007135f2c312623cce6d7ccbb5bc8337c4fd3d231dd1ee7a75c3787ae4f"}
# reference values of the plan (section 3) and of the maintainers' own continuum dipole solution (spectral, N = 128)
M1_FACE, M1_BULK, GAP_WARPED, GAP_FLAT = 0.55178, 0.85920, 3.51946, 0.370726
M_PI = 1.510498
# the maintainers' own continuum reference for G1 (d): the massless mode of the plan's dipole pulse on the periodic box,
# exact in time and spectral in space on 128^3 points (on 96^3: 0.9639346, 0.9904481, 1.7321551), computed before the runs
OWN_DIPOLE = {"E_over_B_r1": 0.9639683, "E_over_B_r2": 0.9904506, "peak_delay": 1.7323582}
# the same solution with the fourth-order and sixth-order derivative on the grids of the runs: what a correct solver of the
# massless mode reads, predicted at the review of the plan (E/B at r1, E/B at r2, peak delay)
OWN_PREDICTION = {"R1_A1_py": (0.9811389, 0.9716370, 1.8298735), "R1_A1_pz": (0.9811389, 0.9716370, 1.8298735),
                  "R2_A1_py": (0.9632494, 0.9892951, 1.7891560), "R2_A1_pz": (0.9632494, 0.9892951, 1.7891560),
                  "G5_A1_py": (0.9449143, 1.0058230, 1.7463269)}
GATE1, GATE2 = (1.0, 4.5), (2.5, 6.2)
DT_SPEC = 0.05


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def grid_ok(t, t0, dt, n):
    t = np.asarray(t, float)
    return len(t) == n and np.all(np.isfinite(t)) and np.max(np.abs(t - (t0 + dt*np.arange(n)))) < 1e-9


def series(d):
    re = np.asarray(d["re"], float)
    im = np.asarray(d["im"], float) if d.get("im") is not None else None
    return re if im is None else re + 1j*im


def estimate(t, u, band):
    """Section 3 of the plan: Tukey 0.2, 8x zero padding, peak in the band, SNR against the median over the band,
    then a bounded minimum of the weighted variable-projection residual within 16 padded bins."""
    w = tukey(len(t), 0.2)
    comps = [u.real, u.imag] if np.iscomplexobj(u) else [u]
    nfft = 8*len(t)
    om = 2*np.pi*np.fft.rfftfreq(nfft, DT_SPEC)
    spec = sum(np.abs(np.fft.rfft(w*c, nfft))**2 for c in comps)
    inb = (om >= band[0]) & (om <= band[1])
    i0 = int(np.argmax(np.where(inb, spec, -1.0)))
    med = float(np.median(spec[inb]))
    snr = float(spec[i0]/med) if med > 0 else float("inf")
    dpad = 2*np.pi/(nfft*DT_SPEC)

    def resid(o):
        a = np.column_stack([np.cos(o*t), np.sin(o*t)])*w[:, None]
        r = 0.0
        for c in comps:
            coef = np.linalg.lstsq(a, w*c, rcond=None)[0]
            r += float(np.sum((w*c - a@coef)**2))
        return r
    lo, hi = max(band[0], om[i0] - 16*dpad), min(band[1], om[i0] + 16*dpad)
    res = minimize_scalar(resid, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    edge = bool(min(res.x - lo, hi - res.x) < 1e-6 or i0 in (np.flatnonzero(inb)[0], np.flatnonzero(inb)[-1]))
    return float(res.x), snr, edge


def one_tone_residual(t, u, omega):
    """Share of the windowed power of the record that one tone at omega, with the plan's window, leaves unexplained."""
    w = tukey(len(t), 0.2)
    a = np.column_stack([np.cos(omega*t), np.sin(omega*t)])*w[:, None]
    y = w*np.real(u)
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    return float(np.sum((y - a@coef)**2)/np.sum(y**2))


def modal(run, key, modes, t_start, band, box):
    t = np.asarray(run["spec_times"], float)
    sel = t >= t_start - 1e-9
    out = {}
    for m in modes:
        u = series(run[key][str(m)])
        if not np.all(np.isfinite(u)):
            return None
        w, snr, edge = estimate(t[sel], u[sel], band)
        out[m] = {"k": 2*np.pi*m/box, "omega": w, "snr": snr, "edge": edge}
    return out


def fit(freq, train, held):
    k2 = np.array([freq[m]["k"]**2 for m in train])
    w2 = np.array([freq[m]["omega"]**2 for m in train])
    c2, m2 = np.polyfit(k2, w2, 1)
    ho = max(abs(freq[m]["omega"] - math.sqrt(max(c2*freq[m]["k"]**2 + m2, 0.0)))/freq[m]["omega"] for m in held)
    return {"c2": float(c2), "m2": float(m2), "held_out": float(ho),
            "snr_min": float(min(freq[m]["snr"] for m in list(train) + list(held))),
            "edge": bool(any(freq[m]["edge"] for m in list(train) + list(held)))}


def rel_rms(freq, modes, model):
    return float(np.sqrt(np.mean([((freq[m]["omega"] - model(freq[m]["k"]))/freq[m]["omega"])**2 for m in modes])))


def peak_time(t, a):
    p = int(np.argmax(a))
    if 0 < p < len(a) - 1:
        y0, y1, y2 = a[p-1], a[p], a[p+1]
        return float(t[p] + 0.5*(y0 - y2)/(y0 - 2*y1 + y2)*(t[1] - t[0])), p, False
    return float(t[p]), p, True


def a1_observables(run):
    t = np.asarray(run["times_rec"], float)
    o = {"grid_ok": bool(grid_ok(t, 0.0, 0.02, 351))}
    rms = lambda x: float(np.sqrt(np.mean(np.asarray(x, float)**2)))
    tp = []
    for tag, gate in (("r1", GATE1), ("r2", GATE2)):
        tr = run[f"{tag}_tr"]
        m = (t >= gate[0] - 1e-9) & (t <= gate[1] + 1e-9)
        g = {k: np.asarray(v, float)[m] for k, v in tr.items()}
        o[f"finite_{tag}"] = bool(all(np.all(np.isfinite(v)) for v in g.values()))
        o[f"E_over_B_{tag}"] = rms(g["E_co"])/rms(g["B_co"])
        o[f"cross_{tag}"] = rms(g["E_cross"])/rms(g["E_co"])
        o[f"long_{tag}"] = rms(g["E_long"])/rms(g["E_co"])
        o[f"axial_over_eq_{tag}"] = rms(g["E_ax"])/rms(g["E_co"])
        tpk, p, at_edge = peak_time(t[m], np.abs(g["E_co"]))
        o[f"t_peak_{tag}"] = tpk
        o[f"peak_at_gate_edge_{tag}"] = at_edge
        tp.append(tpk)
        if tag == "r2":
            o["poynting_at_peak"] = float(g["S_x"][p]/g["S_mag"][p])
            # the stored flux against E_co x B_co: for a wave leaving along +x the two agree in sign
            o["sign_Eco_Bco_at_peak"] = float(np.sign(g["E_co"][p]*g["B_co"][p]))
    o["peak_delay"] = tp[1] - tp[0]
    o["cross_pol"] = max(o["cross_r1"], o["cross_r2"])
    o["long_leak"] = max(o["long_r1"], o["long_r2"])
    return o


def a1_errors(o, ref):
    return {"imp_r1": (o["E_over_B_r1"] - ref["E_over_B_r1"])/ref["E_over_B_r1"],
            "imp_r2": (o["E_over_B_r2"] - ref["E_over_B_r2"])/ref["E_over_B_r2"],
            "delay": (o["peak_delay"] - ref["peak_delay"])/ref["peak_delay"]}


def b1_seed_modes(n, box, eps):
    """Fourier modes m = 0..7 along x (k_y = k_z = 0) of the seed of section 2 of the plan, on the run's own grid:
    of the tangent field theta_1 (the linearized seed) and of pi_1 = theta_1 sin|theta|/|theta| (the seed itself)."""
    h = box/n
    x = -box/2 + h*np.arange(n)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    g = lambda cx, cy, cz: np.exp(-((X - cx)**2 + (Y - cy)**2 + (Z - cz)**2)/(2*0.60**2))
    th = eps*np.stack([g(0, 0, 0), 0.8*g(0.3, -0.2, 0.1), 0.7*g(-0.2, 0.3, -0.2)])
    nrm = np.sqrt((th**2).sum(0))
    sinc = np.where(nrm > 1e-300, np.sin(nrm)/np.where(nrm > 1e-300, nrm, 1.0), 1.0)
    modes = lambda f: np.fft.fft(f.mean(axis=(1, 2)))[:8]/n
    return modes(th[0])/eps, modes(th[0]*sinc)/eps


def b1_residuals(run):
    """r(eps) of gate G3 against three linear references, all with the Delta_4 symbol and the RK4 step of the run:
    'gauss'  = started from the linearized seed theta_1/eps (what the stored lin_resid_norm uses);
    'seed'   = started from the seed itself, pi_1(0)/eps computed here on the run's grid;
    'sample' = started from the run's own first sample.
    A linear equation of motion gives exactly zero against 'seed' and 'sample', and not against 'gauss'."""
    n, box, dt, eps, mpi = int(run["N"]), float(run["L"]), float(run["dt"]), float(run["eps"]), float(run["m_pi"])
    h = box/n
    t = np.asarray(run["spec_times"], float)
    u = np.array([series(run["pi1_modes"][str(m)]) for m in range(8)])/eps
    y = np.sin(np.pi*np.arange(8)/n)**2
    w = np.sqrt(mpi**2 + (4/h**2)*y*(1 + y/3))
    z = 1j*w*dt
    amp = 1 + z + z**2/2 + z**3/6 + z**4/24
    steps = np.rint(t/dt).astype(int)
    prop = np.real(amp[:, None]**steps[None, :])
    lin_gauss, lin_seed = b1_seed_modes(n, box, eps)
    # the records store pi_1 modes in the author's Fourier convention: fix sign and phase from the first sample
    conv = u[:, 0]/lin_seed
    out = {"convention_factor_spread": float(np.max(np.abs(conv - conv[0]))/abs(conv[0])),
           "first_sample_vs_own_seed": float(np.linalg.norm(u[:, 0] - conv[0]*lin_seed)/np.linalg.norm(lin_seed))}
    den = np.sqrt(np.sum(np.abs(conv[0]*lin_gauss[:, None]*prop)**2))
    for name, start in (("gauss", conv[0]*lin_gauss), ("seed", conv[0]*lin_seed), ("sample", u[:, 0])):
        out[f"r_{name}"] = float(np.sqrt(np.sum(np.abs(u - start[:, None]*prop)**2))/den)
    out["r_gauss_first_sample_only"] = float(np.linalg.norm(u[:, 0] - conv[0]*lin_gauss)/np.linalg.norm(lin_gauss))
    return out


def side(val, lim, centre=0.0):
    d = val - centre
    return "pass" if abs(d) < lim else ("high" if d > 0 else "low")


def evaluate(full, g5):
    """All gates and both verdicts from the two records (as parsed JSON)."""
    res = {}
    R, G = full["runs"], g5["runs"]
    ref = full["continuum_dipole_ref"]
    res["runs_present"] = {"primary": sorted(R), "audit": sorted(G)}

    # ---- time grids, every run
    grids = {}
    for name, r in list(R.items()) + [("G5_" + k, v) for k, v in G.items()]:
        grids[name] = bool(grid_ok(r["times_rec"], 0.0, 0.02, 351)) if "times_rec" in r else bool(grid_ok(r["spec_times"], 0.0, 0.05, 481))
    res["time_grids_ok"] = grids

    # ---- scalars that no series in the records lets us recompute
    keys = ("all_finite", "energy_drift_post", "work_balance_rel", "gauss_rel_max", "early_bdry_frac_t5", "energy_drift",
            "eta_max", "H_defect_max", "E4_frac_0", "pkt_impedance", "pkt_speed", "native_numerics_ok", "iim_max_res")
    res["audit_flags_taken_as_stored"] = {"equation_to_code_fidelity": g5.get("equation_to_code_fidelity"),
                                          "issues": g5.get("equation_to_code_audit", {}).get("issues")}
    res["taken_as_stored"] = {name: {k: r[k] for k in keys if k in r} for name, r in list(R.items()) + [("G5_" + k, v) for k, v in G.items()]}
    S = res["taken_as_stored"]

    # ---- Part A1
    A1 = {n: a1_observables(R[n]) for n in ("R1_A1_py", "R1_A1_pz", "R2_A1_py", "R2_A1_pz")}
    A1["G5_A1_py"] = a1_observables(G["A1_py"])
    for n in A1:
        A1[n]["err_vs_stored_ref"] = a1_errors(A1[n], ref)
    own = OWN_DIPOLE
    for n in A1:
        A1[n]["err_vs_own_ref"] = a1_errors(A1[n], own)
        p = OWN_PREDICTION[n]
        A1[n]["rel_diff_from_own_prediction"] = {"E_over_B_r1": A1[n]["E_over_B_r1"]/p[0] - 1, "E_over_B_r2": A1[n]["E_over_B_r2"]/p[1] - 1,
                                                 "peak_delay": A1[n]["peak_delay"]/p[2] - 1}
    res["dipole_reference"] = {"stored": {k: ref[k] for k in own}, "own": own,
                               "rel_diff": {k: (ref[k] - own[k])/own[k] for k in own}}
    res["A1"] = A1

    # ---- Part A2
    A2 = {}
    for n, r in [(k, R[k]) for k in ("R1_A2_face", "R2_A2_face", "R1_A2_bulk", "R2_A2_bulk")] + [("G5_A2_face", G["A2_face"]), ("G5_A2_bulk", G["A2_bulk"])]:
        e = {}
        f0 = modal(r, "q0_modes", range(1, 9), 1.0, (0.05, 10.0), float(r["Lx"]))
        e["q0"] = fit(f0, range(1, 7), (7, 8))
        e["wrong_speed_rms"] = rel_rms(f0, (7, 8), lambda k: 0.85*k)
        t = np.asarray(r["spec_times"], float)
        sel = t >= 1.0 - 1e-9
        w, snr, edge = estimate(t[sel], series(r["q1_k0"])[sel], (0.1, 3.0))
        e["m1"], e["m1_snr"], e["m1_edge"] = w, snr, edge
        e["m1_rms"] = float(np.sqrt(np.mean(np.abs(series(r["q1_k0"])[sel])**2)))
        e["m1_one_tone_residual"] = one_tone_residual(t[sel], series(r["q1_k0"])[sel], w)
        if "hid_k0" in r:      # the hidden-face trace that G2 (c) names as corroboration; no limit is set on it
            h = series(r["hid_k0"])[sel]
            h = h - h.mean()
            wh, sh, _ = estimate(t[sel], h, (0.1, 3.0))
            nfft = 8*int(sel.sum())
            om = 2*np.pi*np.fft.rfftfreq(nfft, DT_SPEC)
            spec = np.abs(np.fft.rfft(tukey(int(sel.sum()), 0.2)*np.real(h), nfft))**2
            inb = (om >= 0.1) & (om <= 3.0)
            e["hidden_face"] = {"spectrum_peak": float(om[int(np.argmax(np.where(inb, spec, -1.0)))]), "omega": wh, "snr": sh,
                                "one_tone_residual": one_tone_residual(t[sel], h, wh)}
        if "face_modes" in r:
            ff = modal(r, "face_modes", range(1, 9), 1.0, (0.05, 10.0), float(r["Lx"]))
            e["visible_face"] = fit(ff, range(1, 7), (7, 8)) if ff else None
        A2[n] = e
    res["A2"] = A2

    # ---- Part B1
    B1 = {}
    for n, r in [(k, R[k]) for k in ("R1_B1_eps", "R1_B1_half", "R2_B1_eps", "R2_B1_half", "R1_B1_m0", "R1_B1_m2")] + [("G5_B1_half", G["B1_half"])]:
        f = modal(r, "pi1_modes", range(0, 8), 0.0, (0.1, 10.0), float(r["L"]))
        train = range(1, 6) if n.endswith("m0") else range(0, 6)
        e = {"fit": fit(f, train, (6, 7))}
        mref = float(r["m_pi"])
        e["m_pi_of_record"] = mref
        if n.endswith("half") and not n.startswith("G5"):
            e["wrong_speed_rms"] = rel_rms(f, (6, 7), lambda k: math.sqrt(0.85**2*k*k + M_PI**2))
            e["nonrel_rms"] = rel_rms(f, (6, 7), lambda k: M_PI + k*k/(2*M_PI))
        if n.endswith(("eps", "half")) and not n.startswith("G5"):
            e["residual"] = b1_residuals(r)
            e["stored_lin_resid_norm"] = r.get("lin_resid_norm")
        B1[n] = e
    for g in ("R1", "R2"):
        for name in ("gauss", "seed", "sample"):
            B1[f"{g}_ratio_{name}"] = B1[f"{g}_B1_half"]["residual"][f"r_{name}"]/B1[f"{g}_B1_eps"]["residual"][f"r_{name}"]
    res["B1"] = B1

    # ---- Part B2
    B2 = {}
    for n, r in [(k, R[k]) for k in ("R1_B2_warped", "R2_B2_warped", "R1_B2_flat", "R2_B2_flat")] + [("G5_B2_warped", G["B2_warped"])]:
        modes = [int(m) for m in r["dir1_modes"]]
        f = modal(r, "dir1_modes", modes, 0.0, (0.1, 3.0), float(r["Lx"]))
        e = {"fit": fit(f, range(0, 6), (6, 7)), "modes_saved": modes}
        gap = GAP_FLAT if n.endswith("flat") else GAP_WARPED
        e["gap_rel_err"] = abs(e["fit"]["m2"] - gap)/gap
        if n == "R2_B2_warped":
            m = math.sqrt(GAP_WARPED)
            e["wrong_speed_rms"] = rel_rms(f, (6, 7), lambda k: math.sqrt(0.85**2*k*k + GAP_WARPED))
            e["nonrel_rms_m9_10"] = rel_rms(f, (9, 10), lambda k: m + k*k/(2*m))
            e["snr_m9_10"] = [f[9]["snr"], f[10]["snr"]]
        B2[n] = e
    res["B2"] = B2

    # ---- gates, as the plan words them (section 3)
    lim = lambda cond: bool(cond)
    g = {}
    a1_num = lambda s, d=1e-5, w=1e-4: s["all_finite"] is True and abs(s["energy_drift_post"]) < d and abs(s["work_balance_rel"]) < w
    g["G1_numerics_all_A1"] = lim(all(a1_num(S[n]) and abs(S[n]["gauss_rel_max"]) < 1e-6 and abs(S[n]["early_bdry_frac_t5"]) < 1e-4 and A1[n]["grid_ok"]
                                      and A1[n]["finite_r1"] and A1[n]["finite_r2"] for n in ("R1_A1_py", "R1_A1_pz", "R2_A1_py", "R2_A1_pz")))
    r2 = [A1["R2_A1_py"], A1["R2_A1_pz"]]
    use = "err_vs_stored_ref"
    g["G1_a_cross_pol"] = lim(all(o["cross_pol"] < 1e-6 for o in r2))
    g["G1_b_long_leak"] = lim(all(o["long_leak"] < 1e-3 for o in r2))
    g["G1_c_poynting"] = lim(all(o["poynting_at_peak"] > 0.999 for o in r2))
    g["G1_d_impedance_3pct"] = lim(all(abs(o[use]["imp_r1"]) < 0.03 and abs(o[use]["imp_r2"]) < 0.03 for o in r2))
    g["G1_d_delay_5pct"] = lim(all(abs(o[use]["delay"]) < 0.05 for o in r2))
    res["not_a_registered_gate"] = {}
    res["not_a_registered_gate"]["G1_d_against_own_reference"] = lim(all(abs(o["err_vs_own_ref"]["imp_r1"]) < 0.03 and abs(o["err_vs_own_ref"]["imp_r2"]) < 0.03
                                                   and abs(o["err_vs_own_ref"]["delay"]) < 0.05 for o in r2))
    g["G2_numerics_all_A2"] = lim(all(a1_num(S[n], 1e-6, 1e-5) and grids[n] for n in ("R1_A2_face", "R2_A2_face", "R1_A2_bulk", "R2_A2_bulk")))
    f2 = A2["R2_A2_face"]
    g["G2_a_packet_stored"] = lim(abs(S["R2_A2_face"]["pkt_impedance"] - 1) < 1e-3 and abs(S["R2_A2_face"]["pkt_speed"] - 1) < 2e-3)
    g["G2_b_photon"] = lim(abs(f2["q0"]["c2"] - 1) < 2e-3 and abs(f2["q0"]["m2"]) < 2e-3 and f2["q0"]["held_out"] < 2e-3)
    g["G2_c_m1_face_bulk"] = lim(abs(f2["m1"] - M1_FACE)/M1_FACE < 5e-3 and abs(A2["R2_A2_bulk"]["m1"] - M1_BULK)/M1_BULK < 5e-3)
    g["SNR_A2"] = lim(all(A2[n]["q0"]["snr_min"] >= 100 and A2[n]["m1_snr"] >= 50 and not A2[n]["q0"]["edge"] and not A2[n]["m1_edge"]
                          for n in ("R1_A2_face", "R2_A2_face", "R1_A2_bulk", "R2_A2_bulk")))
    dec = lambda e1, e2: bool(e2 < e1 or (e1 < 5e-4 and e2 < 5e-4))
    pairs = {}
    for arm in ("A1_py", "A1_pz"):
        for q in ("imp_r1", "imp_r2", "delay"):
            pairs[f"{arm}_{q}"] = (abs(A1[f"R1_{arm}"][use][q]), abs(A1[f"R2_{arm}"][use][q]))
    pairs["A2_face_c2"] = (abs(A2["R1_A2_face"]["q0"]["c2"] - 1), abs(f2["q0"]["c2"] - 1))
    pairs["A2_face_m1"] = (abs(A2["R1_A2_face"]["m1"] - M1_FACE), abs(f2["m1"] - M1_FACE))
    pairs["A2_bulk_m1"] = (abs(A2["R1_A2_bulk"]["m1"] - M1_BULK), abs(A2["R2_A2_bulk"]["m1"] - M1_BULK))
    res["refinement_row29"] = {k: {"R1": v[0], "R2": v[1], "ok": dec(*v)} for k, v in pairs.items()}
    g["G4A_refinement"] = lim(all(v["ok"] for v in res["refinement_row29"].values()))
    g["G4A_wrong_speed"] = lim(f2["wrong_speed_rms"] >= 0.04)

    b1runs = ("R1_B1_eps", "R1_B1_half", "R2_B1_eps", "R2_B1_half", "R1_B1_m0", "R1_B1_m2")
    g["G3_numerics_all_B1"] = lim(all(S[n]["all_finite"] is True and abs(S[n]["energy_drift"]) < 1e-6 and 0 <= S[n]["eta_max"] < 1e-3
                                      and 0 <= S[n]["H_defect_max"] < 1e-8 and S[n]["E4_frac_0"] > 1e-7 and grids[n] for n in b1runs)
                                  and S["R1_B1_eps"]["E4_frac_0"] > 1e-6 and S["R2_B1_eps"]["E4_frac_0"] > 1e-6)
    h2 = B1["R2_B1_half"]["fit"]
    g["G3_fit"] = lim(abs(h2["c2"] - 1) < 5e-3 and abs(h2["m2"] - M_PI**2)/M_PI**2 < 5e-3 and h2["held_out"] < 2e-3)
    g["G3_ratio_as_run"] = lim(0.15 <= B1["R2_ratio_gauss"] <= 0.35)
    m0, m2 = B1["R1_B1_m0"]["fit"], B1["R1_B1_m2"]["fit"]
    g["G3_mutations"] = lim(abs(m0["m2"]) < 5e-3 and abs(m0["c2"] - 1) < 5e-3 and abs(m2["m2"] - (2*M_PI)**2)/(2*M_PI)**2 < 5e-3 and abs(m2["c2"] - 1) < 5e-3)
    g["SNR_B1"] = lim(all(B1[n]["fit"]["snr_min"] >= 100 and not B1[n]["fit"]["edge"] for n in b1runs))
    w2 = B2["R2_B2_warped"]
    g["G4B_drift_R2_B2_warped"] = lim(abs(S["R2_B2_warped"]["energy_drift"]) < 1e-6)
    g["G4B_fit"] = lim(abs(w2["fit"]["c2"] - 1) < 2e-3 and w2["gap_rel_err"] < 5e-3 and w2["fit"]["held_out"] < 2e-3)
    g["G4B_flat"] = lim(B2["R2_B2_flat"]["gap_rel_err"] < 5e-3)
    pr = {"B1_half_c2": (abs(B1["R1_B1_half"]["fit"]["c2"] - 1), abs(h2["c2"] - 1)),
          "B1_half_m2": (abs(B1["R1_B1_half"]["fit"]["m2"] - M_PI**2)/M_PI**2, abs(h2["m2"] - M_PI**2)/M_PI**2),
          "B2_warped_c2": (abs(B2["R1_B2_warped"]["fit"]["c2"] - 1), abs(w2["fit"]["c2"] - 1)),
          "B2_warped_m2": (B2["R1_B2_warped"]["gap_rel_err"], w2["gap_rel_err"])}
    res["refinement_row30"] = {k: {"R1": v[0], "R2": v[1], "ok": dec(*v)} for k, v in pr.items()}
    g["G4B_refinement"] = lim(all(v["ok"] for v in res["refinement_row30"].values()))
    g["G4B_wrong_models"] = lim(min(B1["R2_B1_half"]["wrong_speed_rms"], B1["R2_B1_half"]["nonrel_rms"], w2["wrong_speed_rms"], w2["nonrel_rms_m9_10"]) >= 0.04)
    g["SNR_B2"] = lim(all(B2[n]["fit"]["snr_min"] >= 50 and not B2[n]["fit"]["edge"] for n in ("R1_B2_warped", "R2_B2_warped", "R1_B2_flat", "R2_B2_flat"))
                      and min(w2["snr_m9_10"]) >= 50)
    # not a limit of the plan: the drift of the other three B2 runs, shown so that both readings can be seen
    res["B2_drift_all_runs"] = {n: S[n]["energy_drift"] for n in ("R1_B2_warped", "R2_B2_warped", "R1_B2_flat", "R2_B2_flat")}

    # ---- G5: the audit meets each limit itself, and falls on the primary's side of the primary's limit
    ga = A1["G5_A1_py"]
    eq = g5.get("equation_to_code_audit", {})
    g["G5_equation_review_stored"] = lim(g5.get("equation_to_code_fidelity") is True and eq.get("equation_to_code_fidelity") is True and eq.get("issues") == [])
    g["G5_A_numerics_stored"] = lim(all(S[n].get("native_numerics_ok") is True and S[n]["all_finite"] is True for n in ("G5_A1_py", "G5_A2_face", "G5_A2_bulk")))
    g["G5_A1"] = lim(ga["cross_pol"] < 1e-6 and ga["long_leak"] < 1e-3 and ga["poynting_at_peak"] > 0.999
                     and abs(ga[use]["imp_r1"]) < 0.03 and abs(ga[use]["imp_r2"]) < 0.03 and abs(ga[use]["delay"]) < 0.05)
    gf, gb = A2["G5_A2_face"], A2["G5_A2_bulk"]
    g["G5_A2"] = lim(abs(S["G5_A2_face"]["pkt_impedance"] - 1) < 5e-3 and abs(gf["q0"]["c2"] - 1) < 5e-3 and abs(gf["q0"]["m2"]) < 5e-3
                     and abs(gf["m1"] - M1_FACE)/M1_FACE < 5e-3 and abs(gb["m1"] - M1_BULK)/M1_BULK < 5e-3)
    g["G5_B_numerics_stored"] = lim(all(S[n].get("native_numerics_ok") is True and S[n]["all_finite"] is True for n in ("G5_B1_half", "G5_B2_warped")))
    gh, gw = B1["G5_B1_half"]["fit"], B2["G5_B2_warped"]
    g["G5_B"] = lim(abs(gh["c2"] - 1) < 5e-3 and abs(gh["m2"] - M_PI**2)/M_PI**2 < 5e-3 and abs(gw["fit"]["c2"] - 1) < 5e-3 and gw["gap_rel_err"] < 5e-3)
    p2 = A1["R2_A1_py"]
    sides = {"imp_r1": (side(ga[use]["imp_r1"], 0.03), side(p2[use]["imp_r1"], 0.03)),
             "imp_r2": (side(ga[use]["imp_r2"], 0.03), side(p2[use]["imp_r2"], 0.03)),
             "delay": (side(ga[use]["delay"], 0.05), side(p2[use]["delay"], 0.05)),
             "pkt_impedance": (side(S["G5_A2_face"]["pkt_impedance"], 1e-3, 1), side(S["R2_A2_face"]["pkt_impedance"], 1e-3, 1)),
             "photon_c2": (side(gf["q0"]["c2"], 2e-3, 1), side(f2["q0"]["c2"], 2e-3, 1)),
             "photon_m2": (side(gf["q0"]["m2"], 2e-3), side(f2["q0"]["m2"], 2e-3)),
             "m1_face": (side(gf["m1"]/M1_FACE, 5e-3, 1), side(f2["m1"]/M1_FACE, 5e-3, 1)),
             "m1_bulk": (side(gb["m1"]/M1_BULK, 5e-3, 1), side(A2["R2_A2_bulk"]["m1"]/M1_BULK, 5e-3, 1)),
             "B1_c2": (side(gh["c2"], 5e-3, 1), side(h2["c2"], 5e-3, 1)),
             "B1_m2": (side(gh["m2"]/M_PI**2, 5e-3, 1), side(h2["m2"]/M_PI**2, 5e-3, 1)),
             "B2_c2": (side(gw["fit"]["c2"], 2e-3, 1), side(w2["fit"]["c2"], 2e-3, 1)),
             "B2_m2": (side(gw["fit"]["m2"]/GAP_WARPED, 5e-3, 1), side(w2["fit"]["m2"]/GAP_WARPED, 5e-3, 1))}
    res["audit_side_of_limit"] = {k: {"audit_R1": v[0], "primary_R2": v[1], "same": v[0] == v[1]} for k, v in sides.items()}
    rowA = ("imp_r1", "imp_r2", "delay", "pkt_impedance", "photon_c2", "photon_m2", "m1_face", "m1_bulk")
    g["G5_A_sides"] = lim(all(res["audit_side_of_limit"][k]["same"] for k in rowA))
    g["G5_B_sides"] = lim(all(v["same"] for k, v in res["audit_side_of_limit"].items() if k not in rowA))
    res["gates"] = g

    # ---- verdict, section 4 of the plan, top to bottom
    def verdict(numerics, audit, physical):
        if not all(g[k] for k in numerics):
            return "INCONCLUSIVE, NUMERICS", [k for k in numerics if not g[k]]
        if not all(g[k] for k in audit):
            return "AUDIT CONFLICT, UNRESOLVED", [k for k in audit if not g[k]]
        if all(g[k] for k in physical):
            return "PASSES ON P282 BENCHMARK", []
        return "HONEST NEGATIVE / GATE MISS", [k for k in physical if not g[k]]
    v29 = verdict(("G1_numerics_all_A1", "G2_numerics_all_A2", "SNR_A2", "G4A_wrong_speed", "G4A_refinement", "G1_a_cross_pol", "G1_b_long_leak"),
                  ("G5_equation_review_stored", "G5_A_numerics_stored", "G5_A1", "G5_A2", "G5_A_sides"),
                  ("G1_c_poynting", "G1_d_impedance_3pct", "G1_d_delay_5pct", "G2_a_packet_stored", "G2_b_photon", "G2_c_m1_face_bulk"))
    v30 = verdict(("G3_numerics_all_B1", "SNR_B1", "SNR_B2", "G4B_drift_R2_B2_warped", "G4B_wrong_models", "G4B_refinement"),
                  ("G5_equation_review_stored", "G5_B_numerics_stored", "G5_B", "G5_B_sides"),
                  ("G3_fit", "G3_ratio_as_run", "G3_mutations", "G4B_fit", "G4B_flat"))
    res["verdicts"] = {"row29": v29[0], "row29_missed": v29[1], "row30": v30[0], "row30_missed": v30[1]}
    wide = all(abs(x) < 1e-6 for x in res["B2_drift_all_runs"].values())
    res["verdicts"]["row30_if_the_drift_limit_covered_all_four_B2_runs"] = v30[0] if wide else "INCONCLUSIVE, NUMERICS"

    res["_parts"] = (A1, A2, B1, B2, use)
    return res


PASS = "PASSES ON P282 BENCHMARK"
MUTATIONS = (
    ("drift of R2_B2_warped set to 2e-6", "row30", "INCONCLUSIVE, NUMERICS"),
    ("held-out mode 7 of R2_A2_face replaced by mode 6", "row29", "HONEST NEGATIVE / GATE MISS"),
    ("the audit's massive level of A2_face replaced by the bulk one", "row29", "AUDIT CONFLICT, UNRESOLVED"),
    ("modes 5 and 6 of R2_B1_half exchanged", "row30", "INCONCLUSIVE, NUMERICS"),
    ("cross-polarization of R2_A1_py set to 1e-3 of the main field", "row29", "INCONCLUSIVE, NUMERICS"),
    ("R2_B2_warped modes replaced by those of R2_B2_flat", "row30", "INCONCLUSIVE, NUMERICS"),
)


def mutate(i, full, g5):
    f, g = copy.deepcopy(full), copy.deepcopy(g5)
    R, G = f["runs"], g["runs"]
    if i == 0:
        R["R2_B2_warped"]["energy_drift"] = 2e-6
    elif i == 1:
        R["R2_A2_face"]["q0_modes"]["7"] = copy.deepcopy(R["R2_A2_face"]["q0_modes"]["6"])
    elif i == 2:
        G["A2_face"]["q1_k0"] = copy.deepcopy(G["A2_bulk"]["q1_k0"])
    elif i == 3:
        m = R["R2_B1_half"]["pi1_modes"]
        m["5"], m["6"] = m["6"], m["5"]
    elif i == 4:
        for tag in ("r1_tr", "r2_tr"):
            R["R2_A1_py"][tag]["E_cross"] = [1e-3*x for x in R["R2_A1_py"][tag]["E_co"]]
    elif i == 5:
        R["R2_B2_warped"]["dir1_modes"] = copy.deepcopy(R["R2_B2_flat"]["dir1_modes"])
    return f, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--g5", required=True)
    ap.add_argument("--summary")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    hashes = {"full": sha256(a.full), "g5": sha256(a.g5)}
    ok = {k: hashes[k] == SHA[k] for k in SHA}
    if not all(ok.values()):
        print("STOP: a raw record does not have the hash of the receipt", hashes)
        return 2
    full, g5 = json.load(open(a.full)), json.load(open(a.g5))
    res = {"task": "M13.7", "what": "maintainer recomputation of the gates from the raw records, by an AI agent's own reader",
           "raw_sha256_equal_to_receipt": ok}
    res.update(evaluate(full, g5))
    A1, A2, B1, B2, use = res.pop("_parts")
    b1runs = ("R1_B1_eps", "R1_B1_half", "R2_B1_eps", "R2_B1_half", "R1_B1_m0", "R1_B1_m2")
    if a.selftest:
        st = []
        clean = res["verdicts"]["row29"] == PASS and res["verdicts"]["row30"] == PASS
        for i, (label, row, expected) in enumerate(MUTATIONS):
            v = evaluate(*mutate(i, full, g5))["verdicts"]
            st.append({"mutation": label, "row": row, "verdict": v[row], "missed": v[row + "_missed"], "expected": expected,
                       "as_expected": v[row] == expected})
        res["selftest"] = {"unchanged_records_pass_both_rows": clean, "mutations": st}
        if not (clean and all(x["as_expected"] for x in st)):
            print("SELFTEST FAILED", clean, [x for x in st if not x["as_expected"]])
            return 3

    # ---- comparison with the pull request's summary
    if a.summary:
        sm = json.load(open(a.summary))
        cmp_ = []
        def add(label, mine, theirs):
            if theirs is None:
                return
            cmp_.append((label, mine, theirs, abs(mine - theirs)/max(abs(theirs), 1e-300)))
        pr_s, g5_s = sm.get("primary_run_scalars", {}), sm.get("g5_run_scalars", {})
        for n, o in A1.items():
            src = g5_s.get("A1_py") if n.startswith("G5") else pr_s.get(n)
            if not src:
                continue
            for mine, key in (("E_over_B_r1", "E_over_B_r1"), ("E_over_B_r2", "E_over_B_r2"), ("peak_delay", "peak_delay"), ("t_peak_r1", "t_peak_r1"),
                              ("t_peak_r2", "t_peak_r2"), ("poynting_at_peak", "poynting_align"), ("axial_over_eq_r1", "axial_over_eq_rms_r1"),
                              ("axial_over_eq_r2", "axial_over_eq_rms_r2")):
                add(f"{n}.{key}", o[mine], src.get(key))
            add(f"{n}.imp_rel_err_r1", abs(o[use]["imp_r1"]), src.get("imp_rel_err_r1"))
            add(f"{n}.imp_rel_err_r2", abs(o[use]["imp_r2"]), src.get("imp_rel_err_r2"))
            add(f"{n}.delay_rel_err", abs(o[use]["delay"]), src.get("delay_rel_err"))
        for n in b1runs:
            if "residual" in B1[n]:
                add(f"{n}.lin_resid_norm", B1[n]["residual"]["r_gauss"], pr_s.get(n, {}).get("lin_resid_norm"))
        series_cmp = cmp_
        cmp_ = []
        m29, m30, rf = sm.get("row29_replayed_metrics", {}), sm.get("row30_replayed_metrics", {}), sm.get("refinement_r1_vs_r2", {})
        f2, gf, gb = A2["R2_A2_face"], A2["G5_A2_face"], A2["G5_A2_bulk"]
        for label, mine, theirs in (
                ("R2_A2_c2", f2["q0"]["c2"], m29.get("R2_A2_c2")), ("R2_A2_m2", f2["q0"]["m2"], m29.get("R2_A2_m2")),
                ("R2_m1_face", f2["m1"], m29.get("R2_m1_face")), ("R2_m1_bulk", A2["R2_A2_bulk"]["m1"], m29.get("R2_m1_bulk")),
                ("G5_A2_c2", gf["q0"]["c2"], m29.get("G5_A2_c2")), ("G5_A2_m2", gf["q0"]["m2"], m29.get("G5_A2_m2")),
                ("G5_m1_face", gf["m1"], m29.get("G5_m1_face")), ("G5_m1_bulk", gb["m1"], m29.get("G5_m1_bulk")),
                ("wrong_rms_a", f2["wrong_speed_rms"], m29.get("wrong_rms_a")),
                ("R2_B1_c2", B1["R2_B1_half"]["fit"]["c2"], m30.get("R2_B1_c2")), ("R2_B1_m2", B1["R2_B1_half"]["fit"]["m2"], m30.get("R2_B1_m2")),
                ("R1_B1_m0_m2", B1["R1_B1_m0"]["fit"]["m2"], m30.get("R1_B1_m0_m2")), ("R1_B1_m0_c2", B1["R1_B1_m0"]["fit"]["c2"], m30.get("R1_B1_m0_c2")),
                ("R1_B1_m2_m2", B1["R1_B1_m2"]["fit"]["m2"], m30.get("R1_B1_m2_m2")), ("R1_B1_m2_c2", B1["R1_B1_m2"]["fit"]["c2"], m30.get("R1_B1_m2_c2")),
                ("nl_ratio", B1["R2_ratio_gauss"], m30.get("nl_ratio")),
                ("R2_B2_c2", B2["R2_B2_warped"]["fit"]["c2"], m30.get("R2_B2_c2")), ("R2_B2_m2", B2["R2_B2_warped"]["fit"]["m2"], m30.get("R2_B2_m2")),
                ("R2_B2_flat_m2", B2["R2_B2_flat"]["fit"]["m2"], m30.get("R2_B2_flat_m2")),
                ("G5_B1_c2", B1["G5_B1_half"]["fit"]["c2"], m30.get("G5_B1_c2")), ("G5_B1_m2", B1["G5_B1_half"]["fit"]["m2"], m30.get("G5_B1_m2")),
                ("G5_B2_c2", B2["G5_B2_warped"]["fit"]["c2"], m30.get("G5_B2_c2")), ("G5_B2_m2", B2["G5_B2_warped"]["fit"]["m2"], m30.get("G5_B2_m2")),
                ("b1_c85", B1["R2_B1_half"]["wrong_speed_rms"], m30.get("wrong_rms", {}).get("b1_c85")), ("b1_nr", B1["R2_B1_half"]["nonrel_rms"], m30.get("wrong_rms", {}).get("b1_nr")),
                ("b2_c85", B2["R2_B2_warped"]["wrong_speed_rms"], m30.get("wrong_rms", {}).get("b2_c85")), ("b2_nr", B2["R2_B2_warped"]["nonrel_rms_m9_10"], m30.get("wrong_rms", {}).get("b2_nr")),
                ("R1_A2_face_c2", A2["R1_A2_face"]["q0"]["c2"], rf.get("R1_A2_face_c2")), ("R1_A2_face_m1", A2["R1_A2_face"]["m1"], rf.get("R1_A2_face_m1")),
                ("R1_A2_bulk_m1", A2["R1_A2_bulk"]["m1"], rf.get("R1_A2_bulk_m1")),
                ("R1_B1_half_c2", B1["R1_B1_half"]["fit"]["c2"], rf.get("R1_B1_half_c2")), ("R1_B1_half_m2", B1["R1_B1_half"]["fit"]["m2"], rf.get("R1_B1_half_m2")),
                ("R1_B2_warped_c2", B2["R1_B2_warped"]["fit"]["c2"], rf.get("R1_B2_warped_c2")), ("R1_B2_warped_m2", B2["R1_B2_warped"]["fit"]["m2"], rf.get("R1_B2_warped_m2"))):
            add(label, mine, theirs)
        fit_cmp = cmp_
        cmp_ = []
        for label, mine, theirs in (("R2_A2_max_holdout_rel", f2["q0"]["held_out"], m29.get("R2_A2_max_holdout_rel")),
                                    ("R2_B1_max_holdout_rel", B1["R2_B1_half"]["fit"]["held_out"], m30.get("R2_B1_max_holdout_rel")),
                                    ("R2_B2_max_holdout_rel", B2["R2_B2_warped"]["fit"]["held_out"], m30.get("R2_B2_max_holdout_rel"))):
            add(label, mine, theirs)
        big = lambda c: {"values_compared": len(c), "largest_relative_difference": max(x[3] for x in c), "worst": max(c, key=lambda x: x[3])[0]}
        res["summary_comparison"] = {"receiver_readings_and_residual_norms": big(series_cmp), "frequencies_fits_controls": big(fit_cmp),
                                     "gated_held_out_errors": {x[0]: {"ours": x[1], "summary": x[2]} for x in cmp_}}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2, sort_keys=True)
            f.write("\n")
    json.dump({k: res[k] for k in ("raw_sha256_equal_to_receipt", "gates", "verdicts", "B2_drift_all_runs", "summary_comparison", "selftest") if k in res}, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
