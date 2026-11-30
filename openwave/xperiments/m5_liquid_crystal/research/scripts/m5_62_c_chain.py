"""M5.62 part C: one chain (plan: tasks/m5_59_task_details.md, §§ 2, 3 and 5).

  python3 -I m5_62_c_chain.py NAME            run the chain NAME of the row files (resumes from its checkpoint)
  python3 -I m5_62_c_chain.py NAME --extend   extend an ended chain once by 20000 measured sweeps (stage 1b)

A chain: the start (cold: z = e_1, theta = 0; hot: Haar lines or uniform angles from a NumPy generator on the
seed), 10000 thermalization sweeps of which the first 5000 tune the step (every 100 sweeps eps *= exp(a - 0.5),
clipped), then 20000 measured sweeps on the frozen kernel. R1 and R2 every sweep, R3 every 10, R4 every 100.
The compiled kernel draws from its own xoshiro256** generator seeded with the same integer; its state is saved
with the checkpoint, so a resume or an extension continues the stream.

Outputs: the checkpoint (field, generator, step, series) in the part's local folder, kept after the end for an
extension; the series in data/m5_62_c_chains/NAME.npz; the end file NAME.json with the end word of § 5.
At every 100-sweep boundary the stop flag of the launcher (environment variable M5_62_STOP_FLAG) is read; when it
is raised the state is saved and the end file says CAPPED.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_c_lattice as LT  # noqa: E402
import m5_62_c_reads as RD  # noqa: E402

CKPT = RD.CK / "ckpt"
EXT_SWEEPS = 20000
CKPT_EVERY_S = 300.0


def find_row(name, rows=None):
    for f in ((Path(rows),) if rows else (RD.ROWS_FILE, RD.GEN_FILE)):
        if f.exists():
            for r in json.loads(f.read_text())["chains"]:
                if r["name"] == name:
                    return r
    raise KeyError(name)


def stop_raised():
    flag = os.environ.get("M5_62_STOP_FLAG")
    return bool(flag and os.path.exists(flag))


def atomic_savez(path, **kw):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def atomic_json(path, d):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=1) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--extend", action="store_true")
    ap.add_argument("--rows", default=None, help="a row file other than the run's (smokes and failing inputs)")
    ap.add_argument("--out", default=None, help="an output folder other than the run's (smokes and failing inputs)")
    a = ap.parse_args()
    row = find_row(a.name, a.rows)
    run(row, a.extend, a.out)


def run(row, extend=False, out=None):
    name, kind, L = row["name"], row["kind"], int(row["L"])
    mode = int(row.get("mode", 0))
    nobranch = int(row.get("nobranch", 0))
    ckd, endd, chd, logd = (CKPT, RD.ENDS, RD.CHAINS, RD.CK / "logs") if out is None else (Path(out),) * 4
    for p in (ckd, endd, chd, logd):
        p.mkdir(parents=True, exist_ok=True)
    ck = ckd / f"{name}.ckpt.npz"
    endf = endd / f"{name}.json"
    logf = open(logd / f"{name}.chainlog", "a")

    def log(msg):
        logf.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
        logf.flush()

    T = LT.lattice(L)
    V = T["V"]
    dims = T["dims"]
    therm, meas = int(row["therm"]), int(row["meas"])
    if extend:
        prev = json.loads(endf.read_text())
        assert prev.get("finished") and prev["end"] in ("DRIFTING", "SHORT") and not prev.get("extended"), \
            "extension needs an ended, unextended DRIFTING or SHORT chain"
        meas_total = meas + EXT_SWEEPS
    else:
        meas_total = meas
    total = therm + meas_total
    n10, n100 = (meas_total + 9) // 10, (meas_total + 99) // 100

    if ck.exists():
        d = np.load(ck, allow_pickle=False)
        st = {k: d[k] for k in d.files}
        sweep = int(st["sweep"])
        eps = float(st["eps"])
        rng = st["rng"].astype(np.uint64)
        field = st["field"]
        ser = {k[2:]: st[k] for k in st if k.startswith("s_")}
        acc_tot = int(st["acc_tot"])
        ntune = int(st["ntune"])
        tune_log = list(st["tune_log"])
        therm_trace = list(map(tuple, st["therm_trace"])) if len(st["therm_trace"]) else []
        log(f"resume at sweep {sweep} (target {total})")
    else:
        assert not extend
        sweep = 0
        eps = 0.3 if kind == "cp3" else 1.0
        rng = LT.seed_state(row["seed"])
        g = np.random.default_rng(row["seed"])
        if kind == "cp3":
            if row["start"] == "cold":
                field = np.zeros((V, 4), np.complex128)
                field[:, 0] = 1.0
            else:
                field = LT.haar(g, V)
        else:
            nL = T["link_site"].shape[0]
            field = np.zeros(nL) if row["start"] == "cold" else g.uniform(-np.pi, np.pi, nL)
        ser = {}
        acc_tot = 0
        ntune = 0
        tune_log = []
        therm_trace = []
        log(f"start {row['start']} seed {row['seed']}")
    # the series arrays, grown to the target
    spec = dict(rho=(meas_total,), rho_or=(meas_total, 4), cosf=(meas_total,), acc=(meas_total,),
                Bt=(n10, 12, 3), lterm=(n10,), W=(n100, 6))
    if kind == "cp3":
        spec.update(om2=(meas_total,), om=(meas_total,))
    for k, shp in spec.items():
        dt = np.complex128 if k == "Bt" else np.float64
        new = np.zeros(shp, dt)
        if k in ser:
            old = ser[k]
            new[:old.shape[0]] = old
        ser[k] = new

    args = LT.cp3_args(T) if kind == "cp3" else LT.u1_args(T)
    if kind == "cp3":
        bf, mm, w, c0 = float(row["bf"]), float(row["mm"]), float(row["w"]), float(row["c0"])
        caches = list(LT.init_caches(field, *args[:5]))
    else:
        beta, kappa = float(row["beta"]), float(row["kappa"])
    clip = (0.01, 2.0) if kind == "cp3" else (0.01, np.pi)
    nunits = V if kind == "cp3" else T["link_site"].shape[0]

    guard = None
    try:
        sys.path.insert(0, os.path.expanduser("~/Library/Application Support/UPSSentinel"))
        import ups_guard
        ups_guard.register()
        guard = ups_guard
    except Exception as e:  # noqa: BLE001
        log(f"no power guard: {e}")

    def save():
        kw = dict(sweep=sweep, eps=eps, rng=rng, field=field, acc_tot=acc_tot, ntune=ntune,
                  tune_log=np.array(tune_log, float), therm_trace=np.array(therm_trace, float).reshape(-1, 4))
        for k, v in ser.items():
            kw["s_" + k] = v
        atomic_savez(ck, **kw)

    t_last = time.time()
    acc_win = 0
    while sweep < total:
        if kind == "cp3":
            acc = LT.cp3_sweep(field, *caches, *args, bf, mm, w, c0, eps, rng, mode)
        else:
            acc = LT.u1_link_update(field, *args, beta, kappa, eps, rng, mode)
        acc_tot += acc
        acc_win += acc
        sweep += 1
        if sweep <= 5000 and sweep % 100 == 0:
            a_ = acc_win / (100.0 * nunits)
            eps = float(np.clip(eps * np.exp(a_ - 0.5), *clip))
            tune_log.append((sweep, a_, eps))
            ntune += 1
        if sweep % 100 == 0:
            acc_win = 0
        m = sweep - therm - 1  # index of this sweep among the measured ones
        if kind == "cp3":
            pf, cq, pc = caches[2], caches[5], caches[4]
        if m >= 0 or sweep % 100 == 0:
            if kind == "u1":
                pf, pn, pc, cq = LT.u1_flux(field, T["plaq_links"], T["plaq_sign"], T["cube_plaqs"], T["cube_sign"], nobranch)
            rho, rho_or = RD.charge_read(cq, T["cube_orient"])
            cosf = float(pc.mean())
            if kind == "cp3":
                om2, om = RD.order_read(field, L ** 3, 2 * L)
            else:
                om2 = om = float("nan")
        if m < 0:
            if sweep % 100 == 0:
                therm_trace.append((sweep, rho, cosf, om2))
        else:
            ser["rho"][m] = rho
            ser["rho_or"][m] = rho_or
            ser["cosf"][m] = cosf
            ser["acc"][m] = acc / nunits
            if kind == "cp3":
                ser["om2"][m] = om2
                ser["om"][m] = om
            if m % 10 == 0:
                ser["Bt"][m // 10] = RD.static_ft(pf, L)
                if kind == "cp3":
                    ser["lterm"][m // 10] = float(np.mean((caches[1] - c0) ** 2))
            if m % 100 == 0:
                ser["W"][m // 100] = RD.sector_read(pf, dims)
        if sweep % 100 == 0 and sweep < total:
            if stop_raised():
                save()
                atomic_json(endf, dict(name=name, finished=False, end="CAPPED", sweep=sweep, target=total,
                                       extended=bool(extend), reason="stop flag of the launcher (wall cap)"))
                log(f"stop flag at sweep {sweep}: state saved, CAPPED")
                return
            if guard is not None:
                try:
                    if guard.wrap_up():
                        save()
                        log("power warning: state saved, exit 75")
                        sys.exit(75)
                except SystemExit:
                    raise
                except Exception:  # noqa: BLE001
                    pass
            if time.time() - t_last >= CKPT_EVERY_S:
                save()
                t_last = time.time()
                log(f"checkpoint at sweep {sweep}")
    # the end
    save()
    rec = dict(name=name, finished=True, kind=kind, L=L, start=row["start"], seed=row["seed"], sweeps=sweep,
               measured=meas_total, extended=bool(extend), eps=eps, acceptance_measured=float(ser["acc"].mean()),
               acceptance_all=acc_tot / (nunits * sweep), units_updated=int(nunits) * int(sweep))
    if kind == "cp3":
        ok, dev = LT.cache_check(field, T, tuple(caches), bf, mm, w, c0)
        rec["cache_check"] = dict(ok=ok, **dev)
    else:
        ok = True
    tmp = chd / f"{name}.tmp.npz"
    np.savez(tmp, **ser, therm_trace=np.array(therm_trace, float).reshape(-1, 4), tune_log=np.array(tune_log, float))
    os.replace(tmp, chd / f"{name}.npz")
    word, trapped, rep, sec = RD.end_word(ser, kind, L)
    if not ok:
        word = "FAILED"
        rec["failed_reason"] = "cache mismatch against the full recomputation"
    rec.update(end=word, trapped=trapped, sector=sec, series=rep)
    if extend:
        rec["pre_extension"] = {k: prev[k] for k in ("end", "trapped", "sector") if k in prev}
    atomic_json(endf, rec)
    log(f"end {word}{' TRAPPED' if trapped else ''} sweep {sweep}")


if __name__ == "__main__":
    main()
