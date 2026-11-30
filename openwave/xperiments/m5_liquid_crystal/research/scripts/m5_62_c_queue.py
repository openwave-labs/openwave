"""M5.62 part C: the row file, the queue, and the generation of stages 1b and 2 (plan: tasks/m5_59_task_details.md,
§§ 5 and 11).

  python3 -I m5_62_c_queue.py --write-rows          the row file of stages 0 and 1 (every chain and its seed)
  python3 -I m5_62_c_queue.py --submit 0            queue stage 0 (and the failing inputs of C8 to C11)
  python3 -I m5_62_c_queue.py --submit 1            queue stage 1, point by point in index order (L = 8 before L = 6)
  python3 -I m5_62_c_queue.py --gen-1b              stage 1b from the stage-1 end files (extensions, replacements)
  python3 -I m5_62_c_queue.py --gen-2 a|b|c|d       stage 2 from the final stage-1 words
  python3 -I m5_62_c_queue.py --counts              the update counts queued against the cap of § 11

Seeds: 10^8 + 10^6 s + 10^3 p + 10 l + c (s = 0 stage 0, 1 stages 1 and 1b, 2 stage 2; l = 0, 1, 2 for L = 6, 8, 10;
c = 0, 1 cold, 2, 3 hot, 4, 5 replacement hot). Jobs go to the launcher of M5.62 as part C; names sort the queue.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import m5_62_c_reads as RD  # noqa: E402

THERM, MEAS, EXT = 10000, 20000, 20000
CAP_CP3 = 1.2e11
CAP_U1 = 1.2e11
LIDX = {6: 0, 8: 1, 10: 2}
U1_ROWS = [(0.5, 0.0), (0.9, 0.0), (1.1, 0.0), (1.5, 0.0), (4.0, 0.0), (1.5, 8.0)]
U1_EXTRA_HOT = {(1.5, 0.0), (4.0, 0.0), (1.5, 8.0)}
MU = [3.8, 2.6, 1.4]
BF = [0.5, 1.0, 2.0, 4.0]
WW = [1.0, 4.0]
C0 = [0.25, 0.5]
POOL = RD.CK.parent / "pool" / "submit.py"
PY = sys.executable
REPO = RD.R.parents[3]


def seed(s, p, L, c):
    return 10 ** 8 + 10 ** 6 * s + 10 ** 3 * p + 10 * LIDX[L] + c


def units(kind, L, sweeps):
    V = 2 * L * L ** 3
    return (V if kind == "cp3" else 4 * V) * sweeps


def start_of(c):
    return "cold" if c in (0, 1) else "hot"


def stage1_points():
    pts = []
    for mm in MU:
        for bf in BF:
            for w in WW:
                for c0 in C0:
                    pts.append(dict(p=len(pts), mm=mm, bf=bf, w=w, c0=c0))
    return pts


def chain(name, kind, stage, p, L, c, s, **cpl):
    r = dict(name=name, kind=kind, stage=stage, p=p, L=L, c=c, start=start_of(c), seed=seed(s, p, L, c),
             therm=THERM, meas=MEAS)
    r.update(cpl)
    r["units"] = units(kind, L, THERM + MEAS)
    return r


def write_rows():
    ch = []
    for i, (beta, kappa) in enumerate(U1_ROWS):
        p = 900 + i
        for L in (8, 6):
            cs = [0, 1, 2, 3] + ([4, 5] if (beta, kappa) in U1_EXTRA_HOT else [])
            for c in cs:
                ch.append(chain(f"0_{p}_u1_L{L}_c{c}", "u1", "0", p, L, c, 0, beta=beta, kappa=kappa,
                                row=f"U(1) beta={beta} kappa={kappa}"))
    for i, (row, cpl) in enumerate((("C11", dict(bf=0.0, mm=0.0, w=0.0, c0=0.0)),
                                    ("aligning", dict(bf=0.0, mm=0.0, w=20.0, c0=1.0)))):
        p = 906 + i
        for L in (8, 6):
            for c in range(4):
                ch.append(chain(f"0_{p}_cp3_L{L}_c{c}", "cp3", "0", p, L, c, 0, row=row, **cpl))
    # the failing inputs of C8 to C11 (one cold chain each at L = 6; outside the numbering of § 5)
    fails = [(990, "u1", dict(beta=0.5, kappa=0.0, mode=2), "C8 failing input: the sign of Delta S reversed"),
             (991, "u1", dict(beta=4.0, kappa=0.0, mode=2), "C9 failing input: the sign of Delta S reversed"),
             (992, "u1", dict(beta=0.9, kappa=0.0, nobranch=1), "C10 failing input: fluxes without the branch"),
             (993, "cp3", dict(bf=0.0, mm=0.0, w=0.0, c0=0.0, mode=1), "C11 failing input: the drift proposal")]
    for p, kind, cpl, row in fails:
        for c in (0, 2):
            ch.append(chain(f"0_{p}_{kind}_L6_c{c}", kind, "0f", p, 6, c, 0, row=row, **cpl))
    for pt in stage1_points():
        for L in (8, 6):
            for c in range(4):
                ch.append(chain(f"1_{pt['p']:03d}_L{L}_c{c}", "cp3", "1", pt["p"], L, c, 1,
                                bf=pt["bf"], mm=pt["mm"], w=pt["w"], c0=pt["c0"]))
    meta = dict(plan="tasks/m5_59_task_details.md", note="stages 0 and 1 of part C of M5.62; stages 1b and 2 are generated "
                "by rule into m5_62_c_rows_generated.json", therm=THERM, meas=MEAS, extension=EXT,
                seed_rule="10^8 + 10^6 s + 10^3 p + 10 l + c", points=stage1_points())
    RD.ROWS_FILE.write_text(json.dumps(dict(meta=meta, chains=ch), indent=1) + "\n")
    print(len(ch), "chains written")


def all_rows():
    rows = json.loads(RD.ROWS_FILE.read_text())["chains"]
    if RD.GEN_FILE.exists():
        rows += json.loads(RD.GEN_FILE.read_text())["chains"]
    return rows


def qname(r, ext=False):
    """Launcher names: they sort as the plan's queue order."""
    if "queue" in r:
        return r["queue"]
    st = r["stage"]
    if st in ("0", "0f"):
        order = {"cp3": 0, "u1": 1}[r["kind"]] if st == "0" else 2
        return f"0{order}_{r['p']}_L{r['L']:02d}_{r['name']}"
    if st == "1":
        return f"1_{r['p']:03d}_{'a' if r['L'] == 8 else 'b'}_{r['name']}"
    raise KeyError(r["name"])


def submit(r, ext=False):
    name = r["name"]
    q = qname(r, ext)
    log = RD.CK / "logs" / f"{name}{'_ext' if ext else ''}.log"
    argv = [PY, "-I", str(HERE / "m5_62_c_chain.py"), name] + (["--extend"] if ext else [])
    subprocess.run([PY, str(POOL), "add", "C", q, str(log), "--"] + argv, check=True, cwd=str(REPO))


def counts():
    led = RD.CK / "queued_ledger.json"
    return json.loads(led.read_text()) if led.exists() else dict(cp3=0, u1=0, jobs=[])


def ledger_add(r, n_units, tag):
    led = counts()
    led[r["kind"]] += n_units
    led["jobs"].append([tag, r["name"], r["kind"], n_units])
    (RD.CK / "queued_ledger.json").write_text(json.dumps(led) + "\n")


def within_cap(kind, n_units):
    led = counts()
    return led[kind] + n_units <= (CAP_CP3 if kind == "cp3" else CAP_U1)


def submit_stage(stage):
    rows = [r for r in all_rows() if r["stage"] in ((stage,) if stage != "0" else ("0", "0f"))]
    rows.sort(key=qname)
    done = {j[1] for j in counts()["jobs"]}
    n = 0
    for r in rows:
        if r["name"] in done:
            continue
        if not within_cap(r["kind"], r["units"]):
            print("NOT QUEUED (cap in counts):", r["name"])
            continue
        submit(r)
        ledger_add(r, r["units"], "run")
        n += 1
    print(n, "queued")


# ----------------------------------------------------------------------------- stages 1b and 2, generated by rule

def gen_rows():
    return json.loads(RD.GEN_FILE.read_text())["chains"] if RD.GEN_FILE.exists() else []


def add_gen(rows):
    g = gen_rows()
    have = {r["name"] for r in g}
    g += [r for r in rows if r["name"] not in have]
    RD.GEN_FILE.write_text(json.dumps(dict(note="stages 1b and 2 of part C of M5.62, generated by the rules of § 5 of "
                                           "tasks/m5_59_task_details.md", chains=g), indent=1) + "\n")


def queued_names():
    return {(j[0], j[1]) for j in counts()["jobs"]}


def queue_one(r, ext, tag):
    """Queue one chain or extension, unless the cap in counts is reached (then it is recorded as NOT RUN)."""
    q = queued_names()
    if (tag, r["name"]) in q:
        return False
    n_units = units(r["kind"], r["L"], EXT if ext else THERM + MEAS)
    if not within_cap(r["kind"], n_units):
        led = counts()
        led.setdefault("not_run_cap", []).append([tag, r["name"]])
        (RD.CK / "queued_ledger.json").write_text(json.dumps(led) + "\n")
        print("NOT RUN (cap in counts):", tag, r["name"])
        return False
    submit(r, ext)
    ledger_add(r, n_units, tag)
    print("queued", tag, r["name"])
    return True


def complete_point(rows, stage, s, prefix, p_of):
    """The 1b rule on the chains of one point: extensions of DRIFTING or SHORT chains, replacements where every hot
    chain is TRAPPED (themselves extended once if needed). Returns True when the point is complete (nothing pending)."""
    pending = False
    for L in sorted({r["L"] for r in rows}, reverse=True):
        chs = [r for r in rows if r["L"] == L]
        for r in chs:
            st = RD.chain_status(r)
            if not st["finished"]:
                if st["end"] == "NOT RUN" or st["end"] == "CAPPED":
                    pending |= st["end"] == "NOT RUN"
                continue
            if st["end"] in ("DRIFTING", "SHORT") and not st["extended"]:
                rr = dict(r)
                rr["queue"] = f"{prefix}x_{p_of:03d}_{'a' if L == 8 else 'b'}_{r['name']}"
                queue_one(rr, True, "ext")
                pending = True
        hot = [r for r in chs if r["start"] == "hot" and r["c"] in (2, 3)]
        sts = [RD.chain_status(r) for r in hot]
        if hot and all(x["finished"] for x in sts) and all(x["trapped"] for x in sts) and not any(r["c"] in (4, 5) for r in chs):
            new = []
            for c in (4, 5):
                base = dict(hot[0])
                base.update(name=base["name"].rsplit("_c", 1)[0] + f"_c{c}", c=c, start="hot", seed=seed(s, base["p"], L, c),
                            stage=stage, units=units("cp3", L, THERM + MEAS))
                base["queue"] = f"{prefix}r_{p_of:03d}_{'a' if L == 8 else 'b'}_{base['name']}"
                new.append(base)
            add_gen(new)
            for r in new:
                queue_one(r, False, "run")
            pending = True
    return not pending


def gen_1b():
    rows = [r for r in all_rows() if r["stage"] in ("1", "1b")]
    pts = sorted({r["p"] for r in rows})
    done = 0
    for p in pts:
        prs = [r for r in all_rows() if r["stage"] in ("1", "1b") and r["p"] == p]
        if complete_point(prs, "1b", 1, "2", p):
            done += 1
    print(f"{done} of {len(pts)} stage-1 points complete (no extension or replacement pending)")


def stage1_words():
    words = {}
    for pt in stage1_points():
        prs = [r for r in all_rows() if r["stage"] in ("1", "1b") and r["p"] == pt["p"]]
        words[pt["p"]] = RD.point_word(prs, "cp3")["word"]
    return words


LADDER_MU = [3.6, 3.4, 3.2, 3.0, 2.8, 2.4, 2.2, 2.0, 1.8, 1.6]


def gen_2(part):
    words = stage1_words()
    pts = {pt["p"]: pt for pt in stage1_points()}
    cand = {"COULOMB CANDIDATE", "COULOMB ON COLD STARTS"}
    if part == "a":
        new = []
        for p, w in sorted(words.items()):
            if w in cand:
                pt = pts[p]
                for c in range(4):
                    new.append(dict(chain(f"2_{p:03d}_L10_c{c}", "cp3", "2a", p, 10, c, 2, bf=pt["bf"], mm=pt["mm"], w=pt["w"], c0=pt["c0"]),
                                    queue=f"3a_{p:03d}_L10_c{c}"))
        add_gen(new)
        for r in new:
            queue_one(r, False, "run")
    if part == "b":
        trip = sorted({(pts[p]["bf"], pts[p]["w"], pts[p]["c0"]) for p, w in words.items()
                       if w in cand or w in ("FLUX TRAPPED", "no label")})
        ladder = sorted([(mm, bf, w, c0) for (bf, w, c0) in trip for mm in LADDER_MU],
                        key=lambda t: (-t[0], t[1], t[2], t[3]))
        new = []
        for rank, (mm, bf, w, c0) in enumerate(ladder):
            p = 48 + rank
            for L in (8, 6):
                for c in range(4):
                    new.append(dict(chain(f"2_{p:03d}_L{L}_c{c}", "cp3", "2b", p, L, c, 2, bf=bf, mm=mm, w=w, c0=c0),
                                    queue=f"3b_{p:03d}_{'a' if L == 8 else 'b'}_c{c}"))
        add_gen(new)
        for r in new:
            queue_one(r, False, "run")
    if part == "c":
        for p in sorted({r["p"] for r in gen_rows() if r["stage"] in ("2a", "2b", "2c")}):
            prs = [r for r in gen_rows() if r["p"] == p and r["stage"] in ("2a", "2b", "2c")]
            complete_point(prs, "2c", 2, "3c", p)
    if part == "d":
        new = []
        for p in sorted({r["p"] for r in gen_rows() if r["stage"] in ("2b", "2c") and r["p"] >= 48}):
            prs = [r for r in gen_rows() if r["p"] == p and r["stage"] in ("2b", "2c") and r["L"] in (6, 8)]
            w = RD.point_word(prs, "cp3")["word"]
            if w in cand:
                r0 = prs[0]
                for c in range(4):
                    new.append(dict(chain(f"2_{p:03d}_L10_c{c}", "cp3", "2d", p, 10, c, 2, bf=r0["bf"], mm=r0["mm"], w=r0["w"], c0=r0["c0"]),
                                    queue=f"3d_{p:03d}_L10_c{c}"))
        add_gen(new)
        for r in new:
            queue_one(r, False, "run")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-rows", action="store_true")
    ap.add_argument("--submit")
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--gen-1b", action="store_true")
    ap.add_argument("--gen-2", default=None)
    ap.add_argument("--words", action="store_true")
    a = ap.parse_args()
    if a.write_rows:
        write_rows()
    if a.submit is not None:
        submit_stage(a.submit)
    if a.gen_1b:
        gen_1b()
    if a.gen_2:
        gen_2(a.gen_2)
    if a.words:
        from collections import Counter
        w = stage1_words()
        print(Counter(w.values()))
        for p, x in w.items():
            print(p, x)
    if a.counts:
        c = counts()
        print(f"queued CP3 site updates {c['cp3']:.3e} of {CAP_CP3:.1e}; U(1) link updates {c['u1']:.3e} of {CAP_U1:.1e}; "
              f"{len(c['jobs'])} jobs")


if __name__ == "__main__":
    main()
