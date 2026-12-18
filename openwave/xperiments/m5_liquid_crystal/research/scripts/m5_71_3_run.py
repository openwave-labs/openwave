"""M5.71.3, the driver (m5_71_3_task_details.md, TASK PLANNING sections 10, 11 and 14): the md5 of the review and the
sha256 of M5.71.1's two imported scripts before the first step, the copy and hash of every script of the run (the
routes of section 14 frozen with them as data, m5_71_3_readers.ROUTES), the checks C-1 to C-21 with three tries each,
then U, E-mech, E-mf, the comparison and the count in the plan's order, the words of sections 4, 5 and 6 from one
function of the result files, the summary, the reads kept.

EQUATIONS FIRST
---------------
    No equation of its own. The identity of the run: sha256 over the sorted lines "<sha256 of the file>  <name>" of
    the eight files of the run (the six scripts of this task and M5.71.1's two frozen scripts, whose own sha256 must
    equal the pins of C-15). The words: m5_71_3_readers.words_from_files over the result files (the function C-10,
    C-12 and C-13 test), with the expected words of section 14 printed beside (with_expected), never read by it.

EQUATION-TO-CODE MAP
--------------------
    the pins                              check_md5, verify_frozen (RD.PINS, RD.REVIEW_MD5)
    the freeze                            freeze, manifest_of, identity_of
    the checks, the tries                 run_checks (MAX_TRIES), try_changes.json (a logged defect, a changed set)
    the parts                             plan_parts, run_parts (U, Emech, Emf, compare, count)
    a code fault                          run_sequence: CODE_FAULT with the traceback, the read kept
    the reads                             next_read, keep_read, compare_reads
    the words and the summary             RD.words_from_files, RD.with_expected, summary_run.json
    the detached launch                   launch (nohup-like: setsid, the log, the pid)

MODES
-----
    python3 -I m5_71_3_run.py --selftest          (refusals, the tries, a code fault, on stand-ins of its own)
    python3 -I m5_71_3_run.py --selftest-e2e      (the real parts end to end on constants of its own, under the run
                                                    folder's selftest/)
    python3 -I m5_71_3_run.py --freeze            (checks the md5 and the pins, copies the eight files to
                                                    <run folder>/scripts_frozen)
    python3 -I m5_71_3_run.py --launch            (starts the frozen driver detached: log driver_log.txt, pid
                                                    driver_pid.txt)
    python3 -I <run folder>/scripts_frozen/m5_71_3_run.py --run      (the run itself, from the frozen copies)
    python3 -I <run folder>/scripts_frozen/m5_71_3_run.py --words    (the words again from the result files)
    python3 -I <run folder>/scripts_frozen/m5_71_3_run.py --status
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True  # before the first import of a sibling: no bytecode beside the tracked scripts

import m5_71_3_readers as RD  # noqa: E402
import m5_71_3_uniform as UNI  # noqa: E402
import m5_71_3_entities as ENT  # noqa: E402
import m5_71_3_meanfield as MF  # noqa: E402
import m5_71_3_controls as CTL  # noqa: E402

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

KDIR = RD.KDIR
SCRIPTS_DIR = RD.RDIR / "scripts"
SCRIPTS = ("m5_71_3_readers.py", "m5_71_3_uniform.py", "m5_71_3_entities.py", "m5_71_3_meanfield.py",
           "m5_71_3_controls.py", "m5_71_3_run.py", "m5_71_1_ldg.py", "m5_71_1_maier_saupe.py")
MAX_TRIES = 3
write_json = RD.write_json

# section 8: the statements of the review's gauged sector printed beside the words (no word compares them); section 9's
# line. Printed into summary_run.json by the driver.
SEC8 = [
    dict(statement=("a conserved isospin charge \"condenses once its chemical potential reaches the pion mass\"; \"This is "
                    "the clock law of Sec. 6, delta^2 proportional to J at a rate locked to the mass, in a standard "
                    "theory.\""), place="Sec. 13.3, \"The clock in a gauged chiral sector (S)\" (page 24)",
         beside="B1, B2, B3 and the law, on every member"),
    dict(statement=("gauging the generators that tilt the long axis gaps the tilts, but \"the two tilt generators close "
                    "on the clock's own rotation\", so the clock's rotation is gauged as well"),
         place="Sec. 13.3, \"G3, charged tilts (S)\" (page 25)", beside="B5"),
    dict(statement=("the gauged column's cells of the rows \"static delta = 0, a clock opens it\" (vector symmetry kept; "
                    "isospin condenses at m_pi (S)), \"own phases at one frequency\" (rate m_pi at threshold (S)), "
                    "\"light minor block\" (pseudo-Goldstone; breaking 1e-11 to 1e-13 (C)), \"superfluid, gapped minor "
                    "block\" (mass gap), \"charged tilts gapped (no escape)\" (gauging them gauges the clock (S)) and "
                    "\"ln g approx 24.5, no large number\" (dimensional transmutation)"), place="Table 1 (page 1)",
         beside="B1 to B5 and the count"),
    dict(statement=("the gauged column's cells of the rows L0 \"clock branch protected: tilts gapped, rotor barred\" "
                    "(gauging them gauges the clock (S)) and L1 \"clock: one frequency, own phases\" (isospin "
                    "condensate at mu_I = m_pi (S))"), place="Table 4 (page 22)", beside="B5 and the law"),
]
SEC9 = ("for rigid entities the hint does not apply, and the averaged energy of member E does not see it; printed beside, "
        "with no word: on member U the part of the raw Lagrangian quadratic in the minor block about the static vacuum "
        "is an isotropic oscillator in two dimensions (hidden symmetry SU(2)), and the quartic term of V breaks it, "
        "keeping the turning about the long axis (C-17)")


def plan_data():
    """the plan's constants carried by the scripts (sizes, seeds, bars, members, routes, the held readings), hashed:
    a further try of a check may change a defect of a script, never these"""
    d = dict(U=UNI.PLAN_U, E=ENT.PLAN_E, MF=MF.PLAN_MF, C=CTL.PLAN_C, ROUTES=RD.routes_table(), HELD=RD.HELD,
             seed=RD.SEED_NUM, law=RD.LAW_JS)
    txt = json.dumps(RD.jsonable(d), sort_keys=True, default=str)
    return hashlib.sha256(txt.encode()).hexdigest()


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def check_md5(path=None, pin=None):
    path = Path(path) if path else RD.REVIEW_PATH
    pin = pin or RD.REVIEW_MD5
    try:
        got = RD.md5_file(path)
    except OSError as exc:
        return False, f"cannot read the review: {exc}"
    return got == pin, got


# ============================================================================ the freeze
def manifest_of(folder):
    return {n: RD.sha256_file(Path(folder) / n) for n in SCRIPTS}


def identity_of(man):
    return hashlib.sha256("".join(f"{man[n]}  {n}\n" for n in sorted(man)).encode()).hexdigest()


def freeze(kdir=KDIR, src=SCRIPTS_DIR):
    kdir, dst = Path(kdir), Path(kdir) / "scripts_frozen"
    if dst.exists():
        old = (dst / "IDENTITY.txt").read_text().strip() if (dst / "IDENTITY.txt").exists() else "unknown"
        prev = kdir / f"scripts_frozen_{old[:12]}"
        if prev.exists():
            shutil.rmtree(prev)
        shutil.move(str(dst), str(prev))
    dst.mkdir(parents=True)
    for n in SCRIPTS:
        shutil.copy2(Path(src) / n, dst / n)
    man = manifest_of(dst)
    (dst / "MANIFEST.txt").write_text("".join(f"{man[n]}  {n}\n" for n in sorted(man)))
    ident = identity_of(man)
    (dst / "IDENTITY.txt").write_text(ident + "\n")
    return ident, man


def verify_frozen(kdir=KDIR, src=SCRIPTS_DIR, pins=None):
    """every frozen file against its manifest, the identity, the two imported scripts against the pins of C-15, the
    tracked files identical to the frozen copies (a script changed after the freeze is refused)"""
    pins = pins or RD.PINS
    dst = Path(kdir) / "scripts_frozen"
    try:
        rec = {ln.split("  ")[1]: ln.split("  ")[0] for ln in (dst / "MANIFEST.txt").read_text().splitlines() if ln.strip()}
        ident = (dst / "IDENTITY.txt").read_text().strip()
    except (OSError, IndexError) as exc:
        return False, f"no frozen set: {exc}", None
    if sorted(rec) != sorted(SCRIPTS):
        return False, "the manifest does not list the eight files", None
    now = manifest_of(dst)
    if now != rec:
        return False, f"a frozen copy changed: {[n for n in SCRIPTS if now[n] != rec[n]]}", None
    if identity_of(now) != ident:
        return False, "the identity does not match the manifest", None
    for n, pin in pins.items():
        if now[n] != pin:
            return False, f"the frozen {n} has sha256 {now[n]}, not the pin", None
    tracked = manifest_of(src)
    if tracked != now:
        return False, f"a script changed after the freeze: {[n for n in SCRIPTS if tracked[n] != now[n]]}", None
    return True, ident, now


# ============================================================================ values not finite, the reads
def _nonfinite(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _nonfinite(v, f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _nonfinite(v, f"{path}[{i}]")
    elif isinstance(x, (float, np.floating)) and not math.isfinite(float(x)):
        yield path


ALLOWED_INF = ("/E_minus_branch",)  # a printed field that may hold an infinite energy (no charge carried); none scored


def next_read(kdir):
    n = 1
    while (Path(kdir) / f"read_{n}").exists():
        n += 1
    (Path(kdir) / f"read_{n}").mkdir()
    return n


def keep_read(kdir, n):
    dst = Path(kdir) / f"read_{n}"
    if (dst / "items").exists():
        shutil.rmtree(dst / "items")
    shutil.copytree(Path(kdir) / "items", dst / "items")
    for marker in ("CODE_FAULT", "ALL_DONE", "CHECKS_NOT_MET", "summary_run.json"):
        if (Path(kdir) / marker).exists():
            shutil.copy2(Path(kdir) / marker, dst / marker)


def _leaves(x, path=""):
    if isinstance(x, dict):
        for k in sorted(x):
            yield from _leaves(x[k], f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def compare_reads(kdir, a, b):
    """every number of the first read's completed files against the second, bit for bit"""
    da, db = Path(kdir) / f"read_{a}" / "items", Path(kdir) / f"read_{b}" / "items"
    diffs, compared = [], 0
    skip = {"/identity", "/read", "/tries_not_met", "/runs"}
    for fa in sorted(da.glob("*.json")):
        ra = json.loads(fa.read_text())
        if ra.get("status") != "done":
            continue
        fb = db / fa.name
        if not fb.exists():
            diffs.append(dict(file=fa.name, path="", first="present", second="missing"))
            continue
        lb = dict(_leaves(json.loads(fb.read_text())))
        for p, v in _leaves(ra):
            if p in skip:
                continue
            compared += 1
            if p not in lb or lb[p] != v:
                diffs.append(dict(file=fa.name, path=p, first=v, second=lb.get(p, "missing")))
    return dict(first=a, second=b, compared=compared, differences=diffs[:200], n_differences=len(diffs))


# ============================================================================ the checks and the parts
def run_checks(kdir, order, ident, read, tries, retried=(), logf=log, pdata=None):
    """every check once; each ALWAYS ends with its result file; an exception is a code fault. A check not met counts a
    try at its first run and at a launch that logs a defect for it; with no defect of a script logged it is FINAL at
    that try (section 11: between tries only a defect of a script changes): recorded, and the run goes on"""
    items = Path(kdir) / "items"
    unmet = []
    for cid, fn in order:
        logf(f"check {cid}: start")
        t0 = time.time()
        try:
            r = fn()
            bad = [p for p in _nonfinite(r)]
            if bad:
                raise RD.CodeFault(f"check {cid}: values not finite at {bad[:10]}")
        except Exception:
            tb = traceback.format_exc()
            write_json(items / f"check_{cid}.json", dict(id=cid, status="code_fault", traceback=tb, identity=ident,
                                                         read=read))
            return "fault", (f"check {cid}", tb)
        t = tries.setdefault(cid, dict(tries_not_met=0, runs=0, history=[]))
        counted = (not t["history"]) or cid in retried
        t["runs"] += 1
        if not r.get("met") and counted:
            t["tries_not_met"] += 1
        final = (not r.get("met")) and cid not in retried
        t["history"].append(dict(read=read, identity=ident, met=bool(r.get("met")), counted=bool(counted),
                                 final=bool(final), plan_data=pdata))
        extra = {}
        if not r.get("met"):
            extra = dict(final=bool(final or t["tries_not_met"] >= MAX_TRIES), tries_used=t["tries_not_met"],
                         reason=("a try after a logged defect" if not final else
                                 ("no defect of a script logged: final at this try" if counted else
                                  "a repeat of the whole run (after a code fault or an amendment): evaluated again, "
                                  "not counted; final at its first try")))
        write_json(items / f"check_{cid}.json", dict(r, id=cid, status="done", tries_not_met=t["tries_not_met"],
                                                     runs=t["runs"], identity=ident, read=read, **extra))
        (Path(kdir) / "timing").mkdir(exist_ok=True)
        (Path(kdir) / "timing" / f"read{read}_check_{cid}.txt").write_text(f"{time.time() - t0:.1f} s\n")
        logf(f"check {cid}: met = {r.get('met')}, failing input fails = {(r.get('failing_input') or {}).get('fails')}"
             + ("" if r.get("met") else f"; tries not met {t['tries_not_met']}; {extra['reason']}"))
        if not r.get("met"):
            unmet.append(cid)
    return "ok", unmet


def run_parts(kdir, parts, verify, ident, read, logf=log):
    items = Path(kdir) / "items"
    state = dict(checks=RD._checks_met(items))
    for k, fn in parts:
        ok, why, _ = verify()
        if not ok:
            tb = f"the frozen set failed its check before the part {k}: {why}"
            write_json(items / f"part_{k}.json", dict(part=k, status="code_fault", traceback=tb, identity=ident, read=read))
            return "fault", (f"part {k}", tb)
        logf(f"part {k}: start")
        t0 = time.time()
        try:
            res = fn(state, logf)
            bad = [p for p in _nonfinite(res) if not p.endswith(ALLOWED_INF)]
            if bad:
                raise RD.CodeFault(f"part {k}: values not finite at {bad[:10]}")
        except Exception:
            tb = traceback.format_exc()
            write_json(items / f"part_{k}.json", dict(part=k, status="code_fault", traceback=tb, identity=ident, read=read))
            return "fault", (f"part {k}", tb)
        state[k] = res
        write_json(items / f"part_{k}.json", dict(part=k, status="done", result=res, identity=ident, read=read))
        (Path(kdir) / "timing").mkdir(exist_ok=True)
        (Path(kdir) / "timing" / f"read{read}_part_{k}.txt").write_text(f"{time.time() - t0:.1f} s\n")
        logf(f"part {k}: done")
    return "ok", None


def plan_parts(L, MS, PU=None, PE=None, PM=None):
    """the parts in the plan's order: U, E-mech, E-mf, the comparison, the count"""
    PU, PE, PM = PU or UNI.PLAN_U, PE or ENT.PLAN_E, PM or MF.PLAN_MF

    def emf(st, lg):
        dc = (st.get("Emech") or {}).get("routes", {}).get("Dc")
        dc_closed = bool(dc and RD.route_status("Dc", dc)["closed"])
        return MF.part_Emf(MS, PM, lg, dc_closed=dc_closed, c8_ok=bool(st["checks"].get("C-8")),
                           member=PM.get("member"), reader_order=PM.get("reader_order", 4))

    return [("U", lambda st, lg: UNI.part_U(L, PU, lg)),
            ("Emech", lambda st, lg: ENT.part_Emech(PE, lg, checks=st["checks"])),
            ("Emf", emf),
            ("compare", lambda st, lg: RD.part_compare(st)),
            ("count", lambda st, lg: RD.part_count(st))]


def run_sequence(kdir, order, parts, verify, md5_check, logf=log):
    kdir = Path(kdir)
    items = kdir / "items"
    for marker in ("CODE_FAULT", "ALL_DONE", "CHECKS_NOT_MET", "REFUSED", "CHECKS_ENDED", "summary_run.json"):
        if (kdir / marker).exists():
            (kdir / marker).unlink()
    ok, got = md5_check()
    if not ok:
        (kdir / "REFUSED").write_text(f"the review's md5 is {got}, not the pin {RD.REVIEW_MD5}\n")
        logf("REFUSED: md5")
        return "refused"
    logf(f"md5 of the review: {got} (the pin)")
    ok, ident, man = verify()
    if not ok:
        (kdir / "REFUSED").write_text(f"the frozen set: {ident}\n")
        logf(f"REFUSED: {ident}")
        return "refused"
    tf = kdir / "check_tries.json"
    tries = json.loads(tf.read_text()) if tf.exists() else {}
    pdata = plan_data()
    n_next = 1
    while (kdir / f"read_{n_next}").exists():
        n_next += 1
    tcf = kdir / "try_changes.json"
    entry = (json.loads(tcf.read_text()) if tcf.exists() else {}).get(str(n_next))
    retried = ()
    if entry:
        named = [c for c in entry.get("checks", []) if c in tries and tries[c]["history"]
                 and not tries[c]["history"][-1]["met"]]
        same = [c for c in named if tries[c]["history"][-1]["identity"] == ident]
        spent = [c for c in named if tries[c]["tries_not_met"] >= MAX_TRIES]
        moved = [c for c in named if tries[c]["history"][-1].get("plan_data") not in (None, pdata)]
        words_read = (kdir / f"read_{n_next - 1}" / "items" / "words.json").exists()
        if not entry.get("defect") or not entry.get("scripts") or not named or same or spent or moved \
                or (words_read and not entry.get("user_go")):
            why = ("the logged defect names no script or no check not met" if not (entry.get("defect") and
                   entry.get("scripts") and named) else
                   (f"the frozen set is the one of the try not met ({same}): no script changed" if same else
                    (f"three tries already used ({spent})" if spent else
                     (f"the plan's constants changed ({moved}): a bar, size, seed or route" if moved else
                      "no user's go is recorded for a try after words were read (section 11)"))))
            (kdir / "REFUSED").write_text(f"a new try: {why}\n")
            logf(f"REFUSED: {why}")
            return "refused"
        retried = tuple(named)
        logf(f"try of {named}: the defect: {entry['defect']}; scripts changed: {entry['scripts']}")
    n = next_read(kdir)
    logf(f"identity of the run: {ident}; read {n}")
    if items.exists() and any(items.iterdir()):
        m = 1
        while (kdir / f"items_before_{m}").exists():
            m += 1
        shutil.move(str(items), str(kdir / f"items_before_{m}"))
    items.mkdir(parents=True, exist_ok=True)
    status, info = run_checks(kdir, order, ident, n, tries, retried, logf, pdata)
    write_json(tf, tries)
    if status == "fault":
        (kdir / "CODE_FAULT").write_text(f"{info[0]}\n{info[1]}")
        logf(f"CODE_FAULT in {info[0]}")
        keep_read(kdir, n)
        return "fault"
    if info:
        (kdir / "CHECKS_NOT_MET").write_text("".join(
            f"{c}: not met at this read, tries used {tries[c]['tries_not_met']} of {MAX_TRIES}; final unless a defect "
            f"of a script is found and logged; no word for what it guards\n" for c in info))
        logf(f"checks not met, recorded: {info}; the parts run")
    (kdir / "CHECKS_ENDED").write_text(f"read {n}\n")
    status, info = run_parts(kdir, parts, verify, ident, n, logf)
    if status == "fault":
        (kdir / "CODE_FAULT").write_text(f"{info[0]}\n{info[1]}")
        logf(f"CODE_FAULT in {info[0]}")
        keep_read(kdir, n)
        return "fault"
    try:
        words = RD.words_from_files(items)
        write_json(items / "words.json", dict(words=words, beside=RD.with_expected(words), identity=ident, read=n,
                                              status="done"))
        u = json.loads((items / "part_U.json").read_text()) if (items / "part_U.json").exists() else {}
        write_json(kdir / "summary_run.json", dict(
            task="M5.71.3", review_md5=got, identity=ident, read=n, scripts=man, words=words, check_tries=tries,
            held=dict(RD.HELD, note="section 16, Amendment 1: the amended readings carry the words"), plan_data=pdata,
            section_8=dict(statements=SEC8, word=None, check_C15_met=words["checks_met"].get("C-15")),
            section_9=dict(line=SEC9, word=None, check_C17_met=words["checks_met"].get("C-17"),
                                                                       brackets=(u.get("result") or {}).get("printed", {}).get("sec9")),
            reads_compared=None))
    except Exception:
        tb = traceback.format_exc()
        (kdir / "CODE_FAULT").write_text(f"the word step\n{tb}")
        logf("CODE_FAULT in the word step")
        keep_read(kdir, n)
        return "fault"
    (kdir / "ALL_DONE").write_text(f"identity {ident}\nread {n}\n")
    keep_read(kdir, n)
    # the compare runs after the read is saved, against every earlier read that holds result files
    cmps = {}
    for m in range(1, n):
        if (kdir / f"read_{m}" / "items").exists():
            c = compare_reads(kdir, m, n)
            write_json(kdir / f"compare_reads_{m}_{n}.json", c)
            cmps[str(m)] = dict(compared=c["compared"], n_differences=c["n_differences"])
    if cmps:
        sm = json.loads((kdir / "summary_run.json").read_text())
        sm["reads_compared"] = cmps
        write_json(kdir / "summary_run.json", sm)
        shutil.copy2(kdir / "summary_run.json", kdir / f"read_{n}" / "summary_run.json")
        logf(f"reads compared: {cmps}")
    logf("ALL_DONE")
    return "done"


def status(kdir=KDIR):
    k = Path(kdir)
    marks = [m for m in ("ALL_DONE", "CODE_FAULT", "CHECKS_NOT_MET", "REFUSED", "CHECKS_ENDED") if (k / m).exists()]
    return dict(ended=any(m in marks for m in ("ALL_DONE", "CODE_FAULT", "REFUSED")), markers=marks)


def launch(kdir=KDIR):
    """the frozen driver started detached (setsid, no terminal input); its output in driver_log.txt, its pid in
    driver_pid.txt"""
    kdir = Path(kdir)
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str(kdir / "cache" / "pycache"), TMPDIR=str(kdir / "cache" / "tmp"),
               MPLCONFIGDIR=str(kdir / "cache" / "mpl"))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[v] = "1"
    logf = open(kdir / "driver_log.txt", "a")
    p = subprocess.Popen([sys.executable, "-I", str(kdir / "scripts_frozen" / "m5_71_3_run.py"), "--run"],
                         stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                         preexec_fn=os.setsid, cwd=str(kdir))
    (kdir / "driver_pid.txt").write_text(f"{p.pid}\n")
    return p.pid


# ============================================================================ selftest (stand-ins of its own)
_ok = RD._ok


def selftest():
    res = []
    base = KDIR / "selftest" / "driver"
    if base.exists():
        shutil.rmtree(base)
    (base / "src").mkdir(parents=True)
    for n in SCRIPTS:
        shutil.copy2(SCRIPTS_DIR / n, base / "src" / n)
    kd = base / "k"
    kd.mkdir()
    ok, got = check_md5(pin="0" * 32)
    res.append(_ok("refusal: a wrong md5 pin is refused", not ok))
    ok, got = check_md5()
    res.append(_ok("the review's md5 equals the pin (read only)", ok, got))
    ident, man = freeze(kd, base / "src")
    ok, _, _ = verify_frozen(kd, base / "src")
    res.append(_ok("freeze then verify: accepted", ok))
    (base / "src" / "m5_71_3_entities.py").write_text((base / "src" / "m5_71_3_entities.py").read_text() + "\n# changed\n")
    ok, why, _ = verify_frozen(kd, base / "src")
    res.append(_ok("refusal: a script changed after the freeze", not ok and "changed after the freeze" in why, why))
    shutil.copy2(SCRIPTS_DIR / "m5_71_3_entities.py", base / "src" / "m5_71_3_entities.py")
    for nm in ("m5_71_1_ldg.py", "m5_71_1_maier_saupe.py"):
        b = bytearray((base / "src" / nm).read_bytes())
        b[200] = (b[200] + 1) % 256
        (base / "src" / nm).write_bytes(bytes(b))
        freeze(kd, base / "src")
        ok, why, _ = verify_frozen(kd, base / "src")
        res.append(_ok(f"refusal: a frozen {nm} whose sha256 is not the pin", not ok and "not the pin" in why, why))
        shutil.copy2(SCRIPTS_DIR / nm, base / "src" / nm)
    try:
        RD.load_frozen("m5_71_1_ldg.py", folder=base / "src", pin="0" * 64)
        refused = False
    except RD.CodeFault:
        refused = True
    res.append(_ok("refusal: the import of a frozen script against a wrong pin", refused))
    freeze(kd, base / "src")
    ok, _, _ = verify_frozen(kd, base / "src")
    res.append(_ok("after the files are restored and frozen again: accepted", ok))
    (kd / "scripts_frozen" / "m5_71_3_uniform.py").write_text("# altered\n")
    ok, why, _ = verify_frozen(kd, base / "src")
    res.append(_ok("refusal: a frozen copy altered", not ok and "frozen copy changed" in why, why))
    freeze(kd, base / "src")
    ver = lambda: verify_frozen(kd, base / "src")  # noqa: E731
    md5ok = lambda: (True, RD.REVIEW_MD5)  # noqa: E731
    order = [("C-1", lambda: dict(met=True, failing_input=dict(fails=True))),
             ("C-2", lambda: dict(met=True, failing_input=dict(fails=True)))]
    parts = [("U", lambda st, lg: dict(conditions=[], routes={}))]
    q = lambda m: None  # noqa: E731
    r = run_sequence(kd, order, parts, ver, md5ok, logf=q)
    res.append(_ok("sequence on stand-ins ends with ALL_DONE and every file written",
                   r == "done" and (kd / "ALL_DONE").exists() and (kd / "items" / "check_C-1.json").exists()
                   and (kd / "items" / "part_U.json").exists() and (kd / "summary_run.json").exists()))
    r = run_sequence(kd, order, parts, ver, lambda: (False, "x"), logf=q)
    res.append(_ok("sequence refuses a wrong md5 (REFUSED, nothing run)", r == "refused" and (kd / "REFUSED").exists()))
    order2 = order + [("C-3", lambda: dict(met=False, failing_input=dict(fails=True)))]
    r = run_sequence(kd, order2, parts, ver, md5ok, logf=q)
    c3 = json.loads((kd / "items" / "check_C-3.json").read_text())
    res.append(_ok("a check not met with no logged defect is final at its try; the parts run in the same launch",
                   r == "done" and (kd / "CHECKS_NOT_MET").exists() and c3["final"] and c3["tries_used"] == 1
                   and (kd / "items" / "part_U.json").exists()))
    r = run_sequence(kd, order2, parts, ver, md5ok, logf=q)
    t3 = json.loads((kd / "check_tries.json").read_text())["C-3"]
    res.append(_ok("a repeat of the whole run reruns the check without counting a try",
                   r == "done" and t3["tries_not_met"] == 1 and t3["runs"] == 2))

    def log_try(k):
        n_next = 1
        while (kd / f"read_{n_next}").exists():
            n_next += 1
        tcf = kd / "try_changes.json"
        tc = json.loads(tcf.read_text()) if tcf.exists() else {}
        tc[str(n_next)] = dict(defect=f"a defect of its own, {k}", scripts=["m5_71_3_entities.py"], checks=["C-3"],
                               user_go="a go of its own (selftest)")
        write_json(tcf, tc)

    n_next = 1
    while (kd / f"read_{n_next}").exists():
        n_next += 1
    write_json(kd / "try_changes.json", {str(n_next): dict(defect="d", scripts=["m5_71_3_entities.py"], checks=["C-3"])})
    (base / "src" / "m5_71_3_entities.py").write_text((base / "src" / "m5_71_3_entities.py").read_text() + "\n# nogo\n")
    freeze(kd, base / "src")
    r = run_sequence(kd, order2, parts, ver, md5ok, logf=q)
    res.append(_ok("refusal: a try with no user's go recorded", r == "refused" and "user's go" in (kd / "REFUSED").read_text()))
    (kd / "try_changes.json").unlink()
    shutil.copy2(SCRIPTS_DIR / "m5_71_3_entities.py", base / "src" / "m5_71_3_entities.py")
    freeze(kd, base / "src")
    for k in range(2):
        log_try(k)
        if k == 0:
            r = run_sequence(kd, order2, parts, ver, md5ok, logf=q)
            res.append(_ok("refusal: a logged defect with no script changed",
                           r == "refused" and "no script changed" in (kd / "REFUSED").read_text()))
        (base / "src" / "m5_71_3_entities.py").write_text((base / "src" / "m5_71_3_entities.py").read_text() + f"\n# try {k}\n")
        freeze(kd, base / "src")
        r = run_sequence(kd, order2, parts, ver, md5ok, logf=q)
    res.append(_ok("two further tries, each after its logged defect and a changed frozen set: three tries counted",
                   r == "done" and json.loads((kd / "check_tries.json").read_text())["C-3"]["tries_not_met"] == 3))
    log_try(2)
    (base / "src" / "m5_71_3_entities.py").write_text((base / "src" / "m5_71_3_entities.py").read_text() + "\n# try 2\n")
    freeze(kd, base / "src")
    r = run_sequence(kd, order2, parts, ver, md5ok, logf=q)
    res.append(_ok("refusal: a fourth try", r == "refused" and "three tries" in (kd / "REFUSED").read_text()))
    shutil.copy2(SCRIPTS_DIR / "m5_71_3_entities.py", base / "src" / "m5_71_3_entities.py")
    freeze(kd, base / "src")
    (kd / "try_changes.json").unlink()

    def boom(st, lg):
        raise ValueError("a fault of its own")
    r = run_sequence(kd, order, parts + [("Emech", boom)], ver, md5ok, logf=q)
    res.append(_ok("an exception in a part: CODE_FAULT with the traceback, the part's file written", r == "fault"
                   and "a fault of its own" in (kd / "CODE_FAULT").read_text()
                   and json.loads((kd / "items" / "part_Emech.json").read_text())["status"] == "code_fault"))
    r = run_sequence(kd, order, [("U", lambda st, lg: dict(x=float("nan")))], ver, md5ok, logf=q)
    res.append(_ok("a value not finite in a part is a code fault", r == "fault"))
    r = run_sequence(kd, [("C-1", lambda: dict(met=True, v=float("inf")))], parts, ver, md5ok, logf=q)
    res.append(_ok("a value not finite in a check is a code fault", r == "fault"))
    res.append(_ok("every read kept", all((kd / f"read_{i}").exists() for i in range(1, 8))))
    cr = compare_reads(kd, 1, 2)
    res.append(_ok("two reads compared bit for bit on their completed files", cr["compared"] > 0, str(cr["n_differences"])))
    cfs = sorted(p_.name for p_ in kd.glob("compare_reads_*_2.json"))
    c12 = json.loads((kd / "compare_reads_1_2.json").read_text()) if (kd / "compare_reads_1_2.json").exists() else {}
    res.append(_ok("the driver's compare of read 2 with read 1, after read 2 was saved (no file of read 2 missing)",
                   bool(c12) and not any(d.get("second") == "missing" for d in c12.get("differences", []))
                   and c12.get("compared", 0) > 0, str(cfs)))
    st = status(kd)
    res.append(_ok("status reads the end markers", st["ended"] and "CODE_FAULT" in st["markers"]))
    print(f"run selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def _toy_member(kinetic=True):
    """a member energy of the selftest's own (never (G4)): a weighted bilinear bond along two axes, with or without an
    on-site kinetic term"""
    import sympy as sp
    f = [sp.Function(f"u{i}")(ENT.T_, ENT.X_, ENT.Y_, ENT.Z_) for i in range(5)]
    T = sp.Matrix([[f[0], f[3], f[4]], [f[3], f[1], f[2]], [f[4], f[2], -f[0] - f[1]]])
    M = sp.diag(1, 2, -3)
    tot = sum(-(T * M * ENT._shift(T, {v: v + ENT.A_})).trace() for v in (ENT.X_, ENT.Y_))
    if kinetic:
        Td = T.diff(ENT.T_)
        tot += (Td * Td).trace() / 2
    return tot


def _e2e_once(tag, held):
    """the real parts, the comparison, the count and the word function end to end through the driver, on constants of
    its own (the chart (-2, 1, 1), lam = 0.2 and 0.15, K = 0.7, t = 0.11, small grids, few charges and starts, a member
    energy of its own for the structural readers); the checks are stand-ins, all met"""
    keep = dict(RD.HELD)
    RD.HELD.update(held)
    try:
        kd = KDIR / "selftest" / f"e2e_{tag}"
        if kd.exists():
            shutil.rmtree(kd)
        (kd / "src").mkdir(parents=True)
        for n in SCRIPTS:
            shutil.copy2(SCRIPTS_DIR / n, kd / "src" / n)
        freeze(kd, kd / "src")
        L = RD.load_frozen("m5_71_1_ldg.py")
        MS = RD.load_frozen("m5_71_1_maier_saupe.py")
        PU = dict(UNI.PLAN_U, ABC=(-2, 1, 1), n_starts=6, box_pin=((0.0, 2.4), (1e-4, 2.4)),
                  box_chart=((-1.2, 2.4), (1e-4, 2.4)), five_Js=(1e-4,), hess_Js=(1e-6, 1e-4), b2_grid=6, seed_starts=41,
                  hess_points=3)
        PE = dict(ENT.PLAN_E, lams=(0.2,), K=0.7, sides=(3,), seed=42, family_N=6, family_n=6, b3_starts=4,
                  Ls=(16, 32, 64, 128, 256, 512, 1024), wave_u=(0.2, 0.9, 0.4), reader_order=2,
                  member=lambda: _toy_member(True))
        import sympy as sp
        PM = dict(MF.PLAN_MF, t=0.11, lams=(0.15,), grids=(48, 64), law_Js=RD.LAW_JS, reader_order=2,
                  member=lambda: _toy_member(False),
                  landau_numbers=(sp.Rational(3, 20), sp.Rational(11, 100), sp.Rational(21, 5)), landau_points=3)
        order = [(f"C-{i}", (lambda: dict(met=True, failing_input=dict(fails=True)))) for i in range(1, 22)]
        msgs = []
        r = run_sequence(kd, order, plan_parts(L, MS, PU, PE, PM), lambda: verify_frozen(kd, kd / "src"),
                         lambda: (True, RD.REVIEW_MD5), logf=lambda m: msgs.append(m))
        tb = (kd / "CODE_FAULT").read_text()[-3000:] if (kd / "CODE_FAULT").exists() else ""
        if r != "done":
            return None, tb
        w = json.loads((kd / "items" / "words.json").read_text())
        return w["words"], json.loads((kd / "summary_run.json").read_text())
    finally:
        RD.HELD.clear()
        RD.HELD.update(keep)


def selftest_e2e():
    res = []
    out = {}
    for tag, held in (("amended", dict(H1="from_U_five", H2="added", H3="ladder")),
                      ("as_written", dict(H1="as_written", H2="as_written", H3="as_written"))):
        w, extra = _e2e_once(tag, held)
        res.append(_ok(f"end to end ({tag}): ALL_DONE", w is not None, "" if w is not None else extra))
        if w is None:
            continue
        wc = {k: {b: x["word"] for b, x in v["words"].items()} for k, v in w["conditions"].items()
              if isinstance(v, dict) and "words" in v}
        out[tag] = wc
        print(tag, json.dumps({k: v for k, v in wc.items() if k.startswith(("U-chart", "E-mf free"))})[:1500])
        print(tag, json.dumps({k: v.get("word") for k, v in w["comparison"].items()}))
        print(tag, json.dumps({k: v.get("outcomes", v.get("word")) for k, v in w["count"].items()}))
        ex = RD.with_expected(w)
        diffs = [(k, b, x["word"], x["expected"]) for k, v in ex["conditions"].items() if isinstance(v, dict)
                 for b, x in v.get("words", {}).items() if "expected" in x and not x["as_expected"]]
        diffs += [(k, "term", v.get("word"), v["expected"]) for k, v in ex["comparison"].items()
                  if "expected" in v and v.get("word") != v["expected"]]
        print(tag, "differs from section 14's expected word:", json.dumps(diffs))
        vt = w["comparison"].get("E-mf|V(E1)", {})
        print(tag, "E-mf V(E1):", vt.get("word"), json.dumps(extra.get("words", {}).get("comparison", {}).get(
            "E-mf|V(E1)", {}).get("parts", ""), default=str)[:600])
        res.append(_ok(f"({tag}) U-pin raw: B1 to B4 MET, B5 PIN, THE LAW; U-five raw B5 LACKS; sections 8 and 9 in the "
                       "summary",
                       wc.get("U-pin|raw") == dict(B1="MET", B2="MET", B3="MET", B4="MET", B5="MET BY A STATED PIN",
                                                   law="THE LAW") and wc.get("U-five|raw", {}).get("B5") == "LACKS"
                       and extra.get("section_8", {}).get("statements") and extra.get("section_9", {}).get("line")))
    if len(out) == 2:
        a, b = out["amended"], out["as_written"]
        res.append(_ok("as written: U-chart projected B5, E-mf free B2 and projected B5 NOT SHOWN for want of a step; "
                       "amended: each read by the rule",
                       b["U-chart|projected"]["B5"] == "NOT SHOWN" and b["E-mf free|projected|lam=0.15"]["B5"] == "NOT SHOWN"
                       and b["E-mf free|raw|lam=0.15"]["B2"] == "NOT SHOWN" and a["U-chart|projected"]["B5"] != "NOT SHOWN"
                       and a["E-mf free|projected|lam=0.15"]["B5"] != "NOT SHOWN"
                       and a["E-mf free|raw|lam=0.15"]["B2"] != "NOT SHOWN",
                       f"{a['U-chart|projected']['B5']} {a['E-mf free|projected|lam=0.15']['B5']} "
                       f"{a['E-mf free|raw|lam=0.15']['B2']}"))
    print(f"run e2e selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def main():
    ap = argparse.ArgumentParser()
    for m in ("selftest", "selftest-e2e", "freeze", "launch", "run", "words", "status"):
        ap.add_argument(f"--{m}", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.selftest_e2e:
        sys.exit(0 if selftest_e2e() else 1)
    if a.freeze:
        ok, got = check_md5()
        if not ok:
            print(f"REFUSED: the review's md5 is {got}")
            sys.exit(1)
        for n, pin in RD.PINS.items():
            if RD.sha256_file(SCRIPTS_DIR / n) != pin:
                print(f"REFUSED: {n} is not at its pin")
                sys.exit(1)
        ident, man = freeze()
        print(f"frozen: identity {ident}")
        return
    if a.launch:
        print(f"launched: pid {launch()}")
        return
    if a.run:
        if not RD.FROZEN:
            print("the run starts only from the frozen copies (<run folder>/scripts_frozen/m5_71_3_run.py --run)")
            sys.exit(2)
        L = RD.load_frozen("m5_71_1_ldg.py")
        MS = RD.load_frozen("m5_71_1_maier_saupe.py")
        r = run_sequence(KDIR, CTL.check_order(L, MS), plan_parts(L, MS), lambda: verify_frozen(), check_md5)
        sys.exit(0 if r == "done" else 1)
    if a.words:
        if not (KDIR / "ALL_DONE").exists():
            print("no ALL_DONE: the words are read only after the run ended")
            sys.exit(1)
        print(json.dumps(RD.with_expected(RD.words_from_files(KDIR / "items")), indent=1, default=str)[:20000])
        return
    if a.status:
        print(json.dumps(status(), indent=1))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
