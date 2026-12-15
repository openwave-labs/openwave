"""M5.71.2, the driver (m5_71_2_task_details.md, TASK PLANNING sections 5 to 7 and 13): the md5 of the review before the
first step, the copy and hash of every script of the run, the checks with three tries each, then the single orbit, the
claim, Part R, Part B, (d), (e) and section 13 in the plan's order, the words of sections 5 and 13 from one function of
the result files, the summary, the reads kept after a code fault.

EQUATIONS FIRST
---------------
    No equation of its own. The identity of the run: sha256 over the sorted lines "<sha256 of the file>  <name>" of
    the eight files of the run (the seven scripts of this task and M5.71.1's m5_71_1_ldg.py, whose own sha256 must
    equal the pin of C-25). The words, as one function (words_from_files) of the result files, by the rules of
    m5_71_2_controls (word_single, word_part, word_whole_claim, word_part_R, word_condition, word_v2), each with
    its guarding checks (GUARDS); a check read partly inside a part (C-10, C-23, C-29) is met only when both of its
    parts are.

EQUATION-TO-CODE MAP
--------------------
    the review's pin                       REVIEW_PATH, REVIEW_MD5, check_md5
    the freeze and its checks              freeze, manifest_of, identity_of, verify_frozen
    the checks, the tries, the parts       run_checks, run_parts, run_sequence, plan_parts
    the words and the summary              words_from_files (in m5_71_2_controls, with claim_records, r_records,
                                           v2_records)
    the tries                              run_sequence: a new try of a check not met needs a logged defect
                                           (try_changes.json) and a changed frozen set
    the reads                              next_read, keep_read, compare_reads
    the atomic result files                ORB.write_json

MODES
-----
    python3 -I m5_71_2_run.py --selftest            (refusals, the word function, the sequence, on inputs of its own)
    python3 -I m5_71_2_run.py --selftest-e2e        (the real parts end to end on inputs of its own)
    python3 -I m5_71_2_run.py --cost                (the cost of the large parts, on toys of its own)
    python3 -I m5_71_2_run.py --freeze              (checks the md5, copies the eight files to <run folder>/scripts_frozen)
    python3 -I <run folder>/scripts_frozen/m5_71_2_run.py --run      (from the frozen copies; launched detached)
    python3 -I <run folder>/scripts_frozen/m5_71_2_run.py --words    (the words again from the result files)
    python3 -I <run folder>/scripts_frozen/m5_71_2_run.py --status   (whether the run has ended, and how)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import m5_71_2_orbit as ORB  # noqa: E402  (own_dirs at its import)
import m5_71_2_class as CLS  # noqa: E402
import m5_71_2_rigid as RIG  # noqa: E402
import m5_71_2_conditions as CND  # noqa: E402
import m5_71_2_v2_check as V2  # noqa: E402
import m5_71_2_controls as CTL  # noqa: E402

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

KDIR = ORB.KDIR
FROZEN = ORB.FROZEN
RDIR = KDIR.parents[2]
SCRIPTS_DIR = RDIR / "scripts"
REVIEW_PATH = RDIR.parent / "theory" / "duda_2026-12-14_superfluid_liquid_crystals_v2_0" / "SuperfluidLC_v2.0.pdf"
REVIEW_MD5 = "62a105d64881c1bd6820085535a92505"
SCRIPTS = ("m5_71_2_orbit.py", "m5_71_2_class.py", "m5_71_2_rigid.py", "m5_71_2_conditions.py", "m5_71_2_v2_check.py",
           "m5_71_2_controls.py", "m5_71_2_run.py", "m5_71_1_ldg.py")
MAX_TRIES = 3
EL = np.array([0.0, 0.0, 1.0])
write_json = ORB.write_json


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def check_md5(path=REVIEW_PATH, pin=REVIEW_MD5):
    try:
        got = md5_file(path)
    except OSError as exc:
        return False, f"cannot read the review: {exc}"
    return got == pin, got


# ============================================================================ the freeze
def manifest_of(folder):
    return {n: ORB.sha256_file(Path(folder) / n) for n in SCRIPTS}


def identity_of(man):
    lines = "".join(f"{man[n]}  {n}\n" for n in sorted(man))
    return hashlib.sha256(lines.encode()).hexdigest()


def freeze(kdir=KDIR, src=SCRIPTS_DIR):
    """copy the eight files to <run folder>/scripts_frozen with MANIFEST.txt and IDENTITY.txt; an earlier frozen
    set is kept under its identity"""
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


def verify_frozen(kdir=KDIR, src=SCRIPTS_DIR, pin=V2.PIN_SHA256):
    """every frozen file against its manifest, the identity against the manifest, the frozen m5_71_1_ldg.py against
    the pin of C-25, the tracked files identical to the frozen copies (a script changed after the freeze is refused)"""
    dst = Path(kdir) / "scripts_frozen"
    try:
        lines = (dst / "MANIFEST.txt").read_text().splitlines()
        rec = {ln.split("  ")[1]: ln.split("  ")[0] for ln in lines if ln.strip()}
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
    if now["m5_71_1_ldg.py"] != pin:
        return False, f"the frozen m5_71_1_ldg.py has sha256 {now['m5_71_1_ldg.py']}, not the pin", None
    tracked = manifest_of(src)
    if tracked != now:
        return False, f"a script changed after the freeze: {[n for n in SCRIPTS if tracked[n] != now[n]]}", None
    return True, ident, now


# ============================================================================ non-finite values in a part
def _nonfinite(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _nonfinite(v, f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _nonfinite(v, f"{path}[{i}]")
    elif isinstance(x, (float, np.floating)) and not math.isfinite(float(x)):
        yield path


# ============================================================================ the reads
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
    """every number the first read completed (its files with status done), against the second, bit for bit"""
    da, db = Path(kdir) / f"read_{a}" / "items", Path(kdir) / f"read_{b}" / "items"
    diffs, compared = [], 0
    skip = {"/identity", "/read", "/tries_not_met", "/runs"}
    for fa in sorted(da.glob("*.json")):
        if fa.name == "words.json":
            continue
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
def run_checks(kdir, order, ident, read, tries, retried=(), logf=log):
    """every check once; a check ALWAYS ends with its result file; an exception is a code fault. A check not met
    counts a try at its first run and at a launch that logs a defect for it (`retried`); a check not met with no
    defect of a script logged is FINAL at that try (section 6: no word for what it guards; section 7: between tries
    only a defect of a script changes, so a further try would change nothing): recorded, and the run goes on. A
    repeat of the whole run (after a code fault) reruns the check without counting a try."""
    items = Path(kdir) / "items"
    unmet = []
    for cid, fn in order:
        logf(f"check {cid}: start")
        t0 = time.time()
        try:
            r = fn()
        except Exception:
            tb = traceback.format_exc()
            write_json(items / f"check_{cid}.json", dict(id=cid, status="code_fault", traceback=tb, identity=ident,
                                                        read=read))
            return "fault", (f"check {cid}", tb)
        t = tries.setdefault(cid, dict(tries_not_met=0, runs=0, history=[]))
        first = not t["history"]
        counted = first or cid in retried
        t["runs"] += 1
        if not r.get("met") and counted:
            t["tries_not_met"] += 1
        final = (not r.get("met")) and cid not in retried
        t["history"].append(dict(read=read, identity=ident, met=bool(r.get("met")), counted=bool(counted),
                                 final=bool(final)))
        extra = {}
        if not r.get("met"):
            extra = dict(final=bool(final or t["tries_not_met"] >= MAX_TRIES), tries_used=t["tries_not_met"],
                         reason=("no defect of a script found; nothing may change between tries" if final else
                                 "a try after a logged defect"))
        write_json(items / f"check_{cid}.json", dict(r, id=cid, status="done", tries_not_met=t["tries_not_met"],
                                                    runs=t["runs"], identity=ident, read=read, **extra))
        (Path(kdir) / "timing").mkdir(exist_ok=True)
        (Path(kdir) / "timing" / f"read{read}_check_{cid}.txt").write_text(f"{time.time() - t0:.1f} s\n")
        logf(f"check {cid}: met = {r.get('met')}, tries not met {t['tries_not_met']}; failing input fails = "
             f"{(r.get('failing_input') or {}).get('fails')}")
        if not r.get("met"):
            unmet.append(cid)
    return "ok", unmet


def run_parts(kdir, parts, verify, ident, read, logf=log):
    """the parts in order; each ALWAYS ends with its result file; an exception or a value not finite is a code fault"""
    items = Path(kdir) / "items"
    state = {}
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
            bad = list(_nonfinite(res))
            if bad:
                raise ORB.CodeFault(f"part {k}: values not finite at {bad[:10]}")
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


def plan_parts(frozen_ldg_path):
    """the parts in the plan's order: the single orbit, the claim, Part R, Part B, (d), (e), section 13"""
    def p13(state, lg):
        L, info = V2.load_frozen(frozen_ldg_path)
        if L is None:
            raise ORB.CodeFault(f"section 13: the frozen script's sha256 is {info['sha256']}")
        return V2.part_v2(L, info, log=lg)

    return [("orbit", lambda st, lg: ORB.part_single_orbit(log=lg)),
            ("claim", lambda st, lg: CLS.part_claim(log=lg)),
            ("R", lambda st, lg: RIG.part_R(log=lg)),
            ("B", lambda st, lg: CND.part_B(claim=st.get("claim"), partR=st.get("R"), log=lg)),
            ("d", lambda st, lg: ORB.part_d(log=lg)),
            ("e", lambda st, lg: ORB.count_e()),
            ("v2", p13)]


def run_sequence(kdir, order, parts, verify, md5_check, logf=log):
    """the whole run in one process: the md5, the frozen set, the checks (three tries each), the parts, the words,
    the summary, ALL_DONE; CODE_FAULT on an exception; CHECKS_NOT_MET records the checks not met at this read (final
    unless a defect is logged), and the parts run in the same launch"""
    kdir = Path(kdir)
    items = kdir / "items"
    for marker in ("CODE_FAULT", "ALL_DONE", "CHECKS_NOT_MET", "REFUSED", "CHECKS_ENDED", "summary_run.json"):
        if (kdir / marker).exists():
            (kdir / marker).unlink()
    ok, got = md5_check()
    if not ok:
        (kdir / "REFUSED").write_text(f"the review's md5 is {got}, not the pin {REVIEW_MD5}\n")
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
    n_next = 1
    while (kdir / f"read_{n_next}").exists():
        n_next += 1
    tcf = kdir / "try_changes.json"
    entry = (json.loads(tcf.read_text()) if tcf.exists() else {}).get(str(n_next))
    retried = ()
    if entry:
        # a further try of a check not met: only after a logged defect and a changed frozen set (section 7)
        named = [c for c in entry.get("checks", []) if c in tries and tries[c]["history"]
                 and not tries[c]["history"][-1]["met"]]
        same = [c for c in named if tries[c]["history"][-1]["identity"] == ident]
        spent = [c for c in named if tries[c]["tries_not_met"] >= MAX_TRIES]
        if not entry.get("defect") or not entry.get("scripts") or not named or same or spent:
            why = ("the logged defect names no script or no check not met" if not (entry.get("defect") and
                   entry.get("scripts") and named) else
                   (f"the frozen set is the one of the try not met ({same}): no script changed" if same else
                    f"three tries already used ({spent})"))
            (kdir / "REFUSED").write_text(f"a new try: {why}\n")
            logf(f"REFUSED: {why}")
            return "refused"
        retried = tuple(named)
        logf(f"try of {named}: the defect fixed: {entry['defect']}; scripts changed: {entry['scripts']}")
    n = next_read(kdir)
    logf(f"identity of the run: {ident}; read {n}")
    if items.exists() and any(items.iterdir()):
        m = 1
        while (kdir / f"items_before_{m}").exists():
            m += 1
        shutil.move(str(items), str(kdir / f"items_before_{m}"))
    items.mkdir(parents=True, exist_ok=True)
    status, info = run_checks(kdir, order, ident, n, tries, retried, logf)
    write_json(tf, tries)
    if status == "fault":
        (kdir / "CODE_FAULT").write_text(f"{info[0]}\n{info[1]}")
        logf(f"CODE_FAULT in {info[0]}")
        keep_read(kdir, n)
        return "fault"
    if info:
        (kdir / "CHECKS_NOT_MET").write_text(
            "".join(f"{c}: not met at this read, tries used {tries[c]['tries_not_met']} of {MAX_TRIES}; final unless a "
                    f"defect of a script is found and logged; the run goes on, no word for what it guards\n"
                    for c in info))
        logf(f"checks not met, final at this read (no defect of a script logged), recorded: {info}; the parts run")
    (kdir / "CHECKS_ENDED").write_text(f"read {n}\n")
    status, info = run_parts(kdir, parts, verify, ident, n, logf)
    if status == "fault":
        (kdir / "CODE_FAULT").write_text(f"{info[0]}\n{info[1]}")
        logf(f"CODE_FAULT in {info[0]}")
        keep_read(kdir, n)
        return "fault"
    try:
        words = words_from_files(items)
        write_json(items / "words.json", dict(words, identity=ident, read=n))
        summary = dict(task="M5.71.2", review_md5=got, identity=ident, read=n, scripts=man, words=words,
                       check_tries=tries)
        write_json(kdir / "summary_run.json", summary)
    except Exception:
        tb = traceback.format_exc()
        (kdir / "CODE_FAULT").write_text(f"the word step\n{tb}")
        logf("CODE_FAULT in the word step")
        keep_read(kdir, n)
        return "fault"
    (kdir / "ALL_DONE").write_text(f"identity {ident}\nread {n}\n")
    keep_read(kdir, n)
    logf("ALL_DONE")
    return "done"


# ============================================================================ the words, from the result files
words_from_files = CTL.words_from_files  # the one reader, in m5_71_2_controls (C-14 reads its synthetic files with it)


# ============================================================================ status
def status(kdir=KDIR):
    k = Path(kdir)
    marks = [m for m in ("ALL_DONE", "CODE_FAULT", "CHECKS_NOT_MET", "REFUSED", "CHECKS_ENDED") if (k / m).exists()]
    ended = any(m in marks for m in ("ALL_DONE", "CODE_FAULT", "REFUSED"))
    return dict(ended=ended, markers=marks)


# ============================================================================ selftest (inputs of its own)
_ok = ORB._ok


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
    # the refusals
    ok, got = check_md5(REVIEW_PATH, "0" * 32)
    res.append(_ok("refusal: a wrong md5 pin is refused", not ok))
    ok, got = check_md5(REVIEW_PATH)
    res.append(_ok("the review's md5 equals the pin (read only)", ok, got))
    ident, man = freeze(kd, base / "src")
    ok, _, _ = verify_frozen(kd, base / "src")
    res.append(_ok("freeze then verify: accepted", ok))
    (base / "src" / "m5_71_2_rigid.py").write_text((base / "src" / "m5_71_2_rigid.py").read_text() + "\n# changed\n")
    ok, why, _ = verify_frozen(kd, base / "src")
    res.append(_ok("refusal: a script changed after the freeze", not ok and "changed after the freeze" in why, why))
    shutil.copy2(SCRIPTS_DIR / "m5_71_2_rigid.py", base / "src" / "m5_71_2_rigid.py")
    b = bytearray((base / "src" / "m5_71_1_ldg.py").read_bytes())
    b[200] = (b[200] + 1) % 256
    (base / "src" / "m5_71_1_ldg.py").write_bytes(bytes(b))
    freeze(kd, base / "src")
    ok, why, _ = verify_frozen(kd, base / "src")
    res.append(_ok("refusal: a frozen m5_71_1_ldg.py whose sha256 is not the pin", not ok and "not the pin" in why, why))
    shutil.copy2(SCRIPTS_DIR / "m5_71_1_ldg.py", base / "src" / "m5_71_1_ldg.py")
    freeze(kd, base / "src")
    ok, _, _ = verify_frozen(kd, base / "src")
    res.append(_ok("after the files are restored and frozen again: accepted", ok))
    (kd / "scripts_frozen" / "m5_71_2_orbit.py").write_text("# altered\n")
    ok, why, _ = verify_frozen(kd, base / "src")
    res.append(_ok("refusal: a frozen copy altered", not ok and "frozen copy changed" in why, why))
    freeze(kd, base / "src")
    # the sequence with stand-in checks and parts (records of its own)
    ver = lambda: verify_frozen(kd, base / "src")  # noqa: E731
    md5ok = lambda: (True, REVIEW_MD5)  # noqa: E731
    order = [("C-1", lambda: dict(met=True, failing_input=dict(fails=True))),
             ("C-2", lambda: dict(met=True, failing_input=dict(fails=True)))]
    parts = [("orbit", lambda st, lg: dict(statements=dict(a1=dict(sym_ok=True, num_ok=True))))]
    r = run_sequence(kd, order, parts, ver, md5ok, logf=lambda m: None)
    res.append(_ok("sequence on stand-ins ends with ALL_DONE", r == "done" and (kd / "ALL_DONE").exists()
                   and (kd / "items" / "check_C-1.json").exists() and (kd / "items" / "part_orbit.json").exists()))
    r = run_sequence(kd, order, parts, ver, lambda: (False, "x"), logf=lambda m: None)
    res.append(_ok("sequence refuses a wrong md5 (REFUSED, nothing run)", r == "refused" and (kd / "REFUSED").exists()))
    order2 = order + [("C-3", lambda: dict(met=False, failing_input=dict(fails=True)))]
    r = run_sequence(kd, order2, parts, ver, md5ok, logf=lambda m: None)
    c3 = json.loads((kd / "items" / "check_C-3.json").read_text())
    res.append(_ok("a check not met with no logged defect is final at its try; the parts run in the same launch",
                   r == "done" and (kd / "CHECKS_NOT_MET").exists() and c3["final"] and c3["tries_used"] == 1
                   and "no defect of a script found" in c3["reason"] and (kd / "items" / "part_orbit.json").exists()))
    r = run_sequence(kd, order2, parts, ver, md5ok, logf=lambda m: None)
    t3 = json.loads((kd / "check_tries.json").read_text())["C-3"]
    res.append(_ok("a repeat of the whole run (no logged defect) reruns the check without counting a try",
                   r == "done" and t3["tries_not_met"] == 1 and t3["runs"] == 2))

    def log_try(k):
        n_next = 1
        while (kd / f"read_{n_next}").exists():
            n_next += 1
        tcf = kd / "try_changes.json"
        tc = json.loads(tcf.read_text()) if tcf.exists() else {}
        tc[str(n_next)] = dict(defect=f"a defect of its own, {k}", scripts=["m5_71_2_rigid.py"], checks=["C-3"])
        write_json(tcf, tc)

    for k in range(2):
        log_try(k)
        if k == 0:
            r = run_sequence(kd, order2, parts, ver, md5ok, logf=lambda m: None)
            res.append(_ok("refusal: a logged defect with no script changed", r == "refused"
                           and "no script changed" in (kd / "REFUSED").read_text()))
        (base / "src" / "m5_71_2_rigid.py").write_text((base / "src" / "m5_71_2_rigid.py").read_text() + f"\n# try {k}\n")
        freeze(kd, base / "src")
        r = run_sequence(kd, order2, parts, ver, md5ok, logf=lambda m: None)
    res.append(_ok("two further tries, each after its logged defect and a changed frozen set: three tries counted",
                   r == "done" and json.loads((kd / "check_tries.json").read_text())["C-3"]["tries_not_met"] == 3))
    log_try(2)
    (base / "src" / "m5_71_2_rigid.py").write_text((base / "src" / "m5_71_2_rigid.py").read_text() + "\n# try 2\n")
    freeze(kd, base / "src")
    r = run_sequence(kd, order2, parts, ver, md5ok, logf=lambda m: None)
    res.append(_ok("refusal: a fourth try", r == "refused" and "three tries" in (kd / "REFUSED").read_text()))
    shutil.copy2(SCRIPTS_DIR / "m5_71_2_rigid.py", base / "src" / "m5_71_2_rigid.py")
    freeze(kd, base / "src")
    (kd / "try_changes.json").unlink()

    def boom(st, lg):
        raise ValueError("a fault of its own")
    r = run_sequence(kd, order, parts + [("claim", boom)], ver, md5ok, logf=lambda m: None)
    res.append(_ok("an exception in a part: CODE_FAULT with the traceback, the part's file written", r == "fault"
                   and (kd / "CODE_FAULT").exists() and "a fault of its own" in (kd / "CODE_FAULT").read_text()
                   and json.loads((kd / "items" / "part_claim.json").read_text())["status"] == "code_fault"))
    r = run_sequence(kd, order, [("orbit", lambda st, lg: dict(x=float("nan")))], ver, md5ok, logf=lambda m: None)
    res.append(_ok("a value not finite in a part is a code fault", r == "fault"))
    res.append(_ok("every read kept", all((kd / f"read_{i}").exists() for i in range(1, 7))))
    st = status(kd)
    res.append(_ok("status reads the end markers", st["ended"] and "CODE_FAULT" in st["markers"]))
    # the word function on synthetic result files of its own
    wi = base / "words_items"
    wi.mkdir()
    for c in sum(CTL.GUARDS.values(), []):
        if c.startswith("C-"):
            write_json(wi / f"check_{c}.json", dict(id=c, status="done", met=(c != "C-6")))
    write_json(wi / "part_orbit.json", dict(status="done", result=dict(statements=dict(
        a0=dict(sym_ok=True, num_ok=None), a1=dict(sym_ok=True, num_ok=True), a2=dict(sym_ok=False, num_ok=False, counterexample=dict(row=1)),
        a3=dict(sym_ok=True, num_ok=False), a4=dict(sym_ok=True, num_ok=True), a6=dict(sym_ok=True, num_ok=True)))))
    w = CTL.words_from_files(wi)
    so = w["single_orbit"]
    res.append(_ok("word function: CONFIRMED, REFUTED, paths apart, a failed guard, a missing part",
                   so["a1"]["word"] == "CONFIRMED" and so["a2"]["word"] == "REFUTED" and so["a3"]["word"] == "no word"
                   and so["a6"]["word"] == "no word" and so["d1"]["word"] == "no word"
                   and w["claim"]["word"] == "no word", str({k: v["word"] for k, v in so.items()})))
    # the section 13 records on a synthetic record of its own (one barrier outside its bar on both paths, the end's
    # paths apart)
    vrec = CTL._syn_v2(end_agree=False, barrier_01=0.2400, string_03=0.1322)
    vr = CTL.v2_records(vrec)
    okc = {c: True for c in sum(CTL.GUARDS.values(), [])}
    wv = {k: CTL.word_v2(r_, CTL.GUARDS["v2"], okc)["word"] for k, r_ in vr.items()}
    res.append(_ok("section 13 records: reproduced, differs, paths apart, a missing path, the end's paths apart",
                   wv["barrier_0.02"] == "REPRODUCED" and wv["barrier_0.1"] == "DIFFERS" and wv["barrier_0.3"] == "no word"
                   and wv["barrier_0.5"] == "no word" and wv["end"] == "no word" and wv["barrier_J0"] == "REPRODUCED",
                   str(wv)))
    vr = CTL.v2_records(CTL._syn_v2(end_agree=True))
    res.append(_ok("section 13 records: the end's paths agreeing inside the bar read REPRODUCED",
                   CTL.word_v2(vr["end"], CTL.GUARDS["v2"], okc)["word"] == "REPRODUCED"))
    print(f"run selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def selftest_e2e():
    """the real part functions, end to end through the driver and the word function, on inputs of the selftest's
    own: an orbit instance and numbers of its own, weighted energies outside both classes, step lists of its own,
    constants of its own for Part B, a toy chart (A, B, C) = (-2, 1, 1) for section 13; the checks are stand-ins"""
    import sympy as sp
    res = []
    kd = KDIR / "selftest" / "e2e"
    if kd.exists():
        shutil.rmtree(kd)
    (kd / "src").mkdir(parents=True)
    for n in SCRIPTS:
        shutil.copy2(SCRIPTS_DIR / n, kd / "src" / n)
    freeze(kd, kd / "src")
    x = sp.symbols("x", positive=True)
    toy_steps = lambda: [dict(name="toy identity", kind="identity", sym=lambda: ((x + 1) ** 2, x**2 + 2 * x + 1),  # noqa: E731
                              num=lambda r: (lambda u: ((u + 1) ** 2, u * u + 2 * u + 1, (abs(u) + 1) ** 2))(r.normal()))]
    inst = dict(m=sp.Rational(5, 4), w=sp.Rational(3, 2), c=sp.Integer(2), a=sp.Rational(7, 5), b=sp.Rational(2, 3),
                P=(sp.Rational(1, 2), -1, sp.Rational(3, 4)), Q=(sp.Rational(-2, 3), sp.Rational(1, 5), 1))
    le = ORB.leading_exponent(x**2, x)

    def laws_stub():
        return dict(a1_identity=True, a1_exponent=le, a2_identity=True, a2_root_ok=True, a2_series="stub",
                    a2_exponent=le, a3_critical=[], a3_identity=True, a3_ratio_one=True)

    Pso = dict(ORB.SINGLE, m=0.8, w=1.9, ratios=(0.2, 0.7), E=0.6, L_fixL=(0.05,), a6_seed=4401, g_values=(50.0,),
               d1_author=0.2, d1_author_halfunit=0.005)
    PA = dict(CLS.PLAN_A, weights=1.75 + np.arange(4) / 4,
              c8=dict(seed=9901, n_ens=20, n_max=5, bar=1e-12), c8_eq=dict(seed=9902, ratios=(0.4,), n_samp=2000,
                                                                          eq_bar=1e-12, n_se=5.0),
              c10=dict(CLS.PLAN_A["c10"], seed=9903, N=4, n_starts=2, held_J=(1e-4, 0.3)),
              c11=dict(CLS.PLAN_A["c11"], seed=9904, ch=(0.0, 0.6), n_samp=2000),
              c17=dict(CLS.PLAN_A["c17"], seed=9905, n_samp=2000))
    PR = dict(RIG.PLAN_R, N=3, n_starts=2, inertias=((0.9, 1.3, 1.8), (1.8, 1.3, 0.9)), weights=(1.0, 1.2, 1.4),
              seed_starts=9906, lam=0.19, c19=dict(RIG.PLAN_R["c19"], I=(0.9, 1.3, 1.8)),
              c20=dict(RIG.PLAN_R["c20"], seed=9907, n_single=500, n_ens=20, n_max=5, eq_seed=9909, eq_n=2000))
    PB = dict(CND.PLAN_B, k=0.6, I0=1.3, kap=0.27, seed=9908, Js=tuple(float(10.0 ** (-10 + i / 5)) for i in range(6)),
              b5=dict(k=0.6, I0=1.3, tau=0.5, J=1e-5, g_min=0.9, g_saddle=0.0))
    PV = dict(V2.PLAN_V2, ABC=(-2, 1, 1), S0=sp.Rational(4, 3), rot_guess=(-2 / 3, 2.0),
              saddle_point=(sp.Rational(1, 2), sp.Rational(3, 2)), J_read=(1e-12, 0.05, 0.2), J_string=(0.05, 0.2))
    ldg = kd / "scripts_frozen" / "m5_71_1_ldg.py"

    def pv2(st, lg):
        L, info = V2.load_frozen(ldg)
        return V2.part_v2(L, info, P=PV, log=lg)

    parts = [("orbit", lambda st, lg: ORB.part_single_orbit(Pso, lg, inst=inst, laws_fn=laws_stub)),
             ("claim", lambda st, lg: CLS.part_claim(PA, log=lg, steps=dict(A1=toy_steps, A2a=toy_steps, A2b=toy_steps))),
             ("R", lambda st, lg: RIG.part_R(PR, lg, steps=dict(Ra=toy_steps, Rb=toy_steps, Rc=toy_steps), lam_value=sp.Rational(19, 100))),
             ("B", lambda st, lg: CND.part_B(PB, claim=st.get("claim"), partR=st.get("R"), log=lg)),
             ("d", lambda st, lg: ORB.part_d(Pso, lg)),
             ("e", lambda st, lg: ORB.count_e()),
             ("v2", pv2)]
    order = [(f"C-{i}", (lambda: dict(met=True, failing_input=dict(fails=True)))) for i in range(1, 30)]
    msgs = []
    r = run_sequence(kd, order, parts, lambda: verify_frozen(kd, kd / "src"), lambda: (True, REVIEW_MD5),
                     logf=lambda m: msgs.append(m))
    tb = (kd / "CODE_FAULT").read_text()[-3000:] if (kd / "CODE_FAULT").exists() else ""
    res.append(_ok("end to end on inputs of its own: the real parts and the word function end with ALL_DONE",
                   r == "done", tb))
    if r == "done":
        w = json.loads((kd / "items" / "words.json").read_text())
        keys = ("single_orbit", "claim_parts", "claim", "R_parts", "R", "conditions", "v2", "count_e")
        res.append(_ok("the words file holds every family of words", all(k in w for k in keys),
                       str([k for k in keys if k not in w])))
    print(f"run e2e selftest: {sum(res)} of {len(res)} passed", flush=True)
    return all(res)


def measure_costs():
    """the cost of the large parts, measured on toys of its own (never on the plan's problems); written under the run
    folder only"""
    import sympy as sp
    out = {}

    def tm(f):
        t0 = time.time()
        f()
        return time.time() - t0

    rng = np.random.default_rng(6060)
    N = 8
    kap = 1.75 + np.arange(N) / 4
    prob = CLS.class_problem(N, held=False, weights=kap, J=1.0)
    out["class_start_free_s"] = tm(lambda: CLS.run_selection(prob, rng, 5)) / 5
    Pt, Qt = CLS.target_toy(N, 1e-6, 0.7, phases=(0.2, 1.0, 1.9, 2.5))
    prob = CLS.target_problem(N, 1e-6, 0.7, Pt, Qt)
    out["class_start_held_toy_s"] = tm(lambda: CLS.run_selection(prob, rng, 5)) / 5
    out["both_tensors_s"] = tm(lambda: CLS.both_tensors(*CLS.circles(np.ones(8), np.arange(8)), EL))
    w8 = 0.9 + np.arange(N) / 5
    out["rigid_pin_start_s"] = tm(lambda: RIG.weighted_pin(1.0, N, rng, 5, w8)) / 5
    out["rigid_free_start_s"] = tm(lambda: RIG.weighted_free(1.0, N, rng, 3, (0.9, 1.3, 1.8), w8)) / 3
    Rs = RIG.haar_rotations(rng, N)
    out["free_turning_8_entities_s"] = tm(lambda: RIG.free_turning_dev(list(Rs), [np.array([0, 0, 0.5])] * N, (0.9, 1.3, 1.8),
                                                                       np.ones(N), 0.19, 0.5 / 1.8))
    P21 = dict(RIG.PLAN_R["c21"], k=0.6, I0=1.1, lam=0.21, kap=0.3, seed=6061, n_starts=20, Js=(1e-10,))
    out["c21_toy_charge_20_starts_s"] = tm(lambda: RIG.toy_ladder("L", P21))
    PB = dict(CND.PLAN_B, k=0.6, I0=1.3, seed=6062)
    out["partB_toy_11_charges_s"] = tm(lambda: CND.ladder("T-half", PB))
    out["turning_1e6_circles_s"] = tm(lambda: CLS.turning_dev(*CLS.circles(*CLS.circles_sampled(0.4, rng, 1000000)), 1.0, 64))
    out["sample_attaining_1e6_s"] = tm(lambda: CLS.sample_attaining(0.45, 6063, 1000000))
    out["search_1e4_ensembles_toy_s"] = tm(lambda: CLS.search_bound(6064, 10000, 50, factor=2.0))
    out["single_states_1e5_s"] = tm(lambda: RIG.single_state_bound(rng, 100000, (0.9, 1.3, 1.8)))
    out["rigid_ensembles_1e4_s"] = tm(lambda: RIG.search_free(rng, 10000, 50, (0.9, 1.3, 1.8)))
    out["remarks_1e6_s"] = tm(lambda: CLS.remarks(dict(CLS.PLAN_A, c17=dict(CLS.PLAN_A["c17"], seed=6065, J=2e-3))))
    L, info = V2.load_frozen(V2.frozen_path_for_selftest())
    Vt = V2.chart_V(L, (-2, 1, 1))
    S0 = sp.Rational(4, 3)
    E0 = L.poly_Sd(Vt, S0)
    t0 = time.time()
    pts, b = V2.build_points(L, E0, Vt, (0.05, 0.2), 1e-3, (-2 / 3, 2.0), S0)
    out["v2_build_points_toy_s"] = time.time() - t0
    out["v2_reading_with_string_toy_s"] = tm(lambda: V2.read_at(L, E0, 0.2, pts[0.2], True))
    out["v2_end_toy_s"] = tm(lambda: V2.read_end(L, E0, (b["S01"], b["d01"]), rot_guess=(-2 / 3, 2.0)))
    out["sym_identities_instance_s"] = tm(lambda: ORB.sym_identities(dict(
        m=sp.Rational(5, 4), w=sp.Rational(3, 2), c=sp.Integer(2), a=sp.Rational(7, 5), b=sp.Rational(2, 3),
        P=(sp.Rational(1, 2), -1, sp.Rational(3, 4)), Q=(sp.Rational(-2, 3), sp.Rational(1, 5), 1))))
    write_json(KDIR / "cost_measured.json", out)
    for k, v in out.items():
        print(f"{k}: {v:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-e2e", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.selftest_e2e:
        sys.exit(0 if selftest_e2e() else 1)
    if a.cost:
        measure_costs()
        return
    if a.freeze:
        ok, got = check_md5()
        if not ok:
            print(f"REFUSED: the review's md5 is {got}")
            sys.exit(1)
        ident, man = freeze()
        print(f"frozen: identity {ident}")
        for n in sorted(man):
            print(f"  {man[n]}  {n}")
        return
    if a.run:
        if not FROZEN:
            print("the run starts only from the frozen copies (<run folder>/scripts_frozen/m5_71_2_run.py --run)")
            sys.exit(2)
        order, state = CTL.check_order(KDIR / "scripts_frozen" / "m5_71_1_ldg.py")
        order = [(c, (CTL.c_14_rules if c == "C-14" else f)) for c, f in order]
        parts = plan_parts(KDIR / "scripts_frozen" / "m5_71_1_ldg.py")
        r = run_sequence(KDIR, order, parts, lambda: verify_frozen(), check_md5)
        sys.exit(0 if r == "done" else 1)
    if a.words:
        if not (KDIR / "ALL_DONE").exists():
            print("no ALL_DONE: the words are read only after the run ended")
            sys.exit(1)
        print(json.dumps(words_from_files(KDIR / "items"), indent=1, default=str)[:20000])
        return
    if a.status:
        print(json.dumps(status(), indent=1))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
