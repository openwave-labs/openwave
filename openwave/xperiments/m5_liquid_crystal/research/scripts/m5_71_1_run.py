"""M5.71.1, the driver (m5_71_1_task_details.md, TASK PLANNING sections 8 to 10): the md5 of the review before the
first step, the copy and hash of every script of the run, the plan's constants checked against the first frozen set,
the controls with three tries each, items 1 to 5 in order, the words of section 8 from one function of the result
files, the summary, the reads kept and compared after a code fault.

EQUATIONS FIRST
---------------
    No equation of its own. The words of section 8, as one function (word_of) of a scored record and the controls:
    REPRODUCED      every control guarding the number met (C-13 always among them; a control's parts read inside an
                    item fold into its met flag), the deciding path inside its bar (both paths where the row says
                    so), the second path agreeing within its control's bar;
    DIFFERS         the same controls met, outside the bar on both paths, the paths agreeing;
    NOT REPRODUCIBLE FROM THE TEXT   a definition the number needs is missing;
    no word         a control guarding the number not met, the paths apart beyond their control's bar, a single path
                    where the plan gives two, or a case none of the above covers (the word withheld).
    The exception for 5b: path A is guarded by C-12 (d) alone; when (d) is not met the word rests on path B
    (validated by C-12 (a) to (c)); lam_* and the sign row are read on path B with C-12 (d) as their second path.
    The exact statements 4a (i) to (iv): REPRODUCED when the symbolic route gives the identity and all 1,000 rational
    instances agree; DIFFERS when the route fails and an instance confirms the counterexample.
    The identity of the run: sha256 over the sorted lines "<sha256 of the file>  <file name>" of the five scripts.
    The code-fault rule (section 10): the whole run repeats from the start; the reads are numbered and kept; the
    record is the second read when every number the first completed is identical in the second, the first otherwise,
    with the differences listed.

EQUATION-TO-CODE MAP
--------------------
    the bars and the words                 inside, word_of (SINGLE_PATH_TABLE), check_numbers, item_verdicts,
                                           controls_met, words_from_files
    the review's pin                       REVIEW_PATH, REVIEW_MD5, check_md5
    the freeze and its checks              freeze, manifest_of, verify_frozen, identity_of, plan_constants,
                                           constants_check
    the controls, the tries, the items     run_controls, run_items, run_sequence, close_controls, main_run
    the reads and the record               next_read, keep_read, compare_reads, write_record
    the atomic result files                write_json, jsonable

MODES
-----
    python3 -I m5_71_1_run.py --selftest
    python3 -I m5_71_1_run.py --selftest-e2e 123|45
    python3 -I m5_71_1_run.py --freeze                      (checks the md5, copies the five scripts)
    python3 -I <run folder>/scripts_frozen/m5_71_1_run.py --run          (from the frozen copies; launched detached)
    python3 -I <run folder>/scripts_frozen/m5_71_1_run.py --close-controls C-n[,C-m]
    python3 -I <run folder>/scripts_frozen/m5_71_1_run.py --words        (only after ALL_DONE)
    python3 -I <run folder>/scripts_frozen/m5_71_1_run.py --compare A B  (two read numbers)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_K = HERE.parent if HERE.name == "scripts_frozen" else HERE.parent / "checkpoints" / "m5_71_1" / "run"
sys.dont_write_bytecode = True  # before any import of the sibling scripts: no bytecode beside them
sys.pycache_prefix = str(_K / "cache" / "pycache")
FROZEN = HERE.name == "scripts_frozen"
KDIR = HERE.parent if FROZEN else HERE.parent / "checkpoints" / "m5_71_1" / "run"
RDIR = KDIR.parents[2]
SCRIPTS_DIR = RDIR / "scripts"
REVIEW_PATH = RDIR.parent / "theory" / "duda_2026-12-13_superfluid_liquid_crystals_v1_0" / "SuperfluidLC_v1.0.pdf"
REVIEW_MD5 = "18ac346ed40adb0ee92d383c52d9a620"
SCRIPTS = ("m5_71_1_ldg.py", "m5_71_1_spectral.py", "m5_71_1_maier_saupe.py", "m5_71_1_controls.py",
           "m5_71_1_run.py")
MAX_TRIES = 3

import argparse  # noqa: E402
import difflib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from fractions import Fraction  # noqa: E402

import numpy as np  # noqa: E402


class WordFault(Exception):
    """a record or a result file the word function cannot read: a code fault"""


# ============================================================================ files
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
    if x is None or isinstance(x, str):
        return x
    if isinstance(x, Fraction):
        return str(x)
    return str(x)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(jsonable(obj), f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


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


# ============================================================================ the plan's constants
def plan_constants():
    """the plan's bars, seeds, grids, windows, steps and known answers as the five scripts hold them"""
    import m5_71_1_controls as CTL
    import m5_71_1_ldg as LDG
    import m5_71_1_maier_saupe as MS
    import m5_71_1_spectral as SPC
    c = dict(
        ldg=dict(BARS=LDG.BARS, AGREE=LDG.AGREE, C2_BARS=LDG.C2_BARS, C14_BARS=LDG.C14_BARS, J_CAP=LDG.J_CAP,
                 ITEM1_E10=LDG.ITEM1_E10, STEP_D=LDG.STEP_D, N_STARTS=LDG.N_STARTS, S_LO=LDG.S_LO, S_HI=LDG.S_HI,
                 JUMP_S=LDG.JUMP_S, FIT_WINDOWS=LDG.FIT_WINDOWS, J_STRING=LDG.J_STRING, J_CURVES=LDG.J_CURVES,
                 LND_GRID_LO=LDG.LND_GRID_LO, SEED_CHART2=LDG.SEED_CHART2, TEXTBOOK=[str(x) for x in LDG.TEXTBOOK],
                 LAW_SLOPE_TOL=LDG.LAW_SLOPE_TOL, GRID_B=LDG.GRID_B),
        spectral=dict(seeds=[SPC.SEED_1500, SPC.SEED_400, SPC.SEED_STARTS, SPC.SEED_PLANTS, SPC.SEED_C9,
                             SPC.SEED_INST_I, SPC.SEED_INST_II, SPC.SEED_INST_IV, SPC.SEED_C10, SPC.SEED_C7,
                             SPC.SEED_C9_BUILD, SPC.SEED_C8_SPLIT],
                      N_INST=SPC.N_INST, GROUP_REL=SPC.GROUP_REL, ISO_SPREAD=SPC.ISO_SPREAD,
                      DECIDE_REL=SPC.DECIDE_REL, BASIS11=SPC.BASIS11, E6_TERMS=SPC.E6_TERMS),
        maier_saupe=dict(PLAN5=MS.PLAN5, PATHA_WINDOWS=MS.PATHA_WINDOWS, KU=MS.KU, KQ=MS.KQ, BARS5=MS.BARS5,
                         AGREE5=MS.AGREE5, ANCHOR_BRACKET=MS.ANCHOR_BRACKET,
                         c12d_bar=[MS.c12d_bar(0.0, -45.0), MS.c12d_bar(0.2, -0.19), MS.c12d_bar(0.3, 0.05)]),
        controls=CTL.plan_inputs(),
        run=dict(MAX_TRIES=MAX_TRIES, REVIEW_MD5=REVIEW_MD5, SINGLE_PATH_TABLE=SINGLE_PATH_TABLE),
    )
    return json.loads(json.dumps(jsonable(c), sort_keys=True))


def _const_diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            out += _const_diff(a.get(k), b.get(k), f"{path}/{k}")
    elif a != b:
        out.append(dict(path=path, first=a, now=b))
    return out


def constants_check(kdir=KDIR, now=None):
    """the frozen set's constants against those recorded at the first freeze and against the modules as loaded"""
    first = Path(kdir) / "plan_constants_first.json"
    mine = Path(kdir) / "scripts_frozen" / "PLAN_CONSTANTS.json"
    if not first.exists() or not mine.exists():
        return False, "no record of the plan's constants"
    a, b = json.loads(first.read_text()), json.loads(mine.read_text())
    d = _const_diff(a, b)
    if d:
        return False, f"a constant of the plan changed since the first freeze: {d[:5]}"
    now = plan_constants() if now is None else now
    d = _const_diff(b, now)
    if d:
        return False, f"the loaded modules' constants differ from the frozen record: {d[:5]}"
    return True, "the plan's constants as at the first freeze"


# ============================================================================ the freeze
def manifest_of(folder):
    return {n: sha256_file(Path(folder) / n) for n in SCRIPTS}


def identity_of(man):
    lines = "".join(f"{man[n]}  {n}\n" for n in sorted(man))
    return hashlib.sha256(lines.encode()).hexdigest()


def freeze(kdir=KDIR, src=SCRIPTS_DIR, constants=None):
    """copy the five scripts to <run folder>/scripts_frozen, with MANIFEST.txt, IDENTITY.txt and PLAN_CONSTANTS.json;
    an earlier frozen set is kept under its identity and the scripts' diff against it is saved under script_diffs"""
    kdir, dst = Path(kdir), Path(kdir) / "scripts_frozen"
    prev = None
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
    consts = plan_constants() if constants is None else constants
    write_json(dst / "PLAN_CONSTANTS.json", consts)
    if not (kdir / "plan_constants_first.json").exists():
        write_json(kdir / "plan_constants_first.json", consts)
    if prev is not None:
        lines = []
        for n in SCRIPTS:
            a = (prev / n).read_text().splitlines(keepends=True) if (prev / n).exists() else []
            b = (dst / n).read_text().splitlines(keepends=True)
            lines += list(difflib.unified_diff(a, b, f"before/{n}", f"after/{n}"))
        (kdir / "script_diffs").mkdir(exist_ok=True)
        (kdir / "script_diffs" / f"{prev.name[-12:]}_to_{ident[:12]}.diff").write_text("".join(lines))
    return ident, man


def verify_frozen(kdir=KDIR, src=SCRIPTS_DIR):
    """every frozen file against its manifest, the identity against the manifest, the tracked scripts identical to
    the frozen copies (a script changed after the freeze is refused)"""
    dst = Path(kdir) / "scripts_frozen"
    try:
        lines = (dst / "MANIFEST.txt").read_text().splitlines()
        rec = {ln.split("  ")[1]: ln.split("  ")[0] for ln in lines if ln.strip()}
        ident = (dst / "IDENTITY.txt").read_text().strip()
    except OSError as exc:
        return False, f"no frozen set: {exc}", None
    if sorted(rec) != sorted(SCRIPTS):
        return False, "the manifest does not list the five scripts", None
    now = manifest_of(dst)
    if now != rec:
        return False, f"a frozen copy changed: {[n for n in SCRIPTS if now[n] != rec[n]]}", None
    if identity_of(now) != ident:
        return False, "the identity does not match the manifest", None
    tracked = manifest_of(src)
    if tracked != now:
        return False, f"a script changed after the freeze: {[n for n in SCRIPTS if tracked[n] != now[n]]}", None
    return True, ident, now


# ============================================================================ the words of section 8
# the records whose rule in the plan has no second path by construction (every other record needs one)
SINGLE_PATH_TABLE = {
    "5b.lambda_star": "section 6: lam_* by Brent's method on path B's F4; section 8's 5b clause: its second path is "
                      "C-12 (d) at the six scored values of lam",
    "5b.sign": "section 6: the sign on path B's step-0.005 grid; section 8's 5b clause: its second path is C-12 (d) "
               "at the six scored values of lam",
}
# the exact statements (kind exact_rule) carry two checks of their own (the symbolic route and the instances)
NUMERIC_FIELDS = ("deciding", "second")


def inside(bar, v):
    if v is None:
        return None
    k = bar["kind"]
    if k == "le":
        return bool(v <= bar["hi"])
    if k == "within":
        return bool(abs(v - bar["ref"]) <= bar["tol"])
    if k == "interval":
        hi_ok = v < bar["hi"] if bar.get("hi_open") else v <= bar["hi"]
        return bool(bar["lo"] <= v and hi_ok)
    raise WordFault(f"unknown bar kind {k}")


def bar_units(bar, v):
    if v is None:
        return None
    k = bar["kind"]
    if k == "within":
        return (v - bar["ref"]) / bar["tol"]
    if k == "le":
        return (v - bar["hi"]) / bar["hi"]
    if k == "interval":
        half = (bar["hi"] - bar["lo"]) / 2
        return (v - (bar["hi"] + bar["lo"]) / 2) / half
    return None


def check_numbers(numbers):
    """at the point where an item's result is written: every scored numeric field finite (or None where the record
    says why); a guards list on every record"""
    for rec in numbers:
        if "guards" not in rec:
            raise WordFault(f"record {rec.get('id')} has no guards")
        if rec.get("bar", {}).get("kind") in ("le", "within", "interval"):
            for f in NUMERIC_FIELDS:
                v = rec.get(f)
                if v is None:
                    continue
                if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
                    raise WordFault(f"record {rec.get('id')}: {f} is not a number ({v!r})")
                if not math.isfinite(float(v)):
                    raise WordFault(f"record {rec.get('id')}: {f} is not finite ({v!r})")


def word_of(rec, ctl, defect=None):
    """the word of one scored record (section 8), given the controls met (a dict id -> bool); defect 'one_path' is
    C-13's failing input (the deciding path alone)"""
    if "guards" not in rec:
        raise WordFault(f"record {rec.get('id')} has no guards")
    out = dict(id=rec["id"], item=rec.get("item"), what=rec.get("what"), review=rec.get("review"), bar=rec.get("bar"))
    dec, sec = rec.get("deciding"), rec.get("second")
    if isinstance(dec, (int, float)) and isinstance(sec, (int, float)) and not isinstance(dec, bool):
        out["difference"] = dec - sec
    if defect == "one_path":
        b = rec["bar"]
        if b["kind"] in ("le", "within", "interval") and dec is not None:
            return dict(out, word="REPRODUCED" if inside(b, dec) else "DIFFERS", reason="the deciding path alone")
        return dict(out, word="no word", reason="the deciding path alone")
    for f in NUMERIC_FIELDS:
        v = rec.get(f)
        if isinstance(v, float) and not math.isfinite(v):
            raise WordFault(f"record {rec['id']}: {f} is not finite")
    guards = list(rec["guards"]) + ["C-13"]
    failed = [g for g in guards if ctl.get(g) is not True]
    if failed:
        return dict(out, word="no word", reason=f"control not met: {', '.join(failed)}")
    if rec.get("missing"):
        return dict(out, word="NOT REPRODUCIBLE FROM THE TEXT", reason=rec["missing"])
    if rec.get("valid_deciding") is False:
        return dict(out, word="no word", reason="the deciding path's acceptance test failed")
    kind = rec["bar"]["kind"]
    if kind == "exact_rule":
        if rec["sym_ok"] and rec["inst_all_agree"]:
            return dict(out, word="REPRODUCED", reason="symbolic route and all rational instances")
        if (not rec["sym_ok"]) and rec["inst_counterexample"]:
            return dict(out, word="DIFFERS", reason="the symbolic route fails and an instance confirms it")
        return dict(out, word="no word", reason="the symbolic route and the instances disagree")
    is5b = rec.get("exception") == "5b"
    c12d = ctl.get("C-12d") if is5b else None
    if is5b and c12d is None:
        return dict(out, word="no word", reason="C-12 (d) not evaluated")
    single = sec is None and rec.get("second_ok") is None and kind not in ("exact_value", "exact_bool")
    if single and rec.get("no_end") is None:
        if rec["id"] not in SINGLE_PATH_TABLE or not is5b:
            return dict(out, word="no word", reason="no second path where the plan gives one")
    if kind in ("exact_value", "exact_bool", "bool"):
        if kind == "exact_value":
            a, b = bool(rec["deciding_equal"]), bool(rec["second_err"] <= rec["second_tol"])
        elif kind == "exact_bool":
            a, b = bool(rec["deciding_equal"]), bool(rec["second_ok"])
        else:
            a = bool(rec["deciding_ok"])
            b = None if rec.get("second_ok") is None else bool(rec["second_ok"])
        if b is None:
            note = SINGLE_PATH_TABLE[rec["id"]] + ("" if c12d else "; C-12 (d) not met: path A void, the word rests "
                                                                   "on path B")
            return dict(out, word="REPRODUCED" if a else "DIFFERS", reason=note)
        if a != b:
            return dict(out, word="no word", reason="the two paths read differently")
        if rec.get("agree") is False:
            return dict(out, word="no word",
                        reason=f"the paths disagree beyond their control's bar ({rec.get('agree_rule')})")
        return dict(out, word="REPRODUCED" if a else "DIFFERS", reason="both paths")
    ne = rec.get("no_end")
    if ne and (ne.get("path1") or ne.get("path2")):
        if ne.get("path1") and ne.get("path2"):
            return dict(out, word="DIFFERS", reason=f"no end found up to J = {ne['cap']} on both paths (the cap, a "
                                                    f"choice of the code, is a lower bound)", lower_bound=ne["cap"])
        return dict(out, word="no word", reason="one path finds an end and the other none up to the cap")
    if dec is None:
        return dict(out, word="no word", reason="no deciding value")
    din, sin = inside(rec["bar"], dec), inside(rec["bar"], sec)
    units = bar_units(rec["bar"], dec)
    if is5b and (single or not c12d):
        note = SINGLE_PATH_TABLE[rec["id"]] if single else \
            "C-12 (d) not met: path A void, printed with its gap; the word rests on path B"
        return dict(out, word="REPRODUCED" if din else "DIFFERS", reason=note, deciding=dec, second=sec,
                    bar_units=units)
    if not rec.get("agree"):
        return dict(out, word="no word", reason=f"the paths disagree beyond their control's bar ({rec.get('agree_rule')})",
                    deciding=dec, second=sec)
    if rec.get("both_paths"):
        if din and sin:
            return dict(out, word="REPRODUCED", reason="inside on both paths", deciding=dec, second=sec)
        if (not din) and (not sin):
            return dict(out, word="DIFFERS", reason="outside on both paths, the paths agreeing", deciding=dec,
                        second=sec, bar_units=units)
        return dict(out, word="no word", reason="one path inside and one outside", deciding=dec, second=sec)
    if din:
        return dict(out, word="REPRODUCED", reason="the deciding path inside, the second agreeing", deciding=dec,
                    second=sec)
    if sin is False:
        return dict(out, word="DIFFERS", reason="outside on both paths, the paths agreeing", deciding=dec, second=sec,
                    bar_units=units)
    return dict(out, word="no word", reason="the deciding path outside and the second inside", deciding=dec, second=sec)


def item_verdicts(words):
    out = {}
    for w in words:
        out.setdefault(w["item"], []).append(w)
    ver = {}
    for item, ws in sorted(out.items()):
        if all(w["word"] == "REPRODUCED" for w in ws):
            ver[str(item)] = dict(verdict="REPRODUCED", numbers=[w["id"] for w in ws])
        else:
            by = {}
            for w in ws:
                by.setdefault(w["word"], []).append(w["id"])
            ver[str(item)] = dict(verdict="by number", by_word=by)
    return ver


def _load(f, identity, read):
    r = json.loads(Path(f).read_text())
    if identity is not None and r.get("identity") != identity:
        raise WordFault(f"{Path(f).name}: identity {r.get('identity')} is not the run's {identity}")
    if read is not None and r.get("read") != read:
        raise WordFault(f"{Path(f).name}: read {r.get('read')} is not {read}")
    return r


def controls_met(items_dir, identity=None, read=None, kdir=None):
    """each control met: its file (status done, met) and every part of it read inside an item; a closed control is
    not met. Returns the flags and the parts read."""
    items_dir = Path(items_dir)
    ctl, parts = {}, {}
    for f in sorted(items_dir.glob("control_*.json")):
        r = _load(f, identity, read)
        ctl[r["id"]] = bool(r.get("met")) and r.get("status") == "done"
    for k in range(1, 6):
        f = items_dir / f"item_{k}.json"
        if not f.exists():
            continue
        r = _load(f, identity, read)
        if r.get("status") != "done":
            continue
        for cid, plist in (r["result"].get("control_parts") or {}).items():
            for p in plist:
                parts.setdefault(cid, []).append(dict(item=k, **{kk: v for kk, v in p.items() if kk != "detail"}))
    for cid, plist in parts.items():
        ok = all(p["met"] for p in plist)
        if cid == "C-12d":
            ctl["C-12d"] = bool(ok)
        else:
            ctl[cid] = bool(ctl.get(cid, False) and ok)
    if kdir is not None and (Path(kdir) / "controls_closed.json").exists():
        for cid in json.loads((Path(kdir) / "controls_closed.json").read_text()):
            ctl[cid] = False
    return ctl, parts


def words_from_files(items_dir, identity=None, read=None, kdir=None):
    """THE word function: every scored record of the item files, read with the controls of the control files and
    the parts read inside the items; refuses a file of another identity or read"""
    items_dir = Path(items_dir)
    ctl, parts = controls_met(items_dir, identity, read, kdir)
    words = []
    for k in range(1, 6):
        f = items_dir / f"item_{k}.json"
        if not f.exists():
            continue
        r = _load(f, identity, read)
        if r.get("status") != "done":
            continue
        check_numbers(r["result"]["numbers"])
        for rec in r["result"]["numbers"]:
            words.append(word_of(rec, ctl))
    prints = dict(reading_b_void=ctl.get("C-5") is not True, item4_printing_void=ctl.get("C-8") is not True,
                  pathA_void=ctl.get("C-12d") is not True)
    return dict(controls=ctl, control_parts=parts, words=words, items=item_verdicts(words), prints=prints)


# ============================================================================ the run
def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def next_read(kdir):
    n = 1
    while (Path(kdir) / f"read_{n}").exists():
        n += 1
    (Path(kdir) / f"read_{n}").mkdir()
    return n


def keep_read(kdir, n):
    dst = Path(kdir) / f"read_{n}"
    if (dst / "items").exists():
        raise WordFault(f"read {n} already kept")
    shutil.copytree(Path(kdir) / "items", dst / "items")
    for marker in ("CODE_FAULT", "ALL_DONE", "CONTROLS_NOT_MET", "summary_run.json"):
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
    """every number the first read completed (its control and item files with status done), against the second, bit
    for bit; the record is the second read when nothing differs, the first otherwise"""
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
        rb = json.loads(fb.read_text())
        lb = dict(_leaves(rb))
        for p, v in _leaves(ra):
            if p in skip:
                continue
            compared += 1
            if p not in lb or lb[p] != v or type(lb[p]) is not type(v):
                diffs.append(dict(file=fa.name, path=p, first=v, second=lb.get(p, "missing")))
    return dict(first=a, second=b, compared=compared, differences=diffs, record=b if not diffs else a)


def write_record(kdir, a, b):
    rec = compare_reads(kdir, a, b)
    write_json(Path(kdir) / "RECORD.json", rec)
    return rec


def run_controls(kdir, order, ident, read, tries, closed, logf=log):
    """every control not closed once (one try each); a control ALWAYS ends with its result file; an exception is a
    code fault and uses no try"""
    items = Path(kdir) / "items"
    unmet = []
    for cid, fn in order:
        if cid in closed:
            write_json(items / f"control_{cid}.json", dict(id=cid, status="closed", met=False, identity=ident, read=read,
                                                          tries_not_met=tries.get(cid, {}).get("tries_not_met", 0),
                                                          note=closed[cid]))
            logf(f"control {cid}: closed ({closed[cid]})")
            continue
        logf(f"control {cid}: start")
        t0 = time.time()
        try:
            r = fn()
        except Exception:
            tb = traceback.format_exc()
            write_json(items / f"control_{cid}.json", dict(id=cid, status="code_fault", traceback=tb, identity=ident,
                                                          read=read))
            return "fault", (cid, tb)
        t = tries.setdefault(cid, dict(tries_not_met=0, runs=0, history=[]))
        t["runs"] += 1
        if not r.get("met"):
            t["tries_not_met"] += 1  # section 9: only a try that ended not met counts toward the three
        t["history"].append(dict(read=read, identity=ident, met=bool(r.get("met"))))
        r = dict(r, id=cid, status="done", tries_not_met=t["tries_not_met"], runs=t["runs"], identity=ident,
                 read=read)
        write_json(items / f"control_{cid}.json", r)
        (Path(kdir) / "timing").mkdir(exist_ok=True)
        (Path(kdir) / "timing" / f"read{read}_control_{cid}.txt").write_text(f"{time.time() - t0:.1f} s\n")
        logf(f"control {cid}: met = {r.get('met')}, tries not met {t['tries_not_met']}; failing input fails = "
             f"{(r.get('failing_input') or {}).get('fails')}")
        if not r.get("met"):
            unmet.append(cid)
    return "ok", unmet


def run_items(kdir, items_fns, verify, ident, read, logf=log):
    """items in order; each ALWAYS ends with its result file; an exception, a CodeFault, or a scored field not
    finite stops the run"""
    items = Path(kdir) / "items"
    state = {}
    for k, fn in items_fns:
        ok, why, _ = verify()
        if not ok:
            tb = f"the frozen set failed its check before item {k}: {why}"
            write_json(items / f"item_{k}.json", dict(item=k, status="code_fault", traceback=tb, identity=ident,
                                                      read=read))
            return "fault", (f"item {k}", tb)
        logf(f"item {k}: start")
        t0 = time.time()
        try:
            res = fn(state, logf)
            check_numbers(res.get("numbers", []))
        except Exception:
            tb = traceback.format_exc()
            write_json(items / f"item_{k}.json", dict(item=k, status="code_fault", traceback=tb, identity=ident,
                                                      read=read))
            return "fault", (f"item {k}", tb)
        state[k] = res
        write_json(items / f"item_{k}.json", dict(item=k, status="done", result=res, identity=ident, read=read))
        (Path(kdir) / "timing").mkdir(exist_ok=True)
        (Path(kdir) / "timing" / f"read{read}_item_{k}.txt").write_text(f"{time.time() - t0:.1f} s\n")
        logf(f"item {k}: done")
    return "ok", None


def run_sequence(kdir, controls_order, items_fns, verify, read=None, md5_check=None, logf=log, constants_ok=None):
    """the whole run in one process: the md5, the frozen set, the plan's constants, the controls (three tries each,
    closed ones skipped), the items, the words, the summary, ALL_DONE; CODE_FAULT on an exception, CONTROLS_NOT_MET
    when a control is not met with tries left. The read number is the next free one (the argument read is not
    used); a read is never overwritten."""
    kdir = Path(kdir)
    items = kdir / "items"
    for marker in ("CODE_FAULT", "ALL_DONE", "CONTROLS_NOT_MET", "REFUSED", "summary_run.json"):
        if (kdir / marker).exists():
            (kdir / marker).unlink()
    if (items / "words.json").exists():
        (items / "words.json").unlink()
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
    if constants_ok is not None:
        okc, why = constants_ok()
        if not okc:
            (kdir / "REFUSED").write_text(f"the plan's constants: {why}\n")
            logf(f"REFUSED: {why}")
            return "refused"
    n = next_read(kdir)
    logf(f"identity of the run: {ident}; read {n}")
    if items.exists() and any(items.iterdir()):
        m = 1
        while (kdir / f"items_before_{m}").exists():
            m += 1
        shutil.move(str(items), str(kdir / f"items_before_{m}"))
    items.mkdir(parents=True, exist_ok=True)
    tf = kdir / "control_tries.json"
    tries = json.loads(tf.read_text()) if tf.exists() else {}
    cf = kdir / "controls_closed.json"
    closed = json.loads(cf.read_text()) if cf.exists() else {}
    status, info = run_controls(kdir, controls_order, ident, n, tries, closed, logf)
    write_json(tf, tries)
    if status == "fault":
        (kdir / "CODE_FAULT").write_text(f"control {info[0]}\n{info[1]}")
        logf(f"CODE_FAULT in control {info[0]}")
        keep_read(kdir, n)
        return "fault"
    left = [c for c in info if tries[c]["tries_not_met"] < MAX_TRIES]
    if left:
        (kdir / "CONTROLS_NOT_MET").write_text(
            "".join(f"{c}: not met, try {tries[c]['tries_not_met']} of {MAX_TRIES}\n" for c in info))
        logf(f"CONTROLS_NOT_MET: {[(c, tries[c]['tries_not_met']) for c in info]}")
        keep_read(kdir, n)
        return "controls"
    if info:
        logf(f"controls not met after {MAX_TRIES} tries, recorded: {info}; no word for what they guard")
    status, info = run_items(kdir, items_fns, verify, ident, n, logf)
    if status == "fault":
        (kdir / "CODE_FAULT").write_text(f"{info[0]}\n{info[1]}")
        logf(f"CODE_FAULT in {info[0]}")
        keep_read(kdir, n)
        return "fault"
    try:
        words = words_from_files(items, ident, n, kdir)
        write_json(items / "words.json", dict(words, identity=ident, read=n))
        summary = dict(task="M5.71.1", review_md5=got, identity=ident, read=n, scripts=man,
                       controls=words["controls"], control_parts=words["control_parts"], items=words["items"],
                       words=words["words"], prints=words["prints"], control_tries=tries,
                       controls_closed=closed)
        write_json(kdir / "summary_run.json", summary)
    except Exception:
        tb = traceback.format_exc()
        (kdir / "CODE_FAULT").write_text(f"the word step\n{tb}")
        logf("CODE_FAULT in the word step")
        keep_read(kdir, n)
        return "fault"
    (kdir / "ALL_DONE").write_text(f"identity {ident}\nread {n}\n")
    keep_read(kdir, n)
    faulted = faulted_reads_before(kdir, n)
    if faulted:
        try:
            rec = settle_record(kdir, faulted, n, summary)
        except Exception:
            tb = traceback.format_exc()
            (kdir / "CODE_FAULT").write_text(f"the record step\n{tb}")
            logf("CODE_FAULT in the record step")
            return "fault"
        logf(f"the record: read {rec['record']} ({len(rec['differences'])} differences)")
    logf("ALL_DONE")
    return "done"


def faulted_reads_before(kdir, n):
    """the reads before n that hold CODE_FAULT, after the last earlier read that ended (ALL_DONE)"""
    out = []
    for m in range(n - 1, 0, -1):
        d = Path(kdir) / f"read_{m}"
        if (d / "ALL_DONE").exists():
            break
        if (d / "CODE_FAULT").exists():
            out.append(m)
    return sorted(out)


def settle_record(kdir, faulted, n, summary_n):
    """section 10: the completed read n against every faulted read; the record is n only if every number every
    faulted read completed is identical in n, otherwise the earliest faulted read that differs, with the
    differences listed. When the record is a faulted read, the words are read from its completed items (a number it
    did not complete has no word: 'not completed in the read of record'), the summary is written from it, and read
    n's summary is marked as not the record."""
    kdir = Path(kdir)
    comps = [compare_reads(kdir, m, n) for m in faulted]
    differing = [c for c in comps if c["differences"]]
    record = differing[0]["first"] if differing else n
    out = dict(completed_read=n, faulted_reads=faulted, comparisons=comps, record=record,
               differences=differing[0]["differences"] if differing else [])
    write_json(kdir / "RECORD.json", out)
    if record == n:
        write_json(kdir / f"read_{n}" / "summary_run.json", dict(summary_n, is_the_record=True))
        write_json(kdir / "summary_run.json", dict(summary_n, is_the_record=True))
        return out
    write_json(kdir / f"read_{n}" / "summary_run.json",
               dict(summary_n, is_the_record=False, note=f"not the record: the record is read {record}"))
    rdir = kdir / f"read_{record}" / "items"
    w = words_from_files(rdir, None, record, kdir)
    have = {x["id"] for x in w["words"]}
    for x in summary_n["words"]:
        if x["id"] not in have:
            w["words"].append(dict(id=x["id"], item=x["item"], what=x.get("what"), review=x.get("review"),
                                   bar=x.get("bar"), word="no word", reason="not completed in the read of record"))
    w["items"] = item_verdicts(w["words"])
    rec_summary = dict(task="M5.71.1", review_md5=summary_n["review_md5"], read=record, is_the_record=True,
                       record_rule="section 10: the first read, a number it completed differs in read "
                                   f"{n}", controls=w["controls"], control_parts=w["control_parts"],
                       items=w["items"], words=w["words"], prints=w["prints"], differences=out["differences"],
                       later_read=n)
    write_json(kdir / f"read_{record}" / "summary_record.json", rec_summary)
    write_json(kdir / "summary_run.json", rec_summary)
    return out


def close_controls(kdir, cids):
    """record controls as 'not met, no script defect found, tries not met: n' (a decision of the run, not a rule of
    the plan); the next launch goes on with no word for what they guard (used only on a message from the main
    run)"""
    kdir = Path(kdir)
    tries = json.loads((kdir / "control_tries.json").read_text()) if (kdir / "control_tries.json").exists() else {}
    cf = kdir / "controls_closed.json"
    closed = json.loads(cf.read_text()) if cf.exists() else {}
    for c in cids:
        h = tries.get(c)
        if not h or not h["history"] or h["history"][-1]["met"]:
            raise WordFault(f"{c}: not a control whose last try was not met")
        closed[c] = (f"not met, no script defect found, tries not met: {h['tries_not_met']} "
                     "(a decision of the run, not a rule of the plan)")
    write_json(cf, closed)
    return closed


# ============================================================================ the plan's controls and items
def plan_items():
    import m5_71_1_ldg as LDG
    import m5_71_1_maier_saupe as MS
    import m5_71_1_spectral as SPC

    def i1(state, logf):
        return LDG.item1(log=logf)

    def i2(state, logf):
        return LDG.item2(state[1]["rows"], log=logf)

    def i3(state, logf):
        return LDG.item3(log=logf)

    def i4(state, logf):
        return SPC.item4(log=logf)

    def i5(state, logf):
        return MS.item5(log=logf)
    return [(1, i1), (2, i2), (3, i3), (4, i4), (5, i5)]


def main_run():
    if not FROZEN:
        print("the run starts only from the frozen copies (<run folder>/scripts_frozen)")
        return 2
    import m5_71_1_controls as CTL
    order = [(cid, (lambda f=fn: f(log=log)) if cid == "C-8" else fn) for cid, fn in CTL.CONTROL_ORDER]
    st = run_sequence(KDIR, order, plan_items(), lambda: verify_frozen(KDIR, SCRIPTS_DIR), None,
                      lambda: check_md5(REVIEW_PATH, REVIEW_MD5), constants_ok=lambda: constants_check(KDIR))
    return dict(done=0, controls=3, fault=4, refused=5)[st]


def words_cli(kdir=KDIR):
    done = Path(kdir) / "ALL_DONE"
    if not done.exists():
        raise WordFault("no ALL_DONE: the words are read only from a run that ended")
    lines = dict(ln.split(" ", 1) for ln in done.read_text().splitlines() if ln.strip())
    ident, read = lines["identity"], int(lines["read"])
    return words_from_files(Path(kdir) / "items", ident, read, kdir)


# ============================================================================ selftests
def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


def selftest():
    res = []
    base = KDIR / "selftest" / "driver"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    W = dict(kind="within", ref=0.5, tol=0.002)
    IV = dict(kind="interval", lo=0.6, hi=0.8, hi_open=True)
    ctl = {"C-X": True, "C-Y": False, "C-13": True, "C-12d": True}
    G = ["C-X"]
    cases = [
        (dict(id="a", bar=W, deciding=0.5015, second=0.5016, agree=True, guards=G), ctl, "REPRODUCED"),
        (dict(id="b", bar=W, deciding=0.51, second=0.5101, agree=True, guards=G), ctl, "DIFFERS"),
        (dict(id="c", bar=W, deciding=0.5015, second=0.5016, agree=True, guards=["C-Y"]), ctl, "no word"),
        (dict(id="d", bar=W, deciding=0.5015, second=0.7, agree=False, guards=G), ctl, "no word"),
        (dict(id="e", bar=W, deciding=None, second=None, agree=False, guards=G, missing="m"), ctl,
         "NOT REPRODUCIBLE FROM THE TEXT"),
        (dict(id="f", bar=W, deciding=0.51, second=0.5015, agree=True, guards=G), ctl, "no word"),
        (dict(id="g", bar=W, deciding=0.5015, second=0.51, agree=True, guards=G, both_paths=True), ctl, "no word"),
        (dict(id="h", bar=W, deciding=0.5015, second=0.9, agree=False, guards=G, exception="5b"),
         dict(ctl, **{"C-12d": False}), "REPRODUCED"),
        (dict(id="i", bar=W, deciding=0.5015, second=0.9, agree=False, guards=G, exception="5b"), ctl, "no word"),
        (dict(id="j", bar=dict(kind="exact_rule"), sym_ok=False, inst_all_agree=False, inst_counterexample=False,
              guards=G), ctl, "no word"),
        (dict(id="k", bar=dict(kind="exact_value", value="0"), deciding_equal=False, second_err=1.0, second_tol=0.0,
              agree=True, guards=G), ctl, "DIFFERS"),
        (dict(id="l", bar=dict(kind="exact_bool"), deciding_equal=True, second_ok=False, guards=G), ctl, "no word"),
        (dict(id="n", bar=dict(kind="exact_value", value="1/3"), deciding_equal=False, second_err=0.5,
              second_tol=1e-9, agree=False, guards=G), ctl, "no word"),
        # finding 9: a single path outside the table; finding 7: no end
        (dict(id="p", bar=W, deciding=0.5015, second=None, agree=True, guards=G), ctl, "no word"),
        (dict(id="5b.sign", bar=dict(kind="bool"), deciding_ok=True, second_ok=None, single_path="B",
              exception="5b", guards=G), ctl, "REPRODUCED"),
        (dict(id="5b.sign", bar=dict(kind="bool"), deciding_ok=True, second_ok=None, single_path="B",
              exception="5b", guards=G), {"C-X": True, "C-13": True}, "no word"),
        (dict(id="q", bar=IV, deciding=None, second=None, agree=False, guards=G,
              no_end=dict(path1=True, path2=True, cap=5.0)), ctl, "DIFFERS"),
        (dict(id="r", bar=IV, deciding=0.7, second=None, agree=False, guards=G,
              no_end=dict(path1=False, path2=True, cap=5.0)), ctl, "no word"),
    ]
    for rec, c, exp in cases:
        got = word_of(dict(rec, item=9), c)["word"]
        res.append(_ok(f"word rule case {rec['id']}: {exp}", got == exp, got))
    try:
        word_of(dict(id="s", item=9, bar=W, deciding=0.5, second=0.5, agree=True), ctl)
        res.append(_ok("a record without guards is a fault", False))
    except WordFault:
        res.append(_ok("a record without guards is a fault", True))
    try:
        check_numbers([dict(id="t", bar=W, deciding=float("nan"), second=0.5, guards=G)])
        res.append(_ok("a NaN in a scored field is a fault at the write", False))
    except WordFault:
        res.append(_ok("a NaN in a scored field is a fault at the write", True))
    res.append(_ok("C-13's defect switch reads the paths-apart record as REPRODUCED",
                   word_of(dict(cases[3][0], item=9), ctl, defect="one_path")["word"] == "REPRODUCED"))

    # the driver, in a run folder of the selftest
    src = base / "src"
    src.mkdir()
    for nme in SCRIPTS:
        (src / nme).write_text(f"# {nme}\n")
    fake_review = base / "review.pdf"
    fake_review.write_bytes(b"not the review")
    kd = base / "k"
    kd.mkdir()
    C0 = dict(bars=dict(x=1.0), seeds=[1, 2])
    ident, man = freeze(kd, src, constants=C0)
    ok, why, _ = verify_frozen(kd, src)
    res.append(_ok("a fresh freeze verifies", ok, why))
    (src / SCRIPTS[0]).write_text("# changed after the freeze\n")
    ok, why, _ = verify_frozen(kd, src)
    res.append(_ok("refused: a script changed after the freeze", not ok, why))
    (src / SCRIPTS[0]).write_text(f"# {SCRIPTS[0]}\n")
    (kd / "scripts_frozen" / SCRIPTS[1]).write_text("# tampered\n")
    ok, why, _ = verify_frozen(kd, src)
    res.append(_ok("refused: a frozen copy changed", not ok, why))
    (kd / "scripts_frozen" / SCRIPTS[1]).write_text(f"# {SCRIPTS[1]}\n")
    ok, got = check_md5(fake_review, REVIEW_MD5)
    res.append(_ok("refused: a wrong md5", not ok, got))
    st = run_sequence(kd, [], [], lambda: verify_frozen(kd, src), None, lambda: check_md5(fake_review, REVIEW_MD5),
                      logf=lambda m: None)
    res.append(_ok("the run refuses on a wrong md5 and writes REFUSED", st == "refused" and (kd / "REFUSED").exists()))
    # the constants: a changed constant at a new freeze is refused
    (src / SCRIPTS[2]).write_text("# a defect fixed\n")
    freeze(kd, src, constants=dict(bars=dict(x=2.0), seeds=[1, 2]))
    okc, why = constants_check(kd, now=dict(bars=dict(x=2.0), seeds=[1, 2]))
    res.append(_ok("refused: a constant of the plan changed at a new freeze", not okc, why[:80]))
    res.append(_ok("the scripts' diff between the frozen sets is saved", any((kd / "script_diffs").glob("*.diff"))))
    freeze(kd, src, constants=C0)
    okc, why = constants_check(kd, now=C0)
    res.append(_ok("the constants as at the first freeze pass", okc, why))

    good_md5 = md5_file(fake_review)
    md5ok = lambda: check_md5(fake_review, good_md5)  # noqa: E731
    vf = lambda: verify_frozen(kd, src)  # noqa: E731
    ident = vf()[1]

    def ctl_ok():
        return dict(met=True, failing_input=dict(fails=True))

    def ctl_bad():
        return dict(met=False, failing_input=dict(fails=False))

    def ctl_raise():
        raise RuntimeError("a planted fault in a control")

    rec_ok = dict(id="z1", item=1, bar=dict(kind="within", ref=1.0, tol=0.1), deciding=1.01, second=1.02, agree=True,
                  guards=["C-T"])

    def item_good(state, logf):
        return dict(numbers=[rec_ok])

    def item_parts_fail(state, logf):
        other = dict(rec_ok, id="z2", item=1)  # another number the control guards, its own paths agreeing
        return dict(numbers=[rec_ok, other], control_parts={"C-T": [dict(part="in-item part", met=False)]})

    def item_raises(state, logf):
        raise RuntimeError("a planted fault")

    def item_nan(state, logf):
        return dict(numbers=[dict(rec_ok, deciding=float("nan"))])

    started = []

    def item_never(state, logf):
        started.append(1)
        return dict(numbers=[])
    q = lambda m: None  # noqa: E731
    st = run_sequence(kd, [("C-T", ctl_ok), ("C-13", ctl_ok)], [(1, item_good), (2, item_raises), (3, item_never)],
                      vf, None, md5ok, logf=q)
    i2 = json.loads((kd / "items" / "item_2.json").read_text())
    res.append(_ok("a code fault: CODE_FAULT, the faulted item's file, nothing new started, read 1 kept",
                   st == "fault" and (kd / "CODE_FAULT").exists() and i2["status"] == "code_fault" and not started
                   and (kd / "read_1" / "items" / "item_1.json").exists()))
    res.append(_ok("a faulted read holds no summary", not (kd / "read_1" / "summary_run.json").exists()
                   and not (kd / "summary_run.json").exists()))
    try:
        words_cli(kd)
        res.append(_ok("--words refuses without ALL_DONE", False))
    except WordFault:
        res.append(_ok("--words refuses without ALL_DONE", True))
    st = run_sequence(kd, [("C-T", ctl_ok), ("C-13", ctl_ok)], [(1, item_good), (2, item_good)], vf, None, md5ok, logf=q)
    rec = json.loads((kd / "RECORD.json").read_text())
    res.append(_ok("the rerun: read 2, ALL_DONE, the record read 2 (no difference in what read 1 completed)",
                   st == "done" and (kd / "read_2" / "ALL_DONE").exists() and rec["record"] == 2
                   and not rec["differences"], f"{rec['comparisons'][0]['compared']} values compared"))
    # a difference makes the first read the record
    f = kd / "read_2" / "items" / "item_1.json"
    r = json.loads(f.read_text())
    r["result"]["numbers"][0]["deciding"] = 1.0100000001
    f.write_text(json.dumps(r))
    rec = compare_reads(kd, 1, 2)
    res.append(_ok("a differing number: the record is the first read, the difference listed",
                   rec["record"] == 1 and len(rec["differences"]) == 1, str(rec["differences"])))
    res.append(_ok("the words refuse a file of another read",
                   _raises(lambda: words_from_files(kd / "read_2" / "items", ident, 1))))
    res.append(_ok("the words refuse a file of another identity",
                   _raises(lambda: words_from_files(kd / "read_2" / "items", "0" * 64, 2))))
    # a control's part read inside an item takes the word from everything the control guards
    st = run_sequence(kd, [("C-T", ctl_ok), ("C-13", ctl_ok)], [(1, item_parts_fail)], vf, None, md5ok, logf=q)
    w = words_from_files(kd / "items", ident, None)
    res.append(_ok("an in-item part not met: the control reads not met, every number it guards no word",
                   st == "done" and w["controls"]["C-T"] is False and len(w["words"]) == 2
                   and all(x["word"] == "no word" for x in w["words"])))
    # a NaN at the write is a code fault with its marker
    st = run_sequence(kd, [("C-T", ctl_ok), ("C-13", ctl_ok)], [(1, item_nan)], vf, None, md5ok, logf=q)
    res.append(_ok("a NaN in a scored field: CODE_FAULT at the write", st == "fault" and (kd / "CODE_FAULT").exists()))
    # tries per control: a code fault in a control uses no try; then two unmet tries stop, the third goes on
    for p in ("control_tries.json",):
        if (kd / p).exists():
            (kd / p).unlink()
    st = run_sequence(kd, [("C-T", ctl_raise), ("C-13", ctl_ok)], [(1, item_good)], vf, None, md5ok, logf=q)
    t0 = json.loads((kd / "control_tries.json").read_text())
    res.append(_ok("a control that raised used no try", st == "fault" and "C-T" not in t0, str(t0)))
    s1 = run_sequence(kd, [("C-T", ctl_bad), ("C-13", ctl_ok)], [(1, item_good)], vf, None, md5ok, logf=q)
    s2 = run_sequence(kd, [("C-T", ctl_bad), ("C-13", ctl_ok)], [(1, item_good)], vf, None, md5ok, logf=q)
    s3 = run_sequence(kd, [("C-T", ctl_bad), ("C-13", ctl_ok)], [(1, item_good)], vf, None, md5ok, logf=q)
    w = json.loads((kd / "items" / "words.json").read_text())
    tt = json.loads((kd / "control_tries.json").read_text())
    res.append(_ok("tries per control: two unmet tries stop, the third goes on with no word",
                   (s1, s2, s3) == ("controls", "controls", "done") and tt["C-T"]["tries_not_met"] == 3
                   and w["words"][0]["word"] == "no word", f"{s1} {s2} {s3}"))
    # --close-controls
    (kd / "control_tries.json").unlink()
    s1 = run_sequence(kd, [("C-T", ctl_bad), ("C-13", ctl_ok)], [(1, item_good)], vf, None, md5ok, logf=q)
    close_controls(kd, ["C-T"])
    s2 = run_sequence(kd, [("C-T", ctl_bad), ("C-13", ctl_ok)], [(1, item_good)], vf, None, md5ok, logf=q)
    w = json.loads((kd / "items" / "words.json").read_text())
    res.append(_ok("a closed control: the run goes on, no word for what it guards",
                   (s1, s2) == ("controls", "done") and w["words"][0]["word"] == "no word"))
    res.append(_ok("reads are numbered and never overwritten",
                   sorted(int(p.name.split("_")[1]) for p in kd.glob("read_*")) == list(range(1, 11))))
    # the record and the tries (cases A, B, C)
    def fresh(name):
        d = base / name
        d.mkdir()
        freeze(d, src, constants=C0)
        return d, (lambda: verify_frozen(d, src))
    val = {"x": 1.01}

    def item_v(state, logf):
        return dict(numbers=[dict(rec_ok, deciding=val["x"])])
    # A: a fault, then a launch stopped on a control not met, then a completed run: RECORD.json written
    ka, vfa = fresh("ka")
    sa = [run_sequence(ka, [("C-T", f), ("C-13", ctl_ok)], items, vfa, None, md5ok, logf=q)
          for f, items in ((ctl_ok, [(1, item_good), (2, item_raises)]), (ctl_bad, [(1, item_good)]),
                           (ctl_ok, [(1, item_good)]))]
    reca = json.loads((ka / "RECORD.json").read_text()) if (ka / "RECORD.json").exists() else {}
    res.append(_ok("A: fault, controls not met, done: RECORD.json compares read 3 with read 1, the record read 3",
                   sa == ["fault", "controls", "done"] and reca.get("faulted_reads") == [1] and reca.get("record") == 3,
                   str(sa)))
    # B: a fault with a number, then a completed run with another: the record is read 1, its words and summary
    kb, vfb = fresh("kb")
    val["x"] = 1.01
    s1 = run_sequence(kb, [("C-T", ctl_ok), ("C-13", ctl_ok)], [(1, item_v), (2, item_raises)], vfb, None, md5ok,
                      logf=q)
    val["x"] = 1.011

    def item2_good(state, logf):
        return dict(numbers=[dict(rec_ok, id="z9", item=2)])
    s2 = run_sequence(kb, [("C-T", ctl_ok), ("C-13", ctl_ok)], [(1, item_v), (2, item2_good)], vfb, None, md5ok,
                      logf=q)
    recb = json.loads((kb / "RECORD.json").read_text())
    sumb = json.loads((kb / "summary_run.json").read_text())
    s2sum = json.loads((kb / "read_2" / "summary_run.json").read_text())
    wz9 = [x for x in sumb["words"] if x["id"] == "z9"]
    res.append(_ok("B: the record is read 1; the summary from read 1; z9 (not completed there) no word; read 2 "
                   "marked not the record",
                   (s1, s2) == ("fault", "done") and recb["record"] == 1 and sumb["read"] == 1
                   and wz9 and wz9[0]["word"] == "no word" and s2sum["is_the_record"] is False
                   and len(recb["differences"]) == 1, str(recb["differences"])))
    # C: a control met in two launches ending in item faults, then not met once: it has one try, the run stops
    kc, vfc = fresh("kc")
    sc = [run_sequence(kc, [("C-T", f), ("C-13", ctl_ok)], items, vfc, None, md5ok, logf=q)
          for f, items in ((ctl_ok, [(1, item_raises)]), (ctl_ok, [(1, item_raises)]), (ctl_bad, [(1, item_good)]))]
    tc = json.loads((kc / "control_tries.json").read_text())["C-T"]
    res.append(_ok("C: met twice (item faults), then not met: one try not met, CONTROLS_NOT_MET",
                   sc == ["fault", "fault", "controls"] and tc["tries_not_met"] == 1, f"{sc} {tc['tries_not_met']}"))
    shutil.rmtree(base)
    return all(res)


def _raises(f):
    try:
        f()
    except WordFault:
        return True
    return False


def selftest_e2e(part):
    """the real item functions, end to end through the driver, on inputs of the selftest's own (a chart with
    (A, B, C) = (-3/10, 3/2, 7/10), whose vacuum also sits at S = 1; the p5 toy family and a degree-three basis;
    temperatures, shapes and grids of its own); the controls are stand-ins that read met"""
    import sympy as sp
    import m5_71_1_ldg as LDG
    import m5_71_1_maier_saupe as MS
    import m5_71_1_spectral as SPC
    kd = KDIR / "selftest" / f"e2e_{part}"
    if kd.exists():
        shutil.rmtree(kd)
    kd.mkdir(parents=True)
    ABC = (sp.Rational(-3, 10), sp.Rational(3, 2), sp.Rational(7, 10))
    e10s = [-120, -90, -60, -40, -30]
    P5 = dict(grids=(24, 32, 40), t5a=(0.085, 0.09, 0.095), refs5a=(0.28, 0.285, 0.29),
              lam5b=(0.0, 0.07, 0.17, 0.2, 0.22, 0.24), t5b=0.09,
              scored5b=((0.0, -30.0, -20.0, "-25"), (0.07, -1.0, 0.0, "-0.5")), four=(0.17, 0.2, 0.22, 0.24),
              anchor_lam=0.05, anchor_bracket=(0.142, 0.148), extra_t=(0.105,), print_lam=0.17,
              lam_star_sides=(0.13, 0.15))
    fns = {
        1: lambda st, lg: LDG.item1(log=lg, ABC=ABC, e10s=e10s),
        2: lambda st, lg: LDG.item2(st[1]["rows"], log=lg, ABC=ABC, fixed=[1e-12, 1e-6, 1e-3, 0.1, 0.3], n_more=3,
                                    step=2e-3),
        3: lambda st, lg: LDG.item3(log=lg, ABC=ABC),
        4: lambda st, lg: SPC.item4(log=lg, fam=SPC.Family(e=sp.Rational(1, 3)), basis=SPC.BASIS_DEG3, n=50),
        5: lambda st, lg: MS.item5(log=lg, P=P5),
    }
    want = [1, 2, 3] if part == "123" else [4, 5]
    ctl_ids = ["C-13"] + [f"C-{k}" for k in range(1, 15) if k != 13]
    fake = [(c, (lambda: dict(met=True, failing_input=dict(fails=True)))) for c in ctl_ids]
    items = [(k, fns[k]) for k in want]
    if part == "45":
        items = [(1, lambda st, lg: dict(numbers=[], rows=[]))] + items
    t0 = time.time()
    st = run_sequence(kd, fake, items, lambda: (True, "selftest", {}), None, lambda: (True, "selftest"),
                      logf=lambda m: print("   ", m))
    print(f"  end to end {part}: {st}")
    w = json.loads((kd / "items" / "words.json").read_text()) if (kd / "items" / "words.json").exists() else None
    if w:
        for x in w["words"]:
            print(f"    {x['id']}: {x['word']} ({x.get('reason')})")
        print(f"    controls: { {k: v for k, v in w['controls'].items() if v is not True} } parts: "
              f"{ {k: [p['met'] for p in v] for k, v in w['control_parts'].items()} }")
    (kd / "elapsed.txt").write_text(f"{time.time() - t0:.1f} s\n")
    ok = st == "done" and w is not None and len(w["words"]) > 0
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-e2e", choices=["123", "45"])
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--close-controls")
    ap.add_argument("--words", action="store_true")
    ap.add_argument("--compare", nargs=2, type=int)
    a = ap.parse_args()
    if a.selftest_e2e:
        ok = selftest_e2e(a.selftest_e2e)
        print("SELFTEST", "GREEN" if ok else "RED")
        return 0 if ok else 1
    if a.selftest:
        ok = selftest()
        print("SELFTEST", "GREEN" if ok else "RED")
        return 0 if ok else 1
    if a.freeze:
        if FROZEN:
            print("freeze from the tracked scripts folder")
            return 2
        ok, got = check_md5()
        if not ok:
            print(f"REFUSED: the review's md5 is {got}, not the pin {REVIEW_MD5}")
            return 5
        ident, man = freeze()
        print(ident)
        return 0
    if a.run:
        return main_run()
    if a.close_controls:
        print(close_controls(KDIR, [c.strip() for c in a.close_controls.split(",")]))
        return 0
    if a.words:
        w = words_cli()
        print(json.dumps(w["items"], indent=1))
        return 0
    if a.compare:
        print(json.dumps(write_record(KDIR, *a.compare), indent=1)[:4000])
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
