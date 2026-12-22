"""M5.77, the controls, the carries, the launcher and the words (m5_77_task_details.md, TASK PLANNING sections 1 to
16): the controls C-15 to C-30 and M5.75's C-1 to C-5, C-8, C-9, C-11 to C-14 reproduced under the new identity, the
coefficients (G7), part 2's sector solves and carries, the timing unit with the projection and the cut order, the
launcher with the memory rule, the driver, the final process with the readers, the rule (G3) and the words of
sections 7, 10 and 12. The continuation and the wall arm are in m5_77_continue.py, the term in m5_77_plain.py, part 3
in m5_77_reads.py.

EQUATIONS FIRST
---------------
(G1) to (G14): as stated in m5_77_continue.py ((G1), (G2), (G4), the readouts O13 to O17), m5_77_plain.py ((G5) to
     (G10), (G12)) and m5_77_reads.py ((G11), (G13), (G14)). Here:
(G3) the rule, per record kick over A24, A36, A48 and B24 (the wall arm on A24), at the ends or stops, the first row
     that applies: DEFORMED LINE (an endpoint on every rung, none flagged at the grid's limits nor STATIONARITY MISSED;
     on each w_3/2 + w_0 >= 0.9, f_top <= 1e-3, omega_out <= 1e-3; |Phi_r - Phi_A48| <= 1e-2 Phi_A48 for r = A24,
     A36 and |Phi_B24 - Phi_A24| <= 1e-2 Phi_A24); A MINIMUM ON THE LADDER (the same with the content clause missed);
     MOVES TO THE GRID'S LIMIT (M5.75 section 5); MOVES TO THE WALL ((a) on every rung omega_out >= 1e-3 at the end
     or stop and >= 10 times its value at step 300; (b) the rise (G4) on A24); FALLS FURTHER, NO ENDPOINT (on A24,
     A36, A48 an end or a stop with (F4) and (F5) held at every check; no endpoint on some rung; on each angular rung
     Phi_c > 1e-2 Phi(300) + 1e-11 |E_line|, f_top < 0.1, omega_out < 1e-3); NOT DECIDED, with what is missing.
     Part 2 (section 10): THE LINE HOLDS AT 3/2 first; MOVES TO THE WALL not read; FALLS, NO ENDPOINT with
     Phi > 1e-2 |Delta_K| + 1e-11 |E_line,K| in place of the clause on Phi_c; the bars with E_line,K.
Section 7: the energy (FALLS, FALLS ON EVERY RUNG, NOT DECIDED; part 2 also NO FALL AT 3/2), the end (SPLITS THE
     SPECTATOR PAIR, ANOTHER ENDPOINT, the outcome, NOT RESOLVED IN THE GRID, NOT CONVERGED, NOT DECIDED), the two
     spectator choices (M5.75 section 7), each by the first line that applies; e_Phi = sum_{r != A24} |Phi_r - Phi_A24|.
The timing unit (section 15): M5.75's on the four resolutions and on A24w12, with the term's assembly beside it;
     the projection the larger of the slowest chain (with the serial part) and the total over 12 slots under the
     memory rule (four banded arrays declared per run); the cut order once, before the controls, while it passes 30
     hours; a step that does not lower the total over 12 slots is skipped.

EQUATION-TO-CODE MAP
--------------------
    the freeze, the identity, C-29's listing (standard library, before any import)   freeze, identity_of, listing29
    the tries (section 14), a control's record                                      run_control, tries_log
    the jobs, their order (section 15), their prerequisites, the memory declared    job_list, declared
    part 2's solves and carries ((G5), (G8), (G9), (G10), the vectors)              solve_job, carry_job
    part 3's items                                                                   p3_job
    the timing unit, the projection, the cut order                                 timing77, projection77, cut_order77
    C-15 to C-30; M5.75's reproduced controls                                       control_C15 ... control_C30,
                                                                                     REPRO
    the serial process, the pool, the driver                                         serial77, run_pool77, driver77
    (G3), the words of sections 7, 10 and 12, against the dated statements          rule_g3, words_p1, words_p2,
                                                                                     words_p3, against_p1, against_p2
    the final process                                                                final77
    the selftest (toys and synthetic records only)                                   selftest_*

MODES
-----
    python3 -I -B m5_77_run.py --freeze --run DIR --mem-rule VALUES   (from the scripts folder: copies and hashes;
                                                                        refused while DIR/items holds a record)
    python3 -I -B m5_77_run.py --retry CONTROL --run DIR --note TEXT  (from the scripts folder, on a message: a
                                        retry after a change of the control's own code; the read moved, a new freeze)
    python3 -I -B DIR/scripts_frozen/m5_77_run.py --selftest [PART]   (the development copy is DIR/dev/scripts_frozen)
    python3 -I -B DIR/scripts_frozen/m5_77_run.py --timing --out FILE [--res A24,A36,A48,B24,A24w12,solve_A,solve_B]
    python3 -I -B DIR/scripts_frozen/m5_77_run.py --projection FILE [--mem VALUES] [--out FILE]  (the projection and
                                        the cut order from a timing file)
    python3 -I -B DIR/scripts_frozen/m5_77_run.py --driver --run DIR  (the launcher, started detached)
    python3 -I -B DIR/scripts_frozen/m5_77_run.py --serial --run DIR  (started by the launcher)
    python3 -I -B DIR/scripts_frozen/m5_77_run.py --item ID --run DIR (one job of the pool; started by the launcher)
    python3 -I -B DIR/scripts_frozen/m5_77_run.py --final --run DIR   (the readers, the words, C-29's second listing)
"""

import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
OWN77 = ("m5_77_plain.py", "m5_77_continue.py", "m5_77_reads.py", "m5_77_run.py")
OWN75 = ("m5_75_energy.py", "m5_75_descent.py", "m5_75_run.py")
IMPORTED = ("m5_74_kick.py", "m5_74_run.py", "m5_70_hessian.py", "m5_70_regular.py", "m5_70_radial.py",
            "m5_68_radial.py", "m5_68_lattice.py", "m5_68_terms.py", "m5_73_checks.py")
ALL_SCRIPTS = OWN77 + OWN75 + IMPORTED


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def identity_of(hashes):
    """the sha256 over the sorted per-file sha256 lines"""
    return hashlib.sha256("".join(f"{h}  {n}\n" for n, h in sorted(hashes.items())).encode()).hexdigest()


def find_rdir(start):
    for p in Path(start).resolve().parents:
        if (p / "scripts" / "m5_74_kick.py").exists() and (p / "checkpoints").is_dir():
            return p
    raise SystemExit("the research folder was not found above " + str(start))


def stored_roots4(rdir):
    c = Path(rdir) / "checkpoints"
    return ((c / "m5_70", "m5_70"), (c / "m5_73" / "run", "m5_73_run"), (c / "m5_74" / "run", "m5_74_run"),
            (c / "m5_75", "m5_75"))


def listing29(rdir, roots=None, scripts=True):
    """C-29's listing (the standard library only): the sha256 of every file under the four stored folders, of the
    imported scripts in the scripts folder, and of any bytecode of the read's modules beside them"""
    rdir = Path(rdir)
    out = {}
    for root, tag in (roots or stored_roots4(rdir)):
        for p in sorted(Path(root).rglob("*")):
            if p.is_file() and p.name != ".DS_Store":       # a Finder file is no stored file of any task
                out[f"{tag}/{p.relative_to(root)}"] = _sha(p)
    if scripts:
        sd = rdir / "scripts"
        for nm in OWN75 + IMPORTED:
            if (sd / nm).exists():
                out["scripts/" + nm] = _sha(sd / nm)
        pc = sd / "__pycache__"
        if pc.exists():
            for p in sorted(pc.iterdir()):
                if p.name.startswith(("m5_70", "m5_68", "m5_73", "m5_74", "m5_75", "m5_77")):
                    out["scripts/__pycache__/" + p.name] = _sha(p)
    return out


def listing_digest(lst):
    return hashlib.sha256(json.dumps(sorted(lst.items())).encode()).hexdigest()


def verify_frozen(fz):
    fz = Path(fz)
    why = []
    if not (fz / "hashes.json").exists() or not (fz / "IDENTITY.txt").exists():
        return ["not a frozen set (no hashes or identity)"]
    hs = json.loads((fz / "hashes.json").read_text())["hashes"]
    for nm, h in hs.items():
        if not (fz / nm).exists() or _sha(fz / nm) != h:
            why.append(f"the frozen copy of {nm} differs from its hash")
    for p in fz.glob("*.py"):
        if p.name not in hs:
            why.append(f"{p.name} is not in the frozen set")
    if identity_of(hs) != (fz / "IDENTITY.txt").read_text().strip():
        why.append("the identity differs")
    return why


def items_records(kdir):
    d = Path(kdir) / "items"
    return sorted(p for p in d.rglob("*") if p.is_file()) if d.exists() else []


def freeze(kdir, src, mem):
    """the scripts copied and hashed at the launch (K/scripts_frozen), the imported scripts included; the memory rule
    recorded with them; refused while K/items/ holds any record"""
    kdir, src = Path(kdir), Path(src)
    if items_records(kdir):
        raise SystemExit("refused: K/items/ holds records; a new freeze needs an empty items folder")
    if src.name == "scripts_frozen":
        raise SystemExit("refused: the freeze copies from the tracked scripts, not from a frozen copy")
    fz = kdir / "scripts_frozen"
    if fz.exists():
        shutil.rmtree(fz)
    fz.mkdir(parents=True)
    hashes = {}
    for nm in ALL_SCRIPTS:
        shutil.copy2(src / nm, fz / nm)
        hashes[nm] = _sha(fz / nm)
    ident = identity_of(hashes)
    (fz / "hashes.json").write_text(json.dumps(dict(hashes=hashes), indent=1, sort_keys=True))
    (fz / "IDENTITY.txt").write_text(ident + "\n")
    est = kdir / "estimates.json"
    (fz / "launch.json").write_text(json.dumps(dict(identity=ident, mem_rule_values=float(mem), source=str(src),
                                                    epoch=time.time(),
                                                    estimates=(json.loads(est.read_text()) if est.exists() else None)),
                                               indent=1))
    return ident


def driver_lock(kdir):
    import fcntl
    kdir = Path(kdir)
    fh = open(kdir / "driver.lock", "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        pid = (kdir / "driver_pid.txt").read_text().strip() if (kdir / "driver_pid.txt").exists() else "unknown"
        raise SystemExit(f"refused: another driver holds the lock (pid {pid})")
    (kdir / "driver_pid.txt").write_text(str(os.getpid()))
    return fh


def _arg(name):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else None


# section 14: "between tries only a defect of the control's own script may change": the top-level definitions of
# m5_77_run.py that are each control's own (the reproduced controls are M5.75's, imported unchanged: none here)
CONTROL_CODE = {"C-15": ("control_C15", "_c15_compare", "_hist_fields"), "C-16": ("control_C16", "library_versions"),
                "C-17": ("control_C17",), "C-18": ("control_C18",), "C-19": ("control_C19",),
                "C-20": ("control_C20", "stops_as_rungs"), "C-21": ("control_C21", "wall_terms"),
                "C-22": ("control_C22", "_PgView"), "C-23": ("control_C23",), "C-24": ("control_C24",),
                "C-25": ("control_C25",), "C-26": ("control_C26",), "C-27": ("control_C27",),
                "C-28": ("control_C28",), "C-29": ("control_C29_first", "c29_failing"), "C-30": ("control_C30",)}
# the planted inputs and known answers live outside every control's own code (planted_field, synthetic_g3_cases,
# toy_q23, pure_winding, tanh_profile): a retry cannot change them; nor any number written in a control's own code


def numbers_of(src):
    """the numeric constants and the comparison operators of a source segment, in order (what a bar or a planted
    answer is made of)"""
    import ast
    out = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            out.append(node.value)
        elif isinstance(node, ast.Compare):
            out.append(tuple(type(o_).__name__ for o_ in node.ops))
    return out
READ_PARTS = ("items", "scripts_frozen", "SERIAL_DONE", "CHECKS_NOT_MET", "CODE_FAULT", "REFUSED", "ENERGY_ROSE",
              "PROJECTION_OVER_48", "SERIAL_CUT", "logs_serial.txt", "logs_final.txt", "driver_log.txt",
              "driver_pid.txt", "STOPPED")
KEEP_ACROSS_READS = ("cut.json", "timing.json")      # the go's timing and cut, kept by a retry (section 15: once)


def top_level_parts(text):
    import ast
    tree = ast.parse(text)
    out = {}
    for i, node in enumerate(tree.body):
        seg = ast.get_source_segment(text, node) or ""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = seg
        else:
            out[f"<statement {i}>"] = seg
    return out


def retry(kdir, src, cid, note):
    """a retry of a control after a change of its own script (taken only on a message): the control named in
    K/CHECKS_NOT_MET with tries left; the change refused where it reaches outside the control's own code; the read
    moved whole to K/read_<n>/ (the tries log stays outside every read); a new freeze (a new identity)"""
    import difflib
    kdir, src = Path(kdir), Path(src)
    cnm = kdir / "CHECKS_NOT_MET"
    if not cnm.exists() or cid not in json.loads(cnm.read_text()).get("controls", {}):
        raise SystemExit(f"refused: {cid} is not named in K/CHECKS_NOT_MET")
    if (kdir / "SERIAL_DONE").exists():
        raise SystemExit("refused: the serial part has ended")
    log = json.loads((kdir / "tries" / "log.json").read_text()) if (kdir / "tries" / "log.json").exists() else \
        dict(tries={}, retries=[])
    tr = log["tries"].get(cid, [])
    if not tr or tr[-1]["met"] or sum(1 for t_ in tr if not t_["met"]) >= 3:
        raise SystemExit(f"refused: {cid}'s last try was not a miss, or it was not met at its third try")
    fz = kdir / "scripts_frozen"
    old_h = json.loads((fz / "hashes.json").read_text())["hashes"]
    changed = sorted(nm for nm in ALL_SCRIPTS if _sha(src / nm) != old_h.get(nm))
    if not changed:
        raise SystemExit("refused: no script changed")
    own = set(CONTROL_CODE.get(cid, ()))
    bad = []
    for nm in changed:
        a, b = (fz / nm).read_text(), (src / nm).read_text()
        pa, pb = top_level_parts(a), top_level_parts(b)
        for key in sorted(set(pa) | set(pb)):
            if pa.get(key) != pb.get(key) and not (nm == "m5_77_run.py" and key in own):
                bad.append(f"{nm}: {key}")
            elif pa.get(key) != pb.get(key) and numbers_of(pa.get(key) or "") != numbers_of(pb.get(key) or ""):
                bad.append(f"{nm}: {key} (a number of the control's own code changed: a bar, a size or an input)")
    n = 1 + max([int(p_.name.split("_")[1]) for p_ in kdir.glob("read_*")] or [0])
    (kdir / "tries").mkdir(parents=True, exist_ok=True)
    diff_f = kdir / "tries" / f"retry_{n}_{cid}.diff"
    with open(diff_f, "w") as fh:
        for nm in changed:
            fh.writelines(difflib.unified_diff((fz / nm).read_text().splitlines(keepends=True),
                                               (src / nm).read_text().splitlines(keepends=True), f"frozen/{nm}",
                                               f"tracked/{nm}"))
    if bad:
        raise SystemExit(f"refused: the change reaches outside {cid}'s own code ({'; '.join(bad[:10])}); the diff is "
                         f"kept: {diff_f}")
    mem = json.loads((fz / "launch.json").read_text())["mem_rule_values"]
    dest = kdir / f"read_{n}"
    dest.mkdir()
    for nm in READ_PARTS:
        if (kdir / nm).exists():
            shutil.move(str(kdir / nm), str(dest / nm))
    new_id = freeze(kdir, src, mem)
    (kdir / "items").mkdir(parents=True, exist_ok=True)
    for nm in KEEP_ACROSS_READS:
        if (dest / "items" / nm).exists():
            d_ = json.loads((dest / "items" / nm).read_text())
            d_.update(identity=new_id, kept_from_identity=d_.get("identity"))
            (kdir / "items" / nm).write_text(json.dumps(d_, indent=1))
    log.setdefault("retries", []).append(dict(control=cid, old_hashes=old_h, changed=changed, diff=str(diff_f),
                                              read_moved_to=str(dest), new_identity=new_id, note=note,
                                              epoch=time.time()))
    tmp = kdir / "tries" / "log.json.tmp"
    tmp.write_text(json.dumps(log, indent=1))
    os.replace(tmp, kdir / "tries" / "log.json")
    return new_id


_DRIVER_LOCK = None
if __name__ == "__main__" and "--retry" in sys.argv:
    print(retry(_arg("--run"), HERE, _arg("--retry"), _arg("--note") or ""))
    raise SystemExit(0)
if __name__ == "__main__" and "--freeze" in sys.argv:
    if not _arg("--mem-rule"):
        raise SystemExit("refused: the memory rule is given at the freeze (--mem-rule VALUES)")
    print(freeze(_arg("--run"), HERE, float(_arg("--mem-rule"))))
    raise SystemExit(0)
if __name__ == "__main__" and "--driver" in sys.argv:
    # the lock, the frozen set's check and C-29's first listing, all before the first import of a script of record
    _K = Path(_arg("--run")).resolve()
    _DRIVER_LOCK = driver_lock(_K)
    _why = verify_frozen(HERE) if HERE.parent.resolve() == _K else ["the driver runs from the run folder's frozen copy"]
    if _why:
        (_K / "REFUSED").write_text("\n".join(_why) + "\n")
        raise SystemExit("refused: " + "; ".join(_why))
    _first = _K / "c29_first_listing.json"
    if not _first.exists():
        _lst = listing29(find_rdir(_K))
        _tmp = _first.with_name(_first.name + ".tmp")
        _tmp.write_text(json.dumps(dict(files=_lst, n=len(_lst), digest=listing_digest(_lst), epoch=time.time(),
                                        identity=(HERE / "IDENTITY.txt").read_text().strip(), before_imports=True),
                                   indent=0))
        os.replace(_tmp, _first)

if HERE.name != "scripts_frozen":
    raise SystemExit("m5_77_run.py runs only from a frozen copy (--freeze copies it to K/scripts_frozen; the "
                     "development copy is K/dev/scripts_frozen)")
sys.path.insert(0, str(HERE))

import m5_77_continue as CO  # noqa: E402
import m5_77_plain as PL  # noqa: E402
import m5_77_reads as P3  # noqa: E402

RUN75, DS = CO.RUN75, CO.DS
EN, KK, HX, LT, C73 = CO.EN, CO.KK, CO.HX, CO.LT, CO.C73
RUN74 = RUN75.RUN74
KK.own_dirs()

import signal  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

KDIR = HERE.parent
RDIR = find_rdir(HERE)
SCRIPTS = RDIR / "scripts"
IDENTITY = RUN75.IDENTITY
CFG = KK.CFG
write_json, read_json, save_npz, load_npz = KK.write_json, KK.read_json, KK.save_npz, KK.load_npz
read_json_safe = CO.read_json_safe

RES4 = ("A24", "A36", "A48", "B24")
ANG3 = ("A24", "A36", "A48")
GRID_OF = {"A24": "A", "A36": "A", "A48": "A", "B24": "B"}
KTAGS = ("K1", "K2", "K3")
LADDER = (0.1, 0.3, 1.0)
VECS = ("dir", "time")
TRIES = 3
SLOTS = 12
CONTROLS = ("C-15", "C-16", "C-17", "C-18", "C-19", "C-20", "C-21", "C-22", "C-23", "C-24", "C-25", "C-26",
            "C-27", "C-28", "C-30")
REPRO = ("C-1", "C-2", "C-3", "C-4", "C-5", "C-8", "C-9", "C-11", "C-12", "C-13", "C-14")
GUARDS_P1 = ("C-15", "C-16", "C-17", "C-18", "C-19", "C-20", "C-21", "C-29", "C-30") + REPRO
GUARDS_P2 = ("C-18", "C-20", "C-21", "C-22", "C-23", "C-24", "C-25", "C-29") + REPRO
GUARDS_P3 = {"separable": ("C-20", "C-26", "C-29"), "minor": ("C-20", "C-27", "C-22", "C-23", "C-29"),
             "kinetic": ("C-20", "C-28", "C-29")}
# section 14, the column "Already Read", as written
ALREADY_READ = {
    "C-15": "M5.75's stored record of C-13, case (b) at 24 angles: an endpoint within the band at step 46 (where the "
            "step counts of amendment 1 come from)",
    "C-16": "M5.75's stored trail (a reproduction)",
    "C-17": "the hashes (Q15: all 16 match); the changes and O8 (M5.75's record: a reproduction)",
    "C-18": "none", "C-19": "none",
    "C-20": "the stops' clauses (section 13)",
    "C-21": "both readings (Q13: -7.4e-16, -2.9e-15; -0.46 to -0.48)",
    "C-22": "(a) at the stored line's own winding: the integral beyond rho = 1 against the pure winding's (Q12; not "
            "the control's input)",
    "C-23": "none",
    "C-24": "the stored line's rc (Q12; not the control's input)",
    "C-25": "the stored line's slope by window (Q18; not the control's input)",
    "C-26": "(b): M5.70's stored values (a reproduction)",
    "C-27": "none", "C-28": "none",
    "C-29": "the listing of the four folders at plan time (file counts and sizes)",
    "C-30": "the two stops: images to the bit at step 300 (M5.75's C-6, a reproduction)",
}
for _c in REPRO:
    ALREADY_READ[_c] = "M5.75's go: " + RUN75.ALREADY_READ.get(_c, "") + " (a reproduction of M5.75's reading)"
BEFORE_FREEZE = {}


def _ctl(cid, met, **kw):
    d = dict(control=cid, met=bool(met))
    d.update(kw)
    return d


# ============================================================================= the tries (section 14)
def tries_path(kdir):
    return Path(kdir) / "tries" / "log.json"


def tries_log(kdir):
    f = tries_path(kdir)
    return json.loads(f.read_text()) if f.exists() else dict(tries={}, retries=[], accepted=[])


def write_tries(kdir, log):
    f = tries_path(kdir)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(log, indent=1))
    os.replace(tmp, f)


def run_control(cid, kdir, fn):
    """one try of a control under this identity: met only when its known answer is met AND its failing input fails;
    at most three counted tries; a try after a miss only under a new identity (a change of the control's own
    script, kept with its diff)"""
    kdir = Path(kdir)
    f = kdir / "items" / "controls" / f"{cid}.json"
    if f.exists():
        d = read_json(f)
        if d.get("identity") == IDENTITY:
            return dict(d, state="reused")
        raise SystemExit(f"refused: the record of {cid} is of another frozen identity")
    log = tries_log(kdir)
    tr = log["tries"].get(cid, [])
    misses = sum(1 for t in tr if not t["met"])
    if misses >= TRIES:
        return dict(control=cid, met=False, state="final", reason="not met at its third try", tries=len(tr))
    if tr and not tr[-1]["met"] and tr[-1].get("identity") == IDENTITY:
        return dict(control=cid, met=False, state="refused", tries=len(tr),
                    reason="a try after a miss needs a change of the control's own script (a new identity)")
    t0 = time.time()
    try:
        rec = fn()
    except LT.Cut:
        raise
    except BaseException as e:  # noqa: BLE001  (a control that raised: a counted try, not met)
        rec = dict(control=cid, met=False, failing_input_fails=False, raised=f"{type(e).__name__}: {e}",
                   traceback=traceback.format_exc()[-4000:])
    known = bool(rec["met"])
    fails = bool(rec.get("failing_input_fails"))
    rec.update(known_answer_met=known, failing_input_fails=fails, met=bool(known and fails), wall_s=time.time() - t0,
               state="run", already_read=ALREADY_READ.get(cid), read_before_freeze=BEFORE_FREEZE.get(cid))
    log = tries_log(kdir)
    tr = log["tries"].setdefault(cid, [])
    tr.append(dict(try_n=len(tr) + 1, identity=IDENTITY, met=rec["met"], known_answer_met=known,
                   failing_input_fails=fails, epoch=time.time()))
    write_tries(kdir, log)
    rec["try_n"] = len(tr)
    write_json(f, rec)
    return rec


# ============================================================================= the jobs (section 15)
def banded(res):
    """the banded values of one array on a resolution (A24w12 included)"""
    if res == "A24w12":
        Nr, N = 768, 24
    else:
        g, N = RUN75.RES[res]
        Nr = 751 if g == "A" else 1501
    nb = 6 * (N - 1) + 4 * N
    return float((2 * nb) * (10 + (Nr - 2) * nb))


def declared(job):
    """four banded arrays declared per run at its resolution (section 15); the sector solves and part 3's items hold
    none of the polar grids' bands"""
    if job["kind"] in ("cont", "kick", "carry", "wall", "wall_line"):
        return 4.0 * banded(job["res"])
    return 0.0


def default_cut():
    return dict(cont_cap=CO.CAP_P1, p2_cap=300, dropped=[], steps=[], skipped=[])


def job_list(cut=None):
    """the pool's jobs in section 15's order, each with its prerequisites: part 2's six sector solves first; the A48
    continuations; part 2's chains on A48, A36, B24 (a line's carry at one coefficient, then its two kicks); the
    remaining continuations (A36, B24, A24); the wall arm (its solve and carry, then its two runs); part 2's A24
    chains; the A24 prints; part 3's three items last"""
    cut = cut or default_cut()
    drop = set(cut.get("dropped", []))
    part2 = "part2" not in drop
    grids = ("A",) if "p2_B24" in drop else ("A", "B")
    J = []

    def add(jid, kind, res=None, after=(), **kw):
        j = dict(id=jid, kind=kind, res=res, after=list(after), **kw)
        j["declared"] = declared(j)
        J.append(j)
    if part2:
        for g in grids:
            for i, kt in enumerate(KTAGS):
                add(f"S2_{g}_{kt}", "solve", None, [f"S2_{g}_{KTAGS[i - 1]}"] if i else [], grid=g, ktag=kt)
    for vec in VECS:
        add(f"C_R1_A48_{vec}+", "cont", "A48")

    def chain(res):
        g = GRID_OF[res]
        if g not in grids:
            return
        for kt in KTAGS:
            add(f"P2C_{res}_{kt}", "carry", res, [f"S2_{g}_{kt}"], ktag=kt)
            for vec in VECS:
                add(f"P2_{res}_{kt}_{vec}+", "kick", res, [f"P2C_{res}_{kt}", f"S2_A_{kt}"], ktag=kt, vec=vec)
    if part2:
        for res in ("A48", "A36", "B24"):
            chain(res)
    for res in ("A36", "B24", "A24"):
        for vec in VECS:
            add(f"C_R1_{res}_{vec}+", "cont", res)
    add("W12_line", "wall_line", "A24w12")
    for vec in VECS:
        add(f"W12_{vec}+", "wall", "A24w12", ["W12_line"], vec=vec)
    if part2:
        chain("A24")
    for rid in ("R1_A24_dir+_n7577", "R1_A24_time+_n7577"):
        add("C_" + rid, "cont", "A24")
    if "second_sign" not in drop:
        add("C_R1_A24_dir-", "cont", "A24")
    if "n0" not in drop:
        for rid in ("R1_A24_dir+_n0", "R1_A24_dir-_n0", "R1_A24_time+_n0"):
            add("C_" + rid, "cont", "A24")
    if "part3" not in drop:
        for it in ("separable", "minor", "kinetic"):
            add(f"P3_{it}", "p3", None, item=it)
    return J


def job_of(jid, cut=None):
    for j in job_list(cut):
        if j["id"] == jid:
            return j
    raise KeyError(jid)


def coefficients_rec(kdir):
    return read_json(Path(kdir) / "items" / "coefficients.json")


def k_of(kdir, ktag):
    return float(coefficients_rec(kdir)["A"]["K"][KTAGS.index(ktag)])


def cut_rec(kdir):
    f = Path(kdir) / "items" / "cut.json"
    return read_json(f) if f.exists() else default_cut()


# ============================================================================= part 2: the solves and the carries
def solve_job(jid, out, kdir):
    """one sector solve of part 2 (section 9): grid A or B at K1 from the stored line, at K2 from K1's end, at K3 from
    K2's end; on grid A also the vectors at 3/2 with the term and their amplitudes (n's amplitude on every rung)"""
    out, kdir = Path(out), Path(kdir)
    _, g, kt = jid.split("_")
    rec = dict(item=jid, grid=g, ktag=kt, code_fault=False, started_epoch=time.time(), final=False)
    try:
        K = k_of(kdir, kt)
        rec["K"] = K
        i = KTAGS.index(kt)
        if i == 0:
            L = KK.load_line(g)
            if not L["ok"]:
                rec.update(word="NOT SOLVED", final=True, reason="the stored profile's hash differs from its end file")
                return rec
            r, X10 = L["r"], L["X10"]
        else:
            prev = read_json(kdir / "items" / f"S2_{g}_{KTAGS[i - 1]}" / "result.json")
            if prev.get("word") != "SOLVED":
                rec.update(word="NOT SOLVED", final=True, reason=f"the solve at {KTAGS[i - 1]} was not solved: every "
                           f"later coefficient in the continuation runs no carry and no kick")
                return rec
            z = load_npz(kdir / "items" / f"S2_{g}_{KTAGS[i - 1]}" / "line.npz")
            r, X10 = z["r"], z["X10"]
        sol = PL.solve_line(r, X10, CFG, K)
        rec["solve"] = {k_: v_ for k_, v_ in sol.items() if k_ != "X10"}
        rec["word"] = sol["word"]
        rec["reason"] = sol["reason"]
        rec["E"] = sol["E"]
        if sol["word"] == "SOLVED":
            save_npz(out / "line.npz", r=r, X10=sol["X10"])
            if g == "A":
                bv = CO.block_vectors(r, sol["X10"], CFG, KK.NU, K)
                rec["a24"] = {w_: dict(a=KK.amp_of(p_["Z"], sol["X10"], RUN75.S_REC)[0], value=p_["value"])
                              for w_, p_ in bv["pick"].items()}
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


SIGMA_BAR, SLOPE_BAR, SIGMA_END_BAR, OUT_SIGMA = 1.5e-4, 2e-5, 1e-6, 1e-6


def line_checks(r, X10, N, K, cfg=CFG, R_w=8.0):
    """(G5), (G8), (G9), (G10) at a solved line on one rung"""
    line = KK.line_samples(X10, N)
    pg = KK.PG(r, N, cfg, line)
    F = EN.F1(pg, X10)
    delta = float(cfg["delta"])
    k = PL.stiffness_k(cfg, K)
    u = X10[:, 1]
    sg = CO.sigma_state(F, line, K)
    slope_w = float((u[-1] - u[-2]) / (r[-1] - r[-2]))
    sw = PL.sigma_of(sg["E_pin"], sg["E_4"], K, delta, R_w=float(r[-1]), k=k, u_slope_w=slope_w)
    core = PL.core_radius(r, u)
    e_el = PL.element_energies(F, line, K)
    Sfit, npts = PL.slope_fit(r, e_el)
    S = PL.s_closed(K, delta)
    St = PL.s_tail(r, K, delta, float(cfg["H"]), k)
    E_lineK = float(np.sum(e_el))
    out = dict(sigma=sg["sigma"], sigma_W=sw["sigma_W"], E_pin=sg["E_pin"], E_4=sg["E_4"], den=sg["den"], k=k,
               u_slope_wall=slope_w, sigma_met=bool(abs(sg["sigma"]) <= SIGMA_BAR), core=core,
               rc_bisect=PL.core_radius_bisect(r, u), S_fit=Sfit, S=S, S_tail=St, fit_nodes=npts,
               S_fit_over_S=(Sfit / S if S else None), S_fit_over_S_tail=(Sfit / St if St else None),
               slope_met=bool(St != 0 and abs(Sfit / St - 1.0) <= SLOPE_BAR), E_line_K_elements=E_lineK,
               B=PL.core_energy(E_lineK, K, delta, R_w, core["rc"]))
    return out


def counts_by_number(r, X10, K, N, sigma=-1e-5):
    """the counts below -1e-5 at every half-integer number the rung carries (the read's block with the term's), real
    directions; printed where a line holds at 3/2"""
    hs = HX.local_hessians(X10, r, CFG)
    out = {}
    for j in range(N // 2):
        nu = 0.5 + j
        bm = HX.block_matrices_extra(hs, r, KK.ANTI, nu, True, PL.node_blocks(r, KK.ANTI, nu, True, K))
        c, s, ok = HX._count(bm["D"], bm["C"], bm["G"], float(sigma), 1)
        out[str(nu)] = dict(count=2 * int(c), singular=bool(s))
    return out


def carry_job(jid, out, kdir):
    """one carry of part 2 (section 9) on one rung at one coefficient: the line's carry (L1, L2, L5, L6, the vectors,
    L4, the pre-test), (G5) with |sigma| <= 1.5e-4 (a miss names the line STATIONARITY MISSED: no kick), (G8), (G9)
    with |S_fit / S_tail - 1| <= 2e-5, (G10)"""
    out, kdir = Path(out), Path(kdir)
    _, res, kt = jid.split("_")
    g, N = GRID_OF[res], RUN75.RES[res][1]
    rec = dict(item=jid, res=res, ktag=kt, code_fault=False, started_epoch=time.time(), final=False)
    try:
        sr = read_json(kdir / "items" / f"S2_{g}_{kt}" / "result.json")
        K = float(sr["K"]) if sr.get("K") is not None else k_of(kdir, kt)
        rec["K"] = K
        if sr.get("word") != "SOLVED":
            rec.update(word="NOT SOLVED", final=True, reason=sr.get("reason"))
            return rec
        z = load_npz(kdir / "items" / f"S2_{g}_{kt}" / "line.npz")
        r, X10 = z["r"], z["X10"]
        car = CO.carry_line(f"{res} {kt}", r, X10, N, CFG, K, E_solve=float(sr["E"]), out_dir=out)
        rec["carry"] = car
        lc = line_checks(r, X10, N, K)
        rec["checks"] = lc
        rec["sigma"] = dict(sigma=lc["sigma"], den=lc["den"])
        # THE LINE HOLDS AT 3/2 only on a carried block with no vector of that kind below -1e-5; a failed count or
        # bisection is NOT CARRIED (the carry's own word), never a line that holds
        rec["holds_at_3_2"] = {v_: bool(car["checks"]["block"]["met"] and not car["vectors"][v_]["found"])
                               for v_ in VECS}
        if any(rec["holds_at_3_2"].values()):
            rec["counts_by_number"] = counts_by_number(r, X10, K, N)
        rec["stationarity_missed"] = not lc["sigma_met"]
        rec["grid_condition"] = PL.grid_condition(lc["core"])
        rec["word"] = car["word"]
        if not lc["slope_met"] and rec["word"] is None:
            rec["word"] = "NOT CARRIED"
            car["missed"].append("(G9)")
        if rec["word"] is None and rec["stationarity_missed"]:
            rec["word"] = "STATIONARITY MISSED"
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


# ============================================================================= part 3's items
def p3_separable(kdir):
    """(G11): (i) the reduction in symbols on the closed form at the three splits, the residual by radius; (ii) the
    stored gaps and their extrapolations; the words at the author's limit, the split to zero and the wall to
    infinity printed, and at the limit the residual names"""
    out = dict(residuals={}, profiles={})
    rA = HX.grid_r("A")
    st = P3.structures()
    res_max = {}
    places = []
    ident = True
    for key, dl in P3.ZERO_KEYS:
        cfg = HX.key_cfg(key)
        X10 = HX.closed_X10(rA, dl)
        rho09 = float(np.interp(0.9 * dl / 2.0, X10[:, 1], rA))
        res_max[dl] = []
        for nu in P3.NUS:
            for (kind, pol), c in st.items():
                sp_ = P3.separable(rA, X10, nu, cfg, c)
                rho = sp_["rho"]
                res = sp_["residual"]
                pl = P3.residual_place(res, rho, rho09, float(rA[-1]))
                row = dict(alpha_max=float(np.max(np.abs(sp_["alpha"]))),
                           gamma_max=float(np.max(np.abs(sp_["gamma"]))),
                           gamma_imag_max=float(np.max(np.abs(sp_["gamma_imag"]))), place=pl["place"],
                           residual_largest=pl["largest"])
                out["residuals"][f"{key}|{nu}|{kind}|{pol}"] = row
                if pol == "l = nu - 1/2":
                    res_max[dl].append(float(np.max(np.abs(res))))
                    places.append(pl["place"])
                    ident = ident and row["alpha_max"] <= 1e-12 and row["gamma_max"] <= 1e-12 and \
                        float(np.max(np.abs(res))) <= 1e-12
                if nu in (1.5, 3.5, 11.5) and pol == "l = nu - 1/2":
                    sel = np.arange(0, len(rho), 40)
                    out["profiles"][f"{key}|{nu}|{kind}"] = dict(rho=rho[sel], alpha=sp_["alpha"][sel],
                                                                 beta=sp_["beta"][sel], residual=res[sel])
    out["places"] = sorted(set(places))
    out["residual_limit"] = dict(limit=P3.limit_of_places(places), largest_by_split={str(d_): max(v_) for d_, v_ in
                                                                                   res_max.items()})
    out["identity"] = bool(ident)
    sg = P3.stored_gaps()
    out["stored"] = sg
    out["words"] = P3.words_separable(ident, places, {k_: v_ for k_, v_ in sg["rows"].items()}, sg["split"],
                                      residual_max=out["residual_limit"]["largest_by_split"])
    return out


def p3_kinetic(kdir):
    """(G13), (G14): H-2's stored line on A24 and its two vectors at 3/2 recomputed by the read's code (seed 7071)"""
    L = KK.load_line("A")
    if not L["ok"]:
        return dict(word=None, reason="the stored profile's hash differs")
    r, X10, end = L["r"], L["X10"], L["end"]
    line = KK.line_samples(X10, 24)
    pg = KK.PG(r, 24, CFG, line)
    hs = HX.local_hessians(X10, r, CFG)
    bm = HX.block_matrices(hs, r, KK.ANTI, KK.NU, True)
    V, other = {}, {}
    for which in VECS:
        v = KK.stored_value(end, which)
        z = HX.inverse_vector(bm, v["value"], seed=KK.SEED_V)
        Z = np.zeros((len(r), 4), complex)
        Z[:z.shape[0]] = z
        cont = HX.vector_content(bm, z, end["rho_0.9"])
        other[which] = float(cont["f_E"].get(KK.VEC["time" if which == "dir" else "dir"]["group"], 0.0))
        V[which] = KK.kick_field(pg, Z)
    return P3.kinetic_read(pg, line, V, other)


def p3_job(jid, out, kdir):
    out, kdir = Path(out), Path(kdir)
    it = jid.split("_", 1)[1]
    rec = dict(item=jid, read=it, code_fault=False, started_epoch=time.time(), final=False)
    try:
        if it == "separable":
            rec["result"] = p3_separable(kdir)
        elif it == "minor":
            rec["result"] = P3.minor_block_read()
        elif it == "kinetic":
            rec["result"] = p3_kinetic(kdir)
        else:
            raise KeyError(it)
        rec["word"] = "READ"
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


# ============================================================================= one job of the pool
_ITEM_LOCK = None


def item_lock(out):
    import fcntl
    fh = open(Path(out) / "worker.lock", "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def item_busy(kdir, jid):
    d = Path(kdir) / "items" / jid
    if not (d / "worker.lock").exists():
        return False
    fh = item_lock(d)
    if fh is None:
        return True
    fh.close()
    return False


def run_item(jid, kdir):
    """one job; its function ALWAYS ends by writing items/ID/result.json"""
    global _ITEM_LOCK
    kdir = Path(kdir)
    out = kdir / "items" / jid
    out.mkdir(parents=True, exist_ok=True)
    _ITEM_LOCK = item_lock(out)
    if _ITEM_LOCK is None:
        raise SystemExit(f"{jid}: refused: another worker holds this item")
    old = out / "result.json"
    if old.exists():
        o = read_json(old)
        if o.get("code_fault"):
            raise SystemExit(f"{jid}: a faulted item is never resumed")
        if o.get("identity") != IDENTITY:
            raise SystemExit(f"{jid}: a record of another frozen identity is there")
        if o.get("final"):
            return o
    signal.signal(signal.SIGTERM, KK._on_term)
    signal.signal(signal.SIGINT, KK._on_term)
    cap_f = kdir / "cap_epoch.txt"
    KK.Flags.cap_epoch = float(cap_f.read_text().strip()) if cap_f.exists() else None
    cut = cut_rec(kdir)
    j = job_of(jid, cut)
    if j["kind"] == "cont":
        return CO.run_continuation(jid, out, kdir, cap_total=int(cut["cont_cap"]),
                                   steps=tuple(s for s in CO.STATED_P1 if s < int(cut["cont_cap"]))
                                   + (int(cut["cont_cap"]),))
    if j["kind"] == "wall_line":
        return CO.wall_line_job(out, kdir)
    if j["kind"] == "wall":
        return CO.run_wall(jid, out, kdir, cap_total=int(cut["cont_cap"]),
                           steps2=tuple(s for s in CO.STATED_P1 if s < int(cut["cont_cap"])) + (int(cut["cont_cap"]),))
    if j["kind"] == "solve":
        return solve_job(jid, out, kdir)
    if j["kind"] == "carry":
        return carry_job(jid, out, kdir)
    if j["kind"] == "kick":
        c2 = int(cut["p2_cap"])
        return CO.run_term_kick(jid, out, kdir, j["res"], GRID_OF[j["res"]], k_of(kdir, j["ktag"]), j["ktag"],
                                j["vec"], cap=c2, steps=(10, 30, 100, c2))
    if j["kind"] == "p3":
        return p3_job(jid, out, kdir)
    raise KeyError(jid)


# ============================================================================= the timing unit, the projection, the cut order
def _toy_w12(seed=1):
    r, _ = CO.wall_grid()
    X10 = HX.closed_X10(r, 0.03)
    line = KK.line_samples(X10, 24)
    pg = KK.PG(r, 24, CFG, line)
    F = EN.F1(pg, X10)
    rng = np.random.default_rng(seed)
    x = pg.pack(line) + 1e-4 * rng.standard_normal(pg.n) * (np.arange(pg.n) >= 10)
    return pg, F, x


def _unit_on(pg, F, x, n_eg=20, n_h=2, n_f=20, seed=1):
    """M5.75's timing unit on one toy (the same measurements, for A24w12)"""
    X = pg.unpack(x)
    t = time.perf_counter()
    for _ in range(n_eg):
        F.delta_grad(x)
    t_eg = (time.perf_counter() - t) / n_eg
    t = time.perf_counter()
    for _ in range(3):
        F.delta(x)
    t_e = (time.perf_counter() - t) / 3
    t = time.perf_counter()
    F.check_f4(X)
    t_f4 = time.perf_counter() - t
    t = time.perf_counter()
    F.check_f5(X)
    t_f5 = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(n_h):
        ab = F.hessian(X)
    t_h = (time.perf_counter() - t) / n_h
    abp = RUN74._pd_band(ab, pg.kd)
    t_c = t_f = 0.0
    c = None
    for _ in range(n_f):
        t = time.perf_counter()
        cp = abp.copy()
        t_c += time.perf_counter() - t
        t = time.perf_counter()
        c = EN.band_factor(cp, overwrite=True)
        t_f += time.perf_counter() - t
        del cp
    v = np.random.default_rng(seed).standard_normal(pg.n)
    t = time.perf_counter()
    for _ in range(5):
        EN.band_solve(c, v)
    t_s = (time.perf_counter() - t) / 5
    t = time.perf_counter()
    for _ in range(5):
        EN.band_matvec(ab, v)
    t_mv = (time.perf_counter() - t) / 5
    t = time.perf_counter()
    cnt = RUN75.count_band(pg, ab, -1e-5)
    t_cnt = time.perf_counter() - t
    del c, abp, ab
    t = time.perf_counter()
    F.delta_X(X, 4 * F.mult)
    t_12n = time.perf_counter() - t
    t = time.perf_counter()
    KK.lab_energy(pg, X, 96)
    t_lab = time.perf_counter() - t
    return dict(n=pg.n, kd=pg.kd, banded_values=(pg.kd + 1) * pg.n, sampled_nodes=pg.Nr * F.S.n, energy_grad=t_eg,
                energy=t_e, f4=t_f4, f5=t_f5, hessian=t_h, factorization=t_f / n_f, copy=t_c / n_f, solve=t_s,
                matvec=t_mv, count=t_cnt, energy_12N=t_12n, lab96=t_lab,
                counts=dict(energy_grad=n_eg, hessians=n_h, factorizations=n_f), toy_count=cnt[0])


def _term_unit(pg, F, x, K=1e-3):
    """the term's assembly beside the unit: K L added into a band, the term's change with its gradient"""
    X = pg.unpack(x)
    ab = np.zeros((pg.kd + 1, pg.n), order="F")
    t = time.perf_counter()
    PL.add_band(pg, ab, K)
    t_band = time.perf_counter() - t
    del ab
    t = time.perf_counter()
    for _ in range(5):
        PL.q_change_grad(F, X, F.X10_ref)
    t_qg = (time.perf_counter() - t) / 5
    t = time.perf_counter()
    for _ in range(5):
        PL.q_change(F, X, F.X10_ref)
    t_qe = (time.perf_counter() - t) / 5
    return dict(term_band=t_band, term_grad=t_qg, term_energy=t_qe)


def _solve_unit(grid):
    """a sector solve with the term on a toy of the grid's size (the closed form at delta 0.02, A2 at the key's
    coupling): its wall time, and the read's block at 3/2 with its values and vectors"""
    r = HX.grid_r(grid)
    cfg = HX.RD.cfg70("E", 0.02, 0.051, "A2", 10)
    X10 = HX.closed_X10(r, 0.02)
    t = time.perf_counter()
    s0 = PL.solve_line(r, X10, cfg, 0.0)
    s1 = PL.solve_line(r, s0["X10"], cfg, 1e-3)
    t_solve = (time.perf_counter() - t) / 2.0
    t = time.perf_counter()
    CO.block_vectors(r, s1["X10"], cfg, KK.NU, 1e-3)
    t_block = time.perf_counter() - t
    return dict(solve=t_solve, block=t_block, words=[s0["word"], s1["word"]])


def timing77(res_list=("A24", "A36", "A48", "B24", "A24w12", "solve_A", "solve_B"), log=print):
    """section 15's timing unit on toy fields of the planned sizes, one resolution at a time; wall times and counts
    only (nothing read, the states discarded)"""
    out = {}
    for res in res_list:
        if res.startswith("solve_"):
            out[res] = _solve_unit(res.split("_")[1])
            log(f"timing {res}: " + json.dumps(out[res]))
            continue
        if res == "A24w12":
            pg, F, x = _toy_w12()
            row = _unit_on(pg, F, x)
        else:
            row = RUN75.timing_unit((res,), log=lambda s: None)[res]
            pg, F, x = RUN75._toy_res(res)
        row.update(_term_unit(pg, F, x))
        out[res] = row
        log(f"timing {res}: " + json.dumps({k_: (round(v_, 4) if isinstance(v_, float) else v_)
                                            for k_, v_ in row.items() if k_ != "counts"}))
    return out


def _per_step(u):
    return (u["hessian"] + 13 * (u["factorization"] + u["copy"]) + 33 * (u["solve"] + u["matvec"])
            + u["energy_grad"] + u["energy"] + u["f4"])


def estimates(kdir=None, launch=None):
    """the durations the timing unit does not measure (part 3's first and third items, the final process, the
    serial part's toys and one-dimensional reads), from K/estimates.json (local, recorded with the launch)"""
    lj = HERE / "launch.json" if launch is None else Path(launch)
    if kdir is None and lj.exists():
        e_ = json.loads(lj.read_text()).get("estimates")
        if e_:
            return e_
    f = Path(kdir or KDIR) / "estimates.json"
    if not f.exists():
        raise RuntimeError("K/estimates.json is missing (the durations the timing unit does not measure)")
    return json.loads(f.read_text())


def job_seconds(j, tm, cut):
    """a job at its caps, from the timing unit"""
    k = j["kind"]
    c1, c2 = int(cut["cont_cap"]), int(cut["p2_cap"])
    if k == "cont":
        u = tm[j["res"]]
        return RUN75.run_seconds(u, "R1", c1 - 300) + 18 * u["energy"] + 2 * u["hessian"]
    if k == "wall":
        u = tm["A24w12"]
        return RUN75.run_seconds(u, "R1", 300) + RUN75.run_seconds(u, "R1", c1 - 300) + 24 * u["energy"]
    if k == "wall_line":
        u = tm["A24w12"]
        return tm["solve_A"]["solve"] + 3 * u["hessian"] + u["count"] + u["factorization"] + 20 * u["energy"] + \
            tm["solve_A"]["block"]
    if k == "solve":
        sv = tm[f"solve_{j['grid']}"]
        return sv["solve"] + (sv["block"] if j["grid"] == "A" else 0.0)
    if k == "carry":
        u = tm[j["res"]]
        return 3 * u["hessian"] + 3 * u["term_band"] + u["count"] + u["factorization"] + 30 * u["energy"] + \
            30 * u["term_energy"] + tm[f"solve_{GRID_OF[j['res']]}"]["block"] + 4 * u["energy"]
    if k == "kick":
        u = tm[j["res"]]
        return (RUN75.run_seconds(u, "R1", c2) + c2 * (u["term_band"] + 2 * u["term_grad"] + 2 * u["term_energy"])
                + 2 * u["term_band"] + 12 * u["energy"])
    if k == "p3":
        if j["item"] == "minor":
            return 3 * (tm["solve_A"]["solve"] + tm["solve_B"]["solve"]) + 33 * (tm["solve_A"]["block"] +
                                                                                    tm["solve_B"]["block"])
        return float(estimates()[f"p3_{j['item']}_s"])
    raise KeyError(k)


def serial_seconds77(tm):
    """the serial part: M5.75's controls and carries reproduced (M5.75's serial estimate), C-16 (10 steps on A24 and
    its failing input), C-30 (2 x 30 steps on A24 and its failing input), C-17 (16 stops read back), C-21 (the lines,
    8 stops, a toy solve), C-23 (two solves on grid A), C-26 (b) (nine one-dimensional reads), the toys"""
    u = tm["A24"]
    s = RUN75.serial_seconds({r_: tm[r_] for r_ in RES4})
    s += 12 * _per_step(u) + 2 * u["hessian"]
    s += 66 * _per_step(u) + 2 * u["hessian"]
    s += sum(4 * tm[STOPS_RES[r_]]["energy"] for r_ in STOPS_RES)
    s += 2 * tm["A24"]["energy"] * 4 + 8 * 2 * tm["A48"]["energy"] + tm["solve_A"]["solve"]
    es = estimates()
    s += 2 * tm["solve_A"]["solve"] + float(es["c26_reads_s"]) + float(es["serial_toys_s"])
    return s


STOPS_RES = {k_: v_[0] for k_, v_ in CO.STOPS.items()}


def simulate77(jobs, secs, slots, mem, t0=0.0):
    """list scheduling in the jobs' order with their prerequisites, at most `slots` processes, the memory rule (a job
    starts only while the declared values of the running jobs stay under mem; the first job of an empty pool always
    starts; the first ready job that does not fit waits, and no later job passes it): returns the makespan from t0"""
    t = t0
    done = {}
    running = []
    queue = list(jobs)
    ids = {j["id"] for j in jobs}
    while queue or running:
        started = True
        while started and len(running) < slots:
            started = False
            for i, j in enumerate(queue):
                pre = [a_ for a_ in j["after"] if a_ in ids]
                if not all(a_ in done for a_ in pre):
                    continue
                used = sum(r_[2] for r_ in running)
                if running and used + j["declared"] > mem:
                    break
                running.append((j["id"], t + secs[j["id"]], j["declared"]))
                queue.pop(i)
                started = True
                break
        if not running:
            raise RuntimeError("a job waits on a prerequisite that never runs")
        running.sort(key=lambda r_: r_[1])
        jid, tend, _ = running.pop(0)
        t = tend
        done[jid] = t
    return t


def critical_path(jobs, secs):
    ids = {j["id"]: j for j in jobs}
    memo = {}

    def end(jid):
        if jid not in memo:
            j = ids[jid]
            memo[jid] = secs[jid] + max([end(a_) for a_ in j["after"] if a_ in ids] or [0.0])
        return memo[jid]
    best = max(ids, key=end)
    return end(best), best


def projection77(tm, cut, mem):
    """the slowest chain with the serial part before it, and the total over 12 slots under the memory rule, in hours"""
    jobs = job_list(cut)
    secs = {j["id"]: job_seconds(j, tm, cut) for j in jobs}
    ser = serial_seconds77(tm)
    cp, cp_id = critical_path(jobs, secs)
    total = simulate77(jobs, secs, SLOTS, mem)
    final = float(estimates()["final_s"])
    return dict(serial_h=ser / 3600.0, slowest_h=(ser + cp) / 3600.0, slowest_job=cp_id,
                total_h=(ser + total + final) / 3600.0, projection_h=max(ser + cp, ser + total + final) / 3600.0,
                jobs={k_: v_ / 3600.0 for k_, v_ in secs.items()}, n_jobs=len(jobs))


CUT_STEPS = (("(1)", "the second sign's continuation", dict(drop="second_sign")),
             ("(2)", "the three continuations with n = 0, beyond C-30's 30 steps", dict(drop="n0")),
             ("(3)", "part 2's B24 runs", dict(drop="p2_B24")),
             ("(4)", "part 3 to a go of its own", dict(drop="part3")),
             ("(5)", "part 2's cap to 200 on every rung", dict(p2_cap=200)),
             ("(6)", "the continuation's cap to 800 on every rung, the wall arm's with it", dict(cont_cap=800)),
             ("(6)", "the continuation's cap to 600 on every rung, the wall arm's with it", dict(cont_cap=600)),
             ("(7)", "part 2 to a go of its own", dict(drop="part2")))


def _apply(cut, step):
    c = json.loads(json.dumps(cut))
    if "drop" in step:
        if step["drop"] not in c["dropped"]:
            c["dropped"].append(step["drop"])
    if "p2_cap" in step:
        c["p2_cap"] = min(int(c["p2_cap"]), int(step["p2_cap"]))
    if "cont_cap" in step:
        c["cont_cap"] = min(int(c["cont_cap"]), int(step["cont_cap"]))
    return c


def cut_order77(tm, mem=None, proj=None, hours_left=None):
    """section 15's cut order, once, before the controls: while the slowest chain passes 30 hours, (A) the
    continuation's cap to 800 from the kick, (B) to 600 (the wall arm's with it); while the total over 12 slots
    passes 30 hours, steps (1) to (7) in order, a step that does not lower that total skipped; past 48 hours with the
    list spent the go does not start. hours_left: the hours between the launch and the cap epoch; the order is applied
    also while the projection passes them, and the go needs the projection within them (a reading of the 48-hour
    rule for a launch that is not at the go)"""
    proj = proj or (lambda c_: projection77(tm, c_, mem))
    lim = 30.0 if hours_left is None else min(30.0, float(hours_left))
    cut = default_cut()
    p = proj(cut)
    cut["before"] = {k_: v_ for k_, v_ in p.items() if k_ != "jobs"}
    cut["hours_left"] = hours_left
    cut["threshold_h"] = lim
    for cap, tag in ((800, "(A)"), (600, "(B)")):
        if p["slowest_h"] > lim:
            cut = _apply(cut, dict(cont_cap=cap))
            cut["steps"].append(f"{tag} the continuation's cap to {cap} steps from the kick on every rung, the wall "
                                f"arm's with it")
            p = proj(cut)
    for tag, what, step in CUT_STEPS:
        if p["total_h"] <= lim:
            break
        trial = _apply(cut, step)
        pt = proj(trial)
        if pt["total_h"] < p["total_h"]:
            trial["steps"] = cut["steps"] + [f"{tag} {what}"]
            trial["skipped"] = cut["skipped"]
            cut, p = trial, pt
        else:
            cut["skipped"].append(f"{tag} {what} (it does not lower the total over 12 slots)")
    cut["after"] = {k_: v_ for k_, v_ in p.items() if k_ != "jobs"}
    cut["jobs_h"] = p.get("jobs")
    cut["go"] = bool(p["projection_h"] <= (48.0 if hours_left is None else min(48.0, float(hours_left))))
    return cut


# ============================================================================= the controls C-15 to C-30 (section 14)
def _work(kdir, name):
    w = Path(kdir) / "cache" / "tmp" / name
    if w.exists():
        shutil.rmtree(w)
    w.mkdir(parents=True)
    return w


def _hist_fields(h):
    return KK.jsonable({k_: h.get(k_) for k_ in ("step", "E", "r", "q", "mu", "trials", "E_new", "accepted", "ns",
                                                  "pred", "kind")})


C15_SPLITS = ((14, 7), (15, 12))     # amendment 1 of the plan: 14 against 7 + 7, 15 against 12 + 3


def _c15_compare(kdir, w, case, N, n_all, n_first):
    """one comparison of C-15: n_all steps straight against n_first steps continued for n_all - n_first more from the
    state and radius at step n_first, the run's start energy carried; Phi of (G1) as each run computes it from its own
    carried start energy; the two failing inputs (the rule's own first radius; the start energy dropped)"""
    def P_():
        return RUN75.RingProblem(case, N)
    P = P_()
    y0 = P.T.T @ RUN75.ring_start(N, "S")
    P.E_start = P.delta(y0)
    ra = DS.trust_region(P, y0, w / f"straight_{n_all}.npz", cap=n_all)
    P = P_()
    P.E_start = P.delta(y0)
    DS.trust_region(P, y0, w / f"first_{n_first}.npz", cap=n_first)
    ys, sts = DS.load_state(w / f"first_{n_first}.npz")
    P = P_()
    rc = CO.continue_from(P, ys, sts["r"], sts["E_run_start"], w / f"cont_{n_first}.npz", n_all - n_first)
    ha = [_hist_fields(h_) for h_ in ra["state"]["history"]]
    hc = [_hist_fields(h_) for h_ in rc["state"]["history"]]
    tail = ha[n_first:]
    same = bool(len(tail) == len(hc) and all({k_: v_ for k_, v_ in a_.items() if k_ != "step"} ==
                                             {k_: v_ for k_, v_ in c_.items() if k_ != "step"}
                                             for a_, c_ in zip(tail, hc)) and np.array_equal(ra["x"], rc["x"]))
    phi_a = float(ra["state"]["E_run_start"] - ra["E_end"])
    phi_c = float(rc["state"]["E_run_start"] - rc["E_end"])
    P = P_()
    r_rule = max(0.1 * P.mnorm(ys - P.x_line), 1e3 * P.nu0)
    rf = CO.continue_from(P, ys, r_rule, sts["E_run_start"], w / f"fail_r_{n_first}.npz", n_all - n_first)
    part_r = bool(not np.array_equal(ra["x"], rf["x"]))
    P = P_()
    E_stop = P.delta(ys)
    re_ = CO.continue_from(P, ys, sts["r"], E_stop, w / f"fail_e_{n_first}.npz", n_all - n_first)
    phi_e = float(re_["state"]["E_run_start"] - re_["E_end"])
    return dict(n_all=n_all, n_first=n_first, steps_compared=len(hc), iterates_equal=same, Phi_straight=phi_a,
                Phi_continued=phi_c, Phi_equal=bool(phi_a == phi_c), words=[ra["word"], rc["word"]],
                split_step_accepted=(ha[n_first - 1].get("accepted") if len(ha) >= n_first else None),
                r_at_split=sts["r"], r_rule=r_rule, failing_radius_parts=part_r, Phi_start_dropped=phi_e,
                failing_start_energy_fails=bool(phi_e != phi_a))


def control_C15(kdir, case="b", N=24, splits=C15_SPLITS):
    """C-15 (amendment 1): on C-13's ring, case (b), at 24 angles by R1: 14 steps straight equal to the bit 7
    steps continued for 7 more, and 15 steps equal to the bit 12 steps continued for 3 more (a continuation right
    after a rejected step on the toys), from the state and radius at the split, the run's start energy carried; Phi
    of (G1) equal. Failing inputs: the continuation started at the rule's own first radius (the iterates part); the
    start energy dropped (Phi of (G1) differs)"""
    w = _work(kdir, "c15")
    rows = [_c15_compare(kdir, w, case, N, na, nf) for na, nf in splits]
    shutil.rmtree(w, ignore_errors=True)
    known = all(r_["iterates_equal"] and r_["Phi_equal"] for r_ in rows)
    fails = all(r_["failing_radius_parts"] and r_["failing_start_energy_fails"] for r_ in rows)
    return _ctl("C-15", known, comparisons=rows, case=case, N=N, amendment="amendment 1",
                failing_input="the continuation started at the rule's own first radius; the start energy dropped",
                failing_input_fails=fails)


def library_versions():
    import numba
    import scipy
    out = dict(numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__, python=sys.version.split()[0])
    try:
        cfgs = np.show_config(mode="dicts")
        out["blas"] = (cfgs.get("Build Dependencies") or {}).get("blas", {}).get("name")
    except Exception:  # noqa: BLE001
        out["blas"] = None
    return out


def control_C16(kdir, steps=10):
    """C-16: from R1_A24_dir+'s kick (M5.75's start, rebuilt by (E3) with seed 7576), 10 steps by the new set: every
    step's energy, radius, ratio q, shift and trials equal to M5.75's stored trail to the bit; on another library
    build within 1e-12 relative, said so. Failing input: the metric's shift 10 replaced by 11 (the trail parts at
    step 1)"""
    rid = "R1_A24_dir+"
    hrec, data = CO.load_stop(rid)
    if data is None:
        return _ctl("C-16", False, reason=hrec.get("reason"), failing_input_fails=False)
    setup = RUN75.setup_res("A24")
    spec, st, prob = CO.record_problem(rid, setup=setup)
    pg = st["pg"]
    X0eq = bool(np.array_equal(st["X0"], data["X0"]))
    w = _work(kdir, "c16")
    res = DS.trust_region(prob, pg.pack(st["X0"]), w / "s.npz", cap=steps)
    hn = [_hist_fields(h_) for h_ in res["state"]["history"][:steps]]
    ho = [_hist_fields(h_) for h_ in data["st"]["history"][:steps]]
    bit = bool(len(hn) == len(ho) == steps and hn == ho)
    rel = 0.0
    for a_, b_ in zip(hn, ho):
        for k_ in ("E", "r", "q", "mu", "E_new", "ns", "pred"):
            x, y = a_.get(k_), b_.get(k_)
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and y != 0:
                rel = max(rel, abs(x - y) / abs(y))
            elif x != y:
                rel = float("inf")
    spec2, st2, prob2 = CO.record_problem(rid, setup=setup, metric_shift=11.0)
    res2 = DS.trust_region(prob2, pg.pack(st2["X0"]), w / "f.npz", cap=1)
    h2 = [_hist_fields(h_) for h_ in res2["state"]["history"][:1]]
    part = bool(h2[:1] != ho[:1])
    shutil.rmtree(w, ignore_errors=True)
    known = bool(X0eq and (bit or rel <= 1e-12))
    return _ctl("C-16", known, X0_rebuilt_equal=X0eq, bit_equal=bit, largest_relative=rel, another_build=bool(not bit),
                versions=library_versions(), steps=steps, failing_input="the metric's shift 10 replaced by 11",
                failing_input_fails=part)


def control_C17(kdir):
    """C-17: each stop's sha256 against M5.75's summary (and the plan's table); its change (F1) on 3N angles against
    the stored change at the stop within 1e-15 relative; O8 within 1e-12. Failing input: a copy of a stop with one
    sample changed by 1e-12: refused"""
    sm = CO.summary75()
    rows = []
    setups = {}
    for rid, (res, due, role) in CO.STOPS.items():
        hrec, data = CO.load_stop(rid, summary=sm)
        row = dict(rid=rid, res=res, hash_ok=hrec["ok"], sha_end=hrec["sha_end"])
        if data is not None:
            if res not in setups:
                setups[res] = RUN75.setup_res(res)
            L, line, pg, F = setups[res]
            d = F.delta_X(data["X"])
            ds = float(data["result"]["Delta_end"])
            o8n = RUN75.o8(pg, data["X"], line)
            o8s = data["result"]["readouts"]["o8"]
            do8 = max(abs(o8n["f_top"] - o8s["f_top"]), abs(o8n["m_bar"] - o8s["m_bar"]),
                      float(np.max(np.abs(np.asarray(o8n["w_p"]) - np.asarray(o8s["w_p"])))),
                      float(np.max(np.abs(np.asarray(o8n["w_a"]) - np.asarray(o8s["w_a"])))))
            row.update(delta=d, delta_stored=ds, rel=abs(d - ds) / abs(ds), o8_diff=do8,
                       met=bool(abs(d - ds) <= 1e-15 * abs(ds) and do8 <= 1e-12))
        else:
            row["met"] = False
        rows.append(row)
    w = _work(kdir, "c17")
    rid = "R1_A24_dir+"
    f = CO.stop_files(rid)
    dst = w / "items" / rid
    dst.mkdir(parents=True)
    z = load_npz(f["end"])
    X = np.array(z["X"], copy=True)
    X[400, 3, 6] += 1e-12
    np.savez(dst / "end.npz", X=X, X0=z["X0"])
    shutil.copy2(f["state"], dst / f["state"].name)
    shutil.copy2(f["result"], dst / "result.json")
    hf, df = CO.load_stop(rid, root=w, summary=sm)
    shutil.rmtree(w, ignore_errors=True)
    return _ctl("C-17", all(r_["met"] for r_ in rows) and all(r_["hash_ok"] for r_ in rows), rows=rows,
                failing_input="a copy of a stop with one sample changed by 1e-12", failing_input_fails=bool(df is None))


def planted_field(pg, line, seed, shares_out=0.3):
    """a field with planted ring shares (a share shares_out on the rings at rho >= 0.9 R_w) and a planted profile of
    the director-like and time-like eigenvalues (e3 = A(rho)(1 + cos(phi)/2), e0 = -A(rho)/2 with A known)"""
    rng = np.random.default_rng(seed)
    D = np.zeros((pg.Nr, pg.N, 10))
    D[1:-1] = rng.standard_normal((pg.Nr - 2, pg.N, 10)) * 1e-6
    D[1:-1, :, :6] -= np.einsum("kje,j->ke", D[1:-1, :, :6], pg.nyq)[:, None, :] * pg.nyq[None, :, None]
    per = np.einsum("kje->k", pg.Gs * D * D)
    out = pg.r >= 0.9 * pg.r[-1]
    want = np.zeros(pg.Nr)
    m_in = (~out) & (per > 0)
    m_out = out & (per > 0)
    want[m_in] = (1.0 - shares_out) / np.sum(m_in)
    want[m_out] = shares_out / np.sum(m_out)
    scale = np.sqrt(np.where(per > 0, want / np.where(per > 0, per, 1.0), 0.0))
    D = D * scale[:, None, None]
    A = 1e-7 * np.exp(-pg.r)
    A[-1] = 0.0
    P = np.zeros_like(D)
    P[:, :, 4] = A[:, None] * (1.0 + 0.5 * np.cos(pg.phi))[None, :]
    P[:, :, 3] = -0.5 * A[:, None]
    return D, P, want, A


def control_C18(kdir, seed=7701):
    """C-18: (G2) and O13 on fields with planted shares in the outer tenth and planted ring profiles (seed 7701),
    within 1e-10. Failing input: the outer band's edge at 0.8 R_w"""
    r = HX.grid_r("A")
    X10 = HX.closed_X10(r, 0.03)
    line = KK.line_samples(X10, 24)
    pg = KK.PG(r, 24, CFG, line)
    D, P, want, A = planted_field(pg, line, seed)
    om = CO.omega_out(pg, D)
    om_due = float(np.sum(want[pg.r >= 0.9 * pg.r[-1]]))
    pk = CO.o13(pg, line + D, line)["p"]
    e1 = abs(om - om_due)
    e2 = float(np.max(np.abs(pk - want)))
    o = CO.o13(pg, line + P, line)
    e3 = float(np.max(np.abs(o["mean3"] - A)))
    e4 = float(np.max(np.abs(o["max3"] - 1.5 * A)))
    e5 = float(np.max(np.abs(o["mean4"] + 0.5 * A)))
    fail = abs(CO.omega_out(pg, D, edge=0.8) - om_due)
    return _ctl("C-18", max(e1, e2, e3, e4, e5) <= 1e-10, omega_out=om, omega_out_due=om_due,
                errors=dict(share=e1, rings=e2, mean3=e3, max3=e4, mean4=e5), failing_input="the edge at 0.8 R_w",
                failing_input_fails=bool(fail > 1e-10), failing_error=fail)


def control_C19(kdir):
    """C-19: (G4) on planted trails: a rise above both terms reads a rise; a difference within twice the planted seed
    spread does not; one within 1e-2 Phi_8 does not. Failing input: (G4) without its seed term"""
    cases = dict(rise=(0.62, 0.50, 0.49), within_spread=(0.53, 0.50, 0.48), within_scale=(0.504, 0.50, 0.5005))
    got = {k_: CO.rise_g4(*v_)["rise"] for k_, v_ in cases.items()}
    known = bool(got["rise"] and not got["within_spread"] and not got["within_scale"])

    def no_seed(p12, p8, p8s):
        return bool(p12 - p8 > 1e-2 * p8)
    fails = bool(no_seed(*cases["within_spread"]))
    return _ctl("C-19", known, cases=cases, read=got, failing_input="(G4) without its seed term",
                failing_input_fails=fails)


def stops_as_rungs(vec):
    """M5.75's eight record stops read as the start of the continuation: the clauses of (G3) at the stops"""
    rungs = {}
    for res in RES4:
        rid = f"R1_{res}_{vec}+"
        hrec, data = CO.load_stop(rid)
        r_ = data["result"]
        L, line, pg, F = RUN75.setup_res(res)
        om = CO.omega_out(pg, data["X"] - line)
        o8 = r_["readouts"]["o8"]
        rungs[res] = dict(word=r_["word"], held=r_["checks_held_every"], f_top=o8["f_top"], w32=o8["w_a"][1],
                          w0=o8["w_p"][0], omega_out=om, omega_out_300=om, Phi=r_["Phi"], Phi_c=0.0,
                          Phi_300=r_["Phi"], m_bar=o8["m_bar"], Delta=r_["Delta_end"],
                          flags=r_["readouts"]["flags"], stationarity_missed=False)
    return rungs


def control_C20(kdir, with_stops=True):
    """C-20: the rule (G3) on planted sets, one meeting each outcome and one missing each clause; M5.75's eight
    record stops as an input: NOT DECIDED, with 'no endpoint' and 'no further fall' named. Failing input: FALLS FURTHER,
    NO ENDPOINT without its clause on Phi_c reads the stored stops as that outcome"""
    planted = synthetic_g3_cases()
    rows = {}
    ok = True
    for name, (rungs, wall, want) in planted.items():
        oc, why = rule_g3(rungs, 1.0, wall=wall)
        rows[name] = dict(outcome=oc, want=want, ok=bool(oc == want))
        ok = ok and oc == want
    stops = {}
    fails = True
    if with_stops:
        for vec in VECS:
            rg = stops_as_rungs(vec)
            oc, why = rule_g3(rg, 6.200578e-5, wall=None)
            txt = json.dumps(why)
            named = bool("an endpoint on every rung" in txt and "no further fall" in txt)
            ocf, _ = rule_g3(rg, 6.200578e-5, wall=None, no_phi_c=True)
            stops[vec] = dict(outcome=oc, named=named, without_clause=ocf)
            ok = ok and oc == "NOT DECIDED" and named
            fails = fails and ocf == "FALLS FURTHER, NO ENDPOINT"
    return _ctl("C-20", ok, planted=rows, stops=stops, failing_input="FALLS FURTHER, NO ENDPOINT without its clause on "
                "Phi_c", failing_input_fails=bool(fails))


def toy_q23(K, delta=0.05, H=2.0, kappa=0.3, r=None):
    """the toy of section 6 with A2 at other parameters (delta 0.05, H 2, a quartic weight 0.3, A2 at the key's ratio
    of stiffnesses), on grid A's geometry, solved with the term at K"""
    cfg = dict(HX.RD.cfg70("E", delta, 0.051 * np.sqrt(kappa * H), "A2", 10))
    cfg.update(H=float(H), kappa=float(kappa))
    r = HX.grid_r("A") if r is None else r
    s0 = PL.solve_line(r, HX.closed_X10(r, delta), cfg, 0.0)
    s1 = PL.solve_line(r, s0["X10"], cfg, K)
    return cfg, r, s1


def k_from_density(cfg, K):
    """the radial stiffness on the half-gap read from the read's own A2 density (eig_dens) at the far split with a
    unit radial derivative of u, plus the term's K: an evaluation that shares no code with stiffness_k"""
    d = float(cfg["delta"])
    Mt = np.diag([float(cfg["t0"]), d, 0.0, 1.0])[None]
    A = KK.EMAT[1][None]
    f = KK.REG.eig_dens(Mt, [A, 0.0 * A], float(cfg["eps"] or 0.0), "A2", need_grad=False)
    return float(K + float(cfg["K"]) * float(np.asarray(f).ravel()[0]))


def wall_terms(cfg, r, X10, K, N=6, k_reader=None):
    """the wall term of (G5) two ways: the reader's (sigma_W - sigma from the polar energies on 3N angles, its k from
    stiffness_k) and a reference that shares neither its energies nor its stiffness (IE-G's one-dimensional terms,
    the stiffness read from the A2 density); k_reader: C-21's failing input (the reader's k with A2 dropped)"""
    line = KK.line_samples(X10, N)
    F = EN.F1(KK.PG(r, N, cfg, line), X10)
    s2 = CO.sigma_state(F, line, K)
    k = PL.stiffness_k(cfg, K) if k_reader is None else k_reader
    u = X10[:, 1]
    slope = (u[-1] - u[-2]) / (r[-1] - r[-2])
    wr = PL.sigma_of(s2["E_pin"], s2["E_4"], K, float(cfg["delta"]), R_w=r[-1], k=k, u_slope_w=slope)
    hsE = HX.local_hessians(X10, r, cfg, sel=HX.SEL_NONE, order=1)
    E, parts = HX.energy_G(r, hsE["e"])
    kref = k_from_density(cfg, K)
    return float(wr["sigma_W"] - wr["sigma"]), float(np.pi * r[-1] ** 2 * kref * slope ** 2 / (parts[2] + parts[0]))


def control_C21(kdir):
    """C-21: (G5) at K = 0 on the stored line: |sigma|, |sigma_W| <= 1e-6 on A and B; on the stored record stops
    |sigma| >= 0.1; the wall term with the whole stiffness k on the toy with A2 (other parameters, grid A's geometry,
    K3) against its own value within 1e-12. Failing input: A2 counted with the pin (the line reads sigma = 0.48)"""
    out = dict(lines={}, stops={})
    ok = True
    for g in ("A", "B"):
        L = KK.load_line(g)
        lc = line_checks(L["r"], L["X10"], 24, 0.0)
        out["lines"][g] = dict(sigma=lc["sigma"], sigma_W=lc["sigma_W"])
        ok = ok and abs(lc["sigma"]) <= 1e-6 and abs(lc["sigma_W"]) <= 1e-6
    for vec in VECS:
        for res in RES4:
            rid = f"R1_{res}_{vec}+"
            hrec, data = CO.load_stop(rid)
            L, line, pg, F = RUN75.setup_res(res)
            s = CO.sigma_state(F, data["X"])
            out["stops"][rid] = s["sigma"]
            ok = ok and abs(s["sigma"]) >= 0.1
    K3 = 4.794654e-3
    cfg, r, sol = toy_q23(K3)
    wt_reader, wt_toy = wall_terms(cfg, r, sol["X10"], K3)
    wt_bad, _ = wall_terms(cfg, r, sol["X10"], K3, k_reader=K3)
    out["toy"] = dict(solve=sol["word"], wall_term_reader=wt_reader, wall_term_reference=float(wt_toy),
                      plan_value_printed=1.49e-6, rel=abs(wt_reader - wt_toy) / abs(wt_toy), failing_k_without_A2=wt_bad,
                      failing_rel=abs(wt_bad - wt_toy) / abs(wt_toy))
    ok = ok and sol["word"] == "SOLVED" and abs(wt_reader - wt_toy) <= 1e-12 * abs(wt_toy)
    L = KK.load_line("A")
    line = KK.line_samples(L["X10"], 24)
    F = EN.F1(KK.PG(L["r"], 24, CFG, line), L["X10"])
    s0 = CO.sigma_state(F, line, 0.0)
    EA2 = F.sampled(F.mult).energy(line, absolute=True, prm=EN.term_prm(F.pg.prm, "A2"))
    sig_bad = PL.sigma_of(s0["E_pin"] + EA2, s0["E_4"], 0.0, float(CFG["delta"]))["sigma"]
    fails = bool(abs(sig_bad) > 1e-6 and out["toy"]["failing_rel"] > 1e-12)
    return _ctl("C-21", ok, failing_input="A2 counted with the pin (the reader: sigma of the line); the reader's k "
                "without A2 (the wall term)", failing_sigma=float(sig_bad), failing_input_fails=fails, **out)


class _PgView:
    """a view of a polar grid for the term on n angles"""

    def __init__(self, pg):
        self.pg = pg
        self.r, self.Kc = pg.r, pg.Kc

    def dphi(self, X):
        return self.pg.dphi(X)

    def dphi_adj(self, G):
        return self.pg.dphi_adj(G)


def pure_winding(r, N, delta, k0):
    """the pair block at constant split delta turning by phi / 2 (in the co-rotating frame: s = u = delta / 2) from
    node k0 + 1 to the wall, the base at the nodes up to k0"""
    X10 = np.zeros((len(r), 10))
    X10[k0 + 1:, 0] = delta / 2.0
    X10[k0 + 1:, 1] = delta / 2.0
    return KK.line_samples(X10, N), X10


def control_C22(kdir, seed=7702, delta=0.03, r0=0.1):
    """C-22: (a) the pure winding: Q = (pi/2) delta^2 ln(R_w / r0') over the elements outside the transition, within
    1e-10 relative; (b) the gradient against central differences on toy fields carried by 24 angles (seed 7702) within
    1e-6 of the largest entry; (c) the constant Hessian against differences of the gradient within 1e-8; (d) on N and
    on 3N angles equal within 1e-14. Failing input: D_phi without (1/2)[J, .]: (a) reads 0"""
    r = HX.grid_r("A")
    k0 = int(np.searchsorted(r, r0)) - 1
    Y, X10 = pure_winding(r, 24, delta, k0)
    pgN = KK.PG(r, 24, CFG, Y)
    _, e_el = PL.q_samples(pgN, Y, elements=True)
    Qa = float(np.sum(e_el[k0 + 1:]))
    due = 0.5 * np.pi * delta ** 2 * np.log(r[-1] / r[k0 + 1])
    ea = abs(Qa - due) / due
    _, e_el0 = PL.q_samples(pgN, Y, elements=True, corot=False)
    Qf = float(np.sum(e_el0[k0 + 1:]))
    rt = np.concatenate([[0.0], np.geomspace(1e-2, 2.0, 20)])
    X10t = HX.closed_X10(rt, 0.03)
    line = KK.line_samples(X10t, 24)
    pg = KK.PG(rt, 24, CFG, line)
    F = EN.F1(pg, X10t)
    rng = np.random.default_rng(seed)
    x = pg.pack(line) + 3e-3 * rng.standard_normal(pg.n) * (np.arange(pg.n) >= 10)
    E, gN = PL.q_change_grad(F, pg.unpack(x), X10t)
    g = pg.adj(gN)
    idx = rng.choice(pg.n, 60, replace=False)
    h = 1e-6
    fd = np.array([(PL.q_change(F, pg.unpack(x + h * np.eye(1, pg.n, i)[0]), X10t) -
                    PL.q_change(F, pg.unpack(x - h * np.eye(1, pg.n, i)[0]), X10t)) / (2 * h) for i in idx])
    eb = float(np.max(np.abs(fd - g[idx])) / np.max(np.abs(g)))
    ab = PL.band_of_term(pg, 1.0)
    v = rng.standard_normal(pg.n)
    Hv = EN.band_matvec(ab, v)
    hh = 1e-5
    g1 = pg.adj(PL.q_change_grad(F, pg.unpack(x + hh * v), X10t)[1])
    g0 = pg.adj(PL.q_change_grad(F, pg.unpack(x - hh * v), X10t)[1])
    ec = float(np.max(np.abs((g1 - g0) / (2 * hh) - Hv)) / np.max(np.abs(Hv)))
    X = pg.unpack(x)
    q1n, q3n = PL.q_change(F, X, X10t, mult=1), PL.q_change(F, X, X10t, mult=3)
    ed = abs(q1n - q3n) / abs(q3n)
    return _ctl("C-22", ea <= 1e-10 and eb <= 1e-6 and ec <= 1e-8 and ed <= 1e-14,
                a=dict(Q=Qa, due=due, rel=ea, transition_node=k0), b=eb, c=ec, d=ed,
                failing_input="D_phi without (1/2)[J, .]", failing_Q=Qf, failing_input_fails=bool(abs(Qf) <= 1e-12 * due))


def control_C23(kdir, K_b=1e-2):
    """C-23: (a) at K = 0 from the stored line: the end test at once, the profile within 1e-12; (b) on grid A at the
    wall 8 at K = 1e-2: the solve's end meets (G5) with |sigma| <= 5e-4 and (G9) with |S_fit / S_tail - 1| <= 4e-5.
    Failing input: the term's gradient scaled by 0.9 in the solve: (b) misses (G5); its reading of (G9) printed
    (amendment 2; "Already Read" names the first try)"""
    L = KK.load_line("A")
    r, X10 = L["r"], L["X10"]
    sa = PL.solve_line(r, X10, CFG, 0.0)
    ea = float(np.max(np.abs(sa["X10"] - X10)))
    at_once = bool(sa["word"] == "SOLVED" and sa["rec"].get("damped_steps") == 0 and
                   sa["rec"].get("exact_steps") == 0)
    sb = PL.solve_line(r, X10, CFG, K_b)
    lb = line_checks(r, sb["X10"], 24, K_b)
    okb = bool(sb["word"] == "SOLVED" and abs(lb["sigma"]) <= 5e-4 and abs(lb["S_fit_over_S_tail"] - 1.0) <= 4e-5)
    sf = PL.solve_line(r, X10, CFG, K_b, grad_scale=0.9)
    lf = line_checks(r, sf["X10"], 24, K_b) if sf["word"] == "SOLVED" else None
    fails = bool(lf is None or abs(lf["sigma"]) > 5e-4)
    g9 = None if lf is None else bool(abs(lf["S_fit_over_S_tail"] - 1.0) > 4e-5)
    return _ctl("C-23", at_once and ea <= 1e-12 and okb, a=dict(word=sa["word"], rec=sa["rec"], profile=ea),
                b=dict(word=sb["word"], sigma=lb["sigma"], slope=lb["S_fit_over_S_tail"] - 1.0, rec=sb["rec"]),
                failing_input="the term's gradient scaled by 0.9",
                failing=(None if lf is None else dict(sigma=lf["sigma"], slope=lf["S_fit_over_S_tail"] - 1.0,
                                                      misses_G9_printed=g9)),
                already_read_amendment_2="the first try of C-23 at its own input: (a) the end test at once, the "
                "profile unchanged; (b) sigma -1.80e-5, S_fit / S_tail - 1 = 4.2e-6; the failing input, sigma "
                "-2.11e-2 and 2.74e-6",
                failing_input_fails=fails)


def tanh_profile(r, r0, delta=0.03):
    return 0.5 * delta * np.tanh(np.asarray(r) / r0)


def control_C24(kdir, r0=0.05, delta=0.03):
    """C-24: on grid A, u = (delta/2) tanh(rho / r0): r_c equal to the root found by bisection on the piecewise-linear
    interpolant within 1e-14 relative and to r0 artanh(1/2) within 1e-4 relative; an r0 that leaves 2 nodes inside
    fails (G8), one that leaves 3 passes. Failing input: the axis node counted (the profile with 2 nodes passes)"""
    r = HX.grid_r("A")
    u = tanh_profile(r, r0, delta)
    c = PL.core_radius(r, u)
    cb = PL.core_radius_bisect(r, u)
    e1 = abs(c["rc"] - cb) / cb
    e2 = abs(c["rc"] - r0 * np.arctanh(0.5)) / (r0 * np.arctanh(0.5))
    a = np.arctanh(0.5)
    r0_2 = 0.5 * (r[2] + r[3]) / a
    r0_3 = 0.5 * (r[3] + r[4]) / a
    c2 = PL.core_radius(r, tanh_profile(r, r0_2, delta))
    c3 = PL.core_radius(r, tanh_profile(r, r0_3, delta))
    g2, g3 = PL.grid_condition(c2), PL.grid_condition(c3)
    axis_counted = int(np.sum(r < c2["rc"]))
    return _ctl("C-24", e1 <= 1e-14 and e2 <= 1e-4 and (not g2) and g3, rc=c["rc"], bisect=cb, rel_bisect=e1,
                rel_closed=e2, two=dict(nodes=c2["nodes_inside"], passes=g2), three=dict(nodes=c3["nodes_inside"],
                                                                                         passes=g3),
                failing_input="the axis node counted", failing_nodes=axis_counted,
                failing_input_fails=bool(axis_counted >= 3))


def control_C25(kdir, r0=0.1, K=1.0, delta=0.03):
    """C-25: on the constructed winding of C-24 with r0 = 0.1 and K = 1 (the term alone): the fit against the field's
    own analytic enclosed slope within 1e-6 on the window 2 to 6; S_tail's code against an independent integration of
    the slope form within 1e-8; B of (G10) against its closed form within 1e-8 relative. Failing input: the window from
    0.01 to 6 (off by more than 1e-2)"""
    from scipy.integrate import quad
    r = HX.grid_r("A")
    X10 = np.zeros((len(r), 10))
    X10[:, 0] = 0.5 * delta
    X10[:, 1] = tanh_profile(r, r0, delta)
    Etot, e_el = PL.q1(r, X10, elements=True)
    Sfit, npts = PL.slope_fit(r, K * e_el)

    def dens(rho):
        u = 0.5 * delta * np.tanh(rho / r0)
        up = 0.5 * delta / r0 / np.cosh(rho / r0) ** 2
        return 2.0 * np.pi * rho * (up ** 2 + u ** 2 / rho ** 2)
    R = r[1:]
    m = (R >= 2.0) & (R <= 6.0)
    Ean = np.array([quad(dens, 0.0, Rk, limit=400, epsabs=0, epsrel=1e-13)[0] for Rk in R[m]])
    Sann = float(np.polyfit(np.log(R[m]), K * Ean, 1)[0])
    e1 = abs(Sfit - Sann) / abs(Sann)
    H, k = 1.0, 0.3
    St = PL.s_tail(r, 1e-2, delta, H, k)
    S = PL.s_closed(1e-2, delta)

    def brk(lnR):
        RR = np.exp(lnR)
        return S * (1.0 - 1e-2 / (2 * H * RR ** 2) + 1e-2 * (1e-2 + 4 * k) / (4 * H ** 2 * RR ** 4))
    Ep = np.array([quad(brk, np.log(2.0), np.log(Rk), epsabs=0, epsrel=2e-14)[0] for Rk in R[m]])
    St2 = float(np.polyfit(np.log(R[m]), Ep, 1)[0])
    e2 = abs(St - St2) / abs(St2)
    rc = r0 * np.arctanh(0.5)
    B = PL.core_energy(K * Etot, K, delta, r[-1], rc)
    import math
    B2 = K * Etot - 0.5 * math.pi * K * delta ** 2 * (math.log(r[-1]) - math.log(rc))
    e3 = abs(B - B2) / abs(B2)
    Sbad, _ = PL.slope_fit(r, K * e_el, lo=0.01, hi=6.0)
    return _ctl("C-25", e1 <= 1e-6 and e2 <= 1e-8 and e3 <= 1e-8, S_fit=Sfit, S_analytic=Sann, rel_fit=e1,
                S_tail=St, S_tail_integrated=St2, rel_tail=e2, B=B, B_closed=B2, rel_B=e3, fit_nodes=npts,
                failing_input="the window from 0.01 to 6", failing_rel=abs(Sbad - Sann) / abs(Sann),
                failing_input_fails=bool(abs(Sbad - Sann) / abs(Sann) > 1e-2))


def control_C26(kdir, grids=("A", "B", "C"), nus=(1.5, 3.5, 11.5)):
    """C-26: (a) the reduction of (G11) on the pin alone: alpha = gamma = 0 as an identity; (b) the closure of the
    family on H0-1's stored line reproduces the stored lowest values at 3/2, 7/2 and 23/2 on A, B and C within 1e-6
    relative; on the closed form printed. Failing input: the co-rotation dropped from D_phi: (b) misses"""
    cfg = HX.key_cfg("EC-d0.03")
    cfg0 = dict(cfg)
    cfg0["kappa"] = 0.0
    rng = np.random.default_rng(2626)
    za = 0.0
    for _ in range(20):
        s, u = rng.uniform(0.0, 0.02, 2)
        A, Gm, B = P3.coefficient_mats(s, u, rng.normal(), rng.normal(), rng.uniform(1e-3, 5.0), 1.5, cfg0)
        za = max(za, float(np.max(np.abs(A))), float(np.max(np.abs(Gm))))
    rows = {}
    okb = True
    fails = True
    for g in grids:
        Lg = P3.zero_line(g)
        if Lg is None:
            okb = False
            continue
        vals = P3.closure_values(Lg["r"], Lg["X10"], cfg, nus)
        bad = P3.closure_values(Lg["r"], Lg["X10"], cfg, nus, drop_corot=True)
        for nu in nus:
            st, _ = P3.stored_lowest("EC-d0.03", g, nu)
            v = vals[str(nu)]
            rel = abs(v - st) / abs(st) if (v is not None and st is not None) else None
            relb = abs(bad[str(nu)] - st) / abs(st) if (bad[str(nu)] is not None and st is not None) else None
            rows[f"{g}|{nu}"] = dict(value=v, stored=st, rel=rel, failing=bad[str(nu)], failing_rel=relb)
            okb = okb and rel is not None and rel <= 1e-6
            fails = fails and (relb is None or relb > 1e-6)
    rA = HX.grid_r("A")
    cl = P3.closure_values(rA, HX.closed_X10(rA, 0.03), cfg, (1.5,))
    return _ctl("C-26", za == 0.0 and okb, a=dict(largest_alpha_gamma=za), b=rows, closed_form_print=cl,
                failing_input="the co-rotation dropped from D_phi", failing_input_fails=bool(fails))


def control_C27(kdir, seed=2727):
    """C-27: (a) on the stored lines, where only the pair block changes, Q_mb = Q within 1e-14 relative; (b) on a field
    with content in the pair-to-spectator entries only, Q_mb of the change reads 0 to round-off and Q does not.
    Failing input: Pi replaced by the identity: (b) nonzero"""
    ea = 0.0
    for g in ("A", "B"):
        L = KK.load_line(g)
        q, qm = PL.q1(L["r"], L["X10"], PL.GM), PL.q1(L["r"], L["X10"], PL.GM_PI)
        ea = max(ea, abs(q - qm) / abs(q))
    for g in ("A",):
        Lz = P3.zero_line(g)
        q, qm = PL.q1(Lz["r"], Lz["X10"], PL.GM), PL.q1(Lz["r"], Lz["X10"], PL.GM_PI)
        ea = max(ea, abs(q - qm) / abs(q))
    rt = np.concatenate([[0.0], np.geomspace(1e-2, 2.0, 20)])
    pg = KK.PG(rt, 24, CFG, KK.line_samples(np.zeros((len(rt), 10)), 24))
    rng = np.random.default_rng(seed)
    Y = np.zeros((len(rt), 24, 10))
    Y[1:-1, :, 6:] = rng.standard_normal((len(rt) - 2, 24, 4))
    qmb = PL.q_samples(_PgView(pg), Y, gm=PL.GM_PI)
    qf = PL.q_samples(_PgView(pg), Y, gm=PL.GM)
    qid = PL.q_samples(_PgView(pg), Y, gm=PL.gram(np.eye(4)))
    return _ctl("C-27", ea <= 1e-14 and abs(qmb) <= 1e-14 * abs(qf) and abs(qf) > 0, a=ea, b=dict(Q_mb=qmb, Q=qf),
                failing_input="Pi replaced by the identity", failing_Q=qid,
                failing_input_fails=bool(abs(qid) > 1e-14 * abs(qf)))


def control_C28(kdir, seed=2828):
    """C-28: (a) on diagonal gradients: T on the unit entry (i, j) equal to 2 eta_i eta_j (eta_j a_j - eta_i a_i)^2
    within 1e-12 relative; (b) against the registry's k_apply on random backgrounds within 1e-12; (c) T[eta] = 0
    within 1e-14; (d) (G14) on random pair-block gradients and pure velocities of each kind, the cross term zero
    within 1e-14. Failing input: the Frobenius contraction in place of <., .>_eta: (a) reads every entry nonnegative"""
    rng = np.random.default_rng(seed)
    eta = np.diag(P3.ETA)
    a = rng.normal(size=4)
    A = np.diag(a)
    ea = 0.0
    neg_known = False
    all_nonneg_fail = True
    for i in range(4):
        for j in range(i + 1, 4):
            V = np.zeros((4, 4))
            V[i, j] = V[j, i] = 1.0
            T = float(P3.point_T(V, (A,)))
            due = 2.0 * eta[i] * eta[j] * (eta[j] * a[j] - eta[i] * a[i]) ** 2
            ea = max(ea, abs(T - due) / max(abs(due), 1e-300))
            neg_known = neg_known or due < 0
            all_nonneg_fail = all_nonneg_fail and float(P3.point_T(V, (A,), frob=True)) >= 0.0
    eb = 0.0
    for _ in range(20):
        G = [rng.normal(size=(4, 4)) for _ in range(2)]
        G = [0.5 * (g_ + g_.T) for g_ in G]
        V = rng.normal(size=(4, 4))
        V = 0.5 * (V + V.T)
        T = float(P3.point_T(V, G))
        Tk = 0.5 * float(np.sum(V * P3.k_apply(V, G)))
        eb = max(eb, abs(T - Tk) / max(abs(Tk), 1e-300))
    G = [rng.normal(size=(4, 4)) for _ in range(2)]
    G = [0.5 * (g_ + g_.T) for g_ in G]
    ec = abs(float(P3.point_T(P3.ETA, G))) / max(float(np.sum(G[0] ** 2)), 1e-300)
    ed = 0.0
    signs = []
    for _ in range(20):
        G = []
        for _k in range(2):
            g_ = np.zeros((4, 4))
            b_ = rng.normal(size=(2, 2))
            g_[1:3, 1:3] = 0.5 * (b_ + b_.T)
            G.append(g_)
        Vt = np.zeros((4, 4))
        Vd = np.zeros((4, 4))
        vt, vd = rng.normal(size=2), rng.normal(size=2)
        Vt[0, 1:3] = Vt[1:3, 0] = vt
        Vd[3, 1:3] = Vd[1:3, 3] = vd
        Tt, Td, Ts = float(P3.point_T(Vt, G)), float(P3.point_T(Vd, G)), float(P3.point_T(Vt + Vd, G))
        ed = max(ed, abs(Ts - Tt - Td) / max(abs(Tt) + abs(Td), 1e-300))
        signs.append((Tt < 0, Td > 0))
    return _ctl("C-28", ea <= 1e-12 and eb <= 1e-12 and ec <= 1e-14 and ed <= 1e-14 and neg_known and
                all(s_[0] and s_[1] for s_ in signs), a=ea, b=eb, c=ec, d=ed,
                failing_input="the Frobenius contraction in place of <., .>_eta",
                failing_input_fails=bool(all_nonneg_fail))


def c29_failing(work):
    """C-29's failing input: a copied toy folder of the four stored folders (one file each), one byte changed: the
    listings differ"""
    work = Path(work)
    roots = []
    for i, sub in enumerate(("checkpoints/m5_70", "checkpoints/m5_73/run", "checkpoints/m5_74/run",
                             "checkpoints/m5_75/run")):
        (work / sub).mkdir(parents=True, exist_ok=True)
        (work / sub / f"f{i}.json").write_text('{"x": %d}\n' % i)
        roots.append((work / sub, sub))
    t1 = listing29(work, roots=roots, scripts=False)
    with open(work / "checkpoints" / "m5_75" / "run" / "f3.json", "ab") as fh:
        fh.write(b" ")
    t2 = listing29(work, roots=roots, scripts=False)
    return t1, t2


def control_C29_first(kdir):
    """C-29's record in the serial part: the first listing (taken by the driver before any import) present, its
    failing input, the caches under the run folder; the comparison with the second listing is read by the final
    process"""
    kdir = Path(kdir)
    first = read_json_safe(kdir / "c29_first_listing.json")
    w = _work(kdir, "c29")
    t1, t2 = c29_failing(w)
    shutil.rmtree(w, ignore_errors=True)
    cache = KK.cache_state(kdir)
    return _ctl("C-29", first is not None and first.get("before_imports") and cache["ok"], first_files=(first or {})
                .get("n"), first_digest=(first or {}).get("digest"), cache=cache,
                failing_input="one byte changed in a copied toy folder", failing_input_fails=bool(t1 != t2))


def c29_second(kdir, tag):
    """C-29's second listing (taken anew at every exit of the driver), against the first"""
    kdir = Path(kdir)
    first = read_json(kdir / "c29_first_listing.json")["files"]
    lst = listing29(RDIR)
    diff = sorted(set(first) ^ set(lst)) + sorted(k_ for k_ in set(first) & set(lst) if first[k_] != lst[k_])
    d = kdir / "items" / "c29_second"
    d.mkdir(parents=True, exist_ok=True)
    k = 1 + len(list(d.glob("listing_*.json")))
    rec = dict(seq=k, tag=tag, epoch=time.time(), files=len(lst), digest=listing_digest(lst), identical=not diff,
               differences=diff[:200], n_differences=len(diff), path=str(d / f"listing_{k}.json"))
    write_json(d / f"listing_{k}.json", rec)
    return rec


def control_C30(kdir, steps=30):
    """C-30: on A24, R1_A24_dir+_n0 and R1_A24_dir-_n0 continued 30 steps: every iterate of the - sign the image by
    the director flip of the + sign's, equal to the bit. Failing input: M5.75's term breaking the flip (1e-12 of the
    energy at one node): the iterates part"""
    setup = RUN75.setup_res("A24")
    w = _work(kdir, "c30")
    logs, ends, logs_f = {}, {}, {}
    for sg, rid in ((1, "R1_A24_dir+_n0"), (-1, "R1_A24_dir-_n0")):
        hrec, data = CO.load_stop(rid)
        if data is None:
            return _ctl("C-30", False, reason=hrec.get("reason"), failing_input_fails=False)
        spec, st, prob = CO.record_problem(rid, setup=setup)
        res = CO.continue_from(prob, data["x"], data["st"]["r"], data["st"]["E_run_start"], w / f"{sg}.npz", steps)
        logs[sg] = prob.hashes
        ends[sg] = prob.F.delta(res["x"])
        pg, F, line = st["pg"], st["F"], st["line"]
        a, V = st["a"], st["V"]
        xp = pg.pack(line + a * V)
        ring = int(np.argmax(np.max(np.abs(V[1:-1, :, 6]), axis=1))) + 1
        i = 10 + (ring - 1) * pg.nb + pg.off[6] + int(np.argmax(np.abs(V[ring, :, 6])))
        c = 1e-12 * abs(F.E_line) / abs(xp[i])

        def extra(x, i=i, c=c):
            g = np.zeros_like(x)
            g[i] = c
            return c * x[i], g
        spec2, st2, prob2 = CO.record_problem(rid, setup=setup, extra=extra)
        CO.continue_from(prob2, data["x"], data["st"]["r"], data["st"]["E_run_start"], w / f"f{sg}.npz", 2)
        logs_f[sg] = prob2.hashes
    shutil.rmtree(w, ignore_errors=True)
    hp = [(k_, hf) for k_, _, hf in logs[1]]
    hm = [(k_, h_) for k_, h_, _ in logs[-1]]
    same = bool(hp == hm and ends[1] == ends[-1])
    fp = [(k_, hf) for k_, _, hf in logs_f[1]]
    fm = [(k_, h_) for k_, h_, _ in logs_f[-1]]
    return _ctl("C-30", same, iterates=len(hp), energies_equal=bool(ends[1] == ends[-1]),
                first_difference=next((i for i, (a_, b_) in enumerate(zip(hp, hm)) if a_ != b_), None),
                failing_input="M5.75's term breaking the flip, 1e-12 of the energy at one node",
                failing_input_fails=bool(fp != fm))


def repro_C8(kdir):
    """C-8 reproduced: M5.74's constructed blocks at 24, 36, 48 angles and L5 on the four resolutions, read on
    M5.75's carries rerun under the new identity (a reproduction of M5.75's reading)"""
    rec = dict(RUN75.control_C8())
    l5 = {}
    for res in RES4:
        f = Path(kdir) / "items" / f"carry75_{res}.json"
        if not f.exists():
            write_json(f, RUN75.carry(res, Path(kdir) / "carry75"))
        car = read_json(f)
        l5[res] = bool(((car.get("checks") or {}).get("L5") or {}).get("met"))
    rec["L5"] = l5
    rec["met"] = bool(rec["met"] and all(l5.values()))
    return rec


REPRO_FNS = {"C-1": lambda k_: RUN75.control_C1(), "C-2": lambda k_: RUN75.control_C2(),
             "C-3": lambda k_: RUN74.control_C3(), "C-4": lambda k_: RUN75.control_C4(),
             "C-5": lambda k_: RUN75.control_C5(), "C-8": repro_C8, "C-9": lambda k_: RUN75.control_C9(),
             "C-11": lambda k_: RUN75.control_C11(k_), "C-12": lambda k_: RUN75.control_C12(),
             "C-13": lambda k_: RUN75.control_C13(), "C-14": lambda k_: RUN75.control_C14()}
CONTROL_FNS = {"C-15": control_C15, "C-16": control_C16, "C-17": control_C17, "C-18": control_C18,
               "C-19": control_C19, "C-20": control_C20, "C-21": control_C21, "C-22": control_C22,
               "C-23": control_C23, "C-24": control_C24, "C-25": control_C25, "C-26": control_C26,
               "C-27": control_C27, "C-28": control_C28, "C-30": control_C30}


def coefficients_of(kdir):
    """(G7) on the stored line on grid A at the wall 8 (grid B printed): a = E_4, b = E_pin (IE-G's terms), Q[X_line];
    the three values, labeled three-dimensional; the plan's numbers beside"""
    out = {}
    for g in ("A", "B"):
        L = KK.load_line(g)
        if not L["ok"]:
            raise RuntimeError("the stored profile's hash differs from its end file")
        hsE = HX.local_hessians(L["X10"], L["r"], CFG, sel=HX.SEL_NONE, order=1)
        E, parts = HX.energy_G(L["r"], hsE["e"])
        out[g] = PL.coefficients(float(parts[0]), float(parts[2]), PL.q1(L["r"], L["X10"]), LADDER)
        out[g].update(E_line=E, E_A2=float(parts[1]), label="three-dimensional values (G7)")
    out["plan"] = dict(a=1.6050010e-5, b=1.6050010e-5, Q=5.7980063e-3, c_star=2.7799433e-5, K_star=4.794654e-3,
                       K=[4.794654e-4, 1.438396e-3, 4.794654e-3])
    return out


# ============================================================================= (G3) and the words (sections 7, 10)
def _n(v):
    return v if isinstance(v, (int, float)) and v == v and not isinstance(v, bool) else None


def is_endpoint(ru):
    return bool(ru is not None and ru.get("word") == "ENDPOINT" and not ru.get("stationarity_missed"))


def rule_g3(rungs, E_line, wall=None, part=1, need=RES4, angle=ANG3, no_phi_c=False):
    """(G3) per record kick: rungs[res] = dict(word, held, f_top, w32, w0, omega_out, omega_out_300, Phi, Phi_c,
    Phi_300, m_bar, Delta, flags, stationarity_missed); wall = dict(rise=bool, ...) for MOVES TO THE WALL (b). part 2:
    MOVES TO THE WALL not read, FALLS, NO ENDPOINT with Phi > 1e-2 |Delta_K| + 1e-11 |E_line,K|. A reading that is
    missing makes its clause not met, named. no_phi_c: C-20's failing input. E_line may be a number or a value per
    rung (part 2: E_line,K on each rung). Returns (outcome, the clauses)"""
    def Er(r_):
        v_ = E_line.get(r_) if isinstance(E_line, dict) else E_line
        return abs(v_) if _n(v_) is not None else float("inf")
    why = {}
    miss = []
    if not all(is_endpoint(rungs.get(r_)) for r_ in need):
        miss.append("an endpoint on every rung")
    else:
        fl = sorted({f_ for r_ in need for f_ in (rungs[r_].get("flags") or [])
                     if f_ in ("AT THE ANGULAR LIMIT", "AT THE INNER CUT")})
        if fl:
            miss.append("no flag at the grid's limits: " + ", ".join(fl))
        for r_ in need:
            ru = rungs[r_]
            if _n(ru.get("f_top")) is None or not ru["f_top"] <= 1e-3:
                miss.append(f"{r_}: f_top <= 1e-3")
            if _n(ru.get("omega_out")) is None or not ru["omega_out"] <= 1e-3:
                miss.append(f"{r_}: omega_out <= 1e-3")
        P48 = _n(rungs["A48"].get("Phi")) if "A48" in need else None
        for r_ in ("A24", "A36"):
            P = _n(rungs[r_].get("Phi")) if r_ in need else None
            if P48 is None or P is None or not abs(P - P48) <= 1e-2 * P48:
                miss.append(f"the fall converged: {r_} against A48")
        if "B24" in need:
            PB, PA = _n(rungs["B24"].get("Phi")), _n(rungs["A24"].get("Phi"))
            if PB is None or PA is None or not abs(PB - PA) <= 1e-2 * PA:
                miss.append("the fall converged: B24 against A24")
    content = [r_ for r_ in need if _n((rungs.get(r_) or {}).get("w32")) is None or
               _n((rungs.get(r_) or {}).get("w0")) is None or not rungs[r_]["w32"] + rungs[r_]["w0"] >= 0.9]
    why["deformed_line"] = miss + ([f"{r_}: w_3/2 + w_0 >= 0.9" for r_ in content])
    if not miss and not content:
        return "DEFORMED LINE", why
    if not miss and content:
        return "A MINIMUM ON THE LADDER", why
    mv = []
    for r_ in angle:
        ru = rungs.get(r_)
        if ru is None or ru.get("word") in (None, "NOT RUN", "SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD", "CUT") \
                or _n(ru.get("Phi")) is None:
            mv.append(f"{r_}: no end or stop")
            continue
        if not ru.get("held"):
            mv.append(f"{r_}: (F4) or (F5) not held at every check")
        if _n(ru.get("f_top")) is None or not ru["f_top"] >= 0.1:
            mv.append(f"{r_}: f_top below 0.1 (or missing)")
        if _n(ru.get("Delta")) is None or not ru["Phi"] > 1e-2 * abs(ru["Delta"]) + 1e-11 * Er(r_):
            mv.append(f"{r_}: the fall not resolved above the sampling")
    if not mv:
        mb = [_n(rungs[r_].get("m_bar")) for r_ in angle]
        if mb[0] is None or mb[1] is None or not mb[0] > 0 or not mb[1] / mb[0] >= 1.25:
            mv.append("m_bar_36 / m_bar_24 below 1.25 (or missing)")
        if mb[1] is None or mb[2] is None or not mb[1] > 0 or not mb[2] / mb[1] >= 1.16:
            mv.append("m_bar_48 / m_bar_36 below 1.16 (or missing)")
    why["moves_to_the_grids_limit"] = mv
    if not mv:
        return "MOVES TO THE GRID'S LIMIT", why
    if part == 1:
        mw = []
        for r_ in need:
            ru = rungs.get(r_) or {}
            o, o3 = _n(ru.get("omega_out")), _n(ru.get("omega_out_300"))
            if o is None or o3 is None or not (o >= 1e-3 and o >= 10.0 * o3):
                mw.append(f"{r_}: omega_out >= 1e-3 and >= 10 times its value at step 300")
        if wall is None or not wall.get("rise"):
            mw.append("A24: the rise (G4) with the wall at 12")
        why["moves_to_the_wall"] = mw
        if not mw:
            return "MOVES TO THE WALL", why
    ff = []
    for r_ in angle:
        ru = rungs.get(r_)
        if ru is None or ru.get("word") in (None, "NOT RUN", "SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD", "CUT") \
                or _n(ru.get("Phi")) is None:
            ff.append(f"{r_}: no end or stop")
            continue
        if not ru.get("held"):
            ff.append(f"{r_}: (F4) or (F5) not held at every check")
        if part == 1:
            pc, p3 = _n(ru.get("Phi_c")), _n(ru.get("Phi_300"))
            if not no_phi_c and (pc is None or p3 is None or not pc > 1e-2 * p3 + 1e-11 * Er(r_)):
                ff.append(f"{r_}: no further fall (Phi_c > 1e-2 Phi(300) + 1e-11 |E_line|)")
        else:
            if _n(ru.get("Delta")) is None or not ru["Phi"] > 1e-2 * abs(ru["Delta"]) + 1e-11 * Er(r_):
                ff.append(f"{r_}: the fall not resolved (Phi > 1e-2 |Delta_K| + 1e-11 |E_line,K|)")
        if _n(ru.get("f_top")) is None or not ru["f_top"] < 0.1:
            ff.append(f"{r_}: f_top < 0.1")
        if _n(ru.get("omega_out")) is None or not ru["omega_out"] < 1e-3:
            ff.append(f"{r_}: omega_out < 1e-3")
    if all(is_endpoint(rungs.get(r_)) for r_ in need):
        ff.append("no endpoint on some rung")
    ends = [r_ for r_ in need if is_endpoint(rungs.get(r_))]
    if ends and len(ends) < len(need):
        # section 13: runs that end on some rungs and not on others read NOT DECIDED with the rungs named; no outcome
        # rests on the rungs that ended alone
        ff.append("mixed ends (section 13): an endpoint on " + ", ".join(ends) + "; no endpoint on " +
                  ", ".join(r_ for r_ in need if r_ not in ends))
    why["falls_further"] = ff
    if not ff:
        return ("FALLS FURTHER, NO ENDPOINT" if part == 1 else "FALLS, NO ENDPOINT"), why
    return "NOT DECIDED", why


def rung_of(r_, E_line=None):
    """a run's record as (G3) reads it (a reading that is missing stays None)"""
    if r_ is None or r_.get("code_fault"):
        return None
    rd = r_.get("readouts") or {}
    o8 = rd.get("o8") or {}
    m = rd.get("m574_readouts") or {}
    sv = r_.get("sigma_vs_line") or {}
    stat_missed = False
    if r_.get("word") == "ENDPOINT" and _n(r_.get("omega_out")) is not None and r_["omega_out"] < OUT_SIGMA:
        stat_missed = bool(_n(sv.get("diff")) is None or abs(sv["diff"]) > SIGMA_END_BAR)
    w_a, w_p = o8.get("w_a") or [None, None], o8.get("w_p") or [None]
    held = bool(r_.get("checks_held_every")) and r_.get("checks_held_every_75", True) is not False
    return dict(word=r_.get("word"), reason=r_.get("reason"), held=held, f_top=o8.get("f_top"),
                w32=(w_a[1] if len(w_a) > 1 else None), w0=w_p[0], m_bar=o8.get("m_bar"),
                omega_out=r_.get("omega_out"), omega_out_300=r_.get("omega_out_300"), Phi=r_.get("Phi"),
                Phi_c=r_.get("Phi_c"), Phi_300=r_.get("Phi_300"), Delta=r_.get("Delta_end"), flags=rd.get("flags", []),
                stationarity_missed=stat_missed, energy_rose=r_.get("energy_rose"),
                desc=dict(split=None, flags=rd.get("flags", []), sector=m.get("sector"), Sigma=m.get("Sigma"),
                          Sigma_start=None, carrier=m.get("carrier"), carrier_signs=m.get("carrier_signs"),
                          A_ps=m.get("A_ps"), tilt_max=m.get("tilt_max"), zero_radius=m.get("zero_radius")))


def set_split(ru, sigma0):
    """M5.75's final process: the description's split, Sigma >= max(10 Sigma_start, 1e-6) (None where a reading is
    missing); Sigma_start read at the run's own kick"""
    if ru is None:
        return
    d = ru["desc"]
    d["Sigma_start"] = sigma0
    S, S0 = _n(d.get("Sigma")), _n(sigma0)
    d["split"] = None if S is None or S0 is None else bool(S >= max(10.0 * S0, 1e-6))


def e_phi(rungs, need):
    P = {r_: _n((rungs.get(r_) or {}).get("Phi")) for r_ in need}
    if any(v_ is None for v_ in P.values()):
        return None, P
    return float(sum(abs(P[r_] - P["A24"]) for r_ in need if r_ != "A24")), P


def energy_word(outcome, why, rungs, need, failed, rose, sampling_miss, extra_nd, E_line):
    """section 7, the energy, per record kick (each by the first line that applies)"""
    E = abs(E_line)
    eP, P = e_phi(rungs, need)
    if sampling_miss:
        return dict(word="NOT DECIDED", note="SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD on a run the word needs")
    if failed or rose or extra_nd:
        parts = (["a guarding control not met: " + ", ".join(failed)] if failed else []) + \
            (["ENERGY ROSE on " + ", ".join(rose)] if rose else []) + list(extra_nd)
        return dict(word="NOT DECIDED", note="; ".join(parts))
    if outcome == "THE LINE HOLDS AT 3/2":
        return dict(word="NO FALL AT 3/2", note=None)
    if outcome in ("DEFORMED LINE", "A MINIMUM ON THE LADDER") and eP is not None and P["A24"] > eP + 1e-8 * E:
        return dict(word="FALLS", note=("resolved" if eP <= 0.1 * P["A24"] else "not resolved"))
    if outcome in ("MOVES TO THE GRID'S LIMIT", "MOVES TO THE WALL"):
        return dict(word="FALLS ON EVERY RUNG", note=outcome)
    if outcome in ("FALLS FURTHER, NO ENDPOINT", "FALLS, NO ENDPOINT"):
        return dict(word="FALLS ON EVERY RUNG", note="no endpoint within the cap")
    allm = [m_ for v_ in why.values() for m_ in (v_ if isinstance(v_, list) else [])]
    return dict(word="NOT DECIDED", note="; ".join(allm) or "the fall not above its spread")


ROUTE_NOTE = "reached by one route, R1, from M5.75's stop"


def end_word(outcome, why, rungs, need, failed, sampling_miss, route_note=ROUTE_NOTE):
    """section 7, the end: M5.75's list with its rule 3 dropped; rules 4 and 5 on DEFORMED LINE or A MINIMUM ON THE
    LADDER with the description agreeing across the rungs; rule 6 the outcome of MOVES; every endpoint sentence
    carries the route"""
    if sampling_miss:
        return dict(word="NOT DECIDED", note="SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD on a run the word needs")
    if failed:
        return dict(word="NOT DECIDED", note="a guarding control not met: " + ", ".join(failed))
    agree = None
    if outcome in ("DEFORMED LINE", "A MINIMUM ON THE LADDER"):
        agree = RUN75.agree75({r_: (rungs[r_].get("desc") or {}) for r_ in need})
        if agree[0]:
            sp = all(_n(rungs[r_]["desc"].get("Sigma")) is not None and _n(rungs[r_]["desc"].get("Sigma_start"))
                     is not None and rungs[r_]["desc"]["Sigma"] >= max(10.0 * rungs[r_]["desc"]["Sigma_start"], 1e-6)
                     for r_ in need)
            if sp:
                dec = all(_n(rungs[r_]["desc"].get("A_ps")) is not None and rungs[r_]["desc"]["A_ps"] <= 1e-3
                          for r_ in need)
                return dict(word="SPLITS THE SPECTATOR PAIR", note=("the pair-to-spectator amplitude decayed" if dec
                                                                    else "with a tilted core") + "; " + route_note)
            return dict(word="ANOTHER ENDPOINT", note="O2 to O5 printed; " + route_note)
    if outcome in ("MOVES TO THE GRID'S LIMIT", "MOVES TO THE WALL"):
        return dict(word=outcome, note="O2 to O9 and O13 printed at the end or stop")
    if outcome == "THE LINE HOLDS AT 3/2":
        return dict(word="THE LINE HOLDS AT 3/2", note=None)
    if all(is_endpoint(rungs.get(r_)) for r_ in need):
        return dict(word="NOT RESOLVED IN THE GRID", note="; ".join((why.get("deformed_line") or []) +
                                                                     (agree[1] if agree else [])) + "; " + route_note)
    return dict(word="NOT CONVERGED", note="; ".join(f"{r_}: {(rungs.get(r_) or {}).get('word')} "
                                                     f"({(rungs.get(r_) or {}).get('reason')})" for r_ in need))


def choices_word(kicks, seed2_states, E_line):
    """M5.75 section 7, the two spectator choices, unchanged"""
    kd, kt = kicks["dir"], kicks["time"]

    def resolved(k):
        return k["energy"]["word"] == "FALLS" and (k["energy"]["note"] or "").startswith("resolved")
    if not (resolved(kd) and resolved(kt)):
        note = "a kick whose energy word is not FALLS, resolved"
        if kd["energy"]["word"] == "FALLS ON EVERY RUNG" and kt["energy"]["word"] == "FALLS ON EVERY RUNG":
            note = "no endpoint; the falls on each rung: " + json.dumps(dict(dir=kd["falls"], time=kt["falls"]))
        return dict(word="NOT DECIDED", note=note)
    bad = {v_: s_ for v_, s_ in seed2_states.items() if s_ in ("depends", "no endpoint", "not compared")}
    if bad:
        return dict(word="NOT DECIDED", note="the second seed: " + json.dumps(bad))
    pd, pt = kd["falls"]["A24"], kt["falls"]["A24"]
    ed, et = kd["e_Phi"], kt["e_Phi"]
    E = abs(E_line)
    if abs(pd - pt) <= ed + et + 1e-8 * E:
        return dict(word="EQUAL", note=None)
    if abs(pd - pt) > 10.0 * (ed + et) + 1e-7 * E:
        return dict(word="DIFFERENT", note="the pair-to-director fall the larger" if pd > pt else
                    "the pair-to-time fall the larger")
    return dict(word="NOT DECIDED", note="between the two bars")


def against_p1(w):
    """section 7: M5.75's tables with DEFORMED LINE in the rows of A MINIMUM ON THE LADDER, MOVES TO THE WALL and
    FALLS FURTHER, NO ENDPOINT in 'any other'; against 2026-12-16: MOVES TO THE GRID'S LIMIT agrees, DEFORMED LINE and
    A MINIMUM ON THE LADDER differ, every other outcome gives no statement"""
    base = RUN75.against_statements(w)
    # a kick whose energy word is NOT DECIDED (a guarding control not met, a sampling check missed, ENERGY ROSE, an
    # outcome not reached) gives no statement: M5.75's table, "any other | no statement either way"
    third = {v_: ("no statement" if w["kicks"][v_]["energy"]["word"] == "NOT DECIDED" else
                  {"MOVES TO THE GRID'S LIMIT": "agrees", "DEFORMED LINE": "differs",
                   "A MINIMUM ON THE LADDER": "differs"}.get(w["kicks"][v_]["outcome"], "no statement")) for v_ in VECS}
    return dict(registered_2026_12_14=base["registered_2026_12_14"], opinion_2026_12_15=base["opinion_2026_12_15"],
                expectation_2026_12_16=third)


def words_p1(runs, controls, E_line, cut, wall_rise, seed2_states, wall_carry_bad, desc_sigma0=None):
    """the words of section 7 for part 1, per record kick"""
    failed = sorted(c_ for c_ in GUARDS_P1 if not (controls.get(c_) or {}).get("met"))
    out = dict(kicks={})
    for vec in VECS:
        rungs = {res: rung_of(runs.get(f"C_R1_{res}_{vec}+")) for res in RES4}
        for res in RES4:
            set_split(rungs[res], (desc_sigma0 or {}).get(f"{res}_{vec}"))
        oc, why = rule_g3({k_: v_ for k_, v_ in rungs.items() if v_ is not None}, E_line, wall=wall_rise.get(vec))
        need = RES4 if oc not in ("MOVES TO THE GRID'S LIMIT", "FALLS FURTHER, NO ENDPOINT") else ANG3
        samp = any((rungs.get(r_) or {}).get("word") in ("SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD")
                   for r_ in need)
        if oc == "MOVES TO THE WALL":
            samp = samp or (runs.get(f"W12_{vec}+") or {}).get("word") in ("SAMPLING NOT HELD",
                                                                           "RADIAL SAMPLING NOT HELD")
        rose = sorted(k_ for k_, r_ in runs.items() if r_ and r_.get("energy_rose") and
                      (k_.startswith(f"C_R1_") and f"_{vec}" in k_ or k_ == f"W12_{vec}+"))
        extra = ["the wall arm: a carry check or the pre-test not met"] if wall_carry_bad.get(vec) else []
        eP, P = e_phi({k_: v_ for k_, v_ in rungs.items() if v_ is not None}, RES4)
        ew = energy_word(oc, why, rungs, RES4, failed, rose, samp, extra, E_line)
        dw = end_word(oc, why, rungs, RES4, failed, samp)
        carry_in = []
        wall = sorted(r_ for r_ in RES4 if "REACHES THE WALL" in ((rungs.get(r_) or {}).get("flags") or []))
        if wall:
            carry_in.append("REACHES THE WALL on " + ", ".join(wall))
        stm = sorted(r_ for r_ in RES4 if (rungs.get(r_) or {}).get("stationarity_missed"))
        if stm:
            carry_in.append("STATIONARITY MISSED on " + ", ".join(stm))
        if carry_in:
            ew["note"] = "; ".join([x_ for x_ in [ew.get("note")] if x_] + carry_in)
            dw["note"] = "; ".join([x_ for x_ in [dw.get("note")] if x_] + carry_in)
        out["kicks"][vec] = dict(outcome=oc, outcome_why=why, falls=P, e_Phi=eP, energy=ew, end=dw,
                                 seed2=seed2_states.get(vec))
    out["choices"] = choices_word(out["kicks"], seed2_states, E_line)
    out["against"] = against_p1(out)
    return out


def words_p2(runs, carries, controls, cut, E_lines_K, sigma0=None):
    """section 10's words per coefficient and record kick: THE LINE HOLDS AT 3/2 first (every rung), a line holding on
    some rungs only NOT DECIDED; NOT SOLVED, STATIONARITY MISSED and the grid condition at K1 named; B24's clauses
    dropped where the cut removed part 2's B24 runs"""
    failed = sorted(c_ for c_ in GUARDS_P2 if not (controls.get(c_) or {}).get("met"))
    drop = set(cut.get("dropped", []))
    if "part2" in drop:
        return dict(not_run="part 2 to a go of its own (the cut order's step (7))")
    need = ANG3 if "p2_B24" in drop else RES4
    # the grid condition is read at K1 where the carry read it; a line not solved or not carried is named as such
    gridbad = {res: (carries.get(f"P2C_{res}_K1") or {}).get("grid_condition") is False for res in need}
    out = {}
    for kt in KTAGS:
        EKr = E_lines_K.get(kt) or {}
        E_K = EKr.get("A24") if isinstance(EKr, dict) else EKr
        out[kt] = {}
        for vec in VECS:
            nd = []
            holds = {}
            for res in need:
                cr = carries.get(f"P2C_{res}_{kt}") or {}
                if gridbad[res]:
                    nd.append(f"{res}: the grid does not hold the core")
                if cr.get("word") == "NOT SOLVED":
                    nd.append(f"{res}: the line NOT SOLVED at {kt}")
                elif cr.get("word") == "STATIONARITY MISSED":
                    nd.append(f"{res}: the line STATIONARITY MISSED at {kt}")
                elif cr.get("word") is not None:
                    nd.append(f"{res}: the line {cr.get('word')} at {kt}")
                if not cr:
                    nd.append(f"{res}: no carry record at {kt}")
                holds[res] = bool(cr.get("word") is None and (cr.get("holds_at_3_2") or {}).get(vec))
            rungs = {res: rung_of(runs.get(f"P2_{res}_{kt}_{vec}+")) for res in need}
            for res in need:
                set_split(rungs[res], (sigma0 or {}).get(f"{res}_{kt}_{vec}"))
            ErK = {res: (EKr.get(res) if isinstance(EKr, dict) else EKr) for res in need}
            if all(holds.values()):
                oc, why = "THE LINE HOLDS AT 3/2", dict(counts="printed with the carries")
            elif any(holds.values()):
                oc, why = "NOT DECIDED", dict(holds=["the rungs disagree on the line"])
            else:
                oc, why = rule_g3({k_: v_ for k_, v_ in rungs.items() if v_ is not None}, ErK, part=2, need=need)
            samp = any((rungs.get(r_) or {}).get("word") in ("SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD")
                       for r_ in need)
            rose = sorted(f"P2_{r_}_{kt}_{vec}+" for r_ in need if (rungs.get(r_) or {}).get("energy_rose"))
            eP, P = e_phi({k_: v_ for k_, v_ in rungs.items() if v_ is not None}, need)
            ew = energy_word(oc, why, rungs, need, failed, rose, samp, nd, E_K if _n(E_K) is not None else 1.0)
            dw = end_word(oc, why, rungs, need, failed or ([] if not nd else ["; ".join(nd)]), samp,
                          route_note="reached by one route, R1, from the kick on the line with the term")
            wall = sorted(r_ for r_ in need if "REACHES THE WALL" in ((rungs.get(r_) or {}).get("flags") or []))
            if wall:
                dw["note"] = "; ".join([x_ for x_ in [dw.get("note")] if x_] + ["REACHES THE WALL on " +
                                                                                 ", ".join(wall)])
            lic = "on the three angular rungs; the radial rung not run" if "p2_B24" in drop else None
            out[kt][vec] = dict(outcome=oc, outcome_why=why, falls=P, e_Phi=eP, energy=ew, end=dw, license=lic)
        out[kt]["choices"] = choices_word({v_: out[kt][v_] for v_ in VECS}, {}, E_K if _n(E_K) is not None else 1.0)
    out["against"] = against_p2(out, E_lines_K)
    return out


def against_p2(out, E_lines_K):
    """section 10's table against the two dated expectations (2026-12-18, marked H; 2026-12-19), per kick"""
    res = {}
    for vec in VECS:
        # a coefficient whose energy word is NOT DECIDED gives no statement (M5.75's table, "any other"); the reading
        # across the ladder needs every coefficient's word
        nd = {kt: out[kt][vec]["energy"]["word"] == "NOT DECIDED" for kt in KTAGS}
        oc = {kt: ("NOT DECIDED" if nd[kt] else out[kt][vec]["outcome"]) for kt in KTAGS}
        row18 = {}
        for kt in KTAGS:
            row18[kt] = {"DEFORMED LINE": "agrees", "A MINIMUM ON THE LADDER": "agrees",
                         "THE LINE HOLDS AT 3/2": "agrees (no fall)", "MOVES TO THE GRID'S LIMIT": "differs"}.get(
                oc[kt], "no statement")
            if oc[kt] in ("FALLS, NO ENDPOINT",) and "REACHES THE WALL" in (out[kt][vec]["end"].get("note") or ""):
                row18[kt] = "differs"
        E3r = E_lines_K.get("K3") or {}
        f1 = out["K3"][vec]["falls"]

        def e3(r_):
            v_ = E3r.get(r_) if isinstance(E3r, dict) else E3r
            return abs(v_) if _n(v_) is not None else None
        big = bool(any(_n(v_) is not None and e3(r_) is not None and v_ > 0.1 * e3(r_) for r_, v_ in f1.items()))
        ends = all(oc[kt] in ("DEFORMED LINE", "A MINIMUM ON THE LADDER", "THE LINE HOLDS AT 3/2") for kt in KTAGS)
        if ends:
            F = {kt: (out[kt][vec]["falls"] if oc[kt] != "THE LINE HOLDS AT 3/2" else
                      {r_: 0.0 for r_ in out[kt][vec]["falls"]}) for kt in KTAGS}
            e = {kt: (out[kt][vec]["e_Phi"] or 0.0) for kt in KTAGS}
            rungs_ = list(F["K1"].keys())
            mono = all(_n(F["K1"][r_]) is not None and _n(F["K2"][r_]) is not None and _n(F["K3"][r_]) is not None and
                       F["K1"][r_] - F["K2"][r_] > e["K1"] + e["K2"] and F["K2"][r_] - F["K3"][r_] > e["K2"] + e["K3"]
                       for r_ in rungs_)
            below = all(_n(F["K3"][r_]) is not None and e3(r_) is not None and F["K3"][r_] <= 0.1 * e3(r_)
                        for r_ in rungs_)
            row19 = dict(order="shrinks monotonically" if mono else "differs in the order",
                         size="below 0.1" if below else "differs in the size")
        elif big and oc["K3"] in ("MOVES TO THE GRID'S LIMIT", "FALLS, NO ENDPOINT"):
            row19 = dict(order="no statement", size="differs in the size")
        else:
            row19 = dict(order="no statement", size="no statement")
        res[vec] = dict(expectation_2026_12_18=row18, expectation_2026_12_19=row19)
    return res


def words_p3(items, controls, cut):
    """section 12's three words, each guarded by its controls"""
    if "part3" in set(cut.get("dropped", [])):
        return dict(not_run="part 3 to a go of its own (the cut order's step (4))")
    out = {}
    for it in ("separable", "minor", "kinetic"):
        r_ = (items.get(f"P3_{it}") or {})
        failed = sorted(c_ for c_ in GUARDS_P3[it] if not (controls.get(c_) or {}).get("met"))
        if r_.get("word") != "READ":
            out[it] = dict(word="NOT DECIDED", note=f"the item not read ({r_.get('word')})")
            continue
        if failed:
            out[it] = dict(word="NOT DECIDED", note="a guarding control not met: " + ", ".join(failed))
            continue
        res = r_["result"]
        if it == "separable":
            out[it] = dict(res["words"], note="at the author's limit, the grid alone at fixed split and wall")
        elif it == "minor":
            out[it] = res["words"]
        else:
            out[it] = {v_: res[v_]["words"] for v_ in VECS if v_ in res}
    return out


# ============================================================================= the serial process, the pool, the driver
def mem_rule(kdir):
    f = Path(kdir) / "scripts_frozen" / "launch.json"
    if not f.exists():
        raise RuntimeError("no launch record: the memory rule is fixed at the freeze")
    return float(json.loads(f.read_text())["mem_rule_values"])


def refusals(kdir, src=None):
    """the launcher's refusals: the frozen set's own check, a script changed after the freeze (the tracked script
    against the frozen hashes), a stored profile whose hash differs, a stored stop whose sha256 differs, a record of
    another identity"""
    kdir = Path(kdir)
    fz = kdir / "scripts_frozen"
    why = verify_frozen(fz)
    if why and why[0].startswith("not a frozen set"):
        return why
    lj = json.loads((fz / "launch.json").read_text()) if (fz / "launch.json").exists() else {}
    src = Path(src or lj.get("source") or SCRIPTS)
    hs = json.loads((fz / "hashes.json").read_text())["hashes"]
    for nm, h in hs.items():
        if not (src / nm).exists() or _sha(src / nm) != h:
            why.append(f"{nm} changed after the freeze")
    for grid in ("A", "B"):
        if not KK.load_line(grid)["ok"]:
            why.append(f"the stored profile on grid {grid}: its hash differs from its end file")
    sm = CO.summary75()
    for rid in CO.CONTINUED:
        hrec, _ = CO.load_stop(rid, summary=sm, check_only=True)
        if not hrec["ok"]:
            why.append(f"the stored stop {rid}: its sha256 differs")
    ident = (fz / "IDENTITY.txt").read_text().strip()
    bad = foreign_records(kdir, ident)
    if bad:
        why.append("records of another frozen identity under K/items: " + ", ".join(bad[:10]))
    return why


def foreign_records(kdir, identity):
    out = []
    d = Path(kdir) / "items"
    for p in sorted(d.rglob("*.json")) if d.exists() else []:
        try:
            x = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            out.append(str(p))
            continue
        if isinstance(x, dict) and x.get("identity") != identity:
            out.append(str(p.relative_to(kdir)))
    return out


_SERIAL_LOCK = None


def serial77(kdir):
    """one single-threaded process, in section 15's order: C-29's record (its first listing taken by the driver
    before any import), the timing unit with the projection and the cut order (once per go), C-15 to C-25, C-26 to
    C-28, C-30, M5.75's reproduced controls (C-8 with M5.75's carries rerun), the coefficients (G7); the controls'
    state. It honors the wall cap between its parts."""
    kdir = Path(kdir)
    (kdir / "items").mkdir(parents=True, exist_ok=True)
    import fcntl
    global _SERIAL_LOCK
    _SERIAL_LOCK = open(kdir / "serial.lock", "a+")
    try:
        fcntl.flock(_SERIAL_LOCK.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("refused: another serial process holds the lock")
    (kdir / "serial_pid.txt").write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM, KK._on_term)
    cap_f = kdir / "cap_epoch.txt"
    KK.Flags.cap_epoch = float(cap_f.read_text().strip()) if cap_f.exists() else None
    rec = dict(item="serial", code_fault=False, started_epoch=time.time(), steps=[])

    def cap_check(where):
        why = KK.stop_reason()
        if why:
            raise LT.Cut(f"{why} (before {where})")
    try:
        states = {}
        cap_check("C-29")
        states["C-29"] = run_control("C-29", kdir, lambda: control_C29_first(kdir))
        cf = kdir / "items" / "cut.json"
        if not cf.exists():
            cap_check("the timing unit")
            tm = timing77(log=lambda s: print(s, flush=True))
            write_json(kdir / "items" / "timing.json", tm)
            hl = (float(cap_f.read_text().strip()) - time.time()) / 3600.0 if cap_f.exists() else None
            write_json(cf, cut_order77(tm, mem_rule(kdir), hours_left=hl))
        cut = read_json(cf)
        rec["steps"].append("timing unit and cut order")
        if not cut.get("go", True):
            (kdir / "PROJECTION_OVER_48").write_text(json.dumps(KK.jsonable(cut["after"])))
            rec["stopped"] = "the projection passes 48 hours with the cut list spent"
            return rec
        for cid in CONTROLS:
            cap_check(cid)
            states[cid] = run_control(cid, kdir, lambda c_=cid: CONTROL_FNS[c_](kdir))
            rec["steps"].append(cid)
        for cid in REPRO:
            cap_check(cid)
            states[cid] = run_control(cid, kdir, lambda c_=cid: REPRO_FNS[c_](kdir))
            rec["steps"].append(cid)
        cap_check("the coefficients")
        f = kdir / "items" / "coefficients.json"
        if not f.exists():
            write_json(f, coefficients_of(kdir))
        rec["steps"].append("coefficients")
        write_json(kdir / "items" / "controls_state.json",
                   dict(controls={c_: dict(met=bool(s_.get("met")), state=s_.get("state"), try_n=s_.get("try_n"))
                                  for c_, s_ in states.items()}, epoch=time.time()))
        rec["steps"].append("controls state")
    except LT.Cut as c:
        rec["stopped"] = f"the serial part stopped: {c.why}"
        rec["cut"] = True
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        write_json(kdir / "items" / "serial.json", rec)
    return rec


class Pool77:
    """at most `slots` processes; a job starts only when its prerequisites have ended and while the declared values of
    the running jobs stay under `mem` (the first job of an empty pool always starts); the first ready job in the
    order of section 15 starts first"""

    def __init__(self, slots, mem, log=print):
        self.slots, self.mem, self.log = slots, mem, log
        self.running = {}
        self.peak_used = 0.0
        self.peak_n = 0

    def used(self):
        return sum(j["declared"] for j in self.running.values())

    def can_start(self, dec):
        return len(self.running) < self.slots and (not self.running or self.used() + dec <= self.mem)

    def start(self, jid, cmd, dec, env, logf):
        fh = open(logf, "a")
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, process_group=0)
        self.running[jid] = dict(proc=p, declared=dec, fh=fh, started=time.time())
        self.peak_used = max(self.peak_used, self.used())
        self.peak_n = max(self.peak_n, len(self.running))
        self.log(f"start {jid} pid {p.pid} declared {dec:.3e} used {self.used():.3e} running {len(self.running)}")
        return p

    def reap(self):
        done = []
        for jid, j in list(self.running.items()):
            rc = j["proc"].poll()
            if rc is not None:
                j["fh"].close()
                done.append((jid, rc))
                del self.running[jid]
        return done


def run_pool77(jobs, launch, result_of, slots, mem, cap_epoch=None, poll=5.0, log=print,
               done_before=()):
    """the pool: jobs in order with prerequisites; launch(job) -> (cmd, env, logfile); result_of(id) -> the record or
    None. A code fault stops the launching; the running jobs end and save. A job that ends with a record that is not
    final (a worker stopped by a signal) is not a finished run: the launching stops and it is listed as stopped.
    Returns (faults, not_started, pool, stopped)."""
    pool = Pool77(slots, mem, log)
    queue = list(jobs)
    ids = {j["id"] for j in jobs} | set(done_before)
    ended = set(done_before)
    faults, not_started, stopped = [], [], []
    stop_launch = False
    while queue or pool.running:
        now = time.time()
        if cap_epoch is not None and now >= cap_epoch and queue:
            not_started += [q["id"] for q in queue]
            queue = []
        started = True
        while started and queue and not stop_launch:
            started = False
            for i, j in enumerate(queue):
                pre = [a_ for a_ in j["after"] if a_ in ids]
                if not all(a_ in ended for a_ in pre):
                    continue
                if not pool.can_start(j["declared"]):
                    if not pool.running:
                        raise RuntimeError("an empty pool refused a job")
                    break
                queue.pop(i)
                cmd, env, lf = launch(j)
                pool.start(j["id"], cmd, j["declared"], env, lf)
                started = True
                break
        for jid, rc in pool.reap():
            rr = result_of(jid)
            log(f"end {jid} rc {rc} word {None if rr is None else rr.get('word')}")
            if rr is None or rr.get("code_fault") or rc != 0:
                faults.append(dict(id=jid, rc=rc, error=(rr or {}).get("error"), traceback=(rr or {}).get("traceback")))
                stop_launch = True
            elif not rr.get("final"):
                stopped.append(dict(id=jid, word=rr.get("word"), reason=rr.get("reason")))
                stop_launch = True
            else:
                ended.add(jid)
        if stop_launch and queue:
            not_started += [q["id"] for q in queue]
            queue = []
        if queue and not pool.running and not any(all(a_ in ended for a_ in j["after"] if a_ in ids) for j in queue):
            raise RuntimeError("the pool waits on a prerequisite that never runs")
        if pool.running:
            time.sleep(poll)
    return faults, not_started, pool, stopped


def _env(kdir):
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMBA_NUM_THREADS"):
        env[v] = "1"
    cache = Path(kdir) / "cache"
    env.update(NUMBA_CACHE_DIR=str(cache / "numba"), PYTHONPYCACHEPREFIX=str(cache / "pycache"),
               TMPDIR=str(cache / "tmp"), MPLCONFIGDIR=str(cache / "mpl"), PYTHONDONTWRITEBYTECODE="1")
    return env


def serial_lock_busy(kdir):
    """the message for a serial process of an earlier launch that still holds K/serial.lock (None when free): the
    lock is released when that process ends, so nothing is left that blocks a later launch"""
    import fcntl
    kdir = Path(kdir)
    fh = open(kdir / "serial.lock", "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return None
    except OSError:
        pid = (kdir / "serial_pid.txt").read_text().strip() if (kdir / "serial_pid.txt").exists() else "unknown"
        return (f"refused: a serial process of an earlier launch still holds K/serial.lock (pid {pid}); the lock is "
                f"released when that process ends: wait for it, or stop it by its pid, then relaunch (no record is "
                f"written; nothing blocks the next launch)")
    finally:
        fh.close()


def driver77(kdir):
    """the launcher, from the frozen copy (its lock, the frozen set's check and C-29's first listing taken before any
    import): the refusals; the serial process; SERIAL_DONE; the pool; C-29's second listing; the final process;
    ALL_DONE. A code fault: the launching stops, the running jobs end and save, CODE_FAULT with the traceback. A
    control not met with tries left: CHECKS_NOT_MET and the launcher stops; not met after its tries: CHECKS_NOT_MET,
    what it guards withheld, the rest goes on. C-29's second listing runs on every exit path."""
    kdir = Path(kdir)

    def log(msg):
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)
    if HERE.name != "scripts_frozen" or HERE.parent.resolve() != kdir.resolve():
        log("refused: the launcher runs from the run folder's frozen copy only")
        return 2
    why = refusals(kdir)
    if (kdir / "CODE_FAULT").exists():
        why.append("a code fault under this identity (a rerun is taken only on a message)")
    if why:
        log("refused: " + "; ".join(why))
        (kdir / "REFUSED").write_text("\n".join(why) + "\n")
        return 2
    try:
        return _drive77(kdir, log)
    finally:
        try:
            r_ = c29_second(kdir, "exit")
            log(f"C-29 second listing {r_['seq']} (exit): identical {r_['identical']}, {r_['files']} files")
        except BaseException as e:  # noqa: BLE001
            log(f"C-29 second listing failed: {type(e).__name__}: {e}")


def _drive77(kdir, log):
    cap_epoch = float((kdir / "cap_epoch.txt").read_text().strip())
    mem = mem_rule(kdir)
    py = sys.executable
    me = str(HERE / "m5_77_run.py")
    env = _env(kdir)
    if not (kdir / "SERIAL_DONE").exists():
        msg = serial_lock_busy(kdir)
        if msg:
            (kdir / "REFUSED").write_text(msg + "\n")
            log(msg)
            return 2
        log("serial process")
        with open(kdir / "logs_serial.txt", "a") as fh:
            rc = subprocess.call([py, "-I", "-B", me, "--serial", "--run", str(kdir)], stdout=fh,
                                 stderr=subprocess.STDOUT, env=env)
        sr = read_json_safe(kdir / "items" / "serial.json")
        if sr is None or sr.get("code_fault") or rc != 0:
            write_json(kdir / "CODE_FAULT", dict(item="serial", rc=rc, error=(sr or {}).get("error"),
                                                 traceback=(sr or {}).get("traceback")))
            log("code fault in the serial process")
            return 1
        if (kdir / "PROJECTION_OVER_48").exists():
            log("the projection passes 48 hours: the go does not start")
            return 3
        if sr.get("cut") or sr.get("stopped"):
            (kdir / "SERIAL_CUT").write_text(str(sr.get("stopped")) + "\n")
            log(str(sr.get("stopped")))
            return 5
        st = read_json(kdir / "items" / "controls_state.json")["controls"]
        bad = {c_: s_ for c_, s_ in st.items() if not s_.get("met")}
        if bad:
            lg = tries_log(kdir)
            misses = {c_: sum(1 for t in lg["tries"].get(c_, []) if not t["met"]) for c_ in bad}
            left = sorted(c_ for c_ in bad if misses[c_] < TRIES and bad[c_].get("state") != "final")
            write_json(kdir / "CHECKS_NOT_MET", dict(controls={c_: dict(misses=misses[c_], final=c_ not in left)
                                                               for c_ in bad}))
            if left:
                log("a control not met with tries left: " + ", ".join(left) + " (the launcher stops)")
                return 4
            log("controls not met after their tries: " + ", ".join(sorted(bad)) + "; what they guard is withheld")
        (kdir / "SERIAL_DONE").write_text(str(time.time()))
    cut = cut_rec(kdir)
    jobs = job_list(cut)
    done = []
    for j in jobs:
        f = kdir / "items" / j["id"] / "result.json"
        if f.exists():
            r_ = read_json(f)
            if r_.get("identity") != IDENTITY:
                log(f"refused: {j['id']} holds a record of another identity")
                return 2
            if r_.get("code_fault"):
                log(f"refused: {j['id']} faulted under this identity")
                return 2
            if r_.get("final"):
                done.append(j["id"])
    jobs = [j for j in jobs if j["id"] not in done]
    busy = [j["id"] for j in jobs if item_busy(kdir, j["id"])]
    while busy:
        log("waiting for workers that still run: " + ", ".join(busy))
        time.sleep(10.0)
        busy = [b_ for b_ in busy if item_busy(kdir, b_)]

    def launch(j):
        (kdir / "items" / j["id"]).mkdir(parents=True, exist_ok=True)
        return [py, "-I", "-B", me, "--item", j["id"], "--run", str(kdir)], env, str(kdir / "items" / j["id"] /
                                                                                     "log.txt")

    def result_of(jid):
        r_ = read_json_safe(kdir / "items" / jid / "result.json")
        if r_ is not None and r_.get("energy_rose"):
            with open(kdir / "ENERGY_ROSE", "a") as fh:
                fh.write(f"{jid}: an accepted step or the end above its start by more than 1e-12 |E_line|\n")
        return r_
    log(f"pool: {len(jobs)} jobs ({len(done)} done before), memory rule {mem:.3e}, slots {SLOTS}")
    faults, not_started, pool, stopped = run_pool77(jobs, launch, result_of, SLOTS, mem, cap_epoch, log=log,
                                                    done_before=done)
    write_json(kdir / "items" / "pool.json", dict(peak_used=pool.peak_used, peak_running=pool.peak_n, mem=mem,
                                                  slots=SLOTS, not_started=not_started, faults=faults, stopped=stopped))
    if stopped and not faults:
        write_json(kdir / "STOPPED", dict(stopped=stopped, not_started=not_started))
        log("stopped: " + ", ".join(s_["id"] for s_ in stopped) + " (not finished runs; a relaunch resumes them)")
        return 6
    for jid in not_started:
        if not faults:
            write_json(kdir / "items" / jid / "result.json", dict(item=jid, word="CUT", final=True, identity=IDENTITY,
                                                                 reason="past the wall cap (not started)"))
    if faults:
        write_json(kdir / "CODE_FAULT", dict(faults=faults, not_started=not_started))
        log("code fault: " + ", ".join(f_["id"] for f_ in faults))
        return 1
    l2 = c29_second(kdir, "after the pool")
    write_json(kdir / "items" / "c29_for_final.json", dict(path=l2["path"], pool_ended_epoch=time.time()))
    log("final process")
    with open(kdir / "logs_final.txt", "a") as fh:
        rc = subprocess.call([py, "-I", "-B", me, "--final", "--run", str(kdir)], stdout=fh, stderr=subprocess.STDOUT,
                             env=env)
    wr = read_json_safe(kdir / "items" / "words.json")
    if wr is None or wr.get("code_fault") or rc != 0:
        write_json(kdir / "CODE_FAULT", dict(item="final", rc=rc, error=(wr or {}).get("error"),
                                             traceback=(wr or {}).get("traceback")))
        log("code fault in the final process")
        return 1
    c29_after_last(kdir, log)
    (kdir / "ALL_DONE").write_text(str(time.time()))
    log("all done")
    return 0


# ============================================================================= the final process
def start_sigma(kdir, rid, res, vec, setups):
    if res not in setups:
        setups[res] = RUN75.setup_res(res)
    L, line, pg, F = setups[res]
    z = load_npz(Path(kdir) / "items" / rid / "end.npz")
    return KK.readouts(pg, z["X0"], z["X0"], line, 0.3791, vec, None, None)["Sigma"]


def wall_rise_of(runs, vec, another_build=False):
    """(G4) and O17 on A24 for one kick: the falls of the two walls and the second seed's spread at every stated step
    both runs reached, and (G4) at s*, the last stated step both reached (where one ends at an endpoint, its last
    step, the other read there from its trail); each run's steps from the kick (its offset: 300 for a run continued
    from a stop at step 300, the first stage's cap for the wall arm's second stage, 0 for a run that ended in its
    first stage)"""
    w12, w8, s2 = runs.get(f"W12_{vec}+"), runs.get(f"C_R1_A24_{vec}+"), runs.get(f"C_R1_A24_{vec}+_n7577")
    if not (w12 and w8 and s2) or any(r_.get("word") in (None, "NOT RUN", "CUT") for r_ in (w12, w8, s2)):
        return dict(rise=False, reason="a run of the comparison missing")

    def last(r_):
        return int(r_.get("offset", 0)) + int((r_.get("route") or {}).get("steps") or 0)

    def stated(r_):
        return {int(r_.get("offset", 0)) + int(k_) for k_ in (r_.get("stated") or {})} | \
            ({int(r_.get("offset", 0))} if r_.get("offset") else set())
    both = sorted(stated(w12) & stated(w8))
    if w12.get("word") == "ENDPOINT" or w8.get("word") == "ENDPOINT":
        s_star = min(last(w12), last(w8))
    else:
        s_star = max(both) if both else None
    t12, t8, ts = CO.trail_of(w12), CO.trail_of(w8), CO.trail_of(s2)
    E12, E8, Es = w12.get("dE_start"), (w8.get("start") or {}).get("dE_start"), (s2.get("start") or {}).get("dE_start")

    def phis(s):
        d12, d8, ds = CO.delta_at(t12, s), CO.delta_at(t8, s), CO.delta_at(ts, s)
        return (None if d12 is None or E12 is None else E12 - d12, None if d8 is None or E8 is None else E8 - d8,
                None if ds is None or Es is None else Es - ds)
    by_step = {}
    reach = min(last(w12), last(w8))
    cand = sorted(s for s in (stated(w12) | stated(w8) | set(DS.O8_STEPS)) if s <= reach)
    for s in cand:
        P12, P8, Ps = phis(s)
        by_step[str(s)] = dict(Phi_12=P12, Phi_8=P8, Phi_8_seed2=Ps,
                               spread=(None if P8 is None or Ps is None else abs(P8 - Ps)))
    if s_star is None:
        return dict(rise=False, reason="no stated step both runs reached", by_step=by_step)
    P12, P8, Ps = phis(s_star)
    out = CO.rise_g4(P12, P8, Ps)
    out.update(s_star=s_star, Phi_12=P12, Phi_8=P8, Phi_8_seed2=Ps, by_step=by_step)
    if another_build:
        out["note"] = "another build: M5.75's trail compared within 1e-12, not to the bit (C-16)"
    return out


def start_sigma_p2(kdir, rid, res, kt, vec):
    """Sigma at the kick of a part-2 run, against its own line with the term"""
    z = load_npz(Path(kdir) / "items" / f"P2C_{res}_{kt}" / "vectors.npz")
    N = RUN75.RES[res][1]
    lineK = KK.line_samples(z["X10"], N)
    pg = KK.PG(z["r"], N, CFG, lineK)
    e = load_npz(Path(kdir) / "items" / rid / "end.npz")
    return KK.readouts(pg, e["X0"], e["X0"], lineK, CO.rho09_of(z["r"], z["X10"]), vec, None, None)["Sigma"]


def no_statement(v):
    """every statement of a table against the author's expectations set to 'no statement' (same keys)"""
    if isinstance(v, dict):
        return {k_: no_statement(x_) for k_, x_ in v.items()}
    return "no statement"


def withhold_all(d, why):
    """every word of a words record turned to NOT DECIDED with the reason (C-29 not met after the last process)"""
    if isinstance(d, dict):
        for k_, v_ in list(d.items()):
            if k_ in ("word", "outcome") and isinstance(v_, str):
                d[f"{k_}_before_withheld"] = v_
                d[k_] = "NOT DECIDED"
                d["note"] = why
            elif k_ == "against":
                d["against_before_withheld"] = v_
                d[k_] = no_statement(v_)
            else:
                withhold_all(v_, why)
    elif isinstance(d, list):
        for v_ in d:
            withhold_all(v_, why)
    return d


def c29_after_last(kdir, log=print):
    """C-29 read on the listing taken after the last process (the final process included): its result written into
    the words record; a difference withholds every word"""
    kdir = Path(kdir)
    l3 = c29_second(kdir, "after the last process")
    f = kdir / "items" / "words.json"
    w = read_json_safe(f)
    if w is None:
        return l3
    c = (w.get("controls") or {}).get("C-29") or {}
    c.update(listing_after_last=dict(path=l3["path"], identical=l3["identical"], n_differences=l3["n_differences"]),
             met=bool(c.get("met") and l3["identical"]))
    w.setdefault("controls", {})["C-29"] = c
    if not l3["identical"]:
        why = "C-29 not met: the stored folders differ after the last process; every word withheld"
        for part in ("part1", "part2", "part3"):
            if part in w:
                withhold_all(w[part], why)
        w["withheld"] = why
    write_json(f, w)
    log(f"C-29 after the last process: identical {l3['identical']}")
    return l3


def final77(kdir):
    """the readers across runs, (G3), the words of sections 7, 10 and 12, C-29 read from its second listing"""
    kdir = Path(kdir)
    rec = dict(item="final", code_fault=False, started_epoch=time.time())
    try:
        cut = cut_rec(kdir)
        runs = {j["id"]: read_json_safe(kdir / "items" / j["id"] / "result.json") for j in job_list(cut)}
        st = read_json(kdir / "items" / "controls_state.json")["controls"]
        ff = read_json_safe(kdir / "items" / "c29_for_final.json", {})
        l2 = read_json_safe(ff.get("path"), None) if ff.get("path") else None
        st["C-29"] = dict(st.get("C-29") or {}, listing_2=l2, met=bool((st.get("C-29") or {}).get("met") and l2 is not
                                                                       None and l2.get("identical")))
        E_line = abs(float((runs.get("C_R1_A24_dir+") or {}).get("E_line") or 6.200578000693034e-05))
        setups = {}
        sig0 = {}
        for vec in VECS:
            for res in RES4:
                rid = f"C_R1_{res}_{vec}+"
                if (runs.get(rid) or {}).get("word") == "ENDPOINT":
                    try:
                        sig0[f"{res}_{vec}"] = start_sigma(kdir, rid, res, vec, setups)
                    except Exception as e:  # noqa: BLE001
                        sig0[f"{res}_{vec}"] = None
                        rec.setdefault("errors", []).append(f"Sigma_start {rid}: {type(e).__name__}: {e}")
        c16 = read_json_safe(kdir / "items" / "controls" / "C-16.json", {}) or {}
        ab = bool(c16.get("another_build"))
        rise = {vec: wall_rise_of(runs, vec, another_build=ab) for vec in VECS}
        s2 = {}
        for vec in VECS:
            a, b = runs.get(f"C_R1_A24_{vec}+"), runs.get(f"C_R1_A24_{vec}+_n7577")
            s2[vec] = RUN75.compare_ends(kdir, a, b, "A24", E_line, setups, kind="seed").get("state") if a and b \
                else "not compared"
        wcar = {vec: not (((runs.get("W12_line") or {}).get("carry") or {}).get("vectors") or {}).get(vec, {})
                .get("carried") for vec in VECS}
        rec["part1"] = words_p1(runs, st, E_line, cut, rise, s2, wcar, sig0)
        if ab:
            rec["part1"]["note"] = "another build: every comparison with M5.75's trail carries it (C-16)"
        rec["wall"] = rise
        carries = {k_: v_ for k_, v_ in runs.items() if k_.startswith("P2C_")}
        EK = {kt: {res: ((carries.get(f"P2C_{res}_{kt}") or {}).get("carry") or {}).get("E_line") for res in RES4}
              for kt in KTAGS}
        sig2 = {}
        for kt in KTAGS:
            for res in RES4:
                for vec in VECS:
                    rid = f"P2_{res}_{kt}_{vec}+"
                    if (runs.get(rid) or {}).get("word") == "ENDPOINT":
                        try:
                            sig2[f"{res}_{kt}_{vec}"] = start_sigma_p2(kdir, rid, res, kt, vec)
                        except Exception as e:  # noqa: BLE001
                            sig2[f"{res}_{kt}_{vec}"] = None
                            rec.setdefault("errors", []).append(f"Sigma_start {rid}: {type(e).__name__}: {e}")
        rec["part2"] = words_p2(runs, carries, st, cut, EK, sig2)
        rec["part2_lines"] = {k_: dict(word=v_.get("word"), checks=v_.get("checks"), K=v_.get("K"))
                              for k_, v_ in carries.items() if v_}
        rec["part3"] = words_p3(runs, st, cut)
        rec["controls"] = {c_: dict(met=s_.get("met"), try_n=s_.get("try_n")) for c_, s_ in st.items()}
        rec["cut"] = {k_: v_ for k_, v_ in cut.items() if k_ not in ("before", "after", "jobs_h")}
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        rec["identity"] = IDENTITY
        write_json(kdir / "items" / "words.json", rec)
    return rec


# ============================================================================= planted records of (G3)
def synthetic_g3_cases(scale=1.0, w32=0.93, w0=0.06):
    """planted sets for (G3): one meeting each outcome and one missing each clause (the rung records as rung_of
    gives them); scale sets the falls"""
    def rung(**kw):
        d = dict(word="ENDPOINT", held=True, f_top=1e-6, w32=w32, w0=w0, omega_out=1e-8, omega_out_300=1e-9,
                 Phi=0.5 * scale, Phi_c=0.06 * scale, Phi_300=0.44 * scale, m_bar=1.4, Delta=-0.5 * scale, flags=[],
                 stationarity_missed=False)
        d.update(kw)
        return d

    def four(**kw):
        return {r_: rung(**kw) for r_ in RES4}
    cases = {}
    cases["deformed line"] = (four(), None, "DEFORMED LINE")
    c = four(w32=0.5, w0=0.1)
    cases["a minimum on the ladder"] = (c, None, "A MINIMUM ON THE LADDER")
    c = four()
    c["A24"]["Phi"] = c["B24"]["Phi"] = 0.52 * scale
    cases["deformed: the fall not converged (A24)"] = (c, None, "NOT DECIDED")
    c = four()
    c["A36"]["Phi"] = 0.52 * scale
    cases["deformed: the fall not converged (A36)"] = (c, None, "NOT DECIDED")
    c = four()
    c["B24"]["Phi"] = 0.49 * scale
    cases["deformed: the fall not converged (B24)"] = (c, None, "NOT DECIDED")
    c = four()
    c["A36"]["omega_out"] = 2e-3
    cases["deformed: the outer share"] = (c, None, "NOT DECIDED")
    c = four()
    c["A48"]["f_top"] = 2e-3
    cases["deformed: f_top"] = (c, None, "NOT DECIDED")
    c = four()
    c["A24"]["flags"] = ["AT THE ANGULAR LIMIT"]
    cases["deformed: a flag at the grid's limits"] = (c, None, "NOT DECIDED")
    c = four()
    for r_ in RES4:
        c[r_]["stationarity_missed"] = True
    cases["endpoints STATIONARITY MISSED read as stops"] = (c, None, "FALLS FURTHER, NO ENDPOINT")
    c = four()
    c["A48"]["stationarity_missed"] = True
    cases["one endpoint STATIONARITY MISSED: mixed ends"] = (c, None, "NOT DECIDED")
    c = four()
    c["A48"]["word"] = "CAP SPENT"
    cases["mixed ends (section 13): endpoints on A24, A36, B24, a stop on A48"] = (c, None, "NOT DECIDED")
    c = four(word="CAP SPENT", f_top=0.3)
    c["A24"]["m_bar"], c["A36"]["m_bar"], c["A48"]["m_bar"] = 1.0, 1.3, 1.55
    cases["moves to the grid's limit"] = (c, None, "MOVES TO THE GRID'S LIMIT")
    c = four(word="CAP SPENT", f_top=0.3)
    c["A24"]["m_bar"], c["A36"]["m_bar"], c["A48"]["m_bar"] = 1.0, 1.1, 1.3
    cases["moves to the grid's limit: the ratio 36 / 24"] = (c, None, "NOT DECIDED")
    c = four(word="CAP SPENT", f_top=0.3)
    c["A24"]["m_bar"], c["A36"]["m_bar"], c["A48"]["m_bar"] = 1.0, 1.3, 1.4
    cases["moves to the grid's limit: the ratio 48 / 36"] = (c, None, "NOT DECIDED")

    def moves(**kw):
        c_ = four(word="CAP SPENT", f_top=0.3)
        c_["A24"]["m_bar"], c_["A36"]["m_bar"], c_["A48"]["m_bar"] = 1.0, 1.3, 1.55
        for r_, d_ in kw.items():
            c_[r_].update(d_)
        return c_
    cases["moves to the grid's limit: f_top on one rung"] = (moves(A36=dict(f_top=0.05)), None, "NOT DECIDED")
    cases["moves to the grid's limit: a check not held"] = (moves(A48=dict(held=False)), None, "NOT DECIDED")
    cases["moves to the grid's limit: the fall not resolved"] = (moves(A24=dict(Phi=1e-3 * scale, Delta=-0.5 * scale)),
                                                                 None, "NOT DECIDED")
    c = four(word="CAP SPENT", omega_out=5e-3, omega_out_300=1e-20)
    cases["moves to the wall"] = (c, dict(rise=True), "MOVES TO THE WALL")
    cases["moves to the wall: no rise"] = (four(word="CAP SPENT", omega_out=5e-3, omega_out_300=1e-20),
                                           dict(rise=False), "NOT DECIDED")
    cases["moves to the wall: the factor 10"] = (four(word="CAP SPENT", omega_out=5e-3, omega_out_300=1e-3),
                                                 dict(rise=True), "NOT DECIDED")
    c = four(word="CAP SPENT", omega_out=5e-3, omega_out_300=1e-20)
    c["B24"]["omega_out"] = 5e-4
    cases["moves to the wall: the floor 1e-3 on one rung"] = (c, dict(rise=True), "NOT DECIDED")
    cases["falls further"] = (four(word="CAP SPENT"), None, "FALLS FURTHER, NO ENDPOINT")
    cases["falls further: no further fall"] = (four(word="CAP SPENT", Phi_c=0.001 * scale), None, "NOT DECIDED")
    c = four(word="CAP SPENT")
    c["A36"]["held"] = False
    cases["falls further: a check not held"] = (c, None, "NOT DECIDED")
    cases["falls further: f_top"] = (four(word="CAP SPENT", f_top=0.2), None, "NOT DECIDED")
    c = four(word="CAP SPENT")
    c["A24"]["omega_out"] = 2e-3
    cases["falls further: the outer share"] = (c, None, "NOT DECIDED")
    c = four(word="CAP SPENT")
    del c["A48"]
    cases["a rung missing"] = (c, None, "NOT DECIDED")
    return cases


# ============================================================================= the selftest (toys and synthetic records)
class Check:
    def __init__(self, log=None):
        self.rows = []
        self.log = log

    def __call__(self, name, ok, info=""):
        self.rows.append((name, bool(ok), info))
        line = f"  {'ok  ' if ok else 'FAIL'} {name} {info}"
        print(line, flush=True)
        if self.log is not None:
            with open(self.log, "a") as fh:
                fh.write(line + "\n")

    def all_ok(self):
        return all(r_[1] for r_ in self.rows)


def _toy(N=6, nr=14, rmin=2e-2, R=3.0, delta=0.02):
    r = np.concatenate([[0.0], np.geomspace(rmin, R, nr)])
    X10 = HX.closed_X10(r, delta)
    line = KK.line_samples(X10, N)
    pg = KK.PG(r, N, CFG, line)
    return r, X10, line, pg, EN.F1(pg, X10)


def selftest_plain(ck):
    """the term (G6) with its gradient and its Hessian against differences on a toy; N against 3N; the node blocks
    against the polar assembly; the sector's term; the pure winding and its failing input"""
    ck("GM is diag(FRO), GM_PI holds the pair plane's entries (s, u, v) only",
       np.array_equal(PL.GM, np.diag(HX.FRO)) and np.array_equal(np.nonzero(np.diag(PL.GM_PI))[0], [0, 1, 2]))
    r, X10, line, pg, F = _toy()
    rng = np.random.default_rng(91)
    x = pg.pack(line) + 2e-3 * rng.standard_normal(pg.n) * (np.arange(pg.n) >= 10)
    X = pg.unpack(x)
    E, gN = PL.q_change_grad(F, X, X10)
    g = pg.adj(gN)
    idx = rng.choice(pg.n, 30, replace=False)
    h = 1e-6
    fd = np.array([(PL.q_change(F, pg.unpack(x + h * np.eye(1, pg.n, i)[0]), X10) -
                    PL.q_change(F, pg.unpack(x - h * np.eye(1, pg.n, i)[0]), X10)) / (2 * h) for i in idx])
    e = float(np.max(np.abs(fd - g[idx])) / np.max(np.abs(g)))
    ck("(G6) gradient against central differences (toy 15 nodes, N 6, delta 0.02, seed 91)", e <= 1e-6, f"{e:.1e}")
    ab = PL.band_of_term(pg, 1.0)
    v = rng.standard_normal(pg.n)
    Hv = EN.band_matvec(ab, v)
    g1 = pg.adj(PL.q_change_grad(F, pg.unpack(x + 1e-5 * v), X10)[1])
    g0 = pg.adj(PL.q_change_grad(F, pg.unpack(x - 1e-5 * v), X10)[1])
    e = float(np.max(np.abs((g1 - g0) / 2e-5 - Hv)) / np.max(np.abs(Hv)))
    ck("(G6) band L against differences of the gradient", e <= 1e-8, f"{e:.1e}")
    gl = pg.adj(PL.q_change_grad(F, line, X10)[1])
    d = x - pg.pack(line)
    e = abs(gl @ d + 0.5 * d @ EN.band_matvec(ab, d) - E) / abs(E)
    ck("(G6) quadratic: Q[x] - Q[line] = g_line . d + d L d / 2", e <= 1e-10, f"{e:.1e}")
    e = abs(PL.q_change(F, X, X10, mult=1) - PL.q_change(F, X, X10, mult=3)) / abs(E)
    ck("(G6) on N against 3N angles", e <= 1e-14, f"{e:.1e}")
    for N_, nu in ((6, 1.5), (12, 3.5)):
        r2, X2, line2, pg2, F2 = _toy(N=N_)
        Z = np.zeros((pg2.Nr, 4), complex)
        prof = np.exp(-0.5 * (np.log(np.maximum(r2, 1e-300)) - np.log(0.1)) ** 2) * (r2 > 0)
        prof[-1] = 0.0
        Z[:, 0], Z[:, 1], Z[:, 3] = prof * (0.7 + 0.2j), prof * (-0.3 + 0.9j), prof * 0.4
        V = np.zeros((pg2.Nr, N_, 10))
        V[:, :, 6:] = np.real(Z[:, None, :] * np.exp(1j * nu * pg2.phi)[None, :, None])
        xv = pg2.pack(line2 + V) - pg2.pack(line2)
        q2 = float(xv @ EN.band_matvec(PL.band_of_term(pg2, 1.0), xv))
        D, C = PL.node_blocks(r2, KK.ANTI, nu, True, 1.0)
        qb = float(np.real(np.sum(np.conj(Z) * np.einsum("kab,kb->ka", D, Z)) +
                           2 * np.sum(np.conj(Z[:-1]) * np.einsum("kab,kb->ka", C, Z[1:]))))
        ck(f"the term's node blocks (the read's assembly) against the polar band at nu {nu}, N {N_}",
           abs(q2 - qb) <= 1e-12 * abs(q2), f"{abs(q2 - qb) / abs(q2):.1e}")
    e = abs(PL.q1(r, X10) - PL.q_abs(F, line)) / PL.q1(r, X10)
    ck("q1 (the sector's term) against the polar term on a field independent of the angle", e <= 1e-14, f"{e:.1e}")
    sec = PL.SectorPlain(r, KK.CFG, X10, 0.7)
    xs = sec.pack(X10) * (1 + 0.01 * rng.standard_normal(sec.n))
    E0, gs, abs_ = sec.evh(xs)
    ii = rng.choice(sec.n, 10, replace=False)
    fds = np.array([(sec.ev(xs + 1e-7 * np.eye(1, sec.n, i)[0]) - sec.ev(xs - 1e-7 * np.eye(1, sec.n, i)[0])) / 2e-7
                    for i in ii])
    e = float(np.max(np.abs(fds - gs[ii])) / np.max(np.abs(gs)))
    ck("the sector's energy with the term: gradient against differences", e <= 1e-6, f"{e:.1e}")
    vv = rng.standard_normal(sec.n)
    Hvs = KK.band_matvec(abs_, abs_.shape[0] - 1, vv)
    e = float(np.max(np.abs((sec.evh(xs + 1e-6 * vv)[1] - sec.evh(xs - 1e-6 * vv)[1]) / 2e-6 - Hvs)) /
              np.max(np.abs(Hvs)))
    ck("the sector's band with the term against differences of its gradient", e <= 1e-6, f"{e:.1e}")
    rw = np.concatenate([[0.0], np.geomspace(1e-4, 8.0, 500)])
    k0 = int(np.searchsorted(rw, 0.2)) - 1
    Y, _ = pure_winding(rw, 6, 0.02, k0)
    pgw = KK.PG(rw, 6, CFG, Y)
    _, ee = PL.q_samples(pgw, Y, elements=True)
    due = 0.5 * np.pi * 0.02 ** 2 * np.log(rw[-1] / rw[k0 + 1])
    e = abs(float(np.sum(ee[k0 + 1:])) - due) / due
    ck("a pure winding (500 radii, delta 0.02, r0 0.2, N 6): Q = (pi/2) delta^2 ln(R_w / r0')", e <= 1e-10, f"{e:.1e}")
    _, e0 = PL.q_samples(pgw, Y, elements=True, corot=False)
    ck("  its failing input (D_phi without (1/2)[J, .]) reads 0", abs(float(np.sum(e0[k0 + 1:]))) <= 1e-12 * due)


def selftest_solve(ck):
    """the sector solve with the term on a toy with a known answer (the far tail of the half-gap), the end test at
    once from its own end, (G5) on a field that must and must not meet it, (G9) printed, and the failing input of the
    solve (the term's gradient scaled by 0.9)"""
    cfg = HX.RD.cfg70("E", 0.02, 0.051, "A2", 10)
    r = HX.grid_r("A")
    s0 = PL.solve_line(r, HX.closed_X10(r, 0.02), cfg, 0.0)
    ck("toy (grid A's radii, delta 0.02): the line solved at K = 0 from the closed form", s0["word"] == "SOLVED",
       str(s0["rec"].get("exact_steps")))
    sb = PL.solve_line(r, s0["X10"], cfg, 0.0)
    ck("  from its own end: the end test at once, the profile unchanged", sb["word"] == "SOLVED" and
       sb["rec"].get("exact_steps") == 0 and sb["rec"].get("damped_steps") == 0 and
       float(np.max(np.abs(sb["X10"] - s0["X10"]))) <= 1e-12)
    K = 3e-3
    s1 = PL.solve_line(r, s0["X10"], cfg, K)
    u = s1["X10"][:, 1]
    k = PL.stiffness_k(cfg, K)
    errs = []
    for rr in (3.0, 3.5, 4.0):
        i = int(np.searchsorted(r, rr))
        pred = 0.01 - K * 0.02 / 4.0 * r[i] ** -2 - K * 0.02 * (4 * k - K) / 8.0 * r[i] ** -4
        errs.append(abs((0.01 - u[i]) - (0.01 - pred)) / (0.01 - pred))
    ck("  at K 3e-3: the far tail u = delta/2 - K delta/(4H) rho^-2 - K delta (4k - K)/(8 H^2) rho^-4 (rho 3 to 4)",
       s1["word"] == "SOLVED" and max(errs) <= 1e-2, f"{max(errs):.1e}")
    lc = line_checks(r, s1["X10"], 6, K, cfg=cfg)
    ck("  (G5) at the solved line: |sigma| <= 1.5e-4 (a field that must meet it)", lc["sigma_met"],
       f"sigma {lc['sigma']:.2e}, sigma_W {lc['sigma_W']:.2e}")
    ck("  (G9) printed: S_fit / S_tail - 1", True, f"{lc['S_fit_over_S_tail'] - 1.0:.2e}; core {lc['core']['rc']:.4f}")
    lc0 = line_checks(r, s0["X10"], 6, 0.0, cfg=cfg)
    ck("  (G5) at K = 0: |sigma| <= 1e-6", abs(lc0["sigma"]) <= 1e-6, f"{lc0['sigma']:.1e}")
    sf = PL.solve_line(r, s0["X10"], cfg, K, grad_scale=0.9)
    lf = line_checks(r, sf["X10"], 6, K, cfg=cfg)
    ck("  the failing input (the term's gradient scaled by 0.9) misses (G5)", not lf["sigma_met"],
       f"sigma {lf['sigma']:.2e}")
    cfq, rq, sq = toy_q23(2e-3, delta=0.04, H=1.5, kappa=0.5, r=np.concatenate([[0.0], np.geomspace(1e-6, 8.0, 500)]))
    wr_, wt_ = wall_terms(cfq, rq, sq["X10"], 2e-3)
    ck("C-21's toy code path at other parameters (delta 0.04, H 1.5, kappa 0.5, 500 radii, K 2e-3): solved, the wall "
       "term the reader's way and the reference's (its stiffness from the A2 density)", sq["word"] == "SOLVED" and
       abs(wr_ - wt_) <= 1e-12 * abs(wt_), f"{abs(wr_ - wt_) / abs(wt_):.1e}")
    wb_, _ = wall_terms(cfq, rq, sq["X10"], 2e-3, k_reader=2e-3)
    ck("  the reader's k with A2 dropped misses the reference",
       abs(wb_ - wt_) > 1e-12 * abs(wt_), f"{abs(wb_ - wt_) / abs(wt_):.2f}")
    Xd = s0["X10"].copy()
    Xd[:, :2] = np.stack([np.interp(r / 1.15, r, s0["X10"][:, j]) for j in range(2)], axis=1)
    Xd[-1] = s0["X10"][-1]
    sg = CO.sigma_state(EN.F1(KK.PG(r, 6, cfg, KK.line_samples(Xd, 6)), Xd), KK.line_samples(Xd, 6), 0.0)
    ck("  (G5) on a field that must not meet it (the line dilated by 1.15): |sigma| >= 0.1", abs(sg["sigma"]) >= 0.1,
       f"{sg['sigma']:.3f}")


def selftest_core(ck):
    """(G8) on synthetic profiles, its second path and the grid condition with its failing input; (G9) on a
    synthetic winding against its analytic slope, its failing window; S_tail against an integration; (G10)"""
    from scipy.integrate import quad
    r = np.concatenate([[0.0], np.geomspace(3e-6, 8.0, 600)])
    for r0 in (0.03, 0.2):
        u = tanh_profile(r, r0, 0.02)
        c = PL.core_radius(r, u)
        cb = PL.core_radius_bisect(r, u)
        ck(f"(G8) on u = (delta/2) tanh(rho/{r0}) (600 radii): r_c against bisection, against r0 artanh(1/2)",
           abs(c["rc"] - cb) <= 1e-14 * cb and abs(c["rc"] / (r0 * np.arctanh(0.5)) - 1) <= 1e-4,
           f"{abs(c['rc'] / (r0 * np.arctanh(0.5)) - 1):.1e}")
    a = np.arctanh(0.5)
    c2 = PL.core_radius(r, tanh_profile(r, 0.5 * (r[2] + r[3]) / a, 0.02))
    c3 = PL.core_radius(r, tanh_profile(r, 0.5 * (r[3] + r[4]) / a, 0.02))
    ck("(G8) 2 nodes inside fails, 3 pass", (not PL.grid_condition(c2)) and PL.grid_condition(c3),
       f"{c2['nodes_inside']}, {c3['nodes_inside']}")
    ck("  the failing input (the axis node counted) passes the 2-node profile", int(np.sum(r < c2["rc"])) >= 3)
    r0, delta = 0.07, 0.02
    X10 = np.zeros((len(r), 10))
    X10[:, 0] = 0.5 * delta
    X10[:, 1] = tanh_profile(r, r0, delta)
    Etot, e_el = PL.q1(r, X10, elements=True)
    Sfit, _ = PL.slope_fit(r, e_el)
    R = r[1:]
    m = (R >= 2.0) & (R <= 6.0)

    def dens(rho):
        u = 0.5 * delta * np.tanh(rho / r0)
        up = 0.5 * delta / r0 / np.cosh(rho / r0) ** 2
        return 2.0 * np.pi * rho * (up ** 2 + u ** 2 / rho ** 2)
    Ean = np.array([quad(dens, 0.0, Rk, limit=400, epsabs=0, epsrel=1e-13)[0] for Rk in R[m]])
    Sann = float(np.polyfit(np.log(R[m]), Ean, 1)[0])
    ck("(G9) the fit on a synthetic winding (r0 0.07, delta 0.02) against its analytic enclosed slope",
       abs(Sfit / Sann - 1) <= 1e-6, f"{abs(Sfit / Sann - 1):.1e}")
    Sbad, _ = PL.slope_fit(r, e_el, lo=0.01, hi=6.0)
    ck("  its failing window (0.01 to 6) is off by more than 1e-2", abs(Sbad / Sann - 1) > 1e-2)
    K, H, k = 3e-3, 1.0, 0.2
    St = PL.s_tail(r, K, delta, H, k)
    S = PL.s_closed(K, delta)
    Ep = np.array([quad(lambda lr: S * (1 - K / (2 * H * np.exp(2 * lr)) + K * (K + 4 * k) / (4 * H * H * np.exp(4 * lr))),
                        np.log(2.0), np.log(Rk), epsabs=0, epsrel=2e-14)[0] for Rk in R[m]])
    St2 = float(np.polyfit(np.log(R[m]), Ep, 1)[0])
    ck("(G9) S_tail against an integration of its slope form", abs(St / St2 - 1) <= 1e-8, f"{abs(St / St2 - 1):.1e}")
    B = PL.core_energy(1.0, K, delta, 8.0, 0.1)
    ck("(G10) B = E - S ln(R_w / r_c)", abs(B - (1.0 - S * np.log(80.0))) <= 1e-15)


def selftest_continuation(ck, work):
    """the continuation picking up a stored-format stop on a toy (its hashes checked, a changed byte refused) and
    continuing with bit-identical arithmetic against an uninterrupted toy run; the readouts at stated steps"""
    work = Path(work)
    r, X10, line, pg, F = RUN75.toy_polar(N=6, nr=14, rmin=1e-2, R=2.0)
    Mb = RUN75.metric_band_toy(F, line)
    x_line = pg.pack(line)
    X0 = line + RUN75.toy_kick(pg, line, amp=4e-3)
    rng = np.random.default_rng(3)
    w = rng.standard_normal(pg.n) * (np.arange(pg.n) >= 10)
    w *= 1e-9 / RUN75.mnorm(Mb, w)

    def prob():
        p = RUN75.RecordProblem(F, Mb, x_line, 1e-9, w)
        p.delta_nolog = CO._delta_nolog_of(p)
        return p
    ra = DS.trust_region(prob(), pg.pack(X0), work / "a.npz", cap=40)
    # the stored-format stop: an M5.75-like run folder with end.npz, state_R1.npz, result.json and a summary
    root = work / "m575"
    d = root / "items" / "R1_TOY"
    d.mkdir(parents=True)
    rb = DS.trust_region(prob(), pg.pack(X0), d / "state_R1.npz", cap=20)
    save_npz(d / "end.npz", X=pg.unpack(rb["x"]), X0=X0)
    write_json(d / "result.json", dict(dE_start=F.delta_X(X0), Delta_end=F.delta_X(pg.unpack(rb["x"])), word="CAP"))
    sm = dict(datasets_sha256={"items/R1_TOY/end.npz": dict(sha256=KK.sha_file(d / "end.npz")),
                               "items/R1_TOY/state_R1.npz": dict(sha256=KK.sha_file(d / "state_R1.npz"))})
    CO.STOPS["R1_TOY"] = ("A24", KK.sha_file(d / "end.npz"), "toy")
    try:
        hrec, data = CO.load_stop("R1_TOY", root=root, summary=sm)
        ck("a stored-format toy stop read after its hashes are checked", hrec["ok"] and data is not None)
        reader = CO.Reader(pg, F, line, F.delta_X, float(F.delta_X(X0)), 20, (20, 25, 30, 40), work / "rd")
        (work / "rd").mkdir()
        rc = CO.continue_from(prob(), data["x"], data["st"]["r"], data["st"]["E_run_start"], work / "c.npz", 20,
                              reader)
        ha, hc = ra["state"]["history"], rc["state"]["history"]
        eq = all(_hist_fields(ha[20 + i]) | dict(step=0) == _hist_fields(hc[i]) | dict(step=0) for i in range(20))
        ck("  continued 20 steps: every step equal to the bit to the uninterrupted run's steps 21 to 40",
           eq and np.array_equal(ra["x"], rc["x"]))
        st_ = rc["state"]["o8"]
        ck("  the readouts at the stated steps 25, 30, 40 (local 5, 10, 20), the profiles saved",
           sorted(int(k_) for k_ in st_) == [5, 10, 20] and (work / "rd" / "profiles.npz").exists() and
           all(st_[k_]["s"] == 20 + int(k_) for k_ in st_))
        with open(d / "end.npz", "ab") as fh:
            fh.write(b"\0")
        hrec2, data2 = CO.load_stop("R1_TOY", root=root, summary=sm)
        ck("  a byte changed in the stop: refused", data2 is None and not hrec2["ok"])
    finally:
        del CO.STOPS["R1_TOY"]


def selftest_wall(ck):
    """(G4) on synthetic trails; the trail reader; the wall grid"""
    ck("(G4) a rise above both terms reads a rise", CO.rise_g4(0.71, 0.55, 0.545)["rise"])
    ck("(G4) a difference within twice the seed spread does not", not CO.rise_g4(0.58, 0.55, 0.535)["rise"])
    ck("(G4) a difference within 1e-2 Phi_8 does not", not CO.rise_g4(0.554, 0.55, 0.5499)["rise"])
    ck("(G4) a missing fall does not", not CO.rise_g4(None, 0.55, 0.5)["rise"])
    tr = [(1, -1.0), (2, -2.0), (5, -3.0)]
    ck("the trail read at a step between entries", CO.delta_at(tr, 4) == -2.0 and CO.delta_at(tr, 9) == -3.0)
    r12, q = CO.wall_grid()
    rA = HX.grid_r("A")
    ck("the wall grid: 768 nodes, grid A's to the bit inside 8, the last ratio 1.0169, 8 q^16 = 11.801",
       len(r12) == 768 and np.array_equal(r12[:751], rA) and abs(12.0 / r12[-2] - 1.0169) < 1e-4 and
       abs(r12[-2] - 11.801) < 1e-3, f"{q:.7f}")


def selftest_readers(ck):
    """the new readers on synthetic fields: (G2), O13, O14, the radius of half the change, O16, O18's record"""
    r = np.concatenate([[0.0], np.geomspace(1e-3, 5.0, 200)])
    X10 = HX.closed_X10(r, 0.02)
    line = KK.line_samples(X10, 12)
    pg = KK.PG(r, 12, CFG, line)
    D, P, want, A = planted_field(pg, line, 1234, shares_out=0.25)
    om = CO.omega_out(pg, D)
    due = float(np.sum(want[pg.r >= 0.9 * pg.r[-1]]))
    ck("(G2) the outer share on a planted field (201 nodes, N 12, seed 1234, share 0.25)", abs(om - due) <= 1e-10,
       f"{abs(om - due):.1e}")
    ck("  its failing input (the edge at 0.8 R_w) misses", abs(CO.omega_out(pg, D, edge=0.8) - due) > 1e-10)
    p = CO.o13(pg, line + D, line)["p"]
    ck("O13: p_k per ring as planted", float(np.max(np.abs(p - want))) <= 1e-10)
    o = CO.o13(pg, line + P, line)
    ck("O13: the eigenvalue profiles as planted (mean, largest deviation)",
       max(float(np.max(np.abs(o["mean3"] - A))), float(np.max(np.abs(o["max3"] - 1.5 * A))),
           float(np.max(np.abs(o["mean4"] + 0.5 * A)))) <= 1e-10)
    Dh = np.zeros_like(D)
    Dh[10] = 1.0
    Dh[40] = np.sqrt(pg.Gs[10] / pg.Gs[40])
    ck("the radius of half the change", CO.r_half(pg, Dh) == pg.r[10])
    rec = dict(word="CAP SPENT", checks_held_every=True, readouts=dict(o8=dict(f_top=1e-9, w_a=[0.0, 0.92],
                                                                              w_p=[0.07], m_bar=1.4), flags=[]),
               omega_out=1e-20, omega_out_300=1e-21, Phi=0.52, Phi_c=0.04, Phi_300=0.48, Delta_end=-0.52)
    ru = rung_of(rec)
    ck("O16 into the rule's record (Phi, Phi_c, Phi(300), w_3/2, w_0)", ru["Phi_c"] == 0.04 and ru["w32"] == 0.92 and
       ru["w0"] == 0.07)
    rec2 = dict(rec, word="ENDPOINT", sigma_vs_line=dict(diff=3e-6))
    rec3 = dict(rec, word="ENDPOINT", sigma_vs_line=dict(diff=3e-7))
    ck("O15 at an endpoint: |sigma - sigma_line| above 1e-6 names it STATIONARITY MISSED, below does not",
       rung_of(rec2)["stationarity_missed"] and not rung_of(rec3)["stationarity_missed"])


def selftest_rules(ck):
    """(G3) with each outcome and each missing clause, on planted sets other than C-20's; the words of sections 7, 10
    and 12 on synthetic records, with a record that must not reach each word"""
    for name, (rungs, wall, want) in synthetic_g3_cases(scale=0.37, w32=0.95, w0=0.03).items():
        oc, why = rule_g3(rungs, 1.0, wall=wall)
        ck(f"(G3) {name}", oc == want, oc)
    rg = synthetic_g3_cases(scale=0.37)["falls further: no further fall"][0]
    ck("(G3) failing input of C-20 (no clause on Phi_c) reads a stop with no further fall as FALLS FURTHER",
       rule_g3(rg, 1.0, no_phi_c=True)[0] == "FALLS FURTHER, NO ENDPOINT")
    good = {c_: dict(met=True) for c_ in GUARDS_P1 + GUARDS_P2 + ("C-26", "C-27", "C-28")}

    def runs_of(case, scale=0.37, vec_both=True):
        rungs, wall, want = synthetic_g3_cases(scale=scale)[case]
        runs = {}
        for vec in VECS:
            for res, ru in rungs.items():
                runs[f"C_R1_{res}_{vec}+"] = dict(word=ru["word"], checks_held_every=ru["held"], omega_out=ru["omega_out"],
                                                  omega_out_300=ru["omega_out_300"], Phi=ru["Phi"], Phi_c=ru["Phi_c"],
                                                  Phi_300=ru["Phi_300"], Delta_end=ru["Delta"],
                                                  readouts=dict(o8=dict(f_top=ru["f_top"], w_a=[0.0, ru["w32"]],
                                                                        w_p=[ru["w0"]], m_bar=ru["m_bar"]),
                                                                flags=ru["flags"]),
                                                  sigma_vs_line=dict(diff=0.0))
        return runs, wall
    E = 1.0
    runs, _ = runs_of("falls further")
    w = words_p1(runs, good, E, default_cut(), {}, {}, {})
    ck("section 7: FALLS FURTHER, NO ENDPOINT gives FALLS ON EVERY RUNG, 'no endpoint within the cap', NOT CONVERGED",
       w["kicks"]["dir"]["energy"]["word"] == "FALLS ON EVERY RUNG" and
       w["kicks"]["dir"]["energy"]["note"].startswith("no endpoint within the cap") and
       w["kicks"]["dir"]["end"]["word"] == "NOT CONVERGED" and w["choices"]["word"] == "NOT DECIDED")
    bad = dict(good)
    bad["C-16"] = dict(met=False)
    w = words_p1(runs, bad, E, default_cut(), {}, {}, {})
    ck("  a guarding control not met (C-16): NOT DECIDED (a record that must not reach the word)",
       w["kicks"]["time"]["energy"]["word"] == "NOT DECIDED" and "C-16" in w["kicks"]["time"]["energy"]["note"])
    w = words_p1(runs, good, E, default_cut(), {}, {}, dict(dir=True, time=True))
    ck("  the wall arm's carry not met: NOT DECIDED", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED")
    runs2 = dict(runs)
    runs2["C_R1_A36_dir+"] = dict(runs["C_R1_A36_dir+"], word="SAMPLING NOT HELD")
    w = words_p1(runs2, good, E, default_cut(), {}, {}, {})
    ck("  SAMPLING NOT HELD on a run the word needs: NOT DECIDED",
       w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED" and w["kicks"]["time"]["energy"]["word"] ==
       "FALLS ON EVERY RUNG")
    runs3 = dict(runs)
    runs3["C_R1_A24_dir+"] = dict(runs["C_R1_A24_dir+"], energy_rose=True)
    w = words_p1(runs3, good, E, default_cut(), {}, {}, {})
    ck("  ENERGY ROSE: NOT DECIDED", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED")
    runs, _ = runs_of("deformed line")
    w = words_p1(runs, good, E, default_cut(), {}, dict(dir="same", time="same"), {})
    ck("section 7: DEFORMED LINE with falls equal across the rungs: FALLS, resolved; the end needs the description",
       w["kicks"]["dir"]["energy"]["word"] == "FALLS" and w["kicks"]["dir"]["energy"]["note"].startswith("resolved")
       and w["kicks"]["dir"]["end"]["word"] in ("NOT RESOLVED IN THE GRID", "ANOTHER ENDPOINT"),
       w["kicks"]["dir"]["end"]["word"])
    ck("  against 2026-12-16: DEFORMED LINE differs", w["against"]["expectation_2026_12_16"]["dir"] == "differs")
    runs, _ = runs_of("moves to the grid's limit")
    w = words_p1(runs, good, E, default_cut(), {}, {}, {})
    ck("section 7: MOVES TO THE GRID'S LIMIT gives FALLS ON EVERY RUNG and the outcome as the end word; agrees with "
       "2026-12-16", w["kicks"]["dir"]["energy"]["word"] == "FALLS ON EVERY RUNG" and
       w["kicks"]["dir"]["end"]["word"] == "MOVES TO THE GRID'S LIMIT" and
       w["against"]["expectation_2026_12_16"]["dir"] == "agrees")
    runs, _ = runs_of("moves to the wall")
    w = words_p1(runs, good, E, default_cut(), dict(dir=dict(rise=True), time=dict(rise=False)), {}, {})
    ck("section 7: MOVES TO THE WALL with the rise on one kick only",
       w["kicks"]["dir"]["end"]["word"] == "MOVES TO THE WALL" and w["kicks"]["time"]["outcome"] == "NOT DECIDED")
    # section 10
    carries = {}
    p2runs = {}
    for kt in KTAGS:
        for res in RES4:
            carries[f"P2C_{res}_{kt}"] = dict(word=None, grid_condition=True, holds_at_3_2=dict(dir=False, time=True))
            for vec in VECS:
                p2runs[f"P2_{res}_{kt}_{vec}+"] = runs_of("falls further")[0][f"C_R1_{res}_{vec}+"] | dict(
                    Phi=0.35 - 0.1 * KTAGS.index(kt), Delta_end=-(0.35 - 0.1 * KTAGS.index(kt)))
    EK = {kt: {r_: 1.0 for r_ in RES4} for kt in KTAGS}
    w2 = words_p2(p2runs, carries, good, default_cut(), EK)
    ck("section 10: THE LINE HOLDS AT 3/2 on every rung gives NO FALL AT 3/2",
       w2["K1"]["time"]["outcome"] == "THE LINE HOLDS AT 3/2" and w2["K1"]["time"]["energy"]["word"] ==
       "NO FALL AT 3/2")
    ck("section 10: FALLS, NO ENDPOINT gives FALLS ON EVERY RUNG", w2["K2"]["dir"]["outcome"] == "FALLS, NO ENDPOINT"
       and w2["K2"]["dir"]["energy"]["word"] == "FALLS ON EVERY RUNG")
    ck("  against 2026-12-19 at c/c* = 1: a stop's fall above 0.1 E_line,K differs in the size",
       w2["against"]["dir"]["expectation_2026_12_19"]["size"] == "differs in the size")
    carries2 = {k_: dict(v_, holds_at_3_2=dict(dir=False, time=(k_.startswith("P2C_A24")))) for k_, v_ in carries.items()}
    w3 = words_p2(p2runs, carries2, good, default_cut(), EK)
    ck("section 10: a line that holds on some rungs only: NOT DECIDED", w3["K1"]["time"]["outcome"] == "NOT DECIDED")
    carries3 = dict(carries)
    carries3["P2C_A36_K1"] = dict(carries["P2C_A36_K1"], grid_condition=False)
    w4 = words_p2(p2runs, carries3, good, default_cut(), EK)
    ck("section 10: the grid condition missed at K1 on a rung: NOT DECIDED at every coefficient",
       all(w4[kt]["dir"]["energy"]["word"] == "NOT DECIDED" for kt in KTAGS))
    carries4 = dict(carries)
    carries4["P2C_A48_K2"] = dict(carries["P2C_A48_K2"], word="NOT SOLVED")
    w5 = words_p2(p2runs, carries4, good, default_cut(), EK)
    ck("section 10: NOT SOLVED at K2 on a rung: NOT DECIDED with it named",
       w5["K2"]["dir"]["energy"]["word"] == "NOT DECIDED" and "NOT SOLVED" in w5["K2"]["dir"]["energy"]["note"])
    cutb = default_cut()
    cutb["dropped"] = ["p2_B24"]
    w6 = words_p2({k_: v_ for k_, v_ in p2runs.items() if "B24" not in k_}, carries, good, cutb, EK)
    ck("section 10: with B24 cut, the outcome on the three angular rungs with its license",
       w6["K2"]["dir"]["outcome"] == "FALLS, NO ENDPOINT" and "radial rung not run" in (w6["K2"]["dir"]["license"] or ""))
    # part 2, endpoints on every rung along the ladder: the dated expectation of 2026-12-19
    p2e = {}
    for kt, ph in zip(KTAGS, (0.08, 0.05, 0.02)):
        for res in RES4:
            for vec in VECS:
                p2e[f"P2_{res}_{kt}_{vec}+"] = dict(runs_of("deformed line")[0][f"C_R1_{res}_{vec}+"], Phi=ph,
                                                     Delta_end=-ph)
    cz = {k_: dict(v_, holds_at_3_2=dict(dir=False, time=False)) for k_, v_ in carries.items()}
    w8 = words_p2(p2e, cz, good, default_cut(), EK)
    ck("section 10: endpoints along the ladder, falls 0.08 > 0.05 > 0.02: 'shrinks monotonically', 'below 0.1'",
       w8["K1"]["dir"]["outcome"] == "DEFORMED LINE" and
       w8["against"]["dir"]["expectation_2026_12_19"] == dict(order="shrinks monotonically", size="below 0.1") and
       w8["against"]["dir"]["expectation_2026_12_18"]["K2"] == "agrees")
    p2f = {k_: dict(v_, Phi=0.05, Delta_end=-0.05) for k_, v_ in p2e.items()}
    w9 = words_p2(p2f, cz, good, default_cut(), EK)
    ck("  equal falls along the ladder: 'differs in the order' (a record that must not reach the first reading)",
       w9["against"]["dir"]["expectation_2026_12_19"]["order"] == "differs in the order")
    # the end words with a description that agrees across the rungs, and the two spectator choices
    desc = dict(split=True, flags=[], sector="between", Sigma=2e-4, Sigma_start=1e-9, carrier="director-like",
                carrier_signs=[1, 1], A_ps=1e-4, tilt_max=1e-4, zero_radius=1e-7)
    rgs = {r_: dict(synthetic_g3_cases(scale=0.37)["deformed line"][0][r_], desc=dict(desc)) for r_ in RES4}
    ew = end_word("DEFORMED LINE", {}, rgs, RES4, [], False)
    ck("section 7, the end: SPLITS THE SPECTATOR PAIR (the amplitude decayed) with the route in the sentence",
       ew["word"] == "SPLITS THE SPECTATOR PAIR" and ew["note"].startswith("the pair-to-spectator amplitude decayed")
       and ROUTE_NOTE in ew["note"])
    rgs2 = {r_: dict(v_, desc=dict(desc, Sigma=1e-9)) for r_, v_ in rgs.items()}
    ck("  no split: ANOTHER ENDPOINT", end_word("A MINIMUM ON THE LADDER", {}, rgs2, RES4, [], False)["word"] ==
       "ANOTHER ENDPOINT")
    rgs3 = dict(rgs)
    rgs3["A36"] = dict(rgs["A36"], desc=dict(desc, sector="leaves its sector"))
    ck("  the description not agreeing: NOT RESOLVED IN THE GRID", end_word("DEFORMED LINE", {}, rgs3, RES4, [],
                                                                           False)["word"] == "NOT RESOLVED IN THE GRID")
    kk = dict(dir=dict(energy=dict(word="FALLS", note="resolved"), falls=dict(A24=0.5), e_Phi=1e-4),
              time=dict(energy=dict(word="FALLS", note="resolved"), falls=dict(A24=0.50005), e_Phi=1e-4))
    ck("the two choices: EQUAL within the spreads", choices_word(kk, dict(dir="same", time="same"), 1.0)["word"] ==
       "EQUAL")
    kk["time"]["falls"]["A24"] = 0.6
    ck("  DIFFERENT, the larger fall named", choices_word(kk, dict(dir="same", time="same"), 1.0) ==
       dict(word="DIFFERENT", note="the pair-to-time fall the larger"))
    ck("  NOT DECIDED where the second seed depends", choices_word(kk, dict(dir="depends", time="same"), 1.0)["word"]
       == "NOT DECIDED")
    # (G4) as the final process reads it: the last stated step both reached
    w12 = dict(word="CAP SPENT", dE_start=-1e-10, stated={"50": {}, "100": {}, "200": {}}, offset=300,
               trail75=[(300, -0.40)], at_300=dict(Phi=0.40, Delta=-0.40),
               route=dict(steps=200, history=[dict(step=k_, E=-0.4 - 0.001 * k_, accepted=True,
                                                   E_new=-0.4 - 0.001 * k_) for k_ in range(1, 201)]))
    w8_ = dict(w12, at_300=dict(Phi=0.40, Delta=-0.40), stated={"50": {}, "100": {}}, start=dict(dE_start=0.0),
               route=dict(steps=100, history=[dict(step=k_, E=-0.4 - 0.0002 * k_, accepted=True,
                                                    E_new=-0.4 - 0.0002 * k_) for k_ in range(1, 101)]))
    s2_ = dict(w8_, route=dict(steps=100, history=[dict(step=k_, E=-0.4 - 0.0001 * k_, accepted=True,
                                                       E_new=-0.4 - 0.0001 * k_) for k_ in range(1, 101)]))
    wr = wall_rise_of({"W12_dir+": w12, "C_R1_A24_dir+": w8_, "C_R1_A24_dir+_n7577": s2_}, "dir")
    ck("O17 and (G4) as read across the runs: s* = 400, the rise read there", wr["s_star"] == 400 and wr["rise"] and
       abs(wr["Phi_12"] - (0.5 - 1e-10)) < 1e-12, f"{wr.get('s_star')}, {wr.get('diff')}")
    # section 12
    items = dict(P3_separable=dict(word="READ", result=dict(words=P3.words_separable(False, ["elsewhere"], {}, {}))),
                 P3_minor=dict(word="READ", result=dict(words=dict(word="KEEPS THE TREND"))),
                 P3_kinetic=dict(word="READ", result=dict(dir=dict(words=P3.words_kinetic(2.0, 3.0, True, [])),
                                                         time=dict(words=P3.words_kinetic(-2.0, 3.0, False,
                                                                                          ["(ii)"])))))
    w7 = words_p3(items, good, default_cut())
    ck("section 12: the three words passed through with their guards",
       w7["minor"]["word"] == "KEEPS THE TREND" and w7["kinetic"]["dir"]["word"] == "POSITIVE" and
       w7["kinetic"]["time"]["word"] == "NEGATIVE" and "not met" in w7["kinetic"]["time"]["note"])
    mk = dict(grids={g: {str(f): dict(blocks={"1.5": dict(ratios=[1.002, 0.999], count_below=4)}) for f in LADDER}
                     for g in ("A", "B")})
    ck("the minor-block words: KEEPS THE TREND within 1e-2", P3.words_minor(mk)["word"] == "KEEPS THE TREND")
    mk["grids"]["B"]["0.3"]["blocks"]["1.5"]["ratios"] = [1.03, 1.0]
    ck("  one ratio off by 3e-2: CHANGES THE TREND", P3.words_minor(mk)["word"] == "CHANGES THE TREND")
    for g in ("A", "B"):
        mk["grids"][g]["1.0"]["blocks"]["1.5"]["count_below"] = 0
    ck("  no value below -1e-5 at K_mb,* on both grids: REMOVES THE TREND", P3.words_minor(mk)["word"] ==
       "REMOVES THE TREND")
    bad3 = dict(good)
    bad3["C-28"] = dict(met=False)
    ck("  C-28 not met withholds the kinetic word", words_p3(items, bad3, default_cut())["kinetic"]["word"] ==
       "NOT DECIDED")


def selftest_reads(ck):
    """part 3's three reads on toys: the separable reduction, its closure against the read's block, the pin alone,
    the stored-gap readers on synthetic gaps, the minor-block term, the kinetic form"""
    cfg = HX.key_cfg("EC-d0.01")
    cfg = dict(cfg)
    cfg["delta"] = 0.02
    r = np.concatenate([[0.0], np.geomspace(1e-5, 8.0, 260)])
    X10 = HX.closed_X10(r, 0.02)
    hs = HX.local_hessians(X10, r, cfg)
    for nu in (1.5, 3.5):
        bm = HX.block_matrices(hs, r, KK.ANTI, nu, True)
        v_read = P3.lowest_values(bm, 1)[0][0]["value"]
        v_cl = P3.closure_values(r, X10, cfg, (nu,))[str(nu)]
        ck(f"(G11) the closure (symbols, an assembly of its own) against the read's block, toy delta 0.02, nu {nu}",
           abs(v_cl / v_read - 1) <= 1e-6, f"{v_cl:.9f} {v_read:.9f}")
    v_bad = P3.closure_values(r, X10, cfg, (1.5,), drop_corot=True)["1.5"]
    ck("  its failing input (the co-rotation dropped) misses", v_bad is None or abs(v_bad / v_read - 1) > 1e-6)
    cfg0 = dict(cfg)
    cfg0["kappa"] = 0.0
    rng = np.random.default_rng(4141)
    za = max(float(np.max(np.abs(np.concatenate([m_.ravel() for m_ in P3.coefficient_mats(
        *rng.uniform(0, 0.01, 2), rng.normal(), rng.normal(), rng.uniform(0.01, 3), 2.5, cfg0)[:2]]))))
        for _ in range(10))
    ck("(G11) on the pin alone: alpha = gamma = 0 as an identity", za == 0.0)
    sp_ = P3.separable(r, X10, 1.5, cfg, P3.structures()[("time", "l = nu - 1/2")])
    ck("(G11) alpha, gamma, beta and the residual by radius printed", len(sp_["residual"]) == 6 * (len(r) - 1),
       f"alpha max {np.max(sp_['alpha']):.2e}, residual max {np.max(np.abs(sp_['residual'])):.2e}")
    gx = P3.grid_extrapolate(1.6e-5, 4e-6, 1e-6)
    ck("(ii) the grid extrapolation of synthetic gaps falling fourfold: order 2, the limit 0",
       abs(gx["p"] - 2.0) < 1e-12 and abs(gx["g_inf"]) < 1e-18)
    sf = P3.split_fit([0.03, 0.01, 0.003], [9e-6, 1e-6, 9e-8])
    ck("(ii) a power over the splits: q = 2", abs(sf["q"] - 2.0) < 1e-10 and sf["at_zero"] == 0.0)
    rho = np.geomspace(1e-4, 8.0, 400)
    places = {}
    for name, prof in (("core", np.where(rho < 0.1, 1e-3, 0.0)), ("wall", np.where(rho > 7.5, 1e-4, 0.0)),
                       ("nowhere", 1e-9 * np.ones_like(rho)), ("elsewhere", 1e-4 / rho ** 2)):
        places[name] = P3.residual_place(prof, rho, 0.3, 8.0)["place"]
    ck("(i) the place where the residual fails: the core, the wall, nowhere, elsewhere (planted profiles)",
       places == dict(core="the core", wall="the wall", nowhere="nowhere", elsewhere="elsewhere"), str(places))
    ck("  the limit it names: the core the split to zero, the wall the wall to infinity, else none",
       P3.limit_of_places(["the core"] * 3) == "the split to zero" and P3.limit_of_places(["the wall"]) ==
       "the wall to infinity" and P3.limit_of_places(["elsewhere"]) == "none" and
       P3.limit_of_places(["the core", "elsewhere"]) == "none")
    sfs = P3.split_fit([0.03, 0.01, 0.003], [9e-6, -1e-6, 9e-8])
    ck("(ii) a change of sign over the splits gives no power", sfs["q"] is None)
    rows = {"x": dict(grid=dict(g_inf=3e-6, step=1e-7))}
    rows0 = {"x": dict(grid=dict(g_inf=1e-9, step=1e-7))}
    ws = P3.words_separable(False, ["the core"] * 3, rows, {"1.5": dict(at_zero=0.0)})
    ck("the word of the first read at the grid alone: NOT EXACT; the split to zero a print",
       ws["word"] == "NOT EXACT" and ws["prints"]["split_to_zero"]["word"] == "EXACT IN THE LIMIT" and
       ws["prints"]["wall_to_infinity"]["word"] == "not readable" and "split_to_zero" not in ws)
    ck("  the residual nowhere and the gaps within the step: EXACT IN THE LIMIT at the grid alone",
       P3.words_separable(False, ["nowhere"] * 3, rows0, {})["word"] == "EXACT IN THE LIMIT")
    ck("  the gaps within the step but the residual failing in the core: NOT EXACT (both parts needed)",
       P3.words_separable(False, ["the core"] * 3, rows0, {})["word"] == "NOT EXACT")
    ck("  AN IDENTITY when the reduction is the identity", P3.words_separable(True, ["nowhere"], rows, {})["word"] ==
       "AN IDENTITY")
    cfgz = dict(HX.key_cfg("EC-d0.01"))
    cfgz["delta"] = 0.02
    toyl = {}
    for g, n_ in (("A", 160), ("B", 320)):
        rr = np.concatenate([[0.0], np.geomspace(1e-5, 8.0, n_)])
        sz = PL.solve_line(rr, HX.closed_X10(rr, 0.02), cfgz, 0.0)
        toyl[g] = (rr, sz["X10"])
    mb = P3.minor_block_read(nus=(1.5, 5.5), lines=toyl, cfg=cfgz)
    ck("(G12) the read's code path on toy lines (160 and 320 radii, delta 0.02): solves, blocks, a word",
       mb["words"]["word"] in ("KEEPS THE TREND", "REMOVES THE TREND", "CHANGES THE TREND"),
       f"{mb['words']['word']}; K_mb,* {mb['coefficient']['K_star']:.3e}")
    rt = np.concatenate([[0.0], np.geomspace(1e-2, 2.0, 18)])
    pg = KK.PG(rt, 12, CFG, KK.line_samples(np.zeros((len(rt), 10)), 12))
    Y = np.zeros((len(rt), 12, 10))
    Y[1:-1, :, 6:] = np.random.default_rng(31).standard_normal((len(rt) - 2, 12, 4))
    ck("(G12) on pair-to-spectator content only: Q_mb reads 0, Q does not; Pi = identity does not",
       abs(PL.q_samples(_PgView(pg), Y, gm=PL.GM_PI)) <= 1e-14 and abs(PL.q_samples(_PgView(pg), Y)) > 0 and
       abs(PL.q_samples(_PgView(pg), Y, gm=PL.gram(np.eye(4)))) > 0)
    ck("(G12) on a toy line in the pair block: Q_mb = Q", abs(PL.q1(r, X10, PL.GM_PI) / PL.q1(r, X10) - 1) <= 1e-14)
    okk = True
    for _ in range(10):
        G = [0.5 * (g_ + g_.T) for g_ in rng.normal(size=(2, 4, 4))]
        V = rng.normal(size=(4, 4))
        V = 0.5 * (V + V.T)
        okk = okk and abs(float(P3.point_T(V, G)) - 0.5 * float(np.sum(V * P3.k_apply(V, G)))) <= 1e-12 * \
            max(1.0, abs(float(P3.point_T(V, G))))
    ck("(G13) the point form against the registry's k_apply (seed 4141)", okk)
    ck("(G13) T[eta] = 0", abs(float(P3.point_T(P3.ETA, G))) <= 1e-14)
    g_ = np.zeros((4, 4))
    g_[1:3, 1:3] = [[0.3, 0.1], [0.1, -0.2]]
    Vt, Vd = np.zeros((4, 4)), np.zeros((4, 4))
    Vt[0, 1] = Vt[1, 0] = 0.7
    Vd[3, 2] = Vd[2, 3] = 0.4
    Tt, Td, Ts = (float(P3.point_T(V_, [g_])) for V_ in (Vt, Vd, Vt + Vd))
    ck("(G14) on a pair-block gradient: the time kind negative, the director kind positive, no cross term",
       Tt < 0 < Td and abs(Ts - Tt - Td) <= 1e-15)
    ck("  the Frobenius contraction reads both nonnegative", float(P3.point_T(Vt, [g_], frob=True)) >= 0)
    r2, X2, line2, pg2, F2 = _toy(N=6, nr=16, rmin=1e-2, R=2.0, delta=0.03)
    Z = np.zeros((pg2.Nr, 4), complex)
    prof = np.exp(-0.5 * (np.log(np.maximum(r2, 1e-300)) - np.log(0.1)) ** 2) * (r2 > 0)
    prof[-1] = 0.0
    Zt, Zd = Z.copy(), Z.copy()
    Zt[:, 2], Zt[:, 3] = prof, 1j * prof
    Zd[:, 0], Zd[:, 1] = prof, 1j * prof
    kr = P3.kinetic_read(pg2, line2, dict(dir=KK.kick_field(pg2, Zd), time=KK.kick_field(pg2, Zt)),
                         dict(dir=0.0, time=0.0))
    ck("(G13) on a toy background with toy velocities: NEGATIVE for the time kind, POSITIVE for the director kind, "
       "the premises read", kr["time"]["words"]["word"] == "NEGATIVE" and kr["dir"]["words"]["word"] == "POSITIVE" and
       kr["dir"]["premise_i"] <= 1e-12 and abs(kr["cross"]) <= 1e-12 * abs(kr["dir"]["T"]),
       f"{kr['time']['ratio']:.3f} {kr['dir']['ratio']:.3f}")


def selftest_launcher(ck, work):
    """the memory rule and the pool on dummy jobs (prerequisites, slots, the memory sum, a code fault stops the
    launching); the simulation"""
    work = Path(work)
    py = sys.executable

    def job(jid, sec, dec, after=(), rc=0):
        return dict(id=jid, kind="dummy", res=None, after=list(after), declared=float(dec), sec=sec, rc=rc)
    jobs = [job("a", 1.0, 6.0), job("b", 0.5, 6.0), job("c", 0.3, 2.0, ["a"]), job("d", 0.3, 1.0), job("e", 0.2, 1.0,
                                                                                                      ["c", "b"])]
    times = {}

    def launch(j):
        (work / j["id"]).mkdir(parents=True, exist_ok=True)
        code = (f"import time, json; t0 = time.time(); time.sleep({j['sec']}); "
                f"open('{work / j['id'] / 'r.json'}', 'w').write(json.dumps(dict(t0=t0, t1=time.time(), "
                f"word='ok', final=True))); raise SystemExit({j['rc']})")
        return [py, "-I", "-c", code], dict(os.environ), str(work / j["id"] / "log.txt")

    def result_of(jid):
        r_ = read_json_safe(work / jid / "r.json")
        if r_ is not None:
            times[jid] = r_
        return r_
    faults, ns, pool, sp = run_pool77(jobs, launch, result_of, slots=2, mem=10.0, poll=0.05, log=lambda s: None)
    ok_pre = all(times[a_]["t1"] <= times[j["id"]]["t0"] for j in jobs for a_ in j["after"])
    ck("the pool on dummy jobs: every prerequisite ended before its job started", ok_pre and not faults)
    ck("  at most 2 at once (the test's slots), the memory sum never above 10 (the test's rule)",
       pool.peak_n <= 2 and pool.peak_used <= 10.0, f"{pool.peak_n}, {pool.peak_used}")
    times.clear()
    jobs2 = [job("f", 0.2, 1.0, rc=3), job("g", 0.4, 1.0), job("h", 0.2, 1.0, ["f"])]
    for j in jobs2:
        shutil.rmtree(work / j["id"], ignore_errors=True)
    faults, ns, pool, sp = run_pool77(jobs2, launch, result_of, slots=1, mem=10.0, poll=0.05, log=lambda s: None)
    ck("  a job that ends with a fault stops the launching; the rest is not started", [f_["id"] for f_ in faults] ==
       ["f"] and set(ns) == {"g", "h"})
    secs = {j["id"]: j["sec"] for j in jobs}
    t = simulate77(jobs, secs, slots=2, mem=10.0)
    ck("the simulation of the same schedule (hand-computed 1.7)", abs(t - 1.7) < 1e-12, f"{t}")
    J = job_list(default_cut())
    ids = [j["id"] for j in J]
    ck("the job list: 40 runs, 6 solves, 12 carries, the wall's line, part 3's three items",
       sum(j["kind"] in ("cont", "kick", "wall") for j in J) == 40 and sum(j["kind"] == "solve" for j in J) == 6 and
       sum(j["kind"] == "carry" for j in J) == 12 and "W12_line" in ids and
       sum(j["kind"] == "p3" for j in J) == 3, f"{len(J)} jobs")
    ck("  in section 15's order: the solves first, the A48 continuations, part 2's A48 chain, part 3 last",
       ids[:6] == [f"S2_{g}_{k}" for g in "AB" for k in KTAGS] and ids[6:8] == ["C_R1_A48_dir+", "C_R1_A48_time+"]
       and ids[8] == "P2C_A48_K1" and ids[-3:] == ["P3_separable", "P3_minor", "P3_kinetic"])
    ck("  four banded arrays declared per run (A48: 4 x 948 x 355036)", job_of("C_R1_A48_dir+")["declared"] ==
       4.0 * 948 * 355036)


def selftest_cut(ck):
    """the cut order on synthetic projections: each step, the skip of a step that does not lower the total"""
    def mk(base_slow, base_total, effect):
        def proj(c):
            slow = base_slow - (100.0 if c["cont_cap"] <= 800 else 0.0) * 0 + \
                {1000: 0.0, 800: -6.0, 600: -12.0}[int(c["cont_cap"])]
            tot = base_total
            for d_ in c["dropped"]:
                tot -= effect.get(d_, 0.0)
            if c["p2_cap"] == 200:
                tot -= effect.get("p2_cap", 0.0)
            tot += {1000: 0.0, 800: -effect.get("cap800", 0.0), 600: -effect.get("cap600", 0.0)}[int(c["cont_cap"])]
            return dict(slowest_h=slow, total_h=tot, projection_h=max(slow, tot))
        return proj
    c = cut_order77(None, proj=mk(25.0, 29.0, {}))
    ck("the cut order: under 30 hours nothing is cut", not c["steps"] and c["go"])
    c = cut_order77(None, proj=mk(33.0, 20.0, {}))
    ck("  the slowest chain above 30: (A) the continuation's cap to 800", c["cont_cap"] == 800 and
       c["steps"][0].startswith("(A)"))
    c = cut_order77(None, proj=mk(40.0, 20.0, {}))
    ck("  far above: (A) and (B), the cap 600", c["cont_cap"] == 600 and len(c["steps"]) == 2)
    eff = dict(second_sign=0.5, n0=0.0, p2_B24=2.0, part3=0.4)
    c = cut_order77(None, proj=mk(25.0, 32.5, eff))
    ck("  the total above 30: (1) applied, (2) skipped (it does not lower the total), (3) applied, then stop",
       c["dropped"] == ["second_sign", "p2_B24"] and any(s_.startswith("(2)") for s_ in c["skipped"]) and
       c["go"], f"{c['dropped']}")
    c = cut_order77(None, proj=mk(25.0, 70.0, dict(second_sign=1, n0=1, p2_B24=1, part3=1, p2_cap=1, cap800=1,
                                                   cap600=2, part2=1)))
    ck("  past 48 hours with the list spent: the go does not start, every step taken in order",
       not c["go"] and "part2" in c["dropped"] and [s_[:3] for s_ in c["steps"]] ==
       ["(1)", "(2)", "(3)", "(4)", "(5)", "(6)", "(6)", "(7)"], f"{[s_[:3] for s_ in c['steps']]}")


def selftest_refusals(ck, work):
    """the driver's refusals: a changed script (the frozen set's own check and the tracked file against it), a stored
    file whose hash differs (C-17's refusal is in the continuation part), a record of another identity"""
    work = Path(work)
    src, fz = work / "src", work / "scripts_frozen"
    src.mkdir()
    fz.mkdir()
    (src / "a.py").write_text("x = 1\n")
    shutil.copy2(src / "a.py", fz / "a.py")
    hs = {"a.py": _sha(fz / "a.py")}
    (fz / "hashes.json").write_text(json.dumps(dict(hashes=hs)))
    (fz / "IDENTITY.txt").write_text(identity_of(hs) + "\n")
    ck("the frozen set's check holds on an unchanged set", verify_frozen(fz) == [])
    (fz / "a.py").write_text("x = 2\n")
    ck("  a frozen copy changed after the freeze: refused", bool(verify_frozen(fz)))
    (src / "a.py").write_text("x = 3\n")
    ck("  a tracked script changed after the freeze: detected against the frozen hash", _sha(src / "a.py") != hs["a.py"])
    (work / "items" / "x").mkdir(parents=True)
    write_json(work / "items" / "x" / "result.json", dict(identity="another"), stamp=False)
    ck("  a record of another identity: listed", bool(foreign_records(work, IDENTITY)))
    if (KDIR / "scripts_frozen" / "hashes.json").exists():
        tmp = work / "tracked"
        tmp.mkdir()
        for nm in json.loads((KDIR / "scripts_frozen" / "hashes.json").read_text())["hashes"]:
            shutil.copy2(KDIR / "scripts_frozen" / nm, tmp / nm)
        w0 = [w_ for w_ in refusals(KDIR, src=tmp) if "records of another" not in w_]
        ck("the launcher's refusals on this frozen copy with its own scripts as the source: none", w0 == [],
           "; ".join(w0))
        with open(tmp / "m5_77_plain.py", "a") as fh:
            fh.write("\n")
        w1 = refusals(KDIR, src=tmp)
        ck("  a script changed after the freeze: refused", any("m5_77_plain.py changed after the freeze" in w_
                                                                 for w_ in w1))


def _toy_end(r, X10, cfg):
    """an end file as the read stores one, for a toy line: its lowest values at 3/2 with their contents"""
    hs = HX.local_hessians(X10, r, cfg)
    bm = HX.block_matrices(hs, r, KK.ANTI, KK.NU, True)
    rho09 = CO.rho09_of(r, X10)
    vals = []
    for v in P3.lowest_values(bm, 4, lo=-1e4)[0]:
        z = HX.inverse_vector(bm, v["value"], seed=KK.SEED_V)
        vals.append(dict(k=v["k"], value=v["value"], content=HX.vector_content(bm, z, rho09)))
    hsE = HX.local_hessians(X10, r, cfg, sel=HX.SEL_NONE, order=1)
    return {"blocks": {"h3": {"values": {"below": vals}}}, "rho_0.9": rho09,
            "continuation": {"E_continued": HX.energy_G(r, hsE["e"])[0]}}


def selftest_jobs(ck, work):
    """the jobs of the pool on toys, end to end through their own functions (no stored line: grid A and B replaced by
    toy grids of 40 and 60 radii with the key's line solved on them, M5.75's run folder by a toy one): a stop
    continued, the wall's line and one wall run, part 2's solve, carry and kick, the final process's words"""
    work = Path(work)
    keep = dict(grid_r=HX.grid_r, load_line=KK.load_line, summary=CO.summary75, stops=dict(CO.STOPS),
                wall_grid=CO.wall_grid)
    toys = {}
    for g, n_ in (("A", 40), ("B", 60)):
        rr = np.concatenate([[0.0], np.geomspace(1e-4, 8.0, n_)])
        sz = PL.solve_line(rr, HX.closed_X10(rr, 0.03), CFG, 0.0)
        toys[g] = dict(r=rr, X10=sz["X10"], end=_toy_end(rr, sz["X10"], CFG))
    try:
        HX.grid_r = lambda g, R=8.0: toys[g]["r"].copy()
        KK.load_line = lambda g: dict(dir=f"toy_{g}", end=toys[g]["end"], sha="toy", sha_due="toy", ok=True,
                                      r=toys[g]["r"].copy(), X10=toys[g]["X10"].copy())
        # the wall grid's rule (16 nodes at grid A's ratio, tested on grid A in the part 'wall') does not fit a toy
        # of 40 radii: three nodes to 12 in its place
        CO.wall_grid = lambda: (np.concatenate([toys["A"]["r"], [9.0, 10.4, 12.0]]), 1.0)
        kd = work / "K"
        (kd / "items").mkdir(parents=True)
        root = work / "m575"
        car = RUN75.carry("A24", root / "carry")
        write_json(root / "items" / "carry_A24.json", car)
        ck("jobs on toys: M5.75's carry on the toy A24 (the continuation's source)", car.get("vectors") is not None,
           f"missed {car.get('missed')}")
        rid = "R1_A24_dir+"
        spec = RUN75.spec_of(rid)
        st = RUN75.start_of(spec, root)
        prob = RUN75.RecordProblem(st["F"], st["Mb"], st["x_line"], st["nu0"], st["w"])
        d = root / "items" / rid
        d.mkdir(parents=True)
        res = DS.trust_region(prob, st["pg"].pack(st["X0"]), d / "state_R1.npz", cap=4)
        Xe = st["pg"].unpack(res["x"])
        save_npz(d / "end.npz", X=Xe, X0=st["X0"])
        o8 = RUN75.o8(st["pg"], Xe, st["line"])
        write_json(d / "result.json", dict(dE_start=st["F"].delta_X(st["X0"]), Delta_end=st["F"].delta_X(Xe),
                                           word="CAP SPENT", readouts=dict(o8=o8), checks_held_every=True))
        sm = dict(datasets_sha256={f"items/{rid}/end.npz": dict(sha256=KK.sha_file(d / "end.npz")),
                                   f"items/{rid}/state_R1.npz": dict(sha256=KK.sha_file(d / "state_R1.npz")),
                                   "carry/vectors_A24.npz": dict(sha256=KK.sha_file(root / "carry" /
                                                                                  "vectors_A24.npz"))})
        CO.summary75 = lambda: sm
        CO.STOPS[rid] = ("A24", KK.sha_file(d / "end.npz"), "record")
        rc = CO.run_continuation("C_" + rid, kd / "items" / ("C_" + rid), kd, cap_total=306, steps=(300, 302, 306),
                                 root=root)
        ck("  a toy stop continued 6 steps: a final record, its stated readouts and its end readouts",
           rc.get("final") and not rc.get("code_fault") and rc.get("readouts") is not None and
           sorted(int(k_) for k_ in (rc.get("stated") or {})) == [2, 6],
           f"{rc.get('word')} {rc.get('error')}")
        wl = CO.wall_line_job(kd / "items" / "W12_line", kd)
        ck("  the wall's line on the toy (the read's continuation, its carry)", wl.get("final") and
           not wl.get("code_fault"), f"{wl.get('word')} {wl.get('error') or ''} {wl.get('reason') or ''}")
        if wl.get("word") is None:
            rw = CO.run_wall("W12_dir+", kd / "items" / "W12_dir+", kd, cap_total=6, steps1=(2, 3), steps2=(3, 5, 6),
                             root=root, cap1=3)
            ck("  one wall run in its two stages (3 + 3 steps)", rw.get("final") and not rw.get("code_fault"),
               f"{rw.get('word')} {rw.get('error') or ''}")
        write_json(kd / "items" / "coefficients.json", dict(A=dict(K=[2e-4, 6e-4, 2e-3]), B=dict(K=[2e-4, 6e-4, 2e-3])))
        cutt = default_cut()
        cutt["p2_cap"] = 3
        write_json(kd / "items" / "cut.json", cutt)
        sj = solve_job("S2_A_K1", kd / "items" / "S2_A_K1", kd)
        ck("  part 2's solve on the toy grid A (a24 read)", sj.get("word") == "SOLVED" and sj.get("a24") is not None,
           f"{sj.get('word')} {sj.get('error') or ''}")
        cj = carry_job("P2C_A24_K1", kd / "items" / "P2C_A24_K1", kd)
        ck("  part 2's carry on the toy A24 ((G5), (G8), (G9), (G10) read)", cj.get("final") and not cj.get("code_fault")
           and cj.get("checks") is not None, f"{cj.get('word')} {cj.get('error') or ''}")
        if cj.get("word") is None:
            kj = CO.run_term_kick("P2_A24_K1_dir+", kd / "items" / "P2_A24_K1_dir+", kd, "A24", "A", 2e-4, "K1", "dir",
                                  cap=3, steps=(1, 3))
            ck("  part 2's kick on the toy A24 (3 steps with Delta_K)", kj.get("final") and not kj.get("code_fault"),
               f"{kj.get('word')} {kj.get('error') or ''}")
        write_json(kd / "items" / "controls_state.json", dict(controls={c_: dict(met=True) for c_ in
                                                                         CONTROLS + REPRO + ("C-29",)}))
        fr = final77(kd)
        ck("  the final process on the toy folder: words written, no code fault", not fr.get("code_fault") and
           fr.get("part1") is not None and fr.get("part2") is not None, f"{fr.get('error') or ''}")
    finally:
        HX.grid_r, KK.load_line, CO.summary75 = keep["grid_r"], keep["load_line"], keep["summary"]
        CO.wall_grid = keep["wall_grid"]
        CO.STOPS.clear()
        CO.STOPS.update(keep["stops"])


def _runs_p1(rungs, desc=None):
    runs = {}
    for vec in VECS:
        for res, ru in rungs.items():
            m = dict(desc or dict(sector="between", Sigma=2e-4, carrier="director-like", carrier_signs=[1, 1],
                                  A_ps=1e-4, tilt_max=1e-4, zero_radius=1e-7))
            runs[f"C_R1_{res}_{vec}+"] = dict(word=ru["word"], checks_held_every=ru["held"], omega_out=ru["omega_out"],
                                              omega_out_300=ru["omega_out_300"], Phi=ru["Phi"], Phi_c=ru["Phi_c"],
                                              Phi_300=ru["Phi_300"], Delta_end=ru["Delta"], sigma_vs_line=dict(diff=0.0),
                                              readouts=dict(o8=dict(f_top=ru["f_top"], w_a=[0.0, ru["w32"]],
                                                                    w_p=[ru["w0"]], m_bar=ru["m_bar"]),
                                                            flags=ru["flags"], m574_readouts=m))
    return runs


def selftest_rules_b(ck, work):
    """the split, the statements, failed counts, (G12), the wall comparison, the start checks, the guards, the pool, the
    cut order, the serial lock, the tries, the retry, the durations and the listing, on planted records and toys"""
    work = Path(work)
    good = {c_: dict(met=True) for c_ in GUARDS_P1 + GUARDS_P2 + ("C-26", "C-27", "C-28")}
    rg = synthetic_g3_cases(scale=0.37)["deformed line"][0]
    runs = _runs_p1(rg)
    s_split = {f"{r_}_{v_}": 1e-9 for r_ in RES4 for v_ in VECS}
    w = words_p1(runs, good, 1.0, default_cut(), {}, dict(dir="same", time="same"), {}, s_split)
    ck("section 7: endpoints with a split agreeing on the four rungs: SPLITS THE SPECTATOR PAIR", w["kicks"]["dir"]["end"]["word"] == "SPLITS THE SPECTATOR PAIR",
       w["kicks"]["dir"]["end"]["word"])
    w = words_p1(runs, good, 1.0, default_cut(), {}, dict(dir="same", time="same"), {},
                 {k_: 1e-3 for k_ in s_split})
    ck("  no split (Sigma below 10 Sigma_start): ANOTHER ENDPOINT", w["kicks"]["dir"]["end"]["word"] == "ANOTHER ENDPOINT")
    w = words_p1(runs, good, 1.0, default_cut(), {}, dict(dir="same", time="same"), {}, {})
    ck("  Sigma_start missing: NOT RESOLVED IN THE GRID (the split not read)",
       w["kicks"]["dir"]["end"]["word"] == "NOT RESOLVED IN THE GRID")
    carries = {f"P2C_{r_}_{k_}": dict(word=None, grid_condition=True, holds_at_3_2=dict(dir=False, time=False))
               for r_ in RES4 for k_ in KTAGS}
    p2 = {}
    for kt, ph in zip(KTAGS, (0.08, 0.05, 0.02)):
        for res in RES4:
            for vec in VECS:
                p2[f"P2_{res}_{kt}_{vec}+"] = dict(runs[f"C_R1_{res}_{vec}+"], Phi=ph, Delta_end=-ph)
    EK = {kt: {r_: 1.0 for r_ in RES4} for kt in KTAGS}
    w2 = words_p2(p2, carries, good, default_cut(), EK, {f"{r_}_{k_}_{v_}": 1e-9 for r_ in RES4 for k_ in KTAGS
                                                        for v_ in VECS})
    ck("section 10: the split read from part 2's own kicks: SPLITS THE SPECTATOR PAIR at K1",
       w2["K1"]["dir"]["end"]["word"] == "SPLITS THE SPECTATOR PAIR")
    # the statements beside the author's expectations gated by the energy word
    bad = {c_: dict(met=False) for c_ in good}
    rm = synthetic_g3_cases(scale=0.37)["moves to the grid's limit"][0]
    w = words_p1(_runs_p1(rm), bad, 1.0, default_cut(), {}, {}, {})
    ck("a guarding control not met: no statement against 2026-12-16",
       w["against"]["expectation_2026_12_16"]["dir"] == "no statement")
    w2b = words_p2(p2, carries, bad, default_cut(), EK, {})
    ck("  part 2: no statement against 2026-12-18 and 2026-12-19 with every energy word NOT DECIDED",
       all(v_ == "no statement" for v_ in w2b["against"]["dir"]["expectation_2026_12_18"].values()) and
       w2b["against"]["dir"]["expectation_2026_12_19"] == dict(order="no statement", size="no statement"))
    # a failed count or bisection is never a line that holds
    cfg = HX.RD.cfg70("E", 0.02, 0.051, "A2", 10)
    rr = np.concatenate([[0.0], np.geomspace(1e-5, 8.0, 120)])
    sl = PL.solve_line(rr, HX.closed_X10(rr, 0.02), cfg, 0.0)
    keepb, keepc = HX.bisect_value, HX._count
    try:
        HX.bisect_value = lambda bm, kk, *a, **k: (None, 0, "not settled (planted)") if kk == 1 else keepb(bm, kk, *a,
                                                                                                           **k)
        bv = CO.block_vectors(rr, sl["X10"], cfg)
        ck("a bisection not settled: the block failed, no vector picked", bool(bv["failed"]) and not bv["pick"], "; ".join(bv["failed"]))
        HX.bisect_value = keepb
        HX._count = lambda D, C, G, s, sc: (lambda c_: (c_[0], True, c_[2]))(keepc(D, C, G, s, sc))
        bv2 = CO.block_vectors(rr, sl["X10"], cfg)
        ck("  a singular pivot in the count: the block failed", bool(bv2["failed"]))
    finally:
        HX.bisect_value, HX._count = keepb, keepc
    bv3 = CO.block_vectors(rr, sl["X10"], cfg)
    ck("  the same block unpatched: read", not bv3["failed"] and bool(bv3["pick"]))
    # (G12): the count at -1e-5, failures NOT DECIDED
    mk = dict(grids={g: {str(f): dict(blocks={"1.5": dict(ratios=[0.5, 0.4], count_below=0, count_below_1e6=2,
                                                            failed=[])}) for f in P3.LADDER_MB} for g in ("A", "B")})
    ck("(G12): values only in (-1e-5, -1e-6]: REMOVES THE TREND",
       P3.words_minor(mk)["word"] == "REMOVES THE TREND")
    mk["grids"]["A"]["0.3"]["blocks"]["1.5"]["failed"] = ["a singular pivot"]
    ck("  a failed count or bisection: NOT DECIDED", P3.words_minor(mk)["word"] == "NOT DECIDED")
    # the wall comparison on trails: an endpoint in the wall arm's first stage
    w12 = dict(word="ENDPOINT", dE_start=0.0, offset=0, trail75=[(k_, -0.001 * k_) for k_ in range(1, 121)],
               route=dict(steps=120, history=[dict(step=k_, E=-0.001 * k_, accepted=True, E_new=-0.001 * k_)
                                               for k_ in range(1, 121)]), stated={})
    w8 = dict(word="CAP SPENT", offset=300, start=dict(dE_start=0.0), trail75=[(k_, -0.0005 * k_) for k_ in
                                                                                range(1, 301)],
              stated={"50": {}}, route=dict(steps=100, history=[dict(step=k_, E=-0.15 - 1e-5 * k_, accepted=True,
                                                                      E_new=-0.15 - 1e-5 * k_) for k_ in range(1, 101)]))
    s2 = dict(w8, trail75=[(k_, -0.00049 * k_) for k_ in range(1, 301)])
    wr = wall_rise_of({"W12_dir+": w12, "C_R1_A24_dir+": w8, "C_R1_A24_dir+_n7577": s2}, "dir")
    ck("an endpoint of the wall-12 run at step 120 of its first stage: s* = 120, Phi_8 read at "
       "120", wr.get("s_star") == 120 and abs(wr["Phi_8"] - 0.06) < 1e-12 and wr["rise"],
       f"{wr.get('s_star')} {wr.get('Phi_8')}")
    w12b = dict(w12, word="CAP SPENT", offset=300, start=None, trail75=w8["trail75"], stated={"50": {}, "100": {}},
                route=dict(steps=100, history=[dict(step=k_, E=-0.15 - 2e-4 * k_, accepted=True, E_new=-0.15 - 2e-4 * k_)
                                               for k_ in range(1, 101)]))
    wrb = wall_rise_of({"W12_dir+": w12b, "C_R1_A24_dir+": w8, "C_R1_A24_dir+_n7577": s2}, "dir")
    ck("  O17 at every stated step both trails reach (10, 30, 100, 300, 350, 400) and (G4) at s* = 350",
       sorted(wrb["by_step"], key=int) == ["10", "30", "100", "300", "350", "400"] and wrb["s_star"] == 350,
       f"{sorted(wrb['by_step'], key=int)}")
    # the start of a continued run
    r, X10, line, pg, F = RUN75.toy_polar(N=6, nr=12, rmin=1e-2, R=2.0)
    Mb = RUN75.metric_band_toy(F, line)
    X0 = line + RUN75.toy_kick(pg, line, amp=4e-3)
    prob = RUN75.RecordProblem(F, Mb, pg.pack(line), 1e-9, np.zeros(pg.n))
    res = DS.trust_region(prob, pg.pack(X0), work / "s.npz", cap=5)
    x, st = DS.load_state(work / "s.npz")
    data = dict(X=pg.unpack(x), X0=X0, x=x, st=st, result=dict(dE_start=float(F.delta_X(X0))))
    ok0 = CO.start_checks(prob, pg, dict(X0=X0), data, float(F.delta_X(X0)))
    ck("the start of a continued run on a toy stop: every check met, the first energy equal to the bit",
       not ok0["refused"] and ok0["first_energy_equal"])
    d2 = dict(data, X0=X0 + 1e-15)
    ck("  the rebuilt kick unequal to the stored X0: refused", bool(CO.start_checks(prob, pg, dict(X0=X0), d2,
                                                                                    float(F.delta_X(X0)))["refused"]))
    st3 = json.loads(json.dumps(st))
    st3["history"][-1]["E_new" if st3["history"][-1].get("accepted") else "E"] *= (1 + 1e-15)
    ck("  the held energy not equal to the bit: refused", bool(CO.start_checks(prob, pg, dict(X0=X0), dict(data, st=st3),
                                                                               float(F.delta_X(X0)))["refused"]))
    st4 = dict(st, newton=dict(i=3))
    ck("  a state inside the Newton steps: refused", bool(CO.start_checks(prob, pg, dict(X0=X0), dict(data, st=st4),
                                                                          float(F.delta_X(X0)))["refused"]))
    ck("  the stored origin not equal to the recomputed: refused", bool(CO.start_checks(
        prob, pg, dict(X0=X0), dict(data, result=dict(dE_start=1.0)), float(F.delta_X(X0)))["refused"]))
    # (G3) with the energy per rung; the grid condition named only where it was read
    rf = synthetic_g3_cases(scale=0.37)["falls further"][0]
    ck("(G3) part 2 with E_line,K per rung", rule_g3(rf, {r_: 1.0 for r_ in RES4}, part=2)[0] ==
       "FALLS, NO ENDPOINT")
    car2 = dict(carries)
    car2["P2C_A36_K1"] = dict(word="NOT SOLVED")
    w3 = words_p2(p2, car2, good, default_cut(), EK, {})
    ck("  a line NOT SOLVED is named so, not 'the grid does not hold the core'",
       "NOT SOLVED" in w3["K1"]["dir"]["energy"]["note"] and "grid does not hold" not in w3["K1"]["dir"]["energy"]["note"])
    ck("the covariant map of the stored identity is eta (the null direction is the identity stored)",
       np.array_equal(P3.covariant(np.eye(4)), P3.ETA))
    # guards
    g2 = dict(good)
    g2["C-18"] = dict(met=False)
    ck("C-18 guards part 2's words", words_p2(p2, carries, g2, default_cut(), EK, {})["K1"]["dir"][
        "energy"]["word"] == "NOT DECIDED")
    items = dict(P3_minor=dict(word="READ", result=dict(words=dict(word="KEEPS THE TREND"))))
    g3 = dict(good)
    g3["C-20"] = dict(met=False)
    ck("  C-20 guards part 3's words", words_p3(items, g3, default_cut())["minor"]["word"] == "NOT DECIDED")
    # C-29 after the last process: a difference withholds every word
    wd = dict(part1=dict(kicks=dict(dir=dict(energy=dict(word="FALLS", note=None)))), part3=dict(minor=dict(word="X")))
    withhold_all(wd["part1"], "why")
    withhold_all(wd["part3"], "why")
    ck("a withheld record: every word NOT DECIDED with the reason",
       wd["part1"]["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED" and wd["part3"]["minor"]["word"] == "NOT DECIDED")
    # the pool: a worker stopped by a signal is not a finished run
    py = sys.executable

    def launch(j):
        (work / j["id"]).mkdir(parents=True, exist_ok=True)
        fin = "False" if j["id"] == "p" else "True"
        code = (f"import json; open('{work / j['id'] / 'r.json'}', 'w').write(json.dumps(dict(word='CUT', "
                f"final={fin})))")
        return [py, "-I", "-c", code], dict(os.environ), str(work / j["id"] / "log.txt")
    jobs = [dict(id="p", after=[], declared=1.0), dict(id="q", after=[], declared=1.0)]
    f_, ns, pool, sp = run_pool77(jobs, launch, lambda jid: read_json_safe(work / jid / "r.json"), slots=1, mem=10.0,
                                  poll=0.05, log=lambda s: None)
    ck("a record that is not final stops the launching and is listed as stopped", [s_["id"] for s_ in sp] == ["p"] and ns == ["q"] and not f_)
    # the cut order also against the hours left
    def proj(c):
        return dict(slowest_h=10.0, total_h=25.0 - (3.0 if "second_sign" in c["dropped"] else 0.0),
                    projection_h=25.0 - (3.0 if "second_sign" in c["dropped"] else 0.0))
    c = cut_order77(None, proj=proj, hours_left=24.0)
    ck("the cut order against the hours left (24): step (1) taken at a 25-hour total", c["dropped"] ==
       ["second_sign"] and c["go"])
    ck("  with no hours left given: nothing cut at 25 hours", cut_order77(None, proj=proj)["dropped"] == [])
    # the serial process's lock
    import fcntl
    kd = work / "K"
    (kd / "items").mkdir(parents=True)
    fh = open(kd / "serial.lock", "a+")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        serial77(kd)
        locked = False
    except SystemExit:
        locked = True
    fh.close()
    ck("a second serial process refused while the lock is held", locked)
    # a control that raises counts a try
    kd2 = work / "K2"
    (kd2 / "items").mkdir(parents=True)

    def boom():
        raise ValueError("planted")
    rc_ = run_control("C-19", kd2, boom)
    lg = tries_log(kd2)
    ck("a control that raises: a counted try, not met", not rc_["met"] and len(lg["tries"]["C-19"]) == 1
       and not lg["tries"]["C-19"][0]["met"])
    # the retry keeps the timing, the cut and the first listing; it refuses a number changed in a control
    kd3 = work / "K3"
    (kd3 / "items").mkdir(parents=True)
    src = work / "tracked"
    src.mkdir()
    for nm in ALL_SCRIPTS:
        shutil.copy2(HERE / nm, src / nm)
    freeze(kd3, src, 7.0)
    old_id = (kd3 / "scripts_frozen" / "IDENTITY.txt").read_text().strip()
    write_json(kd3 / "items" / "cut.json", dict(identity=old_id, cont_cap=1000), stamp=False)
    write_json(kd3 / "items" / "timing.json", dict(identity=old_id, A24={}), stamp=False)
    (kd3 / "c29_first_listing.json").write_text('{"before_imports": true}')
    (kd3 / "CHECKS_NOT_MET").write_text(json.dumps(dict(controls={"C-19": {}})))
    (kd3 / "tries").mkdir()
    (kd3 / "tries" / "log.json").write_text(json.dumps(dict(tries={"C-19": [dict(met=False, identity=old_id)]})))
    txt = (src / "m5_77_run.py").read_text()
    (src / "m5_77_run.py").write_text(txt.replace("cases = dict(rise=(0.62, 0.50, 0.49)", "cases = dict(rise=(0.63, 0.50, "
                                                                                          "0.49)", 1))
    try:
        retry(kd3, src, "C-19", "planted")
        refused_num = False
    except SystemExit:
        refused_num = True
    ck("  a retry that changes a number of the control's own code: refused", refused_num)
    (src / "m5_77_run.py").write_text(txt.replace('"""C-19: (G4) on planted trails', '"""C-19: (G4) on planted trails '
                                                                                     '(a fixed comment)', 1))
    new_id = retry(kd3, src, "C-19", "planted")
    kept = read_json(kd3 / "items" / "cut.json")
    ck("  a retry of the control's own text: a new identity; the cut, the timing and the first listing kept",
       new_id != old_id and kept.get("identity") == new_id and kept.get("kept_from_identity") == old_id and
       (kd3 / "items" / "timing.json").exists() and (kd3 / "c29_first_listing.json").exists())
    # the durations not measured come from a file under the run folder
    try:
        estimates(work / "none")
        est_ok = False
    except RuntimeError:
        est_ok = True
    ck("the durations the unit does not measure come from K/estimates.json (none in the script)", est_ok)
    # Finder files
    tf = work / "toyst" / "checkpoints" / "m5_75"
    tf.mkdir(parents=True)
    (tf / "a.json").write_text("1")
    (tf / ".DS_Store").write_text("finder")
    ck("C-29's listing leaves a Finder file out by name", list(listing29(work / "toyst", roots=[(tf, "m5_75")],
                                                                         scripts=False)) == ["m5_75/a.json"])


def selftest_rules_c(ck, work):
    """the start checks on another build, the convergence clauses of C-20, withheld statements, C-15 of amendment 1
    on the ring at other angle counts only (30 here), O17 after a first-stage end, the serial lock, the durations, the
    mixed-ends note, the retry rule"""
    import inspect
    work = Path(work)
    # N1: another library build
    r, X10, line, pg, F = RUN75.toy_polar(N=6, nr=12, rmin=1e-2, R=2.0)
    Mb = RUN75.metric_band_toy(F, line)
    X0 = line + RUN75.toy_kick(pg, line, amp=4e-3)
    prob = RUN75.RecordProblem(F, Mb, pg.pack(line), 1e-9, np.zeros(pg.n))
    DS.trust_region(prob, pg.pack(X0), work / "s.npz", cap=5)
    x, st = DS.load_state(work / "s.npz")
    E0 = float(F.delta_X(X0))
    st3 = json.loads(json.dumps(st))
    key = "E_new" if st3["history"][-1].get("accepted") else "E"
    st3["history"][-1][key] *= (1 + 4e-16)
    data = dict(X=pg.unpack(x), X0=X0, x=x, st=st3, result=dict(dE_start=E0 * (1 + 4e-16)))
    a_ = CO.start_checks(prob, pg, dict(X0=X0), data, E0)
    b_ = CO.start_checks(prob, pg, dict(X0=X0), data, E0, another_build=True)
    ck("energies apart by an ulp: refused on the same build, met on another build (within 1e-12, flagged)",
       bool(a_["refused"]) and not b_["refused"] and b_["another_build"])
    st4 = json.loads(json.dumps(st3))
    st4["history"][-1][key] *= (1 + 1e-9)
    ck("  apart by 1e-9 on another build: refused", bool(CO.start_checks(prob, pg, dict(X0=X0), dict(data, st=st4), E0,
                                                                         another_build=True)["refused"]))
    # N2: dropping each convergence clause changes a planted case of C-20
    src = inspect.getsource(rule_g3)
    cases = synthetic_g3_cases()
    for name, old, new in (("deformed: the fall not converged (A36)", 'for r_ in ("A24", "A36"):', 'for r_ in ("A24",):'),
                           ("deformed: the fall not converged (A24)", 'for r_ in ("A24", "A36"):', 'for r_ in ("A36",):'),
                           ("deformed: the fall not converged (B24)", 'if "B24" in need:', 'if False:')):
        assert src.count(old) == 1
        ns = dict(globals())
        exec(src.replace(old, new), ns)
        rg_, wall_, want_ = cases[name]
        ck(f"C-20: the case '{name}' reads {want_}; with that clause dropped it reads otherwise",
           rule_g3(rg_, 1.0, wall=wall_)[0] == want_ and ns["rule_g3"](rg_, 1.0, wall=wall_)[0] != want_,
           ns["rule_g3"](rg_, 1.0, wall=wall_)[0])
    # N3: statements and outcomes withheld with the words
    wd = dict(part1=dict(kicks=dict(dir=dict(outcome="DEFORMED LINE", energy=dict(word="FALLS"))),
                         against=dict(registered_2026_12_14="agrees in full", expectation_2026_12_16=dict(dir="differs"))))
    withhold_all(wd["part1"], "why")
    ck("every word withheld: no statement against the expectations, no outcome left standing",
       wd["part1"]["against"]["registered_2026_12_14"] == "no statement" and
       wd["part1"]["against"]["expectation_2026_12_16"]["dir"] == "no statement" and
       wd["part1"]["kicks"]["dir"]["outcome"] == "NOT DECIDED")
    # N4 and the amendment: C-15 at 30 angles (not its own input)
    c = control_C15(work, case="b", N=30)
    ck("C-15 as amended, on the ring at 30 angles: both comparisons equal to the bit, Phi of (G1) equal, both "
       "failing inputs failing (the start energy dropped: Phi differs)", c["known_answer_met"] if "known_answer_met" in c
       else c["met"] and c["failing_input_fails"], json.dumps([(r_["n_all"], r_["n_first"], r_["iterates_equal"],
                                                               r_["Phi_equal"], r_["failing_radius_parts"],
                                                               r_["failing_start_energy_fails"],
                                                               r_["split_step_accepted"]) for r_ in c["comparisons"]]))
    ck("  the second comparison continues right after a rejected step (step 12 rejected at 30 angles)",
       c["comparisons"][1]["split_step_accepted"] is False)
    # N5: the wall arm ended in its first stage: O17 at its stated steps
    w12 = dict(word="ENDPOINT", dE_start=0.0, offset=0, stated={"10": {}, "30": {}, "100": {}},
               trail75=[(k_, -0.001 * k_) for k_ in range(1, 121)], route=dict(steps=120, history=[]))
    w8 = dict(word="CAP SPENT", offset=300, start=dict(dE_start=0.0), trail75=[(k_, -0.0005 * k_) for k_ in
                                                                                range(1, 301)],
              stated={"50": {}}, route=dict(steps=100, history=[]))
    wr = wall_rise_of({"W12_dir+": w12, "C_R1_A24_dir+": w8, "C_R1_A24_dir+_n7577": dict(w8)}, "dir")
    ck("the wall arm ended in its first stage at 120: O17 at 10, 30, 100", sorted(wr["by_step"], key=int) ==
       ["10", "30", "100"], f"{sorted(wr['by_step'], key=int)}")
    # N6: an orphaned serial process
    import fcntl
    kd = work / "K"
    kd.mkdir()
    ck("the serial lock free: no refusal", serial_lock_busy(kd) is None)
    fh = open(kd / "serial.lock", "a+")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    m_ = serial_lock_busy(kd)
    fh.close()
    ck("  held by another process: refused with the way to clear it, no record written", m_ is not None and
       "relaunch" in m_ and not (kd / "CODE_FAULT").exists())
    # N7: the durations from the launch record
    lj = work / "launch.json"
    lj.write_text(json.dumps(dict(estimates=dict(final_s=12.0))))
    ck("the durations read from the launch record (not the live file)", estimates(launch=lj)["final_s"] == 12.0)
    # N8: the mixed-ends note only when some rungs end and some do not
    rg_ = synthetic_g3_cases()["deformed: f_top"][0]
    why = rule_g3(rg_, 1.0)[1]
    ck("every rung at an endpoint: no mixed-ends note", not any("mixed" in m_ for m_ in why["falls_further"]))
    # N9 and the retry rule
    ck("C-15's Already Read names M5.75's stored record of C-13", "C-13" in ALREADY_READ["C-15"])
    ck("the retry rule: a changed comparison operator in a control's own code is a changed bar",
       numbers_of("x <= 1e-10") != numbers_of("x < 1e-10") and numbers_of("x <= 1e-10") == numbers_of("x  <=  1e-10"))


PARTS = ("plain", "solve", "core", "continuation", "wall", "readers", "rules", "reads", "launcher", "cut", "refusals",
         "jobs", "rules_b", "rules_c")
LOGDIR = KDIR if KDIR.name == "dev" else KDIR / "dev"


def selftest(part="all"):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    ck = Check(LOGDIR / "selftest_log.txt")
    parts = PARTS if part == "all" else tuple(part.split(","))
    for p_ in parts:
        print(f"== {p_}", flush=True)
        with open(LOGDIR / "selftest_log.txt", "a") as fh:
            fh.write(f"== {p_} ({time.strftime('%Y-%m-%d %H:%M:%S')}, identity {IDENTITY})\n")
        work = KDIR / "cache" / "tmp" / f"selftest_{p_}"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        fn = globals()[f"selftest_{p_}"]
        if p_ in ("continuation", "launcher", "refusals", "jobs", "rules_b", "rules_c"):
            fn(ck, work)
        else:
            fn(ck)
        shutil.rmtree(work, ignore_errors=True)
    n_bad = sum(1 for r_ in ck.rows if not r_[1])
    print(f"selftest {part}: {len(ck.rows) - n_bad} ok, {n_bad} failed", flush=True)
    return 0 if n_bad == 0 else 1


def main():
    if "--selftest" in sys.argv:
        i = sys.argv.index("--selftest")
        part = sys.argv[i + 1] if len(sys.argv) > i + 1 and not sys.argv[i + 1].startswith("--") else "all"
        return selftest(part)
    if "--timing" in sys.argv:
        res = tuple((_arg("--res") or "A24,A36,A48,B24,A24w12,solve_A,solve_B").split(","))
        tm = timing77(res)
        out = Path(_arg("--out"))
        old = read_json(out) if out.exists() else {}
        old.update(tm)
        write_json(out, old, stamp=False)
        return 0
    if "--projection" in sys.argv:
        tm = read_json(Path(_arg("--projection")))
        if not _arg("--mem"):
            raise SystemExit("refused: --mem VALUES is required")
        mem = float(_arg("--mem"))
        c = cut_order77(tm, mem)
        out = Path(_arg("--out")) if _arg("--out") else None
        if out is not None:
            write_json(out, c, stamp=False)
        print(json.dumps(KK.jsonable({k_: v_ for k_, v_ in c.items() if k_ != "jobs_h"}), indent=1))
        return 0
    if "--driver" in sys.argv:
        return driver77(Path(_arg("--run")).resolve())
    if "--serial" in sys.argv:
        r_ = serial77(Path(_arg("--run")).resolve())
        return 1 if r_.get("code_fault") else 0
    if "--item" in sys.argv:
        r_ = run_item(_arg("--item"), Path(_arg("--run")).resolve())
        return 1 if (r_ or {}).get("code_fault") else 0
    if "--final" in sys.argv:
        r_ = final77(Path(_arg("--run")).resolve())
        return 1 if r_.get("code_fault") else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
