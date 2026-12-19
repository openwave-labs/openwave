"""M5.75, the kicked relaxation at 3/2 with the energy sampled on more angles than carry the field
(m5_75_task_details.md, TASK PLANNING sections 1 to 14): the controls C-1 to C-14, the carries and pre-tests on the
four resolutions, the starts, the runs of the pool, the readers O8 to O12 with M5.74's, the ladder's rule (F8), the
words of section 7, the timing unit with the projection and the cut order, the launcher with the memory rule, the
selftest. The energy is in m5_75_energy.py, the routes in m5_75_descent.py.

EQUATIONS FIRST
---------------
The resolutions: A24, A36, A48 (grid A, 24, 36, 48 carrying angles) and B24; n_E = 3N.
(E3) X_+-(s) = X_line +- a(s) Re[Z e^{i nu phi}] + n, a(s) = s b(rho*) / ||Z(rho*)||_inf, ||n||_G = 1e-6 a(s) on A24
     (the same field unscaled elsewhere); n = sum_{e, m} Re[c_em e^{i m phi}] exp(-(ln rho - ln 0.0615)^2 / 2), the
     numbers |m| <= 5 (periodic entries) and |m| <= 11/2 (antiperiodic), c_em complex normal from the generator
     seeded 7576 (7577 the second seed) in M5.74's order (entry, then number ascending; real part then imaginary).
w    the route's seed: the same construction from the generator seeded 7578, its entries odd under the flip that fixes
     the start set to zero (for the n = 0 runs also those odd under the other flip), ||w||_M = nu_0 = ||n||_M.
(E4) R(a) = (Delta(a) + Delta(-a)) / (mu_g a^2) with (F1); MET at two adjacent amplitudes with |R - 1| <= 1e-4.
L1   E_PG^(3N)[I X_line] against IE-G by the read's code within 1e-13 relative; L2 the half decrement of (F1) at the
     line with H + 10 G at most 1e-24 |E|; L3 M5.74's; L4 the quotient of (F2) along Re[Z e^{i nu phi}] within 1e-8 of
     the stored value; L5 the count below -1e-5 over the ring blocks: 88 (A24, B24), 136 (A36), 184 (A48);
     L6 E_PG^(3N)[I X_line] against (E1) on N angles within 1e-13 relative.
(F7) w_m = ||P_m (x - x_line)||_G^2 / ||x - x_line||_G^2 by number and kind; f_top = sum over the two top numbers of
     each kind (periodic N/2 - 1, N/2 - 2; antiperiodic (N - 1)/2, (N - 3)/2); m_bar = sum |m| w_m;
     Phi = Delta^(n_E)[x_start] - Delta^(n_E)[x]; D = -Delta^(n_E)[x].
O9   the fractions of ||x - x_line||_G^2 at the nodes in the radial bands bounded by 1e-5, 1e-3, 1e-2, 0.1, 1, 4.
(F8) A MINIMUM ON THE LADDER: an endpoint on every resolution, the description agreeing across the four (M5.74 section
     6's bars, A36 added), f_top <= 1e-3 on each, |Phi_r - Phi_48| <= 1e-2 Phi_48 (r = 24, 36), R2 on A24 at the same
     endpoint (d of (E7) at most 1e-4, energies within 1e-9 |E_line|). MOVES TO THE GRID'S LIMIT: on A24, A36, A48 an
     end or a stop with (F4) and (F5) held at every check, f_top >= 0.1 on each, m_bar_36 / m_bar_24 >= 1.25,
     m_bar_48 / m_bar_36 >= 1.16, Phi > 1e-2 |Delta^(n_E)| + 1e-11 |E_line| on each. NOT DECIDED otherwise.
Section 7: the energy (FALLS, FALLS ON EVERY RUNG, NOT DECIDED), the end (SPLITS THE SPECTATOR PAIR, ANOTHER ENDPOINT,
     MOVES TO THE GRID'S LIMIT, NOT RESOLVED IN THE GRID, NOT CONVERGED, NOT DECIDED), the two spectator choices
     (EQUAL, DIFFERENT, NOT DECIDED), e_Phi = sum_{r != A24} |Phi_r - Phi_A24|; each by the first line that applies.
C-12 the pin's change per unit area 2 <u^2> - 2 delta <|u|>, u = (delta/4) cos 9 phi, <|cos 9 phi|> on 72 and 144
     angles = (1/4) cot(pi/8), (1/8) cot(pi/16): (F4)'s ratio 52.0.
C-13 one ring, u carried by N = 24, 36, 48 angles, the mean over 3N angles of (a) -u_phi^2/2 + u^4/4,
     (b) (a) + u_phiphi^2/64, (c) (u_phi^2 - 1)^2 + u^2 - 1; M the Hessian at u = 0 shifted one above its lowest value.
C-14 the pin alone, u linear on element 15 of the toy grid crossing zero at t = 0.37: (F5)'s ratio 93.5.
The timing unit (section 9): per resolution 20 evaluations of (F1) with its gradient, 2 Hessians (F2), 20 banded
     factorizations and copies; the projection the larger of the slowest run at its caps (with the serial part) and the
     total over 12 slots under the memory rule (four banded arrays declared per run).

EQUATION-TO-CODE MAP
--------------------
    the resolutions, the line, the grid, (F1)                     setup_res, RES, L5_DUE
    (E3), w, the starts                                           common_coeffs, common_field, seed_w, start_of
    the carry L1 to L6, the pre-test (E4)                         carry
    the problems of the routes                                    RecordProblem, SectorProblem, WellsProblem,
                                                                  ChainProblem, RingProblem
    (F7), O8, O9, O10 (in m5_75_energy), O11, O12, M5.74's O1-O7  weights_by_number, o8, o9, end_readouts
    a run of the pool                                             run_specs, run_item
    (F8)                                                          ladder_rule
    the words of section 7, the tables against the statements     words, agree75, against_statements
    C-1 to C-14                                                   control_C1 ... control_C14 (C-3, C-8 and C-9 (a)
                                                                  to (e): M5.74's, imported unchanged)
    C-6 and C-7 read after the pool                               c6_read, c7_read
    the timing unit, the projection, the cut order                timing_unit, run_seconds, projection, cut_order
    the freeze, the refusals, the serial process, the launcher    freeze, verify_frozen, foreign_records, refusals,
                                                                  serial, driver (driver_lock, with_second_listing,
                                                                  notice_energy_rose), final_process
    the tries and the retry (section 8)                           run_control, tries_log, retry, valid_foreign
    C-10's listings (the first before any import)                 listing_stdlib, control_C10, c10_second
    the selftest                                                  selftest_* (toys and synthetic records only)

MODES
-----
    python3 -I -B m5_75_run.py --freeze --run DIR --mem-rule VALUES   (from the scripts folder: copies and hashes;
                                                                        refused while DIR/items holds a record)
    python3 -I -B m5_75_run.py --retry CONTROL --run DIR --note TEXT [--invalidate C-n,...]
                                       (from the scripts folder, on a message: a retry after a change of the
                                        control's own script; the read moved, a new freeze, the valid records listed)
    python3 -I -B DIR/scripts_frozen/m5_75_run.py --selftest [PART]   (parts: energy, routes, resume, readers,
                                                   words, launcher, controls, fixes_routes, fixes_launcher;
                                                   the development copy is DIR/dev/scripts_frozen)
    python3 -I -B DIR/scripts_frozen/m5_75_run.py --timing --out FILE [--res A24,A36,A48,B24]
    python3 -I -B DIR/scripts_frozen/m5_75_run.py --driver --run DIR [--accept-misses]
                                       (the launcher, started detached; --accept-misses only on a message)
    python3 -I -B DIR/scripts_frozen/m5_75_run.py --serial --run DIR  (started by the launcher)
    python3 -I -B DIR/scripts_frozen/m5_75_run.py --item ID --run DIR (one run of the pool; started by the launcher)
    python3 -I -B DIR/scripts_frozen/m5_75_run.py --final --run DIR   (the readers, the words, C-10's second listing)
    python3 -I -B DIR/scripts_frozen/m5_75_run.py --carry RES --run DIR (one carry; the serial process runs all four)
    The selftest's chain on toys (no stored line): the same modes with --run under DIR/cache/tmp and the environment
    M575_TOY_CHAIN=1 (the closed form of zero coupling in place of the stored line).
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
OWN = ("m5_75_energy.py", "m5_75_descent.py", "m5_75_run.py")
IMPORTED = ("m5_74_kick.py", "m5_74_run.py", "m5_70_hessian.py", "m5_70_regular.py", "m5_70_radial.py",
            "m5_68_radial.py", "m5_68_lattice.py", "m5_68_terms.py", "m5_73_checks.py")
NOT_CARRIED_OVER = ("serial.json", "controls_state.json")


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
    """the research folder: the nearest parent holding scripts/m5_74_kick.py and checkpoints/"""
    for p in Path(start).resolve().parents:
        if (p / "scripts" / "m5_74_kick.py").exists() and (p / "checkpoints").is_dir():
            return p
    raise SystemExit("the research folder was not found above " + str(start))


def stored_roots(rdir):
    return ((rdir / "checkpoints" / "m5_70", "m5_70"), (rdir / "checkpoints" / "m5_73" / "run", "m5_73_run"),
            (rdir / "checkpoints" / "m5_74" / "run", "m5_74_run"))


def listing_stdlib(rdir):
    """C-10's listing with the standard library only (taken before any script of record is imported): the sha256 of
    every file under the three stored folders and of the imported scripts (and of any bytecode of the read's modules
    beside them), in M5.74's form"""
    out = {}
    for root, tag in stored_roots(rdir):
        for p in sorted(Path(root).rglob("*")):
            if p.is_file():
                out[f"{tag}/{p.relative_to(root)}"] = _sha(p)
    sd = Path(rdir) / "scripts"
    for nm in IMPORTED:
        if (sd / nm).exists():
            out["scripts/" + nm] = _sha(sd / nm)
    pc = sd / "__pycache__"
    if pc.exists():
        for p in sorted(pc.iterdir()):
            if p.name.startswith(("m5_70", "m5_68", "m5_73", "m5_74", "m5_75")):
                out["scripts/__pycache__/" + p.name] = _sha(p)
    return out


def verify_frozen(fz):
    """the frozen set's own check: every file against its hash, no other script, the identity; [] when it holds"""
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


def tries_path(kdir):
    return Path(kdir) / "tries" / "log.json"


def tries_log(kdir):
    """the tries of the controls, outside every read (it survives a new freeze): tries per control and the retries"""
    f = tries_path(kdir)
    return json.loads(f.read_text()) if f.exists() else dict(tries={}, retries=[], accepted=[])


def write_tries(kdir, log):
    f = tries_path(kdir)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(log, indent=1))
    os.replace(tmp, f)


def items_records(kdir):
    return sorted(p for p in (Path(kdir) / "items").rglob("*") if p.is_file()) if (Path(kdir) / "items").exists() \
        else []


def freeze(kdir, src, mem):
    """the scripts copied and hashed at the launch (K/scripts_frozen), the imported scripts included; the memory
    rule recorded with them; refused while K/items/ holds any record"""
    kdir, src = Path(kdir), Path(src)
    if items_records(kdir):
        raise SystemExit("refused: K/items/ holds records; a new freeze needs an empty items folder (a retry moves "
                         "the read first: --retry)")
    if src.name == "scripts_frozen":
        raise SystemExit("refused: the freeze copies from the tracked scripts, not from a frozen copy")
    fz = kdir / "scripts_frozen"
    if fz.exists():
        shutil.rmtree(fz)
    fz.mkdir(parents=True)
    hashes = {}
    for nm in OWN + IMPORTED:
        shutil.copy2(src / nm, fz / nm)
        hashes[nm] = _sha(fz / nm)
    ident = identity_of(hashes)
    (fz / "hashes.json").write_text(json.dumps(dict(hashes=hashes), indent=1, sort_keys=True))
    (fz / "IDENTITY.txt").write_text(ident + "\n")
    (fz / "launch.json").write_text(json.dumps(dict(identity=ident, mem_rule_values=float(mem), source=str(src),
                                                    epoch=time.time()), indent=1))
    return ident


# section 8: "between tries only a defect of the control's own script may change": the top-level definitions of
# m5_75_run.py that are each control's own (C-3 is M5.74's control, imported unchanged: it has none here)
CONTROL_CODE = {
    "C-1": ("control_C1",), "C-2": ("control_C2",), "C-3": (), "C-4": ("control_C4",),
    "C-5": ("control_C5", "WellsProblem", "ChainProblem", "end_test_at"),
    "C-6": ("c6_failing", "c6_read"), "C-7": ("c7_run", "c7_read", "SectorProblem"), "C-8": ("control_C8",),
    "C-9": ("control_C9", "_c9_grid", "c9_f", "c9_g", "c9_h"),
    "C-10": ("control_C10", "c10_failing_listings", "c10_second", "listing_stdlib", "stored_roots"),
    "C-11": ("control_C11",), "C-12": ("control_C12", "c12_closed", "c12_toy"),
    "C-13": ("control_C13", "c13_case", "ring_run", "ring_start", "RingProblem"),
    "C-14": ("control_C14", "c14_closed"),
}


def top_level_parts(text):
    """every top-level definition of a script by name, and the module's other statements by position"""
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


def changes_outside(fz, src, cid):
    """the top-level parts of the frozen files that a retry of cid would change outside cid's own code"""
    own = set(CONTROL_CODE.get(cid, ()))
    bad = []
    for nm in OWN + IMPORTED:
        a, b = (Path(fz) / nm).read_text(), (Path(src) / nm).read_text()
        if a == b:
            continue
        pa, pb = top_level_parts(a), top_level_parts(b)
        for key in sorted(set(pa) | set(pb)):
            if pa.get(key) != pb.get(key) and not (nm == "m5_75_run.py" and key in own):
                bad.append(f"{nm}: {key}")
    return bad


READ_PARTS = ("items", "scripts_frozen", "SERIAL_DONE", "CHECKS_NOT_MET", "CODE_FAULT", "REFUSED", "ENERGY_ROSE",
              "PROJECTION_OVER_48", "SERIAL_CUT", "logs_serial.txt", "logs_final.txt", "driver_log.txt",
              "driver_pid.txt")


def retry(kdir, src, cid, note, invalidate=()):
    """a retry of a control after a change of its own script (taken only on a message): the control not met at its
    last try and named in CHECKS_NOT_MET; the read moved whole to K/read_<n>/; a new freeze (a new identity); the
    earlier records that stay valid copied back, each listed with its identity and sha256 (the driver accepts exactly
    those); the entry holds the control, the try number, both identities, the per-file hashes before and after, and
    the diff (kept under K/tries/)"""
    import difflib
    kdir, src = Path(kdir), Path(src)
    cnm = kdir / "CHECKS_NOT_MET"
    if not cnm.exists() or cid not in json.loads(cnm.read_text()).get("controls", {}):
        raise SystemExit(f"refused: {cid} is not named in K/CHECKS_NOT_MET")
    log = tries_log(kdir)
    tr = log["tries"].get(cid, [])
    if not tr or tr[-1]["met"]:
        raise SystemExit(f"refused: {cid}'s last try was not a miss")
    if sum(1 for t in tr if not t["met"]) >= 3:
        raise SystemExit(f"refused: {cid} was not met at its third try")
    if (kdir / "SERIAL_DONE").exists():
        raise SystemExit("refused: the serial part has ended (SERIAL_DONE); a retry is taken before the pool only")
    fz = kdir / "scripts_frozen"
    old_id = (fz / "IDENTITY.txt").read_text().strip()
    old_h = json.loads((fz / "hashes.json").read_text())["hashes"]
    new_h = {nm: _sha(src / nm) for nm in OWN + IMPORTED}
    changed = sorted(nm for nm in new_h if new_h[nm] != old_h.get(nm))
    if not changed:
        raise SystemExit("refused: no script changed")
    n = 1 + max([int(p.name.split("_")[1]) for p in kdir.glob("read_*")] or [0])
    (kdir / "tries").mkdir(parents=True, exist_ok=True)
    diff_f = kdir / "tries" / f"retry_{n}_{cid}.diff"
    with open(diff_f, "w") as fh:
        for nm in changed:
            a = (fz / nm).read_text().splitlines(keepends=True)
            b = (src / nm).read_text().splitlines(keepends=True)
            fh.writelines(difflib.unified_diff(a, b, f"frozen/{nm}", f"tracked/{nm}"))
    outside = changes_outside(fz, src, cid)
    if outside:
        raise SystemExit(f"refused: the change reaches outside {cid}'s own code ({'; '.join(outside[:10])}); a "
                         f"defect outside a control's own code is not a retry: it is reported and waits for a "
                         f"message (the diff is kept: {diff_f})")
    dest = kdir / f"read_{n}"
    dest.mkdir()
    for nm in READ_PARTS:
        if (kdir / nm).exists():
            shutil.move(str(kdir / nm), str(dest / nm))
    new_id = freeze(kdir, src, json.loads((dest / "scripts_frozen" / "launch.json").read_text())["mem_rule_values"])
    valid = []
    skip = {f"controls/{cid}.json"} | {f"controls/{c}.json" for c in invalidate} | set(NOT_CARRIED_OVER)
    for p in sorted((dest / "items").rglob("*.json")) if (dest / "items").exists() else []:
        rel = str(p.relative_to(dest / "items"))
        if rel in skip or any(rel.startswith(f"{c}/") for c in invalidate):
            continue
        tgt = kdir / "items" / rel
        tgt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, tgt)
        d = json.loads(p.read_text())
        valid.append(dict(path=f"items/{rel}", identity=d.get("identity") if isinstance(d, dict) else None,
                          sha256=_sha(tgt)))
    log["retries"].append(dict(control=cid, try_n=len(tr) + 1, old_identity=old_id, new_identity=new_id,
                               hashes_before=old_h, hashes_after=new_h, changed=changed, diff=str(diff_f),
                               read_moved_to=str(dest), valid_records=valid, note=note, epoch=time.time()))
    write_tries(kdir, log)
    return new_id


def valid_foreign(kdir, identity):
    """the records of an earlier identity that a retry listed as valid under this identity: {path: sha256}"""
    out = {}
    for r in tries_log(kdir)["retries"]:
        if r["new_identity"] == identity:
            out.update({v["path"]: v["sha256"] for v in r["valid_records"]})
    return out


def foreign_records(kdir, identity, sub=None):
    """the records under K/items/ (or one of its folders) of another identity than this one and not listed valid by
    a retry"""
    kdir = Path(kdir)
    ok = valid_foreign(kdir, identity)
    base = kdir / "items" / sub if sub else kdir / "items"
    bad = []
    for p in sorted(base.rglob("*.json")) if base.exists() else []:
        try:
            d = json.loads(p.read_text())
        except Exception:  # noqa: BLE001  (an unreadable record is refused as well)
            bad.append(str(p.relative_to(kdir)))
            continue
        ident = d.get("identity") if isinstance(d, dict) else None
        rel = str(p.relative_to(kdir))
        if ident != identity and not (rel in ok and _sha(p) == ok[rel]):
            bad.append(rel)
    return bad


def driver_lock(kdir):
    """the driver's lock, held for its life; a second driver refuses and names the pid that holds it"""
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


_DRIVER_LOCK = None
if __name__ == "__main__" and "--freeze" in sys.argv:
    print(freeze(_arg("--run"), HERE, float(_arg("--mem-rule"))))
    raise SystemExit(0)
if __name__ == "__main__" and "--retry" in sys.argv:
    inv = tuple(x for x in (_arg("--invalidate") or "").split(",") if x)
    print(retry(_arg("--run"), HERE, _arg("--retry"), _arg("--note") or "", inv))
    raise SystemExit(0)
if __name__ == "__main__" and "--driver" in sys.argv:
    # the lock, the frozen set's check and C-10's first listing, all before the first import of a script of record
    _K = Path(_arg("--run")).resolve()
    _DRIVER_LOCK = driver_lock(_K)
    _why = verify_frozen(HERE) if HERE.parent.resolve() == _K else ["the driver runs from the run folder's frozen copy"]
    if _why:
        (_K / "REFUSED").write_text("\n".join(_why) + "\n")
        raise SystemExit("refused: " + "; ".join(_why))
    _first = _K / "c10_first_listing.json"
    if not _first.exists():
        _lst = listing_stdlib(find_rdir(_K))
        _tmp = _first.with_name(_first.name + ".tmp")
        _tmp.write_text(json.dumps(dict(files=_lst, epoch=time.time(), identity=(HERE / "IDENTITY.txt").read_text()
                                        .strip(), before_imports=True), indent=1))
        os.replace(_tmp, _first)

if HERE.name != "scripts_frozen":
    raise SystemExit("m5_75_run.py runs only from a frozen copy (--freeze copies it to K/scripts_frozen; the "
                     "development copy is K/dev/scripts_frozen)")
sys.path.insert(0, str(HERE))

import m5_75_energy as EN  # noqa: E402
import m5_75_descent as DS  # noqa: E402
import m5_74_run as RUN74  # noqa: E402

KK, HX, C73, LT, RAD = EN.KK, EN.HX, EN.C73, EN.LT, EN.RAD
KK.own_dirs()

import signal  # noqa: E402
import subprocess  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402

KDIR = HERE.parent
RDIR = find_rdir(HERE)
SCRIPTS = RDIR / "scripts"
if KK.RDIR != RDIR:
    # the development copy (K/dev/scripts_frozen): M5.74's module finds the stored folders from its own place; it is
    # pointed at the research folder (the frozen copy under K needs no change)
    KK.RDIR, KK.SCRIPTS = RDIR, RDIR / "scripts"
    KK.M570, KK.M573 = RDIR / "checkpoints" / "m5_70", RDIR / "checkpoints" / "m5_73" / "run"
M570 = RDIR / "checkpoints" / "m5_70"
M573 = RDIR / "checkpoints" / "m5_73" / "run"
M574 = RDIR / "checkpoints" / "m5_74" / "run"
CFG = KK.CFG
RES = {"A24": ("A", 24), "A36": ("A", 36), "A48": ("A", 48), "B24": ("B", 24)}
RES_ORDER = ("A24", "A36", "A48", "B24")
ANGLE_RUNGS = ("A24", "A36", "A48")
L5_DUE = {"A24": 88, "B24": 88, "A36": 136, "A48": 184}
SEED_N, SEED_N2, SEED_W = 7576, 7577, 7578
SEED_C2, SEED_C4, SEED_C9F, SEED_C13 = 7581, 7582, 7584, 7594
NMAX_P, NMAX_A = 5, 5.5
PRECOND_SHIFT = 10.0
S_REC = 1e-2
S_PRE = (1e-2, 10 ** -2.5, 1e-3)
N_REL = 1e-6
RHO_BAR = 0.0615
L1_BAR, L2_BAR, L3_BAR, L4_BAR, L6_BAR = 1e-13, 1e-24, 1e-6, 1e-8, 1e-13
F_WALL, F_TOP_FLAG, F_CUT = 0.1, 1e-3, 1e-3
RADIAL_EDGES = (1e-5, 1e-3, 1e-2, 0.1, 1.0, 4.0)
SHIFTS = (-1e-6, -1e-5, -1e-4)
MEM_RULE = 8.0e9
TRIES = 3
FLIP_D, FLIP_T = KK.FLIP_D, KK.FLIP_T
CONTROLS_SERIAL = ("C-1", "C-2", "C-3", "C-4", "C-5", "C-8", "C-9", "C-11", "C-12", "C-13", "C-14")
C6F = "C-6"        # C-6's failing input: one key in the tries log and in CHECKS_NOT_MET
GUARDS_WORDS = ("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-8", "C-9", "C-10", "C-11", "C-12", "C-13", "C-14")
GUARD_RUNS = ("C-1", "C-2", "C-3", "C-4", "C-5", "C-10")
# the plan's section 8, the column "Already Read", for each control, as written
ALREADY_READ = {
    "C-1": "M5.74's go, on (E1) at 24 and 48 (A24 and A48 3.9e-16, B24 1.8e-15): equal on (F1) by (F3); 36 not read",
    "C-2": "none",
    "C-3": "M5.74's go, every part met, its failing input read (a reproduction)",
    "C-4": "(b): M5.74's go on N angles (at most 5.8e-12), equal by (F3); (a) none",
    "C-5": "(iv) M5.74's go (P5); (i) to (iii) none (Q7 at 12 wells, other seeds, the page's rule: WITHIN THE BAND "
           "after 16 and 17 steps, every abs(y_i) equal to 1)",
    "C-6": "the failing input: M5.74's go (the iterates parted after one damped step); the kick with n = 0: M5.74's "
           "go by its own route",
    "C-7": "the starts: M5.74's go (returns by its driver; the failing input NO RETURN)",
    "C-8": "24 and 48: M5.74's go (a reproduction); 36 not read",
    "C-9": "(a) to (e): M5.74's go, with (d)'s reading off the scan known (M5.74 section 15); (f) to (h) none",
    "C-10": "M5.74's go, on its listing",
    "C-11": "M5.74's read after the words: every stop on 2N and 4N angles and on 96 lab angles, six of them on 3N by "
            "an evaluation of its own (a reproduction)",
    "C-12": "none (Q8 at numbers 6, 7, 10: closed form and code agree to every printed digit)",
    "C-13": "(c) and (c'): the audit's probe at these parameters (band minima at numbers 3 to 4, falls 0.736, 0.791, "
            "0.828; from a small start, top-number minima); (a) and (b): none (Q6 at other parameters, exact by "
            "scaling)",
    "C-14": "none (Q8 at t = 0.29 and 0.5: ratios 33 and 47)",
}
REPRODUCTION = {"C-3": "a reproduction of M5.74's reading", "C-8": "24 and 48: a reproduction of M5.74's reading",
                "C-11": "a reproduction of M5.74's read after the words", "C-1": "24 and 48: equal by (F3) to M5.74's",
                "C-4": "(b): equal by (F3) to M5.74's", "C-5": "(iv): a reproduction of M5.74's P5",
                "C-9": "(a) to (e): a reproduction of M5.74's", "C-10": "M5.74's listing, extended",
                "C-13": "(c) and (c'): a reproduction of the audit's probe"}
# section 8: "a control run on its own input before the freeze is recorded with its reading, and no bar of it can
# change after that reading": the inputs of this go read before the freeze
BEFORE_FREEZE = {
    "C-1": "its A24 row (the closed form at delta 0.03 on grid A, (F1) on 72 angles against IE-G) was read before "
           "the freeze in the development chain's carry: 3.9e-16 relative; no bar changed after it",
    "C-5": "(iii) the stable chain and (iv) M5.74's chain two-well at their own inputs ran before the freeze inside "
           "C-5's code at 12 wells (seed 333): both met; no bar changed after it",
    "C-9": "(a) to (e), M5.74's control at its own toys, ran before the freeze in the selftest: met; (g), the rule "
           "(F8) at its own planted sets (15 cases), ran before the freeze in the selftest: every case read as planted; "
           "no bar changed after either",
    "C-10": "its listing code ran before the freeze on the three stored folders (the second listing of a toy run "
            "folder in the development chain): 15787 entries, identical to the listing it had just written; its "
            "cache check read not met there (the toy folder's caches lie outside it); no bar changed after it",
    "C-14": "its pass case (the crossing at a node, t = 0) ran before the freeze in the selftest: ratio 2.0e-12, "
            "held; no bar changed after it",
}


def _identity():
    f = HERE / "IDENTITY.txt"
    return f.read_text().strip() if f.exists() else None


IDENTITY = _identity()
write_json, read_json, save_npz, load_npz, sha_arr = KK.write_json, KK.read_json, KK.save_npz, KK.load_npz, KK.sha_arr


# ============================================================================= the resolutions and the starts
def setup_res(res, line=None):
    """the stored line on the resolution's radial grid (hash checked against its end file), the polar grid, (F1)"""
    grid, N = RES[res]
    if line is None:
        L = KK.load_line(grid)
        if not L["ok"]:
            raise RuntimeError("the stored profile's hash differs from its end file")
    else:
        L = line
    lineN = KK.line_samples(L["X10"], N)
    pg = KK.PG(L["r"], N, CFG, lineN)
    F = EN.F1(pg, L["X10"])
    return L, lineN, pg, F


def common_coeffs(seed):
    """(E3)'s coefficients: one complex normal per entry and number, in M5.74's order, numbers up to 5 and 11/2"""
    rng = np.random.default_rng(seed)
    out = []
    for e in range(10):
        ms = np.arange(-NMAX_P, NMAX_P + 1, dtype=float) if e < 6 else np.arange(-NMAX_A, NMAX_A + 0.5, 1.0)
        cs = np.array([rng.standard_normal() + 1j * rng.standard_normal() for _ in ms])
        out.append((ms, cs))
    return out


def common_field(pg, seed, zero_entries=()):
    """the continuum field of (E3) sampled at the grid's nodes (unscaled); zero at the axis and on the wall"""
    rr = pg.r
    prof = np.zeros(pg.Nr)
    pos = rr > 0
    prof[pos] = np.exp(-0.5 * (np.log(rr[pos]) - np.log(RHO_BAR)) ** 2)
    prof[-1] = 0.0
    F = np.zeros((pg.Nr, pg.N, 10))
    for e, (ms, cs) in enumerate(common_coeffs(seed)):
        if e in zero_entries:
            continue
        ang = np.real(np.exp(1j * np.outer(pg.phi, ms)) @ cs)
        F[:, :, e] = prof[:, None] * ang[None, :]
    return F


def sector_zero(vec, n0):
    """the entries set to zero in the route's seed w: odd under the flip that fixes the start (the time flip for the
    pair-to-director kick, the director flip for the pair-to-time kick); for the n = 0 runs also under the other"""
    own = FLIP_T if vec == "dir" else FLIP_D
    return tuple(sorted(set(own) | (set(FLIP_D) | set(FLIP_T) if n0 else set())))


def mnorm(Mb, v):
    return float(np.sqrt(max(float(v @ EN.band_matvec(Mb, v)), 0.0)))


def metric_band(F, line):
    """M = H_line + 10 G, (F2) at the line"""
    return F.hessian(line, sigma_g=PRECOND_SHIFT)


def metric_band_toy(F, line):
    """a toy's metric: H_line shifted one above its lowest value in G (the record's shift 10 lies above the stored line's
    lowest value, -5.68; a toy line's lowest value can lie far below it)"""
    H = F.hessian(line)
    G = F.pg.Gx
    lam = np.linalg.eigvalsh(EN.band_to_dense(H) / np.sqrt(np.outer(G, G)))
    H[F.pg.kd] += (1.0 - lam[0]) * G
    return H


def seed_w(pg, line, Mb, vec, n0, nu0):
    W = common_field(pg, SEED_W, zero_entries=sector_zero(vec, n0))
    w = pg.pack(line + W) - pg.pack(line)
    return w * (nu0 / mnorm(Mb, w))


# ============================================================================= the problems of the routes
class ProblemBase:
    sector_mask = None
    Mfac = None
    flip = None
    mute = False

    def mnorm(self, v):
        return mnorm(self.Mb, v)

    def check_f5(self, x, E):
        return None

    def count_other(self, x, H, sigma, inplace=False):
        return None


class RecordProblem(ProblemBase):
    """(F1) and (F2) on a resolution: the record's runs and C-6, C-7's failing input"""

    def __init__(self, F, Mb, x_line, nu0, w, flip=None, sector_mask=None, want_mfac=False, extra=None):
        self.F, self.pg = F, F.pg
        self.Mb = Mb
        self.Mfac = EN.band_factor(EN.band_copy(Mb), overwrite=True) if want_mfac else None
        if want_mfac and self.Mfac is None:
            raise FloatingPointError("the metric M = H_line + 10 G is not positive definite")
        self.G = self.pg.Gx
        self.x_line = x_line
        self.nu0 = float(nu0)
        self.w = w
        self.E_line = F.E_line
        self.flip = flip
        self.sector_mask = sector_mask
        self.extra = extra
        self.hashes = []

    mute = False

    def _log(self, kind, x):
        if self.flip is not None and not self.mute:
            self.hashes.append((kind, sha_arr(x), sha_arr(x * self.flip)))

    def delta(self, x):
        self._log("e", x)
        E = self.F.delta(x)
        if self.extra is not None:
            E += self.extra(x)[0]
        if not np.isfinite(E):
            raise FloatingPointError("an energy that is not finite")
        return E

    def delta_grad(self, x):
        self._log("g", x)
        E, g = self.F.delta_grad(x)
        if self.extra is not None:
            e1, g1 = self.extra(x)
            E, g = E + e1, g + g1
        if not (np.isfinite(E) and np.all(np.isfinite(g))):
            raise FloatingPointError("an energy or gradient that is not finite")
        return E, g

    def hess(self, x):
        return self.F.hessian(self.pg.unpack(x))

    def rho(self, x):
        return 1e-15 * abs(self.E_line)

    def escale(self, x, E):
        return abs(self.E_line)

    def check_f4(self, x, E):
        return self.F.check_f4(self.pg.unpack(x), E)

    def check_f5(self, x, E):
        return self.F.check_f5(self.pg.unpack(x), E)

    def count_other(self, x, H, sigma, inplace=False):
        """the count of the other block below sigma (inplace: H is restricted in place, no further banded copy)"""
        ab = H if inplace else EN.band_copy(H)
        DS.restrict_band(ab, ~self.sector_mask)
        return count_band(self.pg, ab, sigma)


def band_to_blocks(ab, pg):
    """the ring blocks (D, C, G) of a matrix in M5.74's layout from its upper band (the axis block padded)"""
    kd, nb, nfree = pg.kd, pg.nb, pg.nfree
    D = np.zeros((nfree + 1, nb, nb))
    C = np.zeros((nfree, nb, nb))
    Gb = np.zeros((nfree + 1, nb))
    Gb[0, :10] = pg.Gx[:10]
    Gb[1:] = pg.Gx[10:].reshape(nfree, nb)
    for i in range(10):
        for j in range(i, 10 + nb):
            v = ab[kd + i - j, j]
            if j < 10:
                D[0, i, j] = v
                D[0, j, i] = v
            else:
                C[0, i, j - 10] = v
    for i in range(10, nb):
        D[0, i, i] = 1.0
    I, J = np.triu_indices(nb)
    ii, jj = np.meshgrid(np.arange(nb), np.arange(nb), indexing="ij")
    for k in range(1, nfree + 1):
        o = 10 + (k - 1) * nb
        D[k][I, J] = ab[kd + I - J, o + J]
        D[k][J, I] = ab[kd + I - J, o + J]
        if k < nfree:
            C[k] = ab[kd + ii - (nb + jj), o + nb + jj]
    return dict(D=D, C=C, G=Gb)


def count_band(pg, ab, sigma):
    """the read's _count over the ring blocks of a banded matrix: the values of (H, G) below sigma"""
    blk = band_to_blocks(ab, pg)
    return KK.count_rings(blk, sigma)


class SectorProblem(ProblemBase):
    """C-7: the line's own sector (s, u, e0, e3, independent of the angle; M5.74's SectorSub), (F1) and (F2) there"""

    def __init__(self, F, line, nu0):
        self.F, self.pg = F, F.pg
        self.sub = KK.SectorSub(self.pg, line)
        self.line = line
        self.x_line = self.sub.pack(line)
        blk = F.hessian(line, out="blocks")
        self.Mb = self.sub.band(blk, PRECOND_SHIFT)
        self.G = self.sub.Gs
        self.E_line = F.E_line
        rng = np.random.default_rng(SEED_W)
        w = rng.standard_normal(self.sub.n)
        self.w = w * (nu0 / mnorm(self.Mb, w))
        self.nu0 = float(nu0)

    def delta(self, y):
        return self.F.delta_X(self.sub.X(y))

    def delta_grad(self, y):
        E, gX = self.F.delta_grad_X(self.sub.X(y))
        return E, self.sub.adj(gX)

    def hess(self, y):
        return self.sub.band(self.F.hessian(self.sub.X(y), out="blocks"), 0.0)

    def rho(self, y):
        return 1e-15 * abs(self.E_line)

    def escale(self, y, E):
        return abs(self.E_line)

    def check_f4(self, y, E):
        return self.F.check_f4(self.sub.X(y), E)

    def check_f5(self, y, E):
        return self.F.check_f5(self.sub.X(y), E)


def dense_count(H, G, sigma):
    """the values of (H, G) below sigma for a small dense pencil (G diagonal, positive)"""
    s = 1.0 / np.sqrt(G)
    w = np.linalg.eigvalsh(s[:, None] * EN.band_to_dense(H) * s[None, :])
    return int(np.sum(w < sigma))


class WellsProblem(ProblemBase):
    """C-5: decoupled double wells sum_i (y_i^4 - 2 y_i^2), the change per sample from the saddle; G = 1; M the
    Hessian at the saddle shifted one above its lowest value (= I)"""

    def __init__(self, n, seed, nu0=1e-6, odd=None):
        self.n = n
        self.x_line = np.zeros(n)
        self.G = np.ones(n)
        self.Mb = np.ones((1, n))
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(n)
        self.w = w * (nu0 / np.linalg.norm(w))
        self.nu0 = nu0
        self.odd = odd

    def terms(self, y):
        return y ** 4 - 2.0 * y ** 2

    def delta(self, y):
        return float(np.sum(self.terms(y)))

    def delta_grad(self, y):
        return self.delta(y), 4.0 * y ** 3 - 4.0 * y

    def hess(self, y):
        return (12.0 * y ** 2 - 4.0)[None, :].copy()

    def rho(self, y):
        return 1e-15 * float(np.sum(np.abs(self.terms(y))))

    def escale(self, y, E):
        return float(self.n)

    def check_f4(self, y, E):
        return None

    def count(self, y, sigma):
        return dense_count(self.hess(y), self.G, sigma)


class SectorToy(ProblemBase):
    """a constructed problem with a sector: E = sum_i (a_i^2 - 1)^2 + sum_j (b_j^4 - c b_j^2), the b's odd under a
    flip; a start with b = 0 stays in the sector and ends at its own minimum, a saddle over all entries"""

    def __init__(self, na, nb, c=1.0, nu0=1e-6, seed=5):
        self.na, self.nbb, self.c = na, nb, c
        n = na + nb
        self.n = n
        self.x_line = np.zeros(n)
        self.G = np.ones(n)
        self.Mb = np.full((1, n), 1.0)
        self.Mb[0, na:] = 5.0 - 2.0 * c
        self.sector_mask = np.concatenate([np.ones(na, bool), np.zeros(nb, bool)])
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(n) * self.sector_mask
        self.w = w * (nu0 / np.sqrt(float(w @ (self.Mb[0] * w))))
        self.nu0 = nu0

    def terms(self, x):
        a, b = x[:self.na], x[self.na:]
        return np.concatenate([(a * a - 1.0) ** 2, b ** 4 - self.c * b ** 2])

    def delta(self, x):
        return float(np.sum(self.terms(x))) - float(self.na)

    def delta_grad(self, x):
        a, b = x[:self.na], x[self.na:]
        return self.delta(x), np.concatenate([4.0 * a * (a * a - 1.0), 4.0 * b ** 3 - 2.0 * self.c * b])

    def hess(self, x):
        a, b = x[:self.na], x[self.na:]
        return np.concatenate([12.0 * a * a - 4.0, 12.0 * b * b - 2.0 * self.c])[None, :].copy()

    def rho(self, x):
        return 1e-15 * float(np.sum(np.abs(self.terms(x))) + self.na)

    def escale(self, x, E):
        return float(self.na)

    def check_f4(self, x, E):
        return None

    def count_other(self, x, H, sigma, inplace=False):
        return int(np.sum(H[0][~self.sector_mask] < sigma))


class ChainProblem(ProblemBase):
    """C-5 (iii) and (iv): M5.74's constructed chain (m5_74_run.chain_problem, unchanged), G = h, M its Hessian at
    zero shifted one above its lowest value"""

    def __init__(self, n=200, m=1.0, tilt=0.0, nu0=1e-6, seed=SEED_W, L=40.0, k=1.0, c=1.0):
        self.ev, self.evh = RUN74.chain_problem(n=n, m=m, tilt=tilt, L=L, k=k, c=c)
        self.n, self.h, self.k, self.m, self.c, self.tilt = n, L / (n + 1), k, m, c, tilt
        self.x_line = np.zeros(n)
        self.G = np.full(n, self.h)
        H0 = self.evh(np.zeros(n))[2]
        lam = np.linalg.eigvalsh(EN.band_to_dense(H0) / self.h)
        self.Mb = H0.copy()
        self.Mb[1] += (1.0 - lam[0]) * self.h
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(n)
        self.w = w * (nu0 / mnorm(self.Mb, w))
        self.nu0 = nu0
        self.scale = 1.0

    def set_scale(self, x0):
        """the bars' scale: the sum of the absolute values of the per-sample terms at the start"""
        self.scale = float(np.sum(np.abs(self.terms(x0))))

    def terms(self, x):
        p_ = np.concatenate([[0.0], x, [0.0]])
        return np.concatenate([0.5 * self.k * np.diff(p_) ** 2 / self.h,
                               self.h * (0.25 * self.c * x ** 4 - 0.5 * self.m * x ** 2), self.tilt * self.h * x])

    def delta(self, x):
        return self.ev(x)

    def delta_grad(self, x):
        E, g, _ = self.evh(x)
        return E, g

    def hess(self, x):
        return self.evh(x)[2]

    def rho(self, x):
        return 1e-15 * float(np.sum(np.abs(self.terms(x))))

    def escale(self, x, E):
        return self.scale

    def check_f4(self, x, E):
        return None


class RingProblem(ProblemBase):
    """C-13: one ring, one periodic entry u carried by N angles (the Nyquist-free subspace, M5.74's Householder
    basis), the functional the mean over 3N angles (exact: every term a polynomial); M the Hessian at u = 0 shifted
    one above its lowest value in the metric G = 1/N per sample. case: 'a' -u_phi^2/2 + q u^4; 'b' (a) + c u_phiphi^2
    / 2; 'c' (u_phi^2 - 1)^2 + p u^2 - 1."""

    def __init__(self, case, N, q=0.25, c=1.0 / 32.0, p=1.0, nu0=1e-6, seed=SEED_W):
        self.case, self.N, self.q, self.c, self.p = case, N, q, c, p
        self.n = N - 1
        nyq = (-1.0) ** np.arange(N) / np.sqrt(N)
        eN = np.zeros(N)
        eN[-1] = 1.0
        hw = (nyq - eN) / np.linalg.norm(nyq - eN)
        self.T = (np.eye(N) - 2.0 * np.outer(hw, hw))[:, :N - 1]
        self.mats = {}
        for mult in (3, 6):
            n_ = mult * N
            Pp, _ = EN.interp_mats(N, n_)
            D = RAD.fourier_D(n_)
            self.mats[mult] = (Pp, D, D @ D)
        self.x_line = np.zeros(self.n)
        self.G = np.full(self.n, 1.0 / N)
        H0 = EN.band_to_dense(self.hess(self.x_line))
        lam = np.linalg.eigvalsh(H0 * N)
        self.Mb = EN.dense_to_band(H0 + (1.0 - lam[0]) * np.diag(self.G))
        self.lam_min = float(lam[0])
        rng = np.random.default_rng(seed)
        w = rng.standard_normal(self.n)
        self.w = w * (nu0 / mnorm(self.Mb, w))
        self.nu0 = nu0

    def u(self, y):
        return self.T @ y

    def _parts(self, y, mult=3):
        Pp, D, DD = self.mats[mult]
        un = Pp @ (self.T @ y)
        return un, D @ un, DD @ un

    def terms(self, y, mult=3):
        u, up, upp = self._parts(y, mult)
        if self.case in ("a", "b"):
            t = [-0.5 * up ** 2, self.q * u ** 4]
            if self.case == "b":
                t.append(0.5 * self.c * upp ** 2)
        else:
            t = [(up ** 2 - 1.0) ** 2, self.p * u ** 2, -np.ones_like(u)]
        return t

    def delta(self, y, mult=3):
        return float(np.mean(sum(self.terms(y, mult))))

    def delta_grad(self, y):
        Pp, D, DD = self.mats[3]
        u, up, upp = self._parts(y)
        n_ = len(u)
        if self.case in ("a", "b"):
            fu, fp, fq = 4.0 * self.q * u ** 3, -up, (self.c * upp if self.case == "b" else 0.0 * u)
        else:
            fu, fp, fq = 2.0 * self.p * u, 4.0 * up * (up ** 2 - 1.0), 0.0 * u
        gn = (fu + D.T @ fp + DD.T @ fq) / n_
        return self.delta(y), self.T.T @ (Pp.T @ gn)

    def hess(self, y):
        Pp, D, DD = self.mats[3]
        u, up, upp = self._parts(y)
        n_ = len(u)
        if self.case in ("a", "b"):
            fuu, fpp, fqq = 12.0 * self.q * u ** 2, -np.ones_like(u), (self.c * np.ones_like(u) if self.case == "b"
                                                                         else 0.0 * u)
        else:
            fuu, fpp, fqq = 2.0 * self.p * np.ones_like(u), 12.0 * up ** 2 - 4.0, 0.0 * u
        Hn = (np.diag(fuu) + D.T @ (fpp[:, None] * D) + DD.T @ (fqq[:, None] * DD)) / n_
        A = Pp @ self.T
        return EN.dense_to_band(A.T @ Hn @ A)

    def rho(self, y):
        return 1e-15 * float(sum(np.mean(np.abs(t)) for t in self.terms(y)))

    def escale(self, y, E):
        return max(float(self.E_start - E), 0.0)

    def check_f4(self, y, E):
        d1 = self.delta(y) if E is None else E
        d2 = self.delta(y, 6)
        num = abs(d2 - d1)
        den = 1e-3 * abs(d1)
        ratio = 0.0 if num == 0.0 else (num / den if den > 0 else float("inf"))
        return dict(ratio=float(ratio), held=bool(ratio <= 1.0), d_nE=float(d1), d_2nE=float(d2))

    def weights(self, y):
        """w_m by number (|m| = 0 ... N/2), f_top, m_bar of u (the ring's (F7))"""
        u = self.T @ y
        Fh = np.fft.fft(u) / len(u)
        m = np.abs(np.fft.fftfreq(self.N, 1.0 / self.N)).astype(int)
        w = np.zeros(self.N // 2 + 1)
        np.add.at(w, m, np.abs(Fh) ** 2)
        tot = float(np.sum(w))
        w = w / tot if tot > 0 else w
        top = (self.N // 2 - 1, self.N // 2 - 2)
        return dict(w=w, f_top=float(w[top[0]] + w[top[1]]), m_bar=float(np.sum(np.arange(len(w)) * w)))

    def count(self, y, sigma):
        return dense_count(self.hess(y), self.G, sigma)


# ============================================================================= the readers
def weights_by_number(pg, D, swap_kind=False):
    """(F7): w_m by number and kind of the change D (samples), with f_top and m_bar. swap_kind: C-9 (f)'s failing
    input (the periodic samples' numbers read as half-integer)"""
    N = pg.N
    m = np.fft.fftfreq(N, 1.0 / N)
    gk = (2.0 * np.pi / N) * pg.ga
    Fp = np.fft.fft(D[..., :6] * (np.exp(-0.5j * pg.phi)[None, :, None] if swap_kind else 1.0), axis=1)
    Fa = np.fft.fft(np.exp(-0.5j * pg.phi)[None, :, None] * D[..., 6:], axis=1)
    wp = np.einsum("k,kme,e->m", gk, np.abs(Fp) ** 2, KK.FRO[:6]) / N
    wa = np.einsum("k,kme,e->m", gk, np.abs(Fa) ** 2, KK.FRO[6:]) / N
    tot = float(np.sum(pg.Gs * D * D))
    mp = np.abs(m + (0.5 if swap_kind else 0.0))
    ma = np.abs(m + 0.5)
    nums_p = np.arange(0, N // 2 + 1, dtype=float) + (0.5 if swap_kind else 0.0)
    nums_a = np.arange(0, N // 2, dtype=float) + 0.5
    W_p = np.array([float(np.sum(wp[mp == v])) for v in nums_p]) / (tot if tot > 0 else 1.0)
    W_a = np.array([float(np.sum(wa[ma == v])) for v in nums_a]) / (tot if tot > 0 else 1.0)
    top_p = (N // 2 - 1, N // 2 - 2)
    top_a = ((N - 1) / 2.0, (N - 3) / 2.0)
    ftp = float(sum(W_p[nums_p == v].sum() for v in top_p))
    fta = float(sum(W_a[nums_a == v].sum() for v in top_a))
    mbar = float(np.sum(nums_p * W_p) + np.sum(nums_a * W_a))
    return dict(numbers_p=nums_p, w_p=W_p, numbers_a=nums_a, w_a=W_a, f_top=ftp + fta, f_top_periodic=ftp,
                f_top_anti=fta, m_bar=mbar, total=tot)


def o9(pg, D, shift_nodes=0):
    """O9: the fractions of ||D||_G^2 at the nodes in the radial bands (bounded by 1e-5, 1e-3, 1e-2, 0.1, 1, 4);
    shift_nodes: C-9 (h)'s failing input (every band edge moved by one node)"""
    per = np.einsum("kje->k", pg.Gs * D * D)
    tot = float(np.sum(per))
    band = np.searchsorted(np.asarray(RADIAL_EDGES), pg.r, side="right")
    if shift_nodes:
        band = np.concatenate([band[shift_nodes:], np.full(shift_nodes, band[-1])])
    fr = [float(np.sum(per[band == b]) / tot) if tot > 0 else 0.0 for b in range(len(RADIAL_EDGES) + 1)]
    names = ["<1e-5", "1e-5..1e-3", "1e-3..1e-2", "1e-2..0.1", "0.1..1", "1..4", ">=4"]
    return dict(zip(names, fr))


def o8(pg, X, line):
    wb = weights_by_number(pg, X - line)
    return dict(f_top=wb["f_top"], f_top_periodic=wb["f_top_periodic"], f_top_anti=wb["f_top_anti"],
                m_bar=wb["m_bar"], w_p=wb["w_p"], w_a=wb["w_a"])


def end_flags(pg, X, line, rec):
    """the flags of section 4's table at an end or a stop: AT THE ANGULAR LIMIT (more than 1e-3 of the change at the
    two top numbers of either kind), REACHES THE WALL, AT THE INNER CUT (M5.74 section 4), ENERGY ROSE"""
    D = X - line
    wb = weights_by_number(pg, D)
    tot = pg.gnorm2(D)
    wall = float(pg.gnorm2(D * (pg.r >= 4.0)[:, None, None]) / tot) if tot > 0 else 0.0
    cutf = float(pg.gnorm2(D * (pg.r < 1e-5)[:, None, None]) / tot) if tot > 0 else 0.0
    flags = []
    if wb["f_top_periodic"] > F_TOP_FLAG or wb["f_top_anti"] > F_TOP_FLAG:
        flags.append("AT THE ANGULAR LIMIT")
    if wall > F_WALL:
        flags.append("REACHES THE WALL")
    if cutf > F_CUT:
        flags.append("AT THE INNER CUT")
    if rec.get("energy_rose"):
        flags.append("ENERGY ROSE")
    return flags, dict(wall_fraction=wall, cut_fraction=cutf)


# ============================================================================= the runs (section 3)
def run_specs():
    """the 18 runs of section 9, longest first: the A48 runs, the A36 runs, the B24 runs, then A24 (R1, R2, C-7)"""
    sp = []
    for res in ("A48", "A36", "B24"):
        for vec in ("dir", "time"):
            sp.append(dict(id=f"R1_{res}_{vec}+", route="R1", res=res, vec=vec, sign=1, seed=SEED_N, kind="record"))
    for vec in ("dir", "time"):
        sp.append(dict(id=f"R1_A24_{vec}+", route="R1", res="A24", vec=vec, sign=1, seed=SEED_N, kind="record"))
    sp.append(dict(id="R1_A24_dir+_n0", route="R1", res="A24", vec="dir", sign=1, seed=None, kind="code_control"))
    sp.append(dict(id="R1_A24_dir-_n0", route="R1", res="A24", vec="dir", sign=-1, seed=None, kind="code_control"))
    sp.append(dict(id="R1_A24_time+_n0", route="R1", res="A24", vec="time", sign=1, seed=None, kind="time_n0"))
    sp.append(dict(id="R1_A24_dir-", route="R1", res="A24", vec="dir", sign=-1, seed=SEED_N, kind="second_sign"))
    for vec in ("dir", "time"):
        sp.append(dict(id=f"R1_A24_{vec}+_n7577", route="R1", res="A24", vec=vec, sign=1, seed=SEED_N2,
                       kind="second_seed"))
    for vec in ("dir", "time"):
        sp.append(dict(id=f"R2_A24_{vec}+", route="R2", res="A24", vec=vec, sign=1, seed=SEED_N, kind="route_two"))
    sp.append(dict(id="C7_A24_s2", route="C7", res="A24", vec=None, sign=1, s=1e-2, seed=None, kind="c7"))
    sp.append(dict(id="C7_A24_s0", route="C7", res="A24", vec=None, sign=1, s=1.0, seed=None, kind="c7"))
    return sp


def spec_of(rid):
    for s_ in run_specs():
        if s_["id"] == rid:
            return s_
    raise KeyError(rid)


def start_of(spec, kdir, setup=None):
    """(E3): the start, its pieces, nu_0 and the seed w (the metric M formed here, once per run)"""
    kdir = Path(kdir)
    L, line, pg, F = setup if setup is not None else setup_res(spec["res"])
    car = read_json(kdir / "items" / f"carry_{spec['res']}.json")
    car24 = read_json(kdir / "items" / "carry_A24.json")
    vz = load_npz(kdir / "carry" / f"vectors_{spec['res']}.npz")
    Z = vz["Z_dir"] if spec["vec"] == "dir" else vz["Z_time"]
    a = car["vectors"][spec["vec"]]["a"]
    V = KK.kick_field(pg, Z)
    seed_for_scale = spec["seed"] if spec["seed"] is not None else SEED_N
    a24 = car24["vectors"][spec["vec"]]["a"]
    scale = N_REL * a24 / car24["n_norm"][str(seed_for_scale)]
    nfield = scale * common_field(pg, seed_for_scale)
    n = np.zeros_like(line) if spec["seed"] is None else nfield
    X0 = line + spec["sign"] * a * V + n
    Mb = metric_band(F, line)
    x_line = pg.pack(line)
    # nu_0 = ||n||_M on the run's resolution (the n = 0 runs: the same number, n of the kick on A24 = this grid)
    nu0 = mnorm(Mb, pg.pack(line + nfield) - x_line)
    n0 = spec["seed"] is None
    w = seed_w(pg, line, Mb, spec["vec"], n0, nu0)
    return dict(L=L, line=line, pg=pg, F=F, V=V, n=n, nfield=nfield, a=a, X0=X0, scale=scale, Mb=Mb, x_line=x_line,
                nu0=nu0, w=w, carry=car)


def end_readouts(F, X, X0, line, spec, nfield, E_line, rec, counts_H=None, lab=True, rho09=0.3791):
    """at an end or a stop: O8 to O10, M5.74's readouts (E6) and O1 to O7 of section 5, the flags, the counts at three
    shifts"""
    pg = F.pg
    out = dict(o8=o8(pg, X, line), o9=o9(pg, X - line))
    out["o10"] = F.o10(X, lab=lab)
    flags, fx = end_flags(pg, X, line, rec)
    out.update(flags=flags, **fx)
    D = -F.delta_X(X)
    rd = KK.readouts(pg, X, X0, line, rho09, spec.get("vec"), nfield, D)
    rd.pop("profiles", None)
    out["m574_readouts"] = rd
    out["sections"] = None
    if counts_H is not None:
        blk = band_to_blocks(counts_H, pg)
        out["counts"] = {str(s_): dict(zip(("count", "singular"), KK.count_rings(blk, s_))) for s_ in SHIFTS}
        del blk
    return out


def read_json_safe(p, default):
    try:
        return read_json(p)
    except Exception:  # noqa: BLE001
        return default


_ITEM_LOCK = None


def run_item(rid, out, kdir):
    """one run of the pool. It ALWAYS ends by writing out/result.json (atomic), whatever happened."""
    out, kdir = Path(out), Path(kdir)
    out.mkdir(parents=True, exist_ok=True)
    bad = foreign_records(kdir, IDENTITY, sub=rid)
    if bad:
        raise SystemExit(f"{rid}: refused: records of another frozen identity: " + ", ".join(bad[:5]))
    global _ITEM_LOCK
    _ITEM_LOCK = item_lock(out)
    if _ITEM_LOCK is None:
        raise SystemExit(f"{rid}: refused: another worker holds this item")
    old = out / "result.json"
    if old.exists():
        o = read_json(old)
        if o.get("code_fault"):
            raise SystemExit(f"{rid}: a faulted item is never resumed")
        if o.get("identity") != IDENTITY:
            raise SystemExit(f"{rid}: a record of another frozen identity is there")
        if o.get("final"):
            return o
    signal.signal(signal.SIGTERM, KK._on_term)
    signal.signal(signal.SIGINT, KK._on_term)
    cap_f = kdir / "cap_epoch.txt"
    KK.Flags.cap_epoch = float(cap_f.read_text().strip()) if cap_f.exists() else None
    spec = spec_of(rid)
    rec = dict(item=rid, spec=spec, code_fault=False, started_epoch=time.time(), final=False)
    try:
        cut = read_json(kdir / "items" / "cut.json") if (kdir / "items" / "cut.json").exists() else {}
        cap = int(cut.get("r1_cap", DS.R1_CAP))
        if spec["route"] == "C7":
            rec.update(c7_run(spec, out, kdir, cap))
        else:
            st = start_of(spec, kdir)
            pg, F, line, X0 = st["pg"], st["F"], st["line"], st["X0"]
            E_line = F.E_line
            dE0 = F.delta_X(X0)
            rec.update(a=st["a"], n_scale=st["scale"], E_line=E_line, dE_start=dE0, nu0=st["nu0"],
                       n_norm_G=float(np.sqrt(pg.gnorm2(st["n"]))), o8_start=o8(pg, X0, line))
            if not dE0 < 0.0:
                rec.update(word="NOT A DESCENT START", final=True)
                return rec
            n0 = spec["seed"] is None
            flip = KK.flip_signs(FLIP_D, pg) if spec["kind"] == "code_control" else None
            mask = None
            if n0:
                mask = KK.flip_signs(FLIP_T if spec["vec"] == "dir" else FLIP_D, pg) > 0
            prob = RecordProblem(F, st["Mb"], st["x_line"], st["nu0"], st["w"], flip=flip, sector_mask=mask,
                                 want_mfac=(spec["route"] == "R2"))
            x0 = pg.pack(X0)

            def on_step(x):
                return o8(pg, pg.unpack(x), line)
            if spec["route"] == "R1":
                res = DS.trust_region(prob, x0, out / "state_R1.npz", cap=cap, tag="R1", on_step=on_step)
            else:
                res = DS.route_two(prob, x0, out, cap=int(cut.get("r2_cap", DS.R2_CAP)),
                                   tr_cap=int(cut.get("r2_tr_cap", DS.R2_TR_CAP)), on_step=on_step)
            xe = res["x"]
            Xe = pg.unpack(xe)
            stt = res.get("state") or {}
            if res["word"] not in ("CUT", "SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD"):
                # section 1: the checks at the end or stop of the route; a miss stops the run with the check's word,
                # and the last state that met the check is the record's state (printed; it enters no rule), the
                # state that missed saved beside
                f4e = F.check_f4(Xe)
                f5e = F.check_f5(Xe)
                rec["checks_at_end"] = dict(f4=f4e, f5=f5e)
                if not (f4e["held"] and f5e["held"]):
                    which = "F4" if not f4e["held"] else "F5"
                    save_npz(out / "end_missed.npz", X=Xe)
                    rec["route_word"] = res["word"]
                    res = dict(res, word="SAMPLING NOT HELD" if which == "F4" else "RADIAL SAMPLING NOT HELD",
                               reason=f"missed at the end or stop of the route ({res['word']}); the last state that "
                               f"met the check printed")
                    lo = (res.get("last_ok") or {}).get(which)
                    xe = load_npz(lo)["x"] if lo and Path(lo).exists() else pg.pack(X0)
                    Xe = pg.unpack(xe)
            rec.update(word=res["word"], grade=res.get("grade"), reason=res.get("reason"),
                       decrement=res.get("decrement"), E_end=res.get("E_end"), E_start_tr=res.get("E_start"),
                       rose_at_end=res.get("rose_at_end"), phase1=res.get("phase1"),
                       route=dict(steps=stt.get("step"), accepted=stt.get("accepted"), negcurv=stt.get("negcurv"),
                                  nfact=stt.get("nfact"), nsolve=stt.get("nsolve"), resumes=stt.get("resumes"),
                                  r_start=stt.get("r_start"), history=stt.get("history"), newton=stt.get("newton"),
                                  o8_steps=stt.get("o8")),
                       f4=stt.get("f4"), f5=stt.get("f5"), other_count=res.get("other_count"))
            rec["energy_rose"] = bool(any(h_.get("energy_rose") for h_ in (stt.get("history") or []))
                                      or (dE0 is not None and res.get("E_end") is not None
                                          and res["E_end"] > dE0 + DS.ROSE_BOUND * abs(E_line)))
            if flip is not None:
                rec["hashes"] = prob.hashes
            Phi = dE0 - F.delta_X(Xe)
            rec.update(Phi=Phi, Delta_end=F.delta_X(Xe), D=-F.delta_X(Xe))
            save_npz(out / "end.npz", X=Xe, X0=X0)
            rec["end_sha256"] = KK.sha_file(out / "end.npz")
            if res["word"] != "CUT":
                ce = rec.get("checks_at_end") or {}
                rec["checks_held_every"] = bool(
                    rec["word"] not in ("SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD")
                    and all(c_["held"] for c_ in (rec["f4"] or [])) and all(c_["held"] for c_ in (rec["f5"] or []))
                    and all(c_["held"] for c_ in ce.values())
                    and all(c_["held"] for c_ in ((res.get("phase1") or {}).get("f4") or [])))
                H = F.hessian(Xe)
                rec["readouts"] = end_readouts(F, Xe, X0, line, spec, st["nfield"], E_line, rec, counts_H=H,
                                               rho09=float(st["carry"]["rho09"]))
                del H
                sec = KK.sections(pg, Xe, line)
                save_npz(out / "sections.npz", **{k_: np.asarray(v_) for k_, v_ in sec.items()})
            # ENERGY ROSE is the run's recorded outcome (the driver writes K/ENERGY_ROSE naming the run and goes on;
            # the words read it by section 7's rule 2)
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


def c7_run(spec, out, kdir, cap):
    """C-7: on A24 the line displaced along M5.74's smooth bump of the trace in its own sector, R1 with its end test on
    that subspace: RETURNS TO THE LINE at s = 1e-2 and 1; its failing input, the end test over all ten entries at the
    same end (the line must not pass it: its count below -1e-5 is L5's)"""
    L, line, pg, F = setup_res("A24")
    car24 = read_json(Path(kdir) / "items" / "carry_A24.json")
    nu0 = float((car24.get("nu0") or carry_nu0(kdir))["dir"])
    prob = SectorProblem(F, line, nu0)
    rr = pg.r
    bump = np.zeros(pg.Nr)
    pos = rr > 0
    bump[pos] = np.exp(-0.5 * (np.log(rr[pos]) - np.log(RHO_BAR)) ** 2)
    bump[-1] = 0.0
    Vb = np.zeros_like(line)
    Vb[:, :, 0] = bump[:, None]
    Vb /= np.sqrt(pg.gnorm2(Vb))
    ks = int(np.argmax(np.abs(Vb[:, 0, 0])))
    a = float(spec["s"] * L["X10"][ks, 1] / abs(Vb[ks, 0, 0]))
    X0 = line + a * Vb
    res = DS.trust_region(prob, prob.sub.pack(X0), Path(out) / "state_C7.npz", cap=cap, tag="C7")
    Xe = prob.sub.X(res["x"])
    dist = float(np.sqrt(pg.gnorm2(Xe - line)))
    E_end = F.delta_X(Xe)
    ret = bool(res["word"] == "ENDPOINT" and dist <= 1e-3 * a and abs(E_end) <= 1e-8 * abs(F.E_line))
    Hf = F.hessian(Xe, sigma_g=DS.SIG_B)
    full_ok = EN.band_factor(Hf, overwrite=True) is not None
    del Hf
    cnt = count_band(pg, F.hessian(Xe), -1e-5)
    st = res.get("state") or {}
    return dict(a=a, word=res["word"], grade=res.get("grade"), reason=res.get("reason"), dist_G=dist,
                dist_over_a=dist / a, dE=E_end, returns=ret, c7_word=("RETURNS TO THE LINE" if ret else "NO RETURN"),
                failing_input=dict(end_test_all_entries_passes=bool(full_ok), count_below=cnt[0],
                                   fails=bool(not full_ok)),
                steps=st.get("step"), n_sector=prob.sub.n)


# ============================================================================= the carry (section 2)
def carry(res, out_dir):
    """M5.74 section 2 on one resolution with (F1): L1 to L6, the vectors recomputed by the read's code, the pre-test
    (E4) with M5.73's lab_change beside it; the vectors saved for the runs; the norms of n"""
    grid, N = RES[res]
    out_dir = Path(out_dir)
    rec = dict(item=f"carry {res}", res=res, grid=grid, nphi=N, checks={}, vectors={})
    L = KK.load_line(grid)
    rec.update(profile=L["dir"], profile_sha256=L["sha"], profile_sha256_due=L["sha_due"], hash_ok=L["ok"])
    if not L["ok"]:
        rec.update(word="NOT CARRIED", reason="the stored profile's hash differs from its end file",
                   missed=["the stored profile's hash"])
        return rec
    L_, line, pg, F = setup_res(res, L)
    r, X10, end = L["r"], L["X10"], L["end"]
    x_line = pg.pack(line)
    rec.update(n_unknowns=pg.n, bandwidth=pg.kd, rho09=end["rho_0.9"])
    E3N = F.E_line
    E1N = pg.energy(line, need_grad=False)
    hsE = HX.local_hessians(X10, r, CFG, sel=HX.SEL_NONE, order=1)
    Eg = HX.energy_G(r, hsE["e"])[0]
    rec["E_line"] = E3N
    rec["checks"]["L1"] = dict(E_F1=E3N, IE_G=Eg, rel=abs(E3N - Eg) / abs(Eg), bar=L1_BAR,
                               E_continued_stored=end["continuation"]["E_continued"],
                               met=bool(abs(E3N - Eg) <= L1_BAR * abs(Eg)))
    rec["checks"]["L6"] = dict(E_F1=E3N, E1_N=E1N, rel=abs(E3N - E1N) / abs(E1N), bar=L6_BAR,
                               met=bool(abs(E3N - E1N) <= L6_BAR * abs(E1N)))
    hs = HX.local_hessians(X10, r, CFG)
    bm = HX.block_matrices(hs, r, KK.ANTI, KK.NU, True)
    Zs = {}
    for which in ("dir", "time"):
        v = KK.stored_value(end, which)
        vr = dict(stored_k=v["k"], mu=float(v["value"]), content_stored=v["content"])
        z = HX.inverse_vector(bm, v["value"], seed=KK.SEED_V)
        cont = HX.vector_content(bm, z, end["rho_0.9"])
        ok, why = C73.content_matches(v["content"], cont)
        vr["content_recomputed"] = cont
        vr["L3"] = dict(met=bool(ok), reason=why, bar=L3_BAR)
        Z = np.zeros((pg.Nr, 4), complex)
        Z[:z.shape[0]] = z
        vr["other_pair_weight"] = float(cont["f_E"].get(KK.VEC["time" if which == "dir" else "dir"]["group"], 0.0))
        Zk = KK.sector_Z(Z, which)
        Zs[which] = Zk
        a2, lad = KK.amp_of(Zk, X10, S_REC)
        vr.update(ladder=lad, a=a2, a_pre=[KK.amp_of(Zk, X10, s)[0] for s in S_PRE])
        rec["vectors"][which] = vr
    save_npz(out_dir / f"vectors_{res}.npz", Z_dir=Zs["dir"], Z_time=Zs["time"], r=r)
    E, g = F.delta_grad(x_line)
    ab = F.hessian(line)
    for which in ("dir", "time"):
        V = KK.kick_field(pg, Zs[which])
        xv = pg.pack(line + V) - x_line
        q = float(xv @ EN.band_matvec(ab, xv) / (xv @ (pg.Gx * xv)))
        mu = rec["vectors"][which]["mu"]
        rec["vectors"][which]["L4"] = dict(quotient=q, mu=mu, rel=abs(q / mu - 1.0), bar=L4_BAR,
                                           met=bool(abs(q / mu - 1.0) <= L4_BAR))
    cnt, sing = count_band(pg, ab, -1e-5)
    rec["checks"]["L5"] = dict(count=cnt, singular=sing, expected=L5_DUE[res], met=bool((not sing) and
                                                                                      cnt == L5_DUE[res]))
    ab[pg.kd] += PRECOND_SHIFT * pg.Gx
    c = EN.band_factor(ab, overwrite=True)
    del ab
    if c is None:
        rec["checks"]["L2"] = dict(met=False, reason="the factorization of H + 10 G failed")
    else:
        d = EN.band_solve(c, g)
        dec = 0.5 * float(g @ d)
        rec["checks"]["L2"] = dict(half_decrement=dec, over_E=dec / abs(E3N), bar=L2_BAR,
                                   met=bool(0.0 <= dec <= L2_BAR * abs(E3N)))
    del c
    prm73 = C73.prm_of(CFG)
    for which in ("dir", "time"):
        vr = rec["vectors"][which]
        mu = vr["mu"]
        V = KK.kick_field(pg, Zs[which])
        pre = []
        for s, a in zip(S_PRE, vr["a_pre"]):
            dp = F.delta_X(line + a * V)
            dm = F.delta_X(line - a * V)
            pre.append(dict(s=s, a=a, dE_plus=dp, dE_minus=dm, odd=dp - dm, R=(dp + dm) / (mu * a * a)))
        vr["pretest"] = dict(rows=pre, word=KK.word_pretest([p_["R"] for p_ in pre]))
        amps = np.array(vr["a_pre"])
        g2 = C73.gnorm2(r, KK.ANTI, Zs[which])
        dEl = C73.lab_change(r, X10, prm73, KK.NU, KK.ANTI, Zs[which], np.concatenate([amps, -amps]))
        Rl = (dEl[:3] + dEl[3:]) / (mu * g2 * amps ** 2)
        vr["pretest_lab"] = dict(R=Rl, g2=g2, word=KK.word_pretest(Rl))
    rec["n_norm"] = {str(sd): float(np.sqrt(pg.gnorm2(common_field(pg, sd)))) for sd in (SEED_N, SEED_N2)}
    checks_ok = all(rec["checks"][k]["met"] for k in ("L1", "L2", "L5", "L6"))
    for which in ("dir", "time"):
        vr = rec["vectors"][which]
        vr["carried"] = bool(checks_ok and vr["L3"]["met"] and vr["L4"]["met"])
    rec["word"] = None if checks_ok else "NOT CARRIED"
    rec["missed"] = [k for k in ("L1", "L2", "L5", "L6") if not rec["checks"][k]["met"]]
    for which in ("dir", "time"):
        vr = rec["vectors"][which]
        vr["missed"] = rec["missed"] + [k for k in ("L3", "L4") if not vr[k]["met"]]
    return rec


def carry_nu0(kdir):
    """nu_0 on A24 for C-7's seed: ||n||_M of the pair-to-director kick's n (written into carry_A24)"""
    L, line, pg, F = setup_res("A24")
    car = read_json(Path(kdir) / "items" / "carry_A24.json")
    Mb = metric_band(F, line)
    out = {}
    for vec in ("dir", "time"):
        scale = N_REL * car["vectors"][vec]["a"] / car["n_norm"][str(SEED_N)]
        out[vec] = mnorm(Mb, pg.pack(line + scale * common_field(pg, SEED_N)) - pg.pack(line))
    return out


def not_run_reason(spec, carries):
    car = carries.get(spec["res"])
    if car is None:
        return "no carry record"
    miss = list(car.get("missed") or [])
    if spec.get("vec") is not None:
        vr = (car.get("vectors") or {}).get(spec["vec"])
        # an empty list of misses is a reading (nothing missed); the fallback only where the vector's record, or its
        # list, is absent
        vmiss = vr.get("missed") if isinstance(vr, dict) and vr.get("missed") is not None else \
            ["the vector not recomputed"]
        miss += [m_ for m_ in vmiss if m_ not in miss]
    return ", ".join(miss) if miss else None


# ============================================================================= (F8) and the words (sections 5, 7)
def agree75(desc):
    """M5.74 section 6's description across resolutions (A36 added): the split, the flags, the sector, Sigma, the
    carrying eigenvalue and its signs, A_ps, the tilt, the core's zero; a reading that is missing makes the clause
    not met and is named; returns (agrees, what differs)"""
    r0 = desc.get("A24") or {}
    diff = []

    def num(d, k):
        v = d.get(k)
        return v if isinstance(v, (int, float)) and v == v else None
    for res in ("A36", "A48", "B24"):
        d = desc.get(res) or {}
        if d.get("split") is None or r0.get("split") is None or d["split"] != r0["split"] or \
                sorted(d.get("flags") or []) != sorted(r0.get("flags") or []):
            diff.append(f"{res}: the split or the flags differ (or a split is missing)")
        if d.get("sector") != r0.get("sector"):
            diff.append(f"{res}: the sector reading differs")
        s0, s1 = num(r0, "Sigma"), num(d, "Sigma")
        if s0 is None or s1 is None or abs(s1 - s0) > 0.1 * s0:
            diff.append(f"{res}: Sigma beyond 0.1 of A24's (or missing)")
        if d.get("carrier") != r0.get("carrier") or list(d.get("carrier_signs") or []) != \
                list(r0.get("carrier_signs") or []):
            diff.append(f"{res}: the carrying eigenvalue or its sign differs")
        a0, a1 = num(r0, "A_ps"), num(d, "A_ps")
        if a0 is None or a1 is None or (a0 <= 1e-3) != (a1 <= 1e-3) or (a0 > 1e-3 and not 0.5 <= a1 / a0 <= 2.0):
            diff.append(f"{res}: A_ps off its bar (or missing)")
        t0, t1 = num(r0, "tilt_max"), num(d, "tilt_max")
        if t0 is None or t1 is None or abs(t1 - t0) > 0.1 * t0:
            diff.append(f"{res}: the largest tilt beyond 0.1 of A24's (or missing)")
        z0, z1 = num(r0, "zero_radius"), num(d, "zero_radius")
        if z0 is None or z1 is None or not ((z0 < 1e-3 and z1 < 1e-3) or abs(z1 - z0) <= 0.1 * z0):
            diff.append(f"{res}: the radius of the core's zero differs (or missing)")
    return (not diff), diff


ENDPOINT_WORDS = ("ENDPOINT",)


def is_end(run):
    return bool(run is not None and run.get("word") in ENDPOINT_WORDS)


def _num(v):
    return v if isinstance(v, (int, float)) and v == v else None


def ladder_rule(rungs, E_line, r2=None, rungs_needed=RES_ORDER, angle_rungs=ANGLE_RUNGS, with_description=True,
                no_convergence=False, r2_cut=False):
    """(F8) per record kick: rungs[res] = dict(word, f_top, m_bar, Phi, Delta, held (F4 and F5 at every check),
    desc (the description, or None where it does not apply), flags); r2 = dict(same: bool) or None. A flag AT THE
    ANGULAR LIMIT or AT THE INNER CUT on any rung excludes A MINIMUM ON THE LADDER (M5.74 section 4, kept by section
    4's table; section 7, the end, rule 7). A reading that is missing makes its clause not met, named.
    no_convergence: C-13's failing input. Returns (outcome, the clauses met and missed)."""
    E_abs = abs(E_line)
    miss_min = []
    if not all(is_end(rungs.get(r_)) for r_ in rungs_needed):
        miss_min.append("an endpoint on every resolution")
    else:
        fl = sorted({f_ for r_ in rungs_needed for f_ in ((rungs[r_].get("desc") or {}).get("flags") or
                                                          rungs[r_].get("flags") or [])
                     if f_ in ("AT THE ANGULAR LIMIT", "AT THE INNER CUT")})
        if fl:
            miss_min.append("no flag at the grid's limits: " + ", ".join(fl))
        if with_description:
            ok, diff = agree75({r_: rungs[r_].get("desc") or {} for r_ in rungs_needed})
            if not ok:
                miss_min.append("the description agreeing across the resolutions: " + "; ".join(diff))
        if not all(_num(rungs[r_].get("f_top")) is not None and rungs[r_]["f_top"] <= 1e-3 for r_ in rungs_needed):
            miss_min.append("f_top <= 1e-3 on each")
        P48 = _num(rungs[angle_rungs[-1]].get("Phi"))
        if not no_convergence:
            if P48 is None or not all(_num(rungs[r_].get("Phi")) is not None and abs(rungs[r_]["Phi"] - P48) <=
                                      1e-2 * P48 for r_ in angle_rungs[:-1]):
                miss_min.append("the fall converged")
        if not r2_cut:
            if r2 is None or not r2.get("same"):
                miss_min.append("R2 on A24 at the same endpoint")
    if not miss_min:
        return "A MINIMUM ON THE LADDER", dict(missed=[])
    miss_mov = []
    for r_ in angle_rungs:
        ru = rungs.get(r_)
        if ru is None or ru.get("word") in (None, "NOT RUN", "SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD") or \
                _num(ru.get("Phi")) is None:
            miss_mov.append(f"{r_}: no end or stop")
            continue
        if not ru.get("held"):
            miss_mov.append(f"{r_}: (F4) or (F5) not held at every check")
        if _num(ru.get("f_top")) is None or not ru["f_top"] >= 0.1:
            miss_mov.append(f"{r_}: f_top below 0.1 (or missing)")
        if _num(ru.get("Delta")) is None or not ru["Phi"] > 1e-2 * abs(ru["Delta"]) + 1e-11 * E_abs:
            miss_mov.append(f"{r_}: the fall not resolved above the sampling")
    if not miss_mov:
        mb = [_num(rungs[r_].get("m_bar")) for r_ in angle_rungs]
        if mb[0] is None or mb[1] is None or not mb[0] > 0 or not mb[1] / mb[0] >= 1.25:
            miss_mov.append("m_bar_36 / m_bar_24 below 1.25 (or a mean number missing or zero)")
        if mb[1] is None or mb[2] is None or not mb[1] > 0 or not mb[2] / mb[1] >= 1.16:
            miss_mov.append("m_bar_48 / m_bar_36 below 1.16 (or a mean number missing or zero)")
    if not miss_mov:
        return "MOVES TO THE GRID'S LIMIT", dict(missed_minimum=miss_min)
    return "NOT DECIDED", dict(missed_minimum=miss_min, missed_moves=miss_mov)


def words(ctx):
    """the words of section 7 from the context: ctx['runs'][res][vec] (the R1 records), ctx['r2'][vec] (with 'same'
    and 'apart'), ctx['controls'], ctx['carry'], ctx['seed2'][vec], ctx['cut'], E_line. C-7 not met withholds every
    word that rests on an endpoint; a sampling miss withholds a word only on a run that word needs (MOVES TO THE
    GRID'S LIMIT and FALLS ON EVERY RUNG need R1 on A24, A36, A48); the second seed's qualifier and the flags
    REACHES THE WALL and ENERGY ROSE are carried into the sentence of whatever word is given."""
    out = dict(kicks={}, choices=None)
    failed = sorted(c for c in GUARDS_WORDS if not (ctx["controls"].get(c) or {}).get("met"))
    c7_failed = not (ctx["controls"].get("C-7") or {}).get("met")
    E_line = abs(ctx["E_line"])          # section 7's bars use the absolute value
    cut = ctx.get("cut") or {}
    r2_cut = "route_two" in cut.get("cut_kinds", [])
    seed_cut = "second_seed" in cut.get("cut_kinds", [])
    SAMP = ("SAMPLING NOT HELD", "RADIAL SAMPLING NOT HELD")
    for vec in ("dir", "time"):
        rr = {res: ctx["runs"][res].get(vec) for res in RES_ORDER}
        r2 = (ctx.get("r2") or {}).get(vec)
        outcome, why = ladder_rule(rr, E_line, r2, r2_cut=r2_cut)
        if outcome == "MOVES TO THE GRID'S LIMIT":
            need = [rr[res] for res in ANGLE_RUNGS]
        else:
            need = [rr[res] for res in RES_ORDER] + ([] if r2_cut else [r2])
        sampling_miss = any((x_ or {}).get("word") in SAMP for x_ in need)
        pre_ok = all(ctx["carry"][res]["vectors"][vec]["pretest"]["word"] == "MET" for res in RES_ORDER)
        # section 7, the energy, rule 2: ENERGY ROSE on any run started from this kick (its R1 runs on the four
        # resolutions, R2, the second seed, the second sign, the n = 0 runs), with no limit to the runs a word needs
        rose_runs = list((ctx.get("rose") or {}).get(vec) or [])
        rose_runs += [f"R1_{res}" for res in RES_ORDER if (rr[res] or {}).get("energy_rose")]
        if (r2 or {}).get("energy_rose"):
            rose_runs.append("R2_A24")
        rose_runs = sorted(set(rose_runs))
        rose = bool(rose_runs)
        Phi = {res: _num((rr[res] or {}).get("Phi")) for res in RES_ORDER}
        eP = (sum(abs(Phi[r_] - Phi["A24"]) for r_ in RES_ORDER if r_ != "A24")
              if all(v_ is not None for v_ in Phi.values()) else None)
        kw = dict(outcome=outcome, outcome_why=why, falls=Phi, e_Phi=eP)
        # the energy
        if sampling_miss:
            ew, en = "NOT DECIDED", "SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD on a run the word needs"
        elif failed or not pre_ok or rose:
            ew, en = "NOT DECIDED", "; ".join((["a guarding control not met: " + ", ".join(failed)] if failed else [])
                                              + ([] if pre_ok else ["the pre-test not MET on a resolution"])
                                              + (["ENERGY ROSE on " + ", ".join(rose_runs)] if rose else []))
        elif outcome == "A MINIMUM ON THE LADDER" and c7_failed:
            ew, en = "NOT DECIDED", "C-7 not met: the end test's return, on which every endpoint rests"
        elif outcome == "A MINIMUM ON THE LADDER" and eP is not None and Phi["A24"] > eP + 1e-8 * E_line:
            ew, en = "FALLS", ("resolved" if eP <= 0.1 * Phi["A24"] else "not resolved")
        elif outcome == "MOVES TO THE GRID'S LIMIT":
            ew, en = "FALLS ON EVERY RUNG", None
        else:
            ew, en = "NOT DECIDED", "; ".join(why.get("missed_minimum", []) + why.get("missed_moves", [])) or \
                "the fall not above its spread"
        kw["energy"] = dict(word=ew, note=en)
        # the end
        apart = (r2 or {}).get("apart")
        if sampling_miss:
            dw, dn = "NOT DECIDED", "SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD on a run the word needs"
        elif failed:
            dw, dn = "NOT DECIDED", "a guarding control not met: " + ", ".join(failed)
        elif apart:
            # rule 3 before rule 6: endpoints of R1 and R2 on A24 apart by the bars of section 4
            dw, dn = ("NOT DECIDED", "C-7 not met: the end test's return, on which every endpoint rests") if c7_failed \
                else ("NOT DECIDED", "the route decides the endpoint")
        elif outcome == "MOVES TO THE GRID'S LIMIT":
            dw, dn = "MOVES TO THE GRID'S LIMIT", "O2 to O9 printed at the end or stop"
        elif c7_failed and (outcome == "A MINIMUM ON THE LADDER" or all(is_end(rr[r_]) for r_ in RES_ORDER)):
            dw, dn = "NOT DECIDED", "C-7 not met: the end test's return, on which every endpoint rests"
        elif outcome == "A MINIMUM ON THE LADDER" and all(
                _num(rr[r_]["desc"].get("Sigma")) is not None and _num(rr[r_]["desc"].get("Sigma_start")) is not None
                and rr[r_]["desc"]["Sigma"] >= max(10.0 * rr[r_]["desc"]["Sigma_start"], 1e-6) for r_ in RES_ORDER):
            dec = all(_num(rr[r_]["desc"].get("A_ps")) is not None and rr[r_]["desc"]["A_ps"] <= 1e-3
                      for r_ in RES_ORDER)          # a missing A_ps is not read as decayed
            dw = "SPLITS THE SPECTATOR PAIR"
            dn = ("the pair-to-spectator amplitude decayed" if dec else "with a tilted core") + \
                f"; carried by {rr['A24']['desc']['carrier']}; sector: {rr['A24']['desc']['sector']}"
        elif outcome == "A MINIMUM ON THE LADDER":
            dw, dn = "ANOTHER ENDPOINT", "O2 to O5 printed"
        elif all(is_end(rr[r_]) for r_ in RES_ORDER):
            dw, dn = "NOT RESOLVED IN THE GRID", "; ".join(why.get("missed_minimum", []))
        else:
            dw, dn = "NOT CONVERGED", "; ".join(f"{r_}: {(rr[r_] or {}).get('word')} "
                                                f"({(rr[r_] or {}).get('reason')})" for r_ in RES_ORDER)
        if r2_cut and dw != "NOT DECIDED":
            dn = ((dn + "; ") if dn else "") + "one route"
        # the second seed (a print) and the flags carried into the sentences
        s2 = (ctx.get("seed2") or {}).get(vec)
        kw["seed2"] = s2
        carry_in = []
        if (s2 or {}).get("state") == "depends":
            carry_in.append("one of a family: the endpoint depends on the common perturbation at the level of 1e-6 "
                            "of the kick")
        wall = sorted(r_ for r_ in RES_ORDER if "REACHES THE WALL" in (((rr[r_] or {}).get("desc") or {}).get("flags")
                                                                       or (rr[r_] or {}).get("flags") or []))
        if wall:
            carry_in.append("REACHES THE WALL on " + ", ".join(wall))
        if rose:
            carry_in.append("ENERGY ROSE on " + ", ".join(rose_runs))
        if carry_in:
            add_e = [c_ for c_ in carry_in if c_ not in (en or "")]
            if add_e:
                en = ((en + "; ") if en else "") + "; ".join(add_e)
            dn = ((dn + "; ") if dn else "") + "; ".join(carry_in)
        kw["energy"] = dict(word=ew, note=en)
        kw["end"] = dict(word=dw, note=dn)
        out["kicks"][vec] = kw
    # the two spectator choices
    kd, kt = out["kicks"]["dir"], out["kicks"]["time"]

    def resolved(k):
        return k["energy"]["word"] == "FALLS" and (k["energy"]["note"] or "").startswith("resolved")
    s2bad = [v for v in ("dir", "time") if not seed_cut and (out["kicks"][v].get("seed2") or {}).get("state") in
             ("depends", "no endpoint", "not compared")]
    if not (resolved(kd) and resolved(kt)):
        note = "a kick whose energy word is not FALLS, resolved"
        if kd["energy"]["word"] == "FALLS ON EVERY RUNG" and kt["energy"]["word"] == "FALLS ON EVERY RUNG":
            note = "no endpoint; the falls on each rung: " + json.dumps(dict(dir=kd["falls"], time=kt["falls"]))
        out["choices"] = dict(word="NOT DECIDED", note=note)
    elif s2bad:
        why2 = {v: out["kicks"][v]["seed2"]["state"] for v in s2bad}
        out["choices"] = dict(word="NOT DECIDED", note="the second seed: " + ", ".join(
            f"{v}: {'an endpoint depends on the perturbation' if s_ == 'depends' else 'no endpoint from the second seed'}"
            for v, s_ in why2.items()))
    else:
        pd, pt = kd["falls"]["A24"], kt["falls"]["A24"]
        ed, et = kd["e_Phi"], kt["e_Phi"]
        if abs(pd - pt) <= ed + et + 1e-8 * E_line:
            out["choices"] = dict(word="EQUAL", note=None)
        elif abs(pd - pt) > 10.0 * (ed + et) + 1e-7 * E_line:
            out["choices"] = dict(word="DIFFERENT", note=("the pair-to-director fall the larger" if pd > pt
                                                          else "the pair-to-time fall the larger"))
        else:
            out["choices"] = dict(word="NOT DECIDED", note="between the two bars")
    out["against"] = against_statements(out)
    return out


def against_statements(w):
    """section 7's table against the registered expectation (2026-12-14) and the dated opinion (2026-12-15), and the
    table of the expectation of 2026-12-16 per record kick"""
    ch = w["choices"]
    e = {v: w["kicks"][v]["energy"]["word"] for v in ("dir", "time")}
    d = {v: w["kicks"][v]["end"] for v in ("dir", "time")}
    rows = {}
    both = all(e[v] == "FALLS" for v in e)
    if both and all(d[v]["word"] == "SPLITS THE SPECTATOR PAIR" for v in d) and ch["word"] == "EQUAL":
        dec = all(d[v]["note"].startswith("the pair-to-spectator amplitude decayed") for v in d)
        rows = (("agrees in full", "differs") if dec else
                ("agrees in the fall, the split and the equal energies; differs in the residual", "differs"))
    elif both and all(d[v]["word"] == "SPLITS THE SPECTATOR PAIR" for v in d) and ch["word"] == "DIFFERENT":
        rows = ("agrees in the fall and the split; differs in the equal energies",
                "agrees" if "director" in ch["note"] else "differs in the direction")
    elif both and all(d[v]["word"] == "ANOTHER ENDPOINT" for v in d) and ch["word"] == "EQUAL":
        rows = ("agrees in the fall and the equal energies; differs in the endpoint", "differs")
    elif both and all(d[v]["word"] == "ANOTHER ENDPOINT" for v in d) and ch["word"] == "DIFFERENT":
        rows = ("agrees in the fall; differs in the endpoint and the equal energies",
                "agrees" if "director" in ch["note"] else "differs in the direction")
    elif all(e[v] == "FALLS ON EVERY RUNG" for v in e) and all(d[v]["word"] == "MOVES TO THE GRID'S LIMIT"
                                                               for v in d) and ch["word"] == "NOT DECIDED":
        rows = ("agrees in the fall on each rung; no statement on the endpoint, which the descents did not reach",
                "no statement")
    else:
        rows = ("no statement either way", "no statement either way")
    third = {}
    for v in ("dir", "time"):
        oc = w["kicks"][v]["outcome"]
        third[v] = {"MOVES TO THE GRID'S LIMIT": "agrees, on the descents up to their caps",
                    "A MINIMUM ON THE LADDER": "differs"}.get(oc, "no statement")
    return dict(registered_2026_12_14=rows[0], opinion_2026_12_15=rows[1], expectation_2026_12_16=third)


# ============================================================================= the controls
def _ctl(cid, met, **kw):
    d = dict(control=cid, met=bool(met))
    d.update(kw)
    return d


def control_C1(grids=(("A", 24), ("A", 36), ("A", 48), ("B", 24), ("B", 36), ("B", 48))):
    """(F1) on the closed form (independent of the angle) against IE-G within 1e-13; failing input D_phi without
    (1/2)[J, .]"""
    rows = []
    for g, N in grids:
        r = HX.grid_r(g)
        X10 = HX.closed_X10(r, 0.03)
        line = KK.line_samples(X10, N)
        pg = KK.PG(r, N, CFG, line)
        F = EN.F1(pg, X10)
        E = F.E_line
        hs = HX.local_hessians(X10, r, CFG, sel=HX.SEL_NONE, order=1)
        Eg = HX.energy_G(r, hs["e"])[0]
        Y = F.S.to_n(line)
        Ef = F.S.pgE.energy(Y, need_grad=False, Kc=np.zeros((10, 10)))
        rows.append(dict(grid=g, nphi=N, nE=3 * N, E=E, IE_G=Eg, rel=abs(E - Eg) / abs(Eg),
                         fail_rel=abs(Ef - Eg) / abs(Eg)))
    met = all(r_["rel"] <= L1_BAR for r_ in rows)
    fails = all(r_["fail_rel"] > L1_BAR for r_ in rows)
    return _ctl("C-1", met, rows=rows, bar=L1_BAR, failing_input="D_phi without (1/2)[J, .]",
                failing_input_fails=fails)


def control_C2(seed=SEED_C2, nphi=24, nchk=60, h=1e-6, nr=20):
    """the gradient (F2) against central differences of (F1) on a toy field carried by 24 angles with content at
    every number (M5.74's toy: a uniform lab matrix with gaps of order one plus a random change of every unknown);
    failing input: the gradient on the 3N samples taken at every third sample in place of I^T"""
    rng = np.random.default_rng(seed)
    r = RUN74.toy_grid(n=nr)
    pg, x = RUN74.toy_field(r, nphi, rng)
    F = EN.F1(pg, np.zeros((pg.Nr, 10)))
    E, g = F.delta_grad(x)
    _, gY = F.S.pgE.energy(F.S.to_n(pg.unpack(x)), need_grad=True, X_ref=F.S.ref_n)
    gf = pg.adj(gY[:, ::F.mult, :])
    idx = rng.choice(pg.n, size=nchk, replace=False)
    fd = np.array([(F.delta(x + h * np.eye(1, pg.n, i)[0]) - F.delta(x - h * np.eye(1, pg.n, i)[0])) / (2 * h)
                   for i in idx])
    sc = float(np.max(np.abs(g)))
    err = float(np.max(np.abs(fd - g[idx])) / sc)
    errf = float(np.max(np.abs(fd - gf[idx])) / sc)
    return _ctl("C-2", err <= 1e-6, err=err, bar=1e-6, min_gap=RUN74.gauss_min_gap(pg, pg.unpack(x)), checked=nchk,
                seed=seed, failing_input="the 3N gradient taken at every third sample in place of I^T",
                failing_err=errf, failing_input_fails=bool(errf > 1e-6))


def control_C4(seed=SEED_C4, grids=("A", "B"), nphi=24, nr=20, nphi_a=12):
    """(a) H v of (F2) against central differences of the (F1) gradient at a toy point with gaps of order one
    (random v, seed 7582), within 1e-6; (b) at the closed form v^T H v on Re[Z e^{i nu phi}] against the read's block,
    1e-10 relative, nu = 1/2, 3/2, 7/2 and n = 0, 1, 3; failing input: the projection by the interpolation on N in
    place of 3N angles (the Hessian of (E1) on N angles against the differences of (a))"""
    rng = np.random.default_rng(seed)
    r = RUN74.toy_grid(n=nr)
    pg, x = RUN74.toy_field(r, nphi_a, rng)
    X10 = np.zeros((pg.Nr, 10))
    F = EN.F1(pg, X10)
    F1N = EN.F1(pg, X10, mult=1)
    X = pg.unpack(x)
    ab = F.hessian(X)
    abN = F1N.hessian(X)
    rows_a, fail_a = [], []
    for _ in range(3):
        v = rng.normal(size=pg.n)
        Hv = EN.band_matvec(ab, v)
        h = 1e-6
        fd = (F.delta_grad(x + h * v)[1] - F.delta_grad(x - h * v)[1]) / (2 * h)
        rows_a.append(float(np.max(np.abs(Hv - fd)) / np.max(np.abs(Hv))))
        fail_a.append(float(np.max(np.abs(EN.band_matvec(abN, v) - fd)) / np.max(np.abs(Hv))))
    met_a = all(e <= 1e-6 for e in rows_a)
    rows_b = []
    nums = ((0.5, KK.ANTI, True), (1.5, KK.ANTI, True), (3.5, KK.ANTI, True), (0.0, KK.PERIODIC, False),
            (1.0, KK.PERIODIC, True), (3.0, KK.PERIODIC, True))
    for g in grids:
        rg = HX.grid_r(g)
        X10g = HX.closed_X10(rg, 0.03)
        line = KK.line_samples(X10g, nphi)
        pgg = KK.PG(rg, nphi, CFG, line)
        Fg = EN.F1(pgg, X10g)
        x_line = pgg.pack(line)
        abg = Fg.hessian(line)
        hs = HX.local_hessians(X10g, rg, CFG)
        for nu, ents, cplx in nums:
            bm = HX.block_matrices(hs, rg, ents, nu, cplx)
            nb_, mb = bm["G"].shape
            z = rng.normal(size=(nb_, mb)) + (1j * rng.normal(size=(nb_, mb)) if cplx else 0.0)
            z = z * (bm["G"] > 0)
            q_read = float(np.real(np.einsum("ki,kij,kj->", np.conj(z), bm["D"], z)
                                   + 2 * np.einsum("ki,kij,kj->", np.conj(z[:-1]), bm["C"], z[1:])))
            Z = np.zeros((len(rg), mb), complex)
            Z[1:nb_] = z[1:]
            if bm["k0"]:
                Z[0] = bm["P0"] @ z[0, :bm["k0"]]
            V = np.zeros_like(line)
            V[:, :, list(ents)] = np.real(Z[:, None, :] * np.exp(1j * nu * pgg.phi)[None, :, None])
            xv = pgg.pack(line + V) - x_line
            q = float(xv @ EN.band_matvec(abg, xv))
            rows_b.append(dict(grid=g, number=nu, rel=abs(q - q_read) / abs(q_read)))
        del abg
    met_b = all(r_["rel"] <= 1e-10 for r_ in rows_b)
    return _ctl("C-4", met_a and met_b, a=rows_a, b=rows_b, seed=seed,
                failing_input="the projection by the interpolation on N in place of 3N angles", failing=fail_a,
                failing_input_fails=bool(any(f_ > 1e-6 for f_ in fail_a)))


def control_C5(n=20, seed=SEED_W, nu0=1e-6, work=None, cap=DS.R1_CAP, stable_m=-0.2, chain_n=200,
               stable_noise_seed=5, twowell_noise_seed=4):
    """(i) n decoupled double wells from the saddle: an endpoint, every |y_i| within 1e-10 of 1, the change within
    1e-12 of -n; (ii) the end test at y = 0: not an endpoint, its count below -sigma_b equal to n; (iii) a stable chain
    returns; (iv) M5.74's chain two-well: mirror endpoints (mirror distance at most 1e-4, M5.74's bar), energies
    within 1e-9. Failing inputs: (i) the step along negative curvature removed: the run stays at y = 0 for its cap;
    (ii) the end test on the decrement alone (it reads an endpoint). The chains' parameters are arguments so that a
    test can run the code at other inputs than the control's own"""
    work = Path(work or (KDIR / "cache" / "tmp" / f"c5_{os.getpid()}"))
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    out = {}
    try:
        P = WellsProblem(n, seed, nu0)
        res = DS.trust_region(P, np.zeros(n), work / "i.npz", cap=cap)
        y = res["x"]
        out["i"] = dict(word=res["word"], grade=res.get("grade"), steps=res["state"]["step"],
                        max_dev=float(np.max(np.abs(np.abs(y) - 1.0))), change=P.delta(y),
                        met=bool(res["word"] == "ENDPOINT" and np.max(np.abs(np.abs(y) - 1.0)) <= 1e-10
                                 and abs(P.delta(y) + n) <= 1e-12))
        resf = DS.trust_region(P, np.zeros(n), work / "i_f.npz", cap=cap, no_completion=True)
        out["i_failing"] = dict(word=resf["word"], steps=resf["state"]["step"],
                                at_saddle=bool(np.max(np.abs(resf["x"])) == 0.0),
                                fails=bool(resf["word"] != "ENDPOINT" and np.max(np.abs(resf["x"])) == 0.0
                                           and resf["state"]["step"] == cap))
        et = end_test_at(P, np.zeros(n))
        out["ii"] = dict(reading=et["word"], count=P.count(np.zeros(n), -DS.SIG_B),
                         met=bool(et["word"] is None and P.count(np.zeros(n), -DS.SIG_B) == n))
        etf = end_test_at(P, np.zeros(n), decrement_only=True)
        out["ii_failing"] = dict(reading=etf["word"], fails=bool(etf["word"] == "ENDPOINT"))
        Ps = ChainProblem(n=chain_n, m=stable_m)
        H0 = EN.band_to_dense(Ps.hess(np.zeros(Ps.n)))
        v = np.linalg.eigh(H0)[1][:, 0]
        x0 = 0.01 * v + 1e-8 * np.random.default_rng(stable_noise_seed).normal(size=Ps.n)
        Ps.set_scale(x0)
        rs = DS.trust_region(Ps, x0, work / "iii.npz", cap=cap)
        out["iii"] = dict(word=rs["word"], grade=rs.get("grade"), dist=float(np.linalg.norm(rs["x"])),
                          met=bool(rs["word"] == "ENDPOINT" and np.linalg.norm(rs["x"]) <= 1e-3 * np.linalg.norm(x0)))
        Pc = ChainProblem(n=chain_n, m=1.0)
        H0 = EN.band_to_dense(Pc.hess(np.zeros(Pc.n)))
        v = np.linalg.eigh(H0)[1][:, 0]
        noise = 1e-6 * 0.01 * np.random.default_rng(twowell_noise_seed).normal(size=Pc.n)
        ends = {}
        Pc.set_scale(0.01 * v + noise)
        for sg in (1, -1):
            r_ = DS.trust_region(Pc, sg * 0.01 * v + noise, work / f"iv_{sg}.npz", cap=cap)
            ends[sg] = r_
        Ep, Em = Pc.delta(ends[1]["x"]), Pc.delta(ends[-1]["x"])
        mir = float(np.linalg.norm(ends[-1]["x"] + ends[1]["x"]) / np.linalg.norm(ends[1]["x"]))
        out["iv"] = dict(words=[ends[1]["word"], ends[-1]["word"]], E_plus=Ep, E_minus=Em,
                         dE_rel=abs(Ep - Em) / abs(Ep), mirror=mir,
                         met=bool(ends[1]["word"] == "ENDPOINT" and ends[-1]["word"] == "ENDPOINT"
                                  and abs(Ep - Em) <= 1e-9 * abs(Ep) and mir <= 1e-4))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    met = all(out[k]["met"] for k in ("i", "ii", "iii", "iv"))
    fails = bool(out["i_failing"]["fails"] and out["ii_failing"]["fails"])
    return _ctl("C-5", met, parts=out, n=n, seed=seed, chains=dict(stable_m=stable_m, n=chain_n,
                                                                    noise_seeds=(stable_noise_seed,
                                                                                 twowell_noise_seed)),
                failing_input="(i) the step along negative curvature removed; (ii) the end test on the decrement "
                "alone", failing_input_fails=fails)


def end_test_at(P, x, decrement_only=False):
    """the end test at a state (both grades' first part: the factorization over all entries and the decrement)"""
    E, g = P.delta_grad(x)
    lin = DS.Lin(P.hess(x), P.Mb, P.G)
    P.E_start = E
    c = lin.factor(sigma_g=DS.SIG_B)
    dec = DS._decrement(lin, c, g) if c is not None else None
    et = DS._end_test(P, lin, x, E, g, c, dec, decrement_only=decrement_only)
    return dict(word=None if et is None else et["word"], record=et, factorizes=c is not None, decrement=dec)


def control_C8(sizes=(234, 354, 474)):
    """M5.74's C-8, unchanged (m5_74_run.control_C8), at the block sizes of 24, 36 and 48 angles; with L5 read on the
    carries"""
    return RUN74.control_C8(sizes=sizes)


def control_C9(seed_f=SEED_C9F):
    """(a) to (e): M5.74's C-9, unchanged (m5_74_run.control_C9; its (e) on M5.74's words); (e') two falls 1e-5 apart
    on this plan's word rule: DIFFERENT; (f) w_m, f_top, m_bar on planted spectra; (g) (F8) on planted sets; (h) O9 on
    planted fractions. Failing inputs: a periodic sample's number read as half-integer ((f) misses); the bands' edges
    shifted by one node ((h) misses)"""
    base = RUN74.control_C9()
    out = dict(m574=base)
    ctx = synthetic_ctx(outcome="min", falls=dict(dir=(1.0e-5,) * 4, time=(2.0e-5,) * 4), E_line=1.0)
    w = words(ctx)
    out["e_prime"] = dict(word=w["choices"]["word"], met=bool(w["choices"]["word"] == "DIFFERENT"))
    out["f"] = c9_f(seed_f)
    out["g"] = c9_g()
    out["h"] = c9_h(seed_f)
    met = bool(base["met"] and out["e_prime"]["met"] and out["f"]["met"] and out["g"]["met"] and out["h"]["met"])
    fails = bool(base["failing_input_fails"] and out["f"]["failing_fails"] and out["h"]["failing_fails"])
    return _ctl("C-9", met, parts=out, failing_input="M5.74's; a periodic number read as half-integer; the band "
                "edges shifted by one node", failing_input_fails=fails)


def _c9_grid(N=24):
    r = np.concatenate([[0.0], np.geomspace(1e-6, 8.0, 48)])
    X10 = HX.closed_X10(r, 0.03)
    line = KK.line_samples(X10, N)
    return r, line, KK.PG(r, N, CFG, line)


def c9_f(seed, N=24):
    r, line, pg = _c9_grid(N)
    rng = np.random.default_rng(seed)
    prof = np.exp(-0.5 * (np.log(np.maximum(r, 1e-300)) - np.log(0.2)) ** 2) * (r > 0)
    prof[-1] = 0.0
    D = np.zeros_like(line)
    known_p = np.zeros(N // 2 + 1)
    known_a = np.zeros(N // 2)
    gk = (2.0 * np.pi / N) * pg.ga
    S = float(np.sum(gk * prof ** 2))
    for e in range(10):
        if e < 6:
            for m in range(0, N // 2):
                A = rng.uniform(0.1, 1.0)
                th = rng.uniform(0, 2 * np.pi)
                D[:, :, e] += A * prof[:, None] * np.cos(m * pg.phi + th)[None, :]
                known_p[m] += KK.FRO[e] * A * A * S * (N * np.cos(th) ** 2 if m == 0 else N / 2.0)
        else:
            for k in range(0, N // 2):
                nu = k + 0.5
                A = rng.uniform(0.1, 1.0)
                th = rng.uniform(0, 2 * np.pi)
                D[:, :, e] += A * prof[:, None] * np.cos(nu * pg.phi + th)[None, :]
                known_a[k] += KK.FRO[e] * A * A * S * N / 2.0
    tot = known_p.sum() + known_a.sum()
    wb = weights_by_number(pg, D)
    errs = [float(np.max(np.abs(wb["w_p"] - known_p / tot))), float(np.max(np.abs(wb["w_a"] - known_a / tot)))]
    kt = (known_p[N // 2 - 1] + known_p[N // 2 - 2] + known_a[N // 2 - 1] + known_a[N // 2 - 2]) / tot
    km = (np.sum(np.arange(N // 2 + 1) * known_p) + np.sum((np.arange(N // 2) + 0.5) * known_a)) / tot
    errs += [abs(wb["f_top"] - kt), abs(wb["m_bar"] - km) / km]
    wf = weights_by_number(pg, D, swap_kind=True)
    ferr = max(abs(wf["f_top"] - kt), abs(wf["m_bar"] - km) / km)
    return dict(errors=errs, bar=1e-10, met=bool(max(errs) <= 1e-10), failing_err=ferr,
                failing_fails=bool(ferr > 1e-10), seed=seed)


def c9_h(seed, N=24):
    r, line, pg = _c9_grid(N)
    rng = np.random.default_rng(seed + 1)
    band = np.searchsorted(np.asarray(RADIAL_EDGES), pg.r, side="right")
    known = rng.uniform(0.1, 1.0, size=len(RADIAL_EDGES) + 1)
    known /= known.sum()
    D = np.zeros_like(line)
    for b in range(len(known)):
        sel = (band == b)
        sel[0] = False
        sel[-1] = sel[-1] and False
        if not np.any(sel):
            continue
        Db = np.zeros_like(line)
        Db[sel, :, 1] = 1.0
        D += Db * np.sqrt(known[b] / pg.gnorm2(Db))
    fr = np.array(list(o9(pg, D).values()))
    err = float(np.max(np.abs(fr - known)))
    ff = np.array(list(o9(pg, D, shift_nodes=1).values()))
    ferr = float(np.max(np.abs(ff - known)))
    return dict(error=err, bar=1e-10, met=bool(err <= 1e-10), failing_err=ferr, failing_fails=bool(ferr > 1e-10))


def synthetic_rungs(outcome, falls, E_line=1.0, endpoints=True, f_top=None, m_bar=None, held=True, Delta=None,
                    desc=None):
    """planted records of the four rungs for (F8) and the words"""
    rungs = {}
    for i, res in enumerate(RES_ORDER):
        ft = (1e-5 if outcome == "min" else 0.5) if f_top is None else f_top[i]
        mb = ({"A24": 10.0, "A36": 15.0, "A48": 20.0, "B24": 10.0}[res] if m_bar is None else m_bar[i])
        dsc = dict(split=True, flags=[], sector="stays in its sector", Sigma=1e-3, Sigma_start=1e-9,
                   carrier="director-like (lambda_(3))", carrier_signs=[1, 1], A_ps=1e-6, tilt_max=1e-2,
                   zero_radius=0.0)
        if desc:
            dsc.update(desc.get(res, {}))
        ep = endpoints if isinstance(endpoints, bool) else endpoints[i]
        rungs[res] = dict(word="ENDPOINT" if ep else "CAP SPENT", f_top=ft, m_bar=mb, Phi=falls[i],
                          Delta=(-falls[i] - 1e-6 if Delta is None else Delta[i]), held=held, desc=dsc,
                          reason=None if ep else "the cap of 300 steps spent")
    return rungs


def synthetic_ctx(outcome="min", falls=None, E_line=1.0, controls_met=True, pre="MET", r2_same=True,
                  r2_apart=False, seed2="same", **kw):
    falls = falls or dict(dir=(1e-3,) * 4, time=(1e-3,) * 4)
    ctx = dict(runs={res: {} for res in RES_ORDER}, r2={}, controls={}, carry={}, seed2={}, E_line=E_line, cut={})
    for vec in ("dir", "time"):
        rg = synthetic_rungs(outcome, falls[vec], E_line, **kw)
        for res in RES_ORDER:
            ctx["runs"][res][vec] = rg[res]
        ctx["r2"][vec] = dict(same=r2_same, apart=r2_apart)
        ctx["seed2"][vec] = dict(state=seed2)
    for c in GUARDS_WORDS + ("C-7",):
        ctx["controls"][c] = dict(met=controls_met if not isinstance(controls_met, dict) else
                                  controls_met.get(c, True))
    for res in RES_ORDER:
        ctx["carry"][res] = dict(vectors={v: dict(pretest=dict(word=pre)) for v in ("dir", "time")})
    return ctx


def c9_g(k=1.0, mb=1.0, E=1.0):
    """(F8) on planted sets: one meeting each outcome and one missing each clause. The record's sets are k = mb = E =
    1 (the falls, the mean numbers and E_line); a test runs the same cases at other planted sets"""
    rows = []

    def F(*v):
        return tuple(k * x_ for x_ in v)

    def MB(*v):
        return tuple(mb * x_ for x_ in v)
    base_mb = MB(10.0, 15.0, 20.0, 10.0)

    def chk(name, rungs, r2, want, **kw):
        got, why = ladder_rule(rungs, E, r2, **kw)
        rows.append(dict(case=name, want=want, got=got, ok=bool(got == want)))
    base_min = synthetic_rungs("min", F(1.0, 1.0, 1.0, 1.0), E, m_bar=base_mb)
    chk("minimum: every clause", base_min, dict(same=True), "A MINIMUM ON THE LADDER")
    r_ = synthetic_rungs("min", F(1.0, 1.0, 1.0, 1.0), E, endpoints=(True, True, False, True), m_bar=base_mb)
    chk("minimum: an endpoint missing", r_, dict(same=True), "NOT DECIDED")
    r_ = synthetic_rungs("min", F(1.0, 1.0, 1.0, 1.0), E, desc={"A36": dict(Sigma=2e-3)}, m_bar=base_mb)
    chk("minimum: the description not agreeing", r_, dict(same=True), "NOT DECIDED")
    r_ = synthetic_rungs("min", F(1.0, 1.0, 1.0, 1.0), E, f_top=(1e-5, 2e-3, 1e-5, 1e-5), m_bar=base_mb)
    chk("minimum: f_top above 1e-3 at one rung", r_, dict(same=True), "NOT DECIDED")
    r_ = synthetic_rungs("min", F(1.0, 1.05, 1.0, 1.0), E, m_bar=base_mb)
    chk("minimum: the fall not converged", r_, dict(same=True), "NOT DECIDED")
    chk("minimum: R2 at another endpoint", base_min, dict(same=False), "NOT DECIDED")
    chk("minimum: R2 cut by the cut order", base_min, None, "A MINIMUM ON THE LADDER", r2_cut=True)
    r_ = synthetic_rungs("min", F(1.0, 1.0, 1.0, 1.0), E, m_bar=base_mb,
                         desc={x_: dict(flags=["AT THE INNER CUT"]) for x_ in RES_ORDER})
    chk("minimum: a flag at the inner cut", r_, dict(same=True), "NOT DECIDED")
    base_mov = synthetic_rungs("moves", F(1.0, 1.2, 1.3, 1.0), E, endpoints=False, m_bar=base_mb)
    chk("moves: every clause", base_mov, None, "MOVES TO THE GRID'S LIMIT")
    r_ = synthetic_rungs("moves", F(1.0, 1.2, 1.3, 1.0), E, endpoints=False, held=False, m_bar=base_mb)
    chk("moves: a check not held", r_, None, "NOT DECIDED")
    r_ = synthetic_rungs("moves", F(1.0, 1.2, 1.3, 1.0), E, endpoints=False, f_top=(0.5, 0.05, 0.5, 0.5), m_bar=base_mb)
    chk("moves: f_top below 0.1 at one rung", r_, None, "NOT DECIDED")
    r_ = synthetic_rungs("moves", F(1.0, 1.2, 1.3, 1.0), E, endpoints=False, m_bar=MB(10.0, 12.0, 20.0, 10.0))
    chk("moves: m_bar_36 / m_bar_24 below 1.25", r_, None, "NOT DECIDED")
    r_ = synthetic_rungs("moves", F(1.0, 1.2, 1.3, 1.0), E, endpoints=False, m_bar=MB(10.0, 15.0, 17.0, 10.0))
    chk("moves: m_bar_48 / m_bar_36 below 1.16", r_, None, "NOT DECIDED")
    r_ = synthetic_rungs("moves", F(1.0, 1.2, 1.3, 1.0), E, endpoints=False, Delta=F(-1.0, -1.2, -200.0, -1.0),
                         m_bar=base_mb)
    chk("moves: a fall not resolved above the sampling", r_, None, "NOT DECIDED")
    r_ = synthetic_rungs("moves", F(1.0, 1.2, 1.3, 1.0), E, endpoints=False, m_bar=base_mb)
    r_["A36"]["word"] = "SAMPLING NOT HELD"
    chk("moves: a run stopped by (F4)", r_, None, "NOT DECIDED")
    r_ = synthetic_rungs("min", F(1.0, 1.1, 1.0, 1.0), E, m_bar=base_mb)
    got, _ = ladder_rule(r_, E, dict(same=True), no_convergence=True)
    rows.append(dict(case="failing input: the convergence clause dropped", want="A MINIMUM ON THE LADDER", got=got,
                     ok=bool(got == "A MINIMUM ON THE LADDER")))
    return dict(rows=rows, met=bool(all(r_["ok"] for r_ in rows)), planted=dict(k=k, mb=mb, E=E))


def control_C11(kdir, nE_mult=3, stops=None):
    """M5.74's 13 stops of path I with the common perturbation: (F1) on each stop's own resolution rates every one
    above its start, the ten found above the line by M5.74's read above it; the change on 4N angles reproduces that
    read within 1e-9 |E_line|; M5.73's lab-frame density on 3N lab angles agrees with (F1) within 1e-9 |E_line|.
    Failing input: (F1) with n_E = N (it reproduces M5.74's ratings below the start)"""
    aw = read_json(RDIR / "data" / "m5_74_summary.json")["after_the_words"]["runs"]
    stops = stops or ["I_A48_dir+_s2", "I_A48_time+_s2", "I_A48_dir-_s2", "I_B24_dir+_s2", "I_B24_time+_s2",
                      "I_B24_dir-_s2", "I_A24_dir+_s2", "I_A24_time+_s2", "I_A24_dir-_s2", "I_A24_dir+_s2_n7475",
                      "I_A24_time+_s2_n7475", "I_A24_dir+_s1", "I_A24_time+_s1"]
    setups = {}
    rows = []
    for rid in stops:
        res = rid.split("_")[1]
        if res not in setups:
            setups[res] = setup_res(res)
        L, line, pg, F = setups[res]
        z = load_npz(M574 / "items" / rid / "end.npz")
        X, X0 = z["X"], z["X0"]
        El = abs(F.E_line)
        d3, d30 = F.delta_X(X, nE_mult), F.delta_X(X0, nE_mult)
        d4 = F.delta_X(X, 4)
        lab = KK.lab_energy(pg, X, 3 * pg.N) - KK.lab_energy(pg, line, 3 * pg.N)
        a = aw[rid]
        above_line_574 = bool(a["stop"][str(2 * pg.N)] > 0)
        dN, dN0 = F.delta_X(X, 1), F.delta_X(X0, 1)
        rows.append(dict(id=rid, d3N=d3 / El, d3N_start=d30 / El, above_start=bool(d3 > d30),
                         above_line=bool(d3 > 0), above_line_574=above_line_574,
                         d4N=d4 / El, d4N_574=a["stop"][str(4 * pg.N)], d4N_err=abs(d4 / El - a["stop"][str(4 * pg.N)]),
                         lab3N=lab / El, lab_err=abs(lab - d3) / El, dN=dN / El, dN_start=dN0 / El,
                         failing_below_start=bool(dN < dN0)))
    met = all(r_["above_start"] and (r_["above_line"] or not r_["above_line_574"]) and r_["d4N_err"] <= 1e-9
              and r_["lab_err"] <= 1e-9 for r_ in rows)
    fails = all(r_["failing_below_start"] for r_ in rows)
    return _ctl("C-11", met, rows=rows, failing_input="(F1) with n_E = N", failing_input_fails=fails)


def c12_closed(m, a, N=24, nE=72, pass_case=False):
    """(F4)'s ratio in closed form on the uniform toy (the pin's change per unit area times the disk's area)"""
    from math import gcd
    DEL = 0.03

    def S(n):
        nn = n // gcd(n, m)
        return float(np.mean(np.abs(np.cos(2 * np.pi * np.arange(nn) / nn))))
    if pass_case:
        def d(n):
            return 2 * a * a * (4 + 0.5) - 2 * DEL * 2 * a
    else:
        def d(n):
            return 2 * a * a * 0.5 - 2 * DEL * a * S(n)
    W = 64 * np.pi
    E_ref = W * DEL ** 2 / 2
    D1, D2 = W * d(nE), W * d(2 * nE)
    return abs(D2 - D1) / (1e-3 * abs(D1) + 1e-12 * E_ref)


def c12_toy(N=24):
    DEL = 0.03
    r = np.concatenate([[0.0], np.geomspace(1e-3, 8.0, 30)])
    X10 = np.zeros((len(r), 10))
    X10[:, 0] = DEL / 2
    pg = KK.PG(r, N, CFG, KK.line_samples(X10, N))
    pg.prm = EN.term_prm(pg.prm, "pin")
    return r, X10, pg, EN.F1(pg, X10)


def control_C12(m=9, a=0.03 / 4):
    """(F4) can fire: the pin alone on the toy grid of 30 radii, u = (delta/4) cos 9 phi crossing zero: the ratio 52.0
    (closed form), it must fail; u = (delta/4)(2 + cos 9 phi): 0 to round-off, it must pass. Failing input: (F4) read
    against Delta^(n_E) itself (the record's check, its second sampling set to n_E): it must not fire"""
    r, X10, pg, F = c12_toy()
    rows = {}
    for tag, pc in (("crossing", False), ("no_crossing", True)):
        X = KK.line_samples(X10, pg.N)
        X[:, :, 1] = a * ((2 + np.cos(m * pg.phi)) if pc else np.cos(m * pg.phi))[None, :]
        f4 = F.check_f4(X)
        closed = c12_closed(m, a, pass_case=pc)
        ff = F.check_f4(X, mult2=F.mult)
        rows[tag] = dict(ratio=f4["ratio"], closed=closed, held=f4["held"], d_nE=f4["d_nE"], d_2nE=f4["d_2nE"],
                         failing_ratio=ff["ratio"], failing_held=ff["held"])
    c, p = rows["crossing"], rows["no_crossing"]
    met = bool((not c["held"]) and abs(c["ratio"] - c["closed"]) <= 1e-6 * c["closed"] and p["held"]
               and p["ratio"] <= 1e-6)
    return _ctl("C-12", met, rows=rows, m=m, failing_input="(F4) read against Delta^(n_E) itself",
                failing_input_fails=bool(c["failing_held"]))


def c14_closed(t0, a=0.03 / 4, k=15):
    DEL = 0.03
    r = np.concatenate([[0.0], np.geomspace(1e-3, 8.0, 30)])
    u = np.zeros(len(r))
    u[k], u[k + 1] = -a * t0, a * (1 - t0)

    def tot(ng):
        xg, wg = np.polynomial.legendre.leggauss(ng)
        t, w = 0.5 * (xg + 1), 0.5 * wg
        s = 0.0
        for e in range(len(r) - 1):
            L = r[e + 1] - r[e]
            ue = (1 - t) * u[e] + t * u[e + 1]
            s += 2 * np.pi * L * np.sum(w * (2 * ue ** 2 - 2 * DEL * np.abs(ue)) * (r[e] + t * L))
        return s
    g6, g12 = tot(6), tot(12)
    E_ref = 64 * np.pi * DEL ** 2 / 2
    return abs(g12 - g6) / (1e-4 * abs(g6) + 1e-12 * E_ref)


def control_C14(t0=0.37, a=0.03 / 4, k=15, t_node=0.0):
    """(F5) can fire: the pin alone, u linear on element 15 crossing zero at t = 0.37: the ratio 93.5 (closed form),
    it must fail; the crossing at a node (t = 0): 0 to round-off, it must pass. Failing input: (F5) read with six
    points on both sides (the record's check, its second quadrature set to six points): it must not fire. t_node:
    the node case's place (a test runs the code at another node than the control's own)"""
    r, X10, pg, F = c12_toy()
    rows = {}
    for tag, tt in (("inside", t0), ("at_node", t_node)):
        X = KK.line_samples(X10, pg.N)
        X[k, :, 1] = -a * tt
        X[k + 1, :, 1] = a * (1 - tt)
        f5 = F.check_f5(X)
        ff = F.check_f5(X, gauss2=6)
        rows[tag] = dict(t=tt, ratio=f5["ratio"], closed=c14_closed(tt, a, k), held=f5["held"],
                         failing_ratio=ff["ratio"], failing_held=ff["held"])
    c, p = rows["inside"], rows["at_node"]
    met = bool((not c["held"]) and abs(c["ratio"] - c["closed"]) <= 1e-6 * c["closed"] and p["held"]
               and p["ratio"] <= 1e-6)
    return _ctl("C-14", met, rows=rows, t0=t0, failing_input="(F5) read with six points on both sides",
                failing_input_fails=bool(c["failing_held"]))


def ring_start(N, kind, seed=SEED_C13, size=1e-6):
    """C-13's starts: S, equal content at every carried number: each number m >= 1 as cos(m phi + theta_m), the
    constant term as sign(cos theta_0) / sqrt(2) (its content equal to each other number's, its sign from the drawn
    phase), the phases drawn number by number from the seed and shared across rungs, the root mean square equal to
    size; T3, the triangle wave of number 3 and slope 1 cut at the rung's top number"""
    phi = 2 * np.pi * np.arange(N) / N
    M = N // 2 - 1
    if kind == "S":
        rng = np.random.default_rng(seed)
        th = rng.uniform(0.0, 2 * np.pi, size=24)
        u0 = (1.0 if np.cos(th[0]) >= 0.0 else -1.0) / np.sqrt(2.0)
        u = u0 + sum(np.cos(m * phi + th[m]) for m in range(1, M + 1))
        return u * (size / np.sqrt(np.mean(u * u)))
    a = np.pi / 6.0
    u = np.zeros(N)
    k = 1
    while 3 * k <= M:
        u += (8 * a / np.pi ** 2) * (-1) ** ((k - 1) // 2) * np.sin(3 * k * phi) / k ** 2
        k += 2
    return u


def ring_run(case, N, start, route, work, params=None, cap=DS.R1_CAP):
    P = RingProblem(case, N, **(params or {}))
    y0 = P.T.T @ ring_start(N, start)
    P.E_start = P.delta(y0)
    if route == "R1":
        res = DS.trust_region(P, y0, Path(work) / f"ring_{case}_{N}_{start}_R1.npz", cap=cap)
    else:
        P.Mfac = EN.band_factor(P.Mb.copy())
        res = DS.route_two(P, y0, Path(work) / f"ring_{case}_{N}_{start}_R2", tr_cap=DS.R2_TR_CAP)
    y = res["x"]
    wb = P.weights(y)
    held = bool(all(c_["held"] for c_ in (res.get("state") or {}).get("f4", [])))
    E0 = P.delta(y0)
    return dict(word=res["word"], grade=res.get("grade"), Phi=E0 - P.delta(y), Delta=P.delta(y), f_top=wb["f_top"],
                m_bar=wb["m_bar"], w=wb["w"], held=held, desc=None, y=y, steps=(res.get("state") or {}).get("step"))


def c13_case(case, start, work, params=None, with_r2=True):
    rungs = {}
    for N, tag in ((24, "A24"), (36, "A36"), (48, "A48")):
        rungs[tag] = ring_run(case, N, start, "R1", work, params)
    r2 = None
    if with_r2:
        a = rungs["A24"]
        b = ring_run(case, 24, start, "R2", work, params)
        same = bool(a["word"] == "ENDPOINT" and b["word"] == "ENDPOINT" and abs(a["Delta"] - b["Delta"]) <=
                    1e-9 * max(a["Phi"], 1e-300) and float(np.max(np.abs(a["w"] - b["w"]))) <= 1e-6)
        r2 = dict(same=same, word=b["word"], Delta=b["Delta"])
    oc, why = ladder_rule(rungs, 0.0, r2, rungs_needed=ANGLE_RUNGS, with_description=False)
    ocf, _ = ladder_rule(rungs, 0.0, r2, rungs_needed=ANGLE_RUNGS, with_description=False, no_convergence=True)
    slim = {k: {kk: vv for kk, vv in v.items() if kk not in ("y", "w", "desc")} for k, v in rungs.items()}
    return dict(outcome=oc, why=why, outcome_without_convergence=ocf, rungs=slim, r2=r2)


def control_C13(params=None, work=None):
    """the ladder's rule on one ring: (a) from S: MOVES TO THE GRID'S LIMIT; (b) from S: A MINIMUM ON THE LADDER;
    (c) from S: MOVES TO THE GRID'S LIMIT; (c') (c) from T3: NOT DECIDED. Failing input: (F8) without its
    convergence clause reads (c') as A MINIMUM ON THE LADDER"""
    params = params or dict(a=dict(q=0.25), b=dict(q=0.25, c=1.0 / 32.0), c=dict(p=1.0))
    work = Path(work or (KDIR / "cache" / "tmp" / f"c13_{os.getpid()}"))
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    try:
        out = dict(a=c13_case("a", "S", work, params["a"]), b=c13_case("b", "S", work, params["b"]),
                   c=c13_case("c", "S", work, params["c"]), c_prime=c13_case("c", "T3", work, params["c"]))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    want = dict(a="MOVES TO THE GRID'S LIMIT", b="A MINIMUM ON THE LADDER", c="MOVES TO THE GRID'S LIMIT",
                c_prime="NOT DECIDED")
    for k in want:
        out[k]["want"] = want[k]
        out[k]["met"] = bool(out[k]["outcome"] == want[k])
    met = all(out[k]["met"] for k in want)
    fails = bool(out["c_prime"]["outcome_without_convergence"] == "A MINIMUM ON THE LADDER")
    return _ctl("C-13", met, cases=out, params=params, failing_input="(F8) without its convergence clause on (c')",
                failing_input_fails=fails)


# ============================================================================= C-6, C-7 read after the pool; C-10
def c6_read(ra, rb):
    """C-6: every iterate of the - sign the image by the director flip of the + sign's, equal to the bit (a signed
    zero read as zero), and the energies at the ends or stops equal to the bit"""
    if ra is None or rb is None or not ra.get("hashes") or not rb.get("hashes"):
        return dict(met=False, reason="a run or its iterate hashes missing")
    hp = [(k, hf) for k, _, hf in ra["hashes"]]
    hm = [(k, h) for k, h, _ in rb["hashes"]]
    same = bool(hp == hm)
    eq = bool(ra.get("Delta_end") is not None and ra.get("Delta_end") == rb.get("Delta_end"))
    return dict(met=bool(same and eq), iterates_plus=len(hp), iterates_minus=len(hm), iterates_equal=same,
                energies_equal=eq, first_difference=next((i for i, (a_, b_) in enumerate(zip(hp, hm)) if a_ != b_),
                                                         None))


def c6_failing(kdir, steps=2):
    """C-6's failing input: a term breaking the director flip (1e-12 of the energy, linear in a13 at one node) added
    to (F1); the two signs with n = 0 run a few steps of R1: their iterates part"""
    spec = dict(spec_of("R1_A24_dir+_n0"))
    st = start_of(spec, kdir)
    pg, F, line = st["pg"], st["F"], st["line"]
    a = st["a"]
    V = st["V"]
    xp = pg.pack(line + a * V)
    ring = int(np.argmax(np.max(np.abs(V[1:-1, :, 6]), axis=1))) + 1
    i = 10 + (ring - 1) * pg.nb + pg.off[6] + int(np.argmax(np.abs(V[ring, :, 6])))
    c = 1e-12 * abs(F.E_line) / abs(xp[i])

    def extra(x):
        g = np.zeros_like(x)
        g[i] = c
        return c * x[i], g
    flip = KK.flip_signs(FLIP_D, pg)
    mask = KK.flip_signs(FLIP_T, pg) > 0
    work = Path(kdir) / "cache" / "tmp" / "c6_failing"
    logs = {}
    for sg in (1, -1):
        sd = work / ("p" if sg > 0 else "m")
        if sd.exists():
            shutil.rmtree(sd)
        sd.mkdir(parents=True)
        prob = RecordProblem(F, st["Mb"], st["x_line"], st["nu0"], st["w"], flip=flip, sector_mask=mask,
                             extra=extra)
        DS.trust_region(prob, pg.pack(line + sg * a * V), sd / "s.npz", cap=steps)
        logs[sg] = prob.hashes
    shutil.rmtree(work, ignore_errors=True)
    hp = [(k, hf) for k, _, hf in logs[1]]
    hm = [(k, h) for k, h, _ in logs[-1]]
    return dict(iterates_plus=len(hp), iterates_minus=len(hm), part=bool(hp != hm), term_over_E=1e-12, node=ring)


def c7_read(runs):
    """C-7 after the pool: both runs RETURN TO THE LINE and the failing input fails at both; met only with both"""
    out = {}
    for rid in ("C7_A24_s2", "C7_A24_s0"):
        r_ = runs.get(rid) or {}
        out[rid] = dict(word=r_.get("c7_word"), returns=r_.get("returns"),
                        failing=(r_.get("failing_input") or {}).get("fails"))
    known = all(v["returns"] for v in out.values())
    fails = all(v["failing"] for v in out.values())
    return dict(met=bool(known and fails), known_answer_met=bool(known), failing_input_fails=bool(fails), runs=out,
                already_read=ALREADY_READ["C-7"])


def control_C10(kdir, n, tag=None):
    """C-10: sha256 of every file under the stored folders of M5.70, M5.73 and M5.74 and of the imported scripts
    (listing_stdlib), against the first listing of the go (taken by the driver before any import); the caches under
    the run folder. n = 1: the record of the serial part, with its failing input (one byte changed in a toy folder,
    listed by the same function: the listings differ). n = 2: a second listing, taken anew at every call and kept
    with its time (K/items/c10_second/listing_<k>.json)."""
    kdir = Path(kdir)
    rec = dict(item=f"C-10 listing {n}", started_epoch=time.time(), tag=tag)
    lst = listing_stdlib(RDIR)
    first = kdir / "c10_first_listing.json"
    if not first.exists():
        write_json(first, dict(files=lst, epoch=time.time(), identity=IDENTITY), stamp=False)
        rec["first_written"] = True
    l1 = read_json(first)["files"]
    diff = sorted(set(l1) ^ set(lst)) + sorted(k for k in set(l1) & set(lst) if l1[k] != lst[k])
    rec.update(files=len(lst), digest=hashlib.sha256(json.dumps(sorted(lst.items())).encode()).hexdigest(),
               cache=KK.cache_state(kdir), identical=bool(not diff), differences=diff[:200], n_differences=len(diff))
    if n == 1:
        work = kdir / "cache" / "tmp" / "c10_toy"
        if work.exists():
            shutil.rmtree(work)
        t1, t2 = c10_failing_listings(work)
        shutil.rmtree(work)
        rec["failing_input"] = dict(differs=bool(t1 != t2), listing="listing_stdlib")
        rec["met"] = bool(rec["cache"]["ok"] and rec["identical"])
        rec["failing_input_fails"] = bool(rec["failing_input"]["differs"])
        write_json(kdir / "items" / "c10_listing_1_files.json", dict(files=lst))
    else:
        rec["met"] = bool(rec["identical"] and rec["cache"]["ok"])
        d = kdir / "items" / "c10_second"
        d.mkdir(parents=True, exist_ok=True)
        k = 1 + len(list(d.glob("listing_*.json")))
        rec.update(seq=k, path=str(d / f"listing_{k}.json"))
    rec["ended_epoch"] = time.time()
    write_json(Path(rec["path"]) if n != 1 else kdir / "items" / "c10_listing_1.json", rec)
    return rec


def c10_failing_listings(work):
    """C-10's failing input: a toy research folder (the three stored folders and one imported script, one file
    each) listed by listing_stdlib, one byte changed, listed again"""
    work = Path(work)
    for sub in ("checkpoints/m5_70", "checkpoints/m5_73/run", "checkpoints/m5_74/run", "scripts"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    (work / "checkpoints" / "m5_70" / "x.json").write_text('{"x": 1}\n')
    (work / "checkpoints" / "m5_73" / "run" / "y.json").write_text('{"y": 1}\n')
    (work / "checkpoints" / "m5_74" / "run" / "z.json").write_text('{"z": 1}\n')
    (work / "scripts" / IMPORTED[0]).write_text("# toy\n")
    t1 = listing_stdlib(work)
    with open(work / "checkpoints" / "m5_74" / "run" / "z.json", "ab") as fh:
        fh.write(b" ")
    t2 = listing_stdlib(work)
    return t1, t2


# ============================================================================= the timing unit, the projection, the cut order
def _toy_res(res, seed=1):
    grid, N = RES[res]
    r = HX.grid_r(grid)
    X10 = HX.closed_X10(r, 0.03)
    line = KK.line_samples(X10, N)
    pg = KK.PG(r, N, CFG, line)
    F = EN.F1(pg, X10)
    rng = np.random.default_rng(seed)
    x = pg.pack(line) + 1e-4 * rng.standard_normal(pg.n) * (np.arange(pg.n) >= 10)
    return pg, F, x


def timing_unit(res_list=RES_ORDER, n_eg=20, n_h=2, n_f=20, seed=1, log=print):
    """section 9's timing unit on toy fields of the planned sizes (the closed form at zero coupling with a random
    change; nothing read, the state discarded): wall times and counts only; beside it an energy alone, the checks
    (F4) and (F5), a solve with the factor, a count over the ring blocks, O10's energies, M5.74's lab energy"""
    out = {}
    for res in res_list:
        pg, F, x = _toy_res(res, seed)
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
        cnt = count_band(pg, ab, -1e-5)
        t_cnt = time.perf_counter() - t
        del c, abp, ab
        t = time.perf_counter()
        F.delta_X(X, 4 * F.mult)
        t_12n = time.perf_counter() - t
        t = time.perf_counter()
        KK.lab_energy(pg, X, 96)
        t_lab = time.perf_counter() - t
        row = dict(n=pg.n, kd=pg.kd, banded_values=(pg.kd + 1) * pg.n, sampled_nodes=pg.Nr * F.S.n,
                   energy_grad=t_eg, energy=t_e, f4=t_f4, f5=t_f5, hessian=t_h, factorization=t_f / n_f,
                   copy=t_c / n_f, solve=t_s, matvec=t_mv, count=t_cnt, energy_12N=t_12n, lab96=t_lab,
                   counts=dict(energy_grad=n_eg, hessians=n_h, factorizations=n_f), toy_count=cnt[0])
        out[res] = row
        log(f"timing {res}: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                                            if k != "counts"}))
    return out


def run_seconds(u, route, cap=DS.R1_CAP):
    """a run at its caps (section 9): R1 cap steps, each one Hessian, 13 factorizations and copies, 20 + 13 solves and
    as many products, two evaluations and one (F4); (F5) every 50 accepted steps; the end's readouts. R2: 10000
    evaluations with two triangular solves each and 1000 (F4), then 100 steps of R1's. C-7: R1's Hessians and
    evaluations (its linear algebra on the sector is small)"""
    per = (u["hessian"] + 13 * (u["factorization"] + u["copy"]) + 33 * (u["solve"] + u["matvec"])
           + u["energy_grad"] + u["energy"] + u["f4"])
    end = 3 * u["hessian"] + 3 * u["count"] + 8 * u["energy"] + 4 * u["energy_12N"] + 2 * u["lab96"] + u["f5"]
    met = u["hessian"] + u["factorization"]
    if route == "R1":
        return met + cap * per + (cap // DS.F5_EVERY) * u["f5"] + end
    if route == "R2":
        return (met + DS.R2_CAP * (u["energy_grad"] + 2 * u["solve"]) + (DS.R2_CAP // 10) * u["f4"]
                + DS.R2_TR_CAP * per + end)
    if route == "C7":
        return cap * (u["hessian"] + 2 * u["energy_grad"] + u["f4"]) + end
    raise ValueError(route)


def serial_seconds(tm):
    """the serial part: C-10's first listing, the controls on toys (with the A and B grids of C-1 and C-4), C-11 on
    13 stored stops, the four carries (two Hessians, a count, a factorization, the vectors, the pre-test), C-6's
    failing input"""
    u = tm
    c11 = sum(3 * u[r_]["energy"] + 2 * u[r_]["energy_12N"] + 2 * u[r_]["lab96"] for r_ in ("A24", "A48", "B24")) * 4
    car = sum(3 * u[r_]["hessian"] + u[r_]["count"] + u[r_]["factorization"] + 20 * u[r_]["energy"] + 60.0
              for r_ in RES_ORDER)
    ctl = 2 * (u["A24"]["hessian"] + u["B24"]["hessian"]) + 600.0
    c6f = 2 * (u["A24"]["hessian"] * 3 + 26 * u["A24"]["factorization"])
    return c11 + car + ctl + c6f + 300.0


def declared(res):
    """the declared banded arrays of a run (values): four banded arrays of its resolution (section 9)"""
    grid, N = RES[res]
    nb = 6 * (N - 1) + 4 * N
    nfree = (751 if grid == "A" else 1501) - 2
    n = 10 + nfree * nb
    kd = 2 * nb - 1
    return 4.0 * (kd + 1) * n


def kept_specs(cut):
    out = []
    for sp in run_specs():
        if sp["kind"] in cut.get("cut_kinds", []):
            continue
        out.append(sp)
    return out


def projection(tm, cut, mem=MEM_RULE):
    """the slowest run with the serial part before it, and the total over 12 slots under the memory rule, in hours"""
    ser = serial_seconds(tm)
    cap = int(cut.get("r1_cap", DS.R1_CAP))
    jobs = [(sp["id"], run_seconds(tm[sp["res"]], sp["route"], cap), declared(sp["res"])) for sp in kept_specs(cut)]
    slowest = max(j[1] for j in jobs)
    total = RUN74.simulate_pool(jobs, slots=12, mem=mem)
    final = sum(tm[r_]["energy_12N"] * 4 + tm[r_]["lab96"] for r_ in RES_ORDER) * 10 + 600.0
    return dict(serial_h=ser / 3600.0, slowest_h=(ser + slowest) / 3600.0, total_h=(ser + total + final) / 3600.0,
                projection_h=max(ser + slowest, ser + total + final) / 3600.0,
                runs={j[0]: j[1] / 3600.0 for j in jobs})


def cut_order(tm, mem=MEM_RULE):
    """section 9's cut order, once, before the controls: while the slowest run passes 30 hours (A) R1's cap to 200,
    (B) to 150, on every rung; while the total over 12 slots passes: (1) the second seed, (2) the second sign, (3) the
    pair-to-time kick with n = 0, (4) R2; past 48 hours with the list spent the go does not start"""
    cut = dict(r1_cap=DS.R1_CAP, cut_kinds=[], steps=[])
    p = projection(tm, cut, mem)
    cut["before"] = p
    for c_, tag in ((200, "(A)"), (150, "(B)")):
        if p["slowest_h"] > 30.0:
            cut["r1_cap"] = c_
            cut["steps"].append(f"{tag} R1's cap to {c_} steps on every rung")
            p = projection(tm, cut, mem)
    for kind, tag in (("second_seed", "(1)"), ("second_sign", "(2)"), ("time_n0", "(3)"), ("route_two", "(4)")):
        if p["total_h"] <= 30.0:
            break
        cut["cut_kinds"].append(kind)
        cut["steps"].append(f"{tag} {kind}")
        p = projection(tm, cut, mem)
    cut["after"] = p
    cut["go"] = bool(p["projection_h"] <= 48.0)
    return cut


# ============================================================================= the tries, the refusals, the launcher
def _env(kdir):
    env = RUN74._env(kdir)
    return env


def run_control(cid, kdir, fn):
    """one try of a control under this frozen identity (section 8: at most three counted tries; a try after a miss
    only under a new identity made by a retry that names this control). A control is met only when its known answer
    is met AND its failing input fails. Its record carries the plan's column "Already Read" and any reading of its
    own input before the freeze. The tries log (K/tries/log.json) lies outside every read."""
    kdir = Path(kdir)
    f = kdir / "items" / "controls" / f"{cid}.json"
    if f.exists():
        d = read_json(f)
        ok = valid_foreign(kdir, IDENTITY)
        rel = str(f.relative_to(kdir))
        if d.get("identity") == IDENTITY or (rel in ok and _sha(f) == ok[rel]):
            return dict(d, state="reused")
        raise SystemExit(f"refused: the record of {cid} is of another frozen identity")
    log = tries_log(kdir)
    # a read repeated from the start after a code fault (M5.74 section 8's row) is not a try: the entries of its
    # earlier identity are not counted
    repeated = {e_["old_identity"] for e_ in log.get("events", [])}
    tr = [t for t in log["tries"].get(cid, []) if t.get("identity") not in repeated]
    misses = sum(1 for t in tr if not t["met"])
    if misses >= TRIES:
        return dict(control=cid, met=False, state="final", reason="not met at its third try", tries=len(tr))
    if tr and not tr[-1]["met"] and not any(r_["control"] == cid and r_["new_identity"] == IDENTITY
                                           for r_ in log["retries"]):
        return dict(control=cid, met=False, state="refused", tries=len(tr),
                    reason="a try after a miss needs a retry of this control (a change of its own script, a new "
                    "identity), taken on a message")
    t0 = time.time()
    rec = fn()
    known = bool(rec["met"])
    fails = bool(rec.get("failing_input_fails"))
    rec.update(known_answer_met=known, failing_input_fails=fails, met=bool(known and fails), wall_s=time.time() - t0,
               state="run", already_read=ALREADY_READ.get(cid.split(" ")[0]),
               reproduction=REPRODUCTION.get(cid.split(" ")[0]), read_before_freeze=BEFORE_FREEZE.get(cid))
    log = tries_log(kdir)
    repeated = {e_["old_identity"] for e_ in log.get("events", [])}
    tr = log["tries"].setdefault(cid, [])
    n_counted = 1 + sum(1 for t in tr if t.get("identity") not in repeated)
    tr.append(dict(try_n=n_counted, identity=IDENTITY, met=rec["met"], known_answer_met=known,
                   failing_input_fails=fails, epoch=time.time()))
    write_tries(kdir, log)
    rec["try_n"] = n_counted
    write_json(f, rec)
    return rec


def refusals(kdir, src=None):
    """the launcher's refusals: the frozen set's own check, a script changed after the freeze (the tracked script
    against the frozen hashes), a stored profile whose hash differs from its end file, a record of another identity"""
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
    ident = (fz / "IDENTITY.txt").read_text().strip()
    bad = foreign_records(kdir, ident)
    if bad:
        why.append("records of another frozen identity under K/items: " + ", ".join(bad[:10]))
    return why


def mem_rule(kdir):
    f = Path(kdir) / "scripts_frozen" / "launch.json"
    return float(json.loads(f.read_text())["mem_rule_values"]) if f.exists() else MEM_RULE


def serial(kdir):
    """one single-threaded process, in section 9's order: C-10's record (its first listing taken by the driver before
    any import), the timing unit with the projection and the cut order (once per go), C-1 to C-5, C-8 (its blocks),
    C-9, C-11 to C-14, then the carries and pre-tests on the four resolutions, C-8's L5 part, C-6's failing input;
    the controls' state. It honors the wall cap between its parts."""
    kdir = Path(kdir)
    (kdir / "items").mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, KK._on_term)
    cap_f = kdir / "cap_epoch.txt"
    KK.Flags.cap_epoch = float(cap_f.read_text().strip()) if cap_f.exists() else None
    rec = dict(item="serial", code_fault=False, started_epoch=time.time(), steps=[])

    def cap_check(where):
        why = KK.stop_reason()
        if why:
            raise LT.Cut(f"{why} (before {where})")
    try:
        bad = foreign_records(kdir, IDENTITY)
        if bad:
            raise SystemExit("refused: records of another frozen identity: " + ", ".join(bad[:10]))
        cap_check("C-10's record")
        l1 = run_control("C-10", kdir, lambda: control_C10(kdir, 1))
        states = {"C-10": dict(met=bool(l1["met"]), files=l1.get("files"), digest=l1.get("digest"),
                               state=l1.get("state"))}
        rec["steps"].append("C-10 listing 1")
        if not l1.get("identical"):
            write_json(kdir / "items" / "controls_state.json", dict(controls=states))
            rec["stopped"] = "C-10: the stored folders differ from the first listing (or C-10 refused or final)"
            return rec
        cf = kdir / "items" / "cut.json"
        if not cf.exists():
            cap_check("the timing unit")
            tm = timing_unit(log=lambda s: print(s, flush=True))
            write_json(kdir / "items" / "timing.json", tm)
            cut = cut_order(tm, mem_rule(kdir))
            write_json(cf, cut)
        cut = read_json(cf)
        rec["steps"].append("timing unit and cut order")
        if not cut.get("go", True):
            (kdir / "PROJECTION_OVER_48").write_text(json.dumps(KK.jsonable(cut["after"])))
            rec["stopped"] = "the projection passes 48 hours with the cut list spent"
            return rec
        fns = {"C-1": control_C1, "C-2": control_C2, "C-3": RUN74.control_C3, "C-4": control_C4, "C-5": control_C5,
               "C-9": control_C9, "C-11": lambda: control_C11(kdir), "C-12": control_C12,
               "C-13": control_C13, "C-14": control_C14}
        c8b = kdir / "items" / "controls" / "C-8_blocks.json"
        for cid in CONTROLS_SERIAL:
            cap_check(cid)
            if cid == "C-8":
                # the constructed blocks in section 9's order; L5 is read after the carries
                if not c8b.exists():
                    write_json(c8b, control_C8())
                rec["steps"].append("C-8 blocks")
                continue
            states[cid] = run_control(cid, kdir, fns[cid])
            rec["steps"].append(cid)
        for res in RES_ORDER:
            cap_check(f"carry {res}")
            f = kdir / "items" / f"carry_{res}.json"
            if not f.exists():
                write_json(f, carry(res, kdir / "carry"))
            rec["steps"].append(f"carry {res}")
        car24 = read_json(kdir / "items" / "carry_A24.json")
        if "nu0" not in car24 and car24.get("word") is None:
            car24["nu0"] = carry_nu0(kdir)
            write_json(kdir / "items" / "carry_A24.json", car24)
        cars = {res: read_json(kdir / "items" / f"carry_{res}.json") for res in RES_ORDER}
        l5 = {res: bool(((cars[res].get("checks") or {}).get("L5") or {}).get("met")) for res in RES_ORDER}

        def c8():
            r_ = dict(read_json(c8b))
            r_["L5"] = l5
            r_["met"] = bool(r_["met"] and all(l5.values()))
            return r_
        states["C-8"] = run_control("C-8", kdir, c8)
        cap_check("C-6's failing input")
        if not_run_reason(dict(res="A24", vec="dir"), cars) is None:
            def c6f_fn():
                d = c6_failing(kdir)
                return _ctl(C6F, d["part"], failing_input="a term breaking the director flip",
                            failing_input_fails=d["part"], **d)
            c6f = run_control(C6F, kdir, c6f_fn)
        else:
            c6f = dict(control=C6F, met=False, reason="A24 or its vector not carried: not run")
        states["C-6"] = dict(met=bool(c6f.get("met")), failing_input=c6f, state=c6f.get("state"),
                             note="the bit-level comparison of the two code-control runs is read after the pool")
        states["C-7"] = dict(met=True, note="read after the pool")
        write_json(kdir / "items" / "controls_state.json", dict(controls=states, epoch=time.time()))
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


def c10_second(kdir, log=print, tag="exit"):
    """C-10's second listing, taken anew at every exit of the driver (never read back from an earlier file), kept
    with its time"""
    try:
        r_ = control_C10(kdir, 2, tag=tag)
        log(f"C-10 second listing {r_['seq']} ({tag}): identical {r_['identical']}, {r_['files']} entries")
        return r_
    except BaseException as e:  # noqa: BLE001
        log(f"C-10 second listing failed ({tag}): {type(e).__name__}: {e}")
        return None


def c10_for_final(kdir):
    """the second listing the final process reads: the one the driver took after the last process of the pool
    ended (named in K/items/c10_for_final.json); met only when that listing is there, was taken after the pool ended,
    and was met; the record says which file it read"""
    ff = read_json_safe(Path(kdir) / "items" / "c10_for_final.json", {})
    l2 = read_json_safe(ff.get("path"), None) if ff.get("path") else None
    fresh = bool(l2 is not None and (l2.get("started_epoch") or 0) >= (ff.get("pool_ended_epoch") or 1e300))
    return dict(read=ff.get("path"), taken_epoch=(l2 or {}).get("started_epoch"),
                pool_ended_epoch=ff.get("pool_ended_epoch"), after_the_pool=fresh,
                identical=(l2 or {}).get("identical"), differences=(l2 or {}).get("differences"),
                met=bool(l2 is not None and fresh and l2.get("met")))


def item_lock(out):
    """a worker's lock on its item, held for its life; None when another worker holds it"""
    import fcntl
    fh = open(Path(out) / "worker.lock", "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def item_busy(kdir, rid):
    """whether a worker still holds the item's lock (the lock taken and released at once when free)"""
    d = Path(kdir) / "items" / rid
    if not (d / "worker.lock").exists():
        return False
    fh = item_lock(d)
    if fh is None:
        return True
    fh.close()
    return False


def pool_jobs(cut, carries, guarded):
    jobs, not_run = [], {}
    for sp in kept_specs(cut):
        if guarded:
            not_run[sp["id"]] = "not run: guarded by " + ", ".join(guarded) + " (not met after its tries)"
            continue
        why = not_run_reason(dict(sp, vec=sp["vec"] if sp["route"] != "C7" else None), carries)
        if why:
            not_run[sp["id"]] = f"not run: {sp['res']} {why}"
            continue
        jobs.append((sp["id"], declared(sp["res"])))
    return jobs, not_run


def driver(kdir, accept_misses=False):
    """the launcher, from the frozen copy (its lock, the frozen set's check and C-10's first listing taken before any
    import): the refusals; the serial process; SERIAL_DONE; the pool (at most 12 single-threaded processes, longest
    first, under the launch's memory rule); C-10's second listing; the final process; ALL_DONE. A code fault (an
    exception, or a value that is not finite where one is required): the launching stops, the running runs end and
    save, CODE_FAULT with the traceback. ENERGY ROSE: the notice K/ENERGY_ROSE naming the run, the launching goes on.
    A control not met with tries left: CHECKS_NOT_MET and the launcher stops (a retry or an accepted miss needs a
    message); not met after its tries: recorded, what it guards withheld, the rest goes on. C-10's second listing
    runs on every exit path."""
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
    return with_second_listing(kdir, lambda: _drive(kdir, log, accept_misses), log)


def with_second_listing(kdir, fn, log=print, second=None):
    """fn, then C-10's second listing on every exit path (a return, a stop, an exception)"""
    try:
        return fn()
    finally:
        (second or c10_second)(kdir, log)


def notice_energy_rose(kdir, jid, r_, log=print):
    """ENERGY ROSE: the notice K/ENERGY_ROSE naming the run (the launching goes on)"""
    if r_ is not None and r_.get("energy_rose"):
        with open(Path(kdir) / "ENERGY_ROSE", "a") as fh:
            fh.write(f"{jid}: an accepted step or the end above its start by more than 1e-12 |E_line|\n")
        log(f"ENERGY ROSE: {jid} (recorded; the launching goes on)")
        return True
    return False


def _drive(kdir, log, accept_misses):
    cap_epoch = float((kdir / "cap_epoch.txt").read_text().strip())
    mem = mem_rule(kdir)
    py = sys.executable
    me = str(HERE / "m5_75_run.py")
    env = _env(kdir)
    if accept_misses:
        lg = tries_log(kdir)
        lg["accepted"].append(dict(identity=IDENTITY, epoch=time.time()))
        write_tries(kdir, lg)
    accepted = any(a_.get("identity") == IDENTITY for a_ in tries_log(kdir)["accepted"])
    if not (kdir / "SERIAL_DONE").exists():
        log("serial process")
        with open(kdir / "logs_serial.txt", "a") as fh:
            rc = subprocess.call([py, "-I", "-B", me, "--serial", "--run", str(kdir)], stdout=fh,
                                 stderr=subprocess.STDOUT, env=env)
        sr = read_json_safe(kdir / "items" / "serial.json", None)
        if sr is None or sr.get("code_fault") or rc != 0:
            write_json(kdir / "CODE_FAULT", dict(item="serial", rc=rc, error=(sr or {}).get("error"),
                                                 traceback=(sr or {}).get("traceback")))
            log("code fault in the serial process")
            return 1
        if (kdir / "PROJECTION_OVER_48").exists():
            log("the projection passes 48 hours: the go does not start")
            return 3
        if sr.get("cut"):
            (kdir / "SERIAL_CUT").write_text(sr["stopped"] + "\n")
            log(sr["stopped"])
            return 5
        if sr.get("stopped"):
            write_json(kdir / "CHECKS_NOT_MET", dict(controls={"C-10": sr["stopped"]}))
            log(sr["stopped"])
            return 4
        st = read_json(kdir / "items" / "controls_state.json")["controls"]
        bad = {c: s_ for c, s_ in st.items() if not s_.get("met")}
        if bad:
            lg = tries_log(kdir)
            rep = {e_["old_identity"] for e_ in lg.get("events", [])}
            misses = {c: sum(1 for t in lg["tries"].get(c, []) if not t["met"] and t.get("identity") not in rep)
                      for c in bad}
            final = {c for c, s_ in bad.items() if s_.get("state") == "final" or misses[c] >= TRIES or accepted}
            left = sorted(set(bad) - final)
            write_json(kdir / "CHECKS_NOT_MET", dict(controls={c: dict(misses=misses[c], final=c in final,
                                                                       record=s_) for c, s_ in bad.items()},
                                                     accepted=accepted))
            if left:
                log("a control not met with tries left: " + ", ".join(left) + " (the launcher stops; a retry or an "
                    "accepted miss is taken on a message)")
                return 4
            log("controls not met after their tries: " + ", ".join(sorted(bad)) + "; what they guard is withheld, "
                "the rest goes on")
        (kdir / "SERIAL_DONE").write_text(str(time.time()))
    cut = read_json(kdir / "items" / "cut.json")
    st = read_json(kdir / "items" / "controls_state.json")["controls"]
    guarded = sorted(c for c, s_ in st.items() if not s_.get("met") and c in GUARD_RUNS)
    carries = {res: read_json(kdir / "items" / f"carry_{res}.json") for res in RES_ORDER
               if (kdir / "items" / f"carry_{res}.json").exists()}
    jobs, not_run = pool_jobs(cut, carries, guarded)
    for jid, reason in not_run.items():
        f = kdir / "items" / jid / "result.json"
        if not f.exists():
            write_json(f, dict(item=jid, word="NOT RUN", final=True, reason=reason, identity=IDENTITY))
    done = []
    for j in jobs:
        f = kdir / "items" / j[0] / "result.json"
        if f.exists():
            r_ = read_json(f)
            if r_.get("identity") != IDENTITY:
                log(f"refused: {j[0]} holds a record of another identity")
                return 2
            if r_.get("code_fault"):
                log(f"refused: {j[0]} faulted under this identity (a rerun is taken only on a message)")
                return 2
            if r_.get("final"):
                done.append(j[0])
    jobs = [j for j in jobs if j[0] not in done]

    busy = [j[0] for j in jobs if item_busy(kdir, j[0])]
    while busy:
        # a worker of an earlier driver still holds its item: wait for it, then read its result
        log("waiting for workers that still run: " + ", ".join(busy))
        time.sleep(10.0)
        busy = [jid for jid in busy if item_busy(kdir, jid)]
        if not busy:
            return _drive(kdir, log, False)

    def launch(jid):
        (kdir / "items" / jid).mkdir(parents=True, exist_ok=True)
        return [py, "-I", "-B", me, "--item", jid, "--run", str(kdir)], env, str(kdir / "items" / jid / "log.txt")

    def result_of(jid):
        r_ = read_json_safe(kdir / "items" / jid / "result.json", None)
        notice_energy_rose(kdir, jid, r_, log)
        return r_
    log(f"pool: {len(jobs)} runs ({len(done)} done before, {len(not_run)} not run), memory rule {mem:.3e}")
    faults, not_started = RUN74.run_pool(jobs, launch, result_of, kdir, mem=mem, cap_epoch=cap_epoch, log=log)
    for jid in not_started:
        if not faults:
            write_json(kdir / "items" / jid / "result.json", dict(item=jid, word="CUT", final=True, identity=IDENTITY,
                                                                 reason="past the wall cap (not started)"))
    if faults:
        write_json(kdir / "CODE_FAULT", dict(faults=faults, not_started=not_started))
        log("code fault: " + ", ".join(f_["id"] for f_ in faults))
        return 1
    pool_end = time.time()
    l2 = c10_second(kdir, log, tag="after the pool")
    write_json(kdir / "items" / "c10_for_final.json", dict(path=(l2 or {}).get("path"), pool_ended_epoch=pool_end,
                                                         taken_epoch=(l2 or {}).get("started_epoch")))
    log("final process")
    with open(kdir / "logs_final.txt", "a") as fh:
        rc = subprocess.call([py, "-I", "-B", me, "--final", "--run", str(kdir)], stdout=fh, stderr=subprocess.STDOUT,
                             env=env)
    wr = read_json_safe(kdir / "items" / "words.json", None)
    if wr is None or wr.get("code_fault") or rc != 0:
        write_json(kdir / "CODE_FAULT", dict(item="final", rc=rc, error=(wr or {}).get("error") or
                                             (wr or {}).get("reason"), traceback=(wr or {}).get("traceback")))
        log("code fault in the final process")
        return 1
    (kdir / "ALL_DONE").write_text(str(time.time()))
    log("all done")
    return 0


def rung_record(r_):
    """the record of one run as (F8) and the words read it (a reading that is missing stays None)"""
    if r_ is None or (r_.get("word") in (None, "NOT RUN") and r_.get("Phi") is None):
        return dict(word=(r_ or {}).get("word"), reason=(r_ or {}).get("reason"), Phi=None)
    rd = (r_.get("readouts") or {})
    m = rd.get("m574_readouts") or {}
    o8_ = rd.get("o8") or {}
    desc = dict(split=None, flags=rd.get("flags", []), sector=m.get("sector"), Sigma=m.get("Sigma"),
                Sigma_start=None, carrier=m.get("carrier"), carrier_signs=m.get("carrier_signs"), A_ps=m.get("A_ps"),
                tilt_max=m.get("tilt_max"), zero_radius=m.get("zero_radius"))
    return dict(word=r_.get("word"), grade=r_.get("grade"), reason=r_.get("reason"), Phi=r_.get("Phi"),
                Delta=r_.get("Delta_end"), f_top=o8_.get("f_top"), m_bar=o8_.get("m_bar"),
                held=r_.get("checks_held_every"), energy_rose=r_.get("energy_rose"), desc=desc,
                flags=rd.get("flags", []))


def final_process(kdir):
    """the readers across runs, the route comparison (E7), the prints, C-6 and C-7, (F8), the words; C-10 read from
    its second listing (taken by the driver before this process)"""
    kdir = Path(kdir)
    rec = dict(item="final", code_fault=False, started_epoch=time.time())
    try:
        bad = foreign_records(kdir, IDENTITY)
        if bad:
            raise SystemExit("refused: records of another frozen identity: " + ", ".join(bad[:10]))
        runs = {sp["id"]: read_json_safe(kdir / "items" / sp["id"] / "result.json", None) for sp in run_specs()}
        st = read_json(kdir / "items" / "controls_state.json")["controls"]
        c6f = st["C-6"].get("failing_input") or {}
        st["C-6"] = dict(c6_read(runs.get("R1_A24_dir+_n0"), runs.get("R1_A24_dir-_n0")), failing_input=c6f)
        st["C-6"]["met"] = bool(st["C-6"]["met"] and c6f.get("met"))
        st["C-7"] = c7_read(runs)
        cut = read_json(kdir / "items" / "cut.json")
        cars = {res: read_json(kdir / "items" / f"carry_{res}.json") for res in RES_ORDER}
        E_line = abs(cars["A24"]["E_line"])
        # C-10's second listing: the one the driver took after the last process of the pool ended
        c10r = c10_for_final(kdir)
        st["C-10"]["listing_2"] = c10r
        if not c10r["met"]:
            st["C-10"]["met"] = False
        ctx = dict(runs={res: {} for res in RES_ORDER}, r2={}, controls=st, carry=cars, seed2={}, cut=cut,
                   E_line=E_line)
        setups = {}
        for res in RES_ORDER:
            for vec in ("dir", "time"):
                ctx["runs"][res][vec] = rung_record(runs.get(f"R1_{res}_{vec}+"))
        for vec in ("dir", "time"):
            for res in RES_ORDER:
                rr = ctx["runs"][res][vec]
                if rr.get("desc") is not None:
                    try:
                        rr["desc"]["Sigma_start"] = start_sigma(kdir, f"R1_{res}_{vec}+", res, vec, setups)
                    except Exception as e:  # noqa: BLE001  (a reading that is missing: the clause not met, named)
                        rr["desc"]["Sigma_start"] = None
                        rr["desc"]["Sigma_start_error"] = f"{type(e).__name__}: {e}"
                    S, S0 = _num(rr["desc"].get("Sigma")), _num(rr["desc"].get("Sigma_start"))
                    rr["desc"]["split"] = None if S is None or S0 is None else bool(S >= max(10.0 * S0, 1e-6))
            a, b = runs.get(f"R1_A24_{vec}+"), runs.get(f"R2_A24_{vec}+")
            ctx["r2"][vec] = dict(compare_ends(kdir, a, b, "A24", E_line, setups),
                                  word=(b or {}).get("word"), energy_rose=bool((b or {}).get("energy_rose")))
            kick_runs = [sp["id"] for sp in run_specs() if sp.get("vec") == vec]
            ctx.setdefault("rose", {})[vec] = sorted(r_ for r_ in kick_runs if (runs.get(r_) or {}).get("energy_rose"))
            ctx["seed2"][vec] = compare_ends(kdir, a, runs.get(f"R1_A24_{vec}+_n7577"), "A24", E_line, setups,
                                             kind="seed")
        w = words(ctx)
        sign = compare_ends(kdir, runs.get("R1_A24_dir+"), runs.get("R1_A24_dir-"), "A24", E_line, setups,
                            kind="sign", flip=True)
        try:
            aw = read_json(RDIR / "data" / "m5_74_summary.json")["after_the_words"]["runs"]
            m574 = {f"{res}_{vec}": (aw.get(f"I_{res}_{vec}+_s2") or {}).get("stop") for res in ("A24", "B24", "A48")
                    for vec in ("dir", "time")}
        except Exception as e:  # noqa: BLE001  (a print only)
            m574 = dict(unread=str(e))
        rec["o11"] = dict(falls={v: w["kicks"][v]["falls"] for v in ("dir", "time")},
                          drops={v: {res: (ctx["runs"][res][v] or {}).get("Delta") for res in RES_ORDER}
                                 for v in ("dir", "time")},
                          ordering={v: sorted((r_ for r_ in RES_ORDER if w["kicks"][v]["falls"].get(r_) is not None),
                                              key=lambda r_: -w["kicks"][v]["falls"][r_]) for v in ("dir", "time")},
                          m574_stops_over_E_line=m574)
        rec["second_sign"] = sign
        rec.update(words=w, controls=st, prints=dict(seed2=ctx["seed2"], r2=ctx["r2"]))
        rec["energy_rose_runs"] = sorted(k for k, v in runs.items() if (v or {}).get("energy_rose"))
    except BaseException as e:  # noqa: BLE001
        rec.update(code_fault=True, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
    finally:
        rec["ended_epoch"] = time.time()
        rec["identity"] = IDENTITY
        write_json(kdir / "items" / "words.json", rec)
    return rec


def start_sigma(kdir, rid, res, vec, setups):
    if res not in setups:
        setups[res] = setup_res(res)
    L, line, pg, F = setups[res]
    z = load_npz(Path(kdir) / "items" / rid / "end.npz")
    rho09 = read_json(Path(kdir) / "items" / f"carry_{res}.json")["rho09"]
    rd = KK.readouts(pg, z["X0"], z["X0"], line, rho09, vec, None, None)
    return rd["Sigma"]


def compare_ends(kdir, a, b, res, E_line, setups, kind="route", flip=False):
    """two runs from one start (R1 and R2, or the two seeds), or the two signs (flip: the second's change from the line
    flipped by the director flip first; the minimum over the turns of (E7) covers the turn by 2 pi / 3): the same
    endpoint when both are endpoints with d of (E7) at most 1e-4 and energies within 1e-9 |E_line|"""
    if a is None or b is None:
        return dict(state="not compared", same=False, apart=False)
    if not (is_end(a) and is_end(b)):
        return dict(state="no endpoint", same=False, apart=False, words=[a.get("word"), b.get("word")])
    if res not in setups:
        setups[res] = setup_res(res)
    L, line, pg, F = setups[res]
    Xa = load_npz(Path(kdir) / "items" / a["item"] / "end.npz")["X"]
    Xb = load_npz(Path(kdir) / "items" / b["item"] / "end.npz")["X"]
    if flip:
        Xb = line + (Xb - line) * np.where(np.isin(np.arange(10), FLIP_D), -1.0, 1.0)[None, None, :]
    d = KK.dist_e7(pg, Xb, Xa, line)
    dE = abs(a["Delta_end"] - b["Delta_end"])
    same = bool(d["d"] is not None and d["d"] <= 1e-4 and dE <= 1e-9 * E_line)
    st = ("turned copies of one another" if same else "different: a branch of the descent") if kind == "sign" else (
        "same" if same else ("depends" if kind == "seed" else "apart"))
    return dict(state=st, same=same, apart=bool(not same), d=d, dE=dE)


# ============================================================================= the toy chain (selftest only)
TOY_DELTA = float(os.environ.get("M575_TOY_DELTA", "0.02"))   # not C-1's closed form (delta 0.03)


def toy_background(grid):
    """a toy in place of the stored line (the selftest's chain only, never a run of the record): the closed form of
    zero coupling at delta = 0.02 (not C-1's closed form at 0.03) on the read's radial grid, with the lowest values of
    its own half-integer block at 3/2 and their contents written as a stored end would hold them"""
    r = HX.grid_r(grid)
    X10 = HX.closed_X10(r, TOY_DELTA)
    hs = HX.local_hessians(X10, r, CFG)
    bm = HX.block_matrices(hs, r, KK.ANTI, KK.NU, True)
    D, C, G = bm["D"], bm["C"], bm["G"]
    nb, mb = G.shape
    A = np.zeros((nb * mb, nb * mb), complex)
    for k in range(nb):
        A[k * mb:(k + 1) * mb, k * mb:(k + 1) * mb] = D[k]
        if k < nb - 1:
            A[k * mb:(k + 1) * mb, (k + 1) * mb:(k + 2) * mb] = C[k]
            A[(k + 1) * mb:(k + 2) * mb, k * mb:(k + 1) * mb] = np.conj(C[k]).T
    g = G.ravel()
    sel = g > 0
    sq = 1.0 / np.sqrt(g[sel])
    w = np.linalg.eigvalsh(sq[:, None] * A[np.ix_(sel, sel)] * sq[None, :])
    rho09 = float(np.interp(0.9 * TOY_DELTA / 2.0, X10[:, 1], r))
    below = []
    for k, mu in enumerate(w[:12]):
        z = HX.inverse_vector(bm, mu, seed=KK.SEED_V)
        below.append(dict(k=k, value=float(mu), content=HX.vector_content(bm, z, rho09)))
    E = KK.PG(r, 24, CFG, KK.line_samples(X10, 24)).energy(KK.line_samples(X10, 24), need_grad=False)
    end = {"blocks": {"h3": {"values": {"below": below}}}, "rho_0.9": rho09, "continuation": {"E_continued": E}}
    return dict(dir=f"toy_{grid}", end=end, sha="toy", sha_due="toy", ok=True, r=r, X10=X10)


def toy_hook(kdir):
    """the selftest's chain on toys: honoured only for a run folder under this run folder's cache/tmp with the
    environment naming it; the stored line replaced by toy_background, the counts due by the toy's own, the shift of
    the metric above the toy's lowest value (a toy line's lowest value lies far below the stored line's -5.68)"""
    if not (os.environ.get("M575_TOY_CHAIN") == "1" and str(Path(kdir).resolve()).startswith(
            str((KDIR / "cache" / "tmp").resolve()))):
        return False
    cache = {}

    def fake(grid):
        if grid not in cache:
            f = Path(kdir) / f"toy_bg_{grid}.json"
            if f.exists():
                d = read_json(f)
                d["r"], d["X10"] = HX.grid_r(grid), HX.closed_X10(HX.grid_r(grid), TOY_DELTA)
            else:
                d = toy_background(grid)
                write_json(f, {k: v for k, v in d.items() if k not in ("r", "X10")}, stamp=False)
            cache[grid] = d
        return cache[grid]
    KK.load_line = fake
    global PRECOND_SHIFT
    PRECOND_SHIFT = float(os.environ.get("M575_TOY_SHIFT", PRECOND_SHIFT))
    due = json.loads(os.environ.get("M575_TOY_L5", "{}"))
    L5_DUE.update({k: int(v) for k, v in due.items()})
    return True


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


def toy_polar(N=6, nr=12, rmin=1e-2, R=2.0):
    """a toy of the grid family: the closed form of zero coupling at delta = 0.03 on a small geometric grid"""
    r = np.concatenate([[0.0], np.geomspace(rmin, R, nr)])
    X10 = HX.closed_X10(r, 0.03)
    line = KK.line_samples(X10, N)
    pg = KK.PG(r, N, CFG, line)
    return r, X10, line, pg, EN.F1(pg, X10)


def toy_kick(pg, line, amp=3e-3, nu=1.5, ents=(6, 7)):
    """a constructed 3/2 pair-to-director harmonic in the core (not a stored vector)"""
    p = np.exp(-0.5 * (np.log(np.maximum(pg.r, 1e-300)) - np.log(0.06)) ** 2) * (pg.r > 0)
    p[-1] = 0.0
    V = np.zeros_like(line)
    V[:, :, ents[0]] = p[:, None] * np.real((0.7 + 0.2j) * np.exp(1j * nu * pg.phi))[None, :]
    V[:, :, ents[1]] = p[:, None] * np.real((-0.3 + 0.9j) * np.exp(1j * nu * pg.phi))[None, :]
    return amp * V


def selftest_energy(ck):
    r, X10, line, pg, F = toy_polar()
    rng = np.random.default_rng(11)
    x = pg.pack(line) + 3e-3 * rng.standard_normal(pg.n) * (np.arange(pg.n) >= 10)
    X = pg.unpack(x)
    E, g = F.delta_grad(x)
    h = 1e-6
    idx = rng.choice(pg.n, 40, replace=False)
    fd = np.array([(F.delta(x + h * np.eye(1, pg.n, i)[0]) - F.delta(x - h * np.eye(1, pg.n, i)[0])) / (2 * h)
                   for i in idx])
    err = float(np.max(np.abs(fd - g[idx])) / np.max(np.abs(g)))
    ck("(F1) gradient through the adjoint against differences (toy 13 radii, N 6, seed 11)", err <= 1e-6, f"{err:.1e}")
    _, gY = F.S.pgE.energy(F.S.to_n(X), need_grad=True, X_ref=F.S.ref_n)
    gf = pg.adj(gY[:, ::3, :])
    errf = float(np.max(np.abs(fd - gf[idx])) / np.max(np.abs(g)))
    ck("  its failing input (every third sample in place of I^T) misses", errf > 1e-6, f"{errf:.1e}")
    ab = F.hessian(X)
    ab2 = EN.assemble_f2(F, X, literal=True)
    e2 = float(np.max(np.abs(ab - ab2)) / np.max(np.abs(ab)))
    ck("(F2) projected blocks against M5.74's blocks on 3N projected literally", e2 <= 1e-13, f"{e2:.1e}")
    errs = []
    for _ in range(3):
        v = rng.standard_normal(pg.n)
        Hv = EN.band_matvec(ab, v)
        fdh = (F.delta_grad(x + h * v)[1] - F.delta_grad(x - h * v)[1]) / (2 * h)
        errs.append(float(np.max(np.abs(Hv - fdh)) / np.max(np.abs(Hv))))
    ck("(F2) H v against differences of the gradient (3 random v)", max(errs) <= 1e-6, f"{max(errs):.1e}")
    F1N = EN.F1(pg, X10, mult=1)
    abN = F1N.hessian(X)
    ck("  the Hessian projected from N (mult 1) misses the differences of the 3N gradient",
       float(np.max(np.abs(EN.band_matvec(abN, v) - fdh)) / np.max(np.abs(Hv))) > 1e-6)
    abK = KK.assemble(pg, X)
    e3 = float(np.max(np.abs(abN - abK)) / np.max(np.abs(abK)))
    ck("(F2) with mult 1 equals M5.74's assemble on N angles", e3 <= 1e-13, f"{e3:.1e}")
    blk = F.hessian(X, out="blocks")
    blk2 = band_to_blocks(ab, pg)
    e4 = max(float(np.max(np.abs(blk["D"] - blk2["D"]))), float(np.max(np.abs(blk["C"] - blk2["C"]))))
    ck("ring blocks from the band equal the assembled ring blocks", e4 <= 1e-12 * np.max(np.abs(ab)), f"{e4:.1e}")
    c1 = KK.count_rings(blk, -1e-5)[0]
    c2 = count_band(pg, ab, -1e-5)[0]
    dn = int(np.sum(np.linalg.eigvalsh(EN.band_to_dense(ab) / np.sqrt(np.outer(pg.Gx, pg.Gx))) < -1e-5))
    ck("the count over ring blocks equals the dense count", c1 == c2 == dn, f"{c1} {c2} {dn}")
    ck("band products: dsbmv equals M5.74's band_matvec",
       float(np.max(np.abs(EN.band_matvec(ab, v) - KK.band_matvec(ab, pg.kd, v)))) <= 1e-12 * np.max(np.abs(Hv)))
    # (F1) at the line on N and 3N: equal (an angle-independent field), L6's form
    El3, El1 = F.E_line, pg.energy(line, need_grad=False)
    ck("L6's form on the toy: (F1) at the line on 3N against (E1) on N", abs(El3 - El1) <= 1e-13 * abs(El1),
       f"{abs(El3 - El1) / abs(El1):.1e}")
    # the flip: Delta and its gradient exact under the director flip
    fl = KK.flip_signs(FLIP_D, pg)
    xk = pg.pack(line + toy_kick(pg, line))
    Ep, gp = F.delta_grad(xk)
    xm = pg.pack(line) + fl * (xk - pg.pack(line))
    Em, gm = F.delta_grad(xm)
    ck("(F1) and its gradient exact to the bit under the director flip", Ep == Em and np.array_equal(gm + 0.0,
                                                                                                      fl * gp + 0.0))
    abp = F.hessian(pg.unpack(xk))
    abm = F.hessian(pg.unpack(xm))
    kd = pg.kd
    sgn = np.zeros_like(abp)
    for d in range(kd + 1):
        sgn[kd - d, d:] = fl[:pg.n - d] * fl[d:]
    ck("(F2) exact to the bit under the director flip", np.array_equal(abm + 0.0, sgn * abp + 0.0))
    # (F4) fires and does not: C-12's toy at other numbers (7, 6, 10) against the closed form
    for m in (7, 6, 10):
        rr_ = control_C12(m=m)
        c_, p_ = rr_["rows"]["crossing"], rr_["rows"]["no_crossing"]
        ck(f"(F4) on the pin toy at number {m}: code against closed form, and the pass case",
           abs(c_["ratio"] - c_["closed"]) <= 1e-6 * c_["closed"] and p_["held"] and p_["ratio"] <= 1e-6,
           f"code {c_['ratio']:.6g} closed {c_['closed']:.6g} held {c_['held']}; pass {p_['ratio']:.1e}")
        if m != 7:
            ck(f"  9: C-12's failing input through the record's check (the same sampling on both sides) does not fire"
               f" at number {m}", rr_["failing_input_fails"] and c_["failing_ratio"] == 0.0,
               f"{c_['failing_ratio']}")
    ck("  (F4) fires at numbers 6 and 10 (ratios above 1) and holds at 7 (0.59 at plan time)",
       (not control_C12(m=6)["rows"]["crossing"]["held"]) and (not control_C12(m=10)["rows"]["crossing"]["held"])
       and control_C12(m=7)["rows"]["crossing"]["held"])
    for t0 in (0.29, 0.5):
        rr_ = control_C14(t0=t0, t_node=1.0)
        c_, p_ = rr_["rows"]["inside"], rr_["rows"]["at_node"]
        ck(f"(F5) on the radial kink at t = {t0}: code against closed form; fires; the node case (t = 1) holds",
           abs(c_["ratio"] - c_["closed"]) <= 1e-6 * c_["closed"] and (not c_["held"]) and p_["held"],
           f"code {c_['ratio']:.4g} closed {c_['closed']:.4g}; node {p_['ratio']:.1e}")
        ck(f"  9: C-14's failing input through the record's check (six points on both sides) does not fire at "
           f"t = {t0}", rr_["failing_input_fails"] and c_["failing_ratio"] == 0.0, f"{c_['failing_ratio']}")
    o = F.o10(X)
    ck("O10 on a toy: the four samplings and the three terms sum", all(
        abs(o[k]["all"] - (o[k]["quartic"] + o[k]["A2"] + o[k]["pin"])) <= 1e-12 * abs(F.E_line) for k in
        ("3N", "6N", "12N", "3N_gauss12")), json.dumps({k: o[k]["all"] for k in ("3N", "6N", "12N", "3N_gauss12")}))


def selftest_routes(ck, work):
    work = Path(work)
    # the shift rule on a constructed quadratic: interior Newton, onto the radius, bisection
    n = 6
    H = np.diag([3.0, 2.0, 1.0, 0.5, -0.5, -2.0])
    Mb = EN.dense_to_band(np.eye(n), 0)
    Hb = EN.dense_to_band(H, 0)
    lin = DS.Lin(Hb, Mb, np.ones(n))
    g = np.array([1.0, -1.0, 0.5, 0.2, 0.3, 0.1])
    sh = DS.shift_rule(lin, g, 0.5)
    s_ex = -g / (np.diag(H) + sh["mu"])
    ck("shift rule: indefinite H, a step on the radius by Newton's iteration",
       sh["ok"] and abs(sh["ns"] - 0.5) <= 1e-12 and np.allclose(sh["s"], s_ex * 0.5 / np.linalg.norm(s_ex)),
       f"mu {sh['mu']:.4g} trials {len(sh['trials'])} kind {sh['kind']}")
    Hp = EN.dense_to_band(np.diag([3.0, 2.0, 1.0, 0.5, 0.5, 2.0]), 0)
    linp = DS.Lin(Hp, Mb, np.ones(n))
    sh2 = DS.shift_rule(linp, g, 100.0)
    ck("shift rule: positive definite H, the Newton step inside the radius", sh2["mu"] == 0.0 and sh2["kind"] ==
       "interior", f"{sh2['kind']}")
    g3 = np.array([1e-3, 0, 0, 0, 0, 0.0])
    sh3 = DS.shift_rule(lin, g3, 10.0)
    ck("shift rule: the hard case (the step inside the radius at the final shift), bisection toward the last failed",
       sh3["ns"] < 10.0 and sh3["kind"].startswith("bisection") and 2.0 < sh3["mu"] <= 4.0 and len(sh3["trials"]) ==
       12, f"mu {sh3['mu']:.6g}, {sh3['kind']}, trials {len(sh3['trials'])}")
    Hbad = EN.dense_to_band(np.diag([-1e30] * n), 0)
    sh4 = DS.shift_rule(DS.Lin(Hbad, Mb, np.ones(n)), g, 1.0)
    ck("shift rule: 12 failed trials read FACTORIZATIONS SPENT", (not sh4["ok"]) and len(sh4["trials"]) == 12)
    # the step along negative curvature from the seed's floor: 12 wells at the saddle (Q7's size, other seeds)
    for seed in (101, 202):
        P = WellsProblem(12, seed)
        res = DS.trust_region(P, np.zeros(12), work / f"w{seed}.npz")
        y = res["x"]
        ck(f"wells (12, seed {seed}) from the saddle: an endpoint, every |y| equal to 1", res["word"] == "ENDPOINT"
           and np.max(np.abs(np.abs(y) - 1.0)) <= 1e-10 and abs(P.delta(y) + 12) <= 1e-12,
           f"{res['word']} {res.get('grade')} steps {res['state']['step']} dev {np.max(np.abs(np.abs(y) - 1)):.1e}")
        rf = DS.trust_region(P, np.zeros(12), work / f"wf{seed}.npz", no_completion=True, cap=50)
        ck("  without the completion it stays at the saddle to its cap (50 here)", rf["word"] == "CAP SPENT" and
           np.max(np.abs(rf["x"])) == 0.0 and rf["state"]["step"] == 50, f"{rf['word']} after {rf['state']['step']} "
           "steps")
    et = end_test_at(WellsProblem(12, 1), np.zeros(12))
    ck("the end test refuses the saddle (H + sigma_b G does not factorize)", et["word"] is None and
       not et["factorizes"])
    ck("  its failing input (the decrement alone) reads an endpoint at the saddle",
       end_test_at(WellsProblem(12, 1), np.zeros(12), decrement_only=True)["word"] == "ENDPOINT")
    # round-off, the branch that factorizes: a ring with a free turn (the AT ROUND-OFF grade reachable)
    P = RingProblem("c", 24, p=0.5)
    y0 = P.T.T @ ring_start(24, "T3")
    P.E_start = P.delta(y0)
    res = DS.trust_region(P, y0, work / "ring_c.npz")
    nw = res["state"].get("newton")
    ck("round-off, factorizing branch: the 30 Newton steps ran and a grade was read (ring (c), u^2 weight halved, T3)",
       nw is not None and res["word"] in ("ENDPOINT", "STALLED AT ROUND-OFF"),
       f"{res['word']} {res.get('grade')} dec {res.get('decrement')} newton steps {(nw or {}).get('i')}")
    # round-off, the branch that does not factorize: a shallow saddle (the radius grows, then the run ends)
    P2 = ShallowSaddle()
    res2 = DS.trust_region(P2, np.zeros(P2.n), work / "shallow.npz")
    ck("round-off, non-factorizing branch: the radius grows by 4 and the run ends SHALLOW SADDLE AT ROUND-OFF",
       res2["word"] == "SHALLOW SADDLE AT ROUND-OFF", f"{res2['word']} steps {res2['state']['step']}")
    # a sector's own minimum
    P3 = SectorToy(4, 3)
    x0 = np.concatenate([np.full(4, 0.3), np.zeros(3)])
    res3 = DS.trust_region(P3, x0, work / "sector.npz")
    ck("a sector's own minimum: MINIMUM IN ITS SECTOR ONLY with the other block's count",
       res3["word"] == "MINIMUM IN ITS SECTOR ONLY" and res3.get("other_count") == 3,
       f"{res3['word']} {res3.get('grade')} other {res3.get('other_count')}")
    P3b = SectorToy(4, 3)
    P3b.sector_mask = None
    res3b = DS.trust_region(P3b, x0, work / "sector_b.npz", cap=80)
    ck("  without the sector rule the same start reads no endpoint", res3b["word"] != "ENDPOINT" and
       res3b["word"] != "MINIMUM IN ITS SECTOR ONLY", f"{res3b['word']}")
    # the end test's two grades on rings at other parameters (Q6's)
    gr = []
    for case, N, start, prm in (("b", 24, "S", dict(q=0.125, c=1 / 32)), ("c", 36, "T3", dict(p=0.5)),
                                ("c", 48, "T3", dict(p=0.5))):
        rr_ = ring_run(case, N, start, "R1", work, prm)
        gr.append((case, N, start, rr_["word"], rr_["grade"]))
    ck("the end test's grades on rings (Q6's parameters): endpoints read", all(g_[3] == "ENDPOINT" for g_ in gr),
       str(gr))
    # R2 followed by the trust region on a ring
    rr2 = ring_run("b", 24, "S", "R2", work, dict(q=0.125, c=1 / 32))
    ck("R2 (L-BFGS-B, then the trust region) on a ring reaches an endpoint", rr2["word"] == "ENDPOINT",
       f"{rr2['word']} {rr2['grade']}")
    # C-5 at other inputs: 12 wells, seed 333
    c5 = control_C5(n=12, seed=333, work=work / "c5", stable_m=-0.3, chain_n=150, stable_noise_seed=55,
                    twowell_noise_seed=44)
    ck("C-5's code at other inputs (12 wells, seed 333; chains of 150 nodes, m = -0.3, noise seeds 55, 44): every "
       "part met (the mirror scored), each failing input fails",
       c5["met"] and c5["failing_input_fails"], json.dumps({k: v.get("met", v.get("fails")) for k, v in
                                                            c5["parts"].items()}))


class ShallowSaddle(ProblemBase):
    """a saddle whose negative value (-2e-5, below -sigma_b) is too shallow for the round-off of a summed energy of
    size 1e10 (rho = 1e-5): E = -1e-5 y_0^2 + y_1^2; at every radius up to 1e4 times the start (1e-3) the predicted
    decrease stays below 1e3 rho"""

    def __init__(self):
        self.n = 2
        self.eps = 1e-5
        self.x_line = np.zeros(2)
        self.G = np.ones(2)
        self.Mb = np.ones((1, 2))
        self.w = np.array([1e-6, 0.0])
        self.nu0 = 1e-6

    def delta(self, y):
        return float(-self.eps * y[0] ** 2 + y[1] ** 2)

    def delta_grad(self, y):
        return self.delta(y), np.array([-2 * self.eps * y[0], 2 * y[1]])

    def hess(self, y):
        return np.array([[-2 * self.eps, 2.0]])

    def rho(self, y):
        return 1e-5

    def escale(self, y, E):
        return 1.0

    def check_f4(self, y, E):
        return None


def selftest_resume(ck, work):
    """checkpoint and resume: R1 on a polar toy kicked by a constructed 3/2 harmonic, stopped at a step and resumed,
    against the same run uninterrupted: equal to the bit; and the two signs of a toy kick images to the bit under
    the director flip (C-6's reading)"""
    work = Path(work)
    r, X10, line, pg, F = toy_polar(N=12, nr=10)
    Mb = metric_band_toy(F, line)
    x_line = pg.pack(line)
    nf = common_field(pg, 99)
    nu0 = mnorm(Mb, pg.pack(line + 1e-9 * nf) - x_line)
    w = seed_w(pg, line, Mb, "dir", True, nu0)
    X0 = line + toy_kick(pg, line)
    cap = 24
    pa = RecordProblem(F, Mb, x_line, nu0, w)
    ra = DS.trust_region(pa, pg.pack(X0), work / "full.npz", cap=cap)

    class Stopper(RecordProblem):
        calls = 0

        def delta_grad(self, x):
            Stopper.calls += 1
            if Stopper.calls == 14:
                KK.Flags.stop = "a planted stop"
            return super().delta_grad(x)
    pb = Stopper(F, Mb, x_line, nu0, w)
    cut = False
    try:
        DS.trust_region(pb, pg.pack(X0), work / "part.npz", cap=cap)
    except LT.Cut:
        cut = True
    KK.Flags.stop = None
    st_mid = DS.load_state(work / "part.npz")[1]["step"]
    rb = DS.trust_region(RecordProblem(F, Mb, x_line, nu0, w), pg.pack(X0), work / "part.npz", cap=cap)
    same = bool(np.array_equal(ra["x"], rb["x"]) and ra["word"] == rb["word"] and
                [h_.get("E") for h_ in ra["state"]["history"]] == [h_.get("E") for h_ in rb["state"]["history"]])
    ck("R1 stopped at a step and resumed equals the uninterrupted run to the bit", cut and same,
       f"stopped at step {st_mid}, resumes {rb['state'].get('resumes')}, end {ra['word']} after "
       f"{ra['state']['step']} steps")
    # C-6's reading on toys: the two signs with n = 0
    fl = KK.flip_signs(FLIP_D, pg)
    mask = KK.flip_signs(FLIP_T, pg) > 0
    outs = {}
    for sg in (1, -1):
        p_ = RecordProblem(F, Mb, x_line, nu0, w, flip=fl, sector_mask=mask)
        X0s = line + sg * toy_kick(pg, line)
        res = DS.trust_region(p_, pg.pack(X0s), work / f"sgn{sg}.npz", cap=20)
        outs[sg] = dict(hashes=p_.hashes, Delta_end=float(F.delta(res["x"])), word=res["word"])
    c6 = c6_read(outs[1], outs[-1])
    ck("C-6's reading on a toy: the two signs images to the bit under the director flip", c6["met"],
       f"{c6['iterates_plus']} iterates")
    # its failing input: a term breaking the flip
    i = 10 + 3 * pg.nb + pg.off[6] + 1
    c = 1e-12 * abs(F.E_line)

    def extra(x):
        g = np.zeros_like(x)
        g[i] = c
        return c * x[i], g
    logs = {}
    for sg in (1, -1):
        p_ = RecordProblem(F, Mb, x_line, nu0, w, flip=fl, sector_mask=mask, extra=extra)
        DS.trust_region(p_, pg.pack(line + sg * toy_kick(pg, line)), work / f"sgnf{sg}.npz", cap=3)
        logs[sg] = dict(hashes=p_.hashes, Delta_end=0.0)
    ck("  its failing input (a term breaking the flip) parts the iterates", not c6_read(logs[1], logs[-1])[
        "iterates_equal"])


class BandedToy(ProblemBase):
    """a constructed banded problem for the memory measurement: E = x^T A x / 2 + sum x^4 / 4 (A banded, Fortran
    order; neg entries of its diagonal negative), the Hessian a fresh band per call; M = A with its diagonal raised
    above A's lowest diagonal; G = 1"""

    def __init__(self, n=6000, kd=150, neg=30, seed=3, nu0=1e-6):
        rng = np.random.default_rng(seed)
        A = np.zeros((kd + 1, n), order="F")
        A[:kd] = 1e-3 * rng.standard_normal((kd, n))
        A[kd] = 1.0 + rng.uniform(0.0, 1.0, n)
        A[kd, :neg] = -0.5
        self.A = A
        self.n = n
        self.x_line = np.zeros(n)
        self.G = np.ones(n)
        self.Mb = np.array(A, order="F", copy=True)
        self.Mb[kd] = 2.0
        w = rng.standard_normal(n)
        self.w = w * (nu0 / mnorm(self.Mb, w))
        self.nu0 = nu0

    def delta(self, x):
        return float(0.5 * x @ EN.band_matvec(self.A, x) + 0.25 * np.sum(x ** 4))

    def delta_grad(self, x):
        return self.delta(x), EN.band_matvec(self.A, x) + x ** 3

    def hess(self, x):
        H = np.array(self.A, order="F", copy=True)
        H[-1] += 3.0 * x * x
        return H

    def rho(self, x):
        return 1e-15 * float(abs(0.5 * x @ EN.band_matvec(self.A, x)) + 0.25 * np.sum(x ** 4))

    def escale(self, x, E):
        return 1.0

    def check_f4(self, x, E):
        return None


def selftest_fixes_routes(ck, work):
    """the fixes of the code read (routes): the Newton steps' stop and resume, the memory peak, the round-off
    threshold, the shallow saddle's lowest value, the sector's re-read, the state kept on a missed check, the code
    control's iterates across a resume, a solve with no factor"""
    import tracemalloc
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    # 1: a stop inside the round-off rule's Newton steps, at two different Newton steps, each resumed
    P0 = RingProblem("c", 24, p=0.5)
    y0 = P0.T.T @ ring_start(24, "T3")

    class Counting(RingProblem):
        calls = 0
        stop_at = None

        def delta_grad(self, y):
            Counting.calls += 1
            if Counting.stop_at is not None and Counting.calls == Counting.stop_at:
                KK.Flags.stop = "a planted stop"
            return super().delta_grad(y)
    Counting.calls = 0
    Pf = Counting("c", 24, p=0.5)
    full = DS.trust_region(Pf, y0, work / "nw_full.npz")
    total = Counting.calls
    nwf = full["state"].get("newton") or {}
    ck("the ring (c) at p = 1/2 from T3 enters the round-off rule's 30 Newton steps", nwf.get("i") == 30,
       f"{full['word']} {full.get('grade')} calls {total}")
    for k_back in (25, 8):
        Counting.calls = 0
        Counting.stop_at = total - k_back
        Pc = Counting("c", 24, p=0.5)
        cut = False
        try:
            DS.trust_region(Pc, y0, work / f"nw_cut{k_back}.npz")
        except LT.Cut:
            cut = True
        KK.Flags.stop = None
        Counting.stop_at = None
        mid = DS.load_state(work / f"nw_cut{k_back}.npz")[1]
        rs = DS.trust_region(Counting("c", 24, p=0.5), y0, work / f"nw_cut{k_back}.npz")
        same = bool(np.array_equal(rs["x"], full["x"]) and rs.get("decrement") == full.get("decrement") and
                    rs.get("grade") == full.get("grade") and rs["word"] == full["word"] and
                    rs["state"]["newton"]["i"] == 30 and rs["state"]["newton"]["decs"] == nwf["decs"])
        ck(f"  a stop at Newton step {(mid.get('newton') or {}).get('i')} (call {total - k_back} of {total}), resumed:"
           " x, the kept decrement, the grade and every decrement equal to the uninterrupted run", cut and same,
           f"{rs['word']} {rs.get('grade')} dec {rs.get('decrement')}")
    # 4: the peak number of live banded arrays. (a) every banded routine works on the arrays it is given (no copy):
    # the traced peak inside one call stays below a tenth of a band; (b) a step's count: at the end of every
    # factorization and after every Hessian, the traced blocks of a band's size are counted (the toy's own A
    # subtracted); the traced peak in bytes over a band is printed beside (vectors and L-BFGS-B's memory included)
    Pz = BandedToy(neg=0)
    bandz = Pz.A.nbytes
    v = np.random.default_rng(2).standard_normal(Pz.n)
    Hz = Pz.hess(v * 0.0)
    cz = EN.band_factor(EN.band_copy(Pz.Mb), overwrite=True)
    incr = {}
    for name, fn in (("dsbmv", lambda: EN.band_matvec(Hz, v)), ("dpbtrs", lambda: EN.band_solve(cz, v)),
                     ("dtbtrs", lambda: EN.band_upper_solve(cz, v)), ("dtbtrs^T", lambda: EN.band_upper_solve(cz, v, 1)),
                     ("dtbmv", lambda: EN.band_upper_matvec(cz, v))):
        tracemalloc.start()
        b0 = tracemalloc.get_traced_memory()[0]
        fn()
        incr[name] = (tracemalloc.get_traced_memory()[1] - b0) / bandz
        tracemalloc.stop()
    tracemalloc.start()
    ab = EN.band_copy(Pz.Mb)
    b0 = tracemalloc.get_traced_memory()[0]
    c2 = EN.band_factor(ab, overwrite=True)
    incr["dpbtrf in place"] = (tracemalloc.get_traced_memory()[1] - b0) / bandz
    tracemalloc.stop()
    ck("4: every banded routine works on its arrays with no copy (the traced peak inside a call below 0.1 band)",
       max(incr.values()) < 0.1 and np.shares_memory(c2, ab), json.dumps({k: round(v_, 4) for k, v_ in incr.items()}))
    del Hz, cz, ab, c2, Pz
    peaks = {}
    for label, kw, route in (("R1 from a small start (bisection, onto the radius, completion)", dict(neg=30), "R1"),
                             ("R1 to the round-off rule's Newton steps", dict(neg=0), "R1"),
                             ("R2 then the trust region", dict(neg=30), "R2")):
        tracemalloc.start()
        P = BandedToy(**kw)
        band = P.A.nbytes
        counts = []

        def big():
            snap = tracemalloc.take_snapshot()
            return sum(1 for t_ in snap.traces if t_.size >= 0.9 * band) - 1      # the toy's own A
        keep_f, keep_h = EN.band_factor, P.hess

        def bf(ab_, overwrite=False):
            c_ = keep_f(ab_, overwrite)
            counts.append(big())
            return c_

        def hs(x_):
            H_ = keep_h(x_)
            counts.append(big())
            return H_
        EN.band_factor, P.hess = bf, hs
        try:
            x0 = 1e-2 * np.random.default_rng(1).standard_normal(P.n)
            if route == "R2":
                P.Mfac = EN.band_factor(EN.band_copy(P.Mb), overwrite=True)
                res = DS.route_two(P, x0, work / f"mem_{len(peaks)}", cap=60, tr_cap=30)
            else:
                res = DS.trust_region(P, x0, work / f"mem_{len(peaks)}.npz", cap=40)
        finally:
            EN.band_factor = keep_f
        pk_bytes = tracemalloc.get_traced_memory()[1] / band - 1.0
        tracemalloc.stop()
        st_ = res.get("state") or {}
        kinds = sorted({h_.get("kind") for h_ in st_.get("history", []) if h_.get("kind")})
        peaks[label] = (max(counts), kinds, st_.get("negcurv"), (st_.get("newton") or {}).get("i"), res["word"],
                        pk_bytes, len(counts))
        del P, res
    for label, (pk, kinds, nc, nwi, word, pkb, nm) in peaks.items():
        ck(f"4: {label}: at most four banded arrays live", pk <= 4,
           f"counted peak {pk} at {nm} moments; traced bytes {pkb:.2f} bands; kinds {kinds}; negative curvature {nc};"
           f" Newton steps {nwi}; {word}")
    allk = set(k_ for v_ in peaks.values() for k_ in v_[1])
    ck("4: the measured runs went through bisection, onto the radius, the completion and the Newton steps",
       any("bisection" in k_ for k_ in allk) and any("onto the radius" in k_ for k_ in allk)
       and any((v_[2] or 0) > 0 for v_ in peaks.values()) and any((v_[3] or 0) > 0 for v_ in peaks.values()),
       str(sorted(allk)))
    # 13: the round-off threshold strict; a predicted decrease that is not positive rejects the step (rho = 0)
    P = WellsProblem(12, 707)
    rf = DS.trust_region(P, np.zeros(12), work / "w_nocomp.npz", no_completion=True)
    ck("13: without the completion the wells stay at y = 0 to the cap (300 steps), each step rejected",
       rf["word"] == "CAP SPENT" and rf["state"]["step"] == 300 and float(np.max(np.abs(rf["x"]))) == 0.0 and
       all(h_.get("note") == "predicted decrease not positive" for h_ in rf["state"]["history"]))
    # 15: the shallow saddle's lowest value, bisected to three digits
    r2 = DS.trust_region(ShallowSaddle(), np.zeros(2), work / "shallow2.npz")
    lv = (r2.get("lowest") or {}).get("value")
    ck("15: SHALLOW SADDLE AT ROUND-OFF prints the lowest value -2e-5 to three digits, with its bracket",
       r2["word"] == "SHALLOW SADDLE AT ROUND-OFF" and lv is not None and abs(lv / -2e-5 - 1.0) <= 1e-3,
       f"{lv} {r2.get('lowest')}")
    # 16: the sector's kept state read again over all ten entries
    for c_, want in ((-1.0, "ENDPOINT"), (1.0, "MINIMUM IN ITS SECTOR ONLY")):
        S_ = SectorToy(4, 3, c=c_)
        xb = np.concatenate([np.ones(4), np.zeros(3)])
        S_.E_start = S_.delta(np.concatenate([np.full(4, 0.3), np.zeros(3)]))
        word, grade, dec, extra = DS.sector_reread(S_, xb, lambda d: "WITHIN THE BAND" if d is not None and
                                                   0.0 <= d <= 1e-24 else None, "MINIMUM IN ITS SECTOR ONLY",
                                                   "AT ROUND-OFF", 1e-20)
        ck(f"16: the sector's kept state read over all entries (other block curvature {-2 * c_:+.0f}): {want}",
           word == want, f"{word} {grade} {extra}")
    # 17: the state kept on a missed check (R1 and R2's first phase)

    class Picky(WellsProblem):
        def check_f4(self, y, E):
            held = bool(np.max(np.abs(y)) <= 0.6)
            return dict(ratio=0.0 if held else 2.0, held=held)
    P = Picky(12, 909)
    rm = DS.trust_region(P, np.zeros(12), work / "picky.npz")
    xm = KK.load_npz(work / "picky_missed.npz")["x"]
    ck("17: R1: a missed (F4) keeps the last state that met it (the missed state saved beside)",
       rm["word"] == "SAMPLING NOT HELD" and np.max(np.abs(rm["x"])) <= 0.6 and np.max(np.abs(xm)) > 0.6,
       f"kept max {np.max(np.abs(rm['x'])):.3f}, missed {np.max(np.abs(xm)):.3f}, step {rm.get('last_ok_step')}")

    class PickyRing(RingProblem):
        n_f4 = 0

        def check_f4(self, y, E):
            PickyRing.n_f4 += 1
            held = PickyRing.n_f4 < 3
            return dict(ratio=0.0 if held else 2.0, held=held, d=float(self.delta(y)))
    Pr = PickyRing("b", 24, q=0.125)
    yr = Pr.T.T @ ring_start(24, "S")
    Pr.E_start = Pr.delta(yr)
    Pr.Mfac = EN.band_factor(EN.band_copy(Pr.Mb), overwrite=True)
    rr2 = DS.route_two(Pr, yr, work / "picky_r2")
    inf = rr2.get("phase1") or {}
    ck("17: R2's first phase: a missed (F4) keeps the last iterate that met it (iteration 20), the missed one beside",
       rr2["word"] == "SAMPLING NOT HELD" and inf.get("last_ok_iteration") == 20 and
       Path(inf.get("missed_saved", "")).exists(), f"{rr2['word']} last ok {inf.get('last_ok_iteration')}")
    # 22: the code control's iterates across a resume, on a polar toy
    r, X10, line, pg, F = toy_polar(N=12, nr=10)
    Mb = metric_band_toy(F, line)
    x_line = pg.pack(line)
    nu0 = mnorm(Mb, pg.pack(line + 1e-9 * common_field(pg, 99)) - x_line)
    w = seed_w(pg, line, Mb, "dir", True, nu0)
    fl = KK.flip_signs(FLIP_D, pg)
    mask = KK.flip_signs(FLIP_T, pg) > 0
    outs = {}
    for sg in (1, -1):
        stop_at = 9 if sg < 0 else None

        class S2(RecordProblem):
            n = 0

            def delta_grad(self, x):
                S2.n += 1
                if stop_at is not None and S2.n == stop_at:
                    KK.Flags.stop = "a planted stop"
                return super().delta_grad(x)
        p_ = S2(F, Mb, x_line, nu0, w, flip=fl, sector_mask=mask)
        f_ = work / f"c6r{sg}.npz"
        try:
            res = DS.trust_region(p_, pg.pack(line + sg * toy_kick(pg, line)), f_, cap=20)
        except LT.Cut:
            KK.Flags.stop = None
            stop_at = None
            p_ = S2(F, Mb, x_line, nu0, w, flip=fl, sector_mask=mask)
            res = DS.trust_region(p_, pg.pack(line + sg * toy_kick(pg, line)), f_, cap=20)
        outs[sg] = dict(hashes=p_.hashes, Delta_end=float(F.delta(res["x"])), resumes=res["state"]["resumes"])
    c6 = c6_read(outs[1], outs[-1])
    ck("22: C-6's reading with the - sign stopped and resumed: every iterate equal to the bit", c6["met"] and
       outs[-1]["resumes"] == 1, f"{c6['iterates_plus']} and {c6['iterates_minus']} iterates")
    # 25
    try:
        EN.band_solve(None, np.ones(3))
        ok = False
    except FloatingPointError:
        ok = True
    ck("25: a banded solve with no factor raises", ok)
    # 20: C-13's start S: equal content at every carried number, the constant term included
    for N in (24, 36):
        Pw = RingProblem("a", N)
        wts = Pw.weights(Pw.T.T @ ring_start(N, "S", seed=4242))["w"][:N // 2]
        ck(f"20: S on {N} angles: equal content at numbers 0 to {N // 2 - 1}", float(np.max(wts) / np.min(wts)) <=
           1.0 + 1e-9, f"{np.min(wts):.6g} {np.max(wts):.6g}")


def selftest_fixes_launcher(ck, work):
    """the fixes of the code read (records and launcher): identities, the freeze's refusal, the tries and the retry,
    the notice of ENERGY ROSE, the second listing on every exit path, the lock, the serial part's wall cap"""
    global IDENTITY
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    src = work / "src"
    src.mkdir()
    for nm in OWN + IMPORTED:
        shutil.copy2(HERE / nm, src / nm)
    fk = work / "K"
    (fk / "items").mkdir(parents=True)
    (fk / "items" / "x.json").write_text("{}")
    try:
        freeze(fk, src, 1.0)
        ok = False
    except SystemExit:
        ok = True
    ck("2: the freeze refuses while K/items/ holds a record", ok)
    (fk / "items" / "x.json").unlink()
    I1 = freeze(fk, src, 1.0)
    ck("2: the frozen set's own check holds on a fresh freeze", not verify_frozen(fk / "scripts_frozen"))
    with open(fk / "scripts_frozen" / "m5_75_descent.py", "a") as fh:
        fh.write("# changed\n")
    (fk / "scripts_frozen" / "extra.py").write_text("# extra\n")
    vf = verify_frozen(fk / "scripts_frozen")
    ck("2: a worker's check refuses a changed frozen copy and a script outside the set", any("descent" in v for v in vf)
       and any("extra.py" in v for v in vf), str(vf))
    shutil.rmtree(fk / "scripts_frozen")
    I1 = freeze(fk, src, 1.0)
    keep_id, keep_kk = IDENTITY, KK.IDENTITY
    try:
        IDENTITY = KK.IDENTITY = I1
        write_json(fk / "items" / "carry_A24.json", dict(E_line=1.0, identity=I1))
        write_json(fk / "items" / "other.json", dict(x=1, identity="0" * 64))
        fr = foreign_records(fk, I1)
        ck("2: a record of another identity is found, one of this identity is not", fr == ["items/other.json"], str(fr))
        (fk / "items" / "other.json").unlink()
        # 5: a miss, a refused rerun, a retry with a new identity, a met try; three misses are final

        def miss():
            return _ctl("C-X", False, failing_input_fails=True)

        def hit():
            return _ctl("C-X", True, failing_input_fails=True)
        r1 = run_control("C-X", fk, miss)
        (fk / "items" / "controls" / "C-X.json").unlink()
        r2 = run_control("C-X", fk, hit)
        ck("5: a miss is a try; a rerun under the same identity is refused", (not r1["met"]) and r1["try_n"] == 1 and
           r2["state"] == "refused", f"{r1.get('try_n')} {r2['state']}")
        write_json(fk / "items" / "controls" / "C-X.json", dict(r1, identity=I1))
        write_json(fk / "CHECKS_NOT_MET", dict(controls={"C-X": {}}))
        with open(src / "m5_75_run.py", "a") as fh:
            fh.write("\n# a change of C-X's own script\n")
        I2 = retry(fk, src, "C-X", "a toy retry")
        lg = tries_log(fk)
        ent = lg["retries"][-1]
        vrec = [v["path"] for v in ent["valid_records"]]
        ck("5: the retry: a new identity, the read moved whole, the diff kept, the hashes before and after, the valid "
           "records listed (the retried control's left out)", I2 != I1 and (fk / "read_1" / "items").exists() and
           Path(ent["diff"]).stat().st_size > 0 and ent["changed"] == ["m5_75_run.py"] and
           "items/carry_A24.json" in vrec and "items/controls/C-X.json" not in vrec and ent["try_n"] == 2,
           f"{len(vrec)} valid: {vrec}")
        IDENTITY = KK.IDENTITY = I2
        ck("5: the records listed valid are accepted under the new identity", foreign_records(fk, I2) == [])
        with open(fk / "items" / "carry_A24.json", "a") as fh:
            fh.write(" ")
        ck("  a listed record changed after the retry is refused", foreign_records(fk, I2) == ["items/carry_A24.json"])
        r3 = run_control("C-X", fk, hit)
        ck("5: the try after the retry runs and is recorded (try 2, met)", r3["met"] and r3["try_n"] == 2 and
           r3["state"] == "run")
        lg = tries_log(fk)
        lg["tries"]["C-Y"] = [dict(try_n=i + 1, identity="x", met=False) for i in range(3)]
        write_tries(fk, lg)
        r4 = run_control("C-Y", fk, hit)
        ck("5: a control not met at its third try is final", r4["state"] == "final" and not r4["met"])
        lg = tries_log(fk)
        lg["tries"]["C-W"] = [dict(try_n=1, identity="r" * 64, met=False)]
        lg.setdefault("events", []).append(dict(event="a read repeated from the start", old_identity="r" * 64))
        write_tries(fk, lg)
        r7 = run_control("C-W", fk, hit)
        ck("a read repeated after a code fault is not a try: the next run is try 1, not refused", r7["state"] == "run"
           and r7["try_n"] == 1 and r7["met"], f"{r7.get('state')} {r7.get('try_n')}")
        r5 = run_control("C-Z", fk, lambda: _ctl("C-Z", True, failing_input_fails=False))
        ck("9: a control whose failing input does not fail is not met", (not r5["met"]) and r5["known_answer_met"])
        r6 = run_control("C-1", fk, lambda: _ctl("C-1", True, failing_input_fails=True))
        ck("11, 12: a control's record carries the plan's 'Already Read' and its reading before the freeze",
           r6["already_read"] == ALREADY_READ["C-1"] and "3.9e-16" in (r6["read_before_freeze"] or ""))
    finally:
        IDENTITY, KK.IDENTITY = keep_id, keep_kk
    # 6: ENERGY ROSE is a notice, not a fault; the second listing runs on every exit path
    nk = work / "N"
    nk.mkdir()
    notice_energy_rose(nk, "R1_A24_dir+", dict(energy_rose=True), log=lambda s: None)
    calls = []

    def boom():
        raise RuntimeError("a crash")
    for fn, tag in ((lambda: 0, "a return"), (boom, "an exception")):
        try:
            with_second_listing(nk, fn, log=lambda s: None, second=lambda k, lg: calls.append(tag))
        except RuntimeError:
            pass
    ck("6: the notice K/ENERGY_ROSE names the run; the second listing runs after a return and after an exception",
       "R1_A24_dir+" in (nk / "ENERGY_ROSE").read_text() and calls == ["a return", "an exception"], str(calls))

    def launch(jid):
        f = nk / f"{jid}.json"
        code = (f"import json; json.dump(dict(item='{jid}', energy_rose={jid == 'a'}, code_fault=False, final=True), "
                f"open('{f}', 'w'))")
        return [sys.executable, "-I", "-c", code], dict(os.environ), str(nk / f"{jid}.log")

    def result_of(jid):
        f = nk / f"{jid}.json"
        r_ = json.loads(f.read_text()) if f.exists() else None
        notice_energy_rose(nk, jid, r_, log=lambda s: None)
        return r_
    faults, ns = RUN74.run_pool([("a", 1.0), ("b", 1.0)], launch, result_of, nk, slots=1, mem=1.0, poll=0.05,
                                log=lambda s: None)
    ck("6: a run with ENERGY ROSE is no fault: the pool goes on launching", not faults and not ns and
       (nk / "b.json").exists())
    # 7: the lock
    lk = work / "L"
    lk.mkdir()
    code = (f"import fcntl, os, time; fh = open('{lk / 'driver.lock'}', 'a+'); fcntl.flock(fh.fileno(), "
            f"fcntl.LOCK_EX | fcntl.LOCK_NB); open('{lk / 'driver_pid.txt'}', 'w').write(str(os.getpid())); "
            f"open('{lk / 'ready'}', 'w').write('1'); time.sleep(5)")
    holder = subprocess.Popen([sys.executable, "-I", "-c", code])
    try:
        t0 = time.time()
        while not (lk / "ready").exists() and time.time() - t0 < 10:
            time.sleep(0.05)
        try:
            driver_lock(lk)
            msg = None
        except SystemExit as e:
            msg = str(e)
        ck("7: a second driver refuses and names the pid that holds the lock", msg is not None and
           str(holder.pid) in msg, msg)
    finally:
        holder.kill()
        holder.wait()
    fh = driver_lock(lk)
    ck("7: the lock is taken once the holder has ended", fh is not None)
    fh.close()
    # 23: the serial part honors the wall cap
    sk = work / "S"
    (sk / "items").mkdir(parents=True)
    keep = KK.Flags.cap_epoch
    (sk / "cap_epoch.txt").write_text(str(time.time() - 10.0))
    sr = serial(sk)
    KK.Flags.cap_epoch = keep
    ck("23: the serial part past the wall cap stops before its first part (no listing, no control)",
       sr.get("cut") and not (sk / "items" / "c10_listing_1.json").exists(), sr.get("stopped"))


class BandedSectorToy(BandedToy):
    """a banded toy with a sector: the first half of the unknowns its own sector, no coupling across; the other
    block diagonal and negative (the full end test fails); rho large enough that the round-off rule's Newton steps
    run on the sector"""

    def __init__(self, n=6000, kd=150, seed=5):
        super().__init__(n=n, kd=kd, neg=0, seed=seed)
        h = n // 2
        self.sector_mask = np.arange(n) < h
        A = self.A
        for d in range(1, kd + 1):
            j = np.arange(d, n)
            A[kd - d, d:] *= ((j - d) < h) == (j < h)
        A[:kd, h:] = 0.0
        A[kd, h:] = -0.5
        self.Mb = np.array(A, order="F", copy=True)
        self.Mb[kd] = 2.0
        self.w = self.w * self.sector_mask

    def rho(self, x):
        return 1e-9

    def count_other(self, x, H, sigma, inplace=False):
        return int(np.sum(H[-1][~self.sector_mask] < sigma))


class SectorToyRO(SectorToy):
    """the sector toy with a large rho: its end comes through the sector's Newton steps"""
    hess_calls = 0
    cut_at = None

    def rho(self, x):
        return 1e-6

    def hess(self, x):
        SectorToyRO.hess_calls += 1
        if SectorToyRO.cut_at is not None and SectorToyRO.hess_calls == SectorToyRO.cut_at:
            raise LT.Cut("a planted stop")
        return super().hess(x)


def selftest_fixes_2b(ck, work):
    """the fixes of the third read: C-10's second listing taken anew at every exit, the retry (one key for C-6, a
    change only inside the control's own code, none after SERIAL_DONE), ENERGY ROSE on any run of a kick, four banded
    arrays through the sector's Newton steps and re-read, C-10's failing input by the record's listing, no decrement
    committed twice, the item locks, a value that is not finite"""
    import tracemalloc
    global IDENTITY
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    # F1: the second listing is new at every exit; the final process reads the one taken after the pool
    lk = work / "K1"
    (lk / "items").mkdir(parents=True)
    toy = work / "toyR"
    c10_failing_listings(toy)
    keep = globals()["listing_stdlib"]
    try:
        globals()["listing_stdlib"] = lambda rdir: keep(toy)
        with_second_listing(lk, lambda: 4, log=lambda s_: None)            # an exit at CHECKS_NOT_MET
        time.sleep(0.01)
        r2 = with_second_listing(lk, lambda: 0, log=lambda s_: None)       # a second driver pass
        files = sorted((lk / "items" / "c10_second").glob("listing_*.json"))
        a_, b_ = read_json(files[0]), read_json(files[-1])
        ck("F1: every exit of the driver takes a new second listing (two exits, two listings, the second later)",
           len(files) == 2 and b_["started_epoch"] > a_["started_epoch"] and r2 == 0, str([f.name for f in files]))
        write_json(lk / "items" / "c10_for_final.json", dict(path=str(files[0]), pool_ended_epoch=b_["started_epoch"],
                                                            taken_epoch=a_["started_epoch"]))
        cf = c10_for_final(lk)
        ck("F1: the final process refuses a listing taken before the pool ended, and says which it read",
           (not cf["met"]) and not cf["after_the_pool"] and cf["read"] == str(files[0]))
    finally:
        globals()["listing_stdlib"] = keep
    parts = top_level_parts((HERE / "m5_75_run.py").read_text())
    missing = sorted(f_ for fs in CONTROL_CODE.values() for f_ in fs if f_ not in parts)
    ck("F2 (b): every name in the table of the controls' own code is a top-level definition of the run script",
       not missing, str(missing))
    # F6: C-10's failing input lists by the record's function
    t1, t2 = c10_failing_listings(work / "f6")
    ck("F6: C-10's failing input by listing_stdlib on a toy folder: one byte changed, the listings differ",
       t1 != t2 and set(t1) == set(t2))
    # F2: the retry: one key for C-6, a change only inside the control's own code, none after SERIAL_DONE
    src = work / "src"
    src.mkdir()
    for nm in OWN + IMPORTED:
        shutil.copy2(HERE / nm, src / nm)
    fk = work / "K2"
    (fk / "items").mkdir(parents=True)
    I1 = freeze(fk, src, 1.0)
    keep_id, keep_kk = IDENTITY, KK.IDENTITY
    try:
        IDENTITY = KK.IDENTITY = I1
        r_ = run_control(C6F, fk, lambda: _ctl(C6F, False, failing_input_fails=False))
        write_json(fk / "CHECKS_NOT_MET", dict(controls={"C-6": {}, "C-12": {}}))
        lg = tries_log(fk)
        ck("F2 (a): C-6's failing input has one key, C-6, in the tries log and in CHECKS_NOT_MET",
           C6F == "C-6" and "C-6" in lg["tries"] and not r_["met"])
        run_control("C-12", fk, lambda: _ctl("C-12", False, failing_input_fails=True))
        txt = (src / "m5_75_energy.py").read_text()
        (src / "m5_75_energy.py").write_text(txt.replace("F4_REL, F4_FLOOR = 1e-3, 1e-12", "F4_REL, F4_FLOOR = 2e-3, 1e-12"))
        try:
            retry(fk, src, "C-12", "a bar changed")
            ok = False
            msg = ""
        except SystemExit as e:
            ok, msg = True, str(e)
        ck("F2 (b): a retry of C-12 that changes (F4)'s bar in m5_75_energy.py is refused (the diff kept)",
           ok and "outside" in msg and (fk / "read_1").exists() is False, msg[:160])
        (src / "m5_75_energy.py").write_text(txt)
        rt = (src / "m5_75_run.py").read_text()
        rt2 = rt.replace('    r, X10, pg, F = c12_toy()\n    rows = {}\n    for tag, pc in',
                         '    r, X10, pg, F = c12_toy()\n    rows = {}  # a defect fixed\n    for tag, pc in')
        assert rt2 != rt
        (src / "m5_75_run.py").write_text(rt2)
        try:
            retry(fk, src, "C-6", "not C-6's code")
            ok6 = False
        except SystemExit:
            ok6 = True
        I2 = retry(fk, src, "C-12", "a change inside control_C12")
        ck("F2 (b): a change inside control_C12 is refused as a retry of C-6 and accepted as a retry of C-12",
           ok6 and I2 != I1 and (fk / "read_1").exists())
        (fk / "SERIAL_DONE").write_text("1")
        write_json(fk / "CHECKS_NOT_MET", dict(controls={"C-12": {}}))
        lg = tries_log(fk)
        lg["tries"]["C-12"].append(dict(try_n=2, identity=I2, met=False))
        write_tries(fk, lg)
        try:
            retry(fk, src, "C-12", "after the serial part")
            okd = False
        except SystemExit as e:
            okd = "SERIAL_DONE" in str(e)
        ck("F2 (c): a retry is refused once SERIAL_DONE exists", okd)
    finally:
        IDENTITY, KK.IDENTITY = keep_id, keep_kk
    # F3: ENERGY ROSE on any run of a kick
    ctx = synthetic_ctx(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)),
                        endpoints=False)
    ctx["runs"]["B24"]["dir"]["energy_rose"] = True
    w = words(ctx)
    ck("F3: ENERGY ROSE on B24 under MOVES: the energy NOT DECIDED naming the run; the end keeps its word and carries "
       "the flag", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED" and "R1_B24" in w["kicks"]["dir"]["energy"][
           "note"] and w["kicks"]["dir"]["end"]["word"] == "MOVES TO THE GRID'S LIMIT" and "ENERGY ROSE" in
       w["kicks"]["dir"]["end"]["note"], w["kicks"]["dir"]["energy"]["note"])
    ctx = synthetic_ctx(outcome="min")
    ctx["r2"]["time"]["energy_rose"] = True
    w = words(ctx)
    ck("F3: ENERGY ROSE on R2: that kick's energy NOT DECIDED", w["kicks"]["time"]["energy"]["word"] == "NOT DECIDED"
       and "R2_A24" in w["kicks"]["time"]["energy"]["note"] and w["kicks"]["dir"]["energy"]["word"] == "FALLS")
    ctx = synthetic_ctx(outcome="min")
    ctx["rose"] = dict(dir=["R1_A24_dir-_n0"], time=[])
    w = words(ctx)
    ck("F3: ENERGY ROSE on a kick's n = 0 run: that kick's energy NOT DECIDED", w["kicks"]["dir"]["energy"]["word"] ==
       "NOT DECIDED" and "R1_A24_dir-_n0" in w["kicks"]["dir"]["energy"]["note"])
    # F4: four banded arrays through the sector's Newton steps and the re-read
    tracemalloc.start()
    P = BandedSectorToy()
    band = P.A.nbytes
    counts = []

    def big():
        return sum(1 for t_ in tracemalloc.take_snapshot().traces if t_.size >= 0.9 * band) - 1
    keep_f, keep_h = EN.band_factor, P.hess

    def bf(ab_, overwrite=False):
        c_ = keep_f(ab_, overwrite)
        counts.append(big())
        return c_

    def hs(x_):
        H_ = keep_h(x_)
        counts.append(big())
        return H_
    EN.band_factor, P.hess = bf, hs
    try:
        x0 = np.where(P.sector_mask, 1e-2 * np.random.default_rng(1).standard_normal(P.n), 0.0)
        res = DS.trust_region(P, x0, work / "bsec.npz", cap=60)
    finally:
        EN.band_factor = keep_f
    tracemalloc.stop()
    nw = (res.get("state") or {}).get("newton") or {}
    ck("F4: an n = 0-like run through the sector's Newton steps and the re-read: at most four banded arrays live",
       max(counts) <= 4 and res["word"] == "MINIMUM IN ITS SECTOR ONLY" and nw.get("sector") and
       "full_entries" in res, f"peak {max(counts)} at {len(counts)} moments; {res['word']} {res.get('grade')}; "
       f"Newton steps {nw.get('i')}; other count {res.get('other_count')}")
    # F8: a stop during the grading after the sector's Newton steps commits no decrement twice
    SectorToyRO.hess_calls, SectorToyRO.cut_at = 0, None
    x0 = np.concatenate([np.full(4, 0.3), np.zeros(3)])
    full = DS.trust_region(SectorToyRO(4, 3), x0, work / "sro_full.npz")
    n_h = SectorToyRO.hess_calls
    SectorToyRO.hess_calls, SectorToyRO.cut_at = 0, n_h
    try:
        DS.trust_region(SectorToyRO(4, 3), x0, work / "sro_cut.npz")
        cut = False
    except LT.Cut:
        cut = True
    SectorToyRO.hess_calls, SectorToyRO.cut_at = 0, None
    rs = DS.trust_region(SectorToyRO(4, 3), x0, work / "sro_cut.npz")
    d1, d2 = full["state"]["newton"]["decs"], rs["state"]["newton"]["decs"]
    ck("F8: a stop in the re-read after the sector's Newton steps, resumed: the same 31 decrements, x and word",
       cut and len(d1) == 31 and d1 == d2 and np.array_equal(full["x"], rs["x"]) and rs["word"] == full["word"],
       f"{full['word']} {len(d1)} and {len(d2)} decrements")
    # F9: the item locks
    ik = work / "K3"
    (ik / "items" / "R1_A24_dir+").mkdir(parents=True)
    lockf = ik / "items" / "R1_A24_dir+" / "worker.lock"
    code = (f"import fcntl, time; fh = open('{lockf}', 'a+'); fcntl.flock(fh.fileno(), fcntl.LOCK_EX | "
            f"fcntl.LOCK_NB); open('{ik / 'ready'}', 'w').write('1'); time.sleep(5)")
    holder = subprocess.Popen([sys.executable, "-I", "-c", code])
    try:
        t0 = time.time()
        while not (ik / "ready").exists() and time.time() - t0 < 10:
            time.sleep(0.05)
        busy = item_busy(ik, "R1_A24_dir+")
        second = item_lock(ik / "items" / "R1_A24_dir+")
    finally:
        holder.kill()
        holder.wait()
    after = item_busy(ik, "R1_A24_dir+")
    ck("F9: an item whose worker still runs is busy (the driver waits) and a second worker cannot take it; free once "
       "the worker has ended", busy and second is None and not after)
    # F10: a value that is not finite is a code fault, never a rejected step

    class NaNWells(WellsProblem):
        where = None

        def hess(self, y):
            H_ = super().hess(y)
            if self.where == "hess":
                H_[0, 0] = np.nan
            return H_

        def delta_grad(self, y):
            E_, g_ = super().delta_grad(y)
            if self.where == "grad" and np.max(np.abs(y)) > 0.4:
                g_ = g_ * np.nan
            return E_, g_

        def delta(self, y):
            return np.inf if self.where == "energy" and np.max(np.abs(y)) > 0.3 else super().delta(y)
    for where in ("hess", "grad", "energy"):
        P_ = NaNWells(6, 11)
        P_.where = where
        try:
            DS.trust_region(P_, np.full(6, 0.3), work / f"nan_{where}.npz")
            okn, msg = False, ""
        except FloatingPointError as e:
            okn, msg = "not finite" in str(e), str(e)
        ck(f"F10: a value that is not finite ({where}) raises (a code fault), never a rejected step", okn, msg)
    lin_ = DS.Lin(np.full((1, 3), 1.0), np.full((1, 3), 1.0), np.ones(3))
    try:
        DS._finite(lin_.model(np.array([np.nan, 0.0, 0.0]), np.ones(3)), "a predicted decrease")
        okp = False
    except FloatingPointError:
        okp = True
    ck("F10: a predicted decrease that is not finite raises", okp)


def selftest_readers(ck):
    f = c9_f(1234)
    ck("(F7) w_m, f_top, m_bar on planted spectra (seed 1234) within 1e-10", f["met"], f"{max(f['errors']):.1e}")
    ck("  its failing input (a periodic number read as half-integer) misses", f["failing_fails"],
       f"{f['failing_err']:.1e}")
    h = c9_h(1234)
    ck("O9 on planted radial fractions within 1e-10", h["met"], f"{h['error']:.1e}")
    ck("  its failing input (the band edges shifted by one node) misses", h["failing_fails"], f"{h['failing_err']:.1e}")
    g = c9_g(k=3.7, mb=0.7, E=2.0)
    for row in g["rows"]:
        ck(f"(F8) at planted sets of the test's own (falls x 3.7, mean numbers x 0.7, E_line 2): {row['case']}",
           row["ok"], f"read {row['got']}")
    r, X10, line, pg, F = toy_polar(N=24, nr=20)
    X = line + toy_kick(pg, line, amp=1e-3)
    rd = end_readouts(F, X, line, line, dict(vec="dir"), None, F.E_line, dict())
    ck("the readouts at an end on a toy (O8, O9, O10, M5.74's (E6), the flags)", rd["o8"]["f_top"] < 1e-20 and
       abs(sum(rd["o9"].values()) - 1.0) <= 1e-12, f"f_top {rd['o8']['f_top']:.1e} m_bar {rd['o8']['m_bar']:.4g} "
       f"flags {rd['flags']}")
    Y = X.copy()
    Y[:, :, 1] += 1e-4 * np.exp(-0.5 * (np.log(np.maximum(pg.r, 1e-300)) - np.log(0.2)) ** 2)[:, None] * \
        np.cos(11 * pg.phi)[None, :] * (pg.r > 0)[:, None] * (pg.r < pg.r[-1])[:, None]
    fl, _ = end_flags(pg, Y, line, {})
    ck("AT THE ANGULAR LIMIT at a planted top-number content", "AT THE ANGULAR LIMIT" in fl, str(fl))


def selftest_words(ck):
    W = 1.0

    def wd(**kw):
        return words(synthetic_ctx(E_line=W, **kw))
    w = wd(outcome="min", falls=dict(dir=(1e-3,) * 4, time=(1e-3,) * 4))
    ck("words: a minimum on the ladder, equal falls: FALLS resolved, SPLITS, EQUAL; agrees in full",
       w["kicks"]["dir"]["energy"]["word"] == "FALLS" and w["kicks"]["dir"]["energy"]["note"] == "resolved" and
       w["kicks"]["dir"]["end"]["word"] == "SPLITS THE SPECTATOR PAIR" and w["choices"]["word"] == "EQUAL" and
       w["against"]["registered_2026_12_14"] == "agrees in full", json.dumps(w["against"]))
    w = wd(outcome="min", falls=dict(dir=(2e-3,) * 4, time=(1e-3,) * 4))
    ck("words: DIFFERENT, the pair-to-director fall the larger; the opinion agrees", w["choices"]["word"] ==
       "DIFFERENT" and "director" in w["choices"]["note"] and w["against"]["opinion_2026_12_15"] == "agrees")
    w = wd(outcome="min", falls=dict(dir=(1e-3, 1.2e-3, 1.0e-3, 1.0e-3), time=(1e-3,) * 4))
    ck("words: a fall not converged: no minimum, energy NOT DECIDED, end NOT RESOLVED IN THE GRID",
       w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED" and w["kicks"]["dir"]["end"]["word"] ==
       "NOT RESOLVED IN THE GRID")
    w = wd(outcome="min", falls=dict(dir=(1e-3, 1.0e-3, 1.009e-3, 1.0e-3), time=(1e-3,) * 4))
    ck("words: FALLS resolved with a converged fall and a small spread",
       w["kicks"]["dir"]["energy"]["word"] == "FALLS" and w["kicks"]["dir"]["energy"]["note"] == "resolved")
    w = wd(outcome="min", falls=dict(dir=(1e-3, 1.0e-3, 1.0e-3, 1.2e-3), time=(1e-3,) * 4))
    ck("words: FALLS not resolved when e_Phi passes 0.1 Phi_A24 (B24 outside the convergence clause); the choices "
       "NOT DECIDED", w["kicks"]["dir"]["energy"]["word"] == "FALLS" and w["kicks"]["dir"]["energy"]["note"] ==
       "not resolved" and w["choices"]["word"] == "NOT DECIDED")
    w = wd(outcome="min", desc={"A24": dict(Sigma=1e-8), "A36": dict(Sigma=1e-8), "A48": dict(Sigma=1e-8),
                                "B24": dict(Sigma=1e-8)})
    ck("words: no split: ANOTHER ENDPOINT", w["kicks"]["dir"]["end"]["word"] == "ANOTHER ENDPOINT")
    w = wd(outcome="min", desc={r_: dict(A_ps=0.5) for r_ in RES_ORDER})
    ck("words: SPLITS with a tilted core", w["kicks"]["dir"]["end"]["note"].startswith("with a tilted core"))
    w = wd(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)), endpoints=False)
    ck("words: moves: FALLS ON EVERY RUNG, MOVES TO THE GRID'S LIMIT, choices NOT DECIDED (no endpoint)",
       w["kicks"]["dir"]["energy"]["word"] == "FALLS ON EVERY RUNG" and w["kicks"]["dir"]["end"]["word"] ==
       "MOVES TO THE GRID'S LIMIT" and w["choices"]["word"] == "NOT DECIDED" and
       w["choices"]["note"].startswith("no endpoint") and w["against"]["expectation_2026_12_16"]["dir"].startswith(
           "agrees"), w["against"]["registered_2026_12_14"])
    w = wd(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)), endpoints=False,
           controls_met={"C-12": False})
    ck("words: a guarding control not met: NOT DECIDED with it named", w["kicks"]["dir"]["energy"]["word"] ==
       "NOT DECIDED" and "C-12" in w["kicks"]["dir"]["energy"]["note"] and w["kicks"]["dir"]["end"]["word"] ==
       "NOT DECIDED")
    w = wd(outcome="min", pre="NOT MET")
    ck("words: the pre-test not MET: energy NOT DECIDED", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED")
    w = wd(outcome="min", r2_same=False, r2_apart=True)
    ck("words: R1 and R2 apart: the end NOT DECIDED, the route decides the endpoint",
       w["kicks"]["dir"]["end"]["note"] == "the route decides the endpoint")
    w = wd(outcome="min", seed2="depends")
    ck("words: an endpoint depending on the seed: the choices NOT DECIDED", w["choices"]["word"] == "NOT DECIDED" and
       "perturbation" in w["choices"]["note"])
    ctx = synthetic_ctx(outcome="min", E_line=W)
    ctx["runs"]["A36"]["dir"]["word"] = "SAMPLING NOT HELD"
    w = words(ctx)
    ck("words: SAMPLING NOT HELD on a needed run: NOT DECIDED", w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED"
       and w["kicks"]["dir"]["end"]["word"] == "NOT DECIDED")
    ctx = synthetic_ctx(outcome="min", E_line=W)
    ctx["runs"]["B24"]["time"]["energy_rose"] = True
    w = words(ctx)
    ck("words: ENERGY ROSE: the energy NOT DECIDED", w["kicks"]["time"]["energy"]["word"] == "NOT DECIDED")
    w = wd(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)),
           endpoints=(False, False, True, False))
    ck("words: one rung's endpoint among stops still MOVES when its clauses hold",
       w["kicks"]["dir"]["end"]["word"] == "MOVES TO THE GRID'S LIMIT")
    w = wd(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)), endpoints=False,
           f_top=(0.05, 0.5, 0.5, 0.5))
    ck("words: stops with no clause met: NOT CONVERGED with each run's reason", w["kicks"]["dir"]["end"]["word"] ==
       "NOT CONVERGED" and "CAP SPENT" in w["kicks"]["dir"]["end"]["note"])
    w = wd(outcome="min", falls=dict(dir=(1.0e-3,) * 4, time=(1.0e-3 + 5e-8,) * 4))
    ck("words: a difference between the two bars (5e-8 of E_line, spreads zero): choices NOT DECIDED",
       w["choices"]["word"] == "NOT DECIDED", w["choices"]["word"])
    w = wd(outcome="min", falls=dict(dir=(1.0e-3,) * 4, time=(1.0e-3 + 5e-9,) * 4))
    ck("words: a difference below 1e-8 of E_line with spreads zero: EQUAL", w["choices"]["word"] == "EQUAL")
    # the end's rule 3 before rule 6
    for ap in (True, False):
        w = wd(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)), endpoints=False,
               r2_same=False, r2_apart=ap)
        want = ("NOT DECIDED", "the route decides the endpoint") if ap else ("MOVES TO THE GRID'S LIMIT", None)
        ck(f"words: under MOVES with R1 and R2 {'apart' if ap else 'not apart'}: the end reads {want[0]}",
           w["kicks"]["dir"]["end"]["word"] == want[0] and (want[1] is None or w["kicks"]["dir"]["end"]["note"].startswith(
               want[1])) and w["kicks"]["dir"]["energy"]["word"] == "FALLS ON EVERY RUNG", w["kicks"]["dir"]["end"]["note"])
    # the bars with abs(E_line): a negative E_line reads as its absolute value
    wn = words(synthetic_ctx(outcome="min", falls=dict(dir=(1.0e-3,) * 4, time=(1.0e-3 + 5e-9,) * 4), E_line=-1.0))
    ck("words: E_line negative: the bars read abs(E_line) (the same words as at +1)", wn["choices"]["word"] == "EQUAL"
       and wn["kicks"]["dir"]["energy"]["word"] == "FALLS")
    # 3: a flag at the grid's limits on the rungs excludes the minimum
    for fl_ in ("AT THE INNER CUT", "AT THE ANGULAR LIMIT"):
        w = wd(outcome="min", desc={r_: dict(flags=[fl_]) for r_ in RES_ORDER})
        ck(f"3: {fl_} on every rung: the energy NOT DECIDED (rule 5), the end NOT RESOLVED IN THE GRID (rule 7)",
           w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED" and w["kicks"]["dir"]["end"]["word"] ==
           "NOT RESOLVED IN THE GRID" and w["kicks"]["dir"]["outcome"] == "NOT DECIDED", w["kicks"]["dir"]["end"]["note"])
    # 8: C-7 not met withholds every word resting on an endpoint; the words on the descents stand
    w = wd(outcome="min", controls_met={"C-7": False})
    ck("8: C-7 not met under a minimum on the ladder: the energy, the end and the choices NOT DECIDED",
       w["kicks"]["dir"]["energy"]["word"] == "NOT DECIDED" and "C-7" in w["kicks"]["dir"]["energy"]["note"] and
       w["kicks"]["dir"]["end"]["word"] == "NOT DECIDED" and w["choices"]["word"] == "NOT DECIDED")
    w = wd(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)), endpoints=False,
           controls_met={"C-7": False})
    ck("8: C-7 not met under MOVES: FALLS ON EVERY RUNG and MOVES TO THE GRID'S LIMIT stand",
       w["kicks"]["dir"]["energy"]["word"] == "FALLS ON EVERY RUNG" and w["kicks"]["dir"]["end"]["word"] ==
       "MOVES TO THE GRID'S LIMIT")
    # 18: a sampling miss on B24 or on R2 does not withhold the words of the descents
    ctx = synthetic_ctx(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)),
                        endpoints=False)
    ctx["runs"]["B24"]["dir"]["word"] = "SAMPLING NOT HELD"
    ctx["r2"]["dir"]["word"] = "RADIAL SAMPLING NOT HELD"
    w = words(ctx)
    ck("18: under MOVES a sampling miss on B24 and on R2 withholds nothing", w["kicks"]["dir"]["energy"]["word"] ==
       "FALLS ON EVERY RUNG" and w["kicks"]["dir"]["end"]["word"] == "MOVES TO THE GRID'S LIMIT")
    ctx = synthetic_ctx(outcome="min")
    ctx["runs"]["B24"]["dir"]["word"] = "SAMPLING NOT HELD"
    w = words(ctx)
    ck("18: under the minimum's clauses a sampling miss on B24 withholds the words", w["kicks"]["dir"]["energy"][
        "word"] == "NOT DECIDED" and w["kicks"]["dir"]["end"]["word"] == "NOT DECIDED")
    # 19: the second seed and the flags in the sentences
    w = wd(outcome="min", seed2="no endpoint")
    ck("19: a second-seed run with no endpoint: the choices NOT DECIDED with its reason", w["choices"]["word"] ==
       "NOT DECIDED" and "second seed" in w["choices"]["note"], w["choices"]["note"])
    w = wd(outcome="min", seed2="depends", desc={"A36": dict(flags=["REACHES THE WALL"]),
                                                 "A24": dict(flags=["REACHES THE WALL"]),
                                                 "A48": dict(flags=["REACHES THE WALL"]),
                                                 "B24": dict(flags=["REACHES THE WALL"])})
    ck("19: the second seed's qualifier and REACHES THE WALL carried into the sentences of the words given",
       "one of a family" in w["kicks"]["dir"]["energy"]["note"] and "REACHES THE WALL" in w["kicks"]["dir"]["end"][
           "note"] and w["kicks"]["dir"]["energy"]["word"] == "FALLS", w["kicks"]["dir"]["end"]["note"])
    # 21: missing or zero readings name the clause, no crash
    w = wd(outcome="moves", falls=dict(dir=(1.0, 1.2, 1.3, 1.0), time=(1.0, 1.2, 1.3, 1.0)), endpoints=False,
           m_bar=(0.0, 15.0, 20.0, 10.0))
    ck("21: a mean number of zero: no crash, the clause not met and named", w["kicks"]["dir"]["outcome"] ==
       "NOT DECIDED" and "zero" in json.dumps(w["kicks"]["dir"]["outcome_why"]))
    w = wd(outcome="min", desc={"A36": dict(Sigma=None, split=None)})
    ck("21: a Sigma and a split that are missing: no crash, the description not agreeing",
       w["kicks"]["dir"]["outcome"] == "NOT DECIDED" and "missing" in json.dumps(w["kicks"]["dir"]["outcome_why"]))


def selftest_launcher(ck, work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    jobs = [("a", 10.0, 3.0), ("b", 8.0, 3.0), ("c", 5.0, 3.0), ("d", 1.0, 1.0)]
    t = RUN74.simulate_pool(jobs, slots=12, mem=6.0)
    ck("the memory rule in the simulated pool: c waits for b's memory, d (in order) for a's", abs(t - 13.0) < 1e-12,
       f"{t}")
    t2 = RUN74.simulate_pool(jobs, slots=12, mem=100.0)
    ck("  with room for all, the longest sets the end", abs(t2 - 10.0) < 1e-12, f"{t2}")
    # the real pool on dummy jobs (sleeping processes), under the memory rule
    starts = {}

    def launch(jid):
        f = work / f"{jid}.json"
        code = (f"import json, time, sys; t0 = time.time(); time.sleep(0.6); "
                f"json.dump(dict(item='{jid}', t0=t0, t1=time.time(), word='done', final=True), open('{f}', 'w'))")
        starts[jid] = time.time()
        return [sys.executable, "-I", "-c", code], dict(os.environ), str(work / f"{jid}.log")

    def result_of(jid):
        f = work / f"{jid}.json"
        return json.loads(f.read_text()) if f.exists() else None
    faults, ns = RUN74.run_pool([("p", 3.0), ("q", 3.0), ("r", 3.0)], launch, result_of, work, slots=12, mem=6.0,
                                poll=0.1, log=lambda s: None)
    rr = {j: result_of(j) for j in ("p", "q", "r")}
    ck("the pool on dummy jobs: r starts only after p or q ends (memory 6 for three of 3)",
       not faults and rr["r"]["t0"] >= min(rr["p"]["t1"], rr["q"]["t1"]) - 0.05,
       f"r started {rr['r']['t0'] - min(rr['p']['t1'], rr['q']['t1']):.2f} s after the first end")
    # a code fault in the pool stops the launching
    def launch_f(jid):
        code = "raise SystemExit(3)" if jid == "x" else "import time; time.sleep(0.3)"
        return [sys.executable, "-I", "-c", code], dict(os.environ), str(work / f"{jid}.log")
    faults, ns = RUN74.run_pool([("x", 1.0), ("y", 9.0)], launch_f, lambda j: None, work, slots=12, mem=5.0,
                                poll=0.1, log=lambda s: None)
    ck("a code fault in the pool stops the launching (the next job not started)", faults and ns == ["y"])
    # the projection and the cut order on planted unit costs
    u = dict(energy_grad=1.0, energy=0.7, f4=1.5, f5=1.4, hessian=20.0, factorization=0.5, copy=0.04, solve=0.05,
             matvec=0.02, count=5.0, energy_12N=3.0, lab96=4.0)
    tm = {r_: dict(u) for r_ in RES_ORDER}
    tm["A48"] = {k: 3 * v for k, v in u.items()}
    c = cut_order(tm)
    ck("the cut order on planted costs: nothing cut where the projection is below 30 hours", not c["steps"],
       f"{c['before']['projection_h']:.1f} h")
    tm2 = {r_: {k: 6 * v for k, v in u.items()} for r_ in RES_ORDER}
    c2 = cut_order(tm2)
    ck("the cut order on planted costs: the total over 12 slots passes 30 hours, the slowest does not: (1) to (4) in "
       "order while it passes", c2["steps"] == ["(1) second_seed", "(2) second_sign", "(3) time_n0", "(4) route_two"][
           :len(c2["steps"])] and len(c2["steps"]) >= 1 and c2["r1_cap"] == 300,
       "; ".join(c2["steps"]) + f"; before {c2['before']['total_h']:.1f} h, after {c2['after']['total_h']:.1f} h")
    tm3 = {r_: dict(u, hessian=400.0) for r_ in RES_ORDER}
    c3 = cut_order(tm3)
    ck("the cut order on planted costs: the slowest run passes 30 hours: (A) first, every rung's cap together",
       c3["steps"][:1] == ["(A) R1's cap to 200 steps on every rung"] and c3["r1_cap"] in (200, 150),
       "; ".join(c3["steps"]) + f"; slowest before {c3['before']['slowest_h']:.1f} h, after "
       f"{c3['after']['slowest_h']:.1f} h, go {c3['go']}")
    tm4 = {r_: dict(u, hessian=4000.0) for r_ in RES_ORDER}
    c4 = cut_order(tm4)
    ck("the cut order on planted costs: past 48 hours with the list spent the go does not start", not c4["go"],
       f"{c4['after']['projection_h']:.0f} h")
    # the freeze and the refusals: a changed script, a stored profile whose hash differs
    fk = work / "K"
    src = work / "src"
    src.mkdir(parents=True)
    for nm in OWN + IMPORTED:
        shutil.copy2(HERE / nm, src / nm)
    ident = freeze(fk, src, 1.0)
    why0 = refusals(fk, src)
    ck("the freeze: an identity, no refusal on the copies", len(ident) == 64 and not why0, str(why0))
    with open(src / "m5_75_energy.py", "a") as fh:
        fh.write("\n# changed\n")
    why1 = refusals(fk, src)
    ck("the refusal of a script changed after the freeze", any("m5_75_energy.py changed" in w_ for w_ in why1),
       str(why1))
    keep = KK.load_line
    try:
        KK.load_line = lambda grid: dict(ok=False)
        why2 = refusals(fk, src)
    finally:
        KK.load_line = keep
    ck("the refusal of a stored profile whose hash differs from its end file",
       any("stored profile" in w_ for w_ in why2), str(why2))
    fake = work / "fakebg"
    fake.mkdir()
    np.savez(fake / "profile_continued.npz", r=np.zeros(3), X=np.zeros((3, 10)))
    (fake / "end.json").write_text(json.dumps(dict(continuation=dict(profile_sha256="0" * 64))))
    keep_bg = KK.bg_dir
    try:
        KK.bg_dir = lambda grid: fake
        ck("  M5.74's load_line reads a profile whose hash differs as not ok", not KK.load_line("A")["ok"])
    finally:
        KK.bg_dir = keep_bg


def selftest_gate(ck):
    """the launcher's gate (not_run_reason, pool_jobs) on synthetic carry records"""
    def car(missed_vec=None, drop_vec=None, drop_list=False):
        vv = {v: dict(carried=True, missed=[]) for v in ("dir", "time")}
        if missed_vec:
            vv[missed_vec]["missed"] = ["L4"]
            vv[missed_vec]["carried"] = False
        if drop_vec:
            del vv[drop_vec]
        if drop_list:
            del vv["dir"]["missed"]
        return dict(word=None, missed=[], vectors=vv)
    full = {res: car() for res in RES_ORDER}
    reasons = {sp["id"]: not_run_reason(dict(sp, vec=sp["vec"] if sp["route"] != "C7" else None), full)
               for sp in run_specs()}
    ck("gate: fully carried records (every list of misses empty) give no reason for any run",
       all(v is None for v in reasons.values()), str({k: v for k, v in reasons.items() if v}))
    ck("gate: C-6's failing input on a fully carried A24 has no reason", not_run_reason(dict(res="A24", vec="dir"),
                                                                                       full) is None)
    one = dict(full, A36=car(missed_vec="time"))
    ck("gate: a vector with a miss gives its miss", not_run_reason(dict(res="A36", vec="time"), one) == "L4" and
       not_run_reason(dict(res="A36", vec="dir"), one) is None)
    gone = dict(full, A48=car(drop_vec="dir"))
    ck("gate: a vector record that is absent gives the fallback", not_run_reason(dict(res="A48", vec="dir"), gone) ==
       "the vector not recomputed")
    nol = dict(full, B24=car(drop_list=True))
    ck("gate: a vector record with no list of misses gives the fallback",
       not_run_reason(dict(res="B24", vec="dir"), nol) == "the vector not recomputed")
    jobs, not_run = pool_jobs(dict(cut_kinds=[]), full, [])
    ids = [j[0] for j in jobs]
    ck("gate: pool_jobs on fully carried records with an empty cut schedules section 9's 18 runs (C-7's two among "
       "them), none NOT RUN", len(ids) == 18 and not not_run and len(set(ids)) == 18, ", ".join(ids))
    w = words(synthetic_ctx(outcome="min", desc={r_: dict(A_ps=None) for r_ in RES_ORDER}))
    ck("gate sweep: a missing A_ps is not read as decayed", not (w["kicks"]["dir"]["end"]["note"] or "").startswith(
        "the pair-to-spectator amplitude decayed"), w["kicks"]["dir"]["end"]["word"])


def selftest_controls(ck, work):
    """the controls' code at other inputs than their own (section 8: no control runs on its own input before the
    freeze)"""
    c1 = control_C1(grids=(("A", 12), ("B", 12)))
    ck("C-1's code at 12 carrying angles on A and B (not its own 24, 36, 48)", c1["met"] and c1["failing_input_fails"],
       json.dumps([(r_["grid"], f"{r_['rel']:.1e}", f"{r_['fail_rel']:.1e}") for r_ in c1["rows"]]))
    c2 = control_C2(seed=999, nphi=12)
    ck("C-2's code at seed 999 and 12 angles", c2["met"] and c2["failing_input_fails"],
       f"{c2['err']:.1e} failing {c2['failing_err']:.1e}")
    c4 = control_C4(seed=998, grids=("A",), nphi=12, nphi_a=6)
    ck("C-4's code at seed 998, 12 angles on A, the toy at 6", c4["met"] and c4["failing_input_fails"],
       f"a {max(c4['a']):.1e} b {max(r_['rel'] for r_ in c4['b']):.1e} failing {max(c4['failing']):.1e}")
    c13 = control_C13(params=dict(a=dict(q=0.125), b=dict(q=0.125, c=1.0 / 32.0), c=dict(p=0.5)), work=work / "c13")
    ck("C-13's code at Q6's parameters (quartic weight halved in (a), (b); u^2 weight halved in (c))",
       c13["met"] and c13["failing_input_fails"], json.dumps({k: v["outcome"] for k, v in c13["cases"].items()}))
    for k, v in c13["cases"].items():
        ck(f"  C-13 at Q6's parameters, case {k}: {v['want']}", v["met"],
           json.dumps({r_: (x_["word"], x_["grade"], round(x_["Phi"], 6), round(x_["f_top"], 4), round(x_["m_bar"], 3))
                       for r_, x_ in v["rungs"].items()}) + f" r2 {v['r2']}")


PARTS = ("energy", "routes", "resume", "readers", "words", "launcher", "controls", "fixes_routes", "fixes_launcher",
         "fixes_2b", "gate")


LOGDIR = KDIR if KDIR.name == "dev" else KDIR / "dev"


def selftest(part="all"):
    work = KDIR / "cache" / "tmp" / f"selftest_{os.getpid()}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    ck = Check(log=LOGDIR / "selftest_log.txt")
    with open(LOGDIR / "selftest_log.txt", "a") as fh:
        fh.write(f"\n=== selftest {part} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    parts = PARTS if part == "all" else (part,)
    try:
        for p in parts:
            print(f"[{p}]", flush=True)
            t0 = time.time()
            {"energy": lambda: selftest_energy(ck), "routes": lambda: selftest_routes(ck, work / "routes"),
             "resume": lambda: selftest_resume(ck, work / "resume"), "readers": lambda: selftest_readers(ck),
             "words": lambda: selftest_words(ck), "launcher": lambda: selftest_launcher(ck, work / "launcher"),
             "controls": lambda: selftest_controls(ck, work / "controls"),
             "fixes_routes": lambda: selftest_fixes_routes(ck, work / "fixes_routes"),
             "fixes_launcher": lambda: selftest_fixes_launcher(ck, work / "fixes_launcher"),
             "fixes_2b": lambda: selftest_fixes_2b(ck, work / "fixes_2b"),
             "gate": lambda: selftest_gate(ck)}[p]()
            print(f"[{p}] {time.time() - t0:.1f} s", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    n_ok = sum(1 for r_ in ck.rows if r_[1])
    print(f"selftest {part}: {n_ok}/{len(ck.rows)} ok", flush=True)
    with open(LOGDIR / "selftest_log.txt", "a") as fh:
        fh.write(f"selftest {part}: {n_ok}/{len(ck.rows)} ok\n")
    return 0 if ck.all_ok() else 1


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", nargs="?", const="all")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--res", default=",".join(RES_ORDER))
    ap.add_argument("--driver", action="store_true")
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--item")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--carry")
    ap.add_argument("--accept-misses", action="store_true")
    ap.add_argument("--run")
    a = ap.parse_args()
    for p_ in ("items", "cache/tmp"):
        (KDIR / p_).mkdir(parents=True, exist_ok=True)
    if a.selftest:
        raise SystemExit(selftest(a.selftest))
    if a.timing:
        tm = timing_unit(tuple(a.res.split(",")), log=lambda s: print(s, flush=True))
        write_json(a.out, tm, stamp=False)
        return
    kdir = Path(a.run) if a.run else KDIR
    toy = toy_hook(kdir)
    if (a.serial or a.item or a.final or a.carry) and not toy:
        # every worker checks the frozen set it imports before it reads or writes a record
        why = verify_frozen(HERE)
        if HERE.parent.resolve() != kdir.resolve():
            why.append("a worker runs from the run folder's own frozen copy")
        if why:
            raise SystemExit("refused: " + "; ".join(why))
    if a.driver:
        raise SystemExit(driver(kdir, accept_misses=a.accept_misses))
    if a.serial:
        serial(kdir)
        return
    if a.item:
        run_item(a.item, kdir / "items" / a.item, kdir)
        return
    if a.final:
        final_process(kdir)
        return
    if a.carry:
        write_json(kdir / "items" / f"carry_{a.carry}.json", carry(a.carry, kdir / "carry"))
        return
    ap.print_help()


if __name__ == "__main__":
    main()
