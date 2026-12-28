#!/usr/bin/env python3
"""m5_81_run.py: the driver of M5.81 (plan: ../tasks/m5_81_task_details.md).

Runs programs of the author's kit as they are, from a copy unpacked from the pinned
archive, inside a macOS sandbox profile that refuses the network and every write
outside the work folder. It edits no file of the kit.

  m5_81_run.py --zip <kit.zip> --sha256 <hex> --work <folder> --cc <compiler> --part R|G|P|FD|X
               [--procs 12] [--hours 48] [--d-runs 3] [--sizes 24,32] [--scale full|tiny] [--list] [--guard-dir <folder>]

Parts, in the order of the plan: R the seven quick scripts, one after the other; G six
short runs of dual4d.c on 8^4 for the second gate of part D; P the pilot of part D
(16^4); FD the scan of flux4d.c and dual4d.c on 24^4 in one pool, the largest job first;
X the extra reading of amendment 1 (section 10 of the plan), flux4d.c on 16^4 at the couplings,
starts and lengths of part F, called after FD has ended, in the wall time that is left.
Each job writes <work>/out/<name>.txt when it ends (the kit's programs print only at
their end), so a job that is stopped leaves nothing and is listed. A job whose output
exists is not run again.

For FD the driver reads the gates and the cut itself, with m5_81_read.py: part F is
queued only if the gate of histories/quick405.py is open; part D only if the gate of
histories/quick408.py and the build gate are open, and without the cores the pilot cuts.
--hours is the wall time left of the go when the driver is called. --d-runs and --sizes are the
cut order of the plan (section 8): fewer runs of each core, then part F on the larger size alone.
Part X is queued only if the gate of histories/quick405.py is open and the reader's gate of part X is
open: the last call of FD that ran at full scale took no cut, ran a job and has ended, not at the cap or
on a power warning. A call of X with that gate closed stops before it writes anything. For that gate every
call writes its part, scale and options in its call record, and an end record when it returns.
A trial at a reduced scale (--scale tiny) writes to its own folder, out_tiny, and reads no gate.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5_81_read as rd                                   # the scan, the cores and the gates are the reader's

F_RUN = (2000, 5)                                          # measurements, sweeps between; the thermalizations are rd.F_THERM
D_K = rd.D_K
D_RUN = (2000, 2)                                          # measurements, sweeps between; the thermalizations are rd.D_THERM
D_WEIGHT = 5e-5                                            # one update of dual4d.c's stored potential against one site-sweep of flux4d.c: orders the pool only
P_RUN = (500, 1500, 2)
G_RUN = (500, 3000, 2)
G_SEEDS = (11, 12, 13, 14, 15, 16)
QUICK = (("quick396", ".", ["quick396.py", "quick396.json"]),     # its own option: the rows of its checks as a file
         ("quick405", "histories", ["quick405.py"]), ("quick406", "histories", ["quick406.py"]),
         ("quick407", "histories", ["quick407.py"]), ("quick408", "histories", ["quick408.py"]), ("quick411", "histories", ["quick411.py"]),
         ("quick398", "connection", ["quick398.py"]))
SUMMARY = {"quick411": "halfturn411.json"}                 # the summary a script writes beside itself, where its name differs
CFLAGS = ("-O3", "-march=native", "-ffast-math")           # the kit's own flags for these two programs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unpack(zip_path, want, dest):
    """At every call: the archive has the pinned hash, and the copy in the work folder is that archive, file by file."""
    got = sha256(zip_path)
    if got != want:
        sys.exit("STOP: the archive is not the pinned one (%s)" % got)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        for n in names:
            if n.startswith(("/", "\\")) or ".." in n.split("/"):
                sys.exit("STOP: unsafe name in the archive: %r" % n)
        if not os.path.isdir(dest):
            os.makedirs(dest)
            z.extractall(dest)
        for n in names:
            f = os.path.join(dest, n)
            if not os.path.isfile(f) or open(f, "rb").read() != z.read(n):
                sys.exit("STOP: the unpacked copy differs from the archive at %r" % n)
        have = {os.path.relpath(os.path.join(d, f), dest) for d, _, fs in os.walk(dest) for f in fs}
        if have != set(names):
            sys.exit("STOP: the unpacked copy holds files the archive does not: %s" % sorted(have - set(names))[:3])
    tops = [d for d in os.listdir(dest) if os.path.isdir(os.path.join(dest, d))]
    if len(tops) != 1:
        sys.exit("STOP: the archive does not hold one folder")
    return os.path.join(dest, tops[0])


def profile(work):
    p = os.path.join(work, "sandbox.profile")
    with open(p, "w") as f:
        f.write('(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n'
                '(allow file-write* (subpath "%s"))\n(allow file-write* (regex #"^/dev/"))\n' % os.path.realpath(work))
    return p


END = []                                                   # amendment 1: the manifest and the id of this call, for its end record


def records(manifest):
    """The records of the manifest; a line cut short is no record."""
    out = []
    if os.path.exists(manifest):
        for line in open(manifest):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def jobs_F(binp, scale, sizes, tag="F"):
    out = []
    for L in (sorted(sizes, reverse=True) if scale == "full" else (6,)):
        for i, K in enumerate(rd.K_SCAN):
            for start in (0, 1):
                for j, nt in enumerate(rd.F_THERM):
                    nm, sk = F_RUN
                    run_nt, run_nm = (nt, nm) if scale == "full" else (nt // 100, nm // 20)
                    seed = 100000 * L + 100 * i + 10 * start + j
                    name = "%s_L%d_K%.5f_s%d_t%d" % (tag, L, K, start, nt)
                    cmd = [binp["flux4d"], str(L), str(L), "%.5f" % K, "0", str(run_nt), str(run_nm), str(sk), str(seed), str(start), "0", "-"]
                    out.append((name, cmd, float(L) ** 4 * (run_nt + run_nm * sk)))
    return out


def jobs_dual(binp, scale, kind, cut=(), d_runs=3):
    """kind: D (24^4, the cores of the plan, one run at each thermalization), P (the pilot, 16^4),
    G (the build gate, 8^4 at the core 1.93, six seeds)."""
    out = []
    L = {"D": 24, "P": 16, "G": 8}[kind] if scale == "full" or kind == "G" else 6
    if kind == "D":
        runs = [(nt, D_RUN[0], D_RUN[1], 1 + i, "t%d" % nt) for i, nt in enumerate(rd.D_THERM[:d_runs])]
    elif kind == "P":
        runs = [(P_RUN[0], P_RUN[1], P_RUN[2], 9, "t%d" % P_RUN[0])]
    else:
        runs = [(G_RUN[0], G_RUN[1], G_RUN[2], seed, "seed%d" % seed) for seed in G_SEEDS]
    for ci, mu in enumerate((1.93,) if kind == "G" else rd.D_CORES):
        if kind == "D" and any(abs(mu - c) < 1e-9 for c in cut):
            continue
        for nt, nm, sk, base, tag in runs:
            seed = base if kind == "G" else 100 * (ci + 1) + base       # every run of parts D and P has a seed of its own
            run_nt, run_nm = (nt, nm) if scale == "full" else (nt // 10, nm // 10)
            name = "%s_L%d_mu%.3f_%s" % (kind, L, mu, tag)
            cmd = [binp["dual4d"], str(L), "%.7f" % D_K, "%.3f" % mu, str(run_nt), str(run_nm), str(sk), str(seed)]
            out.append((name, cmd, D_WEIGHT * float(L) ** 8 * (run_nt + run_nm * sk)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--cc", required=True)
    ap.add_argument("--part", required=True, choices=("R", "G", "P", "FD", "X"))
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--d-runs", type=int, default=3, choices=(2, 3))      # the cut order of the plan: the third run of each core,
    ap.add_argument("--sizes", default="24,32", choices=("24,32", "32"))  # then part F on 24^4 as a whole
    ap.add_argument("--scale", default="full", choices=("full", "tiny"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--guard-dir", default=None)
    a = ap.parse_args()
    if a.procs > 12 or a.hours > 48:
        sys.exit("STOP: at most 12 processes and 48 hours")
    if a.scale != "full" and a.part in ("R", "G"):
        sys.exit("STOP: part R and the gate runs have one scale; a trial at a reduced scale is of P, FD and X")
    if a.part == "X" and (a.sizes != "24,32" or a.d_runs != 3):
        sys.exit("STOP: the options of the cut order belong to part FD; part X takes none")
    if a.sizes != "24,32" and a.d_runs != 2:
        sys.exit("STOP: the cut order of the plan: the third run of each core is cut before part F on 24^4")
    work = os.path.abspath(a.work)
    out = os.path.join(work, "out" if a.scale == "full" else "out_tiny")
    sizes = [int(x) for x in a.sizes.split(",")]
    if not set(sizes) <= set(rd.F_SIZES):
        sys.exit("STOP: sizes outside the plan")
    if a.part == "X" and a.scale == "full":               # amendment 1: the gate of part X is read before this call writes anything
        gx = rd.extra_gate(records(os.path.join(work, "manifest.jsonl")))
        if gx["word"] != "OPEN":
            sys.exit("STOP: the gate of part X is CLOSED: %s" % gx["why"])
    for d in (out, os.path.join(work, "tmp"), os.path.join(work, "bin"), os.path.join(work, "shim")):
        os.makedirs(d, exist_ok=True)
    kit = unpack(a.zip, a.sha256, os.path.join(work, "kit"))
    prof = profile(work)
    shim = os.path.join(work, "shim", "gcc")
    if os.path.lexists(shim):
        os.remove(shim)
    os.symlink(os.path.realpath(a.cc), shim)
    env = dict(os.environ, PATH=os.path.join(work, "shim") + os.pathsep + os.environ["PATH"], TMPDIR=os.path.join(work, "tmp"),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    sb = ["/usr/bin/sandbox-exec", "-f", prof]
    man = open(os.path.join(work, "manifest.jsonl"), "a")

    def log(**kw):
        man.write(json.dumps(kw, sort_keys=True) + "\n")
        man.flush()

    here = os.path.dirname(os.path.abspath(__file__))
    call_id = "%d-%d" % (os.getpid(), int(time.time() * 1000))                 # amendment 1: what the gate of part X reads of a call
    log(part="call", argv=sys.argv[1:], run_sha256=sha256(os.path.join(here, "m5_81_run.py")), read_sha256=sha256(os.path.join(here, "m5_81_read.py")),
        compiler=os.path.realpath(a.cc), id=call_id, which=a.part, scale=a.scale, listing=a.list, d_runs=a.d_runs, sizes=a.sizes)
    END.append((man, call_id))

    guard = None
    if a.guard_dir:
        sys.path.insert(0, a.guard_dir)
        import ups_guard as guard
        guard.register()

    if a.part == "R":
        renv = dict(env, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
        rkit = os.path.join(work, "R_kit")
        for name, sub, script in QUICK:
            dst = os.path.join(out, "R_%s.txt" % name)
            if os.path.exists(dst):
                continue
            if a.list:
                print(name, sub, " ".join(script))
                continue
            if os.path.isdir(rkit):
                shutil.rmtree(rkit)
            shutil.copytree(kit, rkit)                    # each script starts from the kit as shipped
            summary = os.path.join(rkit, sub, SUMMARY.get(name, name + ".json"))
            if os.path.exists(summary):                   # a summary the kit ships under the same name is taken out of
                os.remove(summary)                        # the copy, so one found after the run was written by the run
            t0 = time.time()
            with open(dst + ".part", "w") as f:
                rc = subprocess.run(sb + [sys.executable, "-B", *script], cwd=os.path.join(rkit, sub), env=renv, stdout=f, stderr=subprocess.STDOUT).returncode
            if os.path.exists(summary):
                shutil.copy(summary, os.path.join(out, "R_%s.json" % name))
            open(os.path.join(out, "R_%s.rc" % name), "w").write("%d\n" % rc)
            os.rename(dst + ".part", dst)
            log(part="R", name=name, rc=rc, seconds=round(time.time() - t0, 1), summary=os.path.exists(summary))
            print("R %s: exit %d" % (name, rc), flush=True)
        return 0

    binp = {}
    for prog in ("flux4d", "dual4d"):
        binp[prog] = os.path.join(work, "bin", prog)
        src = os.path.join(kit, "histories", prog + ".c")
        subprocess.check_call([os.path.realpath(a.cc), *CFLAGS, "-o", binp[prog], src, "-lm"])   # compiled anew at every call
        log(part="build", name=prog, source_sha256=sha256(src), binary_sha256=sha256(binp[prog]))

    jobs = []
    if a.part == "G":
        jobs += jobs_dual(binp, a.scale, "G")
    elif a.part == "P":
        jobs += jobs_dual(binp, a.scale, "P")
    elif a.part == "X":                                    # amendment 1: after the pool of parts F and D, under the same gate as part F
        p405 = os.path.join(out, "R_quick405.json")
        gf = rd.gate(json.load(open(p405)) if os.path.exists(p405) else [])
        log(part="gates", gate_F=gf["word"], gate_X="OPEN" if a.scale == "full" else "not read")
        print("gate of part F: %s; gate of part X: %s" % (gf["word"], "OPEN" if a.scale == "full" else "not read at a reduced scale"), flush=True)
        if a.scale != "full" or gf["word"] == "OPEN":      # at full scale the gate of part X was read at the start of this call
            jobs += jobs_F(binp, a.scale, (rd.X_SIZE,), tag="X")
        log(part="queue", sizes=[rd.X_SIZE])
    else:
        def rows(name):
            p = os.path.join(out, "R_%s.json" % name)
            return json.load(open(p)) if os.path.exists(p) else []
        gf = rd.gate(rows("quick405"))
        gd = rd.gate(rows("quick408"))
        gb = rd.read_build(out, os.path.join(kit, "histories", "runs407"))
        pil = rd.read_pilot(out)
        log(part="gates", gate_F=gf["word"], gate_D=gd["word"], build_gate=gb["word"], cut_cores=pil["cut_cores"])
        print("gate of part F: %s; gates of part D: %s and %s (build); cores cut by the pilot: %s"
              % (gf["word"], gd["word"], gb["word"], pil["cut_cores"]), flush=True)
        if a.scale != "full":                              # the trial at a reduced scale has no reruns behind it
            gf = gd = gb = dict(word="OPEN")
            pil = dict(cut_cores=[])
        if gf["word"] == "OPEN":
            jobs += jobs_F(binp, a.scale, sizes)
        if gd["word"] == "OPEN" and gb["word"] == "OPEN":
            jobs += jobs_dual(binp, a.scale, "D", cut=pil["cut_cores"], d_runs=a.d_runs)
        log(part="queue", sizes=sizes, d_runs=a.d_runs)
    jobs = [j for j in jobs if not os.path.exists(os.path.join(out, j[0] + ".txt"))]
    jobs.sort(key=lambda j: -j[2])                          # the largest first
    if a.list:
        for name, cmd, cost in jobs:
            print("%-34s %.3g  %s" % (name, cost, " ".join(cmd[1:])))
        print(len(jobs), "jobs")
        return 0
    stop_at = time.time() + a.hours * 3600
    running, wrap, failed = [], False, 0
    while jobs or running:
        if guard and not wrap and guard.wrap_up():
            wrap = True
            print("power warning: no new job is started", flush=True)
        while jobs and len(running) < a.procs and not wrap and time.time() < stop_at:
            name, cmd, cost = jobs.pop(0)
            f = open(os.path.join(out, name + ".txt.part"), "w")
            p = subprocess.Popen(sb + cmd, cwd=os.path.join(work, "tmp"), env=env, stdout=f, stderr=subprocess.STDOUT)
            running.append((name, p, f, time.time()))
        if time.time() >= stop_at:
            for name, p, f, t0 in running:
                if p.poll() == 0:                          # a job that ended since the last look keeps its output
                    f.close()
                    part = os.path.join(out, name + ".txt.part")
                    if os.path.getsize(part) > 0:
                        os.rename(part, os.path.join(out, name + ".txt"))
                        log(part=a.part, name=name, rc=0, seconds=round(time.time() - t0, 1))
                        continue
                p.kill()
                log(part=a.part, name=name, rc="NOT FINISHED: stopped at the wall cap", seconds=round(time.time() - t0, 1))
                print("%s: NOT FINISHED (wall cap)" % name, flush=True)
            for name, _, _ in jobs:
                log(part=a.part, name=name, rc="NOT STARTED")
                print("%s: NOT STARTED" % name, flush=True)
            return 3
        time.sleep(5)
        for r in list(running):
            name, p, f, t0 = r
            rc = p.poll()
            if rc is None:
                continue
            f.close()
            part = os.path.join(out, name + ".txt.part")
            if rc == 0 and os.path.getsize(part) > 0:
                os.rename(part, os.path.join(out, name + ".txt"))
                log(part=a.part, name=name, rc=rc, seconds=round(time.time() - t0, 1))
                print("%s: exit %s" % (name, rc), flush=True)
            else:                                           # a job that ends on an error leaves no output and is listed
                failed += 1
                log(part=a.part, name=name, rc="NOT FINISHED: exit code %s" % rc, seconds=round(time.time() - t0, 1))
                print("%s: NOT FINISHED (exit code %s)" % (name, rc), flush=True)
            running.remove(r)
        if wrap and not running:
            for name, _, _ in jobs:
                log(part=a.part, name=name, rc="NOT STARTED")
                print("%s: NOT STARTED" % name, flush=True)
            return 4
    return 5 if failed else 0


if __name__ == "__main__":
    code = main()
    if END:                                                # amendment 1: a call that returned writes its end; one that stopped itself does not
        END[0][0].write(json.dumps(dict(part="end", id=END[0][1], rc=code), sort_keys=True) + "\n")
        END[0][0].flush()
    sys.exit(code)
