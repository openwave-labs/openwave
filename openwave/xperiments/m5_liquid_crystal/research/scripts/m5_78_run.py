"""M5.78, first part: the controls C-31 to C-44, the descent and its gate, the readers O19 to O26, the rule and the
constant's word, the timing unit with the projection and the cut order, the launcher (m5_78_task_details.md, TASK
PLANNING sections 2 to 11 as amended by Amendments 1 and 2). The energies, the starts and the box terms are in
m5_78_energy.py, which states (H1) to (H7), (H10) and (H11).

EQUATIONS FIRST
---------------
E(r, d, R): the interaction energy (H7) on rung r (spacing 1/4, 1/8, 1/16, 1/32 of d0), distance d, box R (40, 80).
The box residual: [E(r, d, 80) - E(r, d, 40)] / |E(r, d, 80)|; every reading below is at R = 80.
(H8) K_r = 4 E(r, 4), Delta_n = (K_{n+1} - K_n)/|K_4| = a q^n + b, q = (Delta_3 - Delta_2)/(Delta_2 - Delta_1),
     b = Delta_3 - (Delta_3 - Delta_2) q/(q - 1), and b = Delta_3 if Delta_2 = Delta_1.
(H9) kappa_d = (E_4 - E_3)/(E_3 - E_2), E_inf(d) = E_4 + (E_4 - E_3) kappa_d/(1 - kappa_d), with E_inf = E_4 where both
     changes are below 2e-4 of E_4; p_inf = minus the least-squares slope of ln|E_inf| against ln d;
     K_inf = 4 E_inf(4).
The rule (section 5, A2), the first line whose clauses hold: NOT READ; SIGN CHANGES; NOT DECIDED, BOX RESIDUAL ABOVE BAR
     (5e-4, arm B); NO LIMIT UNDER REFINEMENT; NOT DECIDED, DRIFT NOT SEPARATED; NOT DECIDED, NOT CONVERGING;
     EXPONENT 1; EXPONENT ABOVE 1; EXPONENT BELOW 1; NOT DECIDED, BETWEEN BARS.
The constant (A4, O25), given only under EXPONENT 1: CONSTANT MET when |K_inf/K_ref - 1| <= 1e-3, K_ref = -64 pi c(delta).
The second start (A2): a spread above 1e-3, or a second start that misses the gate, makes the word NOT DECIDED.
The gate (C-37): |gradient| over the free nodes at most 1e-6 of its value at the start, then 200 further evaluations
     over which the energy falls by less than 1e-9 of itself (its lowest value counts), then the core read of C-42 with
     each core's charge.
A control is met in a try (Amendment 2, B2) when its known answer holds within its bar and it is not met on its failing
     input, both run in that try; three tries are counted for every control, one for C-41. Between tries only the
     control's own function may change.
B3:  E_inf = E_4 at every distance whose last two changes are below 2e-4 of E_4; p_inf and the word formed without that
     exception are printed beside the rule's, with a flag where the two words differ or (H9) has no value.

EQUATION-TO-CODE MAP
--------------------
    the states of the run, their sizes (A9), their order (section 11)               state_list, PLANNED_SINGLE, PAIR_FACTOR
    the descent (20 pairs), the gate, a stop and its continuation                   Descent
    one state from its start to its record, with O21, O22, O26                      run_state, core_reads,
                                                                                    far_coefficient (on density_A,
                                                                                    density_B of m5_78_energy.py)
    (H8), (H9), O20                                                                 ladder_numbers
    the rule; the constant; the second start                                        rule, constant_word, word_B
    every bar, tolerance and known answer, with its clause                          BARS, bar, bar_C39
    the planted ladders of C-38                                                     planted, C38_SETS
    C-31 to C-33, C-35 to C-38, C-40, C-42 to C-44                                  control_C31 ... control_C44
    when a control is met, its tries                                                settle, add_try
    C-34, C-39, C-41's second listing, O19 to O26; C-42's unwound state             final; judge_unwound
    the freeze between two tries of a control, the comparison outside its function  freeze_control_fix, outside_function
    the timing unit, the projection, the cut order of A9                            timing_unit, projection, cut_order
    the freeze, the identity, C-41's listing                                        freeze, identity_of, listing
    a record or a save of another identity or spec refused; the one second freeze    check_tag, identity_chain,
                                                                                    prepare_records, reproduce
    the pool, the driver, the serial part                                           run_pool, driver, serial
    a process ended by a signal, no fault                                           outcome, interrupted_end

MODES
-----
    python3 -I -B m5_78_run.py --selftest [PART ...]      toys and planted ladders of its own, no control's input
    python3 -I -B m5_78_run.py --timing [--run DIR]       the timing unit and the projection, printed and written
    python3 -I -B m5_78_run.py --timing-load H R UNIFORM GROWTH FLAG    the second process of the timing unit, started by it
    python3 -I -B m5_78_run.py --freeze [--again NOTE]    copies and hashes the scripts into DIR/scripts_frozen; --again
                                                          makes the one second freeze that section 11 allows
    python3 -I -B m5_78_run.py --freeze --control-fix C-NN    a freeze between two tries of a control: refused unless
                                                          nothing but that control's own function differs
    python3 -I -B DIR/scripts_frozen/m5_78_run.py --launch      starts the driver detached
    python3 -I -B DIR/scripts_frozen/m5_78_run.py --driver [--not-met-stands C-NN ...]
    python3 -I -B DIR/scripts_frozen/m5_78_run.py --serial      started by the driver
    python3 -I -B DIR/scripts_frozen/m5_78_run.py --state ID    one state of the pool, started by the driver
    python3 -I -B DIR/scripts_frozen/m5_78_run.py --reproduce ID ...    finished states again after section 11's fix
    python3 -I -B DIR/scripts_frozen/m5_78_run.py --final       the readers, the rule, the words
    python3 -I -B DIR/scripts_frozen/m5_78_run.py --status
DIR is checkpoints/m5_78/run beside the scripts folder unless --run names another.
"""

import os
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import ast  # noqa: E402
import difflib  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import heapq  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = HERE.parent if HERE.name == "scripts_frozen" else HERE.parent / "checkpoints" / "m5_78" / "run"
if "--run" in sys.argv[:-1]:
    RUN = Path(sys.argv[sys.argv.index("--run") + 1]).resolve()
for _v, _d in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "mpl"), ("TMPDIR", "tmp"), ("PYTHONPYCACHEPREFIX", "pyc")):
    os.environ[_v] = str(RUN / "cache" / _d)
    (RUN / "cache" / _d).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.optimize import _lbfgsb  # noqa: E402

import m5_78_energy as en  # noqa: E402

OWN = ("m5_78_energy.py", "m5_78_run.py")
RECORD = ("m5_21_2b_a_instrument.py",)          # the stencil of record, imported from a copy, never edited

# ================= the plan's numbers =================
D0, BOXES = 1.0, (40.0, 80.0)
SPACING = {1: 1 / 4, 2: 1 / 8, 3: 1 / 16, 4: 1 / 32}
DISTANCES = {1: (2.0, 4.0), 2: (1.0, 2.0, 4.0), 3: (1.0, 2.0, 4.0), 4: (1.0, 2.0, 4.0)}
PLANNED_SINGLE = {1: (1360, 1.89 * 1360), 2: (2660, 1.89 * 2660), 3: (6400, 1.89 * 6400), 4: (9600, 17800)}   # A9
PAIR_FACTOR = {1: (2.74, 3.41), 2: (2.74, 3.41), 3: (2.74, 3.41), 4: (1.81, 1.60)}
SECOND_PAIR = (1.7 * 6100, 1.7 * 11300)
CAP_FACTOR, CAP_FACTOR_CUT = 2.5, 2.0
OTHER_CONTROLS = (2e9, 5e9)                       # node-evaluations, planned and at the caps
SECOND_DRAW, SECOND_SEED = 0.1, 7803
PAIRS = 20
SLOTS, FULL_POOL, TRIGGER_H, LIMIT_H = 12, 1.5, 30.0, 48.0
SAVE_EVERY = 5000                                 # evaluations between two saves of a running descent
REF_A, REF_B1 = -8 * np.pi, -64 * np.pi
NOT_CONV = "NOT DECIDED, NOT CONVERGING"
BOX_WORD = "NOT DECIDED, BOX RESIDUAL ABOVE BAR"

# ================= every bar, tolerance and known answer, in one table =================
# key: (value, the clause of the task page). The controls, the gate and the rule read it through bar(); no control's own
# function holds a bar, so that a fix of a control (--control-fix) cannot change one.
BARS = {
    "gate: gradient over the start's": (1e-6, "section 2, Relaxed"),
    "gate: further evaluations": (200, "section 2, Relaxed"),
    "gate: energy change over them": (1e-9, "section 2, Relaxed"),
    "rule: box residual": (5e-4, "A2, A4"),
    "rule: least change for no limit": (1e-3, "section 5, NO LIMIT UNDER REFINEMENT"),
    "rule: ratio of changes for no limit": (0.9, "section 5, NO LIMIT UNDER REFINEMENT"),
    "rule: drift": (1e-3, "section 5, DRIFT NOT SEPARATED"),
    "rule: ratio of (H8)": (1.0, "section 5, NOT CONVERGING"),
    "rule: kappa_d": (0.75, "section 5, NOT CONVERGING"),
    "rule: change at a converged distance": (2e-4, "section 5, NOT CONVERGING; B3"),
    "rule: Delta_2 = Delta_1": (1e-12, "section 5, (H8), round-off"),
    "rule: p_inf - 1 for EXPONENT 1": (0.01, "section 5, EXPONENT 1"),
    "rule: p_4 - 1 for EXPONENT 1": (0.1, "section 5, EXPONENT 1"),
    "rule: p - 1 away from 1": (0.1, "section 5, EXPONENT ABOVE 1, BELOW 1"),
    "constant: K_inf over its reference": (1e-3, "A4, O25"),
    "second start: spread": (1e-3, "section 9, the second start; A2"),
    "core read: flux": (1e-6, "section 9, C-42 (+1, -1, 0), round-off"),
    "tries": (3, "section 9; B2"),
    "tries of C-41": (1, "B2"),
    "C-31: matrix, and its form against (H5)": (1e-12, "section 9, C-31"),
    "C-31: gradient of the largest entry": (1e-6, "section 9, C-31"),
    "C-32: field": (1e-12, "section 9, C-32; B4"),
    "C-32: points off the cores, of d": (0.25, "section 9, C-32"),
    "C-32: median of the failing map": (0.90, "section 9, C-32, print"),
    "C-32: around that median": (0.05, "section 9, C-32, print"),
    "C-33: |u - cos th|": (5e-3, "section 9, C-33"),
    "C-33: beyond, in spacings": (8, "section 9, C-33"),
    "C-34: word": ("EXPONENT 1", "section 9, C-34"),
    "C-34: K_inf over -8 pi": (1e-3, "section 9, C-34"),
    "C-34: box residual": (1e-4, "section 9, C-34"),
    "C-34: word without T_out": ("NOT DECIDED, BETWEEN BARS", "section 9, C-34, print; B2"),
    "C-34: least residual without T_out": (0.0105, "section 9, C-34, print (0.011 rounded)"),
    "C-34: largest residual without T_out": (0.0475, "section 9, C-34, print (0.047 rounded)"),
    "C-35: T_out": (1e-9, "section 9, C-35"),
    "C-36: energies": (1e-10, "section 9, C-36"),
    "C-36: iterations of the failing input": (10, "section 9, C-36"),
    "C-37: gradient over the start's": (1e-6, "section 2, Relaxed; B1"),
    "C-37: weak gate, energy change": (1e-9, "B1"),
    "C-37: weak gate, evaluations": (10, "B1"),
    "C-37: stopped at": (50, "section 9, C-37"),
    "C-38: constant met": ("CONSTANT MET", "A4, scaled by 1.0005"),
    "C-38: constant not met": ("CONSTANT NOT MET", "A4, scaled by 1.002"),
    "C-38: failing NO LIMIT clause": (0.75, "section 9, C-38"),
    "C-38: word of that clause": ("NO LIMIT UNDER REFINEMENT", "section 9, C-38"),
    "C-38: word with the box step left out": ("EXPONENT 1", "A4, print"),
    "C-39: of the start's own difference": (2.0, "section 9, C-39"),
    "C-39: of 8 times C-34's": (1e-3, "section 9, C-39"),
    "C-40: singles of arm A": (1e-12, "section 9, C-40; A5"),
    "C-42: evaluations of the unwound state": (2500, "A3"),
    "C-43: densities": (1e-12, "A8, C-43"),
    "C-44: map": (1e-12, "A8, C-44"),
    "C-44: Stokes residual": (1e-6, "A8, C-44"),
    "C-44: residual read beyond, of R": (1 / 20, "A8, C-44"),
}


def bar(key):
    return BARS[key][0]


def bar_C39(start, reference):
    """C-39: twice the start's own difference from the reference, plus 1e-3 of it."""
    return bar("C-39: of the start's own difference") * abs(start - reference) + bar("C-39: of 8 times C-34's") * abs(reference)


GATE, WINDOW, ETOL = (bar("gate: " + k) for k in ("gradient over the start's", "further evaluations", "energy change over them"))


# ================= files =================
def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp%d" % os.getpid())
    tmp.write_text(json.dumps(obj, indent=1, default=_plain))
    os.replace(tmp, path)


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp%d.npz" % os.getpid())
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def item_path(name):
    return RUN / "items" / (name + ".json")


def field_path(name, suffix=""):
    return RUN / "states" / (name + suffix + ".npz")


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity_of(folder):
    """one identity: sha256 over the sorted per-file sha256 lines."""
    lines = sorted("%s  %s" % (sha(folder / n), n) for n in OWN + RECORD)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest(), lines


def listing(folder):
    """C-41: every file of the folder of the scripts of record with its size and sha256; this task's own are left out."""
    out = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.name.startswith("m5_78_"):
            out[str(p.relative_to(folder))] = [p.stat().st_size, sha(p)]
    return out


def compare_listings(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def record_folder():
    return RUN.parents[2] / "scripts"


# ================= the states =================
def planned_evals(rung, box, kind):
    n = PLANNED_SINGLE[rung][box]
    return n * PAIR_FACTOR[rung][box] if kind == "pair" else n


def _state(sid, group, rung, R, d, kind, **kw):
    s = {"id": sid, "group": group, "arm": "B", "rung": rung, "h": SPACING[rung], "R": R, "d": d, "kind": kind,
         "delta": en.DELTA, "inside": "flux", "draw": 0.0, "seed": None, "uniform": en.UNIFORM, "growth": en.GROWTH,
         "planned": planned_evals(rung, BOXES.index(R), kind), "gated": True}
    s.update(kw)
    return s


def sid_of(group, rung, kind, d, R):
    return "%s_r%d_%s_d%g_R%g" % (group, rung, kind, d, R)


def state_list(c39_rungs=(2, 3)):
    """section 11's order as amended: C-42's unwound state; the ladder by rungs 4 to 1, pairs at 2R0, then R0, then
    singles; the second start; C-39; C-34's solves."""
    out = [dict(_state("C42_unwound", "C42", 1, 40.0, 0.0, "pair"), **UNWOUND)]

    def ladder(group, rung, **kw):
        dists = sorted(DISTANCES[rung], reverse=True)
        jobs = [("pair", d, R) for R in (80.0, 40.0) for d in dists]
        jobs += [(k, d, R) for R in (80.0, 40.0) for d in dists for k in ("s1", "s2")]
        return [_state(sid_of(group, rung, k, d, R), group, rung, R, d, k, **kw) for k, d, R in jobs]

    for rung in (4, 3, 2, 1):
        out += ladder("B", rung, inside="closed" if rung == 4 else "flux")
    for R in (80.0, 40.0):
        for d in (4.0, 2.0, 1.0):
            out.append(_state(sid_of("S2", 2, "pair", d, R), "S2", 2, R, d, "pair", inside="closed", draw=SECOND_DRAW,
                              seed=SECOND_SEED, planned=SECOND_PAIR[BOXES.index(R)]))
    for rung in sorted(c39_rungs, reverse=True):
        out += ladder("C39", rung, delta=0.0)
    for rung in (4, 3, 2, 1):
        out += [_state(sid_of("A34", rung, k, d, R), "A34", rung, R, d, k, arm="A")
                for R in (80.0, 40.0) for k in ("pair", "s1") for d in sorted(DISTANCES[rung], reverse=True)]
    return out


# C-42: a pair 4 spacings apart on a grid that is not a planned one, 2500 evaluations, no gate asked
UNWOUND = {"rung": 0, "h": 1 / 7, "uniform": 3.0, "growth": 1.1, "R": 12.0, "d": 4 / 7,
           "planned": bar("C-42: evaluations of the unwound state"), "gated": False}

NODES = {}


def nodes_of(s):
    key = (s["h"], s["R"], s["uniform"], s["growth"])
    if key not in NODES:
        n = len(en.line_nodes(s["h"], s["uniform"], s["R"], s["growth"]))
        NODES[key] = n * (2 * n - 1)
    return NODES[key]


def cap_of(s, factor):
    return s["planned"] if not s["gated"] else int(factor * s["planned"])


# ================= the descent and its gate =================
class Descent:
    """Limited-memory quasi-Newton descent (scipy's L-BFGS-B routine without bounds, 20 pairs) on the free nodes,
    driven step by step so that everything it needs to go on is held here: a descent saved after an evaluation and
    loaded again takes the same steps to the last bit. When the routine ends by itself it is started again from its
    point with an empty memory; its evaluations go on counting."""

    ARRAYS = ("x", "g", "wa", "iwa", "task", "lsave", "isave", "dsave", "ln_task", "best_x")
    SCALARS = ("E", "f", "evals", "g0", "E0", "gate_at", "first_open", "gate_E", "min_E", "best_E", "best_ratio", "restarts", "passed", "change")

    def __init__(self, grid, T0, P0, delta, cap, gated=True):
        self.gated = gated                                # False: no gate is asked, the descent runs to its cap
        self.grid, self.T, self.P, self.delta, self.cap = grid, T0.copy(), P0.copy(), delta, cap
        self.free = grid.free
        self.nf = int(self.free.sum())
        self.x = np.concatenate([T0[self.free], P0[self.free]])
        n, m = len(self.x), PAIRS
        self.bounds, self.nbd = np.zeros(n), np.zeros(n, np.int32)
        self.g, self.best_x = np.zeros(n), np.zeros(n)
        self.wa, self.iwa = np.zeros(2 * m * n + 5 * n + 11 * m * m + 8 * m), np.zeros(3 * n, np.int32)
        self.task, self.ln_task = np.zeros(2, np.int32), np.zeros(2, np.int32)
        self.lsave, self.isave, self.dsave = np.zeros(4, np.int32), np.zeros(44, np.int32), np.zeros(29)
        nan = float("nan")
        self.f = 0.0                                      # what the routine compares: E less its start value, carried
        self.E, self.evals, self.g0, self.E0, self.restarts, self.passed = 0.0, 0, nan, nan, 0, False
        self.gate_at, self.gate_E, self.min_E, self.best_E, self.best_ratio, self.change = 0, nan, nan, nan, nan, nan
        self.first_open = 0
        self.hist, self.tag = [], ""

    def fields(self, x):
        T, P = self.T.copy(), self.P.copy()
        T[self.free], P[self.free] = x[:self.nf], x[self.nf:]
        return T, P

    def _evaluate(self):
        T, P = self.fields(self.x)
        E, gT, gP, rest = en.energy_B(self.grid, T, P, self.delta, carry=True)
        self.g[:self.nf], self.g[self.nf:] = gT[self.free], gP[self.free]
        size = float(np.linalg.norm(self.g))
        self.E = float(E)
        self.evals += 1
        if self.evals == 1:
            self.g0, self.E0 = size, self.E
        self.f = (self.E - self.E0) + rest
        if not np.isfinite(self.E + size):
            raise FloatingPointError("the energy or its gradient is not finite at evaluation %d" % self.evals)
        ratio = size / self.g0
        self.hist.append((self.E, ratio))
        if self.gated:
            self._gate(ratio)

    def _gate(self, ratio):
        """opens at the first evaluation at or below GATE; over the WINDOW evaluations after it the energy may have
        fallen by less than ETOL of itself (its lowest value counts: a trial step that raises it is no state), else the
        gate waits for the next such evaluation. The state kept is the lowest of the
        window that is itself at or below GATE."""
        if not self.gate_at:
            if ratio <= GATE:
                self.gate_at, self.gate_E, self.min_E = self.evals, self.E, self.E
                self.first_open = self.first_open or self.evals
                self.best_E, self.best_ratio = self.E, ratio
                self.best_x[:] = self.x
            return
        self.min_E = min(self.min_E, self.E)
        if ratio <= GATE and self.E < self.best_E:
            self.best_E, self.best_ratio = self.E, ratio
            self.best_x[:] = self.x
        if self.evals - self.gate_at >= WINDOW:
            self.change = (self.gate_E - self.min_E) / abs(self.gate_E)
            self.passed = self.change < ETOL
            if not self.passed:
                self.gate_at = 0

    def run(self, until=None, stop=None, save=None, every=SAVE_EVERY):
        """to the gate, the evaluation cap, `until` evaluations or a word of stop(); returns which."""
        while True:
            if self.passed:
                return "gate"
            if self.evals >= self.cap:
                return "cap"
            if until is not None and self.evals >= until:
                return "until"
            why = stop() if stop and self.evals else None
            if why:
                if save:
                    self.save(save)
                return why
            if save and self.evals and self.evals % every == 0:
                self.save(save)
            before = self.evals
            while self.evals == before:
                _lbfgsb.setulb(PAIRS, self.x, self.bounds, self.bounds, self.nbd, self.f, self.g, 0.0, 0.0, self.wa,
                               self.iwa, self.task, self.lsave, self.isave, self.dsave, 20, self.ln_task)
                if self.task[0] == 3:
                    self._evaluate()
                elif self.task[0] != 1:
                    self.restarts += 1
                    for a in (self.wa, self.iwa, self.task, self.ln_task, self.lsave, self.isave, self.dsave):
                        a[:] = 0

    def save(self, path):
        write_npz(path, tag=np.array(self.tag), hist=np.array(self.hist), scalars=np.array([float(getattr(self, k)) for k in self.SCALARS]),
                  **{k: getattr(self, k) for k in self.ARRAYS})

    def load(self, path):
        with np.load(path, allow_pickle=False) as z:
            check_tag(str(z["tag"]), self.tag, path.name)
            for k in self.ARRAYS:
                getattr(self, k)[...] = z[k]
            for k, v in zip(self.SCALARS, z["scalars"]):
                setattr(self, k, float(v))
            self.hist = [tuple(r) for r in z["hist"].tolist()]
        for k in ("evals", "gate_at", "first_open", "restarts"):
            setattr(self, k, int(getattr(self, k)))
        self.passed = bool(self.passed)

    def kept(self):
        """the state read: the gate's, or the last point of a descent that did not pass it."""
        T, P = self.fields(self.best_x if self.passed else self.x)
        return T, P, (self.best_E if self.passed else self.E)


def core_reads(g, T, kind, d, carried=True):
    return [[en.core_flux(g, T, zc, k, carried) for k in (2, 3)] for zc, _ in en.cores_of(kind, d)]


def cores_held(reads, kind, d):
    return all(abs(v - q) < bar("core read: flux") for row, (_, q) in zip(reads, en.cores_of(kind, d)) for v in row)


# ================= one state =================
def grid_of(s):
    return en.Grid(s["h"], s["R"], s["uniform"], s["growth"])


def far_coefficient(g, density, zc, scale):
    """O21: density * r^4 * scale averaged by volume over R/4 <= r <= R/2 about the core, near the equator
    (|cos th| <= 0.2) and near the axis (sin th <= 0.2)."""
    r = np.hypot(g.RR, g.ZZ - zc)
    ring = (r >= g.R / 4) & (r <= g.R / 2) & g.free
    c = abs(g.ZZ - zc) / np.where(r > 0, r, 1)
    out = {}
    for name, m in (("equator", ring & (c <= 0.2)), ("axis", ring & (g.RR <= 0.2 * r))):
        out[name] = float(np.sum((density * r ** 4 * g.wB)[m]) / np.sum(g.wB[m]) * scale)
    return out


FAULT_OF = "control "


class ControlFault(RuntimeError):
    """a control ended in a traceback: ControlFault(name, text)."""


class Refused(RuntimeError):
    """a record or a save that may not be used."""


def plain(obj):
    return json.loads(json.dumps(obj, default=_plain))


def tag_of(s):
    return json.dumps({"identity": frozen_identity(), "spec": plain(s)}, sort_keys=True)


def freezes():
    """every freeze made, by its folder."""
    return {p.parent.name: read_json(p) for p in sorted(RUN.glob("scripts_frozen*/identity.json"))}


def identity_chain():
    """(the identities whose results stand, the freeze whose predecessor does not stand yet): from the present freeze
    back by folder, over a control's fix (compared when it was made) and over section 11's fix once its states were
    reproduced; a folder is visited once."""
    metas, rep, good, seen, at = freezes(), read_json(item_path("reproduction")), {frozen_identity()}, set(), "scripts_frozen"
    while at in metas and at not in seen:
        seen.add(at)
        meta = metas[at]
        if not meta["previous_folder"]:
            break
        if meta["kind"] != "control fix" and not (rep and rep["same"] and rep["to"] in good):
            return good, meta
        good.add(meta["previous"])
        at = meta["previous_folder"]
    return good, None


def accepted_identities():
    return identity_chain()[0]


def check_tag(found, wanted, name):
    """refuses what was written under another identity or for another spec."""
    if found == wanted:
        return
    a, b = (json.loads(x) if x else {} for x in (found, wanted))
    if a.get("spec") != b.get("spec"):
        raise Refused("%s was written for another spec" % name)
    if a.get("identity") not in accepted_identities():
        raise Refused("%s was written under the identity %s" % (name, a.get("identity")))


DONE = ("gate", "cap", "core lost", "ended", "solved", "not solved")


def load_item(s):
    """a state's record, or None; a finished one of another identity or spec is refused."""
    it = read_json(item_path(s["id"]))
    if it and it["status"] in DONE:
        check_tag(json.dumps({"identity": it["identity"], "spec": it["spec"]}, sort_keys=True), tag_of(s), s["id"] + ".json")
    return it


def finished(s):
    """a record that a restart does not run again."""
    it = load_item(s)
    return it if it and it["status"] in DONE else None


def run_state(s, factor, stop=None, every=SAVE_EVERY):
    """from the start, or from the last save, to the record; the record is always written."""
    out = {"id": s["id"], "spec": s, "status": "fault", "read": False, "identity": frozen_identity()}
    t0 = time.time()
    try:
        if "planted" in s:                                # the rehearsal of the selftest only
            if s["planted"] == "killed":
                os.kill(os.getpid(), signal.SIGKILL)
            out.update(E=float(s["planted"]), E_start=float(s["planted"]), evals=1, nodes=1)
            out.update(status="gate", read=True)
        elif s["arm"] == "A":
            _solve_state(s, out)
        else:
            _descend_state(s, out, factor, stop, every)
    except Exception:
        out["traceback"] = traceback.format_exc()
    out.update(seconds=time.time() - t0, when=time.time())
    write_json(item_path(s["id"]), out)
    return out


def _solve_state(s, out):
    g = grid_of(s)
    u0 = en.start_A(g, s["kind"], s["d"])
    u, info = en.solve_A(g, u0)
    write_npz(field_path(s["id"]), u=u)
    out.update(status="solved" if info["converged"] else "not solved", read=info["converged"], nodes=g.N, solve=info,
               E=en.energy_A(g, u), E_start=en.energy_A(g, u0))
    out.update(fall=1 - out["E"] / out["E_start"], largest_change_u=float(np.max(abs(u - u0))))
    if s["kind"] == "s1":
        out["far"] = far_coefficient(g, en.density_A(g, u), -s["d"] / 2, 1.0)


def _descend_state(s, out, factor, stop, every):
    g = grid_of(s)
    T0, P0 = en.start_B(g, s["kind"], s["d"], s["delta"], s["inside"], s["draw"], s["seed"])
    D = Descent(g, T0, P0, s["delta"], cap_of(s, factor), s["gated"])
    D.tag = tag_of(s)
    resume = field_path(s["id"], ".resume")
    if resume.exists():
        D.load(resume)
        out["continued_at"] = D.evals
    why = D.run(stop=stop, save=resume, every=every)
    T, P, E = D.kept()
    reads = core_reads(g, T, s["kind"], s["d"])
    held = cores_held(reads, s["kind"], s["d"])
    status = why
    if why == "gate" and not held:
        status = "core lost"
    if why == "cap" and not s["gated"]:
        status = "ended"
    out.update(status=status, read=status == "gate" or status == "ended", nodes=g.N, cap=D.cap, evals=D.evals, E=E,
               E_start=D.E0, gradient_start=D.g0, gradient_ratio=D.best_ratio if D.passed else D.hist[-1][1],
               gate={"passed": D.passed, "opened_at": D.gate_at, "energy_change": D.change}, restarts=D.restarts,
               core_reads=reads, core_reads_not_carried=core_reads(g, T, s["kind"], s["d"], False), cores_held=held)
    if status not in ("gate", "cap", "core lost", "ended"):
        return                                            # stopped: only the save is left
    u, u0 = np.cos(T), np.cos(T0)
    out["fall"] = 1 - E / D.E0                            # O22
    out["largest_change_u"] = float(np.max(abs(u - u0)))
    out["psi_range_deg"] = [float(np.degrees(P[g.free].min())), float(np.degrees(P[g.free].max()))]
    if s["kind"] != "pair":
        zc = en.cores_of(s["kind"], s["d"])[0][0]
        out["far"] = far_coefficient(g, en.density_B(g, T, P, s["delta"]), zc, 1 / 8)
        away = (np.hypot(g.RR, g.ZZ - zc) > 8 * g.h) & g.free
        closed = np.cos(en.theta_closed(en.u_map(g.RR, g.ZZ, s["kind"], s["d"]), s["delta"]))
        out["u_from_closed_beyond_8h"] = float(np.max(abs(u - closed)[away]))   # O26
    write_npz(field_path(s["id"]), T=T, P=P, hist=np.array(D.hist))
    if resume.exists():
        resume.unlink()


# ================= the reader and the rule =================
def slope(ds, es):
    return float(-np.polyfit(np.log(ds), np.log(np.abs(es)), 1)[0])


def ladder_numbers(E):
    """O19, O20, (H8), (H9) at 2R0 from E[(rung, d, R)]; whatever the values that are there allow, None elsewhere."""
    X = {(r, d): E[(r, d, BOXES[1])] for r in DISTANCES for d in DISTANCES[r] if (r, d, BOXES[1]) in E}
    n = {"box_residual": {"r%d d%g" % k: (X[k] - E[(*k, BOXES[0])]) / abs(X[k]) for k in X if (*k, BOXES[0]) in E}}
    n["p_r"], n["p_local"] = {}, {}
    for r, ds in DISTANCES.items():
        n["p_r"][r] = slope(ds, [X[(r, d)] for d in ds]) if all((r, d) in X for d in ds) else None
        n["p_local"][r] = [slope(q, [X[(r, d)] for d in q]) if all((r, d) in X for d in q) else None for q in zip(ds, ds[1:])]
    K = [4.0 * X[(r, 4.0)] if (r, 4.0) in X else None for r in (1, 2, 3, 4)]
    n.update(K=K, Delta=None, ratio=None, drift=None)
    if None not in K:
        D = np.diff(K) / abs(K[-1])
        d21, d32 = D[1] - D[0], D[2] - D[1]
        if abs(d21) < bar("rule: Delta_2 = Delta_1"):                              # Delta_2 = Delta_1
            q, b = (0.0 if abs(d32) < bar("rule: Delta_2 = Delta_1") else np.inf), D[2]
        else:
            q = d32 / d21
            b = D[2] - d32 * q / (q - 1) if q != 1 else np.inf
        n.update(Delta=D.tolist(), ratio=float(q), drift=float(b))
    n["kappa"], n["small"], n["order"], Einf, bare = {}, {}, {}, [], []
    for d in DISTANCES[4]:
        if not all((r, d) in X for r in (2, 3, 4)):
            n["kappa"][d] = n["small"][d] = n["order"][d] = None
            Einf.append(np.nan)
            bare.append(np.nan)
            continue
        e2, e3, e4 = (X[(r, d)] for r in (2, 3, 4))
        c1, c2 = e3 - e2, e4 - e3
        small = max(abs(c1), abs(c2)) < bar("rule: change at a converged distance") * abs(e4)
        k = c2 / c1 if c1 != 0 else (0.0 if c2 == 0 else np.inf)
        n["kappa"][d], n["small"][d] = float(k), bool(small)
        n["order"][d] = float(-np.log2(abs(k))) if k not in (0.0, np.inf) else None
        plain_H9 = e4 + c2 * k / (1 - k) if c1 != 0 and k != 1 else np.nan      # no value there
        bare.append(plain_H9)
        Einf.append(e4 if small else plain_H9)            # B3
    for tail, e in (("", Einf), ("_no_exception", bare)):
        n["E_inf" + tail] = [float(x) for x in e]
        n["p_inf" + tail] = slope(DISTANCES[4], e) if np.all(np.isfinite(e)) else None
        n["K_inf" + tail] = float(4.0 * e[-1])
    n["p_4"] = n["p_r"][4]
    return n


def rule(E, refused=(), box_step=True, old_no_limit=False):
    """section 5's table in its order; refused names what was not read. The word formed with (H9) and no exception is
    printed beside it (B3). old_no_limit is C-38's failing input."""
    if refused:
        return {"word": "NOT READ", "why": list(refused)}
    v = np.array([E[k] for k in sorted(E)])
    if not (np.all(v > 0) or np.all(v < 0)):
        first = np.sign(v[-1])
        return {"word": "SIGN CHANGES", "why": ["r%d d%g R%g" % k for k in sorted(E) if np.sign(E[k]) != first]}
    n = ladder_numbers(E)
    word, why = _decide(n, n["p_inf"], box_step, old_no_limit)
    other, _ = _decide(n, n["p_inf_no_exception"], box_step, old_no_limit)
    out = {"word": word, "why": why, "numbers": n, "word_no_exception": other,
           "words_differ": word != other or n["p_inf_no_exception"] is None}
    if word == "EXPONENT 1":
        out["note"] = "a drift of the constant below 1e-3 per halving of the spacing is not separated by four rungs"
    return out


def _decide(n, p_inf, box_step, old_no_limit):
    over = [k for k, x in n["box_residual"].items() if abs(x) > bar("rule: box residual")]
    if box_step and over:
        return BOX_WORD, over
    D = np.abs(n["Delta"])
    least, ratio = bar("rule: least change for no limit"), bar("rule: ratio of changes for no limit")
    no_limit = D[1] >= least and D[2] >= least and D[1] >= ratio * D[0] and D[2] >= ratio * D[1]
    if old_no_limit:
        no_limit = D[2] >= least and D[2] > bar("C-38: failing NO LIMIT clause") * D[1]
    if no_limit:
        return "NO LIMIT UNDER REFINEMENT", []
    q, b = abs(n["ratio"]), abs(n["drift"])
    if q < bar("rule: ratio of (H8)") and b >= bar("rule: drift"):
        return "NOT DECIDED, DRIFT NOT SEPARATED", []
    slow = ["d%g" % d for d in n["kappa"] if abs(n["kappa"][d]) > bar("rule: kappa_d") and not n["small"][d]]
    if q >= bar("rule: ratio of (H8)") or slow:
        return NOT_CONV, slow or ["the ratio of (H8)"]
    if p_inf is None:
        return "no value", ["(H9) as written"]
    pi, p4 = p_inf - 1, n["p_4"] - 1
    away = bar("rule: p - 1 away from 1")
    if abs(pi) <= bar("rule: p_inf - 1 for EXPONENT 1") and abs(p4) <= bar("rule: p_4 - 1 for EXPONENT 1"):
        return "EXPONENT 1", []
    if pi >= away and p4 >= away:
        return "EXPONENT ABOVE 1", []
    if pi <= -away and p4 <= -away:
        return "EXPONENT BELOW 1", []
    return "NOT DECIDED, BETWEEN BARS", []


def constant_word(result, ref):
    """O25: given only under EXPONENT 1."""
    if result["word"] != "EXPONENT 1":
        return {"word": None, "why": "not given: the word is " + result["word"]}
    x = result["numbers"]["K_inf"] / ref
    return {"word": "CONSTANT MET" if abs(x - 1) <= bar("constant: K_inf over its reference") else "CONSTANT NOT MET", "K_inf_over_reference": x}


def word_B(E, refused, second, ref):
    """arm B's word: the rule on the main ladder, then the second start's clause. second = {(d, R): (E_int of the
    second start or None, what was missed)}."""
    ladder = rule(E, refused)
    out = {"ladder_alone": ladder, "word": ladder["word"], "why": ladder["why"]}
    missed = [str(why) for value, why in second.values() if value is None]
    spreads = {"d%g R%g" % k: abs(v[0] - E[(2, *k)]) / abs(E[(2, *k)]) for k, v in second.items()
               if v[0] is not None and (2, *k) in E}
    out["second_start"] = {"spreads": spreads, "missed": missed}
    if ladder["word"] != "NOT READ":
        if missed or not second:
            out.update(word="NOT DECIDED", why=["the second start missed its gate: " + m for m in missed or ["all"]])
        elif max(spreads.values()) > bar("second start: spread"):
            out.update(word="NOT DECIDED", why=["the spread of the second start is %.3e" % max(spreads.values())])
    out["word_no_exception"] = ladder.get("word_no_exception") if out["word"] == ladder["word"] else out["word"]
    out["words_differ"] = bool(ladder.get("words_differ", False) and out["word"] == ladder["word"])
    if out["word"] == "EXPONENT 1":
        out["note"] = ladder["note"]
    final_word = dict(ladder, word=out["word"])
    out["constant"] = constant_word(final_word, ref)
    return out


# ================= the planted ladders (C-38) =================
def planted(p=1.0, c=0.0, q=1.0, B=0.0, A=0.0, t=1.0, corr=None, alternate=False, grow=False, scale=1.0):
    """E = -[ d^-p (1 + c x^q) + B ln(d/h)/d ] (1 + A (R0/R)^t), x = h/d; corr replaces c x^q; alternate gives
    c (-1)^r; grow multiplies A by 0.05 * 2^r; t may be one number per rung."""
    E = {}
    for r in DISTANCES:
        h = SPACING[r]
        for d in DISTANCES[r]:
            x = h / d
            part = corr(x) if corr else c * (-1) ** r * x ** q if alternate else c * x ** q
            core = d ** -p * (1 + part) + B * np.log(d / h) / d
            for R in BOXES:
                box = A * (0.05 * 2 ** r if grow else 1.0) * (BOXES[0] / R) ** (t[r] if isinstance(t, dict) else t)
                E[(r, d, R)] = -scale * core * (1 + box)
    return E


C38_SETS = [("EXPONENT 1", dict(c=c, q=q)) for c, q in ((1, 1), (-1, 1), (1, 2), (-1, 2), (3.8, 1), (-3.8, 1))] + [
    ("EXPONENT 1", dict(c=0.5, q=1, alternate=True)),
    ("EXPONENT 1", dict(c=1, q=1, A=8e-4, t=1.0)), ("EXPONENT 1", dict(c=1, q=1, A=1e-3, t=1.0, grow=True)),
    ("EXPONENT ABOVE 1", dict(p=1.5, c=1, q=1)), ("EXPONENT ABOVE 1", dict(p=1.5, c=-1, q=1)),
    ("EXPONENT BELOW 1", dict(p=0.85, c=1, q=1)), ("EXPONENT BELOW 1", dict(p=0.85, c=-1, q=1)),
    ("NOT DECIDED, BETWEEN BARS", dict(p=1.05, c=1, q=1)),
    ("NO LIMIT UNDER REFINEMENT", dict(B=0.005)), ("NO LIMIT UNDER REFINEMENT", dict(B=0.05)),
    ("NOT DECIDED, DRIFT NOT SEPARATED", dict(c=1, q=1, B=0.005)), (NOT_CONV, dict(c=1, q=0.3)),
    (BOX_WORD, dict(c=1, q=1, A=0.02, t=0.25)),
    (BOX_WORD, dict(c=1, q=1, A=5e-3, t={1: 2.0, 2: 2.0, 3: 1.0, 4: 1.0})),
    (BOX_WORD, dict(c=1, q=1, A=5e-3, t=1.0)), (BOX_WORD, dict(c=1, q=1, A=2e-3, t=1.0, grow=True))]
C38_CONVERGING = {"x^0.4": lambda x: x ** 0.4, "x ln(1/x)": lambda x: x * np.log(1 / x),
                  "3 x ln(1/x)": lambda x: 3 * x * np.log(1 / x), "-2x + 20x^2": lambda x: -2 * x + 20 * x ** 2,
                  "x - 6x^2": lambda x: x - 6 * x ** 2}


# ================= the controls =================
# each returns "holds" (its known answer within its bar), the numbers, and "failing_input" with "missed": the control is
# not met on that input. settle() joins the two (B2); "as_the_row_says" is a print.
INPUTS = {
    "plan": {
        "C-31": dict(seed=7801, h=0.5, R=6.0, uniform=2.0, growth=1.2, delta=0.3),
        "C-32": dict(seed=7804, d=3.0, points=20000),
        "C-33": dict(z=-1.5, grids=[(SPACING[r], R, en.UNIFORM, en.GROWTH) for r in SPACING for R in BOXES]),
        "C-35": dict(cases=[(d, R) for d in (1.0, 2.0, 4.0) for R in BOXES]),
        "C-36": dict(seed=7802, d=2.0, grid=(SPACING[1], 40.0, en.UNIFORM, en.GROWTH)),
        "C-37": dict(d=2.0, grid=(SPACING[1], 40.0, en.UNIFORM, en.GROWTH), delta=0.3, planned=PLANNED_SINGLE[1][0],
                     stop=bar("C-37: stopped at")),
        "C-38": dict(sets=C38_SETS, converging=C38_CONVERGING, sign_at=(3, 4.0, 80.0), base=dict(c=1, q=1),
                     old=C38_CONVERGING["x^0.4"], left_out=[C38_SETS[-4][1], C38_SETS[-2][1], C38_SETS[-1][1]],
                     met=1.0005, missed=1.002),
        "C-40": dict(grids=[(SPACING[1], R, en.UNIFORM, en.GROWTH) for R in BOXES], distances=DISTANCES[1]),
        "C-42": dict(cases=[(SPACING[r], R, en.UNIFORM, en.GROWTH, d, r) for r in SPACING for R in BOXES for d in DISTANCES[r]]),
        "C-43": dict(seed=7805, fields=4000, deltas=(0.1, 0.3, 0.6)),
        "C-44": dict(grids=[(SPACING[r], R, en.UNIFORM, en.GROWTH, DISTANCES[r]) for r in SPACING for R in BOXES], delta=0.3),
    },
    "toy": {                                              # the selftest's own inputs: none is a control's
        "C-31": dict(seed=31, h=0.4, R=5.0, uniform=1.6, growth=1.3, delta=0.45),
        "C-32": dict(seed=32, d=1.7, points=3000),
        "C-33": dict(z=-0.4, grids=[(0.2, 9.0, 2.0, 1.1), (0.1, 9.0, 2.0, 1.1)]),
        "C-35": dict(cases=[(1.5, 30.0), (3.0, 55.0)]),
        "C-36": dict(seed=36, d=1.6, grid=(0.2, 10.0, 2.0, 1.1)),
        "C-37": dict(d=1.6, grid=(0.2, 10.0, 2.0, 1.1), delta=0.35, planned=1500, stop=40),
        "C-38": dict(sets=[("EXPONENT 1", dict(c=0.7, q=1.2)), ("EXPONENT 1", dict(c=0.7, q=1.2, A=5e-4)),
                           ("EXPONENT ABOVE 1", dict(p=1.35, c=0.7, q=1)), ("EXPONENT BELOW 1", dict(p=0.8, c=0.6, q=1)),
                           ("NOT DECIDED, BETWEEN BARS", dict(p=0.94, c=0.7, q=1)),
                           ("NO LIMIT UNDER REFINEMENT", dict(B=0.02)),
                           ("NOT DECIDED, DRIFT NOT SEPARATED", dict(c=1.5, q=1, B=0.008)), (NOT_CONV, dict(c=0.8, q=0.25)),
                           (BOX_WORD, dict(c=0.7, q=1, A=0.03, t=0.5))],
                     converging={"0.6 x^0.5": lambda x: 0.6 * x ** 0.5, "2 x ln(1/x)": lambda x: 2 * x * np.log(1 / x)},
                     sign_at=(2, 1.0, 40.0), base=dict(c=0.7, q=1), old=lambda x: x ** 0.35,
                     left_out=[dict(c=0.7, q=1, A=0.03, t=0.5)], met=0.9992, missed=0.9985),
        "C-40": dict(grids=[(0.2, 8.0, 2.0, 1.15)], distances=(1.2, 2.0)),
        "C-42": dict(cases=[(0.2, 8.0, 2.0, 1.15, 2.0, 3), (0.2, 8.0, 2.0, 1.15, 1.6, 4)]),
        "C-43": dict(seed=43, fields=600, deltas=(0.2, 0.45)),
        "C-44": dict(grids=[(0.2, 25.0, 2.0, 1.1, (1.2, 2.0))], delta=0.45),
    }}


def load_record():
    """the stencil of record from the frozen copy (or, before the freeze, from the development copy)."""
    folder = HERE if HERE.name == "scripts_frozen" else RUN / "dev" / "record"
    if not (folder / RECORD[0]).exists():
        raise FileNotFoundError("no copy of the script of record in " + folder.name)
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    import m5_21_2b_a_instrument as rec
    if Path(rec.__file__).resolve().parent != folder.resolve():
        raise RuntimeError("the script of record was not imported from its copy")
    return rec


def control_C31(p):
    def edge_sum(g, u):
        """(H5) edge by edge, its lengths, dual lengths and radii formed here from the node positions alone."""
        def dual(x, i):
            return 0.5 * ((x[i + 1] - x[i] if i + 1 < len(x) else 0.0) + (x[i] - x[i - 1] if i else 0.0))

        r, z, total = g.rho, g.z, 0.0
        for i in range(len(r)):
            for j in range(len(z)):
                if i + 1 < len(r):
                    total += dual(z, j) / ((r[i + 1] - r[i]) * (r[i] + r[i + 1]) / 2) * (u[i + 1, j] - u[i, j]) ** 2
                if i and j + 1 < len(z):
                    total += dual(r, i) / ((z[j + 1] - z[j]) * r[i]) * (u[i, j + 1] - u[i, j]) ** 2
        return 2 * np.pi * total

    def record_energy(g, T, P, delta):
        """(H3) on an evenly spaced half-plane with the record's own d1 and branches and full 3x3 products; a check of
        _kernel_B by a second code, printed with C-31."""
        rec = load_record()
        n = np.stack([np.sin(T), 0 * T, np.cos(T)], -1)
        e2 = np.stack([-np.sin(P) * np.cos(T), np.cos(P), np.sin(P) * np.sin(T)], -1)
        M = n[..., :, None] * n[..., None, :] + delta * e2[..., :, None] * e2[..., None, :]
        J = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 0]])
        inv = np.r_[0.0, 1 / g.rho[1:]][:, None, None, None]
        E = 0.0
        for br, wt in rec.branches("sym"):
            A = [rec.d1(M, 0, g.h, br), (J @ M - M @ J) * inv, rec.d1(M, 1, g.h, br)]
            for i, j in ((0, 1), (0, 2), (1, 2)):
                E += wt * 4 * np.sum(g.wB * np.sum((A[i] @ A[j] - A[j] @ A[i]) ** 2, (-1, -2)))
        return E

    rng = np.random.default_rng(p["seed"])
    g = en.Grid(p["h"], p["R"], p["uniform"], p["growth"])
    K = en.matrix_A(g)
    sym = abs(K - K.T).max() / abs(K).max()
    form = []
    for _ in range(5):
        u = rng.normal(size=g.shape)
        want = edge_sum(g, u)
        form += [abs(u.ravel() @ (K @ u.ravel()) / want - 1), abs(en.energy_A(g, u) / want - 1)]
    T, P = rng.uniform(0, np.pi, g.shape), rng.uniform(-np.pi, np.pi, g.shape)
    _, gT, gP = en.energy_B(g, T, P, p["delta"])
    _, fT, fP = en.energy_B(g, T, P, p["delta"], adjoint_sign=-1.0)
    top, dev, bad, eps = max(abs(gT).max(), abs(gP).max()), 0.0, 0.0, 1e-5
    for X, G, F in ((T, gT, fT), (P, gP, fP)):
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                x = X[i, j]
                X[i, j] = x + eps
                a = en.energy_B(g, T, P, p["delta"])[0]
                X[i, j] = x - eps
                b = en.energy_B(g, T, P, p["delta"])[0]
                X[i, j] = x
                num = (a - b) / (2 * eps)
                dev, bad = max(dev, abs(num - G[i, j]) / top), max(bad, abs(num - F[i, j]) / top)
    even = en.Grid(p["h"], 5 * p["h"], 2 * p["h"], 1.0)
    T, P = rng.uniform(0, np.pi, even.shape), rng.uniform(-np.pi, np.pi, even.shape)
    rec = record_energy(even, T, P, p["delta"]) / en.energy_B(even, T, P, p["delta"])[0] - 1
    return {"holds": bool(max(sym, *form) <= bar("C-31: matrix, and its form against (H5)")
                          and dev <= bar("C-31: gradient of the largest entry")), "matrix_asymmetry": sym,
            "matrix_against_H5": max(form), "gradient_against_differences": dev, "record_stencil_relative": rec,
            "failing_input": {"flipped adjoint": bad, "missed": bool(bad > bar("C-31: gradient of the largest entry"))}}


def control_C32(p):
    """the derivatives of the run's own u_map, taken in 40 digits (central differences of step 1e-12, their error below
    1e-20), as the field (-u_z, u_rho)/rho against the closed two-charge field."""
    import mpmath as mp
    rng, d = np.random.default_rng(p["seed"]), p["d"]
    X = rng.uniform([1e-3 * d, -10 * d], [10 * d, 10 * d], size=(2 * p["points"], 2))
    near = bar("C-32: points off the cores, of d") * d
    keep = (np.hypot(X[:, 0], X[:, 1] + d / 2) >= near) & (np.hypot(X[:, 0], X[:, 1] - d / 2) >= near)
    rho, z = X[keep][:p["points"]].T
    a, b = z + d / 2, z - d / 2
    ra, rb = np.hypot(rho, a), np.hypot(rho, b)
    E = np.stack([rho / ra ** 3 - rho / rb ** 3, a / ra ** 3 - b / rb ** 3])     # +1 below, -1 above
    size = np.hypot(*E)
    with mp.workdps(40):
        step = mp.mpf(10) ** -12
        x, y = (np.array([mp.mpf(float(v)) for v in w], object) for w in (rho, z))
        u_rho = (en.u_map(x + step, y, "pair", d) - en.u_map(x - step, y, "pair", d)) / (2 * step)
        u_z = (en.u_map(x, y + step, "pair", d) - en.u_map(x, y - step, "pair", d)) / (2 * step)
        field = np.stack([(-u_z / x).astype(float), (u_rho / x).astype(float)])
        value = np.max(abs((en.u_map(x, y, "pair", d) - en.u_map(rho, z, "pair", d)).astype(float)))
    dev = np.hypot(*(field - E)) / size
    al = np.arctan2(rho, b) - np.arctan2(rho, a) + np.pi
    v = np.sin(al) * np.hypot(b / rb ** 2 - a / ra ** 2, -rho / rb ** 2 + rho / ra ** 2) / rho
    off = float(np.median(abs(abs(v) - size) / size))
    return {"holds": bool(dev.max() <= bar("C-32: field")), "largest": dev.max(), "points": len(rho), "u_map_in_double_off_by": value,
            "failing_input": {"angle-additive median": off, "missed": off > bar("C-32: field"),
                              "as_the_row_says": abs(off - bar("C-32: median of the failing map")) < bar("C-32: around that median")}}


def control_C33(p):
    rows, bad = [], []
    for h, R, uniform, growth in p["grids"]:
        g = en.Grid(h, R, uniform, growth)
        exact = en.u_map(g.RR, g.ZZ, "s1", -2 * p["z"])
        u0 = en.start_A(g, "s1", -2 * p["z"])
        u0[g.free] = 1.0
        away = (np.hypot(g.RR, g.ZZ - p["z"]) > bar("C-33: beyond, in spacings") * h) & g.free
        u, info = en.solve_A(g, u0)
        rows.append({"h": h, "R": R, "largest": float(np.max(abs(u - exact)[away])), "solved": info["converged"]})
        if len(bad) < 1:
            u0[g.axis & ~g.outer] = 1.0
            w, _ = en.solve_A(g, u0, held=g.outer)
            bad.append(float(np.max(abs(w - exact)[away])))
    return {"holds": all(r["largest"] <= bar("C-33: |u - cos th|") and r["solved"] for r in rows), "rows": rows,
            "failing_input": {"axis nodes left free": bad[0], "missed": bad[0] > bar("C-33: |u - cos th|")}}


def control_C35(p):
    rows = []
    for d, R in p["cases"]:
        inside = -8 * np.pi / d - en.cross_inside(d, R)
        a, b = en.t_out(d, R), en.t_out(d, R, lids=False)
        rows.append({"d": d, "R": R, "T_out": a, "deviation": abs(a - inside), "without_lids": abs(b - inside)})
    return {"holds": all(r["deviation"] <= bar("C-35: T_out") for r in rows), "rows": rows,
            "failing_input": {"lids left out": min(r["without_lids"] for r in rows),
                              "missed": any(r["without_lids"] > bar("C-35: T_out") for r in rows)}}


def control_C36(p):
    g, d = en.Grid(*p["grid"]), p["d"]
    seed = en.start_A(g, "pair", d)
    angle, rand = seed.copy(), seed.copy()
    angle[g.free] = en.u_angle_additive(g.RR, g.ZZ, d)[g.free]
    rand[g.free] = np.random.default_rng(p["seed"]).uniform(-1, 1, int(g.free.sum()))
    sols = [en.solve_A(g, u0) for u0 in (seed, angle, rand)]
    e = np.array([en.energy_A(g, u) for u, _ in sols])
    short, _ = en.solve_A(g, rand, maxiter=bar("C-36: iterations of the failing input"), restarts=1)
    bad = abs(en.energy_A(g, short) / e[0] - 1)
    return {"holds": bool(np.ptp(e) / e[0] <= bar("C-36: energies") and all(i["converged"] for _, i in sols)), "energies": e,
            "relative_range": np.ptp(e) / e[0], "failing_input": {"ten iterations": bad, "missed": bool(bad > bar("C-36: energies"))}}


def control_C37(p):
    """its bars are entries of their own in BARS, not the gate's, so that a changed gate is seen (B1)."""
    def weak_gate(hist):
        """C-37's failing input: the first evaluation (counted from 1) at which the energy's change over the last 10
        evaluations is below 1e-9 of it, or None."""
        E, k = np.array(hist)[:, 0], bar("C-37: weak gate, evaluations")
        hit = np.flatnonzero(abs(E[k:] - E[:-k]) < bar("C-37: weak gate, energy change") * abs(E[k:]))
        return int(hit[0]) + k + 1 if len(hit) else None

    g = en.Grid(*p["grid"])
    T0, P0 = en.start_B(g, "s1", p["d"], p["delta"], "flux")
    D = Descent(g, T0, P0, p["delta"], int(cap_factor_now() * p["planned"]))
    D.run(until=p["stop"])
    stopped, ratio = D.passed, D.hist[-1][1]
    why = D.run()
    T, P, E = D.kept()
    reads = core_reads(g, T, "s1", p["d"])
    sizes = []
    for A, B in ((T0, P0), (T, P)):
        _, gT, gP = en.energy_B(g, A, B, p["delta"])
        sizes.append(np.hypot(np.linalg.norm(gT[g.free]), np.linalg.norm(gP[g.free])))
    kept = float(sizes[1] / sizes[0])
    at = weak_gate(D.hist)
    there = D.hist[at - 1] if at else (np.nan, np.nan)
    small = bar("C-37: gradient over the start's")
    opening = D.hist[D.gate_at - 1][1] if D.gate_at else float("nan")
    unopened = at is not None and (D.first_open == 0 or D.first_open > at)
    return {"holds": bool(not stopped and ratio > small and why == "gate" and cores_held(reads, "s1", p["d"])
                          and opening <= small and kept <= small),
            "stopped_at": p["stop"], "stopped_refused": not stopped, "stopped_gradient_ratio": ratio, "full": why,
            "evals": D.evals, "cap": D.cap, "gate_opened_at": D.gate_at, "E": E, "energy_change": D.change,
            "not_tested": "the gate's energy clause and the length of its window: this control is met with another",
            "gradient_ratio_at_the_opening": opening,
            "kept_gradient_ratio_recomputed": kept, "core_reads": reads,
            "failing_input": {"the weak gate accepts at": at, "gradient ratio there": there[1],
                              "energy there less the gated, relative": (there[0] - E) / abs(E),
                              "the gate had opened there": not unopened, "missed": bool(unopened and there[1] > small)}}


def control_C38(p):
    def read_sets(sets, converging, sign_at, base):
        """each planted set against its word; the converging ladders against NO LIMIT; a negated value; a refused state."""
        rows = []
        for want, kw in sets:
            got = rule(planted(**kw))["word"]
            rows.append({"want": want, "got": got, "ok": got == want, "set": str(kw)})
        for name, f in converging.items():
            got = rule(planted(corr=f))["word"]
            rows.append({"want": "not NO LIMIT", "got": got, "ok": got != "NO LIMIT UNDER REFINEMENT", "set": name})
        E = planted(**base)
        E[sign_at] *= -1
        rows.append({"want": "SIGN CHANGES", "got": rule(E)["word"], "set": "one value negated"})
        rows.append({"want": "NOT READ", "got": rule(planted(**base), ["one state's gate refused"])["word"], "set": "refused"})
        for r in rows[-2:]:
            r["ok"] = r["got"] == r["want"]
        return rows

    rows = read_sets(p["sets"], p["converging"], p["sign_at"], p["base"])
    old = rule(planted(corr=p["old"]), old_no_limit=True)["word"]
    left = [rule(planted(**kw), box_step=False)["word"] for kw in p["left_out"]]
    met, miss = (constant_word(rule(planted(**p["base"], scale=f)), -1.0)["word"] for f in (p["met"], p["missed"]))
    return {"holds": all(r["ok"] for r in rows) 
            and met == bar("C-38: constant met") and miss == bar("C-38: constant not met"), "rows": rows,
            "constant": [met, miss],
            "failing_input": {"first NO LIMIT clause on a converging ladder": old, "box step left out": left,
                              "missed": old == bar("C-38: word of that clause") and all(w != BOX_WORD for w in left),
                              "as_the_row_says": all(w == bar("C-38: word with the box step left out") for w in left)}}


def control_C40(p):
    rows = []
    for spec in p["grids"]:
        for d in p["distances"]:
            e = {}
            for shift in (0.0, spec[0] / 2):
                g = en.Grid(*spec, shift_z=shift)
                for kind in ("s1", "s2"):
                    if shift:                             # the core falls between two nodes: no node is held at 0
                        u0 = en.u_map(g.RR, g.ZZ, kind, d)
                        u0[g.axis] = np.sign(u0[g.axis])
                    else:
                        u0 = en.start_A(g, kind, d)
                    u, info = en.solve_A(g, u0)
                    e[(shift, kind)] = en.energy_A(g, u) if info["converged"] else np.nan
            a, b = ((e[(s, "s2")] / e[(s, "s1")] - 1) for s in (0.0, spec[0] / 2))
            rows.append({"R": spec[1], "d": d, "relative": abs(a), "shifted": abs(b)})
    return {"holds": all(r["relative"] <= bar("C-40: singles of arm A") for r in rows), "rows": rows,
            "failing_input": {"lattice shifted by h/2": min(r["shifted"] for r in rows),
                              "missed": any(r["shifted"] > bar("C-40: singles of arm A") for r in rows)}}


def control_C42(p):
    """the starts' half of C-42; the unwound state's half is read when its record arrives (unwound_read)."""
    rows = []
    for h, R, uniform, growth, d, rung in p["cases"]:
        g = en.Grid(h, R, uniform, growth)
        for kind in ("pair", "s1", "s2"):
            T, _ = en.start_B(g, kind, d, en.DELTA, "closed" if rung == 4 else "flux")
            reads = core_reads(g, T, kind, d)
            rows.append({"h": h, "R": R, "d": d, "kind": kind, "reads": reads, "ok": cores_held(reads, kind, d)})
    return {"holds": all(r["ok"] for r in rows), "rows": rows, "failing_input": {"see": "the unwound state", "missed": None}}


def unwound_read(item):
    """0 carried on both paths of both cores; the read without the carried lift gives +1 and -1 there."""
    if not item or item["status"] != "ended":
        return {"holds": False, "why": "the unwound state has no record", "failing_input": {"missed": False}}
    a, b = np.array(item["core_reads"]), np.array(item["core_reads_not_carried"])
    return {"holds": bool(np.all(abs(a) < bar("core read: flux"))), "carried": a, "not_carried": b, "E": item["E"], "evals": item["evals"],
            "failing_input": {"lift not carried": b, "missed": bool(np.all(abs(abs(b) - 1) < bar("core read: flux")))}}


def control_C43(p):
    rng, rows = np.random.default_rng(p["seed"]), []
    n = p["fields"]
    X = [rng.uniform(0, np.pi, n), rng.uniform(-np.pi, np.pi, n)] + list(rng.normal(size=(4, n))) + [rng.uniform(0.3, 3, n)]
    for delta in p["deltas"]:
        a, b, c = en.density_H3(*X, delta), en.density_H10(*X, delta), en.density_H10(*X, delta, swapped=True)
        rows.append({"delta": delta, "largest": np.max(abs(b / a - 1)), "swapped_median": np.median(abs(c / a - 1)),
                     "swapped_largest": np.max(abs(c / a - 1))})
    return {"holds": all(r["largest"] <= bar("C-43: densities") for r in rows), "rows": rows,
            "failing_input": {"coefficients swapped": min(r["swapped_median"] for r in rows),
                              "missed": any(r["swapped_largest"] > bar("C-43: densities") for r in rows)}}


def control_C44(p):
    def _stokes(S, r, z, R):
        """largest |s_rr + s_zz - s_r/r| over the sum of its terms and |grad s|/R, by fourth-order differences."""
        e = R / 200
        f = {k: S(r + k * e, z) for k in (-2, -1, 0, 1, 2)}
        q = {k: S(r, z + k * e) for k in (-2, -1, 1, 2)}
        q[0] = f[0]

        def second(v):
            return (-v[2] + 16 * v[1] - 30 * v[0] + 16 * v[-1] - v[-2]) / (12 * e * e)

        def first(v):
            return (-v[2] + 8 * v[1] - 8 * v[-1] + v[-2]) / (12 * e)

        a, b, c = second(f), second(q), first(f) / r
        return float(np.max(abs(a + b - c) / (abs(a) + abs(b) + abs(c) + np.hypot(first(f), first(q)) / R)))

    delta, rows = p["delta"], []
    top = en.s_of(np.pi, delta)
    for h, R, uniform, growth, distances in p["grids"]:
        g = en.Grid(h, R, uniform, growth)
        rho, z = g.RR[g.outer], g.ZZ[g.outer]
        off = rho > bar("C-44: residual read beyond, of R") * R
        for d in distances:
            for kind in ("pair", "s1", "s2"):
                row = {"h": h, "R": R, "d": d, "kind": kind}
                held = en.start_B(g, kind, d, delta, "flux")[0][g.outer]      # the nodes as the run holds them
                want = top * (1 - en.u_map(rho, z, kind, d)) / 2
                row["map"] = float(np.max(abs(en.s_of(held, delta) - want)) / top)
                row["map_arccos"] = float(np.max(abs(en.s_of(np.arccos(np.clip(1 - 2 * want / top, -1, 1)), delta) - want)) / top)
                for name, F in (("stokes", lambda u: en.theta_closed(u, delta)),
                                ("stokes_arccos", lambda u: np.arccos(np.clip(u, -1, 1)))):
                    row[name] = _stokes(lambda a, b: en.s_of(F(en.u_map(a, b, kind, d)), delta), rho[off], z[off], R)
                rows.append(row)
    return {"holds": all(r["map"] <= bar("C-44: map") and r["stokes"] <= bar("C-44: Stokes residual") for r in rows),
            "largest": {k: max(r[k] for r in rows) for k in ("map", "stokes")}, "rows": rows,
            "failing_input": {"arccos u, map": min(r["map_arccos"] for r in rows),
                              "arccos u, residual": min(r["stokes_arccos"] for r in rows),
                              "missed": any(r["map_arccos"] > bar("C-44: map") or r["stokes_arccos"] > bar("C-44: Stokes residual")
                                            for r in rows)}}


CONTROLS = {"C-31": control_C31, "C-32": control_C32, "C-33": control_C33, "C-35": control_C35, "C-36": control_C36,
            "C-37": control_C37, "C-38": control_C38, "C-40": control_C40, "C-42": control_C42, "C-43": control_C43,
            "C-44": control_C44}
# what stops when a control is not met (section 11's run rule): the groups of states whose word it guards. C-36 and
# C-40 guard C-34 and, through C-34, which guards the reader, every word.
UNWOUND_CONTROL, POOL_CONTROLS = "C-42_unwound", ("C-34", "C-39", "C-41")
GUARDS = {n: ("B", "S2", "C39", "A34") for n in ("C-31", "C-32", "C-33", "C-35", "C-36", "C-38", "C-40")}
GUARDS.update({"C-37": ("B", "S2", "C39"), "C-42": ("B", "S2", "C39"), UNWOUND_CONTROL: ("B", "S2", "C39"), "C-43": ("B", "S2"), "C-44": ("B", "S2")})


def control_item(name):
    return item_path("control_" + name)


def settle(got, deferred=False):
    """B2: the known answer holds and the control is not met on its failing input. deferred: C-42's starts, whose
    failing input is read on the unwound state."""
    shown = got.get("failing_input", {}).get("missed")
    return bool(got["holds"] and (shown or (deferred and shown is None)))


def control_record(name):
    return read_json(control_item(name)) or {"id": name, "tries": [], "met": False}


def misses(rec):
    return sum(not t["met"] for t in rec["tries"])


def tries_allowed(name):
    return bar("tries of C-41") if name == "C-41" else bar("tries")


def spent(name, rec):
    return misses(rec) >= tries_allowed(name)


def may_try(name, rec):
    """the first try; or, after a miss, a next one while there is one left and the control's own function was changed
    since (freeze_control_fix), or its try ended in a fault that section 11's fix removed."""
    if not rec["tries"]:
        return True
    last = rec["tries"][-1]
    since = [m for m in freezes().values() if m["when"] > last["when"]]
    return not spent(name, rec) and any(m.get("control") == name or ("traceback" in last and m["kind"] == "code fault fix")
                                        for m in since)


def control_met(name):
    """met in its last try, under an identity that stands."""
    rec = control_record(name)
    return bool(rec["met"] and rec["tries"][-1]["identity"] in accepted_identities())


def add_try(name, got):
    """counts a try; a control that was met and is met again keeps one entry."""
    rec = control_record(name)
    got = dict(got, met=settle(got, name == "C-42"), identity=frozen_identity(), when=time.time())
    if got["met"] and rec["met"]:
        rec["tries"][-1] = got
    else:
        rec["tries"].append(got)
    rec["met"] = got["met"]
    write_json(control_item(name), rec)
    say("control", name, "met" if rec["met"] else "NOT MET", "tries", len(rec["tries"]), "failing input:",
        json.dumps(got.get("failing_input"), default=_plain))
    return rec


def run_control(name, inputs):
    """one counted try where one is due; a control that was met under an identity that stands is not run again."""
    rec = control_record(name)
    if control_met(name) or not (rec["met"] or may_try(name, rec)):
        return rec
    t0 = time.time()
    try:
        got = CONTROLS[name](inputs[name])
    except Exception:
        got = {"holds": False, "traceback": traceback.format_exc()}
    rec = add_try(name, dict(got, seconds=time.time() - t0))
    if "traceback" in got and not spent(name, rec):       # a last try that ends so is a miss like another
        raise ControlFault(name, got["traceback"])
    return rec


def judged(name, read, instead):
    """a control formed outside the serial part: its own function run, a traceback counted as a try and a code fault.
    Where no try is due the record stands and a traceback gives `instead`."""
    rec = control_record(name)
    due = rec["met"] or may_try(name, rec)
    try:
        return read()
    except Exception:
        text = traceback.format_exc()
        if due and not spent(name, add_try(name, {"holds": False, "traceback": text})):
            raise ControlFault(name, text)
        return instead


def cap_factor_now():
    """the cap's factor after the cut order; before it, the plan's."""
    t = read_json(RUN / "items" / "timing.json")
    return t["cut"]["cap_factor"] if t else CAP_FACTOR


def judge_unwound(s):
    """C-42's second half, read from the finished unwound state."""
    it, rec = finished(s), control_record(UNWOUND_CONTROL)
    if it and not control_met(UNWOUND_CONTROL) and (rec["met"] or may_try(UNWOUND_CONTROL, rec)):
        got = judged(UNWOUND_CONTROL, lambda: unwound_read(it), None)
        rec = add_try(UNWOUND_CONTROL, got) if got else control_record(UNWOUND_CONTROL)
    return rec


# ================= the timing unit, the projection, the cut order (A9) =================
def timing_load(h, R, uniform, growth, flag):
    """the second process: the same descent, until its flag file goes or the first process is gone."""
    parent = os.getppid()
    D = _timing_descent(h, R, uniform, growth)
    D.run(until=5)
    Path(flag + ".ready").touch()
    D.run(stop=lambda: "enough" if os.getppid() != parent or not Path(flag).exists() else None)


def _timing_descent(h, R, uniform, growth):
    g = en.Grid(h, R, uniform, growth)
    T, P = en.start_B(g, "s1", _timing_distance(h), en.DELTA, "flux")
    return Descent(g, T, P, en.DELTA, 10 ** 9, gated=False)


def _timing_distance(h):
    return 1.0 if (0.5 / h) == round(0.5 / h) else 2 * h


def timing_unit(grids, seconds=6.0):
    """seconds per node-evaluation of a descent on a single core (optimizer included, its memory full) and per
    node-product of arm A's solve, on each rung, alone and with a second process beside it."""
    out = {}
    for rung, spec in grids.items():
        g = en.Grid(*spec)
        row = {"nodes": g.N}

        def rate_B():
            D = _timing_descent(*spec)
            D.run(until=3 * PAIRS)
            t0, n0 = time.time(), D.evals
            while time.time() - t0 < seconds:
                D.run(until=D.evals + 5)
            return (time.time() - t0) / ((D.evals - n0) * g.N)

        def rate_A():
            u0 = en.start_A(g, "s1", _timing_distance(g.h))
            u0[g.free] = 1.0
            t0 = time.time()
            _, info = en.solve_A(g, u0, maxiter=300, restarts=1)
            return (time.time() - t0) / info["node_products"]

        row["B_alone"], row["A_alone"] = rate_B(), rate_A()
        flag = RUN / "cache" / ("timing_%d_%d" % (os.getpid(), rung))
        flag.touch()
        other = subprocess.Popen([sys.executable, "-I", "-B", __file__, "--timing-load", *map(str, spec), str(flag),
                                  "--run", str(RUN)])
        ready = Path(str(flag) + ".ready")
        while not ready.exists() and other.poll() is None:
            time.sleep(0.05)
        row["B_second"], row["A_second"] = rate_B(), rate_A()
        row["second_ran"] = other.poll() is None
        flag.unlink()
        other.wait()
        ready.unlink(missing_ok=True)
        out[rung] = row
    return out


def schedule(costs, slots=SLOTS):
    """the end of a pool that starts the costs in their order on the next free slot."""
    heap = [0.0] * slots
    for c in costs:
        heapq.heappush(heap, heapq.heappop(heap) + c)
    return max(heap)


def projection(rates, factor, c39_rungs=(2, 3)):
    """hours: A9's sizes at the rate with a second process beside, raised by half for a full pool. factor None is the
    planned run. The pool is given for A9's longest first and for section 11's launch order; the larger counts."""
    costs = []
    for s in state_list(c39_rungs):
        rung = max(s["rung"], 1)
        if s["arm"] == "A":
            costs.append(nodes_of(s) * 3600 * rates[rung]["A_second"])     # more products than any solve at plan time
        else:
            evals = s["planned"] if factor is None else cap_of(s, factor)
            costs.append(evals * nodes_of(s) * rates[rung]["B_second"])
    h = [c * FULL_POOL / 3600 for c in costs]
    other = OTHER_CONTROLS[0 if factor is None else 1] * max(r["B_second"] for r in rates.values()) / 3600
    return {"serial": other, "longest_first": schedule(sorted(h, reverse=True)), "launch_order": schedule(h),
            "longest_state": max(h), "mean": sum(h) / SLOTS,
            "pool": max(schedule(sorted(h, reverse=True)), schedule(h))}


def cut_order(project):
    """A9: while the projection at the caps passes 30 hours, (1) every cap to twice the planned count, (2) C-39 to
    rung 2, only if the pool and not the longest state sets the projection. Under 48 hours the run starts.
    project(factor, c39_rungs) gives {"serial", "pool", "longest_state"}."""
    def total(p):
        return p["serial"] + max(p["pool"], p["longest_state"])

    factor, rungs, taken, steps = CAP_FACTOR, (2, 3), [], []
    now = project(factor, rungs)
    steps.append(("none", total(now)))
    if total(now) > TRIGGER_H:
        factor = CAP_FACTOR_CUT
        taken.append("(1) every evaluation cap to twice its planned count")
        now = project(factor, rungs)
        steps.append(("(1)", total(now)))
    if total(now) > TRIGGER_H and now["pool"] > now["longest_state"] * (1 + 1e-9):
        rungs = (2,)
        taken.append("(2) C-39 to rung 2")
        now = project(factor, rungs)
        steps.append(("(2)", total(now)))
    return {"cap_factor": factor, "c39_rungs": list(rungs), "taken": taken, "hours_at_the_caps": total(now), "steps": steps,
            "start": total(now) < LIMIT_H}


def time_and_project(grids):
    rates = timing_unit(grids)
    out = {"rates": rates, "planned": projection(rates, None), "caps": projection(rates, CAP_FACTOR),
           "cut": cut_order(lambda f, c: projection(rates, f, c))}
    return out


# ================= the freeze =================
def frozen_identity():
    rec = read_json(RUN / "scripts_frozen" / "identity.json")
    return rec["identity"] if rec else None


def freeze(source, record, note=None, control=None):
    """copies and hashes the scripts. After the first freeze: with a note the one fix of section 11, once; with a control
    the fix between two of its tries. Every earlier copy is kept."""
    target = RUN / "scripts_frozen"
    before = read_json(target / "identity.json")
    kind = "first"
    if before:
        if not take_lock():
            raise SystemExit("refused: a driver runs")
        LOCK.pop().close()
        if control:
            kind = "control fix"
            compared = freeze_control_fix(source, record, target, control)
        elif not note:
            raise SystemExit("refused: a freeze exists; --again NOTE or --control-fix C-NN")
        elif any(m["kind"] == "code fault fix" for m in freezes().values()):
            raise SystemExit("refused: the one fix of section 11 was made")
        elif all(sha((record if n in RECORD else source) / n) == sha(target / n) for n in OWN + RECORD):
            raise SystemExit("refused: nothing was changed")
        else:
            kind = "code fault fix"
        n = 1 + len(list(RUN.glob("scripts_frozen_*")))
        target.rename(RUN / ("scripts_frozen_%d" % n))
        folder, marks = "scripts_frozen_%d" % n, ["ALL_DONE", "CHECKS_NOT_MET"] if control else ["CODE_FAULT"]
        if control and (RUN / "CODE_FAULT").exists():
            text = (RUN / "CODE_FAULT").read_text()
            if text.split("\n")[0] == FAULT_OF + control:  # the fault that this control's own traceback wrote, no other
                marks.append("CODE_FAULT")
                compared["code_fault_cleared"] = text
        for mark in marks:
            if (RUN / mark).exists():
                (RUN / mark).rename(RUN / ("%s_before_freeze_%d" % (mark, n + 1)))
    elif control or note:
        raise SystemExit("refused: there is no first freeze")
    target.mkdir(parents=True)
    for name in OWN:
        shutil.copyfile(source / name, target / name)
    for name in RECORD:
        shutil.copyfile(record / name, target / name)
    ident, lines = identity_of(target)
    write_json(target / "identity.json", {"identity": ident, "files": lines, "kind": kind, "control": control, "note": note,
                                          "previous": before["identity"] if before else None,
                                          "previous_folder": folder if before else None, "when": time.time()})
    if control:
        tries = len(control_record(control)["tries"])
        write_json(RUN / "tries" / ("%s_before_try_%d.json" % (control, tries + 1)),
                   dict(compared, **{"from": before["identity"], "to": ident, "when": time.time()}))
    say("freeze:", kind, control or "", "identity", ident, "note:", note)
    return ident


def function_of(control):
    """the one function that is a control's own."""
    pool = {"C-34": read_C34, "C-39": read_C39, UNWOUND_CONTROL: unwound_read}
    return {**CONTROLS, **pool}[control].__name__


def outside_function(text, name):
    """the text with the one top-level function of that name, found in the parsed source, cut out."""
    nodes = [q for q in ast.parse(text).body if isinstance(q, ast.FunctionDef) and q.name == name]
    if len(nodes) != 1 or nodes[0].decorator_list:
        raise SystemExit("refused: %s is not one plain function" % name)
    lines = text.splitlines(keepends=True)
    return "".join(lines[:nodes[0].lineno - 1] + ["<%s>\n" % name] + lines[nodes[0].end_lineno:])


def judgements(text, name):
    """what a control's function compares and the bars it reads: every comparison and every bar() call in it, as parsed,
    and any binding of the table's names. A fix that changes one of them is refused: a bar could change that way."""
    node = next(q for q in ast.parse(text).body if isinstance(q, ast.FunctionDef) and q.name == name)
    out = []
    for q in ast.walk(node):
        if isinstance(q, ast.Compare) or (isinstance(q, ast.Call) and isinstance(q.func, ast.Name) and q.func.id.startswith("bar")):
            out.append(ast.dump(q))
        elif isinstance(q, ast.Name) and isinstance(q.ctx, ast.Store) and q.id in ("BARS", "bar", "bar_C39"):
            out.append("binds " + q.id)
        elif isinstance(q, ast.Global):
            out.append("global " + " ".join(q.names))
    return sorted(out)


def freeze_control_fix(source, record, frozen, control):
    """refuses unless a next try is left and the new files are the frozen ones outside the control's own function."""
    if control not in (set(CONTROLS) | {"C-34", "C-39", UNWOUND_CONTROL}):
        raise SystemExit("refused: %s has no further try or no function of its own" % control)
    rec = control_record(control)
    if not rec["tries"] or rec["met"] or spent(control, rec):
        raise SystemExit("refused: %s was not tried, was met, or has no try left" % control)
    name, me = function_of(control), "m5_78_run.py"
    other = [n for n in OWN + RECORD if n != me and sha((record if n in RECORD else source) / n) != sha(frozen / n)]
    if identity_of(frozen)[0] != read_json(frozen / "identity.json")["identity"]:
        raise SystemExit("refused: the frozen copy itself was changed")
    old, new = (frozen / me).read_text(), (source / me).read_text()
    diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "before", "after", lineterm=""))
    if other or outside_function(old, name) != outside_function(new, name):
        raise SystemExit("refused: more than %s differs %s\n%s" % (name, other, "\n".join(diff[:60])))
    if not diff:
        raise SystemExit("refused: nothing was changed")
    if judgements(old, name) != judgements(new, name):
        raise SystemExit("refused: a comparison or a bar inside %s differs\n%s" % (name, "\n".join(diff[:60])))
    return {"control": control, "comparisons_and_bars_inside_identical": True, "function": name, "identical_outside_the_function": True, "other_files_identical": True, "diff": diff}


REPRODUCED = ("status", "E", "E_start", "evals", "gradient_ratio", "gate", "core_reads", "solve", "nodes")


def reproduce_one(s, factor):
    """a finished state again; the same to the last digit of its energy, its evaluations and its gate or solve."""
    old, new = read_json(item_path(s["id"])), run_state(dict(s, id=s["id"] + "_again"), factor)
    a, b = ({k: plain(x.get(k)) for k in REPRODUCED} for x in (old, new))
    return {"state": s["id"], "from": old["identity"], "first": a, "second": b, "same": json.dumps(a) == json.dumps(b)}


def reproduce(sids):
    """section 11's fix: the states named, or the first records stay refused."""
    states, factor = run_states()
    rows = [reproduce_one(s, factor) for s in states if s["id"] in sids]
    write_json(item_path("reproduction"), {"to": frozen_identity(), "states": rows, "same": all(q["same"] for q in rows)})
    for q in rows:
        say("reproduction of", q["state"], "the same" if q["same"] else "DIFFERS", q["first"], q["second"])
    return 0


def states_to_reproduce(records):
    """from [(spec, record)]: the cheapest finished gated state of arm B, of the ladder when it has one, and the cheapest
    solved state of arm A. A state with no gate (C-42's) shows nothing about the gate and is not taken."""
    def cost(q):
        return q[1].get("evals", 1) * q[1]["nodes"]

    gated = [q for q in records if q[0]["arm"] == "B" and q[0]["gated"] and q[1]["status"] == "gate"]
    arm_B = [q for q in gated if q[0]["group"] == "B"] or gated
    arm_A = [q for q in records if q[0]["arm"] == "A" and q[1]["status"] in ("solved", "gate")]
    return [min(q, key=cost)[0]["id"] for q in (arm_B, arm_A) if q]


def prepare_records(states):
    """before a start uses what is there: after section 11's fix a gated state of arm B and a state of arm A are
    reproduced first; an arm with none to reproduce has its records and saves of the refused identity set aside, never
    those of a standing one; then every finished record and every save is checked. Raises Refused."""
    good, waiting = identity_chain()
    if waiting and not read_json(item_path("reproduction")):
        old = [(s, it) for s in states for it in [read_json(item_path(s["id"]))]
               if it and it["status"] in DONE and it["identity"] not in good]
        sids = states_to_reproduce(old)
        arms = {s["arm"] for s in states if s["id"] in sids}
        for s in states:
            if s["arm"] in arms:
                continue
            item, save = item_path(s["id"]), field_path(s["id"], ".resume")
            it = read_json(item)
            if it and it["identity"] not in good:
                say("set aside, written before the fix:", item.name)
                item.rename(item.with_name(item.name + ".refused"))
            if save.exists() and save_identity(save) not in good:
                say("set aside, written before the fix:", save.name)
                save.rename(save.with_name(save.name + ".refused"))
        if sids:
            say("after the fix: reproducing", sids)
            if child("--reproduce", *sids).wait():
                raise Refused("the reproduction of %s ended with an error" % sids)
    rep = read_json(item_path("reproduction"))
    if rep and not rep["same"]:
        raise Refused("%s not reproduced after the fix: the go stops" % [q["state"] for q in rep["states"] if not q["same"]])
    for s in states:
        load_item(s)
        p = field_path(s["id"], ".resume")
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                check_tag(str(z["tag"]), tag_of(s), p.name)


def save_identity(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(str(z["tag"]))["identity"]


def check_frozen(source=None):
    """the reasons to refuse; empty when the frozen scripts, and their sources, are those that were hashed."""
    rec = read_json(RUN / "scripts_frozen" / "identity.json")
    if not rec:
        return ["no freeze"]
    why = []
    if HERE != (RUN / "scripts_frozen").resolve():
        why.append("this is not the frozen copy")
    for line in rec["files"]:
        digest, name = line.split("  ")
        for folder in [RUN / "scripts_frozen"] + ([source] if source else []):
            if not (folder / name).exists() or sha(folder / name) != digest:
                why.append("%s changed after the freeze (%s)" % (name, folder.name))
    if identity_of(RUN / "scripts_frozen")[0] != rec["identity"]:
        why.append("the identity differs")
    return why


# ================= the pool, the serial part, the driver =================
def cap_epoch():
    return float((RUN / "cap_epoch.txt").read_text().split()[0])


def epochs_refused():
    try:
        go, cap = float((RUN / "go_epoch.txt").read_text().split()[0]), cap_epoch()
    except (OSError, ValueError, IndexError):
        return ["go_epoch.txt or cap_epoch.txt is missing or cannot be read"]
    return [] if 0 < go < cap else ["cap_epoch.txt is not after go_epoch.txt"]


def stop_word():
    if (RUN / "STOP").exists():
        return "stopped"
    if time.time() >= cap_epoch():
        return "wall cap"
    return None


def run_pool(names, launch, collect, slots=SLOTS, poll=0.5, stop=stop_word):
    """starts the names in order, at most `slots` at once. collect(name, exit code) returns None or a reason to stop;
    after a reason, or a word of stop(), nothing more is started and the running ones, told by the STOP file, save
    and end. Returns (the reason, its name) and the largest number that ran at once."""
    waiting, running, reason, most = list(names), {}, None, 0
    while waiting or running:
        if reason is None and stop():
            reason = (stop(), None)
        while waiting and reason is None and len(running) < slots:
            name = waiting.pop(0)
            running[name] = launch(name)
        most = max(most, len(running))
        for name, proc in list(running.items()):
            if proc.poll() is not None:
                del running[name]
                why = collect(name, proc.returncode)
                if why and (reason is None or reason[1] is None):
                    reason = (why, name)
                    (RUN / "STOP").touch()
        if reason and not running:
            break
        time.sleep(poll)
    return reason, most


def child(*args):
    return subprocess.Popen([sys.executable, "-I", "-B", str(RUN / "scripts_frozen" / "m5_78_run.py"), *args, "--run", str(RUN)])


def profile():
    """'plan' in the run folder; 'toy' only in a folder that carries the selftest's mark."""
    return "toy" if (RUN / "TOY_PROFILE").exists() else "plan"


def timing_grids():
    if profile() == "toy":
        return {r: (1 / k, 8.0, 2.0, 1.15) for r, k in ((1, 4), (2, 5), (3, 6), (4, 8))}
    return {r: (SPACING[r], BOXES[1], en.UNIFORM, en.GROWTH) for r in SPACING}


def run_states():
    """the pool's states under the cuts that were taken; the selftest's rehearsal plants every energy but one."""
    cut = read_json(RUN / "items" / "timing.json")["cut"]
    states = state_list(tuple(cut["c39_rungs"]))
    if profile() == "toy":
        plant = read_json(RUN / "TOY_PROFILE")
        for s in states:
            if s["group"] != "C42":
                s["planted"] = plant[s["id"]]
            else:
                s.update(h=1 / 6, R=9.0, uniform=2.0, growth=1.15, d=4 / 6)
    return states, cut["cap_factor"]


def serial():
    """C-41's first listing, the timing unit, the projection, the cut order, the controls other than C-34 and C-39."""
    p = RUN / "items" / "listing_first.json"
    if not p.exists():
        write_json(p, {"identity": frozen_identity(), "files": listing(record_folder())})
    if not (RUN / "items" / "timing.json").exists():
        got = dict(time_and_project(timing_grids()), identity=frozen_identity())
        write_json(RUN / "items" / "timing.json", got)
        say("projection, hours:", json.dumps({k: got[k] for k in ("planned", "caps", "cut")}))
    if not read_json(RUN / "items" / "timing.json")["cut"]["start"]:
        write_json(RUN / "NO_START", read_json(RUN / "items" / "timing.json"))
        return
    for name in CONTROLS:
        run_control(name, INPUTS[profile()])


def child_done(name, *args):
    """a serial or final process with its pid file, waited for."""
    proc = child(*args)
    p = RUN / "states" / (name + ".pid")
    p.parent.mkdir(exist_ok=True)
    p.write_text(str(proc.pid))
    code = proc.wait()
    p.unlink(missing_ok=True)
    return code


def fault(text, control=None):
    """CODE_FAULT; its first line names the control whose own traceback wrote it, if one did."""
    if not (RUN / "CODE_FAULT").exists():
        (RUN / "CODE_FAULT").write_text((FAULT_OF + control if control else "the run's code") + "\n" + text)
    say("CODE FAULT\n" + text)
    return 1


def alive(pid):
    r = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
    return "m5_78_run.py" in r.stdout


LOCK = []


def take_lock():
    """one driver at a time: a lock held by this process until it ends, whatever way it ends."""
    f = open(RUN / "driver.lock", "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return False
    LOCK.append(f)
    return True


def reasons_to_refuse():
    why = check_frozen(record_folder() if profile() == "plan" else None) + epochs_refused()
    why += ["%s exists" % n for n in ("CODE_FAULT", "NO_START", "ALL_DONE") if (RUN / n).exists()]
    for p in [RUN / "driver_pid.txt"] + sorted((RUN / "states").glob("*.pid")):
        if p.exists() and int(p.read_text()) != os.getpid() and alive(int(p.read_text())):
            why.append("a process of an earlier start still runs (%s)" % p.name)
    return why


def outcome(name, code):
    """how a state's process ended: (None, "") with a finished or stopped record; ("interrupted", ...) when a signal ended
    it with no finished record and no traceback: a new start under the same identity goes on from its save;
    ("fault", ...) otherwise."""
    it = read_json(item_path(name))
    if it and it["status"] in DONE:
        return None, ""
    if it and it["status"] == "fault" and it["identity"] == frozen_identity() and code >= 0:
        return "fault", "%s ended with code %s\n%s" % (name, code, it["traceback"])
    if code < 0:
        return "interrupted", "%s was ended by signal %d; %s" % (
            name, -code, "a save is there" if field_path(name, ".resume").exists() else "no save, it starts again")
    if code or not it:
        return "fault", "%s ended with code %s and no record; its output is in the driver's log" % (name, code)
    return None, ""


def interrupted_end(what):
    """no fault: the mark, the log, and the exit code of a driver that may be started again as it is."""
    write_json(RUN / "INTERRUPTED", what)
    say("INTERRUPTED:", what, "| a new start under the same identity runs what is missing")
    return 4


def driver(stands=()):
    """the run from the freeze to the words; started again, it runs only what is missing. A control that was not met has
    its next try at the start after its own fix (--freeze --control-fix)."""
    why = ["another driver holds the lock"] if not take_lock() else reasons_to_refuse()
    if why:
        say("REFUSED:", "; ".join(why))
        return 2
    (RUN / "driver_pid.txt").write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM, lambda *_: (RUN / "STOP").touch())
    for n in ("STOP", "CHECKS_NOT_MET", "INTERRUPTED"):
        (RUN / n).unlink(missing_ok=True)
    say("driver", os.getpid(), "identity", frozen_identity())
    try:
        if (RUN / "items" / "timing.json").exists():
            prepare_records(run_states()[0])
        if not (RUN / "SERIAL_DONE").exists() or not all(control_met(n) for n in CONTROLS):
            code = child_done("serial", "--serial")
            if code < 0:
                return interrupted_end(["the serial part was ended by signal %d" % -code])
            if code:
                return fault("the serial part ended with code %d; its traceback is in the driver's log and its record" % code)
            if (RUN / "NO_START").exists():
                say("NO START: the projection at the caps is 48 hours or more after the cuts")
                return 0
        states, _ = run_states()
        missed = [n for n in CONTROLS if not control_met(n)]
        unwound = judge_unwound(states[0])
        if unwound["tries"] and not control_met(UNWOUND_CONTROL):
            missed.append(UNWOUND_CONTROL)
        waiting = [s for s in states if not finished(s)]
    except Refused as e:
        say("REFUSED:", e)
        return 2
    if missed:
        rows = {n: control_record(n) for n in missed}
        write_json(RUN / "CHECKS_NOT_MET", {"controls": missed, "tries": {n: len(q["tries"]) for n, q in rows.items()}})
        settled = [n for n in missed if n in stands or spent(n, rows[n])]
        say("CONTROLS NOT MET:", missed, "standing:", settled)
        if len(settled) < len(missed):
            return 3                                      # its fix, or --not-met-stands, then a new start
    blocked = {g for n in missed for g in GUARDS[n]}
    (RUN / "SERIAL_DONE").touch()
    names = [s["id"] for s in waiting if s["group"] not in blocked]
    say("pool:", len(names), "states to run, groups not run:", sorted(blocked))
    (RUN / "states").mkdir(exist_ok=True)

    cut_off = []

    def launch(name):
        proc = child("--state", name)
        (RUN / "states" / (name + ".pid")).write_text(str(proc.pid))
        return proc

    def collect(name, code):
        (RUN / "states" / (name + ".pid")).unlink(missing_ok=True)
        kind, text = outcome(name, code)
        if kind == "fault":
            return "fault: " + text
        if kind == "interrupted":
            cut_off.append(text)
            say("INTERRUPTED:", text)
            return None
        it = read_json(item_path(name))
        say("state", name, it["status"], "evals", it.get("evals"), "of", it.get("cap"), "read" if it["read"] else "NOT READ")
        if name == states[0]["id"] and it["status"] in DONE and not judge_unwound(states[0])["met"]:
            return "control C-42 not met: the unwound state"
        return None

    reason, most = run_pool(names, launch, collect, slots=SLOTS if profile() == "plan" else 4)
    say("the pool ended:", reason, "at most", most, "at once")
    if reason and reason[0].startswith("fault"):
        return fault(reason[0])
    if reason and reason[0].startswith("control"):
        write_json(RUN / "CHECKS_NOT_MET", {"controls": [UNWOUND_CONTROL], "why": reason[0]})
        return 3
    if reason and reason[0] == "stopped":
        say("stopped by the STOP file; a new start goes on from the saves")
        return 0
    if cut_off and reason is None:
        return interrupted_end(cut_off)
    code = child_done("final", "--final")
    if code < 0:
        return interrupted_end(["the final process was ended by signal %d" % -code])
    return fault("the final process ended with code %d" % code) if code else 0


# ================= the final process =================
def interactions(items, group, coefficient, one_single, use="E"):
    """(H7) for every rung, distance and box of a group from the records; and what was not read."""
    E, refused = {}, []
    rungs = sorted({i["spec"]["rung"] for i in items.values() if i["spec"]["group"] == group}) if group == "C39" else (1, 2, 3, 4)
    for r in rungs:
        for d in DISTANCES[r]:
            for R in BOXES:
                names = [sid_of(group, r, k, d, R) for k in (("pair", "s1") if one_single else ("pair", "s1", "s2"))]
                rec = [items.get(n) for n in names]
                gone = [n for n, i in zip(names, rec) if not i or not i["read"]]
                if gone:
                    refused += ["%s: %s" % (n, items[n]["status"] if n in items else "no record") for n in gone]
                    continue
                e = [i[use] for i in rec]
                E[(r, d, R)] = en.e_int(e[0], e[1], e[-1], coefficient, en.t_out(d, R))
    return E, refused


def table(E):
    return {"r%d d%g R%g" % k: v for k, v in sorted(E.items())}


def read_C34(items):
    E, refused = interactions(items, "A34", 1.0, True)
    w = rule(E, refused, box_step=False)
    out = {"interaction_energy": table(E), "reading": w, "prints": ladder_numbers(E), "holds": False,
           "failing_input": {"missed": False}}
    if "numbers" in w:
        n = w["numbers"]
        res = max(abs(x) for x in n["box_residual"].values())
        bare = {k: v - en.t_out(k[1], k[2]) for k, v in E.items()}
        b = rule(bare, box_step=False)
        lost = [abs(x) for x in b["numbers"]["box_residual"].values()] if "numbers" in b else []
        out.update(K_inf_over_reference=n["K_inf"] / REF_A, largest_box_residual=res,
                   holds=bool(w["word"] == bar("C-34: word") and abs(n["K_inf"] / REF_A - 1) <= bar("C-34: K_inf over -8 pi")
                              and res <= bar("C-34: box residual")),
                   failing_input={"without the box term": b["word"], "residuals": [min(lost), max(lost)] if lost else None,
                                  "as_the_row_says": b["word"] == bar("C-34: word without T_out") and bool(lost)
                                  and min(lost) >= bar("C-34: least residual without T_out")
                                  and max(lost) < bar("C-34: largest residual without T_out"),
                                  "missed": b["word"] != bar("C-34: word")})
    return out, E


def read_C39(items, EA, c39_rungs):
    """each delta = 0 interaction energy against 8 times C-34's; bar: twice the start's own difference plus 1e-3 of it."""
    E, refused = interactions(items, "C39", 8.0, False)
    S, _ = interactions(items, "C39", 8.0, False, use="E_start")
    rows = []
    for k in sorted(E):
        if k not in EA:
            refused.append("A34 r%d d%g R%g" % k)
            continue
        ref = 8 * EA[k]
        wrong = E[k] - 7 * en.t_out(k[1], k[2])
        most = bar_C39(S[k], ref)
        rows.append({"rung": k[0], "d": k[1], "R": k[2], "E_int": E[k], "off": abs(E[k] - ref) / abs(ref), "bar": most / abs(ref),
                     "ok": bool(abs(E[k] - ref) <= most), "wrong_box_term_off": abs(wrong - ref) / abs(ref)})
    want = sum(len(DISTANCES[r]) * 2 for r in c39_rungs)
    return {"holds": bool(not refused and len(rows) == want and all(r["ok"] for r in rows)), "rows": rows, "not_read": refused,
            "failing_input": {"c_B = 1, off at 4d0": [r["wrong_box_term_off"] for r in rows if r["d"] == 4.0],
                              "missed": any(r["wrong_box_term_off"] > r["bar"] for r in rows)}}


def read_C41():
    first, now = read_json(RUN / "items" / "listing_first.json")["files"], listing(record_folder())
    changed = compare_listings(first, now)
    forged = dict(now)
    k = sorted(forged)[0]
    forged[k] = [forged[k][0], ("0" if forged[k][1][0] != "0" else "1") + forged[k][1][1:]]
    copies = [n for n in RECORD if now.get(n, [0, ""])[1] != sha(RUN / "scripts_frozen" / n)]
    write_json(RUN / "items" / "listing_second.json", {"identity": frozen_identity(), "files": now})
    digest = [hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest() for x in (first, now)]
    caught = compare_listings(now, forged)
    return {"holds": not changed and not copies, "changed": changed, "copies_that_differ": copies, "files": len(now),
            "digests_first_second": digest, "failing_input": {"one digest changed": caught, "missed": bool(caught)}}


def tried(name, got):
    """a control of the final process: its first try, a new reading of one that was met, or a try after its fix; else
    the record stands as it is."""
    rec = control_record(name)
    return add_try(name, got) if rec["met"] or may_try(name, rec) else rec


def final():
    """the readers, the controls that need the pool, the rule, the words; then ALL_DONE."""
    states, _ = run_states()
    cut = read_json(RUN / "items" / "timing.json")["cut"]
    items = {s["id"]: load_item(s) for s in states}
    items = {k: v for k, v in items.items() if v}
    for n, i in items.items():
        say("record", n, i["status"], "identity", i["identity"])
    met = {n: control_met(n) for n in CONTROLS}
    un = judge_unwound(states[0])
    met[UNWOUND_CONTROL] = control_met(UNWOUND_CONTROL)
    met["C-41"] = tried("C-41", read_C41())["met"]
    nothing = {"holds": False, "reading": {"word": "NOT READ", "why": ["C-34 ended in a fault"]}, "prints": None}
    c34, EA = judged("C-34", lambda: read_C34(items), (nothing, {}))
    met["C-34"] = tried("C-34", c34)["met"]
    c39 = judged("C-39", lambda: read_C39(items, EA, cut["c39_rungs"]), {"holds": False})
    met["C-39"] = tried("C-39", c39)["met"]
    guards_A = ("C-31", "C-32", "C-33", "C-35", "C-36", "C-38", "C-40", "C-41")
    word_A = c34["reading"]["word"]
    if not all(met[n] for n in guards_A):
        word_A = "NOT READ"
        c34["reading"] = dict(c34["reading"], word=word_A, why=[n + " not met" for n in guards_A if not met[n]])
    if not all(met.values()):
        write_json(RUN / "CHECKS_NOT_MET", {"controls": [n for n in met if not met[n]],
                                            "tries": {n: len(control_record(n)["tries"]) for n in met if not met[n]}})

    cB = 8 * en.c_delta(en.DELTA)
    ref = REF_B1 * en.c_delta(en.DELTA)
    EB, refused = interactions(items, "B", cB, False)
    refused = ["control %s not met" % n for n in sorted(met) if not met[n]] + refused
    second = {}
    for d in DISTANCES[2]:
        for R in BOXES:
            name = sid_of("S2", 2, "pair", d, R)
            it, one = items.get(name), [items.get(sid_of("B", 2, k, d, R)) for k in ("s1", "s2")]
            if it and it["read"] and all(i and i["read"] for i in one):
                second[(d, R)] = (en.e_int(it["E"], one[0]["E"], one[1]["E"], cB, en.t_out(d, R)), None)
            else:
                second[(d, R)] = (None, "%s: %s" % (name, it["status"] if it else "no record"))
    words = word_B(EB, refused, second, ref)
    SB, _ = interactions(items, "B", cB, False, use="E_start")
    single = {n: i for n, i in items.items() if i["spec"]["kind"] != "pair"}
    out = {
        "identity": frozen_identity(), "cut": cut, "controls_met": met, "arm_B": words,
        "arm_A": {"word": word_A, "word_no_exception": c34["reading"].get("word_no_exception"),
                  "words_differ": c34["reading"].get("words_differ"), "K_inf_over_reference": c34.get("K_inf_over_reference")},
        "C-34": c34, "C-39": c39, "C-41": control_record("C-41"), "C-42_unwound": un,
        "reproduction": read_json(item_path("reproduction")), "freezes": list(freezes().values()),
        "singles_difference_B": {"r%d d%g R%g" % (r, d, R): _difference(items, r, d, R)
                                 for r in DISTANCES for d in DISTANCES[r] for R in BOXES},
        "O19": {"arm_A": table(EA), "arm_B": table(EB), "T_out": {"d%g R%g" % (d, R): en.t_out(d, R) for d in (1.0, 2.0, 4.0) for R in BOXES}},
        "O20": {"arm_A": c34["prints"], "arm_B": ladder_numbers(EB)},
        "O21": {"K_r_over_-8pi_A": [4 * EA[(r, 4.0, 80.0)] / REF_A if (r, 4.0, 80.0) in EA else None for r in SPACING],
                "K_r_over_-64pi_B": [4 * EB[(r, 4.0, 80.0)] / REF_B1 if (r, 4.0, 80.0) in EB else None for r in SPACING],
                "K_r_over_-64pi_c_B": [4 * EB[(r, 4.0, 80.0)] / ref if (r, 4.0, 80.0) in EB else None for r in SPACING],
                "far_coefficient": {n: i.get("far") for n, i in single.items()}, "c_delta": en.c_delta(en.DELTA)},
        "O22": {n: {k: i.get(k) for k in ("fall", "largest_change_u", "psi_range_deg")} for n, i in items.items()},
        "O23": {k: table(SB)[k] - v for k, v in table(EB).items() if k in table(SB)},
        "O24_like_pair_with_a_seam": {k: -v for k, v in table(EA).items()},
        "O25": words["constant"],
        "O26": {n: {"fall": i.get("fall"), "u_from_closed_beyond_8h": i.get("u_from_closed_beyond_8h")}
                for n, i in items.items() if n.startswith("B_r4")},
        "states": {n: {k: i.get(k) for k in ("status", "read", "E", "E_start", "evals", "cap", "gradient_ratio", "gate",
                                             "restarts", "core_reads", "nodes", "identity")} for n, i in items.items()}}
    write_json(RUN / "items" / "final.json", out)
    say("arm A:", out["arm_A"], "| arm B:", words["word"], words["why"], "| constant:", words["constant"])
    say("by (H9) with no exception:", words["word_no_exception"],
        "THE TWO WORDS DIFFER, OR (H9) HAS NO VALUE" if words["words_differ"] else "")
    say(words.get("note", ""), "second start:", json.dumps(words["second_start"], default=_plain))
    write_json(RUN / "ALL_DONE", {"arm_B": words["word"], "why": words["why"], "word_no_exception": words["word_no_exception"],
                                  "words_differ": words["words_differ"], "constant": words["constant"], "controls_met": met})


def _difference(items, r, d, R):
    """A5: the upper single's energy less the lower one's, where both were read."""
    a, b = (items.get(sid_of("B", r, k, d, R)) for k in ("s1", "s2"))
    return b["E"] - a["E"] if a and b and a["read"] and b["read"] else None


# ================= the selftest: toys and planted ladders, no control's own input =================
def _toy_spec(**kw):
    s = {"id": "toy", "group": "toy", "arm": "B", "rung": 0, "h": 0.2, "R": 8.0, "uniform": 2.0, "growth": 1.15, "d": 1.6,
         "kind": "s1", "delta": 0.35, "inside": "flux", "draw": 0.0, "seed": None, "planned": 2000, "gated": True}
    s.update(kw)
    return s


def selftest_grid():
    x = en.line_nodes(0.25, 1.5, 7.0, 1.1)
    step = np.diff(x)
    n = int(round(1.5 / 0.25))
    grown = step[n - 1] * 1.1 ** np.arange(1, len(step) - n + 1)
    g = en.Grid(0.25, 7.0, 1.5, 1.1)
    vol = g.wB.sum() / (np.pi * 49 * 14) - 1
    ok = x[-1] == 7.0 and np.allclose(step[n:-1], grown[:-1]) and 0.5 <= step[-1] / grown[-1] <= 1.5 and abs(vol) < 1e-12
    try:
        g.row_of(0.1)
        ok = False
    except ValueError:
        pass
    return ok, "last cell %.3f of the grown spacing, volume off by %.1e" % (step[-1] / grown[-1], vol)


def selftest_controls():
    """every serial control's code on inputs that are not the control's."""
    out, ok = [], True
    for name, f in CONTROLS.items():
        a, b = INPUTS["plan"][name], INPUTS["toy"][name]
        r = f(b)
        differs = all(repr(a[k]) != repr(b[k]) for k in a if k in ("seed", "grid", "grids", "cases", "sets", "d", "z", "h"))
        met = settle(r, name == "C-42")
        ok &= met and differs
        out.append("%s %s, failing input %s" % (name, "met" if met else "NOT MET " + json.dumps(r, default=_plain)[:900],
                                                json.dumps(r["failing_input"], default=_plain)))
    # C-37 must not be met with another bar on the gate's gradient; C-31 must see a wrong weight of arm A
    global GATE
    keep, got = GATE, {}
    try:
        for GATE in (2e-6, 1e-5, 1e-4, 1e-2, float("inf")):
            r = control_C37(INPUTS["toy"]["C-37"])
            got[str(GATE)] = [settle(r), r["gradient_ratio_at_the_opening"], r["failing_input"]["missed"]]
    finally:
        GATE = keep
    ok &= not any(v[0] for v in got.values())
    out.append("C-37 with the gradient's bar at another value, [met, ratio at the opening, failing input refused]: %s" % got)
    right = en.Grid

    class Wrong(right):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.wA_z = self.wA_z * (1 + 1e-6)

    try:
        en.Grid = Wrong
        r = control_C31(INPUTS["toy"]["C-31"])
    finally:
        en.Grid = right
    ok &= not settle(r)
    out.append("C-31 with a weight of (H5) wrong by 1e-6: met %s, reads %.1e" % (settle(r), r["matrix_against_H5"]))
    ok &= not settle({"holds": True, "failing_input": {"missed": False}}) and not settle({"holds": True})
    return bool(ok), "\n      ".join(out)


def selftest_delta0():
    """(H4): at delta = 0 the density of (H3) is 8 |grad u|^2/rho^2, and psi does not enter."""
    rng = np.random.default_rng(3)
    T, P, a, b, c, e, r = rng.uniform(0.1, 3, 400), rng.uniform(-3, 3, 400), *rng.normal(size=(4, 400)), rng.uniform(0.4, 2, 400)
    dev = np.max(abs(en.density_H3(T, P, a, b, c, e, r, 0.0) / (8 * np.sin(T) ** 2 * (a * a + b * b) / r ** 2) - 1))
    g = en.Grid(0.2, 6.0, 2.0, 1.15)
    T, P = en.start_B(g, "s1", 1.6, 0.0, "flux")
    _, gT, gP = en.energy_B(g, T, P, 0.0)
    return dev < 1e-12 and abs(gP).max() <= 1e-12 * abs(gT).max(), "density %.1e, psi gradient %.1e" % (dev, abs(gP).max())


def selftest_map():
    ok, txt = True, []
    for delta in (0.0, 0.15, 0.45):
        u = np.linspace(-1, 1, 4001)
        T = en.theta_closed(u, delta)
        want = (1 - u) / 2 * en.s_of(np.pi, delta) if delta else np.arccos(u)
        dev = np.max(abs((en.s_of(T, delta) if delta else T) - want))
        t = np.linspace(0, np.pi, 200001)
        quad = np.trapezoid((1 - delta) * np.sqrt(np.sin(t) ** 2 + (delta * np.cos(t)) ** 2), t)
        c = (quad / 2) ** 2 / en.c_delta(delta) - 1
        ok &= dev < 1e-13 and abs(c) < 1e-8 and abs(en.theta_closed(np.array([0.0]), delta)[0] - np.pi / 2) < 1e-14
        txt.append("delta %.2f: inverse %.1e, c by quadrature %.1e" % (delta, dev, c))
    return ok, "; ".join(txt)


def selftest_holds():
    s = _toy_spec(kind="pair", inside="closed", draw=0.1, seed=5)
    g = grid_of(s)
    T, P = en.start_B(g, "pair", s["d"], s["delta"], "closed", 0.1, 5)
    D = Descent(g, T, P, s["delta"], 60)
    D.run()
    T1, P1, _ = D.kept()
    same = np.array_equal(T1[g.held], T[g.held]) and np.array_equal(P1[g.held], P[g.held])
    axis = [float(v) for v in np.unique(T[0])]
    mid = [T[0, g.row_of(z)] == np.pi / 2 for z in (-0.8, 0.8)]
    # a core whose node differs from d/2 by round-off (3 * 0.1 against 0.6/2) is held at pi/2 all the same
    odd = en.Grid(0.1, 5.0, 2.0, 1.2)
    A, u = en.start_B(odd, "pair", 0.6, 0.3, "flux")[0], en.start_A(odd, "pair", 0.6)
    mid += [A[0, odd.row_of(z)] == np.pi / 2 and u[0, odd.row_of(z)] == 0 for z in (-0.3, 0.3)]
    ok = same and all(mid) and axis == [0.0, np.pi / 2, np.pi] and np.all(P[g.held] == np.pi / 2)
    ok &= not np.array_equal(T1[g.free], T[g.free]) and 0 < abs(P[g.free] - np.pi / 2).max() <= 0.1
    return bool(ok), "held nodes unchanged after %d evaluations, axis values %s" % (D.evals, axis)


def selftest_gate():
    s = _toy_spec()
    g = grid_of(s)
    T, P = en.start_B(g, "s1", s["d"], s["delta"], "flux")
    D = Descent(g, T, P, s["delta"], 5000)
    a = D.run(until=60)
    refused = not D.passed
    b = D.run()
    T1, P1, E = D.kept()
    e, gT, gP = en.energy_B(g, T1, P1, s["delta"])
    ratio = np.hypot(np.linalg.norm(gT[g.free]), np.linalg.norm(gP[g.free])) / D.g0
    short = Descent(g, T, P, s["delta"], D.evals - 1)
    c = short.run()
    # the window: an energy that still falls refuses and the gate waits
    W = Descent(g, T, P, s["delta"], 5000)
    W.evals = 0
    for i in range(WINDOW + 1):
        W.evals, W.E = i + 1, 100.0 - 1e-9 * i
        W._gate(5e-7)
    falls = not W.passed and W.gate_at == 0
    V = Descent(g, T, P, s["delta"], 5000)                # the energy flat, with one trial step above it
    for i in range(WINDOW + 1):
        V.evals, V.E = i + 1, 100.0 - 1e-10 * i + (1.0 if i == 50 else 0.0)
        V._gate(5e-7)
    falls = falls and V.passed
    window = np.array(D.hist)[D.gate_at:, 0]
    rise = (window.max() - D.gate_E) / abs(D.gate_E)      # a self-end of the routine and its raised first trial step
    falls = falls and D.restarts > 0 and rise > ETOL
    ok = a == "until" and refused and b == "gate" and e == E and ratio <= GATE and c == "cap" and not short.passed and falls
    return bool(ok), ("60 evaluations refused; gate opened at %d, passed at %d, the kept state's own ratio %.2e, change %.1e; "
                      "capped one evaluation earlier: refused; planted traces: a falling window refused, a flat one with a raised "
                      "trial step passed; own restarts %d, the largest rise in the window %.1e"
                      % (D.gate_at, D.evals, ratio, D.change, D.restarts, rise))


def selftest_optimizer():
    """the same evaluations as scipy's own loop."""
    from scipy.optimize import minimize
    s = _toy_spec(kind="pair")
    g = grid_of(s)
    T, P = en.start_B(g, "pair", s["d"], s["delta"], "flux")
    D = Descent(g, T, P, s["delta"], 150)
    D.run()
    seen = []

    def fun(x):
        A, B = D.fields(x)
        E, gT, gP, rest = en.energy_B(g, A, B, s["delta"], carry=True)
        seen.append(E)
        return (E - seen[0]) + rest, np.concatenate([gT[g.free], gP[g.free]])

    minimize(fun, np.concatenate([T[g.free], P[g.free]]), jac=True, method="L-BFGS-B",
             options=dict(maxcor=PAIRS, gtol=0, ftol=0, maxfun=10 ** 6, maxiter=140))
    n = min(len(seen), 150)
    return seen[:n] == [h[0] for h in D.hist[:n]] and n > 100, "%d energies equal to the last bit" % n


def selftest_cores():
    """a pair 8 spacings apart keeps its cores, one 4 apart unwinds (h = 1/6; C-42's grid is another)."""
    out, ok = [], True
    for m, held in ((8, True), (4, False)):
        s = _toy_spec(h=1 / 6, R=9.0, d=m / 6, kind="pair", delta=0.3)
        g = grid_of(s)
        T, P = en.start_B(g, "pair", s["d"], 0.3, "flux")
        start = cores_held(core_reads(g, T, "pair", s["d"]), "pair", s["d"])
        D = Descent(g, T, P, 0.3, 4000 if held else 1500)
        why = D.run()
        T = D.kept()[0]
        a, b = core_reads(g, T, "pair", s["d"]), core_reads(g, T, "pair", s["d"], False)
        good = start and (cores_held(a, "pair", s["d"]) and why == "gate" if held else np.all(np.abs(a) < 1e-6))
        good = good and np.allclose(np.abs(b), 1)
        ok &= bool(good)
        out.append("%d spacings: %s after %d, carried %s, not carried %s" % (m, why, D.evals, np.round(a, 6).tolist(), np.round(b, 6).tolist()))
    return ok, "; ".join(out)


def selftest_resume():
    """a descent stopped twice, saved, loaded in a new object, against one that was not stopped."""
    s = _toy_spec(kind="pair", inside="closed", draw=0.1, seed=9)
    g = grid_of(s)
    T, P = en.start_B(g, "pair", s["d"], s["delta"], "closed", 0.1, 9)
    whole = Descent(g, T, P, s["delta"], 700)
    whole.run()
    path = RUN / "cache" / "tmp" / ("resume_%d.npz" % os.getpid())
    part = Descent(g, T, P, s["delta"], 700)
    for at in (137, 411):
        part.run(stop=lambda: "stopped" if part.evals >= at else None, save=path)
        part = Descent(g, T, P, s["delta"], 700)
        part.load(path)
    part.run()
    path.unlink()
    ok = part.hist == whole.hist and np.array_equal(part.x, whole.x) and part.evals == whole.evals == 700
    return bool(ok), "700 evaluations with stops at 137 and 411: every energy and the end point equal to the last bit"


def selftest_solver():
    g = en.Grid(0.2, 9.0, 2.0, 1.12)
    pair, one, two = (en.solve_A(g, en.start_A(g, k, 1.2)) for k in ("pair", "s1", "s2"))
    dev = np.max(abs(pair[0] - one[0] - two[0] - 1)[g.free])
    ok = dev < 1e-9 and all(x[1]["residual"] <= 1e-12 for x in (pair, one, two))
    return bool(ok), "the pair is the sum of its singles and 1 within %.1e, residuals %s" % (dev, ["%.1e" % x[1]["residual"] for x in (pair, one, two)])


def selftest_rule():
    """beyond C-38's code: the second start's clause, the constant given only under EXPONENT 1, refusals, edges."""
    E = planted(c=0.6, q=1.1)
    good = {(d, R): (E[(2, d, R)] * (1 + 4e-4), None) for d in DISTANCES[2] for R in BOXES}
    far = dict(good)
    far[(2.0, 40.0)] = (E[(2, 2.0, 40.0)] * 1.0011, None)
    lost = dict(good)
    lost[(1.0, 80.0)] = (None, "S2 core lost")
    a, b, c = (word_B(E, [], x, -1.0) for x in (good, far, lost))
    n = word_B(E, ["a state"], lost, -1.0)
    up = word_B(planted(p=1.4, c=0.6), [], {k: (planted(p=1.4, c=0.6)[(2, *k)], None) for k in good}, -1.0)
    ok = (a["word"], a["constant"]["word"]) == ("EXPONENT 1", "CONSTANT MET")
    ok &= b["word"] == c["word"] == "NOT DECIDED" and b["constant"]["word"] is None and "core lost" in c["why"][0]
    ok &= b["ladder_alone"]["word"] == "EXPONENT 1" and n["word"] == "NOT READ" and n["constant"]["word"] is None
    ok &= up["word"] == "EXPONENT ABOVE 1" and up["constant"]["word"] is None
    exact = rule(planted())["word"]                       # no correction at all: every change is zero
    line = rule({k: v * (1 + 2e-3 * k[0]) for k, v in planted().items()})["word"]     # a constant drift
    ok &= exact == "EXPONENT 1" and line == "NO LIMIT UNDER REFINEMENT"
    # B3: a converged distance whose last two changes have a quotient near 1; and one with no quotient at all
    near = planted(c=0.001)
    for R in BOXES:
        near[(3, 1.0, R)], near[(4, 1.0, R)] = (near[(2, 1.0, R)] - x for x in (1.0e-4, 1.995e-4))
    w = rule(near)
    ok &= (w["word"], w["word_no_exception"], w["words_differ"]) == ("EXPONENT 1", "NOT DECIDED, BETWEEN BARS", True)
    w0 = rule(planted())
    ok &= w0["word_no_exception"] == "no value" and w0["words_differ"] and "note" in w0
    ok &= not rule(planted(c=0.6))["words_differ"]
    part = planted(c=0.6)
    del part[(3, 2.0, 80.0)]
    q = ladder_numbers(part)                              # one value missing: the others are printed
    ok &= q["p_r"][3] is None and q["p_r"][4] is not None and q["kappa"][2.0] is None and q["kappa"][4.0] is not None
    ok &= len(q["box_residual"]) == 10 and q["K"][2] is not None and q["p_inf"] is None
    ok &= len(n["second_start"]["spreads"]) == 5          # printed under NOT READ too
    x = ladder_numbers(planted(c=0.6, q=1.0))
    ok &= abs(x["p_inf"] - 1) < 1e-9 and abs(x["K_inf"] + 1) < 1e-9 and abs(x["order"][1.0] - 1) < 1e-9
    return bool(ok), "second start %s / %s / %s, no correction %s, constant drift %s" % (a["word"], b["why"], c["why"], exact, line)


def selftest_cuts():
    def fixed(pool, longest, serial=1.0):
        """a run whose hours scale with the cap factor and whose C-39 on rung 3 is a fifth of the pool."""
        def f(factor, rungs):
            k = factor / CAP_FACTOR
            return {"serial": serial, "pool": max(pool * k * (0.8 if rungs == (2,) else 1), longest * k), "longest_state": longest * k}
        return f

    cases = {"none": (fixed(20, 9), [], True), "(1) only": (fixed(33, 9), ["(1)"], True),
             "(1) and (2)": (fixed(45, 9), ["(1)", "(2)"], True), "the longest state sets it": (fixed(45, 45), ["(1)"], True),
             "no start": (fixed(90, 9), ["(1)", "(2)"], False), "no start, longest": (fixed(70, 70), ["(1)"], False)}
    ok, txt = True, []
    for name, (f, want, start) in cases.items():
        got = cut_order(f)
        good = [t[:3] for t in got["taken"]] == want and got["start"] == start
        ok &= good
        txt.append("%s: %s, start %s%s" % (name, [t[:3] for t in got["taken"]], got["start"], "" if good else " WRONG"))
    ok &= schedule([3, 3, 2, 2, 2], 2) == 7 and schedule([1] * 24) == 2
    return ok, "; ".join(txt)


def selftest_sizes():
    """A9's table from the state list: counts and node-evaluations (a count of the plan's own numbers, no run)."""
    states = state_list()
    sums, count = {}, {}
    for s in states:
        key = s["group"] if s["group"] != "B" else "B%d" % s["rung"]
        sums[key] = sums.get(key, 0) + s["planned"] * nodes_of(s) * (s["arm"] == "B")
        count[key] = count.get(key, 0) + 1
    want = {"B1": 5.7e8, "B4": 5.5e10, "C39": 2.4e10, "S2": 2.7e9}
    ok = all(abs(sums[k] / v - 1) < 0.02 for k, v in want.items()) and abs((sums["B2"] + sums["B3"]) / 2.4e10 - 1) < 0.02
    ok &= [count[k] for k in ("B1", "B2", "B3", "B4", "C39", "S2")] == [12, 18, 18, 18, 36, 6]
    big = max((s["planned"] * nodes_of(s), s["id"]) for s in states if s["arm"] == "B")
    ok &= abs(big[0] / 5.4e9 - 1) < 0.02 and len({s["id"] for s in states}) == len(states)
    ok &= states[0]["id"] == "C42_unwound" and states[1]["id"] == "B_r4_pair_d4_R80"
    return bool(ok), "%s, largest %s %.2e" % ({k: "%.2e" % v for k, v in sums.items()}, big[1], big[0])


class _Elsewhere:
    """a run folder of the selftest's own."""

    def __init__(self, name):
        self.path = RUN / "dev" / "selftest" / name

    def __enter__(self):
        global RUN
        self.old = RUN
        shutil.rmtree(RUN / "dev" / "selftest" / self.path.relative_to(RUN / "dev" / "selftest").parts[0], ignore_errors=True)
        for d in ("items", "states", "cache/tmp"):
            (self.path / d).mkdir(parents=True)
        RUN = self.path
        return self.path

    def __exit__(self, *_):
        global RUN
        RUN = self.old


def selftest_pool():
    """dummy jobs: the order, the limit of slots, a failing job stops the starts and the others end, a stop word."""
    with _Elsewhere("pool"):
        (RUN / "cap_epoch.txt").write_text("%d" % (time.time() + 600))
        started = []

        def job(name, code="import time; time.sleep(0.3)"):
            started.append(name)
            return subprocess.Popen([sys.executable, "-I", "-B", "-c", code])

        r1, most = run_pool(["a%d" % i for i in range(9)], job, lambda n, c: None, slots=4, poll=0.02)
        ok = r1 is None and most == 4 and started == ["a%d" % i for i in range(9)]
        started.clear()
        r2, _ = run_pool(["b0", "b1", "b2", "b3", "b4"], lambda n: job(n, "import sys; sys.exit(3)") if n == "b1" else job(n),
                         lambda n, c: "fault: code %d" % c if c else None, slots=2, poll=0.02)
        ok &= r2 == ("fault: code 3", "b1") and "b4" not in started and (RUN / "STOP").exists()
        started.clear()
        r3, _ = run_pool(["c0"], job, lambda n, c: None, poll=0.02)
        ok &= r3 == ("stopped", None) and not started
        (RUN / "STOP").unlink()
        (RUN / "cap_epoch.txt").write_text("%d" % (time.time() - 5))
        r4, _ = run_pool(["d0"], job, lambda n, c: None, poll=0.02)
        ok &= r4 == ("wall cap", None) and not started
    return bool(ok), "nine jobs on four slots; a failing job: %s; a stop; a passed wall cap" % (r2,)


def selftest_state():
    """one state's record: gate, cap, stop and continuation equal to an unbroken one, a fault."""
    with _Elsewhere("state"):
        whole = run_state(_toy_spec(id="whole"), 2.5)
        cut = [0]

        def stop():
            cut[0] += 1
            return "stopped" if cut[0] == 300 else None

        first = run_state(_toy_spec(id="broken"), 2.5, stop=stop)
        left = finished(_toy_spec(id="broken")) is None and field_path("broken", ".resume").exists()
        again = run_state(_toy_spec(id="broken"), 2.5)
        with np.load(field_path("whole"), allow_pickle=False) as a, np.load(field_path("broken"), allow_pickle=False) as b:
            same = all(np.array_equal(a[k], b[k]) for k in ("T", "P", "hist"))
        same &= again["E"] == whole["E"] and again["evals"] == whole["evals"] and again["continued_at"] == first["evals"]
        capped = run_state(_toy_spec(id="capped", planned=100), 2.0)
        bad = run_state(_toy_spec(id="bad", d=1.5), 2.5)   # a core between two nodes
        solved = run_state(_toy_spec(id="solved", arm="A"), 2.5)
        ok = whole["status"] == "gate" and whole["read"] and first["status"] == "stopped" and not first["read"] and left and same
        ok &= capped["status"] == "cap" and capped["evals"] == 200 and not capped["read"] and finished(_toy_spec(id="capped", planned=100)) is not None
        ok &= bad["status"] == "fault" and "not on a node" in bad["traceback"] and finished(_toy_spec(id="bad", d=1.5)) is None
        ok &= solved["status"] == "solved" and abs(solved["far"]["equator"] - 1) < 0.1
        ok &= not field_path("broken", ".resume").exists()
        # another spec, another identity: a record and a save are refused
        says = []
        run_state(_toy_spec(id="kept"), 2.5, stop=lambda: "stopped")
        for change in ("spec", "identity"):
            if change == "identity":
                write_json(RUN / "scripts_frozen" / "identity.json", {"identity": "another", "previous": None,
                                                                                      "previous_folder": None, "kind": "first", "when": 0.0})
            other = dict(delta=0.36) if change == "spec" else {}
            try:
                finished(_toy_spec(id="whole", **other))
                ok = False
            except Refused as e:
                says.append(str(e))
            got = run_state(_toy_spec(id="kept", **other), 2.5)
            ok &= got["status"] == "fault" and "Refused" in got["traceback"]
        ok &= "another spec" in says[0] and "identity" in says[1]
    # a control of the final process that ends in a traceback: a counted try and a fault with its name, then a stand-in
    with _Elsewhere("judged"):
        named = []
        for _ in range(2):
            try:
                named.append(judged("C-39", lambda: 1 / 0, "stand-in"))
            except ControlFault as e:
                named.append(e.args[0])
        rec = control_record("C-39")
        ok &= named == ["C-39", "stand-in"] and len(rec["tries"]) == 1 and "ZeroDivisionError" in rec["tries"][0]["traceback"]
    # section 11's reproduction: the same code gives the same record; a loosened gate, window or solver does not
    global GATE, WINDOW
    with _Elsewhere("reproduce"):
        a, b = _toy_spec(id="gated"), _toy_spec(id="solved", arm="A")
        run_state(a, 2.5), run_state(b, 2.5)
        same = [reproduce_one(x, 2.5)["same"] for x in (a, b)]
        keep, solve = (GATE, WINDOW), en.solve_A
        loose = []
        try:
            GATE = 1e-5
            loose.append(reproduce_one(a, 2.5)["same"])
            GATE, WINDOW = keep[0], 150
            loose.append(reproduce_one(a, 2.5)["same"])
            en.solve_A = lambda *q, **k: solve(*q, **dict(k, rtol=1e-10))
            loose.append(reproduce_one(b, 2.5)["same"])
        finally:
            (GATE, WINDOW), en.solve_A = keep, solve
        ok &= same == [True, True] and loose == [False, False, False]
        recs = [(dict(a, id=i, group=q, gated=gd), {"status": st, "evals": e, "nodes": 10}) for i, q, gd, st, e in
                (("toy", "C42", False, "ended", 1), ("second", "S2", True, "gate", 2), ("dear", "B", True, "gate", 9),
                 ("cheap", "B", True, "gate", 5), ("capped", "B", True, "cap", 3))] + [(b, {"status": "solved", "nodes": 10})]
        ok &= states_to_reproduce(recs) == ["cheap", "solved"] and states_to_reproduce(recs[:1]) == []
    return bool(ok), ("reproduced %s, with a loosened gate, window, solver %s; " % (same, loose)
                      + "gate at %d of %d, stopped at %d and continued: equal to the last bit; a cap at 200: not read; a fault "
                      "recorded; far coefficient of the toy single: arm A %s, arm B %s (c = %.4f)"
                      % (whole["gate"]["opened_at"], whole["evals"], first["evals"], solved["far"], whole["far"], en.c_delta(0.35)))


def selftest_interrupted():
    """a worker of the pool ended by SIGKILL after a save: no fault; a new pool goes on from the save to the same record as
    an unbroken descent, to the last bit; one killed before any save starts again."""
    code = ("import sys; run, name, slow, here = sys.argv[1:]; sys.argv = ['x', '--run', run]; sys.path.insert(0, here); "
            "import time, m5_78_run as m; "
            "m.run_state(m._toy_spec(id=name, kind='pair'), 2.5, every=100, stop=lambda: time.sleep(float(slow)))")
    with _Elsewhere("interrupted") as folder:
        (folder / "cap_epoch.txt").write_text("%d" % (time.time() + 600))
        whole = run_state(_toy_spec(id="whole", kind="pair"), 2.5)
        kinds = []

        def launch(slow, wait_for=None):
            def f(name):
                p = subprocess.Popen([sys.executable, "-I", "-B", "-c", code, str(folder), name, str(slow), str(HERE)])
                if wait_for is not None:
                    end = time.time() + 60
                    while time.time() < end and not (field_path(name, ".resume").exists() if wait_for else True):
                        time.sleep(0.01)
                    p.send_signal(signal.SIGKILL)
                return p
            return f

        def collect(name, c):
            kinds.append(outcome(name, c))

        run_pool(["cut"], launch(0.01, True), collect, poll=0.02)
        run_pool(["early"], launch(0.0, False), collect, poll=0.02)
        saved = field_path("cut", ".resume").exists() and not item_path("cut").exists() and not (folder / "CODE_FAULT").exists()
        run_pool(["cut", "early"], launch(0.0), collect, poll=0.02)
        cut, early = read_json(item_path("cut")), read_json(item_path("early"))
        same = True
        for name in ("cut", "early"):
            with np.load(field_path("whole"), allow_pickle=False) as a, np.load(field_path(name), allow_pickle=False) as b:
                same &= all(np.array_equal(a[k], b[k]) for k in ("T", "P", "hist"))
    ok = [k[0] for k in kinds] == ["interrupted", "interrupted", None, None] and saved and same
    ok &= cut["E"] == whole["E"] and cut.get("continued_at", 0) >= 100 and "continued_at" not in early
    return bool(ok), "killed after a save at %s of %d evaluations and before any save; finished again equal to the last bit: %s" % (
        cut.get("continued_at"), whole["evals"], same)


def _rehearse(folder, plant, args=()):
    """the frozen driver in a folder of the selftest, its energies planted; returns the exit code and the marks."""
    cmd = [sys.executable, "-I", "-B", str(folder / "scripts_frozen" / "m5_78_run.py"), "--driver", *args, "--run", str(folder)]
    if plant is not None:
        write_json(folder / "TOY_PROFILE", plant)
    with open(folder / "driver_log.txt", "a") as f:
        r = subprocess.run(cmd, stdout=f, stderr=f)
    return r.returncode, {n for n in ("SERIAL_DONE", "CHECKS_NOT_MET", "CODE_FAULT", "NO_START", "ALL_DONE", "INTERRUPTED")
                          if (folder / n).exists()}


def _plant_items():
    """energies whose interaction energies are planted ladders: arm A at -8 pi/d, arm B at 1.0004 of -64 pi c/d, both
    with a correction in h/d; C-39 at 8 times arm A; no relaxed energy enters."""
    cB, out = 8 * en.c_delta(en.DELTA), {}
    pat = planted(c=0.3, q=1.5)
    for s in state_list():
        if s["group"] == "C42":
            continue
        k = (s["rung"], s["d"], s["R"])
        size, c = {"A34": (8 * np.pi, 1.0), "C39": (64 * np.pi, 8.0)}.get(s["group"], (-REF_B1 * en.c_delta(en.DELTA) * 1.0004, cB))
        value = pat[k] * size - c * en.t_out(s["d"], s["R"])
        out[s["id"]] = 500.0 + (500.0 + value if s["kind"] == "pair" else 0.0)
    return out


def selftest_driver():
    """the launcher from the freeze to the words on planted energies: one clean run; what a start refuses; a lost
    state; a control not met and its fix; a code fault and its fix; a changed script."""
    source = HERE
    record = HERE if HERE.name == "scripts_frozen" else RUN / "dev" / "record"
    txt, ok = [], True
    with _Elsewhere("driver/a/b/c") as folder:            # record_folder() is two levels above the run folder's parent
        rec = folder.parents[2] / "scripts"
        rec.mkdir()
        shutil.copyfile(record / RECORD[0], rec / RECORD[0])
        (folder / "go_epoch.txt").write_text("%d" % time.time())
        (folder / "cap_epoch.txt").write_text("%d" % (time.time() + 3600))
        plant = _plant_items()
        # the first freeze has a control that ends in a traceback: its own fix clears that fault, another's does not
        src = folder / "source"
        src.mkdir()
        for n in OWN + RECORD:
            shutil.copyfile((record if n in RECORD else source) / n, src / n)
        text = (src / "m5_78_run.py").read_text()
        (src / "m5_78_run.py").write_text(text.replace('    n = p["fields"]\n', '    n = p["field"]\n', 1))
        freeze(src, src)
        code, marks = _rehearse(folder, plant)
        good = code == 1 and (folder / "CODE_FAULT").read_text().startswith("control C-43\n")
        good &= [t["met"] for t in control_record("C-43")["tries"]] == [False]
        wrote = (folder / "CODE_FAULT").read_text()
        (src / "m5_78_run.py").write_text(text)
        (folder / "CODE_FAULT").write_text(wrote.replace("control C-43", "the run's code", 1))
        freeze(src, src, control="C-43")
        good &= (folder / "CODE_FAULT").exists()          # a fault that is not this control's stays
        (folder / "CODE_FAULT").write_text(wrote)
        shutil.rmtree(folder / "scripts_frozen")
        (folder / "scripts_frozen_1").rename(folder / "scripts_frozen")
        freeze(src, src, control="C-43")
        good &= not (folder / "CODE_FAULT").exists() and "KeyError" in read_json(folder / "tries" / "C-43_before_try_2.json")["code_fault_cleared"]
        ok &= good
        txt.append("a control's traceback: exit %s, cleared by its own fix alone: %s" % (code, good))
        code, marks = _rehearse(folder, plant)
        done = read_json(folder / "ALL_DONE") or {}
        good = code == 0 and marks == {"SERIAL_DONE", "ALL_DONE"} and all(done["controls_met"].values())
        good &= done["arm_B"] == "EXPONENT 1" and done["constant"]["word"] == "CONSTANT MET"
        ok &= good
        txt.append("clean run: exit %s, %s, %s, %s" % (code, sorted(marks), done.get("arm_B"), (done.get("constant") or {}).get("word")))
        # started again after ALL_DONE: refused; without it and with one record gone: only that one runs
        again, _ = _rehearse(folder, plant)
        (folder / "ALL_DONE").unlink()
        item_path("B_r3_pair_d2_R40").unlink()
        old = item_path("B_r3_pair_d2_R80").stat().st_mtime_ns
        code, marks = _rehearse(folder, plant)
        good = again == 2 and code == 0 and "ALL_DONE" in marks and item_path("B_r3_pair_d2_R80").stat().st_mtime_ns == old
        good &= "pool: 1 states to run" in (folder / "driver_log.txt").read_text()
        ok &= good
        txt.append("a restart runs the missing state alone: %s" % good)
        # a worker ended by a signal: no fault, exit 4; the same scripts started again run it alone
        (folder / "ALL_DONE").unlink()
        item_path("B_r2_pair_d2_R40").unlink()
        code, marks = _rehearse(folder, dict(plant, B_r2_pair_d2_R40="killed"))
        good = code == 4 and "INTERRUPTED" in marks and not marks & {"CODE_FAULT", "ALL_DONE"}
        code, marks = _rehearse(folder, plant)
        good &= code == 0 and "ALL_DONE" in marks and "INTERRUPTED" not in marks and _rehearse(folder, plant)[0] == 2
        good &= read_json(folder / "ALL_DONE")["arm_B"] == "EXPONENT 1"
        ok &= good
        txt.append("a worker killed: exit 4, no fault, a new start finishes it, one more is refused: %s" % good)
        # no epoch file; a lock held by another process: refused
        (folder / "ALL_DONE").unlink()
        cap = (folder / "cap_epoch.txt").read_text()
        (folder / "cap_epoch.txt").unlink()
        a, _ = _rehearse(folder, plant)
        (folder / "cap_epoch.txt").write_text("soon")
        b, _ = _rehearse(folder, plant)
        (folder / "cap_epoch.txt").write_text(cap)
        take_lock()
        c, _ = _rehearse(folder, plant)
        LOCK.pop().close()
        ok &= (a, b, c) == (2, 2, 2) and "another driver holds the lock" in (folder / "driver_log.txt").read_text()
        txt.append("no cap epoch, an unreadable one, a held lock: exits %s" % ((a, b, c),))
        # a lost state of the ladder: NOT READ with its name; a changed file of the folder of record: C-41, one try
        lost, kept41 = item_path("B_r2_s2_d1_R40"), control_item("C-41").read_text()
        it = read_json(lost)
        write_json(lost, dict(it, status="core lost", read=False))
        (rec / "another.py").write_text("x = 1\n")
        _rehearse(folder, plant)
        done = read_json(folder / "ALL_DONE")
        good = done["arm_B"] == "NOT READ" and "control C-41 not met" in done["why"] and "B_r2_s2_d1_R40: core lost" in done["why"]
        good &= read_json(folder / "items" / "final.json")["arm_A"]["word"] == "NOT READ" and done["constant"]["word"] is None
        (rec / "another.py").unlink()                     # restored: the one try stands
        (folder / "ALL_DONE").unlink()
        _rehearse(folder, plant)
        good &= not read_json(folder / "ALL_DONE")["controls_met"]["C-41"] and len(control_record("C-41")["tries"]) == 2
        ok &= good
        txt.append("a lost state and a touched folder: %s %s; the folder restored: C-41 still not met" % (done["arm_B"], done["why"]))
        write_json(lost, it)
        control_item("C-41").write_text(kept41)
        # a control not met: exit 3, no second try of the same function; standing, its groups are not run
        (folder / "ALL_DONE").unlink()
        c = control_record("C-44")
        c["met"], c["tries"][0]["met"] = False, False
        write_json(control_item("C-44"), c)
        for n in ("B_r1_s1_d2_R40", "C39_r2_s1_d1_R40"):
            item_path(n).unlink()
        a, b = _rehearse(folder, plant)[0], _rehearse(folder, plant)[0]
        good = (a, b) == (3, 3) and len(control_record("C-44")["tries"]) == 1
        code, marks = _rehearse(folder, plant, ("--not-met-stands", "C-44"))
        good &= code == 0 and "CHECKS_NOT_MET" in marks and not item_path("B_r1_s1_d2_R40").exists() and item_path("C39_r2_s1_d1_R40").exists()
        ok &= good
        txt.append("a control not met: exits %s, then standing, what it guards is not run: %s" % ((a, b), good))
        # its fix: refused when anything else differs, accepted when only its function does; the records stand
        inside = text.replace('    delta, rows = p["delta"], []\n', '    delta, rows = p["delta"], []      # changed\n', 1)
        cases = {"another control too": inside.replace("def control_C43(p):\n", "def control_C43(p):\n    # changed\n", 1),
                 "an input": inside.replace('"C-44": dict(grids=[(0.2, 25.0', '"C-44": dict(grids=[(0.2, 26.0', 1), "nothing": text,
                 "a bar inside it": text.replace('r["map"] <= bar("C-44: map")', 'r["map"] <= 1e3 * bar("C-44: map")', 1),
                 "a bar bound inside it": inside.replace('    delta, rows = p["delta"], []', '    bar = {}.get\n    delta, rows = p["delta"], []', 1)}
        said, count = {}, len(freezes())
        for name, body in dict(cases, **{"another file": inside}).items():
            (src / "m5_78_run.py").write_text(body)
            e0 = (src / OWN[0]).read_text()
            if name == "another file":
                (src / OWN[0]).write_text(e0 + "\n")
            try:
                freeze(src, src, control="C-44")
                said[name] = "ACCEPTED"
            except SystemExit as e:
                said[name] = str(e).split("\n")[0]
            (src / OWN[0]).write_text(e0)
        good = all(v.startswith("refused") for v in said.values()) and len(freezes()) == count
        for name in ("C-43", "C-41"):                     # met, and the control with one try
            try:
                freeze(src, src, control=name)
                good = False
            except SystemExit:
                pass
        kept34 = control_item("C-34").read_text()         # C-34's residual bar from 1e-4 to 1e-1, in the table or in its function
        c = control_record("C-34")
        c["met"], c["tries"][-1]["met"] = False, False
        write_json(control_item("C-34"), c)
        for name, a, b in (("C-34's bar in the table", '"C-34: box residual": (1e-4,', '"C-34: box residual": (1e-1,'),
                           ("C-34's bar in its function", 'res <= bar("C-34: box residual")', "res <= 1e-1")):
            assert text.count(a) >= 1
            (src / "m5_78_run.py").write_text(text.replace(a, b, 1))
            try:
                freeze(src, src, control="C-34")
                said[name], good = "ACCEPTED", False
            except SystemExit as e:
                said[name] = str(e).split("\n")[0]
        control_item("C-34").write_text(kept34)
        (src / "m5_78_run.py").write_text(inside)
        first = frozen_identity()
        freeze(src, src, control="C-44")
        rec44 = read_json(folder / "tries" / "C-44_before_try_2.json")
        good &= rec44["from"] == first and rec44["function"] == "control_C44" and any("# changed" in x for x in rec44["diff"])
        code, marks = _rehearse(folder, plant)
        c = control_record("C-44")
        good &= code == 0 and "ALL_DONE" in marks and [t["met"] for t in c["tries"]] == [False, True]
        good &= read_json(item_path("B_r3_pair_d2_R80"))["identity"] == first and first != frozen_identity()
        good &= not item_path("reproduction").exists() and read_json(folder / "ALL_DONE")["arm_B"] == "EXPONENT 1"
        ok &= good
        txt.append("a control's fix: %s; its function alone: accepted, second try met, the records stand: %s" % (said, good))
        # a code fault in a state; section 11's one fix with its reproduction; no other one
        (folder / "ALL_DONE").unlink()
        item_path("S2_r2_pair_d1_R40").unlink()
        code, marks = _rehearse(folder, dict(plant, S2_r2_pair_d1_R40={"no": "number"}))
        code2, _ = _rehearse(folder, plant)
        good = code == 1 and "CODE_FAULT" in marks and "ALL_DONE" not in marks and code2 == 2
        try:
            freeze(src, src, note="nothing changed")
            good = False
        except SystemExit as e:
            good &= "nothing was changed" in str(e)
        (src / OWN[0]).write_text((src / OWN[0]).read_text() + "# changed\n")
        for again in ("the fault's fix", "another"):
            try:
                freeze(src, src, note=again)
                good &= again != "another"
            except SystemExit:
                good &= again == "another"
        code3, marks3 = _rehearse(folder, plant)
        rep = read_json(item_path("reproduction"))
        good &= code3 == 0 and "ALL_DONE" in marks3 and rep["same"] and len(rep["states"]) == 2
        good &= [q["state"].split("_")[0] for q in rep["states"]] == ["B", "A34"]
        good &= read_json(folder / "ALL_DONE")["arm_B"] == "EXPONENT 1"
        (folder / "ALL_DONE").unlink()
        write_json(item_path("reproduction"), dict(rep, same=False))
        code4, _ = _rehearse(folder, plant)
        good &= code4 == 2
        write_json(item_path("reproduction"), rep)
        # with nothing finished to reproduce, only saves of a refused identity are set aside
        item_path("reproduction").rename(folder / "reproduction.kept")
        good &= identity_chain()[1] is not None
        a, b = (dict(s, id=i, draw=0.0) for s, i in zip(state_list()[1:3], ("new_save", "old_save")))
        for s, ident in ((a, frozen_identity()), (b, first)):
            write_npz(field_path(s["id"], ".resume"), tag=np.array(json.dumps({"identity": ident, "spec": plain(s)}, sort_keys=True)))
        prepare_records([a, b])
        good &= field_path("new_save", ".resume").exists() and not field_path("old_save", ".resume").exists()
        field_path("new_save", ".resume").unlink()
        (folder / "reproduction.kept").rename(item_path("reproduction"))
        # a freeze that brings back earlier scripts: the walk by folders ends
        ring = {"scripts_frozen": ("a", "scripts_frozen_2"), "scripts_frozen_2": ("b", "scripts_frozen_1"), "scripts_frozen_1": ("a", "scripts_frozen_2")}
        keep, globals()["freezes"] = freezes, lambda: {k: {"identity": v[0], "previous": "b" if v[0] == "a" else "a",
                                                           "previous_folder": v[1], "kind": "control fix"} for k, v in ring.items()}
        try:
            good &= {"a", "b"} <= identity_chain()[0]
        finally:
            globals()["freezes"] = keep
        ok &= good
        txt.append("a fault: exit %s, %s, started again %s; after its fix %s reproduced: exit %s; not reproduced: exit %s; %s"
                   % (code, sorted(marks), code2, [q["state"] for q in rep["states"]], code3, code4, good))
        # a script changed after the freeze
        p = folder / "scripts_frozen" / "m5_78_energy.py"
        p.write_text(p.read_text() + "\n")
        code, _ = _rehearse(folder, plant)
        ok &= code == 2 and "changed after the freeze" in (folder / "driver_log.txt").read_text()
        txt.append("a changed script: exit %s" % code)
    return bool(ok), "\n      ".join(txt)


SELFTEST = {f.__name__[9:]: f for f in (selftest_grid, selftest_delta0, selftest_map, selftest_controls, selftest_holds,
                                        selftest_gate, selftest_optimizer, selftest_cores, selftest_resume, selftest_solver,
                                        selftest_rule, selftest_cuts, selftest_sizes, selftest_pool, selftest_state, selftest_interrupted,
                                        selftest_driver)}


def selftest(parts):
    bad = []
    for name in parts or SELFTEST:
        try:
            ok, text = SELFTEST[name]()
        except Exception:
            ok, text = False, traceback.format_exc()
        print("%-10s %s\n      %s" % (name, "ok" if ok else "FAILED", text), flush=True)
        bad += [] if ok else [name]
    print("selftest:", "all green" if not bad else "FAILED " + ", ".join(bad))
    return 1 if bad else 0


def status():
    marks = [n for n in ("STOP", "INTERRUPTED", "SERIAL_DONE", "CHECKS_NOT_MET", "CODE_FAULT", "NO_START", "ALL_DONE") if (RUN / n).exists()]
    p = RUN / "driver_pid.txt"
    print("marks:", marks, "| driver runs:", p.exists() and alive(int(p.read_text())))
    if (RUN / "items" / "timing.json").exists():
        states, _ = run_states()
        count = {}
        for s in states:
            it = read_json(item_path(s["id"]))
            key = it["status"] if it else ("running" if (RUN / "states" / (s["id"] + ".pid")).exists() else "waiting")
            count[key] = count.get(key, 0) + 1
        print("states:", count)


def launch_detached():
    why = ["another driver holds the lock"] if not take_lock() else reasons_to_refuse()
    for f in LOCK:
        f.close()                                         # the driver takes it itself
    if why:
        raise SystemExit("REFUSED: " + "; ".join(why))
    log = open(RUN / "driver_log.txt", "a")
    p = subprocess.Popen(["nohup", sys.executable, "-I", "-B", str(HERE / "m5_78_run.py"), "--driver", *sys.argv[2:]],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, cwd=RUN)
    print("driver started, pid", p.pid)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run")
    a.add_argument("--selftest", nargs="*", metavar="PART")
    a.add_argument("--timing", action="store_true")
    a.add_argument("--timing-load", nargs=5)
    a.add_argument("--freeze", action="store_true")
    a.add_argument("--again")
    a.add_argument("--launch", action="store_true")
    a.add_argument("--driver", action="store_true")
    a.add_argument("--not-met-stands", nargs="*", default=[])
    a.add_argument("--control-fix")
    a.add_argument("--reproduce", nargs="*")
    a.add_argument("--serial", action="store_true")
    a.add_argument("--state")
    a.add_argument("--final", action="store_true")
    a.add_argument("--status", action="store_true")
    o = a.parse_args()
    if o.selftest is not None:
        return selftest(o.selftest)
    if o.timing_load:
        return timing_load(*map(float, o.timing_load[:4]), o.timing_load[4])
    if o.timing:
        got = time_and_project(timing_grids())
        write_json(RUN / "dev" / "timing.json", got)
        print(json.dumps(got, indent=1))
        return 0
    if o.freeze:
        if HERE.name == "scripts_frozen":
            raise SystemExit("refused: the freeze is made from the scripts folder")
        print("identity", freeze(HERE, HERE, o.again, o.control_fix))
        return 0
    if o.launch:
        return launch_detached()
    if o.driver:
        try:
            return driver(o.not_met_stands)
        except ControlFault as e:
            (RUN / "STOP").touch()
            return fault(e.args[1], e.args[0])
        except Exception:                                 # the running states are told to save; nothing more starts
            (RUN / "STOP").touch()
            return fault("the driver itself:\n" + traceback.format_exc())
    if o.status:
        return status()
    if o.serial or o.final:
        why = check_frozen()
        if why:
            raise SystemExit("REFUSED: " + "; ".join(why))
        try:
            return serial() if o.serial else final()
        except ControlFault as e:
            return fault(e.args[1], e.args[0])
    if o.state or o.reproduce:
        why = check_frozen()
        if why:
            raise SystemExit("REFUSED: " + "; ".join(why))
    if o.state:
        states, factor = run_states()
        s = next(x for x in states if x["id"] == o.state)
        return 1 if run_state(s, factor, stop=stop_word)["status"] == "fault" else 0
    if o.reproduce:
        return reproduce(o.reproduce)
    a.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
