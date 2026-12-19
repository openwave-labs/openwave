"""M5.75, the report: a reader of the run's result files (written by the frozen copies of m5_75_energy.py,
m5_75_descent.py and m5_75_run.py). It was written after the words, apart from the frozen set. It decides no word
and changes none, evaluates no energy, gradient or Hessian, and writes nothing into the run folder except its
matplotlib cache. It copies the words, the numbers and the prints into the tracked summary, draws the three figures
from the stored trails, contents and fields, and prints the tables of the findings page.

EQUATIONS (the plan's numbering, m5_75_task_details.md; implemented in the frozen scripts, read here)
    (F1) Delta^(n)[x] = E_PG^(n)[I_n X(x)] - E_PG^(n)[X_line], summed per sample, n_E = 3N
    (F4) |Delta^(2 n_E) - Delta^(n_E)| / (1e-3 |Delta^(n_E)| + 1e-12 |E_line|) <= 1
    (F5) |Delta_12^(n_E) - Delta^(n_E)| / (1e-4 |Delta^(n_E)| + 1e-12 |E_line|) <= 1
    (F6) the trust region: s = -(H + mu M)^{-1} g inside ||s||_M <= r, q = actual over predicted change
    (F7) w_m = ||P_m (x - x_line)||_G^2 / ||x - x_line||_G^2, f_top, m_bar = sum |m| w_m,
         Phi = Delta[x_start] - Delta[x], D = -Delta[x]
    (F8) the ladder's rule (A MINIMUM ON THE LADDER, MOVES TO THE GRID'S LIMIT, NOT DECIDED)
The quantities this reader derives from the stored numbers (no energy is evaluated):
    the energy after each step:   Delta_k = E_new of step k if it was accepted, else E of step k
    the fall per step:            (Delta_{k-1} - Delta_k) / |E_line|, its means over the last 10 and 50 steps
    the clauses of (F8):          each clause's inputs as the result files hold them, beside words.json's list
    the sections of O7 at the start: the ordered eigenvalues of diag(g, 0, 0, 1) + sum_e X_e E_e at the stored
                                  start's nodes with rho <= 0.5 (numpy's eigvalsh), checked against the stored
                                  sections of the stop recomputed the same way

READ, NOT RECOMPUTED (equation-to-code map of the record)
    (F1), (F4), (F5), O10         m5_75_energy.py   F1.delta, F1.check_f4, F1.check_f5, F1.o10
    R1, R2, the end test          m5_75_descent.py  trust_region, route_two, _end_test
    (F7), O8, O9, (F8), the words m5_75_run.py      weights_by_number, o8, o9, ladder_rule, words
    a run, its readouts           m5_75_run.py      run_item, end_readouts; M5.74's readouts and sections

MODES (the run folder defaults to ../checkpoints/m5_75/run, relative to this script)
    python3 -I -B m5_75_report.py --summary ../data/m5_75_summary.json
    python3 -I -B m5_75_report.py --figures ../plots
    python3 -I -B m5_75_report.py --tables OUT.md
    (any of them together; --kdir DIR names another run folder)
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KDEF = HERE.parent / "checkpoints" / "m5_75" / "run"
RES_ORDER = ("A24", "A36", "A48", "B24")
ANGLE_RUNGS = ("A24", "A36", "A48")
NPHI = {"A24": 24, "A36": 36, "A48": 48, "B24": 24}
SHIFTS = ("-1e-06", "-1e-05", "-0.0001")
KICK = {"dir": "pair-to-director", "time": "pair-to-time"}
O8_STEPS = ("10", "30", "100", "300")
NO_TRACK = ("wall_s", "started_epoch", "ended_epoch", "epoch", "traceback", "source", "mem_rule_values",
            "taken_epoch", "pool_ended_epoch", "cost", "before", "after", "serial_h", "slowest_h", "total_h",
            "projection_h")
FIRST_IDENTITY = "ed772a2424b0f8d59cda8e375021536b1f5d71421b9448e7da78ea03e932c2de"
G_T0 = 3.0

# the plan's section 8 table, the known answer and its bar, in plain notation (copied)
PLAN_KNOWN = {
    "C-1": "M5.74's C-1 with (F1) on 3N angles: IE-G within 1e-13 relative on the closed form on A and B at 24, 36, "
           "48 carrying angles",
    "C-2": "central differences of (F1) on toy fields carried by 24 angles with content at every number (seed 7581), "
           "within 1e-6 of the largest entry",
    "C-3": "M5.74's C-3, unchanged",
    "C-4": "(a) products with random vectors (seed 7582) against central differences of (F2) at a toy point with "
           "gaps of order one, within 1e-6; (b) at the closed form along Re[Z e^{i nu phi}] against the read's block, "
           "within 1e-10 relative, at nu = 1/2, 3/2, 7/2 and n = 0, 1, 3",
    "C-5": "20 decoupled double wells started exactly at the saddle: (i) an endpoint with every abs(y_i) within 1e-10 "
           "of 1 and the change within 1e-12 of -20; (ii) at y = 0 the end test reads not an endpoint, its count "
           "below -sigma_b equal to 20; (iii) a stable chain returns; (iv) M5.74's chain two-well: mirror endpoints, "
           "energies equal within 1e-9",
    "C-6": "on A24, the pair-to-director kick with n = 0, both signs by R1 to their ends or stops: every iterate of "
           "the - sign the image by D of the + sign's, equal to the bit (a signed zero read as zero), and the "
           "energies at the ends or stops equal to the bit",
    "C-7": "M5.74's C-7 with (F1), by R1: RETURNS TO THE LINE in the line's own sector at s = 0.01 and s = 1",
    "C-8": "M5.74's C-8, unchanged, at 24, 36 and 48 angles",
    "C-9": "M5.74's C-9 (a) to (e) with M5.74 section 14's bars; (f) w_m, f_top, m_bar on fields with planted spectra "
           "(seed 7584) within 1e-10; (g) the rule (F8) on planted sets, one meeting each outcome and one missing "
           "each clause; (h) O9 on fields with planted fractions in each radial band, within 1e-10",
    "C-10": "M5.74's C-10, with research/checkpoints/m5_74/run/ added to the listing",
    "C-11": "M5.74's 13 stops of path I with the perturbation: (F1) on each stop's own resolution rates every one "
            "above its start, and the ten found above the line above it; it reproduces that read's change on 4N "
            "angles within 1e-9 abs(E_line), and M5.73's lab-frame density on 3N lab angles agrees with (F1) within "
            "1e-9 abs(E_line)",
    "C-12": "the pin alone on the toy grid of 30 radii, u = (delta/4) cos 9 phi: (F4)'s ratio is 52.0, it must fail; "
            "with u = (delta/4)(2 + cos 9 phi) the ratio is 0 to round-off, it must pass",
    "C-13": "one ring at 24, 36, 48 angles, by R1 and R2: (a) MOVES TO THE GRID'S LIMIT (band minimum one wave at the "
            "top number, energy -M^4/6); (b) A MINIMUM ON THE LADDER (one wave at number 4, fall 32/3 on 24, larger "
            "by 3.4e-3 of it on 36 and 48); (c) MOVES TO THE GRID'S LIMIT; (c') from T3: endpoints at number 3 whose "
            "falls differ by 0.10 across the rungs, NOT DECIDED",
    "C-14": "the pin alone, u linear on element 15 crossing zero at t = 0.37: (F5)'s ratio 93.5, it must fail; the "
            "crossing at a node: the ratio 0 to round-off, it must pass",
}
PLAN_FAILING = {
    "C-1": "D_phi without (1/2) [J, .] (derived)",
    "C-2": "the gradient on the 3N samples taken at every third sample in place of the adjoint (derived)",
    "C-3": "M5.74's", "C-4": "the projection by the interpolation on N in place of 3N angles (derived)",
    "C-5": "(i) the step along negative curvature removed: the run stays at y = 0 for its 300 steps; (ii) the end test "
           "on the decrement alone: it reads an endpoint (derived)",
    "C-6": "M5.74's: a term breaking the flip, 1e-12 of the energy, linear in a13 at one node (derived)",
    "C-7": "M5.74's: the same start with the end test over all ten entries (derived)",
    "C-8": "M5.74's",
    "C-9": "the number of a periodic sample read as half-integer: (f) misses; the bands' edges shifted by one node: "
           "(h) misses (derived)",
    "C-10": "M5.74's", "C-11": "(F1) with n_E = N: it reproduces M5.74's ratings below the start (derived)",
    "C-12": "(F4) read against Delta^(n_E) itself in place of Delta^(2 n_E): it never fires (derived)",
    "C-13": "each case is another's failing input; and (F8) without its convergence clause reads (c') as A MINIMUM "
            "ON THE LADDER (derived)",
    "C-14": "(F5) read with 6 points on both sides: it never fires (derived)",
}
PLAN_GUARDS = {
    "C-1": "L1, L6, every energy", "C-2": "both routes", "C-3": "L2, L4, both routes", "C-4": "L4, L5, both routes",
    "C-5": "both routes, every endpoint", "C-6": "every word", "C-7": "the end test's return",
    "C-8": "the counts, L5", "C-9": "the readouts, every word", "C-10": "every word", "C-11": "the energy, every word",
    "C-12": "SAMPLING NOT HELD, every word", "C-13": "section 5, every word",
    "C-14": "RADIAL SAMPLING NOT HELD, every word",
}
CONTROLS = ("C-1", "C-2", "C-3", "C-4", "C-5", "C-6", "C-7", "C-8", "C-9", "C-10", "C-11", "C-12", "C-13", "C-14")

# the deviations and readings of the run's log, in the plan's terms (the reading as it stood after the fixes)
DEVIATIONS = [
    ("D-1", "reading", "the rules of the run: the task pages of M5.70 and M5.73, amendment 2 and both findings pages "
     "read in full before the code", "they were not read in full; they were consulted through M5.74's plan and "
     "findings, which cite every unchanged item, and through the scripts of record. A reader should check the carry "
     "against M5.70's section IV and M5.73's B (iii) directly"),
    ("D-2", "form", "Research body: \"importing M5.74's m5_74_kick.py and the scripts it imports unchanged\"",
     "M5.74's C-3, C-8, C-9 (a) to (e), its chain problem, its toy fields of C-2 and C-4 and its pool helpers live "
     "in m5_74_run.py and were imported from there unchanged, through the task before's run script"),
    ("D-3", "reading", "section 4: \"onto the radius by Newton's iteration on 1/||s||_M - 1/r\"",
     "no tolerance is named; the iteration ends when abs(||s||_M - r) <= 0.1 r or the 12 trials are spent, a step "
     "left outside the radius is scaled onto it; \"at the boundary\" read as ||s||_M >= 0.9 r; bisection uses every "
     "remaining trial"),
    ("D-4", "reading", "section 4: \"when the model's predicted decrease is below 10^3 rho ... q is no longer read\"; "
     "C-5 (i)'s failing input: \"the run stays at y = 0 for its 300 steps\"",
     "the strict reading of \"below\"; where the predicted decrease is not positive and the round-off rule does not "
     "apply (rho = 0), the step is rejected and the radius quartered. C-5's failing input stayed at y = 0 to its cap. "
     "On the record rho is positive"),
    ("D-5", "reading", "C-5: its metric M is not stated", "C-13's: the Hessian at the start shifted one above its "
     "lowest value (for the wells M = I); the chains with G = h, nu_0 = 1e-6, w from the generator seeded 7578"),
    ("D-6", "reading", "C-13: nu_0 and w for the ring are not stated", "nu_0 = 1e-6, w from 7578; the ring's integral "
     "read as the mean over the angles; G = 1/N per sample; S's size 1e-6 read as its root mean square; T3 a sine "
     "series; rho the sum over terms of the mean absolute per-sample term"),
    ("D-7", "reading", "C-7's failing input: \"the same start with the end test over all ten entries (derived)\"",
     "the full end test read at C-7's own end, where it must fail, with the count below -1e-5 printed; no separate "
     "run"),
    ("D-8", "reading", "C-4's failing input: \"the projection by the interpolation on N in place of 3N angles\"",
     "the Hessian projected from N angles against the differences of the (F1) gradient on 3N of part (a)"),
    ("D-9", "reading", "C-8: \"M5.74's C-8, unchanged, at 24, 36 and 48 angles\"", "M5.74's function at the block "
     "sizes 234, 354, 474; met only with L5 met on all four resolutions"),
    ("D-10", "reading", "C-9 (e)", "M5.74's (e) runs M5.74's word rule; this plan's rule on the two choices is read "
     "on the same planted pair as (e') beside it; both must read DIFFERENT"),
    ("D-11", "reading", "R2's trust region: \"it starts at a tenth of ||x_start - x_line||_M\"", "its start radius "
     "from R2's own last iterate; every fall counted from the run's own start, not the trust region's"),
    ("D-12", "reading", "C-7 guards \"the end test's return\"", "C-7 not met withholds every word that rests on an "
     "endpoint; MOVES TO THE GRID'S LIMIT, FALLS ON EVERY RUNG, NOT CONVERGED and NOT DECIDED stand under it"),
    ("D-13", "reading", "section 4's table: ENERGY ROSE \"reads a code fault\"; section 7, the energy, rule 2",
     "ENERGY ROSE is the run's recorded outcome and gives the word by rule 2; an exception or a value that is not "
     "finite is the code fault"),
    ("D-14", "reading", "section 4's table: \"its last state that met the check is printed and enters no rule\"",
     "a miss at the end or stop of a route turns the run's word to SAMPLING NOT HELD or RADIAL SAMPLING NOT HELD, "
     "the route's word kept beside; the last state that met the check is the record's state, the state that missed "
     "saved beside"),
    ("D-15", "form", "the development tests", "a toy chain replaces the stored line only under a test folder with a "
     "test switch set; cut.json may carry two test caps that the cut order never writes"),
    ("D-16", "form", "the toys' metric", "shifted one above the toy's lowest value; the record's shift stays 10"),
    ("D-17", "reading", "section 4, a sector's own minimum", "read in both grades on the run's own sector; where "
     "H + sigma_b G fails over all entries and factorizes over the sector, the 30 Newton steps run on the sector"),
    ("D-18", "reading", "R2: \"Cap 10000 evaluations\"", "scipy's L-BFGS-B checks its cap between line searches, so "
     "the first phase can pass 10000 evaluations by a line search's length; the count is printed"),
    ("D-19", "form", "(F2): \"each element's three ring blocks are multiplied by the ring's interpolation matrix "
     "before the band is formed\"", "P^T B P formed term by term on the carried numbers; equal in exact arithmetic "
     "to the literal form, not to the bit (within 1.8e-15 of the largest entry on a toy)"),
    ("D-20", "form", "section 4: the counts at three shifts", "the ring blocks cut from the band in place of a second "
     "assembly, held equal to the assembled blocks on a toy"),
    ("D-21", "reading", "section 4's table keeps \"REACHES THE WALL, AT THE INNER CUT (M5.74 section 4, unchanged)\"; "
     "section 7, the end, rule 7", "either flag at the grid's limits on any rung means the ladder's outcome is not "
     "A MINIMUM ON THE LADDER"),
    ("D-22", "reading", "section 4: \"if it reaches 10^4 times its start first\"", "the start is the run's first "
     "radius; the radius printed at every step"),
    ("D-23", "reading", "section 4: \"the lowest value and its predicted decrease printed\"", "the least shift at which "
     "H + mu G factorizes, bisected to three digits, printed with its bracket"),
    ("D-24", "reading", "section 4: a sector's own minimum", "after the sector's Newton steps the kept state is read "
     "again over all ten entries; a grade met there is an endpoint"),
    ("D-25", "reading", "section 5: MOVES reads A24, A36 and A48; \"B24 enters the first outcome and is printed beside "
     "the second\"", "a sampling miss on B24 or on R2 does not withhold MOVES TO THE GRID'S LIMIT or FALLS ON EVERY "
     "RUNG; for the sampling misses only"),
    ("D-26", "reading", "M5.74 section 6, the second seed", "where a second-seed run reached no endpoint, or another "
     "endpoint, the word on the two choices reads NOT DECIDED with its reason; the qualifier and the flags carried "
     "into the sentences"),
    ("D-27", "reading", "C-13: S, \"equal content at every carried number\"", "each number as cos(m phi + theta_m), "
     "the constant term with the same content, its sign from the drawn phase, scaled to the root mean square 1e-6"),
    ("D-28", "reading", "section 8: \"between tries only a defect of the control's own script may change\"",
     "a tries log outside every read; a retry compares every top-level definition of the twelve frozen files and "
     "refuses a change outside the control's own code; none was taken"),
    ("D-29", "reading", "section 8, the controls", "a control is met only when its known answer is met and its failing "
     "input fails; C-12's and C-14's failing inputs run through the record's own check functions"),
    ("D-30", "reading", "M5.74 section 8, the scripts and stored files", "every record carries the frozen identity, "
     "a record of another is refused; C-10's second listing taken at every exit of the driver, the final process "
     "reading the one taken after the pool"),
    ("D-31", "reading", "section 9's order", "C-8's constructed blocks ran before the carries, its L5 part read after "
     "them"),
    ("D-32", "reading", "the wall cap", "the serial process honors it before each of its parts"),
    ("D-33", "reading", "section 8: \"no control is run on its own input before the freeze\"", "six inputs ran at a "
     "control's own input before the freeze (listed in section 7 of these findings), each recorded with its reading"),
    ("D-34", "reading", "section 7, the energy, rule 2: \"ENERGY ROSE\", with no limit to the runs a word needs",
     "ENERGY ROSE on any run started from a kick gives that kick's energy word NOT DECIDED; likewise the pre-test not "
     "MET on any resolution"),
    ("D-35", "reading", "M5.74 section 8, a code fault", "a predicted decrease, an energy, a gradient, a decrement or a "
     "Hessian that is not finite is a code fault, never a rejected step"),
    ("D-36", "form", "section 9: \"four banded arrays declared per run\"", "at most four banded arrays held also "
     "through the sector's Newton steps and the re-read"),
    ("D-37", "form", "C-10's failing input", "the record's own listing function on a toy folder with one byte "
     "changed"),
    ("D-38", "deviation", "M5.74 section 8's row \"a code fault\", kept by section 9: \"an exception, or a value that "
     "is not finite where a finite one is required: a guard is written that changes no arithmetic of an evaluation "
     "that did not raise, and the run repeats from the start; both reads are kept; the record is the second read "
     "when every number the first completed is identical in the second, the first otherwise, with the differences "
     "listed\"", "the defect of the launcher's gate raised no exception and gave no value that was not finite, and no "
     "rule of the plan covers a defect of the launcher; a decision of the run took this row as the nearest written "
     "rule: the gate fixed (with the other hunks of section 11's list), the first read kept whole, the read repeated "
     "from the start under a new identity, the two compared"),
]

DEVIATIONS.append(("E-1", "reading", "section 7, the end: \"Each word is given by the first line of its list that applies\"; "
                   "rule 3 (R1 and R2 apart) stands before rule 6 (MOVES TO THE GRID'S LIMIT)", "the rule that the routes "
                   "end apart read before the rule of MOVES, as the list orders them; an edit made before the freeze, "
                   "logged with the fixes and without a number of its own"))

DEVIATIONS += [
    ("E-2", "reading", "section 8: \"a control not met after three tries\"; M5.74 section 8's code-fault row: \"both reads "
     "are kept\"", "the tries of the first read, repeated from the start (D-38), are not counted: every serial control "
     "ran a counted first try under the second identity, its first-read entry kept in the tries log"),
    ("E-3", "reading", "section 4: \"when the model's predicted decrease is below 10^3 rho ... q is no longer read\"",
     "until the fixes before the freeze the code read \"at most\" (D-4's first form): C-5's failing input then ended "
     "SHALLOW SADDLE AT ROUND-OFF after 7 steps at y = 0 in place of staying there for its 300 steps; no record ran "
     "under that form"),
    ("E-4", "omission", "definition of done: \"every readout of section 6 printed for every run\"; M5.74's O2: \"the "
     "radial profiles of the angle averages and of the largest deviation at each radius\"", "the radial profiles of O2 "
     "were dropped from every run's record (run_item's end_readouts) and are printed for no run"),
    ("E-5", "record", "section 8: a try is a reading of the control", "C-6's tries entry (met, known answer met) was "
     "written at the start of the pool by the serial process, from its failing input alone, before the two signs had "
     "run; C-6's reading was made by the final process after the pool, where it was met"),
]

# per row: the direction against the plan's words, and what rests on the reading
DEV_DIR = {
    "D-1": ("laxer", "none"), "D-2": ("neutral", "none"), "D-3": ("laxer: a tolerance the plan does not name", "none"),
    "D-4": ("neutral: the plan's word read strictly", "C-5's met"), "D-5": ("neutral", "C-5's met"),
    "D-6": ("neutral", "C-13's met"), "D-7": ("laxer: C-7's failing input read at C-7's own end, not run as a run of "
                                               "its own as the task before ran it", "C-7's met"),
    "D-8": ("neutral", "C-4's met"), "D-9": ("stricter", "C-8's met"), "D-10": ("stricter", "C-9's met"),
    "D-11": ("neutral", "none"), "D-12": ("stricter", "the words resting on an endpoint (none given)"),
    "D-13": ("neutral", "none"), "D-14": ("neutral", "none"), "D-15": ("neutral", "none"), "D-16": ("neutral", "none"),
    "D-17": ("neutral", "none"), "D-18": ("laxer: 10001 evaluations against a cap of 10000", "none"),
    "D-19": ("neutral", "none"), "D-20": ("neutral", "none"), "D-21": ("stricter", "the ladder's outcome (not reached)"),
    "D-22": ("neutral", "none"), "D-23": ("neutral", "none"), "D-24": ("neutral", "none"),
    "D-25": ("laxer", "MOVES TO THE GRID'S LIMIT, FALLS ON EVERY RUNG (not reached)"), "D-26": ("stricter", "none"),
    "D-27": ("neutral", "C-13's met"), "D-28": ("stricter", "none"), "D-29": ("stricter", "every control's met"),
    "D-30": ("stricter", "none"), "D-31": ("neutral", "none"), "D-32": ("stricter", "none"),
    "D-33": ("neutral: a disclosure", "none"), "D-34": ("stricter", "the energy words (not reached)"),
    "D-35": ("stricter", "none"), "D-36": ("neutral", "none"), "D-37": ("stricter", "C-10's met"),
    "D-38": ("outside the plan's rules: a deviation", "the record is the second read"), "E-1": ("neutral", "none"),
    "E-2": ("laxer", "the tries of every serial control"), "E-3": ("neutral: before the freeze", "none"),
    "E-4": ("laxer", "none"), "E-5": ("laxer: a record written before its reading", "none"),
}

# the first launch's defect and the diff between the two frozen sets, hunk by hunk (K/tries/event_1_repeat_read.diff)
FIRST_LAUNCH = dict(
    row=("M5.74 section 8, the run rule \"a code fault\": \"an exception, or a value that is not finite where a finite "
         "one is required: a guard is written that changes no arithmetic of an evaluation that did not raise, and the "
         "run repeats from the start; both reads are kept; the record is the second read when every number the first "
         "completed is identical in the second, the first otherwise, with the differences listed\""),
    what=("the launcher's gate (not_run_reason) read an empty list of a vector's misses as \"the vector not "
          "recomputed\"; it raised no exception and gave no value that was not finite; the driver wrote CHECKS_NOT_MET "
          "naming C-6 after the serial part; no run of the pool started"),
    hunks=[
        ("1", "not_run_reason", "the gate's fallback only where a vector's record or its list of misses is absent"),
        ("2", "words", "a missing pair-to-spectator amplitude no longer read as decayed in the end word's sentence of "
         "SPLITS THE SPECTATOR PAIR (no endpoint was reached, so no word of the record went through it)"),
        ("3, 4", "run_control", "the tries of a read repeated from the start not counted; the try number written "
         "accordingly"),
        ("5", "the driver", "the misses counted for CHECKS_NOT_MET leave out the repeated read's tries"),
        ("6", "selftest_fixes_launcher", "a test case: a repeated read is not a try"),
        ("7, 8, 9", "selftest_gate", "a new selftest part on the gate, the pool's schedule and the missing amplitude, "
         "and its entry in the list of parts"),
    ])

# the three readings of the code before the run (each report's own count, by severity)
CODE_READS = [
    dict(reading="first, by a second reader with tests of its own, before anything ran on the stored line (sections 1 to 4 and the "
         "controls C-1 to C-5, C-11 to C-14)", blocker=1, major=2, minor=9),
    dict(reading="second, by a third reader with tests of its own, before anything ran on the stored line (sections 5 to 9 and the "
         "controls C-6 to C-10)", blocker=3, major=7, minor=6),
    dict(reading="third, by a fourth reader, after the fixes: its table marks 20 of the 25 fixed items closed and 5 "
         "in part, and it raised 10 points of its own", blocker=1, major=5, minor=4),
]
CODE_READS_MERGE = ("the first two readings listed 12 and 16 points, 28 in all; overlapping points were merged into 26 "
                    "numbered items for the fixes, of which 25 were fixed and one (the cut order read literally at "
                    "three times the measured costs) needed no change; the third reading checked those 25 items and "
                    "raised 10 points, all fixed; two edits of the words followed, then the gate's fix at the first "
                    "launch")

# what the code reads before the run changed, by point (the run's log; in the plan's terms)
FIXES = [
    ("first and second readings", "a stop inside the round-off rule's Newton steps saved the start of those steps: "
     "the current state saved, a resume equal to the bit"),
    ("first and second readings", "records of another frozen set could be reused: every record carries the identity, "
     "another is refused, the freeze refuses a filled record folder"),
    ("first and second readings", "a flag at the inner cut on every rung still gave FALLS and SPLITS: either flag at "
     "the grid's limits excludes A MINIMUM ON THE LADDER (D-21)"),
    ("first and second readings", "the memory rule under-counted: at most four banded arrays held, counted on toys"),
    ("first and second readings", "the three-tries rule could not run: a tries log outside the reads, a retry mode"),
    ("first and second readings", "a code fault and ENERGY ROSE told apart (D-13); C-10's second listing on every "
     "exit"),
    ("first and second readings", "a lock against a second driver"),
    ("first and second readings", "a C-7 miss withheld no word: it withholds every word resting on an endpoint "
     "(D-12)"),
    ("first and second readings", "a control met only when its failing input fails (D-29)"),
    ("first and second readings", "C-5 (iv) scored by M5.74's mirror bar"),
    ("first and second readings", "each control record carries the plan's Already Read text"),
    ("first and second readings", "the inputs run before the freeze at a control's own input listed (D-33)"),
    ("first and second readings", "the round-off threshold read strictly (D-4)"),
    ("first and second readings", "the radius bound read from the run's first radius, the radius printed (D-22)"),
    ("first and second readings", "the lowest value at a shallow saddle bisected to three digits (D-23)"),
    ("first and second readings", "a sector's own minimum read again over all entries (D-24)"),
    ("first and second readings", "the last state that met a missed check kept (D-14)"),
    ("first and second readings", "MOVES and the runs it needs (D-25)"),
    ("first and second readings", "the second seed and the flags carried into the sentences (D-26)"),
    ("first and second readings", "C-13's start S (D-27)"),
    ("first and second readings", "a missing reading makes a clause not met, never a crash"),
    ("first and second readings", "C-6's record of iterates across resumes"),
    ("first and second readings", "the serial process honors the wall cap (D-32)"),
    ("first and second readings", "C-8's constructed blocks in section 9's order (D-31)"),
    ("first and second readings", "a solve on a missing factor raises"),
    ("third reading", "C-10's second listing could be stale: retaken at every exit (D-30)"),
    ("third reading", "the retry refuses a change outside the control's own code (D-28)"),
    ("third reading", "ENERGY ROSE read on every run of a kick (D-34)"),
    ("third reading", "four banded arrays also in the sector's re-read (D-36)"),
    ("third reading", "one more input run before the freeze at a control's own input listed, C-9 (g) (D-33)"),
    ("third reading", "C-10's failing input through the record's own listing function (D-37)"),
    ("third reading", "a decrement not committed twice after a stop in the sector's grading"),
    ("third reading", "a lock per item"),
    ("third reading", "a value that is not finite is a code fault (D-35)"),
    ("third reading", "D-12 states what stands under a C-7 miss"),
    ("a last read of the words", "the end's rule 3 (R1 and R2 apart) read before its rule 6 (MOVES)"),
    ("a last read of the words", "abs(E_line) in every bar of section 7"),
    ("the launcher's gate, at the first launch", "an empty list of misses read as \"the vector not recomputed\": the "
     "fallback only where the record or its list is absent; a missing A_ps not read as decayed"),
]

# the six inputs that ran at a control's own input before the freeze (from each control record's read_before_freeze)
BEFORE_FREEZE_KEYS = (("C-1", None), ("C-5", None), ("C-9", "(a) to (e)"), ("C-9", "(g)"), ("C-10", None),
                      ("C-14", None))


def rj(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_KSTR = None


def clean(x):
    """drop clock and cost fields (no wall time, clock time or memory number goes into the summary); absolute paths
    written relative to the research folder"""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in NO_TRACK}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, str) and _KSTR and _KSTR in x:
        return x.replace(_KSTR, "checkpoints/m5_75/run")
    return x


def g(x, n=6):
    """a number rounded to n significant digits (the per-step route parameters only)"""
    if x is None or not isinstance(x, (int, float)) or isinstance(x, bool) or x == 0 or not math.isfinite(x):
        return x
    return float(f"{x:.{n}g}")


def fm(x, n=3):
    """a number as the page prints it: n significant digits, a typographic minus"""
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        s = str(x)
    else:
        if x == 0:
            return "0"
        s = f"{x:.{n}g}"
        if "e" in s:
            m, e = s.split("e")
            s = f"{m}e{e[0]}{e[1:].lstrip('0').rjust(2, '0')}"
    return s.replace("-", "\u2212", 1) if s.startswith("-") else s


def fe(x, n=3):
    """a number in a table cell as math-free text, the exponent written e-05"""
    return fm(x, n)


# ----------------------------------------------------------------------------------------------- the record, read
def read_record(K):
    global _KSTR
    K = Path(K)
    _KSTR = str(K.resolve())
    I = K / "items"
    w = rj(I / "words.json")
    rec = dict(words=w, K=K)
    rec["identity"] = (K / "scripts_frozen" / "IDENTITY.txt").read_text().strip()
    rec["hashes"] = rj(K / "scripts_frozen" / "hashes.json")["hashes"]
    rec["carry"] = {r: rj(I / f"carry_{r}.json") for r in RES_ORDER}
    rec["control_files"] = {f.stem: rj(f) for f in sorted((I / "controls").glob("C-*.json"))}
    rec["tries"] = rj(K / "tries" / "log.json")
    rec["cut"] = rj(I / "cut.json")
    rec["timing"] = rj(I / "timing.json")
    rec["serial"] = rj(I / "serial.json")
    rec["c10"] = dict(listing_1=rj(I / "c10_listing_1.json"),
                      second=[rj(f) for f in sorted((I / "c10_second").glob("listing_*.json"))],
                      for_final=rj(I / "c10_for_final.json"))
    rec["results"] = {}
    for d in sorted(I.iterdir()):
        if d.is_dir() and (d / "result.json").exists():
            rec["results"][d.name] = rj(d / "result.json")
    rec["log_words"] = {}
    for ln in (K / "driver_log.txt").read_text().splitlines():
        m = re.search(r"end (\S+) rc (\d+) word (.+)$", ln)
        if m:
            rec["log_words"][m.group(1)] = m.group(3)
    rec["read_1"] = K / "read_1"
    return rec


def compare_reads(rec):
    """the first read (kept whole under read_1) against the record: every number of the control records, the four
    carries and the cut record, wall times, epochs, paths and identities left out"""
    K = rec["K"]
    skip = set(NO_TRACK) | {"identity", "path", "read", "diff", "read_moved_to"}

    def flat(d, p=""):
        out = {}
        if isinstance(d, dict):
            for k, v in d.items():
                if k in skip:
                    continue
                out.update(flat(v, f"{p}.{k}" if p else k))
        elif isinstance(d, list):
            for i, v in enumerate(d):
                out.update(flat(v, f"{p}[{i}]"))
        else:
            out[p] = d
        return out
    names = sorted({"controls/" + f.name for f in (K / "read_1" / "items" / "controls").glob("*.json")} |
                   {"controls/" + f.name for f in (K / "items" / "controls").glob("*.json")} |
                   {f"carry_{r}.json" for r in RES_ORDER} | {"cut.json"})
    diffs = []
    compared = 0
    for n in names:
        a, b = K / "read_1" / "items" / n, K / "items" / n
        if not (a.exists() and b.exists()):
            diffs.append(dict(file=n, difference="present in one read only",
                              in_first=a.exists(), in_second=b.exists()))
            continue
        fa, fb = flat(rj(a)), flat(rj(b))
        compared += 1
        for k in sorted(set(fa) | set(fb)):
            if k.endswith("try_n") or k.endswith("state"):
                continue
            if fa.get(k) != fb.get(k):
                diffs.append(dict(file=n, field=k, first=fa.get(k), second=fb.get(k)))
    ta, tb = rj(K / "read_1" / "items" / "timing.json"), rj(K / "items" / "timing.json")
    ca, cb = rj(K / "read_1" / "items" / "cut.json"), rj(K / "items" / "cut.json")
    hours_differ = dict(timing_unit_wall_times=any(ta[r][k] != tb[r][k] for r in RES_ORDER for k in ta[r]
                                                   if isinstance(ta[r][k], float)),
                        projection=ca.get("before") != cb.get("before"),
                        counts_and_sizes_equal=all({k: v for k, v in ta[r].items() if not isinstance(v, float)} ==
                                                   {k: v for k, v in tb[r].items() if not isinstance(v, float)}
                                                   for r in RES_ORDER))
    return dict(files_compared=compared, differences=diffs, n_differences=len(diffs), hours_differ=hours_differ,
                rule=("M5.74 section 8's code-fault row: \"the record is the second read when every number the first "
                      "completed is identical in the second, the first otherwise, with the differences listed\""))


# ----------------------------------------------------------------------------------------------- per run facts
def state_trail(h, E0):
    S = [E0]
    for x in h:
        S.append(x["E_new"] if x["accepted"] else x["E"])
    return S


def o8_compact(o):
    if not o:
        return None
    return dict(f_top=o["f_top"], f_top_periodic=o["f_top_periodic"], f_top_anti=o["f_top_anti"], m_bar=o["m_bar"],
                w_periodic=o["w_p"], w_anti=o["w_a"])


def run_facts(rec, rid):
    r = rec["results"][rid]
    sp = r["spec"]
    f = dict(id=rid, route=sp["route"], res=sp["res"], vec=sp.get("vec"), sign=sp.get("sign"), seed=sp.get("seed"),
             kind=sp.get("kind"), word=r.get("word"), grade=r.get("grade"), reason=r.get("reason"),
             decrement=r.get("decrement"))
    if sp["route"] == "C7":
        f.update(clean({k: r.get(k) for k in ("a", "dist_G", "dist_over_a", "dE", "returns", "c7_word",
                                              "failing_input", "steps", "n_sector")}), s=sp.get("s"))
        return f
    EL = abs(r["E_line"])
    ro = r["route"]
    h = ro["history"] or []
    E0 = r["E_start_tr"]
    S = state_trail(h, E0)
    dl = [S[i + 1] - S[i] for i in range(len(S) - 1)]
    cap = 100 if sp["route"] == "R2" else 300
    rd = r["readouts"]
    o8s = ro.get("o8_steps") or {}
    f.update(
        cap=cap, steps=ro["steps"], accepted=ro["accepted"], negative_curvature_steps=ro["negcurv"],
        factorizations=ro["nfact"], solve_pairs=ro["nsolve"], resumes=ro["resumes"], r_start=ro["r_start"],
        a=r["a"], n_scale=r["n_scale"], nu0=r["nu0"], n_norm_G=r["n_norm_G"],
        E_line=r["E_line"], Delta_start=r["dE_start"], Delta_start_of_trust_region=E0, Delta_stop=r["Delta_end"],
        E_end=r["E_end"], Phi=r["Phi"], D=r["D"], fall_rel=r["Phi"] / EL, drop_rel=r["D"] / EL,
        start_below_line_rel=-r["dE_start"] / EL,
        step_fall_last_rel=(-dl[-1] / EL) if dl else None,
        step_fall_mean10_rel=(-sum(dl[-10:]) / min(10, len(dl)) / EL) if dl else None,
        step_fall_mean50_rel=(-sum(dl[-50:]) / min(50, len(dl)) / EL) if dl else None,
        step_fall_first50_rel=(-sum(dl[:50]) / min(50, len(dl)) / EL) if dl else None,
        steps_that_rose=sum(1 for x in dl if x > 0), last10_all_falling=bool(dl) and all(x < 0 for x in dl[-10:]),
        step_change_mean10_rel=(sum(dl[-10:]) / min(10, len(dl)) / EL) if dl else None,
        step_change_mean50_rel=(sum(dl[-50:]) / min(50, len(dl)) / EL) if dl else None,
        ended_on_a_rejected_step=bool(h) and not h[-1]["accepted"],
        first_step=(dict(Delta_trial=h[0]["E_new"], Delta_trial_rel=h[0]["E_new"] / EL, q=h[0].get("q"),
                         mu=h[0].get("mu"), accepted=h[0]["accepted"]) if h else None),
        f4_difference_first_last_rel=([abs(r["f4"][0]["d_2nE"] - r["f4"][0]["d_nE"]) / EL,
                                       abs(r["f4"][-1]["d_2nE"] - r["f4"][-1]["d_nE"]) / EL] if r.get("f4") else None),
        energy_rose=r["energy_rose"], rose_at_end=r.get("rose_at_end"), checks_held_every=r.get("checks_held_every"),
        other_count=r.get("other_count"), end_sha256=r["end_sha256"],
        energy_at_every_step=S,
        per_step=dict(
            r=[g(x["r"]) for x in h], q=[g(x.get("q")) for x in h], mu=[g(x.get("mu")) for x in h],
            predicted_decrease=[g(x.get("pred")) for x in h], accepted="".join("1" if x["accepted"] else "0" for x in h),
            trials=[len(x.get("trials") or []) for x in h],
            kind=[{"onto the radius": "o", "bisection": "b", "bisection, then onto the radius": "B"}.get(x["kind"],
                                                                                                    x["kind"])
                  for x in h],
            negative_curvature=[x["step"] for x in h if "negative_curvature" in x],
            lowest_value_of_the_completion=[g(x["negative_curvature"]["lowest"]) for x in h
                                            if "negative_curvature" in x]),
        f4=[[x["step"], g(x["ratio"], 4), g(x["d_2nE"] - x["d_nE"], 4)] for x in (r.get("f4") or [])],
        f4_max_ratio=max([x["ratio"] for x in (r.get("f4") or [])] or [None]) if r.get("f4") else None,
        f5=clean(r.get("f5") or []),
        checks_at_end=clean(r.get("checks_at_end")),
        o8_start=o8_compact(r.get("o8_start")), o8_steps={k: o8_compact(o8s.get(k)) for k in O8_STEPS if k in o8s},
        o8_stop=o8_compact(rd["o8"]), o9=rd["o9"], o10=rd["o10"], flags=rd["flags"],
        wall_fraction=rd["wall_fraction"], cut_fraction=rd["cut_fraction"],
        m574_readouts=clean(rd["m574_readouts"]),
        counts={s: rd["counts"][s]["count"] for s in SHIFTS},
        counts_singular={s: rd["counts"][s]["singular"] for s in SHIFTS},
        line_count_L5=rec["carry"][sp["res"]]["checks"]["L5"]["count"])
    if r.get("phase1"):
        p = r["phase1"]
        f["phase1"] = dict(message=p["message"], iterations=p["iterations"], evaluations=p["evaluations"],
                           Delta_end=p["E_end"],
                           f4=[[x["it"], x["nf"], g(x["ratio"], 4), x["d_nE"], g(x["d_2nE"] - x["d_nE"], 4)]
                               for x in p.get("f4") or []],
                           f4_max_ratio=max([x["ratio"] for x in p.get("f4") or []] or [None]))
    if "hashes" in r:
        f["iterate_hashes_count"] = len(r["hashes"])
    return f


# ----------------------------------------------------------------------------------------------- the ladder's clauses
def ladder_clauses(rec, vec):
    """each clause of (F8) with its inputs as the result files hold them (a print beside words.json's own lists)"""
    R = {res: rec["results"][f"R1_{res}_{vec}+"] for res in RES_ORDER}
    EL = abs(rec["carry"]["A24"]["E_line"])
    r2 = rec["results"][f"R2_A24_{vec}+"]
    ends = {res: R[res]["word"] for res in RES_ORDER}
    ft = {res: R[res]["readouts"]["o8"]["f_top"] for res in RES_ORDER}
    mb = {res: R[res]["readouts"]["o8"]["m_bar"] for res in RES_ORDER}
    Phi = {res: R[res]["Phi"] for res in RES_ORDER}
    Dl = {res: R[res]["Delta_end"] for res in RES_ORDER}
    held = {res: R[res]["checks_held_every"] for res in RES_ORDER}
    flags = {res: R[res]["readouts"]["flags"] for res in RES_ORDER}
    conv = {res: abs(Phi[res] - Phi["A48"]) / Phi["A48"] for res in ("A24", "A36")}
    resolved = {res: Phi[res] > 1e-2 * abs(Dl[res]) + 1e-11 * EL for res in ANGLE_RUNGS}
    rows = [
        dict(outcome="A MINIMUM ON THE LADDER", clause="an endpoint on every resolution",
             inputs={res: ends[res] for res in RES_ORDER}, met=all(ends[r_] == "ENDPOINT" for r_ in RES_ORDER)),
        dict(outcome="A MINIMUM ON THE LADDER", clause="no flag AT THE ANGULAR LIMIT or AT THE INNER CUT (D-21)",
             inputs=flags, met=not any(flags[r_] for r_ in RES_ORDER)),
        dict(outcome="A MINIMUM ON THE LADDER", clause="the description agreeing across the four",
             inputs="no endpoint on any resolution", met=None),
        dict(outcome="A MINIMUM ON THE LADDER", clause="f_top <= 1e-3 on each", inputs=ft,
             met=all(ft[r_] <= 1e-3 for r_ in RES_ORDER)),
        dict(outcome="A MINIMUM ON THE LADDER", clause="the fall converged: abs(Phi_r - Phi_48) <= 1e-2 Phi_48, "
             "r = 24, 36", inputs=conv, met=all(v <= 1e-2 for v in conv.values())),
        dict(outcome="A MINIMUM ON THE LADDER", clause="R2 on A24 at the same endpoint",
             inputs=dict(R1=R["A24"]["word"], R2=r2["word"]), met=False),
        dict(outcome="MOVES TO THE GRID'S LIMIT", clause="on A24, A36, A48 an end or a stop with (F4) and (F5) held at "
             "every check", inputs={res: held[res] for res in ANGLE_RUNGS}, met=all(held[r_] for r_ in ANGLE_RUNGS)),
        dict(outcome="MOVES TO THE GRID'S LIMIT", clause="f_top >= 0.1 on each",
             inputs={res: ft[res] for res in ANGLE_RUNGS}, met=all(ft[r_] >= 0.1 for r_ in ANGLE_RUNGS)),
        dict(outcome="MOVES TO THE GRID'S LIMIT", clause="m_bar_36 / m_bar_24 >= 1.25", inputs=mb["A36"] / mb["A24"],
             met=mb["A36"] / mb["A24"] >= 1.25),
        dict(outcome="MOVES TO THE GRID'S LIMIT", clause="m_bar_48 / m_bar_36 >= 1.16", inputs=mb["A48"] / mb["A36"],
             met=mb["A48"] / mb["A36"] >= 1.16),
        dict(outcome="MOVES TO THE GRID'S LIMIT", clause="a fall resolved above the sampling: Phi > 1e-2 "
             "abs(Delta) + 1e-11 abs(E_line) on each",
             inputs={res: [Phi[res], 1e-2 * abs(Dl[res]) + 1e-11 * EL] for res in ANGLE_RUNGS},
             met=all(resolved.values())),
    ]
    if not rows[0]["met"]:
        # the plan reads these clauses on endpoints (section 5): with no endpoint they are not read; the inputs stay
        # in the row as prints
        for row in rows[1:6]:
            row["met_on_the_numbers"] = row["met"]
            row["met"] = None
    return dict(rows=rows, m_bar=mb, f_top=ft, Phi=Phi, Delta=Dl)


# ----------------------------------------------------------------------------------------------- sections
def node_sections(X, nr):
    """O7's five quantities from a stored field at its first nr radial nodes (rho <= 0.5): the ordered eigenvalues of
    diag(g, 0, 0, 1) + sum_e X_e E_e (the ten entries of M5.73's entry_matrices)"""
    import numpy as np
    E = np.zeros((10, 4, 4))
    E[0, 1, 1] = E[0, 2, 2] = 1.0
    E[1, 1, 1], E[1, 2, 2] = 1.0, -1.0
    for e, (i, j) in {2: (1, 2), 3: (0, 0), 4: (3, 3), 5: (0, 3), 6: (1, 3), 7: (2, 3), 8: (0, 1), 9: (0, 2)}.items():
        E[e, i, j] = E[e, j, i] = 1.0
    Xs = X[:nr]
    M = np.diag([G_T0, 0.0, 0.0, 1.0]) + np.einsum("kje,eab->kjab", Xs, E)
    lam = np.linalg.eigvalsh(M)
    return dict(l3=lam[..., 2] - 1.0, l4=lam[..., 3] - G_T0, halfgap=0.5 * (lam[..., 1] - lam[..., 0]),
                w_dir=np.hypot(Xs[..., 6], Xs[..., 7]), w_time=np.hypot(Xs[..., 8], Xs[..., 9]))


def sections_check(rec):
    import numpy as np
    out = {}
    for vec in ("dir", "time"):
        for res in RES_ORDER:
            rid = f"R1_{res}_{vec}+"
            d = rec["K"] / "items" / rid
            z = np.load(d / "sections.npz", allow_pickle=False)
            X = np.load(d / "end.npz", allow_pickle=False)["X"]
            mine = node_sections(X, len(z["r"]))
            out[rid] = max(float(np.max(np.abs(mine[k] - z[k]))) for k in mine)
    return out


# ----------------------------------------------------------------------------------------------- consistency
def consistency(rec):
    K, w, out = rec["K"], rec["words"], []

    def add(what, ok, detail=""):
        out.append(dict(check=what, holds=bool(ok), detail=detail))
    ids = set()
    for f in sorted((K / "items").rglob("*.json")):
        if f.name == "c10_listing_1_files.json":
            continue
        d = rj(f)
        if isinstance(d, dict) and "identity" in d:
            ids.add(d["identity"])
    add("every record under items/ carries the frozen identity", ids == {rec["identity"]}, f"{len(ids)} identity")
    lines = "".join(f"{h}  {n}\n" for n, h in sorted(rec["hashes"].items()))
    add("the identity is the sha256 over the sorted per-file sha256 lines",
        hashlib.sha256(lines.encode()).hexdigest() == rec["identity"])
    diff = [n for n, h in rec["hashes"].items() if not (HERE / n).exists() or sha(HERE / n) != h]
    add("the tracked scripts equal their frozen copies", not diff, ", ".join(diff))
    bad = [rid for rid, lw in rec["log_words"].items() if str(rec["results"][rid].get("word")) != lw]
    add("the driver log's word of every run equals its result", not bad and len(rec["log_words"]) == 18,
        f"{len(rec['log_words'])} ends logged")
    bad, nchk = [], 0
    for rid, r in rec["results"].items():
        if r["spec"]["route"] == "C7":
            continue
        h = r["route"]["history"] or []
        S = state_trail(h, r["E_start_tr"])
        if any(h[i + 1]["E"] != S[i + 1] for i in range(len(h) - 1)) or S[-1] != r["E_end"]:
            bad.append(rid)
        st = {x["step"]: S[x["step"]] for x in h}
        for x in r.get("f4") or []:
            nchk += 1
            if x["d_nE"] != st[x["step"]]:
                bad.append(f"{rid} (F4) at step {x['step']}")
        if len(h) and r["route"]["negcurv"] != sum(1 for x in h if "negative_curvature" in x):
            bad.append(f"{rid} negcurv")
    add("the energy trail of every run is one chain (each step starts where the last ended, the last is E_end), and "
        "every (F4) check's value on 3N angles equals the energy after its step", not bad,
        f"{nchk} checks; " + ", ".join(bad[:5]))
    bad = [rid for rid, r in rec["results"].items() if r["spec"]["route"] == "R1" and
           (r["route"]["o8_steps"] or {}).get("300", {}).get("f_top") != r["readouts"]["o8"]["f_top"]]
    add("O8 at step 300 equals O8 at the stop on every R1 run", not bad, ", ".join(bad))
    bad = [rid for rid, r in rec["results"].items() if r["spec"]["route"] != "C7" and
           not (r["readouts"]["counts"][SHIFTS[0]]["count"] >= r["readouts"]["counts"][SHIFTS[1]]["count"] >=
                r["readouts"]["counts"][SHIFTS[2]]["count"])]
    add("the counts at the three shifts are ordered", not bad, ", ".join(bad))
    o11 = w["o11"]
    bad = [f"{v} {res}" for v in ("dir", "time") for res in RES_ORDER
           if o11["falls"][v][res] != rec["results"][f"R1_{res}_{v}+"]["Phi"]]
    add("words.json's falls equal the results' Phi", not bad, ", ".join(bad))
    eqD = all(o11["drops"][v][res] == rec["results"][f"R1_{res}_{v}+"]["Delta_end"] for v in ("dir", "time")
              for res in RES_ORDER)
    add("words.json's field o11.drops holds Delta at the stop (the change from the line, negative below it), which is "
        "-D of (F7); the results' field D holds D", eqD, "sign convention of the field name, a fact of the record")
    bad = []
    for c, d in rec["control_files"].items():
        if c in ("C-6", "C-8_blocks") or c not in w["controls"]:
            continue
        a = {k: v for k, v in d.items() if k != "identity"}
        b = {k: v for k, v in w["controls"][c].items() if k not in ("identity", "listing_2")}
        if c == "C-10":
            a = {k: a[k] for k in ("met", "files", "digest", "state")}
            b = {k: b[k] for k in ("met", "files", "digest", "state")}
        if a != b:
            bad.append(c)
    add("every control of words.json equals its control file", not bad, ", ".join(bad))
    ra, rb = rec["results"]["R1_A24_dir+_n0"], rec["results"]["R1_A24_dir-_n0"]
    hp = [(k_, hf) for (k_, h_, hf) in ra["hashes"]]
    hm = [(k_, h_) for (k_, h_, hf) in rb["hashes"]]
    add("C-6 read again from the result files: every iterate hash of the - sign equals the director-flipped hash of "
        "the + sign's, and the energies at the stops are equal", hp == hm and len(hp) > 0 and
        ra["Delta_end"] == rb["Delta_end"], f"{len(hp)} iterates per sign")
    tr = rec["tries"]["tries"]
    cur = {c: [t for t in v if t["identity"] == rec["identity"]] for c, v in tr.items()}
    add("every control has one try under the record's identity, met", len(cur) == 13 and
        all(len(v) == 1 and v[0]["met"] for v in cur.values()), f"{len(cur)} entries (C-7 is read after the pool)")
    L = [rec["c10"]["listing_1"]] + rec["c10"]["second"]
    add("C-10's listings hold the same files and digest", len({x["digest"] for x in L}) == 1 and
        len({x["files"] for x in L}) == 1, f"{L[0]['files']} files, {len(L)} listings")
    sec = sections_check(rec)
    add("the stored sections at the stop equal this reader's own reading of the stored stop field",
        max(sec.values()) <= 1e-13, f"largest difference {max(sec.values()):.1e}")
    for vec in ("dir", "time"):
        ow = w["words"]["kicks"][vec]["outcome_why"]
        lc = ladder_clauses(rec, vec)
        mm = ["A24: f_top below 0.1 (or missing)", "A36: f_top below 0.1 (or missing)",
              "A48: f_top below 0.1 (or missing)"]
        ok = (ow.get("missed_minimum") == ["an endpoint on every resolution"] and ow.get("missed_moves") == mm and
              not lc["rows"][0]["met"] and not lc["rows"][7]["met"] and lc["rows"][6]["met"] and lc["rows"][10]["met"])
        add(f"the clauses words.json names missed for the {KICK[vec]} kick read so on the result files' numbers", ok)
        ew = w["words"]["kicks"][vec]["end"]["word"]
        add(f"the end word of the {KICK[vec]} kick follows from its runs' stops",
            ew == "NOT CONVERGED" and all(rec["results"][f"R1_{r_}_{vec}+"]["word"] != "ENDPOINT" for r_ in RES_ORDER),
            ew)
    return out


# ----------------------------------------------------------------------------------------------- the summary
def summary(rec, me_sha):
    w = rec["words"]
    K = rec["K"]
    runs = {rid: run_facts(rec, rid) for rid in rec["results"]}
    tr = rec["tries"]
    controls = {}
    for c in CONTROLS:
        d = w["controls"][c]
        cf = rec["control_files"].get(c, {})
        controls[c] = dict(
            tries=[clean(t) for t in tr["tries"].get(c, [])], met=d["met"],
            known_answer_met=d.get("known_answer_met", cf.get("known_answer_met")),
            failing_input_fails=d.get("failing_input_fails", cf.get("failing_input_fails")),
            record=clean(d), plan_known_answer=PLAN_KNOWN[c], plan_failing_input=PLAN_FAILING[c],
            guards=PLAN_GUARDS[c], already_read=d.get("already_read", cf.get("already_read")),
            reproduction=d.get("reproduction", cf.get("reproduction")),
            read_before_freeze=d.get("read_before_freeze", cf.get("read_before_freeze")))
    controls["C-6"]["failing_input_record"] = clean(rec["control_files"]["C-6"])
    controls["C-8"]["blocks_record"] = clean(rec["control_files"]["C-8_blocks"])
    controls["C-10"]["listings"] = clean([rec["c10"]["listing_1"]] + rec["c10"]["second"])
    controls["C-10"]["listing_read_by_the_final_process"] = clean(rec["c10"]["for_final"])
    before = []
    for c, part in BEFORE_FREEZE_KEYS:
        txt = controls[c]["read_before_freeze"]
        if part:
            seg = [s for s in txt.split("; ") if s.startswith(part)]
            txt = "; ".join(seg) if seg else txt
        before.append(dict(control=c, part=part, reading=txt.replace("the development chain", "a test chain on a toy line")))
    before.append(dict(control="every serial control (C-1 to C-5, C-8 to C-14) and the four carries", part="the first read",
                       reading=("ran at their own inputs under the first identity, each met at its first try; kept whole, "
                                "compared with the record (section 11), not counted as tries (E-2)")))
    carries = {res: clean(c) for res, c in rec["carry"].items()}
    tm = {res: dict(n_unknowns=v["n"], bandwidth=v["kd"], banded_values=v["banded_values"],
                    sampled_nodes=v["sampled_nodes"], counts=v["counts"], toy_count=v.get("toy_count"))
          for res, v in rec["timing"].items() if isinstance(v, dict) and "n" in v}
    datasets = {}
    for f in sorted(list((K / "items").rglob("*.npz")) + list((K / "carry").glob("*.npz"))):
        rel = f.relative_to(K)
        datasets[str(rel)] = dict(run=rel.parts[1] if rel.parts[0] == "items" and len(rel.parts) > 2 else
                                  "the carry", sha256=sha(f))
    wd = w["words"]
    ladder = {vec: dict(outcome=wd["kicks"][vec]["outcome"], words_json_missed=wd["kicks"][vec]["outcome_why"],
                        clauses_on_the_result_files=ladder_clauses(rec, vec)["rows"]) for vec in ("dir", "time")}
    S = dict(
        task="M5.75", note=("a reader's summary, written after the words: every word copied from words.json, every "
                            "number from the result files; no wall time, speed, clock time or memory number"),
        identity=rec["identity"], identity_of_the_first_read=FIRST_IDENTITY, scripts_sha256=rec["hashes"],
        report_script_sha256=me_sha,
        words=dict(as_given=wd, inputs=dict(
            falls={v: wd["kicks"][v]["falls"] for v in ("dir", "time")},
            e_Phi={v: wd["kicks"][v]["e_Phi"] for v in ("dir", "time")},
            E_line_A24=rec["carry"]["A24"]["E_line"], E_line_B24=rec["carry"]["B24"]["E_line"])),
        ladder=ladder, controls=controls, inputs_run_before_the_freeze=before,
        inputs_run_before_the_freeze_rule=("section 8: \"a control run on its own input before the freeze is recorded "
                                           "with its reading, and no bar of it can change after that reading\""),
        carries=carries,
        projection=dict(timing_unit_counts_and_sizes=tm,
                        plan_at_caps=dict(R1="300 steps: 1200 node-evaluations per sampled node, 301 Hessians, 3901 "
                                          "factorizations, 6000 solve pairs",
                                          R2="12400 node-evaluations per sampled node, 101 Hessians, 1301 "
                                          "factorizations, 12000 solve pairs",
                                          all="about 2.8e9 node-evaluations, 2.1e9 local-Hessian points, 4.2e6 ring "
                                          "projections, 6.5e4 banded factorizations and as many copies, 1.2e5 solve "
                                          "pairs, over 18 runs"),
                        cut=dict(r1_cap=rec["cut"]["r1_cap"], cut_kinds=rec["cut"]["cut_kinds"],
                                 steps=rec["cut"]["steps"], go=rec["cut"]["go"], nothing_cut=not rec["cut"]["cut_kinds"]),
                        serial_parts=rec["serial"]["steps"]),
        runs=runs,
        prints=dict(second_seed={v: w["prints"]["seed2"][v] for v in ("dir", "time")},
                    second_sign=clean(w["second_sign"]), r2_against_r1=clean(w["prints"]["r2"]),
                    ordering_of_the_falls=w["o11"]["ordering"], o11=clean(w["o11"]),
                    m574_stops_on_more_angles=w["o11"]["m574_stops_over_E_line"],
                    energy_rose_runs=w["energy_rose_runs"]),
        reads=compare_reads(rec), consistency=consistency(rec), datasets_sha256=datasets,
        deviations=[dict(id=a, kind=b, plan_sentence=c, reading=d, direction=DEV_DIR[a][0], rests_on=DEV_DIR[a][1])
                    for a, b, c, d in DEVIATIONS],
        first_launch=FIRST_LAUNCH, code_reads_merge=CODE_READS_MERGE,
        fixes_before_the_run=[dict(found_by=a, fix=b) for a, b in FIXES], code_reads=CODE_READS,
        sections_start_largest=None,
        thinning=("no step is thinned: the energy after every step at full precision; the radius, q, the shift mu and "
                  "the predicted decrease at every step to 6 significant digits; each (F4) check as [step, ratio, "
                  "Delta on 6N minus Delta on 3N], the last two to 4 digits (the value on 3N is the energy after that "
                  "step); R2's checks of its first phase as [iteration, evaluations, ratio, Delta on 3N, difference]; "
                  "the code letters of the step's kind: o onto the radius, b bisection, B bisection then onto the "
                  "radius"))
    import numpy as np
    mags = {}
    for vec in ("dir", "time"):
        rid = f"R1_A24_{vec}+"
        z = np.load(K / "items" / rid / "sections.npz", allow_pickle=False)
        X0 = np.load(K / "items" / rid / "end.npz", allow_pickle=False)["X0"]
        st = node_sections(X0, len(z["r"]))
        mags[rid] = dict(start={k: float(np.max(np.abs(v))) for k, v in st.items()},
                         stop={k: float(np.max(np.abs(z[k]))) for k in st})
    S["sections_start_largest"] = mags
    return S


# ----------------------------------------------------------------------------------------------- the figures
COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def figures(rec, out_dir):
    os.environ.setdefault("MPLCONFIGDIR", str(rec["K"] / "cache" / "mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    out_dir = Path(out_dir)
    K = rec["K"]
    R = rec["results"]

    def trail(rid):
        r = R[rid]
        h = r["route"]["history"] or []
        S = np.array(state_trail(h, r["E_start_tr"]))
        EL = abs(r["E_line"])
        f6 = [(x["step"], -x["d_2nE"] / EL) for x in (r.get("f4") or [])]
        return np.arange(len(S)), -S / EL, f6

    # ---- the descent
    fig, axs = plt.subplots(2, 4, figsize=(20, 9.6))
    for ax, res in zip(axs[0], RES_ORDER):
        for i, vec in enumerate(("dir", "time")):
            rid = f"R1_{res}_{vec}+"
            k, y, f6 = trail(rid)
            ax.plot(k, y, "-", color=COL[i], lw=2, label=f"{KICK[vec]} +, 3N angles")
            f6 = f6[::6]
            ax.plot([a for a, _ in f6], [b for _, b in f6], "o", ms=5, mfc="none", mec=COL[i], mew=1.3,
                    label=f"{KICK[vec]} +, 6N angles (every 6th check)")
        ax.axvline(300, color="0.45", lw=1.2, ls="-.")
        ax.text(300, 0.62, " cap 300", transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="bottom",
                fontsize=9)
        ax.set_title(f"R1 on {res}, the record kicks", fontsize=11)
        ax.set_xlabel("trust-region step")
        ax.set_ylabel(r"$-\Delta / |E_{\mathrm{line}}|$ (below the line)")
        ax.set_xlim(-8, 318)
        ax.grid(True, color="0.9", lw=0.6)
        ax.legend(fontsize=8, loc="lower right", frameon=False)
    # the prints on A24
    ax = axs[1][0]
    ser = [("R1_A24_dir+", 0, "-", "pair-to-director +, seed 7576"), ("R1_A24_dir-", 2, "-", "pair-to-director \u2212"),
           ("R1_A24_dir+_n7577", 0, "--", "pair-to-director +, seed 7577"),
           ("R1_A24_dir+_n0", 3, ":", "pair-to-director \u00b1, n = 0 (overlap)"),
           ("R1_A24_time+", 1, "-", "pair-to-time +, seed 7576"),
           ("R1_A24_time+_n7577", 1, "--", "pair-to-time +, seed 7577"),
           ("R1_A24_time+_n0", 4, ":", "pair-to-time +, n = 0")]
    for rid, c, ls, lab in ser:
        k, y, _ = trail(rid)
        ax.plot(k, y, ls, color=COL[c], lw=2, label=lab)
    ax.axvline(300, color="0.45", lw=1.2, ls="-.")
    ax.set_title("R1 on A24: the second sign, the second seed, n = 0", fontsize=11)
    ax.set_xlabel("trust-region step")
    ax.set_ylabel(r"$-\Delta / |E_{\mathrm{line}}|$ (below the line)")
    ax.set_xlim(-8, 318)
    ax.grid(True, color="0.9", lw=0.6)
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    # R2's first phase
    ax = axs[1][1]
    for i, vec in enumerate(("dir", "time")):
        r = R[f"R2_A24_{vec}+"]
        EL = abs(r["E_line"])
        p = r["phase1"]["f4"]
        ax.plot([x["it"] for x in p], [-x["d_nE"] / EL for x in p], "-", color=COL[i], lw=2,
                label=f"{KICK[vec]} +, 3N angles")
        ax.plot([x["it"] for x in p][::60], [-x["d_2nE"] / EL for x in p][::60], "o", ms=5, mfc="none", mec=COL[i],
                mew=1.3, label=f"{KICK[vec]} +, 6N angles (every 60th check)")
    ax.set_title("R2 on A24: L-BFGS-B, every 10th iterate", fontsize=11)
    ax.set_xlabel("L-BFGS-B iteration (cap 10000 evaluations)")
    ax.set_ylabel(r"$-\Delta / |E_{\mathrm{line}}|$ (below the line)")
    ax.grid(True, color="0.9", lw=0.6)
    ax.legend(fontsize=8, loc="center right", frameon=False)
    # R2's trust region
    ax = axs[1][2]
    k, y, f6 = trail("R2_A24_time+")
    ax.plot(k, y, "-", color=COL[1], lw=2, label="pair-to-time +, 3N angles")
    ax.plot([a for a, _ in f6][::3], [b for _, b in f6][::3], "o", ms=5, mfc="none", mec=COL[1], mew=1.3,
            label="pair-to-time +, 6N angles (every 3rd check)")
    ax.axvline(100, color="0.45", lw=1.2, ls="-.")
    ax.text(100, 0.04, " cap 100", transform=ax.get_xaxis_transform(), rotation=90, ha="left", va="bottom",
            fontsize=9)
    ax.set_title("R2 on A24: the trust region after L-BFGS-B", fontsize=11)
    ax.set_xlabel("trust-region step after the L-BFGS-B part")
    ax.set_ylabel(r"$-\Delta / |E_{\mathrm{line}}|$ (below the line)")
    ax.set_xlim(-3, 106)
    ax.grid(True, color="0.9", lw=0.6)
    ax.text(0.03, 0.95, "pair-to-director +: no step taken\n(FACTORIZATIONS SPENT at its first step)",
            transform=ax.transAxes, va="top", fontsize=9)
    ax.legend(fontsize=8, loc=(0.02, 0.62), frameon=False)
    # the difference 6N - 3N
    ax = axs[1][3]
    for i, res in enumerate(RES_ORDER):
        for vec, ls in (("dir", "-"), ("time", "--")):
            r = R[f"R1_{res}_{vec}+"]
            EL = abs(r["E_line"])
            f4 = r["f4"]
            ax.plot([x["step"] for x in f4], [max(abs(x["d_2nE"] - x["d_nE"]) / EL, 1e-18) for x in f4], ls,
                    color=COL[i], lw=1.2, label=f"{res}, {KICK[vec]} +")
    r = R["R2_A24_time+"]
    ax.plot([x["step"] for x in r["f4"]], [max(abs(x["d_2nE"] - x["d_nE"]) / abs(r["E_line"]), 1e-18)
                                           for x in r["f4"]], "-", color=COL[4], lw=1.6,
            label="R2 on A24, pair-to-time + (its trust region)")
    ax.set_yscale("log")
    ax.set_ylim(1e-18, 1e-1)
    ax.set_title("6N against 3N angles, every accepted step", fontsize=11)
    ax.set_xlabel("trust-region step")
    ax.set_ylabel(r"$|\Delta^{(6N)} - \Delta^{(3N)}| / |E_{\mathrm{line}}|$")
    ax.grid(True, which="major", color="0.9", lw=0.6)
    ax.legend(fontsize=7, loc="upper right", frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "m5_75_descent.png", dpi=100)
    plt.close(fig)

    # ---- the content by number
    blues = ["#c6dbef", "#9ecae1", "#6baed6", "#2171b5", "#08306b"]
    fig, axs = plt.subplots(2, 4, figsize=(20, 9.4))
    for row, vec in enumerate(("dir", "time")):
        for col, res in enumerate(RES_ORDER):
            ax = axs[row][col]
            r = R[f"R1_{res}_{vec}+"]
            N = NPHI[res]
            o8s = r["route"]["o8_steps"]
            curves = [("start", r["o8_start"])] + [(f"step {k}", o8s[k]) for k in ("10", "30", "100")] + \
                [("step 300, the stop", r["readouts"]["o8"])]
            for (lab, o), c in zip(curves, blues):
                wp_ = list(o["w_p"])[:N // 2]          # the Nyquist number N/2 is held (not plotted)
                nums = np.concatenate([np.arange(len(wp_)), np.arange(len(o["w_a"])) + 0.5])
                ws = np.concatenate([wp_, o["w_a"]])
                idx = np.argsort(nums)
                ax.plot(nums[idx], np.maximum(ws[idx], 1e-24), "-o", color=c, lw=1.2, ms=3.5, label=lab)
            for t in (N / 2 - 1, N / 2 - 2, (N - 1) / 2, (N - 3) / 2):
                ax.axvline(t, color="0.75", lw=0.9, ls=":")
            ax.set_yscale("log")
            ax.set_ylim(1e-24, 3)
            ax.set_title(f"{KICK[vec]} +, R1 on {res}", fontsize=11)
            ax.set_xlabel("co-rotating number |m| (integer: periodic; half-integer: antiperiodic)", fontsize=9)
            ax.set_ylabel(r"$w_m$ (F7)")
            ax.grid(True, which="major", color="0.92", lw=0.6)
    h_, l_ = axs[0][0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=5, frameon=False, fontsize=11,
               title="the content of the change from the line by number; dotted: the two top numbers of each kind")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "m5_75_ladder.png", dpi=100)
    plt.close(fig)

    # ---- the sections
    rows = []
    for vec in ("dir", "time"):
        rows.append((f"R1_A24_{vec}+", "start", f"{KICK[vec]} +, start (A24)"))
        for res in RES_ORDER:
            rows.append((f"R1_{res}_{vec}+", "stop", f"{KICK[vec]} +, at the stop ({res})"))
    cols = [("l3", r"$\lambda_{(3)} - 1$", True), ("l4", r"$\lambda_{(4)} - g$", True),
            ("halfgap", "weak half-gap", False), ("w_dir", r"$|w|$ (pair-to-director)", False),
            ("w_time", r"$|w|$ (pair-to-time)", False)]
    fig = plt.figure(figsize=(17, 33))
    for i, (rid, when, rlab) in enumerate(rows):
        z = np.load(K / "items" / rid / "sections.npz", allow_pickle=False)
        r = z["r"]
        phi = z["phi"]
        if when == "start":
            X0 = np.load(K / "items" / rid / "end.npz", allow_pickle=False)["X0"]
            data = node_sections(X0, len(r))
        else:
            data = {k: z[k] for k, _, _ in cols}
        N = len(phi)
        te = 2 * np.pi * (np.arange(N + 1) - 0.5) / N
        re_ = np.concatenate([[0.0], 0.5 * (r[1:] + r[:-1]), [0.5]])
        for j, (key, clab, signed) in enumerate(cols):
            ax = fig.add_subplot(len(rows), len(cols), i * len(cols) + j + 1, projection="polar")
            C = data[key]
            if signed:
                v = float(np.max(np.abs(C))) or 1.0
                pm = ax.pcolormesh(te, re_, C, cmap="RdBu_r", vmin=-v, vmax=v, shading="flat")
            else:
                pm = ax.pcolormesh(te, re_, C, cmap="viridis", vmin=0.0, vmax=float(np.max(C)) or 1.0,
                                   shading="flat")
            ax.set_ylim(0, 0.5)
            ax.set_yticks([0.1, 0.3, 0.5])
            ax.set_yticklabels(["0.1", "0.3", "0.5"], fontsize=11)
            ax.set_rlabel_position(235)
            ax.set_xticks([])
            ax.grid(False)
            cb = fig.colorbar(pm, ax=ax, fraction=0.046, pad=0.06)
            cb.ax.tick_params(labelsize=11)
            cb.formatter.set_powerlimits((-2, 2))
            cb.update_ticks()
            cb.ax.yaxis.get_offset_text().set_fontsize(11)
            if i == 0:
                ax.set_title(clab, fontsize=16, pad=16)
            if j == 0:
                ax.text(-0.42, 0.5, rlab.replace(", ", ",\n", 1), transform=ax.transAxes, rotation=90, va="center",
                        ha="center", fontsize=13)
    fig.text(0.5, 0.003, "each disk: radius 0.5 around the axis, the angle around it; the colors scaled per panel; "
             "the stops are no endpoints", ha="center", fontsize=13)
    fig.tight_layout(rect=(0.02, 0.008, 1, 1))
    fig.savefig(out_dir / "m5_75_sections.png", dpi=66)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- the tables
def tab(T, head, rows):
    T.append("| " + " | ".join(head) + " |")
    T.append("| " + " | ".join("---" for _ in head) + " |")
    for r_ in rows:
        T.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r_) + " |")
    T.append("")


def run_name(f):
    if f["route"] == "C7":
        return f"`{f['id']}`"
    return f"`{f['id']}`"


def tables(S):
    T = []
    R = S["runs"]
    W = S["words"]["as_given"]
    T.append("## T1 the words")
    rows = []
    for vec in ("dir", "time"):
        k = W["kicks"][vec]
        rows.append([f"the {KICK[vec]} kick, the ladder's outcome (F8)", k["outcome"],
                     "missed for A MINIMUM ON THE LADDER: " + "; ".join(k["outcome_why"]["missed_minimum"]) +
                     "; missed for MOVES TO THE GRID'S LIMIT: " + "; ".join(k["outcome_why"]["missed_moves"])])
        rows.append([f"the {KICK[vec]} kick, the energy", k["energy"]["word"], k["energy"]["note"] or ""])
        rows.append([f"the {KICK[vec]} kick, the end", k["end"]["word"], k["end"]["note"] or ""])
    rows.append(["the two spectator choices", W["choices"]["word"], W["choices"]["note"]])
    tab(T, ["Item", "Word (As words.json Gives It)", "The Rule's Inputs And Clauses (words.json)"], rows)
    rows = []
    for vec in ("dir", "time"):
        k = W["kicks"][vec]
        rows.append([KICK[vec]] + [fm(k["falls"][r_] / abs(S["words"]["inputs"]["E_line_A24"]), 4) for r_ in RES_ORDER]
                    + [fm(k["e_Phi"] / abs(S["words"]["inputs"]["E_line_A24"]), 3)])
    tab(T, ["Kick", "Fall A24 / E_line", "A36", "A48", "B24", "Spread e_Phi / E_line"], rows)

    T.append("## T1b the clauses of (F8) on the result files")
    rows = []
    for vec in ("dir", "time"):
        for c in S["ladder"][vec]["clauses_on_the_result_files"]:
            inp = c["inputs"]
            if isinstance(inp, dict):
                parts = []
                for k_, v_ in inp.items():
                    if isinstance(v_, list) and len(v_) == 2 and all(isinstance(u, float) for u in v_):
                        parts.append(f"{k_}: Phi {fm(v_[0], 4)} against {fm(v_[1], 3)}")
                    elif isinstance(v_, (int, float)) and not isinstance(v_, bool):
                        parts.append(f"{k_}: {fm(v_, 3)}")
                    elif isinstance(v_, list):
                        parts.append(f"{k_}: " + (", ".join(v_) or "none"))
                    else:
                        parts.append(f"{k_}: {fm(v_) if isinstance(v_, bool) else v_}")
                inp = "; ".join(parts)
            elif isinstance(inp, float):
                inp = fm(inp, 5)
            rows.append([KICK[vec], c["outcome"], c["clause"], inp,
                         "not read: no endpoint" if c["met"] is None else ("met" if c["met"] else "missed")])
    tab(T, ["Kick", "Outcome", "Clause", "As The Result Files Hold It", "Met"], rows)

    order = [rid for rid in R if R[rid]["route"] in ("R1", "R2")]
    T.append("## T2 how each descent ended")
    rows = []
    for rid in order:
        f = R[rid]
        EL = abs(f["E_line"])
        c = f["counts"]
        seed = "none (n = 0)" if f["seed"] is None else str(f["seed"])
        steps = f"{f['steps']}/{f['cap']}"
        if f["route"] == "R2":
            steps = (f"L-BFGS-B {f['phase1']['evaluations']}/10000 evaluations ({f['phase1']['iterations']} "
                     f"iterations); trust region {steps}")
        rows.append([f"`{rid}`", f["res"], KICK[f["vec"]] + " " + ("\u2212" if f["sign"] < 0 else "+"), seed,
                     f["route"], f"{f['word']}: {f['reason']}", steps, f["accepted"], f["negative_curvature_steps"],
                     f"{f['factorizations']}, {f['solve_pairs']}", fm(f["fall_rel"], 4),
                     fm(f["drop_rel"], 4), f"{c[SHIFTS[0]]}, {c[SHIFTS[1]]}, {c[SHIFTS[2]]} ({f['line_count_L5']})"])
    tab(T, ["Run", "Res.", "Kick", "Seed", "Route", "Reason", "Steps Against The Cap", "Accepted",
            "Along Negative Curvature", "Factorizations, Solve Pairs", "Fall Phi / E_line", "Drop D / E_line",
            "Counts At -1e-6, -1e-5, -1e-4 (The Line's L5)"], rows)

    T.append("## T3 the state at the stop")
    rows = []
    for rid in order:
        f = R[rid]
        m = f["m574_readouts"]
        neg = (lambda x: None if x is None else -x)
        rows.append([f"`{rid}`", fm(f["start_below_line_rel"], 3), fm(neg(f["step_fall_last_rel"]), 3)
                     + (" (rejected)" if f["ended_on_a_rejected_step"] else ""),
                     fm(f["step_change_mean10_rel"], 3), fm(f["step_change_mean50_rel"], 3),
                     fm(neg(f["step_fall_first50_rel"]), 3), f["steps_that_rose"],
                     fm(max(x[1] for x in f["f4"]) if f["f4"] else None, 2),
                     fm(f["checks_at_end"]["f4"]["ratio"], 2), fm(f["checks_at_end"]["f5"]["ratio"], 2),
                     f"{m['sector']} ({fm(m['A_other'], 3)})", ", ".join(f["flags"]) or "none"])
    tab(T, ["Run", "Start Below The Line / E_line", "Last Step's Change / E_line", "Mean Change Per Step, Last 10",
            "Last 50", "First 50", "Steps That Rose", "Largest (F4) Ratio At A Step", "(F4) Ratio At The Stop",
            "(F5) Ratio At The Stop", "Sector (A_other)", "Flags"], rows)

    T.append("## T4 O10 per term at the stop, record kicks (each over E_line)")
    rows = []
    for vec in ("dir", "time"):
        for res in RES_ORDER:
            f = R[f"R1_{res}_{vec}+"]
            EL = abs(f["E_line"])
            o = f["o10"]
            for t in ("quartic", "A2", "pin", "all"):
                rows.append([KICK[vec], res, {"quartic": "the commutator", "all": "all three"}.get(t, t)] +
                            [fm(o[k][t] / EL, 7) for k in ("3N", "6N", "12N", "3N_gauss12")])
            rows.append([KICK[vec], res, "the lab frame, 96 lab angles: (E - E_line)",
                         fm((o["lab96"]["state"] - o["lab96"]["line"]) / EL, 7), "", "", ""])
    tab(T, ["Kick", "Res.", "Term", "3N Angles", "6N", "12N", "3N, 12 Gauss Points"], rows)

    T.append("## T5 O8 by number, record kicks: f_top, the mean number, and the two top numbers of each kind")
    rows = []
    for vec in ("dir", "time"):
        for res in RES_ORDER:
            f = R[f"R1_{res}_{vec}+"]
            pts = [("start", f["o8_start"])] + [(f"step {k}", f["o8_steps"][k]) for k in ("10", "30", "100")] + \
                [("step 300 (the stop)", f["o8_stop"])]
            for lab, o in pts:
                N = NPHI[res]
                wp, wa = o["w_periodic"], o["w_anti"]
                rows.append([KICK[vec], res, lab, fm(o["f_top"], 3), fm(o["f_top_periodic"], 3),
                             fm(o["f_top_anti"], 3), fm(o["m_bar"], 6), fm(wp[0], 3), fm(wa[1], 3),
                             fm(wp[N // 2 - 1], 2) + ", " + fm(wp[N // 2 - 2], 2),
                             fm(wa[N // 2 - 1], 2) + ", " + fm(wa[N // 2 - 2], 2)])
    tab(T, ["Kick", "Res.", "When", "f_top", "Periodic Part", "Antiperiodic Part", "Mean Number", "w At 0",
            "w At 3/2", "w At The Two Top Periodic", "w At The Two Top Antiperiodic"], rows)

    T.append("## T6 O9 at the stop, record kicks")
    bands = ["<1e-5", "1e-5..1e-3", "1e-3..1e-2", "1e-2..0.1", "0.1..1", "1..4", ">=4"]
    rows = []
    for vec in ("dir", "time"):
        for res in RES_ORDER:
            f = R[f"R1_{res}_{vec}+"]
            rows.append([KICK[vec], res] + [fm(f["o9"][b], 3) for b in bands])
    tab(T, ["Kick", "Res."] + ["rho " + b.replace("..", " to ") for b in bands], rows)

    T.append("## T7 M5.74's readouts at the stop, record kicks")
    rows = []
    for vec in ("dir", "time"):
        for res in RES_ORDER:
            f = R[f"R1_{res}_{vec}+"]
            m = f["m574_readouts"]
            rows.append([KICK[vec], res, fm(f["D"], 5), fm(m["S_d"]), fm(m["S_t"]), fm(m["P_3"]), fm(m["P_4"]),
                         fm(m["Sigma"]), m["carrier"],
                         ", ".join(("+" if x_ > 0 else "\u2212") + "1" for x_ in m["carrier_signs"]),
                         fm(m["gap_change"]), fm(m["A_other"]), m["sector"]])
    tab(T, ["Kick", "Res.", "O1 Drop D", "O2 S_d", "S_t", "P_3", "P_4", "Sigma", "Carrier", "Its Signs",
            "Gap Change", "O3 A_other", "Sector"], rows)
    rows = []
    for vec in ("dir", "time"):
        for res in RES_ORDER:
            f = R[f"R1_{res}_{vec}+"]
            m = f["m574_readouts"]
            nf = m["number_fractions"]
            rows.append([KICK[vec], res, fm(m["A_ps"]), fm(m["A_ps_parts"]["dir"]), fm(m["A_ps_parts"]["time"]),
                         fm(m["tilt_max"]), fm(m["zero_radius"]), fm(m["wall_fraction"]),
                         f"{fm(nf['family_periodic'])}, {fm(nf['family_anti'])}",
                         f"{fm(nf['top_periodic'])}, {fm(nf['top_anti'])}", fm(m["cut_fraction"]),
                         fm(m["rotation_diag"]), fm(f["o10"]["lab96"]["state"], 8),
                         fm(f["E_line"] + f["Delta_stop"], 8), fm(m["E"], 8)])
    tab(T, ["Kick", "Res.", "O4 A_ps", "Director Part", "Time Part", "O5 Largest Tilt", "Zero Radius", "O6 W",
            "Family Fractions (Periodic, Anti)", "Top-Number Fractions (Periodic, Anti)", "Inner-Cut Fraction",
            "Rotation Diagnostic", "Lab-Frame Energy (96 Lab Angles)", "(F1): E_line + Delta On 3N Angles",
            "(E1) On The N Carrying Angles (M5.74's Reader)"], rows)
    T.append("## T7b the largest value of each section at the start and at the stop (A24)")
    rows = []
    for rid, v in S["sections_start_largest"].items():
        for when in ("start", "stop"):
            rows.append([f"`{rid}`", when] + [fm(v[when][k], 2) for k in ("l3", "l4", "halfgap", "w_dir", "w_time")])
    tab(T, ["Run", "When", "lambda_(3) - 1", "lambda_(4) - g", "Weak Half-Gap", "w, Pair-To-Director",
            "w, Pair-To-Time"], rows)

    T.append("## T8 the controls")
    rows = []
    C = S["controls"]
    for c in CONTROLS:
        d = C[c]["record"]
        rd, fl = control_read(c, d, C[c])
        trs = ", ".join(f"{t['try_n']} {'met' if t['met'] else 'not met'}"
                        f"{' (first read)' if t['identity'] == FIRST_IDENTITY else ''}" for t in C[c]["tries"]) \
            or "read after the pool"
        rows.append([c, trs, "yes" if C[c]["met"] else "no", rd, C[c]["plan_known_answer"],
                     f"{C[c]['plan_failing_input']}: {fl}", C[c]["guards"], C[c]["already_read"],
                     C[c]["reproduction"] or "no"])
    tab(T, ["Control", "Tries (Read)", "Met", "Read", "Known Answer, Bar (The Plan)", "Failing Input, As It Read",
            "Guards", "Already Read (The Plan)", "A Reproduction"], rows)
    T.append("## T8b the inputs run at a control's own input before the freeze")
    tab(T, ["Control", "Part", "Reading (The Control's Record)"],
        [[b["control"], b["part"] or "", b["reading"]] for b in S["inputs_run_before_the_freeze"]])
    T.append("## T8c C-10's listings")
    tab(T, ["Listing", "Files", "Digest", "Identical To The First", "Differences"],
        [[x.get("tag") or "the first, before any import", x["files"], x["digest"][:16] + "...", fm(x["identical"]),
          x["n_differences"]] for x in C["C-10"]["listings"]])
    T.append("## T8d C-7's runs")
    rows = []
    for rid in ("C7_A24_s2", "C7_A24_s0"):
        f = R[rid]
        fi = f["failing_input"]
        rows.append([f"`{rid}`", fm(f["s"]), f"{f['word']} ({f['grade']})", f["steps"], fm(f["dist_over_a"], 2),
                     fm(f["dE"], 2), f["c7_word"], f"{fm(fi['end_test_all_entries_passes'])}, count {fi['count_below']}"])
    tab(T, ["Run", "s", "End", "Steps", "Distance / a", "Delta At The End", "C-7 Word",
            "End Test Over All Ten Entries Passes, Count Below -1e-5"], rows)

    T.append("## T9 the carries")
    rows = []
    for res in RES_ORDER:
        c = S["carries"][res]
        ch = c["checks"]
        v = c["vectors"]
        rows.append([res, f"{fm(ch['L1']['E_F1'], 10)} ({fm(ch['L1']['rel'], 2)})", fm(ch["L6"]["rel"], 2),
                     fm(ch["L2"]["over_E"], 2), f"{fm(v['dir']['L3']['met'])}, {fm(v['time']['L3']['met'])}",
                     f"{fm(v['dir']['L4']['rel'], 2)}, {fm(v['time']['L4']['rel'], 2)}",
                     f"{ch['L5']['count']} ({ch['L5']['expected']})",
                     f"{fm(v['dir']['mu'], 10)}, {fm(v['time']['mu'], 10)}",
                     f"{fm(v['dir']['other_pair_weight'], 2)}, {fm(v['time']['other_pair_weight'], 2)}"])
    tab(T, ["Res.", "L1 (F1) At The Line (Relative To IE-G)", "L6 Relative", "L2 Half Decrement / E",
            "L3 Met (Dir, Time)", "L4 Relative (Dir, Time)", "L5 Count (Due)", "Stored Values (Dir, Time)",
            "Other Pair's Weight"], rows)
    rows = []
    for res in RES_ORDER:
        for vec in ("dir", "time"):
            v = S["carries"][res]["vectors"][vec]
            rows.append([res, KICK[vec], fm(v["a"], 4), ", ".join(fm(x["R"], 8) for x in v["pretest"]["rows"]),
                         v["pretest"]["word"], ", ".join(fm(x, 8) for x in v["pretest_lab"]["R"]),
                         v["pretest_lab"]["word"], ", ".join(fm(x["odd"]) for x in v["pretest"]["rows"])])
    tab(T, ["Res.", "Vector", "a(1e-2)", "R At s = 1e-2, 1e-2.5, 1e-3 ((F1))", "Word", "R By lab_change", "Word",
            "Delta(a) - Delta(-a)"], rows)

    T.append("## T10 the prints")
    rows = []
    P = S["prints"]
    for v in ("dir", "time"):
        rows.append([f"the second seed, {KICK[v]}", P["second_seed"][v]["state"], ", ".join(P["second_seed"][v]["words"])])
        rows.append([f"R2 against R1, {KICK[v]}", P["r2_against_r1"][v]["state"],
                     ", ".join(P["r2_against_r1"][v]["words"])])
    rows.append(["the second sign (pair-to-director, with n)", P["second_sign"]["state"],
                 ", ".join(P["second_sign"]["words"])])
    tab(T, ["Print", "As words.json Gives It", "The Two Runs' Words"], rows)
    groups = [("pair-to-director, A24", ["R1_A24_dir+", "R1_A24_dir+_n7577", "R1_A24_dir-", "R1_A24_dir+_n0",
                                         "R1_A24_dir-_n0", "R2_A24_dir+"]),
              ("pair-to-time, A24", ["R1_A24_time+", "R1_A24_time+_n7577", "R1_A24_time+_n0", "R2_A24_time+"])]
    rows = []
    for gname, ids in groups:
        for rid in ids:
            f = R[rid]
            rows.append([gname, f"`{rid}`", f["word"], fm(f["Delta_stop"], 12), fm(f["fall_rel"], 5),
                         fm(f["drop_rel"], 5), fm(f["o8_stop"]["m_bar"], 5), fm(f["o8_stop"]["f_top"], 2)])
    tab(T, ["Group", "Run", "Word", "Delta At The Stop", "Fall / E_line", "Drop / E_line", "Mean Number",
            "f_top"], rows)
    T.append("## T10b the ordering of the falls and M5.74's stops on more angles")
    tab(T, ["Kick", "The Rungs By Fall, Largest First"],
        [[KICK[v], ", ".join(P["ordering_of_the_falls"][v])] for v in ("dir", "time")])
    rows = []
    for k, v in P["m574_stops_on_more_angles"].items():
        ns = list(v)
        rows.append([k.replace("_", ", "), ", ".join(ns), ", ".join(fm(v[n], 4) for n in ns)])
    tab(T, ["M5.74's Stop", "Angles", "Its (E1) Change From The Line / E_line"], rows)

    T.append("## T11 the two reads")
    rd = S["reads"]
    tab(T, ["Files Compared", "Differences", "Each", "Timing Unit's Wall Times Differ", "Projection Differs",
            "Timing Unit's Counts And Sizes Equal"],
        [[rd["files_compared"], rd["n_differences"], "; ".join(f"{d['file']}: {d.get('difference', d.get('field'))}"
                                                               for d in rd["differences"]),
          fm(rd["hours_differ"]["timing_unit_wall_times"]), fm(rd["hours_differ"]["projection"]),
          fm(rd["hours_differ"]["counts_and_sizes_equal"])]])
    T.append("## T12 consistency")
    tab(T, ["Check", "Holds", "Detail"], [[c["check"], "yes" if c["holds"] else "NO", c["detail"]]
                                          for c in S["consistency"]])
    T.append("## T13 deviations")
    tab(T, ["#", "Kind", "The Plan's Sentence", "The Reading Taken", "Against The Plan's Words",
            "A Control's Met Or A Word Rests On It"],
        [[d["id"], d["kind"], d["plan_sentence"], d["reading"], d["direction"], d["rests_on"]] for d in S["deviations"]])
    T.append("## T13b the three readings of the code")
    tab(T, ["Reading", "Blocker", "Major", "Minor", "Points"],
        [[x["reading"], x["blocker"], x["major"], x["minor"], x["blocker"] + x["major"] + x["minor"]]
         for x in S["code_reads"]])
    T.append(S["code_reads_merge"][0].upper() + S["code_reads_merge"][1:] + ".")
    T.append("")
    T.append("## T13c the diff between the two frozen sets, hunk by hunk")
    tab(T, ["Hunk", "Where", "What"], [list(h) for h in S["first_launch"]["hunks"]])
    T.append("## T14 fixes before the run")
    tab(T, ["#", "Found By", "Fix"], [[i + 1, x["found_by"], x["fix"]] for i, x in enumerate(S["fixes_before_the_run"])])
    T.append("## T16 against the author's three dated statements")
    A = W["against"]
    tab(T, ["Statement", "As words.json Gives It"],
        [["the registered expectation (2026-12-14)", A["registered_2026_12_14"]],
         ["the dated opinion (2026-12-15)", A["opinion_2026_12_15"]],
         ["the expectation of 2026-12-16, pair-to-director kick", A["expectation_2026_12_16"]["dir"]],
         ["the expectation of 2026-12-16, pair-to-time kick", A["expectation_2026_12_16"]["time"]]])
    T.append("## T17 facts of the descents (ranges over the runs named)")
    r1 = [R[k] for k in order if R[k]["route"] == "R1"]
    rec_ = [R[f"R1_{res}_{v}+"] for v in ("dir", "time") for res in RES_ORDER]

    def rng(xs, n=3):
        return f"{fm(min(xs), n)} to {fm(max(xs), n)}"
    rows = [
        ["the fall Phi / E_line, every R1 run", rng([f["fall_rel"] for f in r1], 4)],
        ["steps that rose, every run", sum(f["steps_that_rose"] for f in R.values() if f["route"] != "C7")],
        ["the mean change of the energy per step / E_line, last 10 steps, R1", rng([f["step_change_mean10_rel"] for f in r1])],
        ["the same, last 50 steps, R1", rng([f["step_change_mean50_rel"] for f in r1])],
        ["the same, first 50 steps, R1", rng([-f["step_fall_first50_rel"] for f in r1])],
        ["the mean change per step / E_line, last 10 and last 50 steps, R2 pair-to-time (its trust region)",
         f"{fm(R['R2_A24_time+']['step_change_mean10_rel'], 3)}, {fm(R['R2_A24_time+']['step_change_mean50_rel'], 3)}"],
        ["the runs that ended on a rejected step", ", ".join(k for k in order if R[k]["ended_on_a_rejected_step"])],
        ["the runs that took no step", ", ".join(k for k in order if not R[k]["steps"])],
        ["the largest (F4) ratio at an accepted step, R1", fm(max(max(x[1] for x in f["f4"]) for f in r1), 2)],
        ["the largest (F4) ratio at a stop, R1", fm(max(f["checks_at_end"]["f4"]["ratio"] for f in r1), 2)],
        ["the largest (F5) ratio at a check or a stop, R1",
         fm(max([x["ratio"] for f in r1 for x in f["f5"]] + [f["checks_at_end"]["f5"]["ratio"] for f in r1]), 2)],
        ["the largest (F4) ratio of R2's first phase", fm(max(R[k]["phase1"]["f4_max_ratio"] for k in R
                                                         if R[k]["route"] == "R2"), 2)],
        ["R2 pair-to-time, its trust region: (F4) ratio at the stop and largest at an accepted step (bar 1)",
         f"{fm(R['R2_A24_time+']['checks_at_end']['f4']['ratio'], 2)}, "
         f"{fm(max(x[1] for x in R['R2_A24_time+']['f4']), 2)}"],
        ["R2 pair-to-time, its trust region: (F5) ratio at the stop",
         fm(R["R2_A24_time+"]["checks_at_end"]["f5"]["ratio"], 2)],
        ["R2 pair-to-time, its trust region: abs(Delta on 6N - Delta on 3N) / E_line at its first and its last "
         "accepted step (orders of ten between them)",
         f"{fm(R['R2_A24_time+']['f4_difference_first_last_rel'][0], 2)}, "
         f"{fm(R['R2_A24_time+']['f4_difference_first_last_rel'][1], 2)} ("
         f"{fm(math.log10(R['R2_A24_time+']['f4_difference_first_last_rel'][1] / R['R2_A24_time+']['f4_difference_first_last_rel'][0]), 3)})"],
        ["R2 pair-to-time, its trust region's first trial step: Delta / E_line, q, accepted",
         f"{fm(R['R2_A24_time+']['first_step']['Delta_trial_rel'], 3)} (Delta {fm(R['R2_A24_time+']['first_step']['Delta_trial'], 3)}), "
         f"{fm(R['R2_A24_time+']['first_step']['q'], 3)}, {fm(R['R2_A24_time+']['first_step']['accepted'])}"],
        ["the largest fall Phi / E_line of any run, and its run",
         f"{fm(max(R[k]['fall_rel'] for k in order), 4)}, {max(order, key=lambda k: R[k]['fall_rel'])}"],
        ["accepted steps, R1", rng([f["accepted"] for f in r1])],
        ["steps along negative curvature, R1", rng([f["negative_curvature_steps"] for f in r1])],
        ["factorizations, R1", rng([f["factorizations"] for f in r1])],
        ["solve pairs, R1", rng([f["solve_pairs"] for f in r1])],
    ]
    for res in RES_ORDER:
        rows.append([f"the count below -1e-5 at the stop, R1 on {res} (the line's L5)",
                     rng([f["counts"][SHIFTS[1]] for f in r1 if f["res"] == res]) +
                     f" ({r1[[f['res'] for f in r1].index(res)]['line_count_L5']})"])
    for v in ("dir", "time"):
        fl = [R[f"R1_{res}_{v}+"]["fall_rel"] for res in RES_ORDER]
        rows.append([f"the largest minus the smallest fall / E_line over the four rungs, {KICK[v]}",
                     fm(max(fl) - min(fl), 3)])
    tab(T, ["Fact", "Value"], rows)
    T.append("## T18 facts of where the fall sits (the eight record stops)")
    rows = []
    for t, lab in (("quartic", "the commutator"), ("A2", "A2"), ("pin", "the pin"), ("all", "all three")):
        rows.append([f"{lab} at the stop on 3N angles / E_line", rng([f["o10"]["3N"][t] / abs(f["E_line"]) for f in rec_])])
    dd = max(abs(f["o10"][k][t] - f["o10"]["3N"][t]) / abs(f["E_line"]) for f in rec_ for k in ("6N", "12N", "3N_gauss12")
             for t in ("quartic", "A2", "pin", "all"))
    rows.append(["the largest difference of a term on 6N, 12N angles or 12 Gauss points from 3N / E_line", fm(dd, 2)])
    rows.append(["the lab-frame change (96 lab angles, the state's energy minus the line's) against the (F1) change "
                 "on 3N angles, largest difference / E_line",
                 fm(max(abs((f["o10"]["lab96"]["state"] - f["o10"]["lab96"]["line"]) - f["o10"]["3N"]["all"]) /
                        abs(f["E_line"]) for f in rec_), 2)])
    rows.append(["(E1) on the N carrying angles (M5.74's reader) against E_line + Delta on 3N angles, largest "
                 "difference / E_line", fm(max(abs(f["m574_readouts"]["E"] - (f["E_line"] + f["Delta_stop"])) /
                                               abs(f["E_line"]) for f in rec_), 2)])
    rows.append(["w at 3/2 at the stop", rng([f["o8_stop"]["w_anti"][1] for f in rec_])])
    rows.append(["w at 0 at the stop", rng([f["o8_stop"]["w_periodic"][0] for f in rec_])])
    rows.append(["f_top at the stop", rng([f["o8_stop"]["f_top"] for f in rec_], 2)])
    rows.append(["the mean number at the start", rng([f["o8_start"]["m_bar"] for f in rec_], 6)])
    rows.append(["the mean number at step 30", rng([f["o8_steps"]["30"]["m_bar"] for f in rec_], 4)])
    rows.append(["the mean number at the stop", rng([f["o8_stop"]["m_bar"] for f in rec_], 4)])
    rows.append(["O9 at the stop, rho 0.1 to 1", rng([f["o9"]["0.1..1"] for f in rec_])])
    rows.append(["O9 at the stop, rho 1e-2 to 0.1", rng([f["o9"]["1e-2..0.1"] for f in rec_])])
    tab(T, ["Fact", "Value"], rows)
    T.append("## T19 R2's two ends")
    rows = []
    for v in ("dir", "time"):
        f = R[f"R2_A24_{v}+"]
        p1 = f["phase1"]
        ps = f["per_step"]
        first = (f"shift {fm(ps['mu'][0], 3)}, lowest value of the completion "
                 f"{fm(ps['lowest_value_of_the_completion'][0], 2) if ps['lowest_value_of_the_completion'] else 'none'}, q "
                 f"{fm(ps['q'][0], 3)}, {'accepted' if ps['accepted'][:1] == '1' else 'rejected'}") if ps["mu"] else             "no step: " + f["reason"]
        rows.append([KICK[v], f"{p1['evaluations']} ({p1['iterations']} iterations)", p1["message"],
                     fm(-p1["Delta_end"] / abs(f["E_line"]), 3), first, f"{f['word']} after {f['steps']} steps",
                     fm(f["drop_rel"], 3), fm(f["checks_at_end"]["f4"]["ratio"], 2), fm(f["o8_stop"]["m_bar"], 3),
                     f["counts"][SHIFTS[1]]])
    tab(T, ["Kick", "L-BFGS-B Evaluations", "Its Stop", "Below The Line / E_line After It",
            "The Trust Region's First Step", "End", "Drop / E_line At The Stop", "(F4) Ratio At The Stop",
            "Mean Number", "Count Below -1e-5"], rows)
    T.append("## T15 projection units and sizes")
    rows = []
    for res, v in S["projection"]["timing_unit_counts_and_sizes"].items():
        c = v["counts"]
        rows.append([res, v["n_unknowns"], v["bandwidth"], f"{v['banded_values']:.3g}", v["sampled_nodes"],
                     f"{c['energy_grad']}, {c['hessians']}, {c['factorizations']}"])
    tab(T, ["Res.", "Unknowns", "Bandwidth", "Banded Values", "Sampled Nodes Per Evaluation",
            "Timing Unit: Evaluations, Hessians, Factorizations"], rows)
    return "\n".join(T) + "\n"


def control_read(c, d, Cc):
    """the read and the failing input of one control, as its record holds them"""
    if c == "C-1":
        return ("; ".join(f"{x['grid']}{x['nphi']}: {fm(x['rel'], 2)}" for x in d["rows"]),
                "relative errors " + ", ".join(fm(x["fail_rel"], 2) for x in d["rows"]))
    if c == "C-2":
        return (f"{fm(d['err'], 2)} of the largest entry, {d['checked']} entries, smallest gap {fm(d['min_gap'], 2)}",
                fm(d["failing_err"], 2))
    if c == "C-3":
        p = d["parts"]
        return ((f"(a) {fm(p['a']['abs_over_largest'], 2)}, per entry {fm(p['a']['per_entry'], 2)}; (b) at most "
                 f"{fm(max(x['abs_over_largest'] for x in p['b']), 2)}; (c) at most "
                 f"{fm(max(x['abs_over_largest'] for x in p['c']), 2)}, per entry at most "
                 f"{fm(max(x['per_entry'] for x in p['c']), 2)}"),
                f"{fm(d['failing']['abs_over_largest'], 2)}, per entry {fm(d['failing']['per_entry'], 2)}: not met")
    if c == "C-4":
        return (f"(a) at most {fm(max(d['a']), 2)}; (b) at most {fm(max(x['rel'] for x in d['b']), 2)}",
                "(a) " + ", ".join(fm(x, 2) for x in d["failing"]))
    if c == "C-5":
        p = d["parts"]
        return ((f"(i) {p['i']['word']} {p['i']['grade']} after {p['i']['steps']} steps, largest deviation of "
                 f"abs(y_i) from 1: {fm(p['i']['max_dev'])}, change {fm(p['i']['change'])}; (ii) count {p['ii']['count']}; "
                 f"(iii) {p['iii']['word']} {p['iii']['grade']}, distance {fm(p['iii']['dist'], 2)}; (iv) energies "
                 f"{fm(p['iv']['dE_rel'])} apart, mirror {fm(p['iv']['mirror'])}"),
                (f"(i) {p['i_failing']['word']} after {p['i_failing']['steps']} steps at the saddle; (ii) reads "
                 f"{p['ii_failing']['reading']}"))
    if c == "C-6":
        fi = Cc["failing_input_record"]
        return (f"{d['iterates_plus']} iterates per sign equal to the bit under the director flip; the energies at the "
                f"stops equal to the bit",
                f"the iterates part ({fi['iterates_plus']} iterates per sign, at ring {fi['node']})")
    if c == "C-7":
        return ("; ".join(f"{k}: {v['word']}" for k, v in d["runs"].items()),
                "; ".join(f"{k}: the end test over all ten entries fails" for k, v in d["runs"].items() if v["failing"]))
    if c == "C-8":
        return ("; ".join(f"block {x['block']} at {fm(x['shift'])}: {x['count']} ({x['known']})" for x in d["rows"][::3])
                + "; the same at the other shifts; L5 met on " + ", ".join(k for k, v in d["L5"].items() if v),
                "the counts differ from the known")
    if c == "C-9":
        p = d["parts"]
        m = p["m574"]["parts"]
        r9 = m["d"]["rows"]
        return ((f"(a) Sigma {fm(m['a']['Sigma'])}, A_ps {fm(m['a']['A_ps'])}; (b) S_d {fm(m['b']['S_d'], 10)} against "
                 f"{fm(m['b']['S_d_known'], 10)}; (c) {fm(m['c']['top'], 10)}, {fm(m['c']['cut'], 10)}, "
                 f"{fm(m['c']['wall'], 10)}; (d) on the scan d {fm(r9[0]['d'])}, off it d {fm(r9[1]['d'], 2)} (the bar "
                 f"of M5.74 section 14); (e) {m['e']['word']}, (e') {p['e_prime']['word']}; (f) at most "
                 f"{fm(max(p['f']['errors']), 2)}; (g) {sum(1 for x in p['g']['rows'] if x['ok'])} of "
                 f"{len(p['g']['rows'])} planted cases as planted; (h) {fm(p['h']['error'], 2)}"),
                (f"(b) S_d reads {fm(m['b']['failing_S_d'])}; (d) alpha read {fm(m['d']['failing_alpha'])}; (f) "
                 f"{fm(p['f']['failing_err'], 2)}; (h) {fm(p['h']['failing_err'], 2)}"))
    if c == "C-10":
        L = Cc["listings"]
        return (f"{L[0]['files']} files; the listing after the pool identical, {L[1]['n_differences']} differences",
                "one byte changed in a toy folder: the listings differ")
    if c == "C-11":
        rows = d["rows"]
        return ((f"{len(rows)} stops: every one above its start on its own 3N angles "
                 f"({sum(1 for x in rows if x['above_start'])} of {len(rows)}); above the line where M5.74's read found "
                 f"it ({sum(1 for x in rows if x['above_line'] == x['above_line_574'])} of {len(rows)} agree); the 4N "
                 f"value against M5.74's within {fm(max(x['d4N_err'] for x in rows), 2)}; the lab frame on 3N lab "
                 f"angles within {fm(max(x['lab_err'] for x in rows), 2)} (relative to E_line)"),
                f"below the start on N angles at {sum(1 for x in rows if x['failing_below_start'])} of {len(rows)}")
    if c == "C-12":
        x, y = d["rows"]["crossing"], d["rows"]["no_crossing"]
        return (f"crossing: ratio {fm(x['ratio'], 5)} (closed form {fm(x['closed'], 5)}), fires; no crossing: ratio "
                f"{fm(y['ratio'])}, holds", f"ratio {fm(x['failing_ratio'])}: never fires")
    if c == "C-13":
        out = []
        for k, v in d["cases"].items():
            ph = ", ".join(fm(v["rungs"][r_]["Phi"], 5) for r_ in ANGLE_RUNGS)
            dr = ", ".join(fm(-v["rungs"][r_]["Delta"], 5) for r_ in ANGLE_RUNGS)
            out.append(f"({k.replace('_prime', chr(39))}) {v['outcome']} (falls {ph}; below u = 0 at the end {dr})")
        cp = d["cases"]["c_prime"]
        return ("; ".join(out), f"(c') without the convergence clause reads {cp['outcome_without_convergence']}")
    if c == "C-14":
        x, y = d["rows"]["inside"], d["rows"]["at_node"]
        return (f"inside: ratio {fm(x['ratio'], 5)} (closed form {fm(x['closed'], 5)}), fires; at a node: ratio "
                f"{fm(y['ratio'], 2)}, holds", f"ratio {fm(x['failing_ratio'])}: never fires")
    return "", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kdir", default=str(KDEF))
    ap.add_argument("--summary")
    ap.add_argument("--figures")
    ap.add_argument("--tables")
    a = ap.parse_args()
    K = Path(a.kdir)
    os.environ["MPLCONFIGDIR"] = str(K / "cache" / "mpl")
    rec = read_record(K)
    me = sha(Path(__file__).resolve())
    S = summary(rec, me)
    if a.summary:
        txt = json.dumps(S, indent=None, sort_keys=False, allow_nan=False)
        Path(a.summary).write_text(txt + "\n")
        print(f"summary {len(txt.encode()) + 1} bytes")
    if a.figures:
        figures(rec, a.figures)
    if a.tables:
        Path(a.tables).write_text(tables(S))
    print("report sha256", me)
    for c in S["consistency"]:
        print(("holds  " if c["holds"] else "FAILS  ") + c["check"], c["detail"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
