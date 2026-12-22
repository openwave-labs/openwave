"""M5.77, the report: a reader of the run's result files (written by the frozen copies of m5_77_plain.py,
m5_77_continue.py, m5_77_reads.py and m5_77_run.py). It was written after the words, apart from the frozen set. It
decides no word and changes none, evaluates no energy, gradient or Hessian, and writes nothing into the run folder
except its matplotlib cache. It copies the words, the numbers and the prints into the tracked summary, draws the four
figures from the stored trails, contents, radial profiles and solved lines, and prints the tables of the findings page.

EQUATIONS (the plan's numbering, m5_77_task_details.md; implemented in the frozen scripts, read here)
    (G1) Phi(s) = Delta[x_kick] - Delta[x_s], Phi_c = Delta[x_300] - Delta[x_end], both on 3N angles
    (G2) omega_out = ||P_out (x - x_line)||_G^2 / ||x - x_line||_G^2 (rho >= 0.9 R_w), p_k the same on ring k
    (G3) the rule per record kick; (G4) Phi_12 - Phi_8 > max(2 |Phi_8 - Phi_8(seed 7577)|, 1e-2 Phi_8)
    (G5) sigma = (E_pin - E_4 - pi K delta^2 / 4) / (E_pin + E_4), sigma_W with the wall's flux
    (G6) the plain term, (G7) its coefficient, (G8) the core radius, (G9) the slope, (G10) the core energy
    (G11) the separable family, (G12) the minor-block term, (G13), (G14) the kinetic form
The quantities this reader derives from the stored numbers (no energy is evaluated):
    the energy after a step:       E_new of the step if it was accepted, else E of the step
    the change per step:           the difference of those over |E_line| (E_line,K in part 2), means over the last
                                   10, 50 and 100 steps
    the power law beside the word FALLS FURTHER, NO ENDPOINT: the fall per step over the eight blocks of 25 steps
                                   from step 100 to step 300, a line fitted in the logarithms at each block's middle, its mean
                                   over steps 901 to 1000; the ratio is the run's mean over it
    the radial bands:              sums of the stored p_k over the rings of a band
    the residual of (G11) times rho^2, from the stored profiles of the residual
    the clauses of (G3):           each clause's inputs as the result files hold them, beside words.json's list

READ, NOT RECOMPUTED (equation-to-code map of the record)
    (G1), (G2), (G4), O13 to O17   m5_77_continue.py  run_continuation, omega_out, o13, rise_g4, sigma_state
    (G5) to (G10)                  m5_77_plain.py     sigma_of, q_change, coefficients, core_radius, slope_fit, s_tail
    (G11) to (G14)                 m5_77_reads.py     separable, stored_gaps, minor_block_read, kinetic_read
    (G3), the words                m5_77_run.py       rule_g3, words_p1, words_p2, words_p3

MODES (the run folder defaults to ../checkpoints/m5_77/run, relative to this script)
    python3 -I -B m5_77_report.py --summary ../data/m5_77_summary.json
    python3 -I -B m5_77_report.py --figures ../plots
    python3 -I -B m5_77_report.py --tables OUT.md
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
RDIR = HERE.parent
KDEF = RDIR / "checkpoints" / "m5_77" / "run"
RES4 = ("A24", "A36", "A48", "B24")
ANG3 = ("A24", "A36", "A48")
NPHI = {"A24": 24, "A36": 36, "A48": 48, "B24": 24}
KTAGS = ("K1", "K2", "K3")
FRAC = {"K1": "0.1", "K2": "0.3", "K3": "1"}
KICK = {"dir": "pair-to-director", "time": "pair-to-time"}
P1_STEPS = (300, 350, 400, 500, 700, 1000)
P2_STEPS = (10, 30, 100, 300)
SHIFTS = ("-1e-06", "-1e-05", "-0.0001")
FIRST_IDENTITY = "49c3a72388c01f58ac738495b824e26ab1cf91640cdcf017587714d5f50652ee"
NO_TRACK = ("wall_s", "started_epoch", "ended_epoch", "epoch", "traceback", "source", "mem_rule_values",
            "pool_ended_epoch", "before", "after", "hours_left", "threshold_h", "path", "peak_used", "mem", "jobs_h")
BANDS = (("< 1e-3", 0.0, 1e-3), ("1e-3 to 1e-2", 1e-3, 1e-2), ("1e-2 to 0.1", 1e-2, 0.1), ("0.1 to 0.3", 0.1, 0.3),
         ("0.3 to 1", 0.3, 1.0), ("1 to 4", 1.0, 4.0), ("4 to 0.9 R_w", 4.0, None), (">= 0.9 R_w", None, None))
CONT = ["C_R1_%s_%s+" % (r, v) for v in ("dir", "time") for r in RES4]
SEED2 = ["C_R1_A24_dir+_n7577", "C_R1_A24_time+_n7577"]
PRINTS = ["C_R1_A24_dir-", "C_R1_A24_dir+_n0", "C_R1_A24_dir-_n0", "C_R1_A24_time+_n0"]
WALL = ["W12_dir+", "W12_time+"]
P1_RUNS = CONT + SEED2 + PRINTS + WALL
P2_RUNS = ["P2_%s_%s_%s+" % (r, k, v) for k in KTAGS for v in ("dir", "time") for r in RES4]
C77 = tuple("C-%d" % i for i in range(15, 31))
C75 = ("C-1", "C-2", "C-3", "C-4", "C-5", "C-8", "C-9", "C-11", "C-12", "C-13", "C-14")

AMENDED = {
    "C-15": dict(known="on C-13's ring, case (b), at 24 angles by R1 (Amendment 1): 14 steps run straight equal to the "
                       "bit 7 steps continued for 7 more from the state and radius at step 7, and 15 steps equal 12 "
                       "continued for 3 more, with the run's start energy carried; Φ of (G1) equal",
                 failing="the continuation started at the rule's own first radius: the iterates part; the run's start "
                         "energy dropped: Φ of (G1) parts (Amendment 1)",
                 already="M5.75's stored record of C-13, where the step counts come from (Amendment 1)"),
    "C-23": dict(failing="the term's gradient scaled by 0.9 in the solve, on which (b) misses (G5); its reading of (G9) "
                         "is printed (Amendment 2)",
                 already="the first try (Amendment 2): (b) σ = −1.80e-5 and S_fit / S_tail − 1 = 4.2e-6; the failing "
                         "input, σ = −2.11e-2 and 2.74e-6"),
}

# the deviations and readings of the run's log, in the plan's terms
DEVIATIONS = [
    ("E-1", "deviation", "Amendment 2: \"the second try is taken under this wording\"; § 14: \"between tries only a "
     "defect of the control's own script may change\"",
     "the retry path of the scripts implements § 14's rule and refused the changed condition; the amendment was carried "
     "by a second freeze of the scripts with the serial part run again in full, not by a retry. The first launch is "
     "kept whole, and every control's second try is compared with its first to the bit", "every word"),
    ("E-2", "form", "Amendment 2: \"with 'Already Read' naming the first try\"",
     "C-23's record names the first try in a field of its own, `already_read_amendment_2`; its field `already_read` "
     "still reads \"none\"", "none"),
    ("E-3", "form", "§ 2: the start of a continued run", "the numbers of the four start checks are written with each "
     "run's result at its end; at the start only a refusal is written, and there was none", "none"),
    ("E-4", "reading", "§ 15: one go is capped at 48 hours of wall time",
     "the cut order was also applied against the hours left between the launch and the cap of the go, the launch not "
     "being at the go; it cut nothing (R-31)", "none"),
    ("E-5", "print", "§ 5, printed beside FALLS FURTHER, NO ENDPOINT: \"the fall per step over the last 100 steps "
     "against the trail's own power law fitted on steps 100 to 300 (a ratio), the count below −1e-5 at the stop against "
     "the count at step 300, and σ of (G5)\"",
     "the ratio is in no result file; it was formed after the words, by the report script, from the stored trails: a line "
     "in the logarithms through the mean falls of the eight blocks of 25 steps from step 100 to step 300, each at its "
     "middle. The plan-time probe Q11 also took the block of steps 76 to 100, which lies outside the window the plan "
     "writes. The counts at step 300 are M5.75's", "none: no bar"),
    ("E-6", "note", "§ 7, the energy, rule 5: FALLS ON EVERY RUNG, \"no endpoint within the cap\"",
     "at c/c* = 1 seven of the eight record runs did not spend their cap; the note reads there as \"no endpoint, stopped "
     "before the cap by the route's round-off rule\". The note is printed as the rule writes it", "none"),
    ("E-7", "note", "§ 12: \"with the gap and the residual printed\"; \"the place names the limit in which the residual "
     "vanishes\"", "the plan gives no bar for where the residual fails; the code's is 1e-8 in absolute value (R-18, "
     "R-32), a size of the code's own. the residual fails outside the core at any bar below 0.2 (section 6 of these findings)", "the word "
     "of the separable read, at both of its parts"),
    ("E-8", "note", "§ 5: \"the count below −1e-5 at the stop\"; M5.75 § 4's counts at three shifts",
     "the count of negative directions at the stop of every run of part 1 carries the count's own flag of a singular pivot "
     "(a pivot of the elimination within 4 machine epsilons of its largest, or zero), at all three shifts; most of M5.75's "
     "stops carry it too, which its page did not say. The counts are printed as read, and such a count is not certain to "
     "the unit. No run of part 2 and no line carries the flag", "none: the end test reads a factorization, not the count"),
    ("E-9", "deviation", "Research body: `m5_77_plain.png`, \"the enclosed energy and its slope\"",
     "the enclosed energy as a function of the radius is in no result file, and no energy was evaluated on a stored state "
     "after the run; the figure shows the half-gap of the solved lines with the far field of § 10 and the stored slopes "
     "S_fit against S and S_tail in its place", "none"),
    ("E-10", "note", "M5.75 § 4, SHALLOW SADDLE AT ROUND-OFF: \"no endpoint, the lowest value and its predicted decrease "
     "printed\"", "the two numbers are in the route's saved state of each such run and not in its result file; they are "
     "printed here from the saved state", "none"),
    ("E-11", "deviation", "M5.75 § 4, the round-off rule: \"when the model's predicted decrease is below $`10^{3} \\rho`$ "
     "... q is no longer read\"",
     "the code's test also fires where the model predicts a rise: a predicted decrease below zero is below the bar. That is "
     "what ended the seven runs at c/c* = 1. On each, the last 2 to 4 steps started from one state with one negative "
     "direction; the completion of the step found a vector with a positive quotient, along which the model rises, and the "
     "completed step was refused and the radius multiplied by 4 until it passed its limit. The plain step before the "
     "completion had a predicted decrease thousands of times above the bar and was not tried. So these runs did not end at "
     "round-off, and their stops are not settled states", "none: the words ask only that no endpoint was reached; the falls "
     "at c/c* = 1 are read at these stops"),
    ("E-12", "form", "C-29: \"identical before the first import and after the last process\"; § 14: at most three tries",
     "two files crossed from the first launch to the second: C-29's first listing, taken before the first import of the "
     "first launch and not taken again, so that the later listings are compared with the older one (stricter), and the log "
     "of the tries, so that every control's second run counted as its second try", "C-29's met; the count of tries"),
    ("E-13", "deviation", "§ 12: the coefficients and the residual \"printed as functions of the radius together with "
     "αν and γν\"", "the result files hold α, β and the residual at every 40th Gauss point for three numbers, and of γ only "
     "its largest absolute value for each key, number and structure; γ is printed as that", "none"),
    ("E-14", "note", "§ 12, the split to zero, printed: \"the gap of (ii), extrapolated to that limit, lies within the "
     "extrapolation's own step\"", "the code sets the gap at the split zero to 0 whenever the fitted power of δ is "
     "positive, so this part of the print could not miss; only the residual could", "none: a print"),
    ("E-15", "defect of the plan", "(G5), § 6: \"with k the whole radial stiffness on the half-gap, the plain term's K and "
     "A2's\"", "k leaves out the commutator's own stiffness at the wall, 8 κ (δ/2)² / R_w² = 2.81e-5 at κ = 1, a share of "
     "2.63e-4 to 2.74e-4 of k at the three coefficients. The code follows the plan's formula. σ_W is smaller than it should "
     "be by at most 7.82e-10; σ holds no wall term", "none: σ_W is a print"),
    ("E-16", "defect of the control", "C-25: \"B of (G10) against its closed form within 1e-8 relative\"",
     "both sides of the control's comparison take the code's own energy and the same core radius, so it reads 0 and cannot "
     "miss. Against the constructed winding's analytic energy, formed after the run, B is off by 7.95e-4 relative (the "
     "energy by 1.53e-5, the grid's interpolation)", "none: (G10) carries no bar in the run and is a print"),
    ("D-1", "deviation", "C-21: \"on Q23's toy with A2 (other parameters, grid A's geometry, K3) against its own value, "
     "1.49e-6 of E_pin + E_4\"; C-25: \"S_tail's code against Q23's toy\"",
     "Q23's code was not at hand to the scripts' writer; the toy was rebuilt from the plan's words, and \"against its own "
     "value\" read as the reader's wall term against the same term from the toy's own one-dimensional energies. The "
     "rebuilt toy reads 6.0e-7 where the plan prints 1.49e-6: the plan's words left two of its parameters open, and the "
     "rebuilt toy took A2's stiffness as 0.0395 for 0.051 and a quartic eight times the plan's toy's. C-25's tail was "
     "compared with an independent integration of the slope form, at K = 0.01, H = 1 and k = 0.3, which are the parameters of "
     "no toy (A2's stiffness on the plan's toys gives k = 0.112 at that K). C-21's reference takes the same k as (G5), so "
     "the control could not have shown the stiffness that k leaves out (E-15). A read on the plan's own toy was made after the run (§ 7 "
     "of this page)", "C-21's and C-25's met, and through them every word of parts 1 and 2 by the code's lists of guards"),
    ("R-1", "reading", "§ 9: \"M5.70's end test on the sector (the factorization of H + σG, the half decrement at most "
     "1e-24 of the energy)\"", "σ is not stated: read as 0, the strictest; the bar 1e-24 as written; the clause on the "
     "last step (u changed by at most 1e-12 of itself) kept", "part 2's lines"),
    ("R-2", "reading", "§ 9: \"M5.70's continuation (the read's damped Newton)\"", "M5.70's bar on how far the line may "
     "move (1e-3 of b0) is not applied to the solves with a term, where the line is meant to move; it is applied, with "
     "the end test 1e-26, to the solve on the wall 12", "part 2's lines, part 3's second item, the wall arm"),
    ("R-3", "reading", "§ 9: \"R1 with ΔK in place of Δ\"", "the route's own scales (the round-off size, the end test, "
     "the floors of (F4) and (F5)) use the stored line's energy; the words' bars use E_line,K per rung", "none"),
    ("R-4", "reading", "§ 8: \"(F4) sees only the eigenvalue terms\"", "(F4) and (F5) are read on ΔK, the term on both "
     "sides of each check", "none"),
    ("R-5", "form", "§ 6: the stated steps", "M5.75's trust region imported unchanged; the list of steps at which it "
     "calls its readout is set for the call", "none"),
    ("R-6", "reading", "§ 2: \"at the radius the stored state holds after step 300\"", "the start is the saved route "
     "state's field, its hash checked against M5.75's summary beside the stop's; the first energy at the stop is "
     "evaluated by the route's gradient call and must equal M5.75's held energy", "every word of part 1"),
    ("R-7", "reading", "§ 9: \"at the amplitude (E3) fixes on A24 at that coefficient\"", "A24's amplitude is read in "
     "the grid-A solve's own job, so that the finer rungs do not wait for A24's carry", "none"),
    ("R-8", "reading", "§ 15: the order of the pool", "the first job in § 15's order whose prerequisites have ended "
     "starts first; a ready job that does not fit the memory rule waits and none passes it", "none"),
    ("R-9, R-10", "reading", "§ 15, the cut order", "\"does not lower the projection\" read on the total over the slots; "
     "\"part 2's B24 runs\" read with their solves and carries; not used, nothing was cut", "none"),
    ("R-11, R-12", "reading", "§ 7, the energy, rules 1 and 2", "the runs a word needs are the rungs its outcome's rule "
     "names; a carry check or the pre-test missed on the wall arm withholds every outcome of that kick (stricter)",
     "the energy words"),
    ("R-13", "reading", "§ 14's Guards", "C-18, C-19 and C-21 guard every word of part 1 (stricter); part 2's guards "
     "include C-20 to C-25; each read of part 3 has its own", "every word"),
    ("R-14", "reading", "(G9): \"the fit on the same window of S (1 − ...)\"", "the least-squares slope against ln R, "
     "on the same nodes as S_fit, of the enclosed form whose slope is that bracket", "(G9)"),
    ("R-15", "reading", "§ 9: the carry's (G9)", "a miss of (G9) reads NOT CARRIED; a miss of (G5) reads STATIONARITY "
     "MISSED; neither occurred", "none"),
    ("R-16", "reading", "§ 6: σ at an endpoint", "applied to parts 1 and 2 alike; no endpoint was reached", "none"),
    ("R-17", "reading", "(G11): \"the two entry structures of the lowest vectors\"", "(1, i) / 2 on the pair-to-time and "
     "on the pair-to-director entries, the lab number ν − 1/2; the other polarization printed beside", "the separable "
     "read"),
    ("R-18, R-32", "reading", "§ 12: \"the place names the limit in which the residual vanishes\"", "the residual fails "
     "where its absolute value passes 1e-8; the core names the split to zero, the wall the wall to infinity, nowhere "
     "none needed, elsewhere or several places none", "the separable read"),
    ("R-19", "reading", "§ 12: \"within the extrapolation's own step at every number read\"", "the step is the distance "
     "of the extrapolated gap from grid C's, and in the split the smallest key's gap", "the separable read"),
    ("R-20", "reading", "§ 12: \"|μ / μν − 1| ≤ 1e-2\"", "read on both of the lowest two values at every number, "
     "coefficient and grid (stricter than the lowest alone); the lowest values alone miss it too", "the minor-block "
     "word"),
    ("R-21", "reading", "(G13): \"in the lab frame by (E2)\"", "evaluated in the co-rotating frame, the lab map being a "
     "turn of the pair plane that commutes with η; the vectors whole, so that premise (ii) is a reading", "the kinetic "
     "words"),
    ("R-22", "reading", "C-22 (a), C-24, C-26 (a), C-27 (b), C-28", "the inputs the plan does not fix (a transition "
     "radius, a core radius, three seeds) were chosen before the freeze", "those controls' met"),
    ("R-23", "reading", "C-17: \"O8 within 1e-12\"", "the largest absolute difference over f_top, the mean number and "
     "the weights by number", "C-17's met"),
    ("R-24", "reading", "(G7): a, b and 𝒬 of the stored line", "read from the energy of a field independent of the "
     "angle", "the three coefficients"),
    ("R-25", "form", "C-8 reproduced", "M5.75's carries rerun under this task's identity; the continuations read M5.75's "
     "own stored carries, hash checked", "none"),
    ("R-26", "reading", "(G4): \"the last stated step s* both runs reached\"", "step 1000 for both kicks", "none"),
    ("R-27", "reading", "§ 14: \"a control not met after three tries\"", "a control that raises counts a try; a miss "
     "with tries left stops the launcher", "none"),
    ("R-28, R-34", "reading", "C-29: \"with research/checkpoints/m5_75/ added\"", "the whole folder listed; files named "
     ".DS_Store left out by name", "C-29's met"),
    ("R-29", "reading", "M5.74's readouts' core radius", "the lines with the term and on the wall 12 use their own",
     "none"),
    ("R-30", "reading", "§§ 5, 13: endpoints on some rungs only", "NOT DECIDED with the rungs named; the case did not "
     "occur", "none"),
    ("R-31", "reading", "§ 15: \"One go is capped at 48 hours of wall time\"; the cut order \"once, before the controls\"",
     "at a launch that is not at the go, the cut order is applied also while the projection passes the time left to the "
     "cap, and the go needs the projection within it (E-4)", "none"),
    ("R-33", "reading", "§§ 7, 10: against the author's dated statements", "no statement where the energy word is NOT "
     "DECIDED; the case did not occur, every energy word reads FALLS ON EVERY RUNG", "none"),
    ("R-35", "reading", "§ 2; Amendment 1: a stop inside the Newton steps", "starts no continuation; none of the "
     "fourteen is", "none"),
]

CODE_READS = [
    dict(reading="first, by a second reader with tests of its own: the equations, the continuation, the readouts, part 3",
         blocker=2, major=2, minor=5),
    dict(reading="second, by a third reader with tests of its own: the deviations, the rules and words, the controls, "
                 "the launcher", blocker=1, major=8, minor=7),
    dict(reading="third, by a fourth reader, after the fixes, with Amendment 1's draft beside the code", blocker=0,
         major=3, minor=6),
]
FIXES = [
    ("first", "an end word could never read SPLITS THE SPECTATOR PAIR or ANOTHER ENDPOINT: the split of the description "
              "is now set by M5.75's rule, part 2's from each run's own kick"),
    ("first", "a failed count or bisection read as THE LINE HOLDS AT 3/2: it now reads NOT CARRIED"),
    ("first", "(G12)'s count read at −1e-6: now at the plan's −1e-5, a singular count or an unsettled value NOT DECIDED"),
    ("first", "the limit the residual names ignored the place where it fails: the place now names it; the word of record "
              "at the author's limit, the others printed"),
    ("first, second", "a wall-arm run that ends in its first stage read 300 steps late: an explicit offset per record"),
    ("first", "the start of a continued run recorded and not enforced: a run whose start differs does not start"),
    ("first", "the first energy at a stop not compared with M5.75's: compared, to the bit on the same library build"),
    ("first", "readouts completed: O17 at every stated step, O18 at endpoints, the counts at every number where a line "
              "holds, E_line,K per rung"),
    ("first", "the overlap with η taken against the wrong direction (no number changed)"),
    ("second", "the statements beside the author's expectations read with no gate: no statement where the energy word is "
               "NOT DECIDED"),
    ("second", "C-15 as the plan wrote it compared a part of the route that no continuation uses: Amendment 1"),
    ("second", "C-29's last listing taken before the final process: now after it"),
    ("second", "endpoints on some rungs and not on others gave FALLS FURTHER: NOT DECIDED with the rungs named"),
    ("second", "C-20 had no planted miss for five clauses: planted"),
    ("second", "C-21's reference shared the reader's stiffness: taken from M5.70's density"),
    ("second", "a run stopped by a signal counted as ended: the launching stops"),
    ("second", "a retry measured the timing and the cut again and took C-29's first listing again: kept"),
    ("second", "smaller: the library versions recorded, the guards of parts 2 and 3 completed, a lock on the serial "
               "process, the hours left in the cut order, a raising control counted as a try, the bars of a control "
               "frozen against a retry, the sizes given at the launch"),
    ("third", "the start checks asked equality to the bit also on another library build: there within 1e-12, flagged"),
    ("third", "C-20 blind to a missing convergence clause of A24 or A36 against A48: two planted cases"),
    ("third", "statements left standing beside withheld words: withheld with them"),
    ("third", "C-15 blind to the start energy: a second failing input (Amendment 1)"),
    ("third", "smaller: O17 after an end in the first stage, a serial lock left by a stopped driver, the durations read "
              "from the launch record, the note on mixed ends, C-15's \"Already Read\""),
]


# ------------------------------------------------------------------------------------------------------- utilities
def rj(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def clean(x, drop=()):
    """the clock, cost and path fields dropped"""
    if isinstance(x, dict):
        return {k: clean(v, drop) for k, v in x.items() if k not in NO_TRACK and k not in drop}
    if isinstance(x, list):
        return [clean(v, drop) for v in x]
    return x


def g(x, n=6):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x == 0 or isinstance(x, int):
        return x
    return float(f"{x:.{n}g}") if math.isfinite(x) else None


def gd(x, n=6):
    """every float of a structure at n significant digits"""
    if isinstance(x, dict):
        return {k: gd(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [gd(v, n) for v in x]
    return g(x, n)


def fm(x, n=3):
    """a number as the page prints it: n significant digits, a typographic minus"""
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        s = str(x)
    elif x == 0:
        return "0"
    else:
        s = f"{x:.{n}g}"
        if "e" in s:
            m, e = s.split("e")
            s = f"{m}e{e[1:].lstrip('0')}" if e[0] == "+" else f"{m}e-{e[1:].lstrip('0').rjust(2, '0')}"
    return s.replace("-", "\u2212", 1) if s.startswith("-") else s


def rng(v, n=3):
    v = [x for x in v if x is not None]
    a, b = fm(min(v), n), fm(max(v), n)
    return a if a == b else f"{a} to {b}"


def yn(b):
    return "yes" if b else "no"


def base_of(rid):
    return rid[2:] if rid.startswith("C_") else rid


def vec_of(rid):
    return "dir" if "dir" in rid else "time"


# ------------------------------------------------------------------------------------------------------- the record
def read_record(K):
    fz = K / "scripts_frozen"
    R = {f.parent.name: rj(f) for f in sorted((K / "items").glob("*/result.json"))}
    ctl = {f.stem: rj(f) for f in sorted((K / "items" / "controls").glob("*.json"))}
    ctl1 = {f.stem: rj(f) for f in sorted((K / "read_1" / "items" / "controls").glob("*.json"))}
    log = {}
    for line in (K / "driver_log.txt").read_text().splitlines():
        m = re.match(r"\[[^\]]*\] end (\S+) rc (\d+) word (.*)$", line)
        if m:
            log[m.group(1)] = (int(m.group(2)), m.group(3))
    return dict(K=K, R=R, after=rj(K / "items_after" / "c21_c25_on_the_plans_toy.json"),
                b25=rj(K / "items_after" / "c25_b_analytic.json"), words=rj(K / "items" / "words.json"), hashes=rj(fz / "hashes.json")["hashes"],
                identity=(fz / "IDENTITY.txt").read_text().strip(),
                hashes1=rj(K / "read_1" / "scripts_frozen" / "hashes.json")["hashes"],
                identity1=(K / "read_1" / "scripts_frozen" / "IDENTITY.txt").read_text().strip(),
                ctl=ctl, ctl1=ctl1, tries=rj(K / "tries" / "log.json"), log=log,
                carry75={r: rj(K / "items" / f"carry75_{r}.json") for r in RES4},
                carry75_1={r: rj(K / "read_1" / "items" / f"carry75_{r}.json") for r in RES4},
                coef=rj(K / "items" / "coefficients.json"), coef1=rj(K / "read_1" / "items" / "coefficients.json"),
                cut=rj(K / "items" / "cut.json"), timing=rj(K / "items" / "timing.json"),
                c29=[rj(f) for f in sorted((K / "items" / "c29_second").glob("listing_*.json"))],
                c29_first=rj(K / "c29_first_listing.json"), s75=rj(RDIR / "data" / "m5_75_summary.json"),
                plan=(RDIR / "tasks" / "m5_77_task_details.md").read_text())


def plan_rows(text):
    """§ 14's rows, as the plan writes them: {C-n: (control, known answer, failing input, guards, already read)}"""
    out = {}
    for line in text.splitlines():
        m = re.match(r"\| (C-\d+) \| ", line)
        if m:
            c = [x.strip() for x in line.strip().strip("|").split(" | ")]
            if len(c) == 6:
                out[c[0]] = tuple(c[1:])
    return out


def scale_of(r):
    return abs(r.get("E_line_K") or r["E_line"])


def start_energy(r):
    return r["start"]["dE_start"] if "start" in r else r["dE_start"]


def trail(r):
    """[(step from the kick, the energy after it)], the whole run"""
    t = [(0, start_energy(r))]
    if r.get("trail75"):
        t += [(int(s), e) for s, e in r["trail75"]]
    off = int(r.get("offset") or 0)
    return t + [(off + h["step"], h["E_new"] if h.get("accepted") else h["E"]) for h in r["route"]["history"]]


def at_step(r, s):
    v = None
    for k, e in trail(r):
        if k <= s:
            v = e
    return v


def last_step(r):
    return trail(r)[-1][0]


def shallow(rec, rid):
    """the lowest value of (H, G) at a stop SHALLOW SADDLE AT ROUND-OFF, as the route's saved state holds it (the
    result file does not)"""
    import numpy as np
    z = np.load(rec["K"] / "items" / rid / "state_R1.npz", allow_pickle=False)
    o = json.loads(str(z["state_json"]))["outcome"]
    return dict(lowest=o["lowest"]["value"], bracket=o["lowest"]["bracket"], pred=o["pred"]) if o.get("lowest") else None


def wall_fix(c, delta=0.03, R_w=8.0):
    """sigma_W with the stiffness of the commutator at the wall, 8 kappa (delta / 2)^2 / R_w^2 at kappa = 1, which (G5)'s k
    leaves out: from the stored sigma, sigma_W and k (the wall's term is linear in the stiffness)"""
    q = 8.0 * (delta / 2.0) ** 2 / R_w ** 2
    w = c["sigma_W"] - c["sigma"]
    return dict(stiffness=q, share_of_k=q / c["k"], wall_term=w, missing=w * q / c["k"], sigma_W=c["sigma_W"],
                corrected=c["sigma_W"] + w * q / c["k"])


def first_stage(rec, rid):
    """the counts of the wall arm's first 300 steps, from its saved route state"""
    import numpy as np
    s = json.loads(str(np.load(rec["K"] / "items" / rid / "state_S1.npz", allow_pickle=False)["state_json"]))
    return dict(steps=s["step"], factorizations=s["nfact"], solve_pairs=s["nsolve"])


def last_steps(r):
    """the trailing steps of a route that its round-off rule refused"""
    out = []
    for h in reversed(r["route"]["history"]):
        if not h.get("round_off"):
            break
        out.append(h)
    return out[::-1]


def rate(r, n, end=None):
    """the mean change of the energy per step over the last n steps, over the line's energy"""
    end = end or last_step(r)
    return (at_step(r, end) - at_step(r, end - n)) / n / scale_of(r)


def power_print(r):
    """the ratio of the run's mean fall per step over its last 100 steps to the power law fitted on steps 100 to 300"""
    import numpy as np
    ss = np.arange(125, 301, 25)
    rr = np.array([(at_step(r, int(s) - 25) - at_step(r, int(s))) / 25 / scale_of(r) for s in ss])
    p = np.polyfit(np.log(ss - 12.5), np.log(rr), 1)
    k = np.arange(901, 1001)
    pred = float(np.mean(np.exp(p[1]) * k ** p[0]))
    got = -rate(r, 100)
    return dict(exponent=float(p[0]), predicted=pred, read=got, ratio=got / pred)


def stated(r):
    """{step from the kick: the stored readouts}; the wall arm's first stage and step 300 included"""
    out = {}
    for src in ((r.get("stage1") or {}).get("stated") or {}, r.get("stated") or {}):
        for v in src.values():
            out[int(v["s"])] = v
    if r.get("at_300"):
        out[300] = r["at_300"]
    return out


def w_of(o8, num):
    return o8["w_p"][int(num)] if float(num).is_integer() else o8["w_a"][int(num - 0.5)]


def profile(rec, rid, s):
    import numpy as np
    z = np.load(rec["K"] / "items" / rid / "profiles.npz", allow_pickle=False)
    key = f"s{s}" if f"s{s}_r" in z.files else "end" if s == "end" else None
    if key is None:
        return None
    return {k: np.asarray(z[f"{key}_{k}"], float) for k in ("r", "p", "mean3", "mean4", "max3", "max4")}


def bands(pr):
    Rw = float(pr["r"][-1])
    out = {}
    for name, lo, hi in BANDS:
        lo_ = 0.9 * Rw if lo is None else lo
        hi_ = (0.9 * Rw if name.startswith("4") else math.inf) if hi is None else hi
        m = (pr["r"] >= lo_) & (pr["r"] < hi_)
        out[name] = float(pr["p"][m].sum())
    return out


def largest(pr, key):
    import numpy as np
    i = int(np.argmax(np.abs(pr[key])))
    return float(pr[key][i]), float(pr["r"][i])


def binned(pr, nb=14):
    """p_k summed, and the two angle means read at the ring nearest the middle, in nb logarithmic bins from 1e-3 to
    the wall (the first bin holds every ring inside 1e-3)"""
    import numpy as np
    Rw = float(pr["r"][-1])
    ed = np.concatenate([[0.0], np.geomspace(1e-3, Rw, nb)])
    ed[-1] = Rw * (1 + 1e-12)
    p, m3, m4 = [], [], []
    for a, b in zip(ed[:-1], ed[1:]):
        m = (pr["r"] >= a) & (pr["r"] < b)
        p.append(g(float(pr["p"][m].sum()), 3))
        i = int(np.argmin(np.abs(pr["r"] - (math.sqrt(a * b) if a > 0 else 0.5 * b))))
        m3.append(g(float(pr["mean3"][i]), 3))
        m4.append(g(float(pr["mean4"][i]), 3))
    return dict(p=p, mean3=m3, mean4=m4)


# ------------------------------------------------------------------------------------------------------- the clauses
def clauses(rec, vec, kt=None):
    """(G3)'s clauses with their inputs as the result files hold them (part 1: kt None)"""
    R = rec["R"]
    ru = {r: R[f"C_R1_{r}_{vec}+" if kt is None else f"P2_{r}_{kt}_{vec}+"] for r in RES4}
    E = {r: scale_of(ru[r]) for r in RES4}
    ep = {r: ru[r]["word"] for r in RES4}
    o8 = {r: ru[r]["readouts"]["o8"] for r in RES4}
    ft = {r: o8[r]["f_top"] for r in RES4}
    cw = {r: w_of(o8[r], 1.5) + w_of(o8[r], 0) for r in RES4}
    oo = {r: ru[r]["omega_out"] for r in RES4}
    Ph = {r: ru[r]["Phi"] for r in RES4}
    held = {r: ru[r]["checks_held_every"] for r in RES4}
    mb = {r: o8[r]["m_bar"] for r in RES4}
    conv = {"A24 against A48": abs(Ph["A24"] - Ph["A48"]) / Ph["A48"],
            "A36 against A48": abs(Ph["A36"] - Ph["A48"]) / Ph["A48"],
            "B24 against A24": abs(Ph["B24"] - Ph["A24"]) / Ph["A24"]}
    DL, GL, WL = "DEFORMED LINE", "MOVES TO THE GRID'S LIMIT", "MOVES TO THE WALL"
    FF = "FALLS FURTHER, NO ENDPOINT" if kt is None else "FALLS, NO ENDPOINT"
    three = {r: ft[r] for r in ANG3}
    rows = [
        (DL, "an endpoint on every rung", ep, all(v == "ENDPOINT" for v in ep.values()), False),
        (DL, "no flag AT THE ANGULAR LIMIT or AT THE INNER CUT", {r: ", ".join(ru[r]["readouts"]["flags"]) or "none"
                                                                   for r in RES4},
         not any(ru[r]["readouts"]["flags"] for r in RES4), True),
        (DL, "w at 3/2 plus w at 0 at least 0.9", cw, all(v >= 0.9 for v in cw.values()), True),
        (DL, "f_top at most 1e-3", ft, all(v <= 1e-3 for v in ft.values()), True),
        (DL, "omega_out at most 1e-3", oo, all(v <= 1e-3 for v in oo.values()), True),
        (DL, "the fall converged, each at most 1e-2", conv, all(v <= 1e-2 for v in conv.values()), True),
        (GL, "(F4) and (F5) held at every check", {r: held[r] for r in ANG3}, all(held[r] for r in ANG3), False),
        (GL, "f_top at least 0.1", three, all(v >= 0.1 for v in three.values()), False),
        (GL, "mean number A36 / A24 at least 1.25, A48 / A36 at least 1.16",
         {"A36 / A24": mb["A36"] / mb["A24"], "A48 / A36": mb["A48"] / mb["A36"]},
         mb["A36"] / mb["A24"] >= 1.25 and mb["A48"] / mb["A36"] >= 1.16, False)]
    if kt is None:
        w = rec["words"]["wall"][vec]
        o3 = {r: ru[r]["omega_out_300"] for r in RES4}
        rows += [
            (WL, "(a) omega_out at least 1e-3", oo, all(v >= 1e-3 for v in oo.values()), False),
            (WL, "(a) omega_out over its value at step 300 at least 10", {r: oo[r] / o3[r] for r in RES4},
             all(oo[r] >= 10 * o3[r] for r in RES4), False),
            (WL, "(b) the rise (G4) on A24", {"Phi_12 - Phi_8": w["diff"], "the bar": w["bar"]}, w["rise"], False)]
        lhs = {r: ru[r]["Phi_c"] / (1e-2 * ru[r]["Phi_300"] + 1e-11 * E[r]) for r in ANG3}
        lab = "Phi_c over its bar 1e-2 Phi(300) + 1e-11 E_line, above 1"
    else:
        lhs = {r: Ph[r] / (1e-2 * abs(ru[r]["Delta_end"]) + 1e-11 * E[r]) for r in ANG3}
        lab = "Phi over its bar 1e-2 abs(Delta_K) + 1e-11 E_line,K, above 1"
    rows += [
        (FF, "an end or a stop with (F4) and (F5) held", {r: held[r] for r in ANG3}, all(held[r] for r in ANG3), False),
        (FF, "no endpoint on some rung", ep, not all(v == "ENDPOINT" for v in ep.values()), False),
        (FF, lab, lhs, all(v > 1 for v in lhs.values()), False),
        (FF, "f_top below 0.1", three, all(v < 0.1 for v in three.values()), False),
        (FF, "omega_out below 1e-3", {r: oo[r] for r in ANG3}, all(oo[r] < 1e-3 for r in ANG3), False)]
    none = not rows[0][3]
    return [dict(outcome=o, clause=c, inputs=i, met=(None if none and at_end else bool(m)), on_the_numbers=bool(m))
            for o, c, i, m, at_end in rows]


# ------------------------------------------------------------------------------------------------------- one run
def run_facts(rec, rid):
    r = rec["R"][rid]
    E = scale_of(r)
    h = r["route"]["history"]
    ro = r["readouts"]
    off = int(r.get("offset") or 0)
    st = stated(r)
    f = dict(id=rid, res=r.get("res") or "A24w12", vec=vec_of(rid), word=r["word"], reason=r["reason"], grade=r["grade"],
             decrement=r["decrement"], steps=r["route"]["steps"], cap=(r.get("cap") or 700), step_from_the_kick=off +
             r["route"]["steps"], accepted=r["route"]["accepted"], negative_curvature_steps=r["route"]["negcurv"],
             factorizations=r["route"]["nfact"], solve_pairs=r["route"]["nsolve"], E_line=r["E_line"],
             E_line_K=r.get("E_line_K"), K=r.get("K"), Delta_start=start_energy(r), Delta_stop=r["Delta_end"],
             Phi=r["Phi"], Phi_rel=r["Phi"] / E, D=r["D"], Phi_300=r.get("Phi_300"), Phi_c=r.get("Phi_c"),
             Phi_c_rel=(r["Phi_c"] / E if r.get("Phi_c") is not None else None),
             steps_that_rose=sum(1 for x in h if x.get("accepted") and x["E_new"] > x["E"]),
             ended_on_a_rejected_step=not h[-1].get("accepted"),
             checks_held_every=r["checks_held_every"], energy_rose=r["energy_rose"],
             change_per_step={f"last {n}": rate(r, n) for n in (10, 50, 100)}, end_sha256=r["end_sha256"],
             f4=dict(checks=len(r["f4"]), largest=max(x["ratio"] for x in r["f4"]), at_the_stop=r["checks_at_end"]["f4"][
                 "ratio"]), f5=dict(checks=len(r["f5"]), largest=max(x["ratio"] for x in r["f5"]),
                                    at_the_stop=r["checks_at_end"]["f5"]["ratio"]),
             counts={s: ro["counts"][s]["count"] for s in SHIFTS}, singular=any(ro["counts"][s]["singular"] for s in
                                                                                SHIFTS),
             flags=ro["flags"], omega_out=r["omega_out"], r_half=r["r_half"], sigma=clean(r["sigma"]),
             sigma_vs_line=r["sigma_vs_line"], o8=gd(ro["o8"], 5), o9=gd(ro["o9"], 5), o10=gd(clean(ro["o10"]), 9),
             m574_readouts=gd({k: v for k, v in ro["m574_readouts"].items() if k not in ("number_fractions", "flags")}, 5),
             number_fractions=gd({k: v for k, v in ro["m574_readouts"]["number_fractions"].items() if k != "numbers"}, 5))
    if "o10_plain" in ro:
        f["term_change_K_Q"] = gd(ro["o10_plain"], 9)
    nc = [x["negative_curvature"]["lowest"] for x in h if x.get("negative_curvature")]
    f["completion_steps"] = dict(all=len(nc), with_a_positive_quotient=sum(1 for x in nc if x > 0))
    if r["word"].startswith("SHALLOW"):
        f["shallow_saddle"] = dict(shallow(rec, rid), last_steps=[dict(
            step=x["step"], radius=x["r"], quotient=x["negative_curvature"]["lowest"], predicted_decrease=x["pred"],
            shift=x["mu"], plain_step_norm=x["ns"], plain_step_decrease_at_least=0.5 * x["mu"] * x["ns"] ** 2,
            bar=1e3 * 1e-15 * abs(r["E_line"])) for x in last_steps(r)])
    if "start" in r:
        a = r["start"]
        f["continued_from"] = dict(stop=r["stop"], sha256=r["c17"]["sha_end"], sha256_due=r["c17"]["sha_end_due"],
                                   state_sha256=r["c17"]["sha_state"], word75=a["word75"])
        f["start_checks"] = {k: a[k] for k in ("X0_rebuilt_equal", "x_equals_end", "newton_at_stop", "dE_start",
                                               "dE_start_stored", "E_first_grad_call", "E_held_by_M575",
                                               "first_energy_equal", "another_build", "refused", "r")}
    if r.get("stage1"):
        f["first_stage"] = dict(word=r["stage1"]["word"], reason=r["stage1"]["reason"], accepted=r["stage1"]["accepted"],
                                radius_after_step_300=r["stage1"]["r"])
    f["stated"] = {str(s): dict(Phi=v["Phi"], Delta=v["Delta"], omega_out=g(v["omega_out"], 5), r_half=g(v["r_half"], 6),
                                sigma=g(v["sigma"]["sigma"], 7), f_top=g(v["o8"]["f_top"], 5),
                                m_bar=g(v["o8"]["m_bar"], 7), w_p=gd(v["o8"]["w_p"], 3), w_a=gd(v["o8"]["w_a"], 3))
                   for s, v in sorted(st.items())}
    f["radial_profile"] = {str(s): binned(profile(rec, rid, s)) for s in sorted(st) if profile(rec, rid, s) is not None}
    if f["step_from_the_kick"] not in st:
        f["radial_profile"]["the stop"] = binned(profile(rec, rid, "end"))
    f["radial_bands"] = {str(s): gd(bands(profile(rec, rid, s)), 5) for s in sorted(st) if profile(rec, rid, s)
                         is not None}
    if f["step_from_the_kick"] not in st:
        f["radial_bands"]["the stop"] = gd(bands(profile(rec, rid, "end")), 5)
    hist = ([dict(x, _s=x["step"]) for x in (r.get("stage1") or {}).get("history") or []] +
            [dict(x, _s=off + x["step"]) for x in h])
    f["energy_after_each_step"] = dict(first_step=hist[0]["_s"], values=[g(x["E_new"] if x.get("accepted") else x["E"], 7)
                                                                         for x in hist])
    f["every_tenth_step"] = [[x["_s"], g(x["r"], 2), g(x.get("q"), 3), g(x.get("mu"), 2)] for x in hist
                             if x["_s"] % 10 == 0]
    return f


# ------------------------------------------------------------------------------------------------------- the checks
def same(a, b, skip=("wall_s", "identity", "try_n", "state", "epoch", "ended_epoch", "started_epoch", "path")):
    """the leaves that differ between two records, the clock, identity, try and path fields left out"""
    out = []

    def walk(x, y, w):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in skip:
                    walk(x.get(k), y.get(k), f"{w}.{k}" if w else k)
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (p, q) in enumerate(zip(x, y)):
                walk(p, q, f"{w}[{i}]")
        elif x != y:
            out.append(w)
    walk(a, b, "")
    return out


def consistency(rec):
    K, R, w, out = rec["K"], rec["R"], rec["words"], []

    def add(what, ok, detail=""):
        out.append(dict(check=what, holds=bool(ok), detail=detail))
    ids = {d.get("identity") for d in list(R.values()) + list(rec["ctl"].values()) + [w, rec["cut"], rec["coef"]]}
    add("every result, control and words record carries the identity of the second freeze", ids == {rec["identity"]},
        f"{len(R)} results, {len(rec['ctl'])} controls")
    for lab, hs, idn in (("second", rec["hashes"], rec["identity"]), ("first", rec["hashes1"], rec["identity1"])):
        t = "".join(f"{h}  {n}\n" for n, h in sorted(hs.items()))
        add(f"the identity of the {lab} freeze is the sha256 over the sorted per-file sha256 lines",
            hashlib.sha256(t.encode()).hexdigest() == idn)
    diff = [n for n, h in rec["hashes"].items() if not (HERE / n).exists() or sha(HERE / n) != h]
    add("the tracked scripts equal their frozen copies", not diff, ", ".join(diff))
    ch = [n for n in rec["hashes"] if rec["hashes"][n] != rec["hashes1"].get(n)]
    add("the two frozen sets differ in m5_77_run.py alone", ch == ["m5_77_run.py"] and
        set(rec["hashes"]) == set(rec["hashes1"]), ", ".join(ch))
    bad = [i for i, (rc, wd) in rec["log"].items() if rc != 0 or str(R[i].get("word")) != wd]
    add("the driver log's word of every job equals its result", not bad and len(rec["log"]) == 62,
        f"{len(rec['log'])} ends logged")
    bad, n4 = [], 0
    for i in P1_RUNS + P2_RUNS:
        r = R[i]
        h = r["route"]["history"]
        e = [x["E_new"] if x.get("accepted") else x["E"] for x in h]
        if any(h[k + 1]["E"] != e[k] for k in range(len(h) - 1)) or e[-1] != r["E_end"] or r["E_end"] != r["Delta_end"]:
            bad.append(i)
        for x in r["f4"]:
            n4 += 1
            if x["d_nE"] != e[x["step"] - 1]:
                bad.append(f"{i} (F4) at step {x['step']}")
        if start_energy(r) - r["Delta_end"] != r["Phi"]:
            bad.append(f"{i} Phi")
        if r.get("Phi_c") is not None and abs(r["Phi_300"] + r["Phi_c"] - r["Phi"]) > 1e-18:
            bad.append(f"{i} Phi_c")
    add("the energy trail of every run is one chain, each (F4) check sits on it, and Φ and Φc of (G1) follow from it",
        not bad, f"{len(P1_RUNS + P2_RUNS)} runs, {n4} checks {', '.join(bad[:4])}".strip())
    bad = [i for i in P1_RUNS if R[i].get("start") and not (
        R[i]["start"]["X0_rebuilt_equal"] and R[i]["start"]["x_equals_end"] and not R[i]["start"]["newton_at_stop"] and
        R[i]["start"]["dE_start"] == R[i]["start"]["dE_start_stored"] and not R[i]["start"]["refused"] and
        R[i]["start"]["E_first_grad_call"] == R[i]["start"]["E_held_by_M575"] and
        R[i]["c17"]["sha_end"] == R[i]["c17"]["sha_end_due"] == R[i]["c17"]["sha_end_summary"])]
    n = sum(1 for i in P1_RUNS if R[i].get("start"))
    add("every continued run passed its start checks: the kick rebuilt, the state, the start value and the first energy "
        "equal to the bit, the stop's hash the plan's", not bad and n == 14, f"{n} runs {', '.join(bad)}".strip())
    s75 = rec["s75"]["runs"]
    bad = [i for i in CONT + SEED2 + PRINTS if [e for _, e in R[i]["trail75"]] !=
           s75[base_of(i)]["energy_at_every_step"][1:]]
    add("the first 300 energies of every continued run are those of M5.75's tracked summary", not bad, ", ".join(bad))
    bad = [f"{v} {r}" for v in ("dir", "time") for r in RES4 if w["part1"]["kicks"][v]["falls"][r] !=
           R[f"C_R1_{r}_{v}+"]["Phi"]] + \
          [f"{k} {v} {r}" for k in KTAGS for v in ("dir", "time") for r in RES4 if w["part2"][k][v]["falls"][r] !=
           R[f"P2_{r}_{k}_{v}+"]["Phi"]]
    add("words.json's falls equal the results' Φ", not bad, ", ".join(bad))
    bad = []
    for v in ("dir", "time"):
        for kt in (None,) + KTAGS:
            x = w["part1"]["kicks"][v] if kt is None else w["part2"][kt][v]
            f = x["falls"]
            if abs(sum(abs(f[r] - f["A24"]) for r in RES4) - x["e_Phi"]) > 1e-18:
                bad.append(f"e_Phi {v} {kt}")
            cl = clauses(rec, v, kt)
            last = [c for c in cl if c["outcome"].startswith("FALLS")]
            if not (all(c["on_the_numbers"] for c in last) and x["outcome"] == last[0]["outcome"]):
                bad.append(f"outcome {v} {kt}")
            if any(all(c["on_the_numbers"] for c in cl if c["outcome"] == o) for o in
                   {c["outcome"] for c in cl if not c["outcome"].startswith("FALLS")}):
                bad.append(f"an earlier outcome met {v} {kt}")
    add("read again on the result files' numbers, every clause of the outcome given is met and each earlier outcome of "
        "(G3) misses one, for the eight kicks; the spreads follow from the falls", not bad, ", ".join(bad))
    bad = []
    for v in ("dir", "time"):
        x = w["wall"][v]
        for s, y in x["by_step"].items():
            s = int(s)
            for key, rid in (("Phi_12", f"W12_{v}+"), ("Phi_8", f"C_R1_A24_{v}+"), ("Phi_8_seed2",
                                                                                   f"C_R1_A24_{v}+_n7577")):
                if y[key] != start_energy(R[rid]) - at_step(R[rid], s):
                    bad.append(f"{v} {s} {key}")
        d = x["Phi_12"] - x["Phi_8"]
        if (d > max(2 * abs(x["Phi_8"] - x["Phi_8_seed2"]), 1e-2 * x["Phi_8"])) != x["rise"] or d != x["diff"]:
            bad.append(f"{v} (G4)")
    add("(G4) and O17 read again from the three runs' trails", not bad, ", ".join(bad[:4]))
    bad = [i for i in P1_RUNS + P2_RUNS if not (R[i]["readouts"]["counts"][SHIFTS[0]]["count"] >= R[i]["readouts"][
        "counts"][SHIFTS[1]]["count"] >= R[i]["readouts"]["counts"][SHIFTS[2]]["count"])]
    fl = [sum(1 for i in ids_ if any(R[i]["readouts"]["counts"][s]["singular"] for s in SHIFTS))
          for ids_ in (P1_RUNS, P2_RUNS)]
    add("the counts at the three shifts are ordered", not bad, f"the flag of a singular pivot stands on the counts of "
        f"{fl[0]} of {len(P1_RUNS)} runs of part 1 and {fl[1]} of {len(P2_RUNS)} of part 2")
    bad = [i for i in P1_RUNS + P2_RUNS if sha(K / "items" / i / "end.npz") != R[i]["end_sha256"]]
    add("the stored state at every stop has the sha256 its result names", not bad, ", ".join(bad))
    mb = R["P3_minor"]["result"]
    ro = [abs(x - 1) for gr in mb["grids"].values() for f in gr.values() for b in f["blocks"].values() for x in b["ratios"]]
    cb = [b["count_below"] for gr in mb["grids"].values() for b in gr["1.0"]["blocks"].values()]
    add("the minor-block word follows from its rows: not KEEPS (a ratio off by more than 1e-2), not REMOVES (values below "
        "the band at the full coefficient)", max(ro) > 1e-2 and min(cb) > 0 and w["part3"]["minor"]["word"] ==
        "CHANGES THE TREND", f"largest distance {max(ro):.4g}, smallest count {min(cb)}")
    rows = R["P3_separable"]["result"]["stored"]["rows"]
    miss = [k for k, v in rows.items() if abs(v["grid"]["g_inf"]) > v["grid"]["step"]]
    add("the separable word follows from its two parts, each of which misses by itself", len(miss) > 0 and
        all(v["place"] == "elsewhere" for v in R["P3_separable"]["result"]["residuals"].values()) and
        w["part3"]["separable"]["word"] == "NOT EXACT", f"the gap passes its step at {len(miss)} of {len(rows)} rows")
    tr = rec["tries"]["tries"]
    bad = [c for c in C77 + C75 if [t["try_n"] for t in tr[c]] != [1, 2] or tr[c][0]["identity"] != rec["identity1"] or
           tr[c][1]["identity"] != rec["identity"] or not tr[c][1]["met"] or (tr[c][0]["met"] != (c != "C-23"))]
    add("every control has two tries, one per freeze; every one met at the second, every one but C-23 at the first",
        not bad and len(tr) == 27, f"{len(tr)} controls")
    d = {c: same(rec["ctl1"][c], rec["ctl"][c]) for c in rec["ctl"]}
    oth = sorted(c for c, v in d.items() if v)
    cd = [k for r in RES4 for k in same(rec["carry75_1"][r], rec["carry75"][r])] + same(rec["coef1"], rec["coef"])
    add("the 26 other controls, M5.75's carries and the coefficients read the same to the bit in the two launches; C-23 "
        "differs in its verdict and its two new fields only", oth == ["C-23"] and not cd and
        sorted(d["C-23"]) == ["already_read_amendment_2", "failing.misses_G9_printed", "failing_input_fails", "met"],
        "C-23: " + ", ".join(d["C-23"]))
    L = rec["c29"]
    add("C-29: the listings after the pool, after the last process and at the driver's exit are identical to the first",
        all(x["identical"] and x["digest"] == rec["c29_first"]["digest"] for x in L) and len(L) == 3,
        f"{L[0]['files']} files, {len(L)} listings")
    return out


# ------------------------------------------------------------------------------------------------------- summary
def controls_of(rec):
    pr = plan_rows(rec["plan"])
    out = {}
    for c in C77 + C75:
        d = rec["ctl"][c]
        if c in C77:
            name, known, fail, guards, already = pr[c]
            am = AMENDED.get(c, {})
            known, fail, already = am.get("known", known), am.get("failing", fail), am.get("already", already)
        else:
            q = rec["s75"]["controls"][c]
            name, known, fail, guards = "M5.75's " + c + ", rerun", q["plan_known_answer"], q["plan_failing_input"], \
                q["guards"]
            already = "M5.75's reading (a reproduction)"
        out[c] = dict(control=name, tries=[dict(try_n=t["try_n"], freeze=("first" if t["identity"] == rec["identity1"]
                                                                          else "second"), met=t["met"],
                                                known_answer_met=t["known_answer_met"],
                                                failing_input_fails=t["failing_input_fails"])
                                           for t in rec["tries"]["tries"][c]],
                      met=d["met"], plan_known_answer=known, plan_failing_input=fail, guards=guards, already_read=already,
                      differs_from_the_first_try=same(rec["ctl1"][c], d),
                      record=gd(clean(d, ("identity", "state")), 10))
    out["C-23"]["first_try_record"] = gd(clean(rec["ctl1"]["C-23"], ("identity", "state")), 10)
    out["C-29"]["listings"] = [clean(x, ("identity",)) for x in rec["c29"]]
    return out


def carry_facts(c, chk=None):
    v = {}
    for k, x in c["vectors"].items():
        v[k] = dict(found=x["found"], value=x["mu"], a=x["a"], content=clean(x["content"]), L4=x["L4"]["rel"],
                    pretest=dict(word=x["pretest"]["word"], R=[y["R"] for y in x["pretest"]["rows"]]), carried=x["carried"])
    return dict(checks=clean(c["checks"]), vectors=v, block_at_3_2=dict(count_below=c["block"]["count_below"],
                values=[x["value"] for x in c["block"]["values"]], failed=c["block"]["failed"]), missed=c["missed"],
                line_checks=clean(chk) if chk else None)


def summary(rec, me_sha):
    R, w, K = rec["R"], rec["words"], rec["K"]
    wd = json.loads(json.dumps(w))
    for v in wd["controls"].values():
        if "listing_after_last" in v:
            v["listing_after_last"].pop("path", None)
    wd = clean(wd)
    sep = R["P3_separable"]["result"]
    prof = {k: {a: gd(b[::4], 5) for a, b in v.items()} for k, v in sep["profiles"].items() if k.endswith("time")}
    ds = {}
    for f in sorted((K / "items").rglob("*.npz")):
        if f.name in ("end.npz", "profiles.npz", "line.npz", "vectors.npz", "sections.npz"):
            rel = f.relative_to(K)
            ds[str(rel)] = sha(f)
    tm = {r: {k: v[k] for k in ("n", "kd", "banded_values", "sampled_nodes")} for r, v in rec["timing"].items()
          if isinstance(v, dict) and "n" in v}
    return dict(
        task="M5.77", note=("a reader's summary, written after the words: every word copied from words.json, every number "
                            "from the result files; no wall time, speed, clock time or memory number"),
        identity=rec["identity"], identity_of_the_first_freeze=rec["identity1"], scripts_sha256=rec["hashes"],
        report_script_sha256=me_sha, words=wd,
        clauses=dict(part1={v: gd(clauses(rec, v), 7) for v in ("dir", "time")},
                     part2={k: {v: gd(clauses(rec, v, k), 7) for v in ("dir", "time")} for k in KTAGS}),
        controls=controls_of(rec), carries75={r: carry75(rec["carry75"][r]) for r in RES4},
        coefficients=clean(rec["coef"], ("identity",)),
        solves={i: dict(word=R[i]["word"], K=R[i]["K"], E=R[i]["E"], E_term=R[i]["solve"]["E_term"],
                        steps=dict(damped=R[i]["solve"]["rec"]["damped_steps"], exact=R[i]["solve"]["rec"]["exact_steps"]),
                        end_test=R[i]["solve"]["rec"]["end_test"], a24=R[i].get("a24")) for i in R if i.startswith("S2_")},
        carries={i: carry_facts(R[i]["carry"], R[i]["checks"]) for i in R if i.startswith("P2C_")},
        wall_line=dict(nodes=R["W12_line"]["nodes"], ratio=R["W12_line"]["ratio"], inside_equal=R["W12_line"][
            "inside_equal"], E=R["W12_line"]["solve"]["E"], end_test=R["W12_line"]["solve"]["rec"]["end_test"],
                       sigma=clean(R["W12_line"]["line_sigma"]), carry=carry_facts(R["W12_line"]["carry"])),
        projection=dict(sizes=tm, plan_at_caps="about 5.9e9 node-evaluations, 8.8e9 local-Hessian points, 1.7e7 ring "
                        "projections, 2.5e5 banded factorizations, 3.8e5 solve pairs, over 40 runs and part 3",
                        spent=dict(note="the wall arm's two first stages included",
                                   **{a: sum(R[i]["route"][b] for i in P1_RUNS + P2_RUNS) +
                                      sum(first_stage(rec, i)[a] for i in WALL)
                                      for a, b in (("factorizations", "nfact"), ("solve_pairs", "nsolve"),
                                                   ("steps", "steps"))}),
                        cut={k: rec["cut"][k] for k in ("cont_cap", "p2_cap", "dropped", "steps", "skipped", "go")}),
        runs={i: run_facts(rec, i) for i in P1_RUNS + P2_RUNS},
        prints_beside_falls_further={i: power_print(R[i]) for i in P1_RUNS},
        part3=dict(separable=dict(residuals=gd(sep["residuals"], 7), stored=gd(sep["stored"], 9),
                                  profiles_every_160th_point=prof, residual_limit=sep["residual_limit"],
                                  identity=sep["identity"]),
                   minor=gd(clean(R["P3_minor"]["result"], ("rec",)), 10), kinetic=R["P3_kinetic"]["result"]),
        consistency=consistency(rec), deviations=[dict(id=a, kind=b, plan_sentence=c, reading=d, rests_on=e)
                                                  for a, b, c, d, e in DEVIATIONS],
        read_after_the_run=gd({k: v for k, v in rec["after"].items() if k != "what"}, 10),
        c25_core_energy_after_the_run={k: v for k, v in rec["b25"].items() if k != "what"},
        sigma_W_with_the_commutators_stiffness={f"{r_}_{k}": wall_fix(R[f"P2C_{r_}_{k}"]["checks"])
                                               for r_ in ("A24", "B24") for k in KTAGS},
        code_reads=CODE_READS, fixes_before_the_run=[dict(found_by=a, fix=b) for a, b in FIXES],
        datasets_sha256=ds,
        thinning=("the energy after every step of every run at 7 significant digits (a continued run's from step 301, the "
                  "first 300 in M5.75's summary); the radius, q and the shift at every tenth step as [step, r, q, mu]; "
                  "the radial profiles of O13 in 14 logarithmic bins (the first bin every ring inside 1e-3), p summed, the "
                  "two angle means read at the ring nearest each bin's middle; the full profiles are in each run's "
                  "profiles.npz"))


def carry75(c):
    return dict(met=not c["missed"], L5=c["checks"]["L5"].get("count"), missed=c["missed"])


# ------------------------------------------------------------------------------------------------------- figures
COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
SEQ = ["#fdd49e", "#fdbb84", "#fc8d59", "#ef6548", "#d7301f", "#7f0000"]


def figures(rec, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    out_dir, R = Path(out_dir), rec["R"]
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.grid": True, "grid.color": "0.9",
                         "axes.axisbelow": True, "legend.frameon": False})

    def fall(r):
        t = trail(r)
        return np.array([s for s, _ in t]), np.array([(t[0][1] - e) / scale_of(r) for _, e in t])

    # ---- the continuation
    fig, axs = plt.subplots(2, 3, figsize=(19, 11))
    for row, v in enumerate(("dir", "time")):
        ax = axs[row][0]
        for i, r in enumerate(RES4):
            ax.plot(*fall(R[f"C_R1_{r}_{v}+"]), color=COL[i], lw=2, label=r)
        ax.set_title(f"{KICK[v]} +, the four resolutions")
        ax = axs[row][1]
        ser = [(f"C_R1_A24_{v}+", COL[0], "-", "wall 8, seed 7576"), (f"C_R1_A24_{v}+_n7577", COL[1], "--",
                                                                     "wall 8, seed 7577"),
               (f"W12_{v}+", COL[2], "-", "wall 12, seed 7576"), (f"C_R1_A24_{v}+_n0", COL[3], ":", "wall 8, n = 0")]
        if v == "dir":
            ser.insert(2, ("C_R1_A24_dir-", COL[4], "-.", "wall 8, the \u2212 sign"))
        for rid, c, ls, lab in ser:
            ax.plot(*fall(R[rid]), color=c, ls=ls, lw=1.8, label=lab)
        ax.set_title(f"{KICK[v]}, A24: seeds, sign, n = 0 and the wall at 12")
        for a in axs[row][:2]:
            a.set_ylabel(r"$\Phi(s) / E_{\mathrm{line}}$, the fall from the kick")
            a.set_ylim(0, 0.65)
        ax = axs[row][2]
        for i, r in enumerate(RES4):
            t = trail(R[f"C_R1_{r}_{v}+"])
            e = np.array([x for _, x in t]) / scale_of(R[f"C_R1_{r}_{v}+"])
            s = np.arange(25, 1001, 25)
            ax.loglog(s - 12.5, (e[s - 25] - e[s]) / 25, "-", color=COL[i], lw=1.8, marker="o", ms=3.5, label=r)
        ax.set_title(f"{KICK[v]} +: the fall per step, blocks of 25 steps")
        ax.set_ylabel(r"mean fall per step $/ E_{\mathrm{line}}$")
        for a in axs[row]:
            a.axvline(300, color="0.4", lw=1, ls=":")
            a.set_xlabel("trust-region step from the kick (dotted: 300, M5.75's stop)")
            a.legend(loc="lower right" if a is not axs[row][2] else "lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "m5_77_continuation.png", dpi=100)
    plt.close(fig)

    # ---- the radial profiles
    fig, axs = plt.subplots(4, 4, figsize=(21, 19))
    for row, (v, what) in enumerate((("dir", "p"), ("dir", "mean3"), ("time", "p"), ("time", "mean4"))):
        for col, res in enumerate(RES4):
            ax = axs[row][col]
            for s, c in zip(P1_STEPS, SEQ):
                pr = profile(rec, f"C_R1_{res}_{v}+", s)
                r = pr["r"]
                if what == "p":
                    dl = np.gradient(np.log(r[1:]))
                    ax.semilogx(r[1:], pr["p"][1:] / dl, color=c, lw=1.7, label=f"step {s}")
                else:
                    ax.semilogx(r[1:], pr[what][1:], color=c, lw=1.7, label=f"step {s}")
            ax.axvline(7.2, color="0.4", lw=1, ls=":")
            ax.set_xlim(1e-3, 8)
            ax.set_xlabel(r"$\rho$ (dotted: $0.9 R_w$)")
            ax.set_ylabel(r"$p_k$ per unit of $\ln \rho$ (G2)" if what == "p" else
                          (r"angle mean of $\lambda_{(3)} - \lambda_{(3)}^{\mathrm{line}}$" if what == "mean3" else
                           r"angle mean of $\lambda_{(4)} - \lambda_{(4)}^{\mathrm{line}}$"))
            ax.set_title(f"{KICK[v]} +, {res}")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    h_, l_ = axs[0][0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=6, title="O13 at the stated steps from the kick; step 1000 is the stop, "
               "no endpoint")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out_dir / "m5_77_profiles.png", dpi=80)
    plt.close(fig)

    # ---- the content by number
    fig, axs = plt.subplots(2, 4, figsize=(21, 10.5), sharey=True)
    for row, v in enumerate(("dir", "time")):
        for col, res in enumerate(RES4):
            ax, N = axs[row][col], NPHI[res]
            st = stated(R[f"C_R1_{res}_{v}+"])
            for s, c in zip(P1_STEPS, SEQ):
                o = st[s]["o8"]
                wp = o["w_p"][:N // 2]
                x = np.concatenate([np.arange(len(wp)), np.arange(len(o["w_a"])) + 0.5])
                y = np.concatenate([wp, o["w_a"]])
                k = np.argsort(x)
                ax.semilogy(x[k], np.maximum(y[k], 1e-18), "-o", ms=3, lw=1.2, color=c, label=f"step {s}")
            for t in (N / 2 - 1, N / 2 - 2, (N - 1) / 2, (N - 3) / 2):
                ax.axvline(t, color="0.7", lw=0.9, ls=":")
            ax.set_ylim(1e-18, 5)
            ax.set_title(f"{KICK[v]} +, {res}")
            ax.set_xlabel("co-rotating number (integer: periodic; half-integer: antiperiodic)")
            if col == 0:
                ax.set_ylabel(r"$w_m$, the weight of the change at number $m$")
    h_, l_ = axs[0][0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=6, title="part 1; step 1000 is the stop, no endpoint; dotted: the two top "
               "numbers of each kind")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "m5_77_ladder.png", dpi=85)
    plt.close(fig)

    # ---- part 2
    fig, axs = plt.subplots(2, 3, figsize=(20, 11.5))
    names = [("K = 0 (M5.75)", None)] + [(f"c/c* = {FRAC[k]}", k) for k in KTAGS]
    for row, v in enumerate(("dir", "time")):
        ax = axs[row][0]
        for i, (lab, k) in enumerate(names):
            for r, ls in zip(RES4, ("-", "--", "-.", ":")):
                rr = R[f"C_R1_{r}_{v}+"] if k is None else R[f"P2_{r}_{k}_{v}+"]
                s, y = fall(rr)
                m = s <= 300
                ax.plot(s[m], y[m], ls, color=COL[i], lw=1.7, label=(lab if r == "A24" else None))
        ax.set_title(f"{KICK[v]} +: the falls with the term")
        ax.set_xlabel("trust-region step from the kick")
        ax.set_ylabel(r"$\Phi(s) / E_{\mathrm{line},K}$")
        ax.set_ylim(0, 0.68)
        ax.legend(loc="upper left", ncol=2, title="A24 solid, A36 dashed, A48 dash-dot, B24 dotted", fontsize=10,
                  title_fontsize=10)
        ax = axs[row][1]
        x = [0, 0.1, 0.3, 1.0]
        for i, r in enumerate(RES4):
            y = [(start_energy(R[f"C_R1_{r}_{v}+"]) - at_step(R[f"C_R1_{r}_{v}+"], 300)) / scale_of(R[f"C_R1_{r}_{v}+"])]
            y += [R[f"P2_{r}_{k}_{v}+"]["Phi"] / scale_of(R[f"P2_{r}_{k}_{v}+"]) for k in KTAGS]
            ax.plot(x, y, "-", marker="osD^"[i], ms=8 - i, color=COL[i], lw=1.4, label=r)
        ax.axhline(0.1, color="0.4", lw=1, ls=":")
        ax.set_ylim(0, 0.6)
        ax.set_title(f"{KICK[v]} +: the fall at the stop, by coefficient")
        ax.set_xlabel(r"$c / c_*$ (0: M5.75 at its step 300)")
        ax.set_ylabel(r"$\Phi / E_{\mathrm{line},K}$ at the stop (dotted: 0.1)")
        ax.legend()
    ax = axs[0][2]
    for i, k in enumerate(KTAGS):
        z = np.load(rec["K"] / "items" / f"S2_A_{k}" / "line.npz", allow_pickle=False)
        r, u = np.asarray(z["r"], float), np.asarray(z["X10"], float)[:, 1]
        c = R[f"P2C_A24_{k}"]
        Kv, kk = c["K"], c["checks"]["k"]
        m = (r >= 0.05) & (r < r[-1])
        ax.loglog(r[m], np.abs(1 - u[m] / u[-1]), color=COL[i + 1], lw=2, label=f"c/c* = {FRAC[k]}, the solved line")
        q = (r >= 1) & (r < r[-1])
        ax.loglog(r[q], Kv / 2 / r[q] ** 2 + Kv * (4 * kk - Kv) / 4 / r[q] ** 4, "--", color="0.15", lw=1.2,
                  label="the far field's two terms (\u00a7 10)" if k == "K3" else None)
    ax.axvspan(2, 6, color="0.92", zorder=0)
    ax.set_ylim(1e-7, 2)
    ax.set_title("the half-gap of the solved lines, grid A")
    ax.set_xlabel(r"$\rho$ (shaded: the window of the slope fit)")
    ax.set_ylabel(r"$1 - 2 u(\rho) / \delta$")
    ax.legend(loc="lower left")
    ax = axs[1][2]
    x = [0.1, 0.3, 1.0]
    c = {gr: [R[f"P2C_{r_}_{k}"]["checks"] for k in KTAGS] for gr, r_ in (("A", "A24"), ("B", "B24"))}
    ax.loglog(x, [1 - y["S_fit_over_S"] for y in c["A"]], "o", ms=9, color=COL[0], label=r"$1 - S_{\mathrm{fit}} / S$, grid A")
    ax.loglog(x, [1 - y["S_fit_over_S"] for y in c["B"]], "x", ms=8, mew=2, color=COL[1], label="the same, grid B")
    ax.loglog(x, [1 - y["S_tail"] / y["S"] for y in c["A"]], "--", color="0.15", lw=1.2,
              label=r"$1 - S_{\mathrm{tail}} / S$, the predicted tail")
    ax.loglog(x, [y["S_fit_over_S_tail"] - 1 for y in c["A"]], "s", ms=6, color=COL[2],
              label=r"$S_{\mathrm{fit}} / S_{\mathrm{tail}} - 1$, grid A")
    ax.axhline(2e-5, color="0.4", lw=1, ls=":")
    ax.set_title("the slope of the enclosed energy, all terms (G9)")
    ax.set_xlabel(r"$c / c_*$")
    ax.set_ylabel(r"relative difference (dotted: the bar on $S_{\mathrm{fit}} / S_{\mathrm{tail}} - 1$)")
    ax.set_ylim(5e-7, 2e-3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "m5_77_plain.png", dpi=95)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------- tables
def tab(head, rows):
    T = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for r in rows:
        T.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(T)


def show(d, n=3):
    if isinstance(d, dict):
        return "; ".join(f"{k}: {v if isinstance(v, str) else fm(v, n)}" for k, v in d.items())
    return str(d)


EQMAP = [
    ("(G1), a continued run, its start checks", "continue", ("run_continuation", "continue_from", "start_checks")),
    ("the stop read back (C-17)", "continue", ("load_stop",)),
    ("(G2), O13, O14, the radius that holds half", "continue", ("ring_shares", "omega_out", "o13", "r_half")),
    ("(G4), O17, the wall arm", "continue", ("rise_g4", "wall_grid", "wall_line_job", "run_wall")),
    ("(G4) from the trails", "run", ("wall_rise_of",)),
    ("(G5), k and w4", "plain", ("sigma_of", "stiffness_k", "w4")),
    ("(G5) of a state", "continue", ("sigma_state",)),
    ("(G6): 𝒬, its gradient, its band, its block", "plain", ("q_samples", "q_change", "q_change_grad", "add_band",
                                                            "node_blocks")),
    ("(G6) in the route: ΔK", "continue", ("TermProblem", "run_term_kick")),
    ("(G7)", "plain", ("coefficients",)),
    ("the sector solve with the term", "plain", ("SectorPlain", "solve_line")),
    ("the carry of a line, its vectors", "continue", ("carry_line", "block_vectors")),
    ("(G8)", "plain", ("core_radius", "grid_condition")),
    ("(G9), (G10)", "plain", ("element_energies", "slope_fit", "s_closed", "s_tail", "core_energy")),
    ("(G11): the density's Hessian, α, γ, β, the residual", "reads", ("density_hessian", "coefficient_mats", "separable")),
    ("(G11): the stored gaps, the place, the word", "reads", ("stored_gaps", "grid_extrapolate", "split_fit",
                                                            "residual_place", "words_separable")),
    ("(G12), its word", "reads", ("mb_coefficient", "minor_block_read", "words_minor")),
    ("(G13), (G14), the words", "reads", ("kinetic_T", "k_apply", "kinetic_read", "words_kinetic")),
    ("(G3), the words of §§ 7 and 10", "run", ("rule_g3", "energy_word", "end_word", "choices_word", "words_p1",
                                              "words_p2", "words_p3")),
    ("against the author's dated statements", "run", ("against_p1", "against_p2")),
    ("the controls", "run", tuple(f"control_C{i}" for i in range(15, 29)) + ("control_C29_first", "control_C30",
                                                                             "repro_C8")),
    ("the serial process, the pool, the cut order", "run", ("serial77", "run_pool77", "cut_order77", "final77")),
    ("the first functional (F1), (F2), (F4), (F5)", "75_energy", ("Sampled", "F1", "assemble_f2")),
    ("the route R1 and its end test", "75_descent", ("trust_region", "_newton_phase", "_end_test")),
    ("this page's tables, the summary, the figures, the checks", "report", ("tables", "summary", "figures", "consistency",
                                                                          "clauses", "power_print")),
]


def eqmap():
    rows, cache = [], {}
    for lab, mod, fns in EQMAP:
        nm = f"m5_{mod}.py" if mod.startswith("75") else f"m5_77_{mod}.py"
        if nm not in cache:
            cache[nm] = (HERE / nm).read_text().splitlines()
        refs = []
        for f in fns:
            n = [i + 1 for i, t in enumerate(cache[nm]) if re.match(rf"(def|class) {f}\b", t)]
            refs.append(f"[`{f}`](../scripts/{nm}#L{n[0]})")
        rows.append((lab, f"[`{nm}`](../scripts/{nm})", ", ".join(refs)))
    return tab(("Equation Or Rule", "Script", "Function (Line Anchor)"), rows)


def control_read(c, d, S):
    """what a control and its failing input read, from its record"""
    f = d.get("failing")
    if c == "C-15":
        x, y = d["comparisons"]
        return (f"14 against 7 + 7 and 15 against 12 + 3: iterates equal, Φ equal ({fm(x['Phi_straight'], 5)}, "
                f"{fm(y['Phi_straight'], 5)}); the second split follows a rejected step",
                f"the radius: the iterates part in both; the start energy dropped: Φ {fm(x['Phi_start_dropped'], 5)} and "
                f"{fm(y['Phi_start_dropped'], 5)}")
    if c == "C-16":
        return (f"{d['steps']} steps equal to the bit, the same library build", "the trail parts")
    if c == "C-17":
        return (f"{len(d['rows'])} stops: every hash as due, the change within {fm(max(x['rel'] for x in d['rows']))}, O8 "
                f"within {fm(max(x['o8_diff'] for x in d['rows']))}", "the changed copy refused")
    if c == "C-18":
        return f"largest error {fm(max(d['errors'].values()), 2)}", f"error {fm(d['failing_error'], 2)}"
    if c == "C-19":
        return "; ".join(f"{k.replace('_', ' ')}: {'a rise' if v else 'none'}" for k, v in d["read"].items()), \
            "without the seed term the second reads a rise"
    if c == "C-20":
        n = sum(1 for x in d["planted"].values() if x["ok"])
        return (f"{n} of {len(d['planted'])} planted sets as due; the stored stops NOT DECIDED for both kicks",
                "; ".join(f"{KICK[k]}: {v['without_clause']}" for k, v in d["stops"].items()))
    if c == "C-21":
        t = d["toy"]
        return (f"σ {fm(d['lines']['A']['sigma'], 2)} on A, {fm(d['lines']['B']['sigma'], 2)} on B; the stops "
                f"{rng(d['stops'].values())}; the toy's wall term {fm(t['wall_term_reader'])} against its reference, "
                f"{fm(t['rel'], 2)} apart (the plan prints 1.49e-6: D-1)",
                f"σ {fm(d['failing_sigma'])}; k without A2: {fm(t['failing_rel'])} apart")
    if c == "C-22":
        return (f"(a) {fm(d['a']['rel'], 2)}; (b) {fm(d['b'], 2)}; (c) {fm(d['c'], 2)}; (d) {fm(d['d'], 2)}",
                f"(a) reads {fm(d['failing_Q'], 2)}")
    if c == "C-23":
        o = S["C-23"]["first_try_record"]
        return (f"(a) the end test at once, the profile {fm(d['a']['profile'])} apart; (b) σ {fm(d['b']['sigma'])}, S_fit / "
                f"S_tail − 1 = {fm(d['b']['slope'])}; the first try read the same numbers",
                f"σ {fm(f['sigma'])}, misses (G5); S_fit / S_tail − 1 = {fm(f['slope'])}, does not miss (G9). First try: "
                f"σ {fm(o['failing']['sigma'])} and {fm(o['failing']['slope'])}, not met under § 14's first wording")
    if c == "C-24":
        return (f"against the bisection {fm(d['rel_bisect'], 2)}, against the closed form {fm(d['rel_closed'], 2)}; 2 nodes "
                f"fail, 3 pass", f"the axis node counted: {d['failing_nodes']} nodes, passes")
    if c == "C-25":
        return (f"the fit {fm(d['rel_fit'], 2)}; S_tail {fm(d['rel_tail'], 2)}; B {fm(d['rel_B'], 2)}",
                f"off by {fm(d['failing_rel'])}")
    if c == "C-26":
        return (f"(a) α, γ {fm(d['a']['largest_alpha_gamma'])}; (b) at most {fm(max(x['rel'] for x in d['b'].values()), 2)}",
                f"at least {fm(min(x['failing_rel'] for x in d['b'].values()), 2)}")
    if c == "C-27":
        return f"(a) {fm(d['a'])}; (b) 𝒬_mb {fm(d['b']['Q_mb'])}, 𝒬 {fm(d['b']['Q'], 4)}", f"{fm(d['failing_Q'], 4)}"
    if c == "C-28":
        return "; ".join(f"({k}) {fm(d[k], 2)}" for k in "abcd"), "every entry nonnegative"
    if c == "C-29":
        L = S["C-29"]["listings"]
        return f"{L[0]['files']} files; {len(L)} later listings identical, 0 differences", "the listings differ"
    if c == "C-30":
        return f"{d['iterates']} iterates equal to the bit under the flip, the energies equal", "the iterates part"
    return "met as in M5.75; its record in the summary", "fails"


def comp(f):
    return f"{f['completion_steps']['all']} ({f['completion_steps']['with_a_positive_quotient']})"


def sgn(rid):
    b = base_of(rid)
    lab = KICK[vec_of(b)] + (" −" if ("dir-" in b or "time-" in b) else " +")
    return lab


def seed_of(rid):
    return "none (n = 0)" if rid.endswith("_n0") else "7577" if rid.endswith("n7577") else "7576"


def tables(rec, S):
    R, w, T = rec["R"], rec["words"], {}
    T["eqmap"] = eqmap()
    # ---------------------------------------------------------------- the words
    rows = []

    def missed(why):
        out = []
        for k, v in why.items():
            if v:
                out.append(k.replace("_", " ").replace("deformed line", "DEFORMED LINE").replace(
                    "moves to the grids limit", "MOVES TO THE GRID'S LIMIT").replace(
                    "moves to the wall", "MOVES TO THE WALL") + ": " + "; ".join(v))
        return "missed for " + ". Missed for ".join(out) + ". Every clause of the outcome given met"
    for v in ("dir", "time"):
        x = w["part1"]["kicks"][v]
        rows += [(f"part 1, {KICK[v]}: the outcome (G3)", x["outcome"], missed(x["outcome_why"])),
                 (f"part 1, {KICK[v]}: the energy", x["energy"]["word"], x["energy"]["note"]),
                 (f"part 1, {KICK[v]}: the end", x["end"]["word"], x["end"]["note"])]
    rows.append(("part 1: the two spectator choices", w["part1"]["choices"]["word"], "no endpoint"))
    for v in ("dir", "time"):
        x = w["wall"][v]
        rows.append((f"the wall arm, {KICK[v]}: the rise (G4)", "no rise" if not x["rise"] else "a rise",
                     f"at step {x['s_star']}: Φ on the wall 12 less Φ on the wall 8 = {fm(x['diff'])}, the bar "
                     f"{fm(x['bar'])}"))
    for k in KTAGS:
        for v in ("dir", "time"):
            x = w["part2"][k][v]
            rows += [(f"part 2, c/c* = {FRAC[k]}, {KICK[v]}: the outcome", x["outcome"], missed(x["outcome_why"])),
                     (f"the same: the energy", x["energy"]["word"], x["energy"]["note"]),
                     (f"the same: the end", x["end"]["word"], x["end"]["note"])]
        rows.append((f"part 2, c/c* = {FRAC[k]}: the two spectator choices", w["part2"][k]["choices"]["word"],
                     "no endpoint"))
    p3 = w["part3"]
    rows += [("part 3, the separable form", p3["separable"]["word"], f"at the limit the author named, {p3['separable']['limit']}: "
              "the residual does not vanish and the gap passes its own step"),
             ("part 3, the term on the minor block", p3["minor"]["word"], "KEEPS missed, REMOVES missed"),
             ("part 3, the kinetic sign, pair-to-director vector", p3["kinetic"]["dir"]["word"], p3["kinetic"]["dir"]["note"]),
             ("part 3, the kinetic sign, pair-to-time vector", p3["kinetic"]["time"]["word"], p3["kinetic"]["time"]["note"])]
    T["words"] = tab(("Item", "Word (As words.json Gives It)", "The Rule's Inputs And Clauses"), rows)

    def falls_row(lab, x, rr):
        E = {r: scale_of(rr[r]) for r in RES4}
        return (lab, *(fm(x["falls"][r] / E[r], 4) for r in RES4), fm(x["e_Phi"] / E["A24"]))
    rows = []
    for v in ("dir", "time"):
        rows.append(falls_row(f"part 1, {KICK[v]}, step 1000", w["part1"]["kicks"][v],
                              {r: R[f"C_R1_{r}_{v}+"] for r in RES4}))
    for k in KTAGS:
        for v in ("dir", "time"):
            rows.append(falls_row(f"part 2, c/c* = {FRAC[k]}, {KICK[v]}", w["part2"][k][v],
                                  {r: R[f"P2_{r}_{k}_{v}+"] for r in RES4}))
    T["falls"] = tab(("Kick", "Fall A24", "A36", "A48", "B24", "Spread e_Phi / A24's Line Energy"), rows)

    def clause_table(kt):
        rows = []
        for v in ("dir", "time"):
            for c in clauses(rec, v, kt):
                m = "not read: no endpoint" if c["met"] is None else ("met" if c["met"] else "missed")
                rows.append((KICK[v], c["outcome"], c["clause"], show(c["inputs"], 6 if c["clause"].startswith(("w at", "mean"))
                                                                  else 3), m))
        return tab(("Kick", "Outcome", "Clause", "As The Result Files Hold It", "Met"), rows)
    T["clauses_p1"] = clause_table(None)
    for k in KTAGS:
        T[f"clauses_{k}"] = clause_table(k)
    # ---------------------------------------------------------------- part 1
    rows = []
    for i in P1_RUNS:
        if not R[i].get("start"):
            continue
        a, c = R[i]["start"], R[i]["c17"]
        rows.append((f"`{i}`", R[i]["res"], sgn(i), seed_of(i), "`" + c["sha_end"][:12] + "...`, as due", yn(a["X0_rebuilt_equal"]),
                     yn(a["x_equals_end"]), f"{fm(a['dE_start'], 7)}, {yn(a['dE_start'] == a['dE_start_stored'])}",
                     f"{fm(a['E_first_grad_call'], 10)}, {yn(a['E_first_grad_call'] == a['E_held_by_M575'])}", fm(a["r"])))
    T["p1_starts"] = tab(("Run", "Res.", "Kick", "Seed Of n", "The Stop's sha256", "The Kick Rebuilt, Equal To The Bit",
                          "The Saved State Equal To The Stop", "The Start Value Recomputed, Equal To The Stored",
                          "The First Energy, Equal To M5.75's Held Energy", "The Radius Taken Up"), rows)
    rows = []
    L5 = {"A24": 88, "A36": 136, "A48": 184, "B24": 88, "A24w12": R["W12_line"]["carry"]["checks"]["L5"]["count"]}
    for i in P1_RUNS:
        r, f = R[i], S["runs"][i]
        E = scale_of(r)
        rows.append((f"`{i}`", f["res"], sgn(i), seed_of(i), f["word"], f"{f['steps']}/700", f["accepted"],
                     comp(f), f"{f['factorizations']}, {f['solve_pairs']}",
                     *(fm((start_energy(r) - at_step(r, s)) / E, 4) for s in P1_STEPS), fm(f["Phi_c_rel"]),
                     ", ".join(str(f["counts"][s]) for s in SHIFTS) + f" ({L5[f['res']]})"))
    T["p1_runs"] = tab(("Run", "Res.", "Kick", "Seed Of n", "Reason", "Steps Against The Cap", "Accepted",
                        "Steps Completed Along A Vector (Of Them, Its Quotient Positive)", "Factorizations, Solve Pairs", "Fall / E_line At 300", "350", "400", "500",
                        "700", "1000 (The Stop)", "Φc / E_line", "Counts At -1e-6, -1e-5, -1e-4, Each Flagged (The Line's At -1e-5)"), rows)
    rows = []
    for i in P1_RUNS:
        r, f, p = R[i], S["runs"][i], S["prints_beside_falls_further"][i]
        q75 = None if i in WALL else rec["s75"]["runs"][base_of(i)]
        c300 = "not stored" if q75 is None else str(q75["counts"]["-1e-05"]) + ("*" if q75["counts_singular"]["-1e-05"]
                                                                               else "")
        s300 = stated(r)[300]["sigma"]["sigma"]
        rows.append((f"`{i}`", fm(f["change_per_step"]["last 50"]), fm(f["change_per_step"]["last 10"]),
                     fm(f["change_per_step"]["last 100"]), fm(-p["predicted"]), fm(p["ratio"]), fm(p["exponent"]),
                     f"{c300}, {f['counts']['-1e-05']}", f"{fm(s300)}, {fm(f['sigma']['sigma'])}", f["steps_that_rose"],
                     fm(f["f4"]["largest"], 2), fm(f["f5"]["largest"], 2), ", ".join(f["flags"]) or "none"))
    T["p1_rates"] = tab(("Run", "Mean Change Per Step / E_line, Last 50", "Last 10", "Last 100", "The Power Law's Mean Over "
                         "The Last 100", "Ratio", "The Law's Exponent", "Count Below -1e-5 At 300 (* Flagged), At 1000 (Flagged)",
                         "σ At 300, At 1000", "Steps That Rose", "Largest (F4) Ratio", "Largest (F5) Ratio", "Flags"), rows)
    rows = []
    for i in CONT + WALL:
        for s in P1_STEPS:
            pr = profile(rec, i, s)
            b = bands(pr)
            m3, m4 = largest(pr, "mean3"), largest(pr, "mean4")
            st = stated(R[i])[s]
            rows.append((KICK[vec_of(i)], S["runs"][i]["res"], s, *(fm(b[n], 3) for n, _, _ in BANDS[1:-1]),
                         fm(st["omega_out"], 2), fm(st["r_half"]), f"{fm(m3[0])} at {fm(m3[1])}",
                         f"{fm(m4[0])} at {fm(m4[1])}"))
    T["profiles"] = tab(("Kick", "Res.", "Step", *("Share, rho " + n for n, _, _ in BANDS[1:-1]), "omega_out (rho >= 0.9 R_w)",
                         "Radius That Holds Half", "Largest Mean Of λ(3) − Line, At rho", "Largest Mean Of λ(4) − Line, At rho"),
                        rows)
    rows = []
    for i in CONT + WALL:
        for s in P1_STEPS:
            o = stated(R[i])[s]["o8"]
            rows.append((KICK[vec_of(i)], S["runs"][i]["res"], s, fm(w_of(o, 1.5), 4), fm(w_of(o, 0), 4),
                         fm(w_of(o, 1.5) + w_of(o, 0), 6), fm(w_of(o, 3)), fm(w_of(o, 4.5)), fm(o["m_bar"], 5),
                         fm(o["f_top"]), fm(stated(R[i])[s]["sigma"]["sigma"], 4)))
    T["content"] = tab(("Kick", "Res.", "Step", "w At 3/2", "w At 0", "Their Sum", "w At 3", "w At 9/2", "Mean Number",
                        "f_top", "σ (G5)"), rows)
    rows = []
    for i in CONT + WALL:
        o = R[i]["readouts"]["o10"]["3N"]
        E = scale_of(R[i])
        dif = max(abs(R[i]["readouts"]["o10"][a][t] - o[t]) for a in ("6N", "12N", "3N_gauss12") for t in o) / E
        rows.append((KICK[vec_of(i)], S["runs"][i]["res"], *(fm(o[t] / E, 5) for t in ("quartic", "A2", "pin", "all")),
                     fm(dif, 2)))
    T["terms_p1"] = tab(("Kick", "Res.", "The Commutator", "A2", "The Pin", "All Three", "Largest Difference On 6N, 12N Angles Or "
                         "12 Gauss Points"), rows)

    def m574(ids):
        rows = []
        for i in ids:
            m = R[i]["readouts"]["m574_readouts"]
            rows.append((f"`{i}`", fm(m["S_d"]), fm(m["S_t"]), fm(m["P_3"]), fm(m["P_4"]), m["carrier"], fm(m["gap_change"]),
                         f"{m['sector']} ({fm(m['A_other'])})", fm(m["A_ps"]), fm(m["tilt_max"]), fm(m["zero_radius"]),
                         fm(m["wall_fraction"], 2), fm(m["cut_fraction"], 2)))
        return tab(("Run", "O2 S_d", "S_t", "P_3", "P_4", "Carrier", "Gap Change", "O3 Sector (A_other)", "O4 A_ps",
                    "O5 Largest Tilt", "Zero Radius", "O6 Share Beyond rho = 4", "Inner-Cut Share"), rows)
    T["m574_p1"] = m574(CONT + WALL)
    rows = []
    for v in ("dir", "time"):
        x = w["wall"][v]
        E = R[f"C_R1_A24_{v}+"]["E_line"]
        for s, y in sorted(x["by_step"].items(), key=lambda t: int(t[0])):
            d = y["Phi_12"] - y["Phi_8"]
            bar = max(2 * y["spread"], 1e-2 * y["Phi_8"])
            rows.append((KICK[v], s, fm(y["Phi_12"] / E, 5), fm(y["Phi_8"] / E, 5), fm(y["Phi_8_seed2"] / E, 5),
                         fm(d / E), fm(2 * y["spread"] / E), fm(1e-2 * y["Phi_8"] / E), "yes" if d > bar else "no"))
    T["wall"] = tab(("Kick", "Step", "Φ / E_line, Wall 12", "Wall 8", "Wall 8, Seed 7577", "Wall 12 − Wall 8",
                     "Twice The Seeds' Spread", "1e-2 Of The Fall", "Above Both"), rows)
    W = R["W12_line"]
    c12, c8 = W["carry"], rec["carry75"]["A24"]
    rows = [("nodes; ratio of the added ones", f"{W['nodes']}; {fm(W['ratio'], 8)}", "751 inside the wall 8, equal to the bit: "
             + yn(W["inside_equal"])),
            ("the solve's end test, half decrement over the energy (bar 1e-26)",
             fm(W["solve"]["rec"]["end_test"]["half_decrement_over_E"]), W["solve"]["word"]),
            ("the line's energy", fm(W["solve"]["E"], 10), fm(rec["carry75"]["A24"]["E_line"], 10)),
            ("L1, L6 (bar 1e-13); L2 (bar 1e-24)", f"{fm(c12['checks']['L1']['rel'], 2)}, {fm(c12['checks']['L6']['rel'], 2)}; "
             f"{fm(c12['checks']['L2']['over_E'], 2)}", "met"),
            ("the count below −1e-5", c12["checks"]["L5"]["count"], 88)]
    for k in ("dir", "time"):
        x, y = c12["vectors"][k], c8["vectors"][k]
        rows.append((f"the value at 3/2, {KICK[k]}; L4 (bar 1e-8); the pre-test", f"{fm(x['mu'], 10)}; "
                     f"{fm(x['L4']['rel'], 2)}; {x['pretest']['word']}", fm(mu75(y), 10)))
    T["wall_line"] = tab(("Reading Of The Line On The Wall 12", "Value", "Beside It: Grid A On The Wall 8, Or The Bar's Word"),
                         rows)
    # § 13's expectations
    q = [S["runs"][i] for i in CONT]
    pr = [S["prints_beside_falls_further"][i] for i in CONT]
    first = []
    for i in CONT:
        r = R[i]
        bar = 1e-2 * r["Phi_300"] + 1e-11 * scale_of(r)
        first.append(next(s - 300 for s, e in trail(r) if s > 300 and at_step(r, 300) - e > bar))
    late = [-rate(R[i], 100) for i in CONT]
    rows = [
        ("the word FALLS FURTHER, NO ENDPOINT (§ 13)", "the word of both kicks", "matched"),
        ("the continuation spends its cap (§ 13)", "all 14 continued runs and both runs of the wall arm: CAP SPENT", "matched"),
        ("a further fall of 0.065 to 0.093 of the line's energy (§§ 3, 13)", rng([x["Phi_c_rel"] for x in q]), "matched"),
        ("a fall per step at the cap of 4e-5 to 7e-5 (§ 3)", rng(late) + " over the last 100 steps",
         "matched" if 4e-5 <= min(late) and max(late) <= 7e-5 else "partly: the range read is not inside the range stated"),
        ("the clause on Φc met after about 20 steps (§ 13)", f"after {min(first)} to {max(first)} steps",
         "matched"),
        ("the change spreads outward (§ 13)", "the radius that holds half: " + rng([stated(R[i])[300]["r_half"] for i in CONT]) +
         " at step 300, " + rng([x["r_half"] for x in q]) + " at the stop", "matched"),
        ("toward the wall, \"the direction MOVES TO THE WALL reads\" (§ 13)", "omega_out " + rng([R[i]["omega_out_300"] for i in
         CONT], 2) + " at step 300, " + rng([x["omega_out"] for x in q], 2) + " at the stop",
         "not matched: the outer share did not grow"),
        ("an endpoint would have to clear 916 to 2849 values below the band (§ 13)", "at the stops " +
         rng([x["counts"]["-1e-05"] for x in q]) + " on the record runs, every one flagged", "no endpoint; the count fell on some runs and rose on "
         "others")]
    T["expected_p1"] = tab(("Stated Before The Run", "Read", "Against It"), rows)
    fc = dict(phi_c=rng([x["Phi_c_rel"] for x in q]), ratio=rng([p["ratio"] for p in pr]))
    # ---------------------------------------------------------------- part 2
    rows = []
    co = rec["coef"]["A"]
    for gr in "AB":
        for k in KTAGS:
            s, c = R[f"S2_{gr}_{k}"], R[f"P2C_{'A24' if gr == 'A' else 'B24'}_{k}"]["checks"]
            et = s["solve"]["rec"]["end_test"]
            rows.append((gr, FRAC[k], fm(s["K"], 7), s["word"], fm(et["half_decrement_over_E"], 2), fm(s["E"], 8),
                         fm(s["solve"]["E_term"], 6), fm(c["E_pin"], 6), fm(c["E_4"], 6),
                         fm(s["E"] - s["solve"]["E_term"] - c["E_pin"] - c["E_4"], 6)))
    T["p2_solves"] = tab(("Grid", "c/c*", "K", "Word", "Half Decrement / E (Bar 1e-24)", "E_line,K", "The Term K𝒬", "The Pin",
                          "The Commutator", "A2 (The Rest)"), rows)
    rows = []
    for gr in "AB":
        for k in KTAGS:
            c = R[f"P2C_{'A24' if gr == 'A' else 'B24'}_{k}"]["checks"]
            rows.append((gr, FRAC[k], fm(c["sigma"]), fm(c["sigma_W"]), fm(c["core"]["rc"], 7), c["core"]["nodes_inside"],
                         fm(c["S_fit"], 7), fm(c["S_fit_over_S_tail"] - 1), fm(c["S_fit_over_S"] - 1), fm(c["B"], 7)))
    T["p2_checks"] = tab(("Grid", "c/c*", "σ (G5), Bar 1.5e-4", "σ_W (Print)", "r_c (G8)", "Nodes Inside r_c (At Least 3)",
                          "S_fit", "S_fit / S_tail − 1 (G9), Bar 2e-5", "S_fit / S − 1 (Print)", "B (G10)"), rows)
    rc0 = 0.0937
    fac = dict(K1=1.0053, K2=1.0160, K3=1.0541)
    e1 = dict(K1=6.4786e-5, K2=7.0346e-5, K3=8.9805e-5)
    dp = dict(K1=3.389e-7, K2=1.017e-6, K3=3.389e-6)
    rows = []
    for k in KTAGS:
        c = R[f"P2C_A24_{k}"]["checks"]
        rows.append((FRAC[k], fm(dp[k], 4), fm(c["E_pin"] - c["E_4"], 4), fm(e1[k], 5), fm(c["E_line_K_elements"], 5),
                     fm(fac[k], 5), fm(c["core"]["rc"] / rc0, 4)))
    T["p2_predicted"] = tab(("c/c*", "E_pin − E_4 Predicted (§ 8)", "Read", "E_line,K To First Order (§ 8)", "Read",
                             "The Core Wider By (§ 8)", "Read, r_c / 0.0937"), rows)
    rows = []
    for r in RES4:
        for k in KTAGS:
            c = R[f"P2C_{r}_{k}"]
            v = c["carry"]["vectors"]
            rows.append((r, FRAC[k], c["carry"]["checks"]["L5"]["count"], L5[r], c["carry"]["block"]["count_below"],
                         f"{fm(v['dir']['mu'], 7)}, {fm(v['time']['mu'], 7)}", "no, no" if not any(c["holds_at_3_2"].values())
                         else str(c["holds_at_3_2"]), f"{fm(c['carry']['checks']['L1']['rel'], 2)}, "
                         f"{fm(c['carry']['checks']['L6']['rel'], 2)}", fm(c["carry"]["checks"]["L2"]["over_E"], 2),
                         f"{fm(v['dir']['L4']['rel'], 2)}, {fm(v['time']['L4']['rel'], 2)}",
                         f"{v['dir']['pretest']['word']}, {v['time']['pretest']['word']}"))
    T["p2_carries"] = tab(("Res.", "c/c*", "Count Below -1e-5, All Numbers", "Without The Term", "Count In The Block At 3/2",
                           "Values At 3/2 (Dir, Time)", "The Line Holds At 3/2 (Dir, Time)", "L1, L6 (Bar 1e-13)",
                           "L2 (Bar 1e-24)", "L4 (Bar 1e-8)", "Pre-Test"), rows)
    rows = []
    for i in P2_RUNS:
        r, f = R[i], S["runs"][i]
        rows.append((f"`{i}`", FRAC[r["Ktag"]], f["word"], f"{f['steps']}/300", f["accepted"], comp(f),
                     fm(f["Phi_rel"], 4), fm(r["Phi"] / r["E_line"], 4), fm(f["change_per_step"]["last 50"]),
                     fm(f["change_per_step"]["last 10"]), ", ".join(str(f["counts"][s]) for s in SHIFTS), fm(f["omega_out"], 2),
                     fm(r["readouts"]["wall_fraction"], 2), fm(f["r_half"]), fm(f["sigma"]["sigma"]), fm(f["f4"]["largest"], 2),
                     ", ".join(f["flags"]) or "none"))
    T["p2_runs"] = tab(("Run", "c/c*", "Reason", "Steps Against The Cap", "Accepted", "Steps Completed Along A Vector "
                        "(Of Them, Its Quotient Positive)", "Fall / E_line,K", "Fall / E_line Of M5.75", "Mean Change Per Step, Last 50", "Last 10",
                        "Counts At -1e-6, -1e-5, -1e-4", "omega_out", "Share Beyond rho = 4", "Radius That Holds Half",
                        "σ (G5)", "Largest (F4) Ratio", "Flags"), rows)
    rows = []
    for v in ("dir", "time"):
        for r in RES4:
            for s in P2_STEPS:
                c = R[f"C_R1_{r}_{v}+"]
                cells = [fm((start_energy(c) - at_step(c, s)) / scale_of(c), 4)]
                for k in KTAGS:
                    x = R[f"P2_{r}_{k}_{v}+"]
                    y = fm((start_energy(x) - at_step(x, s)) / scale_of(x), 4)
                    cells.append(y + (f" (its stop, step {last_step(x)})" if last_step(x) < s else ""))
                rows.append((KICK[v], r, s, *cells))
    T["p2_steps"] = tab(("Kick", "Res.", "Step", "K = 0 (M5.75), Φ / E_line", "c/c* = 0.1, Φ / E_line,K", "c/c* = 0.3",
                         "c/c* = 1"), rows)
    rows = []
    for k in KTAGS:
        for v in ("dir", "time"):
            for r in RES4:
                x = R[f"P2_{r}_{k}_{v}+"]
                o, E = x["readouts"]["o10"]["3N"], scale_of(x)
                rows.append((FRAC[k], KICK[v], r, *(fm(o[t] / E, 4) for t in ("quartic", "A2", "pin")),
                             fm(x["readouts"]["o10_plain"]["3N"] / E, 4), fm(x["Delta_end"] / E, 4),
                             fm(w_of(x["readouts"]["o8"], 1.5), 4), fm(w_of(x["readouts"]["o8"], 0), 3),
                             fm(x["readouts"]["o8"]["f_top"], 2)))
    T["p2_terms"] = tab(("c/c*", "Kick", "Res.", "The Commutator", "A2", "The Pin", "The Plain Term", "All Four", "w At 3/2",
                         "w At 0", "f_top"), rows)
    T["m574_p2"] = m574(["P2_A24_%s_%s+" % (k, v) for k in KTAGS for v in ("dir", "time")])
    rows = []
    rl = []
    for i in [x for x in P2_RUNS if "_K3_" in x]:
        r = R[i]
        s = S["runs"][i].get("shallow_saddle")
        rows.append((f"`{i}`", r["word"], r["route"]["steps"], fm(r["Phi"], 6), fm(r["Phi"] / scale_of(r), 6),
                     r["readouts"]["counts"]["-1e-05"]["count"], fm((s or {}).get("lowest")), fm(r["omega_out"])))
        if s:
            q_ = s["last_steps"]
            rl.append((f"`{i}`", f"{len(q_)}: {q_[0]['step']} to {q_[-1]['step']}", fm(q_[-1]["quotient"]),
                       ", ".join(fm(-x["predicted_decrease"]) for x in q_), fm(-q_[-1]["predicted_decrease"] / q_[-1]["bar"], 2),
                       fm(q_[-1]["plain_step_decrease_at_least"]), fm(q_[-1]["plain_step_decrease_at_least"] / q_[-1]["bar"], 2),
                       f"{fm(q_[0]['radius'])} to {fm(q_[-1]['radius'])}"))
    T["p2_k3"] = tab(("Run", "Reason", "Steps", "Φ", "Φ / E_line,K", "Count Below -1e-5", "The Lowest Value (Of H, G)",
                      "omega_out (The Rule: Below 1e-3)"), rows)
    T["p2_last"] = tab(("Run", "The Last Steps, All Refused", "Quotient Of The Completion's Vector", "The Model's Predicted Rise "
                        "At Each", "The Last Over The Bar", "The Plain Step's Predicted Decrease, At Least", "Over The Bar",
                        "The Radius"), rl)
    rows = [("without the term (M5.75)", *(fm(rec["s75"]["runs"][f"R1_{r}_{v}+"]["a"], 5) for r in ("A24", "B24")
                                           for v in ("dir", "time")), fm(R["C_R1_A24_dir+"]["E_line"], 6))]
    for k in KTAGS:
        rows.append((FRAC[k], *(fm(R[f"P2_{r}_{k}_{v}+"]["a"], 5) for r in ("A24", "B24") for v in ("dir", "time")),
                     fm(scale_of(R[f"P2_A24_{k}_dir+"]), 6)))
    T["p2_amps"] = tab(("c/c*", "Kick Amplitude a, A24, Pair-To-Director", "A24, Pair-To-Time", "B24, Pair-To-Director",
                        "B24, Pair-To-Time", "The Line's Energy On Grid A"), rows)
    # ---------------------------------------------------------------- the ladder of coefficients, the statements
    rows = []
    for v in ("dir", "time"):
        for r in RES4:
            x = [R[f"P2_{r}_{k}_{v}+"] for k in KTAGS]
            y = [a["Phi"] / scale_of(a) for a in x]
            z = [a["Phi"] for a in x]
            rows.append((KICK[v], r, *(fm(a, 4) for a in y), "0.1, 0.3, 1" if z[0] > z[1] > z[2] else "other",
                         "yes" if y[2] > 0.1 else "no"))
    T["ladder"] = tab(("Kick", "Res.", "Fall / E_line,K At c/c* = 0.1", "0.3", "1", "The Coefficients By Fall, Largest First",
                       "The Fall At c/c* = 1 Passes 0.1"), rows)
    a1, a2 = w["part1"]["against"], w["part2"]["against"]
    rows = [("the registered expectation (2026-12-14)", "part 1", a1["registered_2026_12_14"]),
            ("the dated opinion (2026-12-15)", "part 1", a1["opinion_2026_12_15"])]
    for v in ("dir", "time"):
        rows.append(("the expectation of 2026-12-16", f"part 1, {KICK[v]}", a1["expectation_2026_12_16"][v]))
    for v in ("dir", "time"):
        x = a2[v]
        rows.append(("the expectation of 2026-12-18", f"part 2, {KICK[v]}", "; ".join(
            f"c/c* = {FRAC[k]}: {x['expectation_2026_12_18'][k]}" for k in KTAGS)))
        rows.append(("the expectation of 2026-12-19", f"part 2, {KICK[v]}", f"the order: {x['expectation_2026_12_19']['order']}; "
                     f"the size: {x['expectation_2026_12_19']['size']}"))
    T["against"] = tab(("Statement", "On", "As words.json Gives It"), rows)
    # ---------------------------------------------------------------- part 3
    sep = R["P3_separable"]["result"]
    rows = []
    for key, dl in (("EC-d0.03", 0.03), ("EC-d0.01", 0.01), ("EC-d0.003", 0.003)):
        for nu in (1.5, 3.5, 11.5):
            p = sep["profiles"][f"{key}|{nu}|time"]
            q_ = sep["residuals"][f"{key}|{nu}|time|l = nu - 1/2"]["residual_largest"]
            l_ = nu - 0.5
            at = {}
            for t in (1e-2, 0.1, 1.0):
                j = min(range(len(p["rho"])), key=lambda a: abs(p["rho"][a] - t))
                at[t] = p["residual"][j]
            rows.append((fm(dl), {1.5: "3/2", 3.5: "7/2", 11.5: "23/2"}[nu], fm(max(abs(x) for x in p["residual"])), fm(p["rho"][0]),
                         fm(p["residual"][0] * p["rho"][0] ** 2 / l_ ** 2, 6), fm(p["residual"][0]
                                                                                 * p["rho"][0] ** 2, 5),
                         *(fm(at[t], 4) for t in at), fm(q_["between"], 5), fm(q_["wall"], 7),
                         fm((2 * nu - 1) ** 2 / (8 * nu ** 2), 7)))
    T["gamma"] = tab(("δ", "ν", "Largest α (Both Structures)", "Largest abs(γ), Pair-To-Time", "Pair-To-Director",
                      "Largest Residual Between The Core And 0.9 R_w, Pair-To-Time", "Pair-To-Director"),
                     [(fm(dl), f"{int(2 * nu)}/2", fm(A["alpha_max"]), fm(A["gamma_max"]), fm(B_["gamma_max"]),
                       fm(A["residual_largest"]["between"], 5), fm(B_["residual_largest"]["between"], 5))
                      for key, dl in (("EC-d0.03", 0.03), ("EC-d0.01", 0.01), ("EC-d0.003", 0.003))
                      for nu in (1.5, 3.5, 11.5)
                      for A, B_ in [tuple(sep["residuals"][f"{key}|{nu}|{s}|l = nu - 1/2"] for s in ("time", "dir"))]])
    T["residual"] = tab(("δ", "ν", "Largest", "At rho", "Residual × rho² / l² There", "Residual × rho² There", "Near rho = 1e-2",
                         "Near 0.1", "Near 1", "Largest Between The Core And 0.9 R_w", "Largest At rho >= 0.9 R_w", "abs(μ_ν)"),
                        rows)
    rows = []
    for nu in range(1, 12):
        n_ = nu + 0.5
        cells = []
        for key in ("EC-d0.03", "EC-d0.01", "EC-d0.003"):
            x = sep["stored"]["rows"][f"{key}|{n_}"]
            cells += [fm(x["gaps"]["C"]), f"{fm(x['grid']['g_inf'])}, {fm(x['grid']['step'])}",
                      "yes" if abs(x["grid"]["g_inf"]) <= x["grid"]["step"] else "no"]
        rows.append((f"{2 * nu + 1}/2", *cells, fm(sep["stored"]["split"][str(n_)]["q"], 4)))
    T["gaps"] = tab(("ν", "δ = 0.03: Gap On C", "Extrapolated, Its Step", "Within The Step", "δ = 0.01: Gap On C",
                     "Extrapolated, Its Step", "Within", "δ = 0.003: Gap On C", "Extrapolated, Its Step", "Within",
                     "The Power Of δ"), rows)
    pr_ = p3["separable"]["prints"]
    rows = [("the grid alone at fixed split and wall (the author's, 2026-12-20): the word of record", p3["separable"]["word"],
             yn(p3["separable"]["reading"]["residual_vanishes"]), yn(p3["separable"]["reading"]["gap_within_step"])),
            ("the split to zero (print)", pr_["split_to_zero"]["word"], yn(pr_["split_to_zero"]["residual_vanishes"]),
             yn(pr_["split_to_zero"]["gap_within_step"])),
            ("the wall to infinity (print)", pr_["wall_to_infinity"]["word"], "not read", pr_["wall_to_infinity"]["why"]),
            (f"the limit the residual names, {pr_['residual_names']['limit_named']}: § 16's default (print)",
             pr_["residual_names"]["word"], yn(pr_["residual_names"]["residual_vanishes"]),
             yn(pr_["residual_names"]["gap_within_step"]))]
    T["limits"] = tab(("Limit", "Word", "The Residual Vanishes", "The Gap Within Its Step"), rows)
    mb = R["P3_minor"]["result"]
    rows = []
    for nu in range(1, 12):
        n_ = str(nu + 0.5)
        cells = []
        for f_ in ("0.1", "0.3", "1.0"):
            for gr in "AB":
                b = mb["grids"][gr][f_]["blocks"][n_]
                cells.append(f"{fm(b['values'][0], 6)}, {fm(b['values'][1], 6)} ({fm(b['ratios'][0] - 1, 3)})")
        rows.append((f"{2 * nu + 1}/2", fm(mb["grids"]["A"]["0.1"]["blocks"][n_]["mu_desc"], 6), *cells))
    T["minor"] = tab(("ν", "μ_ν", *(f"{f_} Of K_mb,*, Grid {gr}" for f_ in ("0.1", "0.3", "1") for gr in "AB")), rows)
    rows = []
    for gr in "AB":
        for f_ in ("0.1", "0.3", "1.0"):
            x = mb["grids"][gr][f_]
            d_ = {n: max(abs(q - 1) for q in b["ratios"]) for n, b in x["blocks"].items()}
            lo = {n: abs(b["ratios"][0] - 1) for n, b in x["blocks"].items()}
            ok = [n for n, q in d_.items() if q <= 1e-2]
            rows.append((gr, f_.replace("1.0", "1"), fm(x["K"], 7), x["solve"]["word"],
                         fm(min(abs(q - 1) for b in x["blocks"].values() for q in b["ratios"])), fm(max(d_.values())),
                         ", ".join(f"{int(2 * float(n))}/2" for n in ok) or "none", sum(1 for q in lo.values() if q <= 1e-2),
                         rng([b["count_below"] for b in x["blocks"].values()]), sum(len(b["failed"]) for b in
                                                                                   x["blocks"].values())))
    T["minor_rule"] = tab(("Grid", "Of K_mb,*", "K_mb", "The Solve", "Smallest Distance Of A Ratio From 1", "Largest",
                           "Numbers Within 1e-2 (Both Values)", "Numbers Within 1e-2 (Lowest Alone)",
                           "Count Below -1e-5 At Each Number", "Singular Or Unsettled"), rows)
    kn = R["P3_kinetic"]["result"]
    ent = {"6": "a13", "7": "a23", "8": "a01", "9": "a02"}
    rows = [(KICK[v], fm(kn[v]["T"], 10), fm(kn[v]["T_F"], 10), fm(kn[v]["ratio"], 13), "; ".join(
        f"{ent[e]}: {fm(x, 4)}" for e, x in kn[v]["parts"].items()), fm(kn[v]["premise_i"]), fm(kn[v]["premise_ii"]),
        fm(kn[v]["eta_overlap"]), kn[v]["words"]["word"] + ", \"" + kn[v]["words"]["note"] + "\"") for v in ("dir", "time")]
    T["kinetic"] = tab(("Vector", "T[V]", "T_F[V]", "T / T_F", "The Parts By Entry", "Premise (i), Bar 1e-12",
                        "Premise (ii), Bar 1e-6", "Overlap With η", "Word"), rows)
    # ---------------------------------------------------------------- controls, reads, deviations
    C = S["controls"]
    rows = []
    for c in C77:
        d = C[c]
        a, b = control_read(c, d["record"], C)
        rows.append((c, d["control"], "; ".join(f"{t['freeze']} freeze: {'met' if t['met'] else 'not met'}" for t in d["tries"]),
                     a, d["plan_known_answer"], b, d["plan_failing_input"], d["guards"], d["already_read"]))
    T["controls"] = tab(("Control", "What", "Tries", "Read (The Second)", "Known Answer, Bar (The Plan)", "The Failing Input Read",
                         "The Input That Fails It (The Plan)", "Guards", "Already Read"), rows)
    T["controls75"] = tab(("Control", "Tries", "Known Answer, Bar (M5.75's Plan)", "Guards", "Already Read"),
                          [(c, "; ".join(f"{t['freeze']} freeze: {'met' if t['met'] else 'not met'}" for t in C[c]["tries"]),
                            str(C[c]["plan_known_answer"]).replace("|", "\\|"), C[c]["guards"], C[c]["already_read"])
                           for c in C75])
    af = rec["after"]
    ck = {(gr, k): R[f"P2C_{gr}24_{k}"]["checks"] for gr in "AB" for k in KTAGS}
    fx = {a: wall_fix(c) for a, c in ck.items()}
    T["wall_fix"] = tab(("Grid", "c/c*", "k (G5)", "The Stiffness Left Out, Over k", "The Wall's Term, σ_W − σ", "What Is Missing "
                         "From It", "σ_W As The Code Computed It", "σ_W With It"),
                        [(a[0], FRAC[a[1]], fm(ck[a]["k"], 5), fm(x["share_of_k"]), fm(x["wall_term"], 5), fm(x["missing"]),
                          fm(x["sigma_W"], 5), fm(x["corrected"], 5)) for a, x in fx.items()])
    tl = max(x["rel"] for x in af["s_tail"] if x["set"].startswith("the key") and x["K"] < 0.005)
    T["uses"] = tab(("Quantity", "Used For", "Bar", "Largest Reading", "Possible Error"), [
        ("σ at a solved line (G5)", "a miss names the line STATIONARITY MISSED: no kick", "1.5e-4",
         fm(max(abs(c["sigma"]) for c in ck.values())), "none from this: σ holds no wall term"),
        ("S_fit / S_tail − 1 (G9)", "a miss reads NOT CARRIED: no kick", "2e-5",
         fm(max(abs(c["S_fit_over_S_tail"] - 1) for c in ck.values())),
         f"none in the code's S_tail; {fm(tl)} at most if the toy's trapezoid sum were used in its place"),
        ("σ_W (G5)", "a print", "none", fm(max(abs(c["sigma_W"]) for c in ck.values())),
         fm(max(x["missing"] for x in fx.values()))),
        ("σ less the line's, at an endpoint", "a miss makes the endpoint count as none", "1e-6", "no endpoint",
         "none from this: no wall term"),
        ("B (G10)", "a print", "none", fm(max(c["B"] for c in ck.values())), "not bounded by C-25")])
    T["toy_wall"] = tab(("The Plan's Toy", "Elements", "K", "The Toy's Own Wall Term", "The Code's Reader", "Relative Difference (Bar "
                         "1e-12)", "Absolute", "The Toy's Without Its Quartic Part", "Relative Difference From That"),
                        [(x["set"], x["nodes"], fm(x["K"], 7), fm(x["toys_own"], 7), fm(x["reader"], 7), fm(x["rel"]),
                          fm(x["difference"], 2), fm(x["toys_own_without_its_quartic_stiffness"], 7),
                          fm(x["rel_without_the_quartic"], 2)) for x in af["wall_term"]])
    T["toy_tail"] = tab(("The Plan's Toy", "Elements", "K", "The Toy's S_tail", "The Code's", "Relative Difference (Bar 1e-8)",
                         "Within"),
                        [(x["set"], x["nodes"], fm(x["K"], 7), fm(x["toys"], 10), fm(x["code"], 10), fm(x["rel"]),
                          yn(x["rel"] <= 1e-8)) for x in af["s_tail"]])
    q_ = af["rebuilt_toy_stepwise"]
    T["toy_diff"] = tab(("Toy, Solved By The Run's Code At K3", "A2's Stiffness", "The Code's Quartic Weight", "Its Wall Term"),
                        [(lab, fm(q_[k]["K_lambda"], 4), fm(q_[k]["kappa"], 4), fm(q_[k]["reader"], 6)) for lab, k in (
                            ("as C-21 ran it", "as_run_in_C21"), ("A2's stiffness as the plan's toy", "K_lambda_0p051"),
                            ("the quartic as the plan's toy", "quartic_as_the_toys"), ("both", "both"))])
    T["consistency"] = tab(("Check", "Holds", "Detail"), [(c["check"], yn(c["holds"]), c["detail"]) for c in S["consistency"]])
    T["code_reads"] = tab(("Reading", "Blocker", "Major", "Minor", "Points"),
                          [(c["reading"], c["blocker"], c["major"], c["minor"], c["blocker"] + c["major"] + c["minor"])
                           for c in CODE_READS])
    T["fixes"] = tab(("#", "Found By The Reading", "What Was Wrong, And The Fix"),
                     [(i + 1, a, b) for i, (a, b) in enumerate(FIXES)])
    T["deviations"] = tab(("#", "Kind", "The Plan's Sentence", "The Reading Taken, Or What Was Done", "What Rests On It"),
                          [(a, b, c.replace("|", "\\|"), d, e) for a, b, c, d, e in DEVIATIONS])
    T["sizes"] = tab(("Res.", "Unknowns", "Bandwidth", "Banded Values", "Sampled Nodes Per Evaluation"),
                     [(r, v["n"], v["kd"], fm(float(v["banded_values"])), v["sampled_nodes"])
                      for r, v in S["projection"]["sizes"].items()])
    # ---------------------------------------------------------------- the facts the page's sentences quote
    two = {k: [R[f"P2_{r}_{k}_{v}+"] for v in ("dir", "time") for r in RES4] for k in KTAGS}
    k0 = [R[i] for i in CONT]
    F = [("the fall / E_line at step 300, the eight record runs", rng([x["Phi_300"] / x["E_line"] for x in k0], 4)),
         ("the fall / E_line at step 1000, the eight record runs", rng([x["Phi"] / x["E_line"] for x in k0], 4)),
         ("Φc / E_line, the eight record runs", fc["phi_c"]),
         ("the mean change per step / E_line over the last 50 steps, record runs", rng([rate(x, 50) for x in k0])),
         ("the same over the last 10 steps", rng([rate(x, 10) for x in k0])),
         ("the same over the last 50 steps before step 300 (M5.75)", rng([rate(x, 50, 300) for x in k0])),
         ("the ratio of the last 100 steps to the power law, record runs", fc["ratio"]),
         ("the largest minus the smallest fall / E_line over the four rungs at step 300, at step 1000, pair-to-director",
          spread(rec, "dir")),
         ("the same, pair-to-time", spread(rec, "time")),
         ("the relative differences of the falls (A24 and A36 against A48, B24 against A24), pair-to-director",
          show(clauses(rec, "dir")[5]["inputs"])),
         ("the same, pair-to-time", show(clauses(rec, "time")[5]["inputs"])),
         ("w at 3/2 plus w at 0 at the stop, record runs", rng([w_of(x["readouts"]["o8"], 1.5) + w_of(x["readouts"]["o8"], 0)
                                                               for x in k0], 6)),
         ("f_top at the stop, record runs", rng([x["readouts"]["o8"]["f_top"] for x in k0], 2)),
         ("the largest (F4) ratio at an accepted step, part 1 and its run", biggest(R, P1_RUNS, "f4")),
         ("the largest (F4) ratio at an accepted step, part 2 and its run", biggest(R, P2_RUNS, "f4")),
         ("the largest (F5) ratio at a check, part 1 and its run", biggest(R, P1_RUNS, "f5")),
         ("the largest (F5) ratio at a check, part 2 and its run", biggest(R, P2_RUNS, "f5")),
         ("steps that rose, all 40 runs", sum(S["runs"][i]["steps_that_rose"] for i in P1_RUNS + P2_RUNS)),
         ("runs whose counts carry the flag of a singular pivot, part 1 (of 16), part 2 (of 24)",
          ", ".join(str(sum(1 for i in ids_ if S["runs"][i]["singular"])) for ids_ in (P1_RUNS, P2_RUNS))),
         ("stops of M5.75 continued here whose counts carry it, of 14",
          sum(1 for i in CONT + SEED2 + PRINTS if any((rec["s75"]["runs"][base_of(i)]["counts_singular"] or {}).values()))),
         ("runs that carry a flag, all 40", sum(1 for i in P1_RUNS + P2_RUNS if S["runs"][i]["flags"])),
         ("the second seed's fall and the first's at step 1000 / E_line, pair-to-director, pair-to-time",
          "; ".join(f"{fm(R['C_R1_A24_' + v + '+_n7577']['Phi'] / R['C_R1_A24_' + v + '+']['E_line'], 4)} and "
                    f"{fm(R['C_R1_A24_' + v + '+']['Phi'] / R['C_R1_A24_' + v + '+']['E_line'], 4)}" for v in ("dir", "time"))),
         ("the two signs with n = 0 at step 1000: the energies equal to the bit",
          yn(R["C_R1_A24_dir+_n0"]["Delta_end"] == R["C_R1_A24_dir-_n0"]["Delta_end"]))]
    for k in KTAGS:
        x = two[k]
        F += [(f"c/c* = {FRAC[k]}: the fall at the stop / E_line,K, eight runs", rng([a["Phi"] / scale_of(a) for a in x], 4)),
              (f"c/c* = {FRAC[k]}: the count below -1e-5 at the stop; the line's own",
               rng([a["readouts"]["counts"]["-1e-05"]["count"] for a in x]) + "; " +
               str(R[f"P2C_A24_{k}"]["carry"]["checks"]["L5"]["count"])),
              (f"c/c* = {FRAC[k]}: the share beyond rho = 4; omega_out; the radius that holds half",
               rng([a["readouts"]["wall_fraction"] for a in x], 2) + "; " + rng([a["omega_out"] for a in x], 2) + "; " +
               rng([a["r_half"] for a in x]))]
    x = two["K3"]
    F += [("c/c* = 1: the largest minus the smallest fall / E_line,K over the eight runs",
           fm(max(a["Phi"] / scale_of(a) for a in x) - min(a["Phi"] / scale_of(a) for a in x))),
          ("c/c* = 1: the lowest value of (H, G) at the seven stops SHALLOW SADDLE AT ROUND-OFF",
           rng([S["runs"][i]["shallow_saddle"]["lowest"] for i in P2_RUNS if S["runs"][i].get("shallow_saddle")])),
          ("steps completed along a vector, of them with a positive quotient, part 1 from step 300 (16 runs), part 2 (24)",
           "; ".join(f"{sum(S['runs'][i]['completion_steps']['all'] for i in x_)}, "
                     f"{sum(S['runs'][i]['completion_steps']['with_a_positive_quotient'] for i in x_)}"
                     for x_ in (P1_RUNS, P2_RUNS))),
          ("c/c* = 1: runs that ended SHALLOW SADDLE AT ROUND-OFF, CAP SPENT",
           f"{sum(a['word'].startswith('SHALLOW') for a in x)}, {sum(a['word'] == 'CAP SPENT' for a in x)}"),
          ("the separable read: rows (key and number) whose extrapolated gap passes its step, of 33",
           sum(1 for v in sep["stored"]["rows"].values() if abs(v["grid"]["g_inf"]) > v["grid"]["step"])),
          ("the separable read: the largest value of the residual by split, as words.json prints it",
           "; ".join(f"δ = {k}: {fm(v)}" for k, v in p3["separable"]["residual_largest"].items())),
          ("the smallest of the residual's largest values at rho >= 0.9 R_w over keys, numbers and structures",
           fm(min(v["residual_largest"]["wall"] for v in sep["residuals"].values()))),
          ("the largest α of (G11) by split", ", ".join(fm(x) for x in sorted({v["alpha_max"] for v in
                                                                              sep["residuals"].values()}, reverse=True))),
          ("the largest power of δ and the smallest over the numbers", rng([v["q"] for v in sep["stored"]["split"].values()], 4)),
          ("(G12)'s coefficient: a, b, 𝒬_mb, K_mb,*", ", ".join(fm(mb["coefficient"][k], 8) for k in ("a", "b", "Q", "K_star"))),
          ("(G7) on grid A: a, b, 𝒬, c*, K*", ", ".join(fm(co[k], 8) for k in ("a", "b", "Q", "c_star", "K_star"))),
          ("(G7): K* on grid B", fm(rec["coef"]["B"]["K_star"], 8)),
          ("the kinetic cross term; over T of the pair-to-director vector", fm(kn["cross"]) + "; " + fm(kn["cross"] / kn["dir"]["T"])),
          ("steps, factorizations, solve pairs, all 40 runs, the wall arm's first stages included", ", ".join(str(S["projection"]["spent"][k]) for k in
                                                                        ("steps", "factorizations", "solve_pairs")))]
    T["facts"] = tab(("Fact", "Value"), F)
    return T


def mu75(y):
    return y.get("mu") if y.get("mu") is not None else y.get("mu_stored") or y.get("value") or y.get("stored")


def spread(rec, v):
    x = [rec["R"][f"C_R1_{r}_{v}+"] for r in RES4]
    a = [y["Phi_300"] / y["E_line"] for y in x]
    b = [y["Phi"] / y["E_line"] for y in x]
    return f"{fm(max(a) - min(a))}, {fm(max(b) - min(b))}"


def biggest(R, ids, k):
    v, i = max((max(x["ratio"] for x in R[i][k]), i) for i in ids)
    return f"{fm(v, 2)}, {i}"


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
        txt = json.dumps(S, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
        Path(a.summary).write_text(txt + "\n")
        print(f"summary {len(txt.encode()) + 1} bytes")
    if a.tables:
        Path(a.tables).write_text("\n\n".join(f"<<{k}>>\n{v}" for k, v in tables(rec, S).items()) + "\n")
    if a.figures:
        figures(rec, a.figures)
    print("report sha256", me)
    for c in S["consistency"]:
        print(("holds  " if c["holds"] else "FAILS  ") + c["check"], "|", c["detail"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
