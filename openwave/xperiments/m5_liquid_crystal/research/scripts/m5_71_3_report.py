"""M5.71.3, the reader (written after the words, outside the frozen set of the run): reads the result files of the read
of record and writes the summary JSON, the two plots and the tables of the findings page. It decides no word and
changes no result file; every word it carries is the words file's, and every expected word is section 14's.

EQUATIONS FIRST
---------------
    No equation of its own. It prints the run's numbers. Derived prints, labeled so in the summary:
    the coefficients of section 5 in the chart's normalization, Q_chart = (3/2) T, so that an invariant quadratic in
    the tensor is 9/4 times the entity's and its coefficient 4/9 times (cubic 8/27, quartic 16/81); the coefficients
    A, B, C of V of (E1) on E-mf evaluated from the record's expressions at U = 6 K = 1, t = k_B T / U = 0.12; the
    responses (X(W) - X(0)) / W^2 of the ladder of finite rates against the derivatives at zero rate; the counts of
    words against section 14's expected words.

EQUATION-TO-CODE MAP
--------------------
    the read of record, the files          load_run
    the summary                            build_summary (checks_rows, word_rows, states, terms, count, plan_numbers)
    the two plots                          plot_conditions, plot_meanfield
    the page's tables                      tables_md, code_map (line ranges read from the tracked scripts by ast)

MODES
-----
    python3 -I m5_71_3_report.py [--run ../checkpoints/m5_71_3/run] --summary ../data/m5_71_3_summary.json
        --plots ../plots --tables <run folder>/m5_71_3_tables.md
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
KDIR = RESEARCH / "checkpoints" / "m5_71_3" / "run"
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(KDIR / "cache" / "mpl"))

import argparse  # noqa: E402
import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import sympy as sp  # noqa: E402

COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7"]  # fixed order: blue, aqua, yellow, violet
INK = "#1f2328"
MUTED = "#6e7781"
LAMS = ("0.25", "0.3")
SCRIPTS = ["m5_71_3_uniform.py", "m5_71_3_entities.py", "m5_71_3_meanfield.py", "m5_71_3_readers.py",
           "m5_71_3_controls.py", "m5_71_3_run.py", "m5_71_1_ldg.py", "m5_71_1_maier_saupe.py"]


# ============================================================================ small tools
def jload(p):
    return json.loads(Path(p).read_text())


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def g(x, n=4):
    """a number as printed on the page (n significant digits); the full value stays in the summary"""
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, str):
        return x
    if x == 0:
        return "0"
    ax = abs(x)
    if ax < 1e-3 or ax >= 1e5:
        return f"{x:.{n - 1}e}"
    return f"{x:.{n}g}"


def tex(expr):
    """a record's sympy string as typeset math for the page"""
    e = sp.sympify(str(expr).replace("lambda", "lam_"))
    out = sp.latex(e, symbol_names={sp.Symbol("lam_"): "\\lambda"})
    return "$`" + out + "`$"


def cell(s):
    out = str(s).replace("|", "\\|").replace("\n", " ").replace("<br>", "\0")
    out = re.sub(r"<(?=[A-Za-z/])", "&lt;", out)   # a word after "<" would read as an HTML tag
    return out.replace("\0", "<br>")


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for r in rows:
        out.append("| " + " | ".join(cell(c) for c in r) + " |")
    return "\n".join(out)


def leaves(x, path=""):
    """the driver's leaf walk (m5_71_3_run._leaves), rebuilt"""
    if isinstance(x, dict):
        for k in sorted(x):
            yield from leaves(x[k], f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


# ============================================================================ the plan's data the page prints beside
# section 14's expected words where the record's expected data carries none (read by this reader from section 14's
# table: E-mech free "as pinned", (s1) NOT READ; the rows "beside: the gradient term" and "beside: V of (E1)" on U)
EXPECTED_FROM_TABLE = {("E-mech free|raw|s1", "B2"): "NOT READ", ("E-mech free|projected|s1", "B2"): "NOT READ",
                       "U|V(E1)": "REPRODUCES", "U|gradient": "not reached"}

# the page's stricter reading (phase of the report, after the audit of the record): a part added to the routes after the
# first step of a derivation was written is printed with no word (section 11)
PAGE_WITHHELD = {"E-mf|V(E1)": ("section 11: \"the routes are not changed after the first step of a derivation is written; a part found "
                                "necessary afterwards is added as printed, with no word\"; the step Hl was added to the routes after "
                                "the scripts had given words end to end, on a decision of the run, and in neither amendment")}
OUTCOME_CLAUSE = "section 6: NOT DECIDED when \"a step NOT SHOWN, or a check not met, on which the outcome depends\""
# section 14's cells that hold no word (printed, not scored)
NO_WORD_IN_14 = {"E-mf|V(E1)": "the review's form at quartic order, coefficients relaxed",
                 "U|R-curv": "not reached (uniform)", "U|gradient": "not reached"}
# identities whose numerical side ran at fewer than the 200 points of section 5 (the scripts' own n)
STEP_POINTS_BELOW = {"Ua.inertia_projected": (60, "m5_71_3_uniform.py, steps_Ua"),
                     "Db.invariance": (60, "m5_71_3_entities.py, steps_Db"),
                     "Ha.pinned_threshold": (20, "m5_71_3_meanfield.py, steps_Ha"),
                     "Hl.landau_quartic": (20, "m5_71_3_meanfield.py, landau_step")}
AFTER_THE_WORDS = {"Hc.tilt_form": "verified after the words (added by amendment 2, after read 2's words were read)"}
# M5.71.2's default inertia, printed beside B5 with free axes (sections 2 and 7 of the plan), with no word
M5_71_2_DEFAULT_INERTIA = dict(moments=[1.0, 1.7, 2.2], note="c at the largest moment, so B5 was met with free axes there; printed with no word")

# section 14, the columns "How Known" and "Rests On", per variant (the plan's words, shortened)
HOW_KNOWN = {
    "U-pin|raw": ("rec. (item 1), def. (B2), probe P6 (B5)",
                  "B1 to B3: steps and the record; B5: a computed state, the least in the sector at fixed charge, route (Ub)"),
    "U-pin|projected": ("probe P5 (in the sector the projected term equals the raw one)", "as U-pin"),
    "U-chart|raw": ("rec. (item 2)", "B5: a computed state, the rotor, route (Ub)"),
    "U-chart|projected": ("probe P10, def.", "B2: steps; B5: a computed state, the global least on the chart, route (Ub)"),
    "U-five|raw": ("rec. (M5.71.1 section 2), audit (leading value)",
                   "a computed state, the Hessian at finite charge; its leading value by steps, route (Ua)"),
    "U-five|projected": ("probe P5", "a computed state, the Hessian and the global least over five components, route (Ua)"),
    "U|R-kin": ("rec., def.", "steps, route (Uc)"),
    "E-mech pinned|raw": ("def. ((G5), (Rb))", "steps, route (Da)"),
    "E-mech free|raw": ("def., probe P1", "steps, route (Db), with the carry-over of (Ra)"),
    "E-mech free|projected": ("probe P5, def.", "steps, route (Db)"),
    "E-mf pinned|raw": ("def., probe P7, audit", "steps, route (Hb), with the closed-form threshold"),
    "E-mf free|raw": ("def. (sign of the rate term, f6), rec.",
                      "B1 and the law: a computed bound; B5: computed states, the two branches, route (Hc); B2, B3: steps and the record"),
    "E-mf free|projected": ("def., probe P5", "as E-mf free, raw, with the director along e_L expected lower"),
}

# section 16 (amendment 1) and section 17 (amendment 2): the words that depend on each (section 16, "What it can
# change"; section 17 by the words of read 2 that read no word)
AMEND1 = {("U-chart", "B5"): "16.1", ("E-mf free", "B5"): "16.2", ("E-mf free", "B2"): "16.2",
          ("E-mf free", "B1"): "16.3", ("E-mf free", "law"): "16.3"}

# section 10: the bar and the failing input in the plan's words (shortened), and the plan-time value
PLAN_CHECKS = {
    "C-1": ("sympy on general T and w; moments under both terms; 100 orientations within 1e-12", "factor 3 of (G3) replaced by 1: moment about c reads 8/9 + 4 lam^2 (derived)"),
    "C-2": ("sympy on general angles; 100 random pairs within 1e-12 (plan time: 2e-16 at one pair)", "one long axis tilted by 0.1 rad (derived)"),
    "C-3": ("the mean of T : S over a turn equals (c c^T - 1/3) : S within 1e-12", "a quarter turn: off by 0.32 at plan time (another S)"),
    "C-4": ("DOP853, rtol 1e-12, lam 0.25: steady within 1e-10 over 50 turns; E and L within 1e-12", "spun about b with a 1e-6 kick: departs by more than 1e-2 (derived)"),
    "C-5": ("27 and 64 entities, pinned and free: E and the charge within 1e-10 over 200 turns", "an added term -K' T_k : S: the charge drifts (derived)"),
    "C-6": ("scalar toy: a^2 coefficient exact in sympy; L = 16 to 1024 within 1e-8, slope 2 within 0.05", "each pair counted twice: the coefficient doubles (derived)"),
    "C-7": ("the reader finds the three-site and diagonal toys' mixed products and the commutator; none on (G4) to a^4", "a reader of one direction only reads absent on the toys (derived)"),
    "C-8": ("lam_c = 0.31394212 within 1e-8; the minor curvature at lam 0.25 within 1e-12; every scored number 56^3 to 80^3 within a tenth of its printed digit", "the coupling of the other normalization: lam_c moves (derived)"),
    "C-9": ("1e6 states (seed 71313) against the configurational form at rates 0.1, 0.3, 0.5 within five standard errors", "the term in W^2 dropped: more than five standard errors at 0.5 (derived)"),
    "C-10": ("U-pin: B1 to B4 MET, B5 MET BY A STATED PIN; U-five raw: B5 LACKS; the B2 toys; B3 on kappa d^4: LACKS", "the first plan's rule of B2: no word on I0 d, I0 d^3, MET on I = 0 (plan time)"),
    "C-11": ("M5.71.2's toys read as its record holds them; (R5) in sympy", "a rule that reads the exponent alone (derived)"),
    "C-12": ("synthetic expansions: REPRODUCES, DIFFERS, UNDERDETERMINED", "a reader without coefficients reads REPRODUCES on the wrong sign (derived)"),
    "C-13": ("synthetic tallies, one per outcome, one where two apply", "a reader that prints one outcome where two apply (derived)"),
    "C-14": ("toy (k 0.75, I0 0.8, tau 1): minimum at g_t 1.5, saddle at 0; one zero direction; the chart metric diag(3/2, 1/2)", "the term in tau dropped: flat (derived)"),
    "C-15": ("the two sha256 pins; the review's md5; the passages on the PDF pages", "one byte changed (derived)"),
    "C-16": ("12 trajectory pairs, free axes: the long axes after one slow time; the difference falls with slope 1 within 0.15 in eps (seed 71312)", "the coupling frozen at the initial phase: does not fall (derived)"),
    "C-17": ("the 2D oscillator's tensor closes with the quadratic energy, not with the quartic", "the 3D oscillator's tensor (derived)"),
    "C-18": ("the pinned threshold sqrt(k_B T / U) = 0.34641 within 1e-8 (plan time: zero order at 0.25, 0.30, 0.34)", "the factor 2 dropped: 0.4899 (plan time)"),
    "C-19": ("derivative at zero rate against its closed form within 1e-10; J/W = (4 + 12 lam^2)/3 free, 8 lam^2 pinned; the solver returns C-9's rates", "a difference at W^2 = 1e-20; the charge read as I_c W (derived)"),
    "C-20": ("the toy tr([Tdot_k, T_l]^2) carries the commutator; none on (G4)", "a reader of the static terms only (derived)"),
    "C-21": ("27 phases with a known z: split 2 lam |z| and the angle within 1e-14", "the angles averaged in place of exp(2 i theta) (derived)"),
}

# the guards column of section 10 (as the run read it, m5_71_3_readers.GUARDS inverted, with C-4 chained into C-5, C-16)
GUARDS_TEXT = {
    "C-1": "section 7, every claim of E", "C-2": "(Da), (Dd)", "C-3": "(Dd)", "C-4": "(Db), C-5, C-16",
    "C-5": "(Da), (Db), (Dd)", "C-6": "(Dc), (Hd)", "C-7": "(Dc), R-curv on E", "C-8": "(Ha), (Hc)",
    "C-9": "(Hb), (Hc)", "C-10": "section 4 (every condition word)", "C-11": "section 4, (R5), the law",
    "C-12": "section 5", "C-13": "section 6", "C-14": "(Ua)", "C-15": "(Ua), (Ha), (Hc), section 8",
    "C-16": "(Dd)", "C-17": "section 9's printed line", "C-18": "(Ha), (Hb)", "C-19": "(Hb), (Hc), the law on E-mf",
    "C-20": "R-kin on E", "C-21": "reading (s2), B1, B2 on E-mech"}

# the deviations and readings of the run (the run's log, each with the plan's sentence), and this reader
DEVIATIONS = [
    ("C-8, \"its minor curvature at lambda = 0.25 within 1e-12\"", "the record stores that curvature as the ratio m_b^2 / m_b^2(rods) and as the Legendre coefficient F2; both compared within 1e-12 (the ratio on this task's weight, F2 on M5.71.1's frozen functions)", "a decision of the run; neutral"),
    ("C-8, \"by at most a tenth of its printed digit\"", "the printed digit is the eighth significant digit of each number's scale (a quantity of order J^2: its leading form); fixed in the code before read 1", "neither stricter nor looser by the plan's words: a choice where the plan names no digit count; read 2 missed it on 3 numbers, read 3 met it on all 124"),
    ("C-9, \"one entity, free axes\"", "in no field (Phi = 0), at both lam", "stricter"),
    ("C-5 gives no rate, lam or start", "eps = 1e-2 by (G6), tilts of 0.3 rad from seed 71312, both lam", "neutral"),
    ("C-4 gives no rate", "W = 1", "neutral"),
    ("the 20 starts of the minimizations", "seeded from 71311's stream", "neutral"),
    ("(Ua), the numerical side \"at three charges\" (no bar)", "the signs of the leading entries agree at all three charges; the relative deviations printed", "neutral"),
    ("the identity steps' numerical sides", "each draws from its own generator seeded 71311", "neutral"),
    ("R-curv on member U, \"not reached (uniform)\"", "printed \"not reached\", no word of section 5", "the plan's own entry"),
    ("B2, \"the subset on which the MET column holds\"", "the points whose ratio KE / (I W^2) equals the ratio at the family's largest split", "neutral"),
    ("E-mf B1 below the resolution bound", "the split is zero by the invariance (f6), not a computed number; marked so in each row", "neutral"),
    ("C-19, \"the solver returns these charges at the rates of C-9\"", "the charge J(W) at each rate of C-9 is handed to the solver, which must return the rate", "neutral"),
    ("C-7, C-20 on matrices", "the commutator toys on 2 x 2 symmetric fields; (G4) on the general 3 x 3 symmetric traceless field", "neutral"),
    ("section 11, the five-component searches", "at the three charges of the Hessian (1e-6, 1e-4, 1e-2); the chart's least at the 17 charges of the law", "neutral"),
    ("the law's charges", "11 in [1e-10, 1e-9] and 1e-8 to 1e-3 by decades: 17 charges", "neutral"),
    ("section 6, REPLACED \"traded one for one\"", "REPLACED when a group's member numbers are at least as many as its inputs (K a^2: two numbers for one input, said in the record); REMOVED needs two or more inputs from fewer numbers", "a decision of the run; looser: the rule \"traded one for one\" gives no word where two numbers enter one input; section 14's expected count needs it"),
    ("section 4, B5's tilt clause on U-chart", "amendment 1, point 1", "section 16"),
    ("route (Hc)", "amendment 1, point 2: the tilt curvature and the held family", "section 16"),
    ("section 4, the curvature bound", "amendment 1, point 3: a ladder of 12 rates", "section 16"),
    ("C-15, \"the quoted passages read again on the PDF pages\"", "the pages read and recorded (page, the words on the page, the same or not) before the freeze; the table passages matched inside their tables", "neutral"),
    ("B2 on E-mf, the family", "held by a field on T_xx - T_yy, the other component self-consistent; pinned: the order 2 lam times the mean of cos 2 theta, up to 0.8 times 2 lam", "neutral"),
    ("C-10", "computes member U's part inside the check, so U was computed twice per read", "neutral"),
    ("section 1, V of (E1) beside, on E-mf", "the step Hl.landau_quartic (the mean-field potential about Q = 0 to fourth order) added as a claim of its own, read only by V of (E1) on E-mf and through it by the count: a step section 1 needs and section 14's routes do not list", "looser: section 11 gives a part added afterwards no word; the page takes the stricter reading and prints the term with no word (A, B, C and four outcomes NOT DECIDED)"),
    ("C-8, the bar \"a tenth of its printed digit\" (section 11: never a bar)", "the guard written after read 1 raised every bar at lam = 0.30, both terms, to the step it had accepted, 1.6e-15, covering numbers it never touched; under the bar as worded read 2 missed 3 numbers, not 2; read 3 meets the bar as worded on all 124 (worst 0.25)", "looser; a defect of the guard; no word of read 3 rests on it"),
    ("section 5, \"at 200 random points\"", "four identities ran their numerical side at fewer points: Ua.inertia_projected 60, Db.invariance 60, Ha.pinned_threshold 20, Hl.landau_quartic 20 (Hl's numerical side checks the grid's moments only, not the order-by-order inversion)", "looser"),
    ("section 5, a step found needed after the words", "Hc.tilt_form, added by amendment 2 after read 2's words were read, is marked verified after the words", "as section 5 words it"),
    ("E-mf pinned, A, B, C against the review's field", "the run's count reused the free-axis expansion of V of (E1) for pinned axes; no expansion was made for pinned axes", "looser; withheld by the page with the term"),
    ("section 4, B3 and B5, a curvature inside the resolution of its own computation", "reads NOT SHOWN, neither sign; it did not occur", "stricter"),
    ("the bars the plan does not give", "constants of the code fixed before read 1: a rigid turn within 1e-8 relative, uniaxial within 1e-12, B2's ratios within 1e-9, a kinetic energy at or below 1e-14 of the family's scale as zero, curvatures within 1e-10 of their scale, the law's slope within 0.005, a rate above 1e-6 as nonzero, a split at or below 1e-12 as zero, a spread at or below 1e-9 as fixed", "choices of the code; each word printed with its numbers"),
    ("route (Ua), \"from 20 starts\"", "a global reading needs at least 3 converged starts beside the clock state, else NOT SHOWN with the discards printed", "a reading of the plan; it did not occur"),
    ("a global least-energy state", "the lowest of the converged starts and the clock state itself; energies E_J minus the static potential at 50 digits; a tie with a state that is not the clock reads NOT SHOWN", "a decision of the run on the code audit's findings"),
    ("section 11, \"a code fault\"", "read 1: the guard of Weight.solve and held_family (the iterate of the smallest step returned when it is at most 1e-12 (1 + abs(h)) and the last 10 steps stay there); acted 4 times in reads 2 and 3, all at one call", "section 11"),
    ("C-3's failing input", "read 1 asked for a departure above 0.1, a constant of the code; logged as a defect, read against the check's bar 1e-12 at try 2", "a defect; try 2"),
    ("the driver's compare of reads 1 and 2", "written before read 2 was saved, so every file of read 2 read missing; the same function run afterwards on the kept reads; fixed for read 3 by amendment 2", "section 17"),
    ("the tilt coefficient and the branches' charge part (E-mf)", "amendment 2: a quadratic form in the axis, with no finite difference; the change of the potential written in the changes of the field and of the rate", "section 17"),
    ("the Research body line names six scripts", "a seventh, this reader (m5_71_3_report.py), written after the words, outside the frozen set; it decides no word", "a deviation of the report"),
    ("expected words where the record's expected data carries none", "E-mech free (s1) B2 and V of (E1) on U: section 14's table read by this reader (U's gradient term has no word there)", "a reading of the report"),
]


# ============================================================================ the files
def load_run(kdir, read=3):
    kdir = Path(kdir)
    rd = kdir / f"read_{read}"
    it = rd / "items"
    R = dict(kdir=kdir, read=read)
    R["words"] = jload(it / "words.json")
    R["summary_run"] = jload(rd / "summary_run.json")
    R["checks"] = {f"C-{i}": jload(it / f"check_C-{i}.json") for i in range(1, 22)}
    for p in ("U", "Emech", "Emf", "compare", "count"):
        R[p] = jload(it / f"part_{p}.json")["result"]
    R["read2_words"] = jload(kdir / "read_2" / "items" / "words.json")
    R["read2_Emf"] = jload(kdir / "read_2" / "items" / "part_Emf.json")["result"]
    R["c15_pdf"] = jload(kdir / "c15_pdf_pages.json")
    R["try_changes"] = jload(kdir / "try_changes.json")
    R["compare_12"] = jload(kdir / "compare_reads_1_2_after.json")
    R["compare_13"] = jload(kdir / "compare_reads_1_3.json")
    R["compare_23"] = jload(kdir / "compare_reads_2_3.json")
    R["c16_diag"] = (kdir / "main_checks" / "c16_diag.txt").read_text()
    R["manifests"] = {}
    for name in ("scripts_frozen_7f7627e46aef", "scripts_frozen_1e01fc247af8", "scripts_frozen"):
        d = kdir / name
        R["manifests"][name] = dict(identity=(d / "IDENTITY.txt").read_text().strip(),
                                    files={ln.split()[1]: ln.split()[0] for ln in (d / "MANIFEST.txt").read_text().split("\n") if ln.strip()})
    R["read1_fault"] = "Weight.solve: no convergence" if "Weight.solve: no convergence" in (kdir / "read_1" / "CODE_FAULT").read_text() else "see the run folder"
    # the reads' own files, for the compare made by this reader
    R["items"] = {n: {f.name: jload(f) for f in sorted((kdir / f"read_{n}" / "items").glob("*.json"))} for n in (1, 2, 3)}
    return R


def compare_items(a, b):
    """the driver's compare (every leaf of the first read's completed files against the second), with per-file counts"""
    skip = {"/identity", "/read", "/tries_not_met", "/runs"}
    per, compared, n, only_later = {}, 0, 0, {}
    for name, ra in a.items():
        if ra.get("status") != "done":
            continue
        if name not in b:
            per[name] = per.get(name, 0) + 1
            n += 1
            continue
        lb = dict(leaves(b[name]))
        la = dict(leaves(ra))
        extra = sum(1 for q in lb if q not in la and q not in skip)
        if extra:
            only_later[name] = extra
        for p, v in leaves(ra):
            if p in skip:
                continue
            compared += 1
            if p not in lb or lb[p] != v:
                per[name] = per.get(name, 0) + 1
                n += 1
    return dict(compared=compared, n_differences=n, per_file=per, only_in_the_later_read=only_later,
                note="the values both reads hold, every leaf of the earlier read's completed files against the later read")


# ============================================================================ the words
def variant_of(key):
    """'E-mech free|raw|s2|lam=0.25' -> ('E-mech free', 'raw', 's2', '0.25')"""
    parts = key.split("|")
    lam = None
    if parts[-1].startswith("lam="):
        lam = parts[-1][4:]
        parts = parts[:-1]
    reading = parts[2] if len(parts) > 2 else None
    return parts[0], parts[1] if len(parts) > 1 else None, reading, lam


def expected_of(key, item, rec):
    if rec.get("expected") is not None:
        return rec["expected"], "the record's expected data (section 14)"
    k = key.split("|lam=")[0]
    if (k, item) in EXPECTED_FROM_TABLE:
        return EXPECTED_FROM_TABLE[(k, item)], "section 14's table, read by the report"
    return None, None


def numbers_behind(key, item, w, R):
    """the numbers a word rests on, from the words file's record (rounded for the page; full values in the summary)"""
    if w.get("word") == "MET" and item == "B4":
        return "by the definitions (U3, U4, E4, E5)"
    if item == "B4":
        return w.get("by", "")
    if "n" in w and "smallest_split" in w:
        return f"{w['n']} charges, smallest split {g(w['smallest_split'])}, rigid residual {g(w['largest_rigid_residual'])}"
    if "uniaxial_at" in w:
        return f"uniaxial about e_L at all {len(w['uniaxial_at'])} charges"
    if item == "B2":
        if "constant" in w:
            return f"one constant {g(w['constant'], 6)} on {w['n']} points"
        d = w.get("difference")
        if d:
            return (f"KE / (I W^2) from {g(d['ratio_min'])} to {g(d['ratio_max'])} on {w.get('n')} points; "
                    f"zero I with KE > 0: {d['points_with_zero_I_and_nonzero_KE']}; zero KE with I > 0: {d['points_with_zero_KE_and_nonzero_I']}")
        return w.get("why", "")
    if item == "B3":
        if w.get("curvature") is not None:
            if key.startswith("E-mf"):
                s = f"m_b^2 of (E10), the curvature in the field's coordinate, {g(w['curvature'], 6)}"
                if "pinned" in key:
                    lam = float(key.split("lam=")[1])
                    s += f"; along the split itself (t / lam^2 - 1) / 2 = {g((0.12 / lam ** 2 - 1) / 2, 4)}"
                return s
            return f"V_dd, the curvature along the split, {g(w['curvature'], 6)}"
        return f"split at J = 0: {g(w.get('split'))}"
    if item == "B5":
        if w.get("word") == "MET BY A STATED PIN":
            return "the constrained least is on the branch"
        if "global_state" in w:
            gs = w["global_state"]
            return (f"rotor energy / branch energy 1/{g(gs[0]['ratio'])} at J = {', '.join(g(x['J']) for x in gs)}")
        if "smallest" in w:
            s = f"smallest tilt curvature {g(w['smallest'])}"
            if "tilts" in w:
                s += f" ({w['tilts']} charges read; it scales with the charge)"
            elif "pinned" not in key and key.startswith("E-mf"):
                s += " (c J^2 at J = 1e-3, 17 charges read)"
            return s + (f"; {w['why']}" if "why" in w else "")
        return w.get("why", "")
    if item == "law":
        if w.get("word") == "THE LAW":
            return f"exponent {g(w['exponent'], 12)}, rate slope {g(w['rate_slope'])}"
        if w.get("word") == "FIXED AT EVERY CHARGE":
            return f"split {g(w['split'])} at all 17 charges"
        if w.get("word") == "ZERO AT EVERY CHARGE":
            if "pinned" in key:
                return "split 0 at all 17 charges; within the pin r = 8 lam^2 at every phase, so the weight is the static one"
            return "split 0 at all 17 charges (f6); the curvature bound positive (ladder of 12 rates)"
    return w.get("why", "")


def word_rows(R):
    W = R["words"]["beside"]
    rows = []
    r2 = R["read2_words"]["words"]["conditions"]
    for key, rec in W["conditions"].items():
        var, term, reading, lam = variant_of(key)
        member = rec.get("member")
        vkey = f"{var}|{term}"
        for item, w in rec["words"].items():
            exp, exp_src = expected_of(key, item, w)
            a1 = AMEND1.get((var, item))
            w2 = r2.get(key, {}).get("words", {}).get(item, {}).get("word")
            rows.append(dict(key=key, member=member, variant=var, term=term, reading=reading, lam=lam, item=item,
                             word=w.get("word"), expected=exp, expected_from=exp_src,
                             as_expected=(w.get("word") == exp) if exp else None,
                             numbers=numbers_behind(key, item, w, R), record={k: v for k, v in w.items()
                                                                              if k not in ("expected", "as_expected")},
                             guards=w.get("guards"), how_known=HOW_KNOWN.get(vkey, ("", ""))[0],
                             rests_on=HOW_KNOWN.get(vkey, ("", ""))[1],
                             amendment_1=a1, read_2_word=w2,
                             amendment_2=bool(w2 != w.get("word"))))
    return rows


def term_rows(R):
    W = R["words"]["beside"]["comparison"]
    rows = []
    for key, rec in W.items():
        exp = None if key in NO_WORD_IN_14 else (rec.get("expected") or EXPECTED_FROM_TABLE.get(key))
        coef = rec.get("coefficient")
        chart = None
        if coef is not None and rec["term"] in ("R-can", "gradient"):
            if rec["member"] == "U":
                chart, entity = coef, str(sp.nsimplify(sp.sympify(coef) * sp.Rational(9, 4)))
            else:
                entity, chart = coef, str(sp.simplify(sp.sympify(coef) * sp.Rational(4, 9)))
        else:
            entity = coef
        run_word = rec.get("word")
        word = None if key in PAGE_WITHHELD else run_word
        printed = rec.get("printed") or ("printed, with no word; the run's word function gave " + run_word if key in PAGE_WITHHELD else None)
        rows.append(dict(key=key, member=rec["member"], term=rec["term"], word=word, run_word=run_word,
                         withheld_by_the_page=PAGE_WITHHELD.get(key), section_14_cell=NO_WORD_IN_14.get(key),
                         printed=printed, expected=exp,
                         as_expected=(word == exp) if (word and exp) else None,
                         order=rec.get("order"), names=rec.get("names"), why=rec.get("why"),
                         coefficient_entity=entity, coefficient_chart=chart, numeric_ok=rec.get("numeric_ok"),
                         parts=rec.get("parts"), guards=rec.get("guards")))
    return rows


def v_e1_numbers(R):
    """V of (E1) on E-mf: A, B, C from the record's expressions at U = 6K = 1, t = 0.12, in both normalizations"""
    rec = [t for t in R["Emf"]["terms"] if t["key"] == "E-mf|V(E1)"][0]
    K, lam, t = sp.symbols("K lam_ t")
    out = {}
    for L in (0.25, 0.3):
        vals = [float(sp.sympify(p["found"].replace("lambda", "lam_")).subs({K: sp.Rational(1, 6), t: sp.Rational(12, 100), lam: sp.nsimplify(L)}))
                for p in rec["parts"]]
        # V = (A/2) tr Q^2 - (B/3) tr Q^3 + (C/4)(tr Q^2)^2: the record's coefficients are A/2, -B/3, C/4
        A, B, C = 2 * vals[0], -3 * vals[1], 4 * vals[2]
        out[str(L)] = dict(coefficients_of_invariants=vals, A=A, B=B, C=C,
                           chart=dict(A=A * 4 / 9, B=B * 8 / 27, C=C * 16 / 81),
                           at_state=rec["at_state"][f"lam={L}"])
    return dict(expressions=[p["found"] for p in rec["parts"]], claimed=[p["claimed"] for p in rec["parts"]],
                values=out, beside=rec["beside"], units="U = 6 K = 1, t = k_B T / U = 0.12",
                status="the texts beside and at_state.note are the run's, written for the word its function gave (REPRODUCES); the page withholds that word and prints the term with none")


# ============================================================================ the checks
def check_numbers(cid, c):
    f = c.get("failing_input", {})
    if cid == "C-1":
        return (f"sympy {g(c['sym_identity'])}; moments {', '.join(tex(x) for x in c['moments_sym'])}; projected {', '.join(tex(x) for x in c['projected_sym'])}; "
                f"worst raw {g(c['worst_raw'])}, projected {g(c['worst_projected'])}", f"moment about c {g(f['moment_c_F5'])} (lam 0.25)")
    if cid == "C-2":
        return f"sympy {g(c['sympy'])}; worst {g(c['worst'])}", f"largest departure {g(f['largest_departure'])}"
    if cid == "C-3":
        return f"error {g(c['error'])}", f"quarter turn off by {g(f['quarter_turn_departure'])} (bar 1e-12)"
    if cid == "C-4":
        s = c["steady"]
        return f"steady {g(s['steady'])}, energy drift {g(s['energy_drift'])}, L drift {g(s['L_drift'])}", f"departs by {g(f['departure'])}"
    if cid == "C-5":
        e = max(r["energy_drift"] for r in c["rows"])
        q = max(r["charge_drift"] for r in c["rows"])
        fq = min(r["failing_charge_drift"] for r in c["rows"])
        return f"8 runs: energy drift at most {g(e)}, charge at most {g(q)}", f"charge drifts at least {g(fq)}"
    if cid == "C-6":
        return ("; ".join(f"dir {tuple(int(x) for x in r['direction'])}: {g(r['coefficient'], 10)}, rel {g(r['relative'])}, slope {g(r['remainder_slope'], 5)}"
                          for r in c["rows"]), "the coefficient doubles: " + ", ".join(g(r["twice"], 6) for r in c["rows"]))
    if cid == "C-7":
        return (f"three-site toy {c['three_site']} mixed terms, diagonal toy {c['diagonal']}, commutator found {g(c['commutator']['found'])}; "
                f"(G4) mixed to a^4: {c['g4_mixed']}"), f"fails {g(f['fails'])}"
    if cid == "C-8":
        g56, g80 = c["grids"]["56"], c["grids"]["80"]
        return (f"lam_c {g(g56['lam_c'], 10)} (56^3), change {g(c['change']['lam_c'])}; ratio {g(g56['mb2_ratio'], 10)}; F2 {g(c['F2'], 10)} "
                f"against stored {g(c['F2_stored'], 10)}; the grid half in the part"), f"lam_c {g(f['lam_c_other_coupling'], 6)}"
    if cid == "C-9":
        z = max(max(r["z"].values()) for r in c["rows"])
        zd = [max(r["z_dropped"].values()) for r in c["rows"] if r["rate"] == 0.5]
        return f"12 rows: largest {g(z, 3)} standard errors", f"at rate 0.5: at least {g(min(zd), 4)} standard errors"
    if cid == "C-10":
        return (f"U-pin {', '.join(f'{k} {v}' for k, v in c['U_pin'].items())}; U-five B5 {c['U_five_B5']}; toys "
                f"{', '.join(f'{k}: {v}' for k, v in c['toys'].items())}; B3 quartic {c['B3_quartic']}",
                "first plan's rule: " + ", ".join(f"{k}: {v}" for k, v in f["first_plan_rule"].items()))
    if cid == "C-11":
        return (", ".join(f"{k} {v['word']} ({g(v['exponent'], 9)})" for k, v in c["toys"].items())
                + f"; J^0.49 {c['J049']['word']}; (R5) {g(c['R5']['ok'])}", f"cubic toy read by the exponent alone: {f['cubic_alone']['word']}")
    if cid == "C-12":
        return ", ".join(f"{k} {v}" for k, v in c["words"].items()), f"fails {g(f['fails'])}"
    if cid == "C-13":
        return ", ".join(f"{k}: {' + '.join(v)}" for k, v in c["outcomes"].items()), f"fails {g(f['fails'])}"
    if cid == "C-14":
        return (f"minimum {g(c['minimum'][0], 6)}, saddle {g(c['saddle'][0], 6)}, zero direction found, metric diag "
                f"({g(c['chart_metric'][0][0], 6)}, {g(c['chart_metric'][1][1], 6)})"), f"tau dropped: smallest {g(f['tau_dropped'][0])}"
    if cid == "C-15":
        return (f"both sha256 at their pins; md5 {c['md5']}; {len(c['passages'])} passages at their places; PDF pages read the same: {g(c['pdf_ok'])}",
                f"fails {g(f['fails'])}")
    if cid == "C-16":
        return ("slopes " + ", ".join(f"N {r['N']} lam {r['lam']}: {g(r['slope'], 3)}" for r in c["rows"]),
                "frozen coupling slopes " + ", ".join(g(r["frozen_slope"], 2) for r in c["rows"]))
    if cid == "C-17":
        t = c["two_d"]
        return (f"w^2 {t['w2']}; tensor with H2 zero {g(t['A_with_H2_zero'])}, with H4 zero {g(t['A_with_H4_zero'])}; L with both zero {g(t['L_with_H4_zero'])}",
                f"3D tensor with H2 zero: {g(f['three_d']['A_with_H2_zero'])}")
    if cid == "C-18":
        return (f"threshold {g(c['threshold'], 10)}; orders " + ", ".join(f"{k}: {g(v, 3)}" for k, v in c["orders"].items()),
                f"threshold {g(f['threshold_factor_dropped'], 6)}")
    if cid == "C-19":
        return ("; ".join(f"lam {r['lam']}: {g(r['d_numeric'], 10)} against {g(r['d_closed'], 10)}, J/W {g(r['J_over_W'], 10)} ({r['closed_J_over_W']}), "
                          f"pinned {g(r['pinned'], 6)}, solver {', '.join(g(x, 3) for x in r['solver'])}" for r in c["rows"]),
                "difference at W^2 = 1e-20: " + ", ".join(g(r["fd_1e20"]) for r in c["rows"]) + "; I_c W: "
                + ", ".join(g(r["solver_with_I_c"], 4) for r in c["rows"]))
    if cid == "C-20":
        return f"toy commutator found {g(c['toy']['found'])}; (G4): {c['g4_velocity_gradient']}", f"fails {g(f['fails'])}"
    if cid == "C-21":
        return f"split error {g(c['split_error'])}, angle error {g(c['angle_error'])}", f"fails {g(f['fails'])}"
    return "", ""


def checks_rows(R):
    tries = R["summary_run"]["check_tries"]
    out = []
    for i in range(1, 22):
        cid = f"C-{i}"
        c = R["checks"][cid]
        t = tries[cid]
        known, fail = check_numbers(cid, c)
        hist = [dict(read=h["read"], met=h["met"], counted=h["counted"], final=h["final"]) for h in t["history"]]
        counted = sum(1 for h in hist if h["counted"])
        not_met = sum(1 for h in hist if h["counted"] and not h["met"])
        out.append(dict(id=cid, met=c["met"], known=c["known"], failing_input_fails=c["failing_input"]["fails"],
                        runs=t["runs"], tries_counted=counted, tries_not_met=not_met, history=hist,
                        bar=PLAN_CHECKS[cid][0], plan_failing_input=PLAN_CHECKS[cid][1], guards=GUARDS_TEXT[cid],
                        read_known=known, read_failing=fail,
                        record={k: v for k, v in c.items() if k not in ("identity", "read", "status")}))
    return out


# ============================================================================ the computed states
def states(R):
    U, E, M = R["U"], R["Emech"], R["Emf"]
    st = dict(U_least={}, U_five={}, Emech_global={}, Emf_branches={})
    for k, rows in U["least"].items():
        st["U_least"][k] = dict(
            charges=[r["J"] for r in rows], on_branch=[r["on_branch"] for r in rows],
            why=sorted(set(r.get("global_why") for r in rows)), kept_min=min(r["n_kept"] for r in rows),
            kept=[r["n_kept"] for r in rows], discarded=[r["discarded"] for r in rows],
            eigenvalue_on_axis=[r.get("eigenvalue_on_axis") for r in rows],
            E_minus_branch=[r["E_minus_branch"] for r in rows], resolution=[r.get("resolution") for r in rows])
    for term, rows in U["five"].items():
        st["U_five"][term] = [dict(J=r["J"], on_branch=r["on_branch"], why=r["why"], kept=r["n_kept"],
                                   discarded=r["discarded"], clock_E=r["clock_E"], below_by=r.get("below_by"),
                                   resolution=r["resolution"],
                                   lowest=dict(E=r["lowest"]["E"], eigenvalue_on_eL=r["lowest"]["eigenvalue_on_eL"],
                                               tilt=r["lowest"]["tilt"], is_clock=r["lowest"]["is_clock"]),
                                   starts=[dict(E=s["E"], eigenvalue_on_eL=s["eigenvalue_on_eL"], tilt=s["tilt"],
                                                is_clock=s["is_clock"], newton_step=s["newton_step"]) for s in r["starts"]])
                               for r in rows]
    for c in E["conditions"]:
        if "global_state" in (c.get("printed") or {}):
            st["Emech_global"][c["key"]] = dict(rows=c["printed"]["global_state"],
                                                B5={k: v for k, v in (c.get("B5") or {}).items() if k != "global_state"})
    for lam in ("lam=0.25", "lam=0.3"):
        for term in ("raw", "projected"):
            b = M["printed"][lam]["free"][term]["branches"]
            st["Emf_branches"][f"{lam}|{term}"] = dict(
                static_difference=b["static_difference"],
                orth_lower=sum(r["orth_lower"] for r in b["rows"]), ties=sum(r["tied"] for r in b["rows"]),
                n=len(b["rows"]),
                rows=[dict(J=r["J"], difference=r["difference"], leading=r["leading"], how=r["how"],
                           orth_lower=r["orth_lower"], W_along=r["along"]["W"], W_orth=r["orth"]["W"]) for r in b["rows"]])
    return st


def emf_numbers(R):
    M = R["Emf"]["printed"]
    out = {}
    for lam in ("lam=0.25", "lam=0.3"):
        for term in ("raw", "projected"):
            f = M[lam]["free"][term]
            st, d = f["static"], f["derivs"]
            ladder = [dict(W=r["W"], J=r["J"], mb2=r["mb2"], s=r["s"], split=r["split"],
                           d_mb2_from_ladder=(r["mb2"] - st["mb2"]) / r["W"] ** 2,
                           d_s_from_ladder=(r["s"] - st["s"]) / r["W"] ** 2) for r in f["finite"]]
            out[f"{lam}|{term}"] = dict(static=st, derivs=d, W_min=f["W_min"], W_top=f["W_top"], bound=f["bound"],
                                        ladder=ladder, tilt_coefficient=f["tilt_coefficient"], tilt_check=f["tilt_check"],
                                        family=f["family"]["family"])
        out[f"{lam}|pinned_order"] = M[lam]["pinned_order"]
        out[f"{lam}|grid_change"] = dict(met=M[lam]["grid_change"]["met"],
                                         worst_ratio=max(r["change"] / r["bar"] for r in M[lam]["grid_change"]["rows"]),
                                         n=len(M[lam]["grid_change"]["rows"]))
    pin = {c["key"]: c["printed"]["curvature"] for c in R["Emf"]["conditions"] if "pinned" in c["key"]}
    out["pinned_curvature"] = pin
    out["guard_events"] = dict(acted=R["Emf"]["guard_events"]["acted"], n=len(R["Emf"]["guard_events"]["events"]),
                               steps=sorted(set(e["step"] for e in R["Emf"]["guard_events"]["events"])),
                               where="Weight.solve, lam 0.3, raw term, the orthogonal branch",
                               rates={f"{w:.16g}": sum(1 for e in R["Emf"]["guard_events"]["events"] if f"W {w!r}" in e["where"] or f"W {w}" in e["where"])
                                      for w in sorted(set(float(e["where"].split("W ")[1].split(",")[0]) for e in R["Emf"]["guard_events"]["events"]))},
                               rule=R["Emf"]["guard_events"]["rule"])
    return out


def c8_strict(part):
    """C-8's grid half under the bar as section 10 words it: a tenth of the eighth significant digit of each number's
    scale (a branch difference: its leading form), with no floor from the guard; the record's bar beside"""
    out = dict(rows=[], misses=[], worst=None)
    import math
    for lam in ("lam=0.25", "lam=0.3"):
        lead = {}
        for term in ("raw", "projected"):
            for r in part["printed"][lam]["free"][term]["branches"]["rows"]:
                lead[f"{term}.branch_difference.{r['J']:.3e}"] = abs(r["leading"])
        for x in part["printed"][lam]["grid_change"]["rows"]:
            sc = lead.get(x["name"], abs(x["first"]))
            bar = 0.1 * 10.0 ** (math.floor(math.log10(sc)) - 7)
            ratio = x["change"] / bar
            row = dict(lam=lam[4:], name=x["name"], change=x["change"], strict_bar=bar, record_bar=x["bar"], ratio=ratio)
            out["rows"].append(row)
            if ratio > 1:
                out["misses"].append(row)
            if out["worst"] is None or ratio > out["worst"]["ratio"]:
                out["worst"] = row
    out["n"] = len(out["rows"])
    return out


def read2_grid_misses(R):
    out = []
    for lam in ("lam=0.25", "lam=0.3"):
        r2 = {r["name"]: r for r in R["read2_Emf"]["printed"][lam]["grid_change"]["rows"]}
        r3 = {r["name"]: r for r in R["Emf"]["printed"][lam]["grid_change"]["rows"]}
        for name, r in r2.items():
            if not r.get("ok", True):
                q = r3.get(name, {})
                out.append(dict(lam=lam[4:], name=name, read2=dict(first=r["first"], second=r["second"], change=r["change"], bar=r["bar"]),
                                read3=dict(first=q.get("first"), second=q.get("second"), change=q.get("change"), bar=q.get("bar"), ok=q.get("ok"))))
    return out


def parse_c16_diag(text):
    rows = []
    for ln in text.split("\n"):
        m = re.match(r"^(\d(?:\.\d+)?e[-+]\d+)\s+([\d.]+)\s+\[([^\]]*)\]\s+\[([^\]]*)\]", ln)
        if m:
            rows.append(dict(eps=float(m.group(1)), relative_phase_times_per_slow_time=float(m.group(2)),
                             difference=[float(x) for x in m.group(3).split()],
                             growth_of_1e_8_change=[float(x) for x in m.group(4).split()]))
    slopes = {}
    for ln in text.split("\n"):
        m = re.match(r"^slope over ([\d.e-]+)\.\.([\d.e-]+):\s*\[([^\]]*)\]", ln)
        if m:
            slopes[f"{m.group(1)} to {m.group(2)}"] = [float(x) for x in m.group(3).split()]
    return dict(fractions_of_slow_time=[0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0], rows=rows, slopes=slopes,
                status="outside the record: a test made after C-16 was read, with no word; N = 27, lam = 0.25, seed 71312",
                note="the difference row printed at two decimals in the test's own output")


# ============================================================================ the equation-to-code map
CODE_MAP = [
    ("(E1)", "the chart, the potential, the static vacuum", "m5_71_3_uniform.py", ["chart_Q", "V_num", "vacuum_S0"]),
    ("(F5), raw", "the inertia about e_L of a general Q", "m5_71_3_uniform.py", ["I_raw"]),
    ("(G2), moving plane", "the projected inertia, the projector from Q's own long axis", "m5_71_3_uniform.py", ["I_proj_moving"]),
    ("(G2), fixed plane", "the projected inertia, the projector fixed orthogonal to e_L (printed)", "m5_71_3_uniform.py", ["I_proj_fixed"]),
    ("(E2), E_J", "the energy at fixed charge on the chart and on five components", "m5_71_3_uniform.py", ["ChartEJ.E", "E5_mp"]),
    ("the clock branch", "M5.71.1's frozen path at 50 digits", "m5_71_3_uniform.py", ["clock_frozen"]),
    ("U4, the global least", "the least on the chart and on five components, the global reading", "m5_71_3_uniform.py", ["least_on_chart", "global_five", "read_global"]),
    ("(Ua), the Hessian", "the exact Hessian, its leading form, central differences", "m5_71_3_uniform.py", ["hess_definition", "hess_claimed", "hessian_leading", "hessian_numeric"]),
    ("B2's family on U", "rigid turns about e_L at every split", "m5_71_3_uniform.py", ["b2_family"]),
    ("section 9", "the brackets of the oscillator's tensor (C-17)", "m5_71_3_uniform.py", ["sec9_brackets"]),
    ("(F8), (G3)", "the entity, its inertia form, the moments", "m5_71_3_entities.py", ["body_T", "inertia_G3", "moments_raw", "moments_proj"]),
    ("(G4)", "the lattice, the coupling, the torques", "m5_71_3_entities.py", ["cubic_pairs", "coupling_energy", "torques"]),
    ("(G4), dynamics", "the coupled integrator, pinned and free (C-5)", "m5_71_3_entities.py", ["Coupled"]),
    ("(G5)", "the identity, symbolic and numerical", "m5_71_3_entities.py", ["steps_Da"]),
    ("(G6), (Dd)", "the mean over a turn, the slow equations, C-16's compare", "m5_71_3_entities.py", ["averaged_pair", "Slow", "compare_slow"]),
    ("(G7)", "the bond's series, the plane waves, the built coefficient", "m5_71_3_entities.py", ["steps_Dc", "plane_wave_energy", "extract_a2", "g7_coefficient", "gradient_coefficient"]),
    ("R-curv, R-kin on E", "the structural readers", "m5_71_3_entities.py", ["structural_read", "commutator_test", "g4_bond_terms"]),
    ("(F9), B1 to B3 on E-mech", "the selected state, the averaged tensor, the conditions", "m5_71_3_entities.py", ["selected_state", "bar_tensor", "emech_conditions", "split_curvature"]),
    ("(G8)", "the weight, its solution, its averages", "m5_71_3_meanfield.py", ["Weight", "Weight.solve", "Weight.stats"]),
    ("(G8), fixed charge", "the solver, the charge part from the changes (section 17)", "m5_71_3_meanfield.py", ["fixed_charge", "changes_charge_part", "fixed_field_charge_part"]),
    ("(E10)", "lam_c and the minor curvature at zero rate", "m5_71_3_meanfield.py", ["lambda_c"]),
    ("the response at zero rate", "the covariances and the linear solve", "m5_71_3_meanfield.py", ["derivs_zero_rate", "closed_form_c19"]),
    ("the curvature bound", "the resolution bound, the ladder (section 16, point 3)", "m5_71_3_meanfield.py", ["rate_bound", "finite_rates", "ladder_bound"]),
    ("B5 on E-mf", "the two branches, the tilt coefficient as a quadratic form, its check", "m5_71_3_meanfield.py", ["branches", "tilt_coefficient", "tilt_check"]),
    ("B2 on E-mf", "the held minor orders", "m5_71_3_meanfield.py", ["held_family"]),
    ("pinned E-mf (C-18)", "the threshold, the curvature, the order", "m5_71_3_meanfield.py", ["pinned_threshold", "pinned_curvature", "pinned_order"]),
    ("V of (E1) on E-mf", "the Landau quartic about Q = 0", "m5_71_3_meanfield.py", ["iso_cumulants", "landau_expansion", "landau_claimed", "landau_at_state"]),
    ("the law (C-11)", "the law rule", "m5_71_3_readers.py", ["law_rule"]),
    ("(F9) (C-21)", "the block average", "m5_71_3_readers.py", ["block_average"]),
    ("section 4 (C-10)", "the readers of B1 to B5", "m5_71_3_readers.py", ["read_B1", "read_B2", "read_B3", "read_B5"]),
    ("section 5 (C-12)", "the comparison reader", "m5_71_3_readers.py", ["read_term", "expansion_from_energy"]),
    ("section 6 (C-13)", "the count reader", "m5_71_3_readers.py", ["read_count"]),
    ("section 14's routes", "the step lists, frozen as data", "m5_71_3_readers.py", ["ROUTES", "route_status"]),
    ("the words", "the one function of the result files", "m5_71_3_readers.py", ["words_from_files", "GUARDS", "claim_of"]),
    ("section 10", "the checks", "m5_71_3_controls.py", ["c_1", "c_16", "c_21"]),
    ("section 11", "the driver: freeze, tries, parts, reads", "m5_71_3_run.py", ["freeze", "run_checks", "run_sequence", "compare_reads"]),
]


def def_lines(script):
    tree = ast.parse((HERE / script).read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = (node.lineno, node.end_lineno)
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        out[f"{node.name}.{sub.name}"] = (sub.lineno, sub.end_lineno)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = (node.lineno, node.end_lineno)
    return out


def code_map():
    cache, rows = {}, []
    for eq, what, script, names in CODE_MAP:
        d = cache.setdefault(script, def_lines(script))
        links = []
        for n in names:
            a, b = d[n]
            links.append(dict(name=n, lines=[a, b], link=f"../scripts/{script}#L{a}-L{b}"))
        rows.append(dict(equation=eq, what=what, script=script, functions=links))
    return rows


# ============================================================================ the summary
def no_law_numbers(R):
    """section 6: a member that does not give the law has its split and rate at fixed charge printed beside the field's"""
    law = {}
    for part in ("U", "Emech", "Emf"):
        for c in R[part]["conditions"]:
            if c.get("law") and "splits" in c["law"]:
                law[c["key"]] = c["law"]
    field = law["U-pin|raw"]
    out = []
    for key in sorted(k for k in law if not k.startswith("U")):
        L = law[key]
        for J in (1e-3,):
            i = L["Js"].index(J)
            j = field["Js"].index(J)
            out.append(dict(key=key, J=J, split=L["splits"][i], rate=L["rates"][i],
                            field_split=field["splits"][j], field_rate=field["rates"][j]))
    return out


def plan_numbers(R):
    E, U = R["Emech"]["printed"], R["U"]["printed"]
    return {
        "section_2": dict(lams=[0.25, 0.3], lam_c_free_mean_field=0.31394, pinned_threshold=0.3464,
                          chart_vacua=["(1, 0)", "(-1/2, 3/2)", "(-1/2, -3/2)"],
                          normalization="Q_chart = (3/2) T; quadratic invariants x 9/4, their coefficients x 4/9"),
        "section_3": dict(eps_bound=1e-2, c16_eps=[1e-4, 3e-4, 1e-3], resolution_bound=1e-6, quadrature_resolution=1e-12,
                          grids=[56, 80], L_range=[16, 1024], gradient_record=E["lam=0.25"]["gradient"],
                          gradient_record_lam_0p3=E["lam=0.3"]["gradient"], g7_against_built=E["g7_against_built"],
                          averaged_pair_tilt_0p3={"0.25": E["lam=0.25"]["averaged_pair_tilt_0p3"], "0.3": E["lam=0.3"]["averaged_pair_tilt_0p3"],
                                                  "status": "the mean of T_k : T_l over one turn, long axes at 0.3 rad; (Dd) not validated (C-16 not met)"}),
        "section_6": dict(w=7.24e-4, c2_MeV_fm=7.1618e-3, length_unit_fm=0.2495, V_dd_chart=U["Vdd"]),
        "section_7": {lam: dict(moments_raw=E[f"lam={lam}"]["moments_raw"], moments_proj=E[f"lam={lam}"]["moments_proj"],
                                triangle_defect=E[f"lam={lam}"]["triangle_defect"],
                                rotor_over_clock_energy=E[f"lam={lam}"]["rotor_over_clock_energy"])
                      for lam in ("0.25", "0.3")} | {"plan_at_0.25": "25/8, 9/8, 1/2; projected 0, 0, 1/2; ratio 6.25",
                                                       "tilt_inertia_record": U["tilt_inertia"],
                                                       "tilt_inertia_plan_P10": {"0.0": [0.0100, 0.0100, 0.0100], "0.2": [0.1044, 0.0096, 0.0247], "0.5": [0.5599, 0.0077, 0.1877]}},
        "section_8": R["summary_run"]["section_8"],
        "section_9": R["summary_run"]["section_9"],
    }


def build_summary(R, plots):
    W = R["words"]
    wrows = word_rows(R)
    trows = term_rows(R)
    count = {k: dict(run_per_input={i: x.get("word") for i, x in v.get("per_input", {}).items()} if "per_input" in v else v.get("inputs"),
                     relations={i: x.get("relation") for i, x in v.get("per_input", {}).items() if x.get("relation")},
                     notes={i: x.get("note") for i, x in v.get("per_input", {}).items() if x.get("note")},
                     outcomes=v.get("outcomes") or [v.get("printed")], removed=v.get("removed"),
                     printed_when_no_law=v.get("printed_when_no_law"), guards=v.get("guards"),
                     expected="the reference" if k == "U" else "DOES NOT GIVE THE LAW",
                     read_2=R["read2_words"]["words"]["count"].get(k, {}).get("outcomes"))
             for k, v in W["beside"]["count"].items()}
    for k, c in count.items():
        c["run_outcomes"] = c["outcomes"]
        c["per_input"] = dict(c["run_per_input"]) if isinstance(c["run_per_input"], dict) else c["run_per_input"]
        if k.startswith("E-mf") and "|review|" in k:
            for i in ("A", "B", "C"):
                c["per_input"][i] = "NOT DECIDED"
            c["outcomes"] = ["NOT DECIDED"]
            c["withheld_by_the_page"] = dict(clause=OUTCOME_CLAUSE, rests_on="E-mf|V(E1), printed with no word: " + PAGE_WITHHELD["E-mf|V(E1)"],
                                             note="the coefficients A, B, C belong to free axes; no expansion was made for pinned axes, and the run's count had reused them")
    routes = {}
    for part in ("U", "Emech", "Emf"):
        for claim, rr in R[part]["routes"].items():
            routes[claim] = dict(closed_in_words=W["words"]["routes"][claim]["closed"],
                                 not_closed=W["words"]["routes"][claim]["not_closed"],
                                 steps=[{k: v for k, v in s.items() if k not in ("numbers",)} for s in rr["steps"]])
    cmp23 = compare_items(R["items"][2], R["items"][3])
    cmp12 = compare_items(R["items"][1], R["items"][2])
    tallies = dict(
        conditions=dict(total=len(wrows), with_expected=sum(1 for r in wrows if r["expected"]),
                        as_expected=sum(1 for r in wrows if r["as_expected"]),
                        differing=[r["key"] + " " + r["item"] for r in wrows if r["expected"] and not r["as_expected"]]),
        comparison=dict(entries=len(trows), words=sum(1 for r in trows if r["word"]),
                        printed_no_word=sum(1 for r in trows if not r["word"]),
                        with_expected=sum(1 for r in trows if r["word"] and r["expected"]),
                        as_expected=sum(1 for r in trows if r["as_expected"]),
                        differing=[r["key"] for r in trows if r["word"] and r["expected"] and not r["as_expected"]]),
        count=dict(total=sum(1 for k in count if k != "U"),
                   given=sum(1 for k, v in count.items() if k != "U" and v["outcomes"] != ["NOT DECIDED"]),
                   withheld=sum(1 for k, v in count.items() if k != "U" and v["outcomes"] == ["NOT DECIDED"]),
                   as_expected=sum(1 for k, v in count.items() if k != "U" and v["outcomes"] == [v["expected"]])),
        run_function=dict(comparison_words=sum(1 for r in trows if r["run_word"]),
                          outcomes_given=sum(1 for k, v in count.items() if k != "U"),
                          note="the run's word function gave REPRODUCES on V of (E1) on E-mf and DOES NOT GIVE THE LAW on the four outcomes the page withholds"))
    man = R["manifests"]
    S = dict(
        task="M5.71.3", read_of_record=R["read"], identity=W["identity"], status=W["status"],
        written_by="m5_71_3_report.py (a reader written after the words, outside the frozen set; it decides no word)",
        report_script_sha256=sha256(Path(__file__)),
        pins=dict(review_md5=R["summary_run"]["review_md5"], review="the review 'Superfluid liquid crystals', version 2.0 (Zenodo record 25208823)",
                  m5_71_1_ldg=R["summary_run"]["scripts"]["m5_71_1_ldg.py"], m5_71_1_maier_saupe=R["summary_run"]["scripts"]["m5_71_1_maier_saupe.py"]),
        frozen_sets={f"read_{i + 1}": man[n] for i, n in enumerate(("scripts_frozen_7f7627e46aef", "scripts_frozen_1e01fc247af8", "scripts_frozen"))},
        tracked_scripts_equal_frozen={s: sha256(HERE / s) == man["scripts_frozen"]["files"][s] for s in SCRIPTS},
        held_readings=R["summary_run"]["held"], plan_data_hash=R["summary_run"]["plan_data"],
        amendments=dict(
            amendment_1=dict(section="16", when="2026-12-17, with the user's go, before the freeze of the scripts",
                             points=["B5's tilt clause on U-chart read from U-five's Hessian at the same clock point, same term",
                                     "route (Hc) gains the tilt curvature of the fixed-charge potential (leading order in J) and the held minor orders of B2",
                                     "the curvature bound: below the smallest rate above the resolution bound by the expansion; from it to the rate of J = 1e-3 read directly on a ladder of at least 12 rates"]),
            amendment_2=dict(section="17", when="2026-12-17, with the user's go, after the words of the second read",
                             points=["the tilt coefficient as a quadratic form in the axis, no finite difference",
                                     "the charge part of the two branches written in the changes of the field and of the rate, no subtraction of large numbers",
                                     "the driver's compare of the reads after the read is saved"],
                             unchanged="the bar of C-8 and its eight digits; every other bar, word rule, member, reading, seed and size")),
        reads={
            "1": dict(identity=man["scripts_frozen_7f7627e46aef"]["identity"], ended=f"a code fault in part E-mf ({R['read1_fault']}) before any word",
                      checks_not_met=["C-3", "C-16"], words=None),
            "2": dict(identity=man["scripts_frozen_1e01fc247af8"]["identity"], ended="ALL_DONE, words read",
                      checks_not_met=["C-16 (the check file)", "C-8 (its grid half in part E-mf: 3 of 124 numbers under the bar as worded, 2 under the bar the guard had raised)"], try_changes=R["try_changes"]),
            "3": dict(identity=W["identity"], ended="ALL_DONE, the record", checks_not_met=["C-16"])},
        compares={"1_2": dict(compared=R["compare_12"]["compared"], n_differences=R["compare_12"]["n_differences"],
                              differences=R["compare_12"]["differences"], reader_per_file=cmp12["per_file"],
                              only_in_the_later_read=cmp12["only_in_the_later_read"], scope=cmp12["note"]),
                  "1_3": dict(compared=R["compare_13"]["compared"], n_differences=R["compare_13"]["n_differences"]),
                  "2_3": dict(compared=R["compare_23"]["compared"], n_differences=R["compare_23"]["n_differences"],
                              reader_compared=cmp23["compared"], reader_n_differences=cmp23["n_differences"],
                              reader_per_file=cmp23["per_file"], only_in_the_later_read=cmp23["only_in_the_later_read"],
                              scope=cmp23["note"])},
        read_2_words_differing=[dict(key=r["key"], item=r["item"], read_2=r["read_2_word"], read_3=r["word"]) for r in wrows if r["amendment_2"]],
        read_2_count_differing={k: dict(read_2=v["read_2"], read_3=v["run_outcomes"], page=v["outcomes"]) for k, v in count.items()
                                if v["read_2"] and not (v["read_2"] == v["run_outcomes"] == v["outcomes"])},
        read_2_grid_misses=read2_grid_misses(R),
        c8_bar_as_worded={"read_2": {k: v for k, v in c8_strict(R["read2_Emf"]).items() if k != "rows"},
                          "read_3": c8_strict(R["Emf"]),
                          "note": "the record's bar at lam = 0.30 was raised to the guard's step 1.6e-15 (a defect of the guard); this is the bar as section 10 words it"},
        M5_71_2_default_inertia=M5_71_2_DEFAULT_INERTIA,
        pinned_curvature_along_the_split={lam: (0.12 / float(lam) ** 2 - 1) / 2 for lam in ("0.25", "0.3")},
        checks=checks_rows(R),
        checks_not_met=[c for c, m in W["words"]["checks_met"].items() if not m],
        c16_outside_record=parse_c16_diag(R["c16_diag"]),
        words=dict(tallies=tallies, conditions=wrows, comparison=trows, count=count, routes=routes),
        V_E1_on_Emf=v_e1_numbers(R),
        no_law_numbers=no_law_numbers(R),
        states=states(R),
        U_hessians=R["U"]["hessians"], U_hessian_deviation=R["U"]["deviation"],
        U_five_leading={c["key"]: c["printed"]["leading"] for c in R["U"]["conditions"] if c["key"].startswith("U-five")},
        Emf=emf_numbers(R),
        plan_numbers=plan_numbers(R),
        c15_pdf=R["c15_pdf"],
        deviations=[dict(plan=a, reading=b, direction=c) for a, b, c in DEVIATIONS],
        code_map=code_map(),
        plots=plots,
        datasets=dict(result_files="local, under research/checkpoints/m5_71_3/run/ (read_1/, read_2/, read_3/, the compares); nothing heavy written",
                      regenerate=["python3 -I m5_71_3_run.py --freeze", "python3 -I <run folder>/scripts_frozen/m5_71_3_run.py --run",
                                  "python3 -I m5_71_3_report.py --summary ../data/m5_71_3_summary.json --plots ../plots --tables <run folder>/m5_71_3_tables.md"]),
    )
    return S


# ============================================================================ the plots
SHORT = {"MET BY A STATED PIN": "MET BY A\nSTATED PIN", "FIXED AT EVERY CHARGE": "FIXED AT\nEVERY CHARGE",
         "ZERO AT EVERY CHARGE": "ZERO AT\nEVERY CHARGE", "NOT READ": "NOT READ", "THE LAW": "THE LAW"}
FILL = {"MET": COLORS[1], "THE LAW": COLORS[1], "MET BY A STATED PIN": COLORS[0], "LACKS": COLORS[2],
        "FIXED AT EVERY CHARGE": COLORS[2], "ZERO AT EVERY CHARGE": COLORS[2], "NOT READ": "#d0d7de"}


def plot_conditions(S, path):
    rows_def = [("U-pin|raw", "U-pin, raw"), ("U-pin|projected", "U-pin, projected"), ("U-chart|raw", "U-chart, raw"),
                ("U-chart|projected", "U-chart, projected"), ("U-five|raw", "U-five, raw"), ("U-five|projected", "U-five, projected"),
                ("U|R-kin", "U under R-kin"), ("E-mech pinned|raw|s2", "E-mech pinned, raw (s2)"),
                ("E-mech free|raw|s2", "E-mech free, raw (s2)"), ("E-mech free|projected|s2", "E-mech free, projected (s2)"),
                ("E-mech free|raw|s1", "E-mech, pinned or free (s1)"),
                ("E-mf pinned|raw", "E-mf pinned, raw"), ("E-mf free|raw", "E-mf free, raw"), ("E-mf free|projected", "E-mf free, projected")]
    items = ["B1", "B2", "B3", "B4", "B5", "law"]
    words = {}
    for r in S["words"]["conditions"]:
        words.setdefault((r["key"].split("|lam=")[0], r["item"]), set()).add(r["word"])
    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1, 1], wspace=0.32, hspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    for i, (k, lab) in enumerate(rows_def):
        for j, it in enumerate(items):
            ws = words.get((k, it))
            if not ws:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="#d0d7de", lw=0.6))
                ax.text(j + 0.5, i + 0.5, "not read\nhere", ha="center", va="center", fontsize=6.5, color=MUTED)
                continue
            w = sorted(ws)[0] if len(ws) == 1 else " / ".join(sorted(ws))
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=FILL.get(w, "#d0d7de"), alpha=0.35, edgecolor="white", lw=2))
            ax.text(j + 0.5, i + 0.5, SHORT.get(w, w), ha="center", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, len(items))
    ax.set_ylim(len(rows_def), 0)
    ax.set_xticks([j + 0.5 for j in range(len(items))], ["B1", "B2", "B3", "B4", "B5", "The Law"], color=INK)
    ax.set_yticks([i + 0.5 for i in range(len(rows_def))], [lab for _, lab in rows_def], color=INK, fontsize=8.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("(a) Conditions And The Law: Words Of The Record (Both Values Of Lambda Read Alike)", fontsize=9.5, color=INK, pad=26, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=FILL[k], alpha=0.35) for k in ("MET", "MET BY A STATED PIN", "LACKS", "NOT READ")]
    ax.legend(handles, ["MET, THE LAW", "MET BY A STATED PIN", "LACKS, FIXED / ZERO AT EVERY CHARGE", "NOT READ"],
              loc="upper center", bbox_to_anchor=(0.45, -0.01), ncol=2, fontsize=7.5, frameon=False, labelcolor=INK)
    H = S["U_hessians"]
    for pos, term, title in ((gs[0, 1], "raw", "(b) U-Five, Raw Term: Tilt Curvatures At The Clock Point"),
                             (gs[1, 1], "projected", "(c) U-Five, Projected Term (Moving Plane): Tilt Curvatures")):
        a = fig.add_subplot(pos)
        Js = [h["J"] for h in H[term]]
        t1 = [h["tilt_eig"][0] for h in H[term]]
        t2 = [h["tilt_eig"][1] for h in H[term]]
        a.plot(Js, t1, "o", ms=7, color=COLORS[0], label="tilt curvature, first", zorder=3)
        a.plot(Js, t2, "s", ms=6, mfc="none", mew=1.4, color=COLORS[1], label="tilt curvature, second", zorder=3)
        a.set_xscale("log")
        if term == "raw":
            a.axhline(-0.375, color=COLORS[3], lw=1.2, ls="--", label="leading form -3/8")
            a.axhline(0, color=MUTED, lw=0.6)
            a.set_ylim(-0.45, 0.08)
        else:
            import numpy as np
            xs = np.logspace(-6.3, -1.7, 50)
            a.plot(xs, (6 ** 0.5) / 18 * xs, color=COLORS[3], lw=1.2, ls="--", label="leading form sqrt(6) J / 18")
            a.set_yscale("log")
        a.set_xlabel("charge J (units of the chart)", color=INK, fontsize=8.5)
        a.set_ylabel("tilt curvature of E_J (orthonormal coordinates)", color=INK, fontsize=8.5)
        a.set_title(title, fontsize=9, color=INK, loc="left")
        a.tick_params(colors=INK, labelsize=8)
        a.grid(True, color="#eaeef2", lw=0.6)
        a.legend(fontsize=7.5, frameon=False, labelcolor=INK, loc="upper right" if term == "raw" else "upper left")
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_meanfield(S, path):
    E = S["Emf"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    series = [("lam=0.25|raw", "lam 0.25, raw"), ("lam=0.25|projected", "lam 0.25, projected"),
              ("lam=0.3|raw", "lam 0.30, raw"), ("lam=0.3|projected", "lam 0.30, projected")]
    for ax, (fld, dfld, ylab, title) in zip(axes, (
            ("d_mb2_from_ladder", "d_mb2", "(m_b^2(W) - m_b^2(0)) / W^2", "(a) Minor Curvature: Response To The Rate, Free Axes"),
            ("d_s_from_ladder", "d_s", "(s(W) - s(0)) / W^2", "(b) Long-Axis Order: Response To The Rate, Free Axes"))):
        for c, (k, lab) in zip(COLORS, series):
            L = E[k]["ladder"]
            ax.plot([r["W"] for r in L], [r[fld] for r in L], "o", ms=5, color=c, label=f"{lab}: ladder of 12 rates")
            ax.axhline(E[k]["derivs"][dfld], color=c, lw=1.0, ls="--")
        ax.axhline(0, color=MUTED, lw=1.0, ls=":", label="pinned axes, both lam: zero at every rate (r = 8 lam^2)")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([3e-4, 5e-4, 1e-3, 2e-3], ["3e-4", "5e-4", "1e-3", "2e-3"])
        ax.set_xlabel("rate W (units U = 1, k_B T / U = 0.12)", color=INK, fontsize=8.5)
        ax.set_ylabel(ylab, color=INK, fontsize=8.5)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.tick_params(colors=INK, labelsize=8)
        ax.grid(True, color="#eaeef2", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, lab = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], color=MUTED, ls="--", lw=1.0))
    lab.append("dashed, same color: the derivative at zero rate")
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=7.5, frameon=False, labelcolor=INK, bbox_to_anchor=(0.5, -0.1))
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ============================================================================ the page's tables
def tables_md(S):
    T = {}
    # the code map
    T["code_map"] = md_table(["Equation", "What", "Function And Lines"],
                             [[r["equation"], r["what"],
                               f"`{r['script']}`: " + ", ".join(f"[`{f['name']}`]({f['link']})" for f in r["functions"])]
                              for r in S["code_map"]])
    # the conditions, raw and projected side by side
    by = {}
    for r in S["words"]["conditions"]:
        k = (r["variant"], r["reading"] or "", r["item"])
        by.setdefault(k, {}).setdefault(r["term"], []).append(r)
    order = [("U-pin", ""), ("U-chart", ""), ("U-five", ""), ("U", ""), ("E-mech pinned", "s2"), ("E-mech pinned", "s1"),
             ("E-mech free", "s2"), ("E-mech free", "s1"), ("E-mf pinned", ""), ("E-mf free", "")]
    rows = []
    for var, rd in order:
        for item in ("B1", "B2", "B3", "B4", "B5", "law"):
            d = by.get((var, rd, item))
            if not d:
                continue

            def wd(term):
                rs = d.get(term)
                if not rs:
                    return "not read"
                ws = sorted(set(x["word"] for x in rs))
                return ws[0] if len(ws) == 1 else "; ".join(f"lam {x['lam']}: {x['word']}" for x in rs)

            def ex(term):
                rs = d.get(term)
                if not rs:
                    return ""
                es = sorted(set(str(x["expected"]) for x in rs))
                ok = all(x["as_expected"] for x in rs)
                return f"{es[0]} ({'as expected' if ok else 'DIFFERS FROM IT'})"

            def nums(term):
                rs = d.get(term)
                if not rs:
                    return ""
                ns = []
                for x in rs:
                    s = x["numbers"]
                    ns.append(s if x["lam"] is None else f"lam {x['lam']}: {s}")
                uniq = []
                for s in ns:
                    core = s.split(": ", 1)[1] if s.startswith("lam ") else s
                    if core not in [u.split(": ", 1)[1] if u.startswith("lam ") else u for u in uniq]:
                        uniq.append(s)
                if len(uniq) == 1 and uniq[0].startswith("lam "):
                    uniq = [uniq[0].split(": ", 1)[1] + " (both lam)"]
                return "<br>".join(uniq)

            terms = [t for t in ("raw", "projected", "R-kin") if t in d]
            first = d[terms[0]][0]
            amend = []
            if first["amendment_1"]:
                amend.append(f"amendment 1, point {first['amendment_1'][-1]}")
            if any(x["amendment_2"] for t in terms for x in d[t]):
                amend.append("amendment 2 (read 2: no word)")
            name = var + (f" ({rd})" if rd else "") + (" under R-kin" if "R-kin" in d else "")
            rows.append([name, item if item != "law" else "the law",
                         wd("raw") if "raw" in d else wd("R-kin"), wd("projected") if var not in ("U",) else "",
                         " / ".join(ex(t) for t in terms),
                         (nums(terms[0]) + " (both terms)" if len(terms) > 1 and len(set(nums(t) for t in terms)) == 1
                          else " ; ".join(f"{t}: {nums(t)}" if len(terms) > 1 else nums(t) for t in terms)),
                         first["rests_on"] + ("; " + ", ".join(amend) if amend else "")])
    T["conditions"] = md_table(["Member, Variant", "Item", "Raw Term", "Projected Term", "Expected (Section 14)",
                                "Numbers Behind The Word", "Rests On"], rows)
    # global states
    rows = []
    for k, v in S["states"]["U_least"].items():
        disc = sum(sum(x.values()) for x in v["discarded"])
        rows.append([k.replace("|", ", "), "17 charges, 1e-10 to 1e-3", f"{v['kept_min']} to 20 of 20", disc,
                     "the clock at every charge" if all(v["on_branch"]) else "a state about another axis at every charge (the rotor)",
                     g(v["eigenvalue_on_axis"][0], 6),
                     "0 (the clock)" if all(v["on_branch"]) else f"below the branch by {g(-v['E_minus_branch'][0])} at J = 1e-10, {g(-v['E_minus_branch'][-1])} at 1e-3"])
    for term, rs in S["states"]["U_five"].items():
        for r in rs:
            disc = sum(r["discarded"].values())
            rows.append([f"U-five, {term}", f"J = {r['J']:g}", f"{r['kept']} of 20", disc,
                         "the clock" if r["on_branch"] else "the rotor (another axis)", g(r["lowest"]["eigenvalue_on_eL"], 6),
                         "0 (the clock)" if r["on_branch"] else f"below the clock by {g(r['below_by'])} (resolution {g(r['resolution'])})"])
    for k, v in S["states"]["Emech_global"].items():
        if "|s2|" not in k or "pinned" in k:
            continue
        r0 = v["rows"][0]
        rows.append([k.replace("|", ", "), "J = 1e-6, 1e-3, 1", "closed forms", 0,
                     "the clock (B5 read on the branch)" if v["B5"].get("global_on_branch") else ("the pin" if v["B5"].get("pinned") else "the rotor about a"),
                     "", ("the rotor's kinetic energy / the branch's " + g(1 / r0["ratio"], 4) + " (raw moments)")
                     + ("; printed under this key, the B5 record reads the projected term on the branch" if "projected" in k else "")])
    for k, v in S["states"]["Emf_branches"].items():
        r4 = [r for r in v["rows"] if r["J"] == 1e-4][0]
        rows.append([f"E-mf free, {k.replace('lam=', 'lam ').replace('|', ', ')}", "17 charges", "the solver and the changes", 0,
                     (f"director orthogonal to e_L lower at {v['orth_lower']} of {v['n']} charges" if v["orth_lower"]
                      else f"director along e_L lower at {v['n'] - v['ties']} of {v['n']} charges") + f", ties {v['ties']}",
                     "", f"orthogonal minus along at J = 1e-4: {g(r4['difference'])} (leading form {g(r4['leading'])})"])
    T["global"] = md_table(["Variant", "Charges", "Starts Kept", "Discarded", "The Global Least", "Eigenvalue On e_L", "Energy Against The Branch"], rows)
    # U-five Hessians
    rows = []
    for term in ("raw", "projected"):
        for h, dv in zip(S["U_hessians"][term], S["U_hessian_deviation"][term]):
            rows.append([term, f"{h['J']:g}", g(h["clock"]["d"], 6), g(h["clock"]["W"], 7), ", ".join(g(x, 6) for x in h["tilt_eig"]),
                         g(h["phase_entry"]), g(dv["fd_against_exact"])])
    T["hessians"] = md_table(["Term", "J", "Clock Split", "Clock Rate", "Tilt Curvatures", "Phase Entry", "Differences Against Exact"], rows)
    lead = S["U_five_leading"]
    T["leading"] = md_table(["Term", "Leading Diagonal (S, Split, Phase, Tilt, Tilt)"], [[k.split("|")[1], ", ".join(tex(x) for x in v)] for k, v in lead.items()])
    ti = S["plan_numbers"]["section_7"]
    T["tilt_inertia"] = md_table(["Tilt (rad)", "Raw", "Projected, Moving Plane", "Projected, Fixed Plane", "Plan Time (P10)"],
                                 [[k, g(v["raw"], 4), g(v["moving"], 4), g(v["fixed"], 4), ", ".join(g(x, 4) for x in ti["tilt_inertia_plan_P10"][k])]
                                  for k, v in ti["tilt_inertia_record"].items()])
    # E-mf response, bound, tilt
    rows = []
    for k in ("lam=0.25|raw", "lam=0.25|projected", "lam=0.3|raw", "lam=0.3|projected"):
        v = S["Emf"][k]
        d, b, tc = v["derivs"], v["bound"], v["tilt_coefficient"]
        rows.append([k.replace("lam=", "lam ").replace("|", ", "), g(v["static"]["mb2"], 10), g(v["static"]["s"], 10),
                     g(d["J_over_W_zero"], 10), g(d["d_mb2"], 6), g(d["d_s"], 6), g(d["d_split"]),
                     f"{g(b['W_min'])} to {g(b['W_top'])}; least {g(b['ladder_min'], 10)}", g(tc["c"], 8)])
    T["emf"] = md_table(["Lam, Term", "m_b^2 Of (E10) At W = 0", "s At W = 0", "J / W At Zero Rate", "d m_b^2 / d W^2", "d s / d W^2",
                         "d Split / d W^2", "Ladder (12 Rates), Least m_b^2", "Tilt Coefficient c"], rows)
    rows = []
    for k in ("lam=0.25|raw", "lam=0.25|projected", "lam=0.3|raw", "lam=0.3|projected"):
        for r in S["Emf"][k]["tilt_check"]["rows"]:
            rows.append([k.replace("lam=", "lam ").replace("|", ", "), g(r["phi"]), g(r["J"]), g(r["dA"], 6), g(r["leading"], 6),
                         g(r["deviation"], 3), g(r["bar"], 3)])
    T["tilt_check"] = md_table(["Lam, Term", "Tilt (rad)", "J", "Potential Difference", "Leading Form", "Relative Deviation", "Bar"], rows)
    # terms
    rows = []
    beside = {"E-mech|R-can": "beside: the block average's (1/2) tr of the rate squared is 4 lam^2 c_theta^2 W^2 against 4 lam^2 W^2 per entity; the incoherent part 4 lam^2 (1 - c_theta^2) W^2",
              "E-mech|gradient": "on coherent textures (entity normalization)",
              "E-mf|gradient": "its numerical side is E-mech's, with Q in place of T: a link, (Hd)",
              "E-mf|V(E1)": "the run's word function gave REPRODUCES; the page withholds it (section 11): coefficients below, free axes only"}
    for r in S["words"]["comparison"]:
        if r["word"]:
            w = r["word"]
        elif r["run_word"]:
            w = "printed, no word"
        else:
            w = f"printed: {r['printed']}"
        if r["expected"]:
            e = f"{r['expected']} ({'as expected' if r['as_expected'] else 'DIFFERS FROM IT'})"
        else:
            e = f"no word (the cell reads: {r['section_14_cell']})"
        ce = r["coefficient_entity"]
        rows.append([r["member"], r["term"], w, e, r["order"] or "",
                     tex(ce) if ce else ("A/2, -B/3, C/4: below" if r["term"] == "V(E1)" and r["run_word"] == "REPRODUCES" else ""),
                     tex(r["coefficient_chart"]) if r["coefficient_chart"] else "",
                     "; ".join(x for x in (r["why"] or "", beside.get(r["key"], "")) if x), ", ".join(r["guards"] or [])])
    T["terms"] = md_table(["Member", "Term", "Word", "Expected (Section 14)", "Order", "Coefficient (Entity)", "Coefficient (Chart)",
                           "Why, And What Is Printed Beside", "Guards"], rows)
    v = S["V_E1_on_Emf"]["values"]
    T["v_e1"] = md_table(["Lam", "A", "B", "C", "Chart: A, B, C", "At The State: Exact, Quartic, Beyond", "Norm Of Q There"],
                         [[lam, g(x["A"], 6), g(x["B"], 6), g(x["C"], 6), ", ".join(g(x["chart"][c], 5) for c in "ABC"),
                           ", ".join(g(x["at_state"][f], 5) for f in ("F_exact", "F_quartic", "beyond_quartic")), g(x["at_state"]["Q_norm"], 5)]
                          for lam, x in v.items()])
    # count
    rows = []
    for k, c in S["words"]["count"].items():
        if k == "U":
            rows.append(["U", "both", "the field's own count (the reference)", "the reference", "the reference", "", ""])
            continue
        rel = "; ".join(dict.fromkeys(c["relations"].values()))
        run = " + ".join(c["run_outcomes"])
        rows.append([k.split("|")[0] + " " + k.split("|")[2].replace("lam=", "lam "), "the review's field" if "|review|" in k else "the action of record",
                     ", ".join(f"{i.replace('_', ' ')} {w}" for i, w in c["per_input"].items()) + (f" ({rel})" if rel and "withheld_by_the_page" not in c else ""),
                     " + ".join(c["outcomes"]), c["expected"],
                     (run + " (withheld by the page)") if "withheld_by_the_page" in c else run, " + ".join(c["read_2"] or [])])
    T["count"] = md_table(["Member, Variant", "List", "Per Input", "Outcome", "Expected", "The Run's Word Function", "Read 2"], rows)
    T["no_law"] = md_table(["Member, Variant (Entity Normalization; J Per Entity: I_c W, Or W Times The Mean Of r)", "J", "Split", "Rate", "The Field, U-Pin (Chart Normalization; J = 2 I W): Split, Rate"],
                           [[r["key"].replace("|", ", "), f"{r['J']:g}", g(r["split"], 6), g(r["rate"], 6),
                             f"{g(r['field_split'], 6)}, {g(r['field_rate'], 7)}"] for r in S["no_law_numbers"]])
    # inertias
    rows = []
    for lam in ("0.25", "0.3"):
        x = S["plan_numbers"]["section_7"][lam]
        rows.append([lam, ", ".join(g(m, 5) for m in x["moments_raw"]), ", ".join(g(m, 3) for m in x["moments_proj"]),
                     g(x["triangle_defect"], 5), g(x["rotor_over_clock_energy"], 6)])
    T["inertias"] = md_table(["Lam", "Raw Moments (a, b, c)", "Projected Moments (a, b, c)", "I_a - I_b - I_c", "Branch Energy / Rotor Energy"], rows)
    # gauged
    T["gauged"] = md_table(["Statement (The Review, Version 2.0)", "Place", "Printed Beside"],
                           [[s["statement"], s["place"], s["beside"]] for s in S["plan_numbers"]["section_8"]["statements"]])
    # routes
    rows = []
    for claim, r in S["words"]["routes"].items():
        for s in r["steps"]:
            ver = ""
            if s["kind"] == "identity":
                ver = f"sympy {g(s.get('sym_ok'))}" + (f"; numerical side, worst relative difference {g(s.get('num_worst_rel'), 3)}" if s.get("num_worst_rel") is not None else "; no numbers (general symbols)")
                if s["name"] in STEP_POINTS_BELOW:
                    ver += f", at {STEP_POINTS_BELOW[s['name']][0]} points (fewer than 200)"
                if s["name"] in AFTER_THE_WORDS:
                    ver += "; " + AFTER_THE_WORDS[s["name"]]
            elif s["kind"] == "fact":
                ver = f"({s['fact']}) " + s.get("hypotheses", "") + (f"; on samples the inequality held, its smallest margin (absolute, a margin, not an error) {g(s['num_worst'], 3)}" if s.get("num_worst") is not None else "")
            elif s["kind"] == "link":
                ver = "rests on " + ", ".join(s.get("rests_on", []))
            else:
                ver = "computed: " + ("closed" if s.get("ok") else "NOT CLOSED") + (f"; {s['detail']}" if s.get("detail") else "")
            rows.append([claim, s["name"], s["kind"], g(s.get("ok")), ver])
    T["routes"] = md_table(["Claim", "Step", "Kind", "Closed", "What Was Verified"], rows)
    # checks
    rows = []
    for c in S["checks"]:
        tries = f"{c['tries_counted']} counted, {c['tries_not_met']} not met; evaluated in {c['runs']} reads"
        rows.append([c["id"], tries, "yes" if c["met"] else "NO", c["read_known"], c["bar"], c["read_failing"], c["guards"]])
    T["checks"] = md_table(["Check", "Tries", "Met", "Read 3", "Bar (Section 10)", "Failing Input, As It Read", "Guards"], rows)
    # C-16 rows and the test outside the record
    c16 = [c for c in S["checks"] if c["id"] == "C-16"][0]["record"]
    T["c16"] = md_table(["N", "Lam", "Difference At Eps 1e-4, 3e-4, 1e-3", "Slope", "Long Axes Moved", "Frozen Coupling: Differences, Slope"],
                        [[r["N"], r["lam"], ", ".join(g(x, 3) for x in r["diffs"]), g(r["slope"], 3), ", ".join(g(x, 3) for x in r["moved"]),
                          ", ".join(g(x, 3) for x in r["frozen_diffs"]) + f"; {g(r['frozen_slope'], 2)}"] for r in c16["rows"]])
    dg = S["c16_outside_record"]
    T["c16_diag"] = md_table(["Eps", "Slow Time Over sqrt(I_c / K) (A Ratio From Eps)", "Change At t/T = 0.02, Over 1e-8",
                              "At t/T = 0.1, 0.4, 1, Over 1e-8"],
                             [[f"{r['eps']:g}", g(r["relative_phase_times_per_slow_time"], 3), g(r["growth_of_1e_8_change"][0], 3),
                               ", ".join(g(r["growth_of_1e_8_change"][i], 3) for i in (2, 4, 6))] for r in dg["rows"]])
    # reads, read 2 against read 3
    rows = [[k, f"`{v['identity'][:16]}`", v["ended"], ", ".join(v["checks_not_met"])] for k, v in S["reads"].items()]
    T["reads"] = md_table(["Read", "Frozen Identity (First 16)", "How It Ended", "Checks Not Met"], rows)
    s2 = S["c8_bar_as_worded"]["read_2"]["misses"]
    r3 = {(x["lam"], x["name"]): x for x in S["c8_bar_as_worded"]["read_3"]["rows"]}
    T["read2_misses"] = md_table(["Lam", "Number", "Read 2: Change, Bar As Worded, Bar Of The Record", "Read 3: Change, Bar As Worded, Ratio"],
                                 [[m["lam"], m["name"].replace("e-04", "e-4"), f"{g(m['change'])}, {g(m['strict_bar'])}, {g(m['record_bar'])}",
                                   f"{g(r3[(m['lam'], m['name'])]['change'])}, {g(r3[(m['lam'], m['name'])]['strict_bar'])}, {g(r3[(m['lam'], m['name'])]['ratio'], 2)}"]
                                  for m in s2])
    pf = S["compares"]["2_3"]["reader_per_file"]
    ol = S["compares"]["2_3"]["only_in_the_later_read"]
    T["compare23"] = md_table(["File", "Values That Differ (Of Those Both Reads Hold)", "Values Only Read 3 Holds (Not Compared)"],
                              [[k, pf.get(k, 0), ol.get(k, 0)] for k in sorted(set(pf) | set(ol))])
    # deviations
    T["deviations"] = md_table(["#", "The Plan's Sentence", "The Reading Taken", "Direction"],
                               [[i + 1, d["plan"], d["reading"], d["direction"]] for i, d in enumerate(S["deviations"])])
    # the tallies
    t = S["words"]["tallies"]
    T["tallies"] = md_table(["Words", "Entries", "Words Given", "Printed Or Withheld, No Word", "With An Expected Word", "As Expected", "Differing"],
                            [["conditions and the law (section 4)", t["conditions"]["total"], t["conditions"]["total"], 0,
                              t["conditions"]["with_expected"], t["conditions"]["as_expected"], len(t["conditions"]["differing"])],
                             ["terms (section 5)", t["comparison"]["entries"], t["comparison"]["words"], t["comparison"]["printed_no_word"],
                              t["comparison"]["with_expected"], t["comparison"]["as_expected"], len(t["comparison"]["differing"])],
                             ["outcomes of the count (section 6)", t["count"]["total"], t["count"]["given"], t["count"]["withheld"],
                              t["count"]["given"], t["count"]["as_expected"], t["count"]["given"] - t["count"]["as_expected"]]])
    # the gradient coefficient per lam
    rows = []
    for lam in ("0.25", "0.3"):
        gr = S["plan_numbers"]["section_3"]["gradient_record" if lam == "0.25" else "gradient_record_lam_0p3"]
        b = [x for x in S["plan_numbers"]["section_3"]["g7_against_built"] if str(x["lam"]) == lam][0]
        rows.append([lam, g(b["built"], 10), g(gr["axis"]["relative"], 3), g(gr["axis"]["remainder_slope"], 5),
                     g(gr["diagonal"]["relative"], 3), g(gr["diagonal"]["remainder_slope"], 5), gr["per_bond_series"]["a2"] + ", " + gr["per_bond_series"]["a4"]])
    T["gradient"] = md_table(["Lam", "Built Coefficient (Plane Wave)", "Axis Wave: Relative Difference", "Its Slope",
                              "Diagonal Wave: Relative Difference", "Its Slope", "Per-Bond Series, a^2 And a^4"], rows)
    return T


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(KDIR))
    ap.add_argument("--read", type=int, default=3)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--plots", required=True)
    ap.add_argument("--tables", required=True)
    a = ap.parse_args()
    R = load_run(a.run, a.read)
    plots = dict(conditions="m5_71_3_conditions.png", meanfield="m5_71_3_meanfield.png")
    S = build_summary(R, plots)
    Path(a.summary).write_text(json.dumps(S, indent=1, default=str) + "\n")
    plot_conditions(S, Path(a.plots) / plots["conditions"])
    plot_meanfield(S, Path(a.plots) / plots["meanfield"])
    T = tables_md(S)
    Path(a.tables).write_text("\n\n".join(f"<!-- TABLE {k} -->\n{v}" for k, v in T.items()) + "\n")
    print(f"summary {Path(a.summary).stat().st_size} bytes; tables {len(T)}; words {S['words']['tallies']}")


if __name__ == "__main__":
    main()
