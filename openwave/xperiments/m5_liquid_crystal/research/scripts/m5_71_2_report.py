"""M5.71.2, the reader (written after the words): reads the result files of the read of record and writes the
summary JSON, the two plots and the tables of the findings page. It decides no word and changes no result file;
every word it carries is the words file's. It is not part of the frozen set of the run.

EQUATIONS FIRST
---------------
    No equation of its own. It prints the run's numbers: per check its parts, tries, numbers beside the plan-time
    numbers, its failing input and what it guards; per scored statement its word and what the word rests on; per
    step of the written proofs the identity or the fact, the symbolic and the numerical side; the searches; the
    printed members of Part A with both tensors; Part R's met starts against the interval of (Ra); Part B's
    derivations, toys and statuses; (d), (e); section 13 with the facts of its end.
    Derived prints, labeled so in the summary: the toys' charges J = 10^(-10 + i/10), i = 0..10 (a constant of the
    run's code, checked against the rate J / 2 I0 of the toy with a constant inertia); the relative distance of
    C-21's toy L from (J^2 / 2 k I0)^(1/4); the frozen continuation's bracket and first midpoint, read from its
    start (J = 1e-3) and step (0.005) by repeating its float additions and halvings up to the recorded end.
    Verified after the words (after_the_words_sympy): steps the written proofs need, in exact sympy on general
    symbols, printed with no word. One of them, R4, repeats an identity the run also verified (Part R's (Ra) step 2,
    the projection); none repeats a search, a minimization or a sampled average of the run.

EQUATION-TO-CODE MAP
--------------------
    the read of record, the files            load_run
    the summary                              build_summary (checks_rows, claim_summary, r_summary, v2_summary, ...)
    the two plots                            plot_selection, plot_rigid
    the page's tables                        tables_md, code_map

MODES
-----
    python3 -I -B m5_71_2_report.py [--run ../checkpoints/m5_71_2/run] --summary ../data/m5_71_2_summary.json
        --plots ../plots --tables <run folder>/m5_71_2_tables.md
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
KDIR = RESEARCH / "checkpoints" / "m5_71_2" / "run"
sys.dont_write_bytecode = True
os.environ.setdefault("MPLCONFIGDIR", str(KDIR / "cache" / "mpl"))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#008a17", "#f2a600"]  # categorical slots
INK, INK2 = "#191919", "#666666"
SCRIPTS = ("m5_71_2_orbit.py", "m5_71_2_class.py", "m5_71_2_rigid.py", "m5_71_2_conditions.py",
           "m5_71_2_v2_check.py", "m5_71_2_controls.py", "m5_71_2_run.py", "m5_71_1_ldg.py")
REVIEW = dict(title="Superfluid liquid crystals", version="2.0", md5_pin="62a105d64881c1bd6820085535a92505",
              zenodo_record="25208823")
FROZEN_IMPORT_PIN = "be22fcd38c6dfd88636153242fff4cbf1da7657b0cc678d1c48478a1ed58effd"

# ---------------------------------------------------------------- the plan's columns (section 6), as written there
GUARDS = {
    "C-1": "a0 to a3, every part (read by the run as every part of both claims, the stricter reading)",
    "C-2": "a0, a4", "C-3": "a0", "C-4": "a0, d1", "C-5": "a0", "C-6": "a6, C2 of section 3",
    "C-7": "every sampled ensemble", "C-8": "(A1)", "C-9": "every condition of Part B; the law's definition",
    "C-10": "(A2a), (A2b)", "C-11": "(A2b)", "C-12": "every exponent", "C-13": "every split",
    "C-14": "every word", "C-15": "d1", "C-16": "(F5), (A1), (A2a), (A2b)", "C-17": "(R1), (R2)",
    "C-18": "(F8), (F9), (Ra), (Rb)", "C-19": "(Ra), C-22", "C-20": "(Ra), (Rc)",
    "C-21": "(Ra), (Rb), (Rc); Part B read on R", "C-22": "(Ra), (Rc)", "C-23": "(Ra)", "C-24": "(Ra), (Rb)",
    "C-25": "section 13", "C-26": "section 13", "C-27": "section 13", "C-28": "B5", "C-29": "section 13"}
PARTS = {"C-8": "before the parts; its search of 1e4 ensembles and the steps run inside the claim",
         "C-10": "before the parts; the class runs inside the claim (a charge with no met start fails it)",
         "C-20": "before the parts; its 1e5 states and 1e4 ensembles run inside Part R",
         "C-23": "before the parts; applied to the class's starts inside Part R",
         "C-29": "before the parts; the same guards again inside section 13 at its own readings"}
PLAN_TIME = {
    "C-1": "A within 3.5e-12 relative; the anisotropic well drifts 9.6e-3 (P2)",
    "C-2": "sympy exact (P1); the trace reads 2 m E without 1/2m (derived)",
    "C-3": "exact; off by (1/2) m w^2 (a^2 - b^2) under a quarter turn (derived)",
    "C-4": "within 1e-10; a nonzero off-diagonal entry over a quarter period (derived)",
    "C-5": "within five standard errors; the turn about n reads diag(1/2(a^2+b^2), 1/2(a^2+b^2), 0) (derived)",
    "C-6": "sympy (P8); I(t) at one time has the eigenvalues 0, m|x|^2, m|x|^2 (P8)",
    "C-7": "within 0.8 and 1.0 standard errors; quarter angles 2,070 standard errors; Euler beta uniform 0.25 off (P3)",
    "C-8": "ratio at most 1 + 1e-12; J_mag on an orbit in a plane containing e_L: bound 0 (P10)",
    "C-9": "T-half 0.500000, 1.2e-8, rate 0.684653; T-third 0.333333; cubic 0.500000 and 0.500000, 7.6e-8 (P12, P13)",
    "C-10": "weighted toy within 2.1e-15 of 1.5, share within 6e-15, none discarded; weights ignored 1.000000000000; "
            "3 iterations: 20 of 20 discarded; unscaled: 1.5e-2 below the earlier toy's minimum (P14, P15)",
    "C-11": "within 1e-10; both senses off by more than 1e-3 (derived)",
    "C-12": "J^2 2.000000; sqrt(J/1.22)(1+10J) 0.500000; sqrt(J)(1+1e3 J) 0.500000; J^1/2+J^1/3 0.337590; constant "
            "0.000000; J^0.49 0.490000; sqrt(J) ln(1/J) 0.454255; the first plan's range 0.517555 (P11)",
    "C-13": "sympy (P4); delta_R without the rescale fails the scale test (derived)",
    "C-14": "each synthetic record reads its word; from (A1) alone a record with (A2a) refuted reads PROVED (derived)",
    "C-15": "0.5, 1.414e-5, 6.667e-6; without the factor 2: 4.71e-6 (P6)",
    "C-16": "+m w r^2 within 1e-9; the sign flips with xdot x x (derived)",
    "C-17": "two ensembles at one charge with different splits; p = 1/2, 1, 2 read by C-12 (derived)",
    "C-18": "sympy (P16); turned about a, c carries (1/3 - lam)/2 (derived)",
    "C-19": "rigid turn within 3.4e-12; non-principal axis 0.119 off (P16)",
    "C-20": "single-entity bound, smallest ratio 1.007779 on 1e5 states (P16); I_min exceeds 1 (derived)",
    "C-21": "toy L slopes 0.500000, 0.000000, 3.3e-8 from the closed form, rate 0.684653, at worst 19 of 20 kept; "
            "toy Q 0.333333, 0.333333; toy Z largest split 6.7e-13 (P17)",
    "C-22": "J^2 / 2 mean(I), every rate J / mean(I); weights ignored J^2/2 (derived)",
    "C-23": "the three failing inputs fail (derived)",
    "C-24": "within 1e-10; unequal rates off by more than 1e-3 (derived)",
    "C-25": "the tracked file has the pinned hash (P19); one byte changed fails (derived)",
    "C-26": "0.2893512394797135, 0.2310960714562969, 0.1324775108925288; end 0.7884993896484381; above the static "
            "vacuum 0.29185 at J = 0.1 (P19, stored)",
    "C-27": "1 and 1 exactly; H itself 3/2 and 1/2 (derived)",
    "C-28": "the tilt curvature g_t - k tau (P20); minimum at g_t = 1.5, saddle at 0; flat without tau (derived)",
    "C-29": "within 1e-6 and 1e-12; the dropped term off by more than 1e-3 at J = 0.3 (derived)"}
PLAN_SEEDS = {"C-1 orbits": 71211, "C-5 sampled angles": 71212, "C-8 search": 71231, "C-8 equality": 71232,
              "C-10 starts": 71241, "C-11 circles": 71242, "C-20 ensembles": 71251, "C-20 equality": 71252,
              "C-21 starts": 71253, "C-23 starts": 71254, "C-24 entities": 71255}
CODE_SEEDS = {"C-6 orbits": "71211 (C-1's)", "the single orbit's a6 path": "71261", "C-7": "71271", "C-13": "71281",
              "the numerical evaluation of each symbolic step": "71291", "C-9 and Part B's toys": "71292",
              "C-17": "71243", "C-22": "71256",
              "C-20's 1e5 single states": "drawn from the 71251 stream before its 1e4 ensembles",
              "the four sampled attaining sets of C-8": "sub-seeds drawn from 71232",
              "the sampled attained sets of (A2a), (A2b)": "C-11's seed 71242 (the same draws)",
              "the class runs and C-10's toys": "each a stream seeded 71241"}
# the deviations and readings of the run, distilled from the run's log, each with the plan's sentence it concerns
DEVIATIONS = [
    ("section 7, the Research body line, \"C-1 to C-27\"", "section 6 lists C-1 to C-29; all 29 implemented",
     "the page's wording; no word changes"),
    ("section 6, the searches that can refute", "C-8's search, C-10's class runs, C-20's states and ensembles and "
     "C-23's reading run inside the parts, so that a counterexample goes through the refutation path; the check holds "
     "the known answers and failing inputs", "neutral"),
    ("section 6, \"met\"", "a check is met when its known answer is within its bar AND its failing input fails",
     "stricter"),
    ("C-10, \"the variables scaled by sqrt(J)\"", "the in-plane components scaled by sqrt(J), the components along "
     "e_L by sqrt(c) when the order is held; the residual bar 1e-12 relative to J, c and sqrt(c J)",
     "the stricter of the natural scales"),
    ("C-10 with l_L held", "the objective handed to the minimizer is sigma / J, which differs from mean(E)/J by the held "
     "constant c/J on the feasible set", "neutral: the same minimizer"),
    ("C-10's held toy", "the squared distance measured in the instrument's scaled variables, per entity",
     "neutral: a definition the plan leaves open"),
    ("C-10's failing input \"without the scaling and the residual bar\"", "run on the earlier toy (kappa_k = 1 + k/8, "
     "known 1) at J = 1e-6; it fails when its least value misses 1 by more than 1e-12; in the read of record it read "
     "1.0000000003125584, not below the known minimum", "laxer: the plan's failing input is a false refutation; "
     "this one failed by its miss; (A2a) and (A2b) depend on C-10"),
    ("section 5, an independent numerical evaluation", "the class instrument uses the minimizer's own finite "
     "differences; Part R's analytic gradients in the rates, central differences in the rotation vectors, rates "
     "scaled by the charge", "neutral"),
    ("C-10's energy excess", "eta from the in-plane components with l_L and J_par the member's own",
     "neutral"),
    ("section 5, the refutation path", "every candidate (C-8's worst case; any kept start on the refutation path, with "
     "(A1)'s ratio above 1 + 1e-12, or met with its split above its bar) evaluated at 50 digits against every part "
     "whose statement covers it; a candidate the 50 digits do not confirm is discarded and counted",
     "a decision of the run on the code audit's findings"),
    ("section 5, the order of the rules", "a confirmed counterexample reads REFUTED before the checks that hold the "
     "searches (C-8, C-10; C-20, C-22, C-23); with another guard not met the part reads no word and keeps the "
     "counterexample in the record", "a decision of the run on the code audit's findings"),
    ("section 3, the held run without the eigenvector constraint", "tests (A1) only (\"as outside the reading\")",
     "a decision of the run on the code audit's findings"),
    ("section 12, (Rb) and (Rc)", "with (Ra) not PROVED they read NOT CLOSED: \"(Rb) rests on the least-energy set of "
     "(Ra)\"", "stricter; it did not occur"),
    ("section 5, a single-orbit statement", "REFUTED only with a counterexample printed and both paths failing; a "
     "symbolic path that does not close withholds the word", "stricter; it did not occur"),
    ("section 6, a check not met with no defect of a script found", "final at that try, recorded, the parts run in "
     "the same launch; a further try only with a logged defect and a changed frozen set",
     "a decision of the run on the code audit's findings"),
    ("C-5, C-17, \"within five standard errors\"", "where a component is constant over the samples its standard error "
     "is zero; a floor of 1e-14 (C-5) and 1e-12 (C-17) times max(|expected|, 1) is used, with the components, their "
     "standard error and difference written in each check's file; C-5 guards a0, C-17 the printed remarks",
     "laxer than the bar as written; where the floor was used the differences were 0 (standard error 0) or 2.8e-21 "
     "(standard error 1.0e-20)"),
    ("section 6, the seeds", "the seeds the plan does not fix were fixed in the code before any run (listed with the "
     "seeds)", "neutral"),
    ("the integrated orbits", "m = 1.3, w = 0.7 (not one, so that a missing factor shows); C-16 at r = 0.8",
     "neutral"),
    ("a3's numerical path", "E = w (L . n) + (m/2)|v - w n x x|^2 for an orbit in the plane orthogonal to n (a sympy "
     "identity read in the part); the bounded minimization reads the second term", "neutral"),
    ("Part B, the range of ln d", "[-25, 5]; kappa of T-third and of toy Q 0.4 (the plan does not state it)",
     "neutral"),
    ("C-21, toy Z", "\"zero at every charge\" when every split is at most 1e-6 sqrt(J); the rate J/2I0 within 1e-12",
     "a bar of the code"),
    ("section 13, the Hessian rows", "second path: the frozen Grad1's Hessian at (1/3, 1), within 1e-12",
     "stricter: the plan lists sympy only"),
    ("section 13, the end", "deciding path the frozen J_* against the bar; second path the clock's own continuation "
     "(a step accepted only when the point moves at most 0.05 with a positive definite Hessian) at the frozen "
     "bracket's two ends; paths apart: no word; printed, no word: the own fold's bracket, its eigenvalue, the end "
     "point's distances to the own clock and to the rotor's minimum", "stricter than \"the smallest Hessian "
     "eigenvalue of the continued clock read at the two ends of the bisection's last bracket\" read on the frozen "
     "function's own points; a decision of the run on the code audit's findings; the print added under section 7's "
     "rule"),
    ("C-26's end", "the clock start at J = 1e-3 by the frozen p1_solve rather than the stored rows",
     "neutral"),
    ("(A2b) attained by sampling", "the 1e6 circles of C-11's seed; the turning read on the first 2e4 circles",
     "neutral"),
    ("C-20's 1e4 ensembles", "the moments (1.0, 1.7, 2.2) only; the bound depends on I_max alone", "neutral"),
    ("Part R's starts", "rates uniform on [0.2, 3.0] in units of J; R-free body rates standard normal, flipped where a "
     "start's charge is negative; a met start is read by its residual and energy excess, not by its turning, which is "
     "recorded", "neutral"),
    ("\"turns rigidly\" (C-11, C-24, K3)", "two bars in the code: 1e-10 (relative to the tensor's scale) for Part A's "
     "members, C-11, C-24 and B1 on C; 1e-6 for B1 on R (conditions.py statuses), where the met R-pin starts read "
     "2.2e-8 and 3.7e-10", "the 1e-6 bar is laxer than C-11's and C-24's 1e-10; B1's status on R rests on it"),
    ("C-22's rate bar", "amendment 1, a decision recorded in the plan's section 14, before the freeze",
     "see the amendments"),
    ("section 15, \"This departs from the run rule that a part is not repeated after its result is read\"",
     "amendment 2, a decision recorded in the plan's section 15, after the second read", "see the amendments"),
    ("section 5, \"a step that is neither reads NOT CLOSED\"", "the run's links ((A1) 1, (A2a) 1, (A2b) 1, (Ra) 1, "
     "(Rb) 1, (Rc) 0) counted as checked when the steps they rest on are, the (A2a) link listing no step and resting on "
     "(A1)'s word; links added on the page ((A1) 1, (A2a) 2, (A2b) 2, (Ra) 3, (Rb) 1, (Rc) 2); the words file gave "
     "PROVED WITHIN at the end of read 3, before the reader's steps existed", "laxer than the plan's literal rule; "
     "all six PROVED words depend on it"),
    ("C-8, \"the largest ratio at most 1 + 1e-12\"", "the double-precision largest ratio 1.0000000004730076 was "
     "recomputed at 50 digits, not confirmed, discarded and counted; C-8 read met", "laxer than the bar as written; "
     "(A1) and the whole claim depend on it"),
    ("C-20's failing input, \"the ratio exceeds 1 on a state that spins about the largest axis (derived)\"", "read 1 "
     "read it on four equality sets, one of them R-pin at (2.2, 1.7, 1.0) whose pinned axis has the smallest moment "
     "(ratio 1, so the input did not fail); the second try read it on the three sets that spin about the largest axis",
     "a change of the check's failing input after it had not failed, logged as a defect; the plan's row names those "
     "states"),
]
ALTERED_SIDE = ("The result files of the read of record hold no altered claimed side. The scripts' --selftest mode "
                "alters each step's claimed side as rhs * 8/7 + 1/7 (m5_71_2_class.py, ALT, line 153; the same "
                "in m5_71_2_rigid.py) and requires both the symbolic and the numerical path to fail; a fact's "
                "numerical side is shifted by 0.05 or 0.1 of its scale. The selftest ran green before the freeze; "
                "its output is not part of the record, and it was not rerun here.")


# ============================================================================ helpers
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def g(x, n=6):
    """a number as text, n significant digits"""
    if x is None:
        return "none"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if not math.isfinite(x):
        return str(x)
    if x == 0:
        return "0"
    a = abs(x)
    if 1e-4 <= a < 1e6:
        s = f"{x:.{n}g}"
    else:
        s = f"{x:.{max(n - 1, 1)}e}".replace("e-0", "e-").replace("e+0", "e")
    return s


def load_json(p):
    return json.loads(Path(p).read_text())


def load_run(run):
    run = Path(run)
    done = (run / "ALL_DONE").read_text().split()
    read = int(done[done.index("read") + 1])
    items = run / f"read_{read}" / "items"
    files = {p.stem: load_json(p) for p in sorted(items.glob("*.json"))}
    ident = (run / "scripts_frozen" / "IDENTITY.txt").read_text().strip()
    if files["words"]["read"] != read or files["words"]["identity"] != ident:
        raise SystemExit("the words file is not the read of record")
    for k, v in files.items():
        if k != "words" and (v.get("read") != read or v.get("identity") != ident):
            raise SystemExit(f"{k}: not the read of record")
    return dict(run=run, read=read, items=items, f=files, ident=ident)


def freezes(run):
    out = {}
    for d in sorted(run.glob("scripts_frozen*")):
        ident = (d / "IDENTITY.txt").read_text().strip()
        man = {}
        for line in (d / "MANIFEST.txt").read_text().splitlines():
            if line.strip():
                h, name = line.split()
                man[name] = h
        rebuilt = hashlib.sha256("".join(f"{man[n]}  {n}\n" for n in sorted(man)).encode()).hexdigest()
        out[ident] = dict(scripts=man, identity_rebuilt_from_manifest=rebuilt == ident)
    return out


# ============================================================================ the checks
def _maxv(xs):
    xs = [x for x in xs if x is not None]
    return max(xs) if xs else None


def check_numbers(c, f):
    """the numbers of each check, from its file"""
    i = c["id"]
    fi = c.get("failing_input", {})
    if i == "C-1":
        return f"A within {g(c['max_rel'], 3)} relative (bar 1e-9)", f"drift {g(fi['drift'], 4)}"
    if i == "C-2":
        return (f"sympy exact: {g(c['sym_ok'])}; L within {g(c['L_max_rel'], 3)}",
                f"trace / E - 1 = {g(fi['trace_over_E_minus_1'], 4)}")
    if i == "C-3":
        return f"sympy exact: {g(c['sym_ok'])}; numeric {g(c['num_dev'], 3)}", (
            f"off {g(fi['off'], 6)} against (1/2) m w^2 (a^2 - b^2) = {g(fi['predicted'], 6)}")
    if i == "C-4":
        return (f"sympy: {g(c['sym_ok'])}; trapezoid {g(c['num_dev'], 3)}; ratios within {g(c['ratio_dev'], 3)}",
                f"off-diagonal {g(fi['off_diagonal'], 4)}")
    if i == "C-5":
        z = max(c["z"].values())
        return (f"largest component {g(z, 3)} standard errors; floor used on xx, xy, xz (difference 0)",
                f"{g(fi['z_max'], 3)} standard errors")
    if i == "C-6":
        return f"within {g(c['numeric']['max_dev'], 3)} (bar 1e-10)", (
            f"I(t) eigenvalues {', '.join(g(x, 3) for x in fi['eig_t'])} against "
            f"{', '.join(g(x, 4) for x in fi['eig_avg'])}")
    if i == "C-7":
        zs = [v for case in c["z"].values() for v in case.values()]
        return (f"largest {g(max(zs), 3)} standard errors (uniform, two mixtures, Haar)",
                f"quarter angles {g(fi['quarter_angles_z_xy'], 5)} standard errors; Euler beta uniform "
                f"{g(fi['euler_beta_uniform_off'], 3)} off")
    if i == "C-8":
        dev = max(abs(r["sampled"]["bound_ratio"] - 1) for r in c["rows"])
        return (f"equality at 0.1, 0.3, 0.6, 0.9: closed form 1, sampled within {g(dev, 2)}; sampled entries "
                f"within {g(max(max(r['sampled']['z']) for r in c['rows']), 3)} standard errors",
                f"J_mag: ratio {fi['ratio']} (the bound on J_par is {g(fi['bound_par'])})")
    if i == "C-9":
        t = c["toys"]
        return (f"T-half slopes {g(t['T-half']['rule']['split_slope'], 9)}, {g(t['T-half']['rule']['rate_slope'], 3)}, "
                f"split {g(t['T-half']['split_rel_dev'], 2)} and rate {g(t['T-half']['rate_dev'], 2)} from the "
                f"closed forms; T-third {g(t['T-third']['rule']['split_slope'], 9)}; T-zero "
                f"\"{t['T-zero']['rule']['reads']}\", rate within {g(t['T-zero']['rate_rel_dev'], 2)}",
                f"cubic toy slopes {g(t['cubic']['rule']['split_slope'], 9)} and "
                f"{g(t['cubic']['rule']['rate_slope'], 9)}: \"{fi['reads']}\"")
    if i == "C-10":
        w = c["weighted"]
        fw = fi
        return (f"weighted toy: least within {g(max(r['miss'] for r in w), 2)} of 1.5, share within "
                f"{g(max(r['share_dev'] for r in w), 2)}, discarded {sum(r['discarded'] for r in w)}; target toy "
                f"least {g(max(r['least'] for r in c['held']), 2)}",
                f"weights ignored {g(fw['weights_ignored']['least'], 16)}; target off the charge "
                f"{g(fw['target_off_charge']['least'], 4)}; 3 iterations: all discarded "
                f"{g(fw['three_iterations']['all_discarded'])}; unscaled, no bar: "
                f"{g(fw['unscaled_no_bar']['least_over_J'], 17)} (below the known minimum: "
                f"{g(fw['unscaled_no_bar']['below_known'])})")
    if i == "C-11":
        return (f"closed form within {g(max(r['closed_dev'] for r in c['rows']), 2)}, sampled within "
                f"{g(max(r['sampled_dev'] for r in c['rows']), 2)}, c_h within five standard errors at 0 to 1",
                f"both senses {g(fi['dev'], 4)}")
    if i == "C-12":
        r = c["rows"]
        return ("slopes " + ", ".join(f"{k} {g(v['slope'], 7)}" for k, v in r.items())
                + f"; the first plan's range {g(c['first_plan_slope'], 6)}",
                "J^0.49 " + g(fi["rows"]["p049"]["slope"], 6) + ", sqrt(J) ln(1/J) "
                + g(fi["rows"]["log"]["slope"], 6) + ": neither reads 1/2")
    if i == "C-13":
        return f"sympy: {g(c['sym_ok'])}; within {g(c['worst'], 2)}", f"scale test off {g(fi['scale_dev'], 4)}"
    if i == "C-14":
        rows = f["check_C-14"]["rows"]
        return (f"{sum(r['ok'] for r in rows)} of {len(rows)} synthetic records read their word",
                f"from (A1) alone: \"{fi['reads']}\"")
    if i == "C-15":
        return ", ".join(g(r["aw_over_c"], 4) for r in c["rows"]) + f"; the author's 6.7e-6: {g(c['author_ok'])}", (
            f"{g(fi['value'], 4)}")
    if i == "C-16":
        return f"J_par {g(c['J_F5'], 6)} against {g(c['want'], 6)}, {g(c['dev'], 2)}", f"{g(fi['value'], 6)}"
    if i == "C-17":
        R1 = c["remarks"]["R1"]
        ok = all(v["same_charge"] and v["splits_differ"] for v in R1.values())
        return (f"each fixing: two ensembles, one charge, different splits: {g(ok)}; free-knob slopes "
                + ", ".join(g(r["slope"], 4) for r in c["remarks"]["R2"]),
                f"splits {fi['splits_at_one_charge']} at one charge: \"{fi['reads']}\"")
    if i == "C-18":
        return f"sympy: {g(all(c['sym'].values()))}; 64 angles within {g(c['num_worst'], 2)}", (
            f"c carries {g(fi['c_carries'], 6)}")
    if i == "C-19":
        return (f"rigid turn within {g(c['spin_c']['turn_dev'], 3)}; L and E drift {g(c['spin_c']['L_drift'])}, "
                f"{g(c['spin_c']['E_drift'])}", f"{g(fi['turn_dev'], 4)} off")
    if i == "C-20":
        s = f["part_R"]["result"]["searches"]
        return (f"equality ratios {', '.join(g(r['ratio'], 17) for r in c['rows'])}; in Part R: single states "
                f"smallest ratio {g(s['single']['min_ratio'], 7)}, R-free ensembles largest "
                f"{g(s['free']['max_ratio'], 6)}, R-pin largest {g(s['pin']['2.2']['max_ratio'])} and "
                f"{g(s['pin']['1.0']['max_ratio'])}",
                f"I_min: ratios {', '.join(g(x, 3) for x in fi['ratios'])}")
    if i == "C-21":
        t = c["toys"]
        return (f"toy L: slopes {g(t['L']['rule']['split_slope'], 9)}, {g(t['L']['rule']['rate_slope'], 2)}; "
                f"rates {g(min(t['L']['rates']), 7)} to {g(max(t['L']['rates']), 7)}; at worst "
                f"{t['L']['kept_min']} of 20 kept; toy Q {g(t['Q']['rule']['split_slope'], 9)}, "
                f"{g(t['Q']['rule']['rate_slope'], 9)}; toy Z \"{t['Z']['reads']}\", largest split "
                f"{g(max(t['Z']['splits']), 3)}",
                f"toy Q \"{fi['Q']}\"; toy Z \"{fi['Z']}\"")
    if i == "C-22":
        rows = c["rows"]
        return (f"energy within {g(max(r['E_rel'] for r in rows), 2)} (bar 1e-12); rates within "
                f"{g(min(r['rate_rel'] for r in rows), 2)} to {g(max(r['rate_rel'] for r in rows), 2)} against "
                f"the amended bar {g(min(r['rate_bar_amendment_1'] for r in rows), 3)} to "
                f"{g(max(r['rate_bar_amendment_1'] for r in rows), 3)}; with the bar before amendment 1 (1e-12): "
                f"met {g(c['met_with_the_plans_bar_before_amendment_1'])}",
                f"weights ignored: {g(fi['least'], 6)}, off {g(fi['off'], 4)} relative")
    if i == "C-23":
        return (f"{sum(c['known'])} of {len(c['known'])} known answers",
                "lowest start scaled reads 1/2: " + g(fi["lowest_start_scaled_reads_half"])
                + "; R-pin interval on axis a fails: " + g(fi["pin_interval_on_axis_a_fails"])
                + "; rate bar 1e-12 fails: " + g(fi["rate_bar_1e12_fails"]))
    if i == "C-24":
        return (f"closed form within {g(max(r['closed_dev'] for r in c['rows']), 2)}, sampled within "
                f"{g(max(r['sampled_dev'] for r in c['rows']), 2)}",
                f"unequal rates {g(fi['dev'], 4)}; sampled {g(min(fi['sampled_devs']), 3)} to "
                f"{g(max(fi['sampled_devs']), 3)}")
    if i == "C-25":
        return f"sha256 {c['info']['sha256'][:16]}... equals the pin: {g(c['info']['ok'])}", (
            f"one byte changed: {fi['sha256'][:16]}...")
    if i == "C-26":
        return (", ".join(f"{g(r['got'], 16)} (dev {g(r['dev'])})" for r in c["rows"])
                + f"; end {g(c['end'], 16)}", f"{g(fi['value'], 6)}")
    if i == "C-27":
        return f"eigenvalues {', '.join(c['eig'])}", f"H itself: {', '.join(fi['eig'])}"
    if i == "C-28":
        return (f"tilt curvature {c['derivation']['E_phiphi']}; g_t = 1.5: smallest {g(c['gapped']['smallest'])} "
                f"({c['gapped']['reads']}); g_t = 0: {g(c['not_gapped']['smallest'])} ({c['not_gapped']['reads']})",
                f"tau dropped: smallest {g(fi['hessian']['smallest'])} ({fi['reads']})")
    if i == "C-29":
        return ("gradient within " + ", ".join(f"{g(r['grad_worst'], 2)} at {g(r['J'])}" for r in c["rows"])
                + f" (41 points each, bar 1e-6); energy within {g(max(r['energy_diff'] for r in c['rows']), 2)}",
                f"{g(fi['worst'], 4)} at J = 0.3")
    return "", ""


def checks_rows(L):
    f = L["f"]
    tries = load_json(L["run"] / "check_tries.json")
    rows = []
    for n in range(1, 30):
        cid = f"C-{n}"
        c = f[f"check_{cid}"]
        h = tries[cid]["history"]
        counted = [x for x in h if x["counted"]]
        nums, fail = check_numbers(c, f)
        rows.append(dict(check=cid, parts=PARTS.get(cid, "before the parts"), met=c["met"],
                         tries_counted=len(counted), tries_not_met=tries[cid]["tries_not_met"],
                         runs=tries[cid]["runs"],
                         history=[dict(read=x["read"], met=x["met"], counted=x["counted"]) for x in h],
                         numbers=nums, plan_time=PLAN_TIME[cid], failing_input=fi_text(c), failing_input_read=fail,
                         failing_input_fails=c.get("failing_input", {}).get("fails"), guards=GUARDS[cid]))
    return rows


def fi_text(c):
    fi = c.get("failing_input", {})
    if "input" in fi:
        return fi["input"]
    return {"C-7": "angles on [0, pi/2); Euler angles with beta uniform",
            "C-10": "weights ignored; a target off the charge; 3 iterations; unscaled with no residual bar",
            "C-12": "J^0.49; sqrt(J) ln(1/J)", "C-21": "toy Q (kappa Delta^4); toy Z (inertia I0)",
            "C-23": "the lowest start's split with scaled starts; R-pin's interval on R-free with axis a; a rate "
                    "bar of 1e-12"}.get(c["id"], "")


def strip_check(c, keep_rows=True):
    """a check file thinned for the summary"""
    c = json.loads(json.dumps(c))
    if c["id"] == "C-9":
        for t in c["toys"].values():
            t["rows"] = [dict(d=r["d"], W=r["W"], at_lower_bound=r["at_lower_bound"]) for r in t["rows"]]
    if c["id"] == "C-17":
        for fx in c["remarks"]["R1"].values():
            for e in fx["ensembles"]:
                e["member"] = member(e["member"])
                e.pop("floor_used", None)
    return c


# ============================================================================ Part A
def member(m):
    """both tensors of a printed member"""
    return dict(J_par=m["J_par"], J_mag=m["J_mag"], I_F5_of_X0=m["I_F5_of_X0"], J_kin_of_X_at_w=m["J_kin_of_X_at_w"],
                A_bar=m["A_bar"], A_split=m["A_split"], A_uniaxial=m["A_uniaxial"], X0=m["X0"],
                X_split_t0=m["X_split_t0"], X_turning_frame_largest_change=m["X_turning_frame_largest_change"],
                X_turns_rigidly=m["X_turns_rigidly"], note=m["note"])


def start_row(s, with_member=True):
    keep = ("residual", "kept", "source", "eta", "Delta_over_sigma", "split_bar", "split_ok", "reads", "lL", "J",
            "off_diag", "eig_residual", "A1_ratio", "E_over_J", "turning_dev", "c_h", "lL_held_dev")
    r = {k: s[k] for k in keep if k in s}
    if with_member:
        r["member"] = member(s["member"])
    return r


def stats(starts):
    kept = [s for s in starts if s.get("kept")]
    out = dict(n=len(starts), n_kept=len(kept),
               eta_min=min(s["eta"] for s in kept), eta_max=max(s["eta"] for s in kept),
               Delta_over_sigma_max=max(s["Delta_over_sigma"] for s in kept),
               split_over_its_bar_max=max(s["Delta_over_sigma"] / s["split_bar"] for s in kept),
               A1_ratio_max=max(s["A1_ratio"] for s in kept),
               reads=sorted(set(s["reads"] for s in starts)))
    if any(s.get("c_h") is not None for s in kept):
        out["c_h_min"] = min(s["c_h"] for s in kept)
        out["c_h_max"] = max(s["c_h"] for s in kept)
        out["turning_dev_min"] = min(s["turning_dev"] for s in kept)
        out["turning_dev_max"] = max(s["turning_dev"] for s in kept)
    out["members_turning_rigidly_at_1e-10"] = sum(s["member"]["X_turns_rigidly"] for s in starts)
    return out


def extremes(starts):
    """the rows a word rests on: the kept start of largest energy excess and the one of largest split against its
    bar, each with both tensors"""
    kept = [s for s in starts if s.get("kept")]
    a = max(kept, key=lambda s: s["eta"])
    b = max(kept, key=lambda s: s["Delta_over_sigma"] / s["split_bar"])
    return dict(largest_eta=dict(index=starts.index(a), **start_row(a)),
                largest_split_over_bar=dict(index=starts.index(b), **start_row(b)))


def claim_summary(f):
    r = f["part_claim"]["result"]
    held = []
    for h in r["A2_held"]:
        held.append(dict(J=h["J"], eigvec=h["eigvec"], largest_off_diag=h["largest_off_diag"],
                         n_met=h["n_met"], n_not_met=h["n_not_met"], n_discarded=h["n_discarded"],
                         n_discarded_unconfirmed=h["n_discarded_unconfirmed"],
                         n_discarded_nonfinite=h["n_discarded_nonfinite"], n_refutation_path=h["n_refutation_path"],
                         n_counterexamples=h["n_counterexamples"], stats=stats(h["starts"]),
                         extremes=extremes(h["starts"]),
                         per_start_columns=["eta", "Delta_over_sigma", "split_bar", "A1_ratio", "residual", "reads"],
                         per_start=[[s["eta"], s["Delta_over_sigma"], s["split_bar"], s["A1_ratio"], s["residual"],
                                     s["reads"]] for s in h["starts"]],
                         note="thinned: every start's numbers above; both tensors of the two extreme starts; both "
                              "tensors of every start are in the result file part_claim.json"))
    fr = r["A2_free"]
    return dict(
        A1_steps=r["A1_steps"], A2a_steps=r["A2a_steps"], A2b_steps=r["A2b_steps"],
        A1_search=r["A1_search"],
        A1_equality=[dict(ratio=e["ratio"], closed_ratio=e["closed_ratio"], closed_ok=e["closed_ok"],
                          sampled=e["sampled"], sampled_ok=e["sampled_ok"], member=member(e["member"]))
                     for e in r["A1_equality"]],
        A1_equality_ok=r["A1_equality_ok"],
        A2_free=dict(J=fr["J"], n_met=fr["n_met"], n_not_met=fr["n_not_met"], n_discarded=fr["n_discarded"],
                     n_discarded_unconfirmed=fr["n_discarded_unconfirmed"],
                     n_discarded_nonfinite=fr["n_discarded_nonfinite"], n_refutation_path=fr["n_refutation_path"],
                     n_counterexamples=fr["n_counterexamples"], stats=stats(fr["starts"]),
                     starts=[start_row(s) for s in fr["starts"]],
                     note="the orbits (P_k, Q_k) of each start are in the result file part_claim.json"),
        A2_held=held,
        A2_attained=[dict(c_h=a["c_h"], closed=a["closed"], sampled=a["sampled"], member=member(a["member"]))
                     for a in r["A2_attained"]],
        A2a_equality_ok=r["A2a_equality_ok"], A2b_equality_ok=r["A2b_equality_ok"],
        counterexamples=r["counterexamples"], discarded_unconfirmed=r["discarded_unconfirmed"],
        C10_in_part=r["C10_in_part"],
        remarks=dict(R2=r["remarks"]["R2"], R2_untied=r["remarks"]["R2_untied"], met=r["remarks"]["met"],
                     R1={k: dict(same_charge=v["same_charge"], splits_differ=v["splits_differ"],
                                 ensembles=[dict({kk: e[kk] for kk in e if kk not in ("member", "floor_used")},
                                                 member=member(e["member"])) for e in v["ensembles"]])
                         for k, v in r["remarks"]["R1"].items()}),
        log_chart_factor=r["log_chart_factor"], log_chart_note=r["log_chart_note"])


# ============================================================================ Part R
def r_summary(f):
    r = f["part_R"]["result"]
    variants = []
    for v in r["variants"]:
        starts = []
        for s in v["starts"]:
            starts.append({k: s[k] for k in s if k not in ("x", "rates", "axes")})
        variants.append(dict({k: v[k] for k in v if k not in ("starts",)}, starts=starts,
                             note="the start vectors, rates and axes of each start are in the result file "
                                  "part_R.json"))
    return dict(lam=r["lam"], Ic_review_value=r["Ic_review_value"], inertias=r["inertias"],
                Ra_steps=r["Ra_steps"], Rb_steps=r["Rb_steps"], Rc_steps=r["Rc_steps"], entity_sym=r["entity_sym"],
                variants=variants, searches=r["searches"], equality_states=r["equality_states"],
                equality_states_discarded_unconfirmed=r["equality_states_discarded_unconfirmed"],
                counterexamples=r["counterexamples"], C23_in_part=r["C23_in_part"], remarks=r["remarks"],
                selection_charge="1 alone (the plan's scaling argument, section 10)")


# ============================================================================ section 13
def frozen_bracket(J_star, J0=1e-3, step=0.005, tolJ=1e-6, cap=5.0):
    """continue_clock_2d's float additions (J = J + step from J0) and halvings, repeated up to the recorded end:
    the step bracket [lo, lo + step] holding J_star, its first midpoint, and which midpoints were accepted
    (a midpoint is accepted exactly when it is at most the recorded end, since lo only grows and ends there)"""
    J = J0
    while J + step <= cap and J + step <= J_star:
        J = J + step
    lo, hi = J, J + step
    mids = []
    while hi - lo > tolJ:
        mid = (lo + hi) / 2
        ok = mid <= J_star
        mids.append(dict(mid=mid, accepted=ok))
        if ok:
            lo = mid
        else:
            hi = mid
    return dict(start_J=J0, step=step, bracket=[J, J + step], first_midpoint=mids[0]["mid"],
                first_midpoint_accepted=mids[0]["accepted"], n_halvings=len(mids), final_lo=lo, final_hi=hi,
                final_lo_equals_recorded=lo == J_star, midpoints=mids)


def v2_summary(f, s711):
    v = f["part_v2"]["result"]
    w = f["words"]["v2"]
    end = v["end"]
    fb = frozen_bracket(end["J_star"])
    bars = {"saddle_J0": "stationary exactly in sympy with one negative Hessian eigenvalue; the frozen finder "
                         "within 1e-12",
            "barrier_J0": "exactly 125/432 in sympy; the saddle reading at J = 1e-12 within 1e-9 of it",
            "barrier_0.02": "within 0.0005, the two paths within 1e-10", "barrier_0.1": "within 0.0005, the two "
            "paths within 1e-10", "barrier_0.3": "within 0.0005, the two paths within 1e-10",
            "barrier_0.5": "within 0.0005, the two paths within 1e-10", "end": "in [0.785, 0.795)",
            "hessian_chart": "exact equality in sympy", "hessian_metric": "exact equality in sympy"}
    review = {"saddle_J0": "(1/3, 1), index one, on delta = 3S", "barrier_J0": "125/432 = 0.289",
              "barrier_0.02": "0.277", "barrier_0.1": "0.231", "barrier_0.3": "0.132", "barrier_0.5": "0.058",
              "end": "about 0.79", "hessian_chart": "+-sqrt(5)/2", "hessian_metric": "-1 and +5/3"}
    rd = {r["J"]: r for r in v["readings"]}
    paths = {
        "saddle_J0": (f"sympy: stationary {v['sym']['stationary']}, on the line {v['sym']['on_line']}, index "
                      f"{v['sym']['index']}", f"frozen finder at {v['finder_J0']['x']}, deviation "
                      f"{v['finder_J0']['dev']}, index {v['finder_J0']['index']}"),
        "barrier_J0": (f"sympy {v['sym']['barrier']} = {v['sym']['barrier_float']!r}",
                       f"saddle reading at J = 1e-12: {rd[1e-12]['barrier_b']!r} (difference "
                       f"{abs(rd[1e-12]['barrier_b'] - v['sym']['barrier_float']):.2e})"),
        "hessian_chart": (f"sympy {', '.join(v['sym']['eig_chart'])}",
                          f"frozen Grad1 {', '.join(repr(x) for x in v['hessian_numeric']['eig_chart'])}, deviation "
                          f"{v['hessian_numeric']['chart_dev']}"),
        "hessian_metric": (f"sympy {', '.join(v['sym']['eig_metric'])} (with the review's (1/2) tr(dQ dQ), printed: "
                           f"{', '.join(v['sym']['eig_metric_half'])})",
                           f"frozen Grad1 {', '.join(repr(x) for x in v['hessian_numeric']['eig_metric'])}, "
                           f"deviation {v['hessian_numeric']['metric_dev']:.2e}"),
        "end": (f"the frozen continue_clock_2d: {end['J_star']!r}",
                "the clock's own continuation reached neither end of the bracket (no word)")}
    for J in (0.02, 0.1, 0.3, 0.5):
        r = rd[J]
        paths[f"barrier_{J}"] = (f"saddle reading {r['barrier_b']!r}",
                                 f"string of 40 images {r['string']['barrier']!r} (paths differ by "
                                 f"{r['paths_diff']})")
    table = []
    for k in ("saddle_J0", "barrier_J0", "barrier_0.02", "barrier_0.1", "barrier_0.3", "barrier_0.5", "end",
              "hessian_chart", "hessian_metric"):
        rec = w[k].get("record", {})
        table.append(dict(number=k, review=review[k], bar=bars[k], deciding=paths[k][0], second=paths[k][1],
                          units_of_bar=rec.get("units_of_bar"), word=w[k]["word"], why=w[k].get("why")))
    lines = {
        "1363-1377": "test(J, x): Newton on the gradient of E_J from x, at most 100 steps, stopping when the step "
                     "is at most 1e-14 (1 + |x|); a singular Hessian, a value not finite or d <= 0 returns not "
                     "accepted",
        "1378-1379": "accepted when the smallest Hessian eigenvalue at the converged point is positive and the "
                     "gradient norm is at most 1e-10; no line compares the converged point with the start x, so "
                     "any minimum the Newton steps land on is accepted",
        "1385-1389": "the steps of 0.005 in J from J0, each test started from the last accepted point",
        "1391-1398": "the bisection of [lo, lo + 0.005] to 1e-6, each midpoint tested from the last accepted "
                     "point xl; an accepted midpoint replaces lo and xl",
        "1399": "returns J_star = lo and x_end = xl, the last accepted point"}
    facts = dict(
        deciding=dict(J_star=end["J_star"], bar=[0.785, 0.795], inside=w["end"]["record"]["deciding_in"],
                      field="part_v2.json: result.end.J_star; words.json: v2.end.record.deciding_in"),
        second=dict(end["second"],
                    reading=("the clock's own continuation (step 0.005 from J = 1e-3, a step accepted only when "
                             "Newton converges, the Hessian is positive definite and the point moved by at most "
                             "0.05; a refused step halved down to 1e-7) was run to lo and to hi; it reached "
                             "neither, so exists_at_lo and exists_at_hi are false, and the code reports at both "
                             "ends the eigenvalue and the point of its last accepted step (eig_last, x_last), "
                             "not values at lo or hi; the charge of that last step is not in the record"),
                    field="part_v2.json: result.end.second"),
        own_fold=dict(bracket=end["printed"]["fold_bracket"], eig_at_last=end["printed"]["eig_at_last"],
                      refused=end["printed"]["refused"],
                      reading="the same continuation with the step halved down to 5e-7: the largest accepted charge "
                              "and the first refused one",
                      field="part_v2.json: result.end.printed.fold_bracket, eig_at_last, refused"),
        end_point=dict(x_end=end["x_end"], rotor_at_lo=end["printed"]["rotor_at_lo"],
                       dist_to_rotor=end["printed"]["dist_x_end_to_rotor_at_lo"],
                       dist_to_own_clock_last_point=end["printed"]["dist_x_end_to_own_clock_at_lo"],
                       field="part_v2.json: result.end.printed"),
        frozen_function=dict(file="m5_71_1_ldg.py", function="continue_clock_2d", def_line=1361, lines=lines,
                             start_J0=1e-3, start_point=[v["build"]["S01"], v["build"]["d01"]],
                             start_field="part_v2.json: result.build (S01, d01) at J0 = 1e-3",
                             bracket_from_code=fb),
        m5_71_1=dict(reading_b_J_star=s711["printed"]["item2"]["reading_b_J_star"]["J_star"],
                     reading_a_J_star=s711["printed"]["item2"]["reading_a_J_star"],
                     word="none: printed beside the taken reading's J_* = "
                          f"{s711['printed']['item2']['J_star_1']!r}, which carried M5.71.1's word",
                     field="../data/m5_71_1_summary.json: printed.item2"),
        review_v2_quotes="0.7885 (the plan, sections 10 and 13: the review quotes M5.71.1's reading (b) for the end)",
        no_word=w["end"]["word"], why=w["end"]["why"])
    return dict(frozen=v["frozen"], sym=v["sym"], sym_checks=v["sym_checks"], hessian_numeric=v["hessian_numeric"],
                finder_J0=v["finder_J0"], build=v["build"],
                readings=[{k: r[k] for k in r if k != "saddles"} for r in v["readings"]],
                C29_in_part=v["C29_in_part"], record_71_1=v["record_71_1"], printed=v["printed"],
                table=table, end=facts)


# ============================================================================ Part B, the toys' charges
def toy_charges(f):
    Js = [10.0 ** (-10 + i / 10) for i in range(11)]
    tz = f["part_B"]["result"]["toys"]["T-zero"]["rows"]
    worst = max(abs(2 * 0.8 * r["W"] / J - 1) for r, J in zip(tz, Js))
    return Js, worst


def b_summary(f):
    b = json.loads(json.dumps(f["part_B"]["result"]))
    Js, worst = toy_charges(f)
    for t in b["toys"].values():
        for r, J in zip(t["rows"], Js):
            r["J"] = J
    b["toy_charges"] = dict(values=Js, source="the code's constant 10^(-10 + i/10), i = 0..10 (PLAN_B Js); checked "
                            "by the reader against the rate J / 2 I0 of T-zero", T_zero_rate_check_worst_rel=worst)
    return b


# ============================================================================ the reads
def reads_summary(L):
    run = L["run"]
    cmp12 = load_json(run / "RECORD_compare_read1_read2.json")
    cmp23 = load_json(run / "compare_read2_read3.json")
    w2 = load_json(run / "read_2" / "items" / "words.json")
    rc2 = load_json(run / "read_2" / "items" / "part_R.json")["result"]["Rc_steps"]["steps"][0]
    fr = freezes(run)
    ids = {1: "7cba42a5b82c7063381d1a5998a5ff5d1ea0161664a185936293e0769f1aec6c",
           2: "a61fed78ae74eeb69555ff17d69113597491fc22787f1107839f3c4d137bd0c3", 3: L["ident"]}
    return dict(
        record=L["read"],
        freezes={str(k): dict(identity=v, **fr[v]) for k, v in ids.items()},
        read_1=dict(identity=ids[1], ended="stopped by hand during C-21, after C-17 and C-20 read not met through "
                    "defects of their scripts; its twenty check files (C-1 to C-20) were kept",
                    checks_not_met=["C-17", "C-20"]),
        read_2=dict(identity=ids[2], ended="ended (ALL_DONE) with C-29 not met through a defect of its script (the "
                    "gradient guard read at grid points the plan does not name) and (Rc) NOT CLOSED through a "
                    "wrapped rate measurement", checks_not_met=["C-29"],
                    words=dict(claim=w2["claim"], R=w2["R"], v2={k: v["word"] for k, v in w2["v2"].items()}),
                    Rc_numeric=dict(num_worst_rel=rc2["num_worst_rel"], ok=rc2["ok"], name=rc2["name"])),
        read_3=dict(identity=ids[3], ended="ended (ALL_DONE); every check met; the record"),
        compare_1_2=dict(compared=cmp12["compared"], differences_by_file=cmp12["differences_by_file"],
                         files=cmp12["files"]),
        compare_2_3=dict(compared=cmp23["compared"], differences_by_file=cmp23["differences_by_file"],
                         differences_by_branch=cmp23["differences_by_branch"], differences=cmp23["differences"]),
        defects_between_tries=load_json(run / "try_changes.json"),
        check_tries=load_json(run / "check_tries.json"))


def plan_text(plan, heading):
    t = plan.read_text()
    i = t.index(heading)
    j = t.index("\n### ", i + 1) if "\n### " in t[i + 1:] else len(t)
    k = t.find("\n## ", i + 1)
    j = min(j, k) if k > 0 else j
    return t[i:j].strip()


def amendments(plan):
    a1 = plan_text(plan, "### 14. Amendment 1")
    a2 = plan_text(plan, "### 15. Amendment 2")
    return {"1": dict(when="after the go, before the scripts were frozen and before any check ran at its own input; "
                           "before read 1", changed="C-22's bar on the rates: every rate within "
                           "10 sqrt(2 max(eta, 1e-16)) relative of J / mean(I); the energy bar stays 1e-12",
                      text=a1),
            "2": dict(when="after the second read, before the third", changed="(Rc)'s numerical side: the rate "
                      "measured from orientations sampled less than a quarter turn apart, the angle accumulated; the "
                      "third read repeated the whole run with this change and the second try of C-29", text=a2)}


# ============================================================================ verified by the reader after the words
def _zero(e):
    e = sp.simplify(sp.expand(e))
    return bool(e == 0)


def after_the_words_sympy():
    """steps the written proofs need and the run's step records do not hold, verified now in exact symbolic algebra
    on general symbols (no float search, no minimization, no sampling). R4 repeats the identity the run verified as
    (Ra) step 2; no other check repeats a step of the run. Printed with no word (the plan's section 7: a part found
    necessary afterwards is added as printed, with no word). R5 was withdrawn: it substituted W = J / I_max and checked
    consequences of that substitution, so it could not fail; the R-free rate is a link to the equality case of (Ra)."""
    out = []
    m, w, S, rho, f, h, s, phi = sp.symbols("m omega S rho f h s phi", positive=True)
    a, b = sp.sqrt(1 + rho), sp.sqrt(1 - rho)
    e1, e2, eL = sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])
    # R1: the ensemble (A1)'s equality names, for every 0 <= Delta/sigma = rho < 1
    P = s * (a * sp.cos(phi) * e1 + b * sp.sin(phi) * e2)
    Q = s * (-a * sp.sin(phi) * e1 + b * sp.cos(phi) * e2)
    A = m * w**2 / 2 * (P * P.T + Q * Q.T)
    A_shape = s**2 * m * w**2 / 2 * sp.diag(1 + rho, 1 - rho, 0)
    Lz = (P.cross(m * w * Q))[2]
    ok_phase = all(_zero(x) for x in (A - A_shape))
    ok_L = _zero(Lz - m * w * s**2 * a * b)
    Abar = S * m * w**2 / 2 * sp.diag(1 + rho, 1 - rho, 0)  # S = the mean of s_k^2 over the entities
    J = m * w * S * a * b
    det = Abar[:2, :2].det()
    sig, Dl = Abar[0, 0] + Abar[1, 1], Abar[0, 0] - Abar[1, 1]
    ok_ratio = _zero(sp.simplify((w * J) ** 2 - 4 * det))
    ok_rho = _zero(sp.simplify(Dl / sig - rho))
    out.append(dict(id="R1", part="A1", name="(A1) equality: ellipses in planes orthogonal to e_L, one shape a^2 = 1 + "
                    "rho, b^2 = 1 - rho, one sense, sizes s_k, orbital phases phi_k: A_k = s_k^2 (m w^2/2) diag(1 + rho, "
                    "1 - rho, 0) at every phase, L_k . e_L = m w s_k^2 a b, so (w J_par)^2 = 4 det and Delta/sigma = rho",
                    ok=bool(ok_phase and ok_L and ok_ratio and ok_rho),
                    detail=dict(A_k_independent_of_phase=ok_phase, charge=ok_L, w2J2_equals_4det=ok_ratio,
                                Delta_over_sigma_equals_rho=ok_rho)))
    # R2: equality with l_L held, and the eigenvector constraint met: a fraction 1 - f of lines along e_L
    Aline = m * w**2 / 2 * h**2 * eL * eL.T
    Amix = f * Abar + (1 - f) * Aline
    Jmix = f * J
    detm = Amix[:2, :2].det()
    sigm, Dm = Amix[0, 0] + Amix[1, 1], Amix[0, 0] - Amix[1, 1]
    ok_m = _zero(sp.simplify((w * Jmix) ** 2 - 4 * detm))
    ok_off = _zero(Amix[0, 2]) and _zero(Amix[1, 2])
    lL = Amix[2, 2]
    ok_E = _zero(sp.simplify((sp.trace(Amix) - lL) ** 2 - (w**2 * Jmix**2 + Dm**2)))
    out.append(dict(id="R2", part="A1, A2a", name="(A1) equality at a held l_L, and the eigenvector constraint: the "
                    "ensemble of R1 mixed with a fraction 1 - f of lines P = h e_L, Q = 0 (charge 0): (w J)^2 = 4 det, "
                    "the entries between e_L and the plane zero, l_L = (1 - f) m w^2 h^2 / 2 (any value), and "
                    "(<E> - l_L)^2 = w^2 J^2 + Delta^2, so <E> = E_red",
                    ok=bool(ok_m and ok_off and ok_E), detail=dict(w2J2_equals_4det=ok_m, off_diagonal_zero=ok_off,
                                                                    energy_equals_E_red=ok_E)))
    # R3: (A2b), e_L an eigenvector of X_bar with l_L = 0 for circles in planes orthogonal to e_L
    r, th, t = sp.symbols("r theta t", real=True)
    x = r * (sp.cos(w * t + th) * e1 + sp.sin(w * t + th) * e2)
    X = x * x.T
    ok3 = all(_zero(v) for v in (X * eL))
    out.append(dict(id="R3", part="A2b", name="(A2b) for a circle in a plane orthogonal to e_L, X e_L = 0 at every "
                    "time, so e_L is an eigenvector of X_bar with l_L = 0", ok=ok3))
    # R4: Cauchy-Schwarz, |L_k| >= |L_k . e_L| for a unit e_L
    L1, L2, L3 = sp.symbols("L1 L2 L3", real=True)
    Lv = sp.Matrix([L1, L2, L3])
    ok4 = _zero(Lv.dot(Lv) - (Lv.dot(eL)) ** 2 - (Lv.cross(eL)).dot(Lv.cross(eL)))
    out.append(dict(id="R4", part="A2b", name="(A2b) |L|^2 - (L . e_L)^2 = |L x e_L|^2 >= 0 for a unit e_L "
                    "(Cauchy-Schwarz), the step between sum |L_k| and sum |L_k . e_L|", ok=ok4))
    # R6: the tie case
    Ia, Ib_, Ic, Im = sp.symbols("I_a I_b I_c I_max", positive=True)
    rem = (L1**2 / (2 * Ia) + L2**2 / (2 * Ib_) + L3**2 / (2 * Ic)) - (L1**2 + L2**2 + L3**2) / (2 * Im)
    ok6 = _zero(rem.subs({Ia: Im, Ib_: Im}) - L3**2 * (Im - Ic) / (2 * Ic * Im))
    out.append(dict(id="R6", part="Ra", name="(Ra) the tie I_a = I_b = I_max: E - |L|^2 / 2 I_max = L_c^2 (I_max - "
                    "I_c) / 2 I_c I_max, zero for every L in the plane of a and b: every axis of that plane attains",
                    ok=ok6))
    # R7: R-free with axis a or b along e_L: the eigenvalue e_L carries, and the long axis c orthogonal to e_L
    lam, al = sp.symbols("lambda alpha", real=True)
    ca, cb, cc = sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])
    Tb = (cc * cc.T - sp.eye(3) / 3) + lam * (ca * ca.T - cb * cb.T)
    Rz = sp.Matrix([[sp.cos(al), -sp.sin(al), 0], [sp.sin(al), sp.cos(al), 0], [0, 0, 1]])
    Ra_ = sp.Matrix([[0, 0, 1], [0, 1, 0], [1, 0, 0]])  # body a -> e_L (z); c -> x
    Rb_ = sp.Matrix([[1, 0, 0], [0, 0, 1], [0, 1, 0]])  # body b -> e_L (z); c -> y
    res7 = {}
    for key, Rm, val in (("a", Ra_, lam - sp.Rational(1, 3)), ("b", Rb_, -lam - sp.Rational(1, 3))):
        T = Rz * Rm * Tb * Rm.T * Rz.T
        eig_ok = all(_zero(v) for v in (T * eL - val * eL))
        c_orth = _zero((Rz * Rm * cc).dot(eL))
        res7[key] = bool(eig_ok and c_orth)
    out.append(dict(id="R7", part="Ra", name="(Ra) R-free with a along e_L: T e_L = (lam - 1/3) e_L at every angle "
                    "about e_L; with b: (-lam - 1/3) e_L; the long axis c lies in the plane orthogonal to e_L",
                    ok=bool(all(res7.values())), detail=res7))
    # R8: the period average of a tensor turning rigidly about e_L is uniaxial about e_L
    ts = sp.symbols("t11 t22 t33 t12 t13 t23", real=True)
    T = sp.Matrix([[ts[0], ts[3], ts[4]], [ts[3], ts[1], ts[5]], [ts[4], ts[5], ts[2]]])
    avg = (Rz * T * Rz.T).applyfunc(lambda e: sp.integrate(sp.expand_trig(e), (al, 0, 2 * sp.pi)) / (2 * sp.pi))
    want = sp.diag((ts[0] + ts[1]) / 2, (ts[0] + ts[1]) / 2, ts[2])
    ok8 = all(_zero(v) for v in (avg - want))
    out.append(dict(id="R8", part="Ra (and A2b)", name="the average over a turn about e_L of R T R^T, for a general "
                    "symmetric T: diag((T11 + T22)/2, (T11 + T22)/2, T33), uniaxial about e_L", ok=ok8))
    # R9: E_red grows with Delta at every charge
    Jw, Dd = sp.symbols("J Delta", positive=True)
    Ered = sp.sqrt(w**2 * Jw**2 + Dd**2)
    ok9 = _zero(sp.diff(Ered, Dd) - Dd / Ered)
    out.append(dict(id="R9", part="A1", name="(A1) dE_red / dDelta = Delta / sqrt(w^2 J^2 + Delta^2) >= 0: E_red grows "
                    "with Delta at every J", ok=ok9))
    # R10: (A2b), the inertia tensor about the well's center on circles orthogonal to e_L
    Xg = sp.Matrix([[ts[0], ts[3], 0], [ts[3], ts[1], 0], [0, 0, 0]])  # an average of circles in planes orthogonal to e_L
    Iten = m * (Xg.trace() * sp.eye(3) - Xg)
    ok10 = all(_zero(v) for v in (Iten * eL - m * Xg.trace() * eL))
    out.append(dict(id="R10", part="A2b", name="(A2b) with X_bar e_L = 0, I = m (tr X_bar 1 - X_bar) has I e_L = m tr "
                    "X_bar e_L (that e_L carries the largest eigenvalue of I rests on R11 through (A2b) step 13)",
                    ok=ok10))
    # R11: X_bar is positive semidefinite: v^T x x^T v = (x . v)^2 for each entity, a mean of squares
    xs = sp.Matrix(sp.symbols("x1:4", real=True))
    vs = sp.Matrix(sp.symbols("v1:4", real=True))
    ok11 = _zero((vs.T * (xs * xs.T) * vs)[0, 0] - (xs.dot(vs)) ** 2)
    out.append(dict(id="R11", part="A2b", name="(A2b) for any real v, v^T (x x^T) v = (x . v)^2 for each entity, so "
                    "v^T X_bar v is the mean of the squares (x_k . v)^2 >= 0: X_bar is positive semidefinite, and with "
                    "X_bar e_L = 0 (R3) the eigenvalue on e_L, 0, is the smallest", ok=ok11))
    return out


# the step statuses of the written proofs (the fixed list of the page), with the result-file field each rests on
V, P_, F_, K_, A_, N_ = ("verified in the run, both sides", "verified in the run at the plan's named points",
                         "a fact section 10 names", "a link", "verified by the reader after the words", "not verified")
KP = "a link added on the page"
PROOF_STEPS = {
    "A1": [("a6, det(P_p P_p^T + Q_p Q_p^T) = (P_p x Q_p)^2", V, "claim.A1_steps.steps[0]"),
           ("det B_k = (w/2)^2 (L_k . e_L)^2", V, "claim.A1_steps.steps[1]"),
           ("det(B1 + B2) = det B1 + det B2 + tr(adj(B1) B2)", V, "claim.A1_steps.steps[2]"),
           ("adj(B1) = tr(B1) 1 - B1", V, "claim.A1_steps.steps[3]"),
           ("adj(B1) has the eigenvalues of B1 in reverse order", F_, "claim.A1_steps.steps[4]"),
           ("the eigenvalues of adj(B1) B2 are nonnegative", F_, "claim.A1_steps.steps[5]"),
           ("tr M = mu1 + mu2, det M = mu1 mu2", V, "claim.A1_steps.steps[6]"),
           ("det(adj(B1) B2) = det B1 det B2", V, "claim.A1_steps.steps[7]"),
           ("(mu1 + mu2)^2 - 4 mu1 mu2 = (mu1 - mu2)^2", V, "claim.A1_steps.steps[8]"),
           ("det(B1 + B2) - (sqrt det B1 + sqrt det B2)^2 = (sqrt mu1 - sqrt mu2)^2 >= 0", V,
            "claim.A1_steps.steps[9]"),
           ("det(B / N) = det(B) / N^2", V, "claim.A1_steps.steps[10]"),
           ("the two-matrix step used N - 1 times", K_, "claim.A1_steps.steps[11] (rests on steps 3 to 11)"),
           ("sum |L_k . e_L| >= |sum L_k . e_L|", F_, "claim.A1_steps.steps[12] (the triangle inequality)"),
           ("(l+ + l-)^2 - (l+ - l-)^2 = 4 det", V, "claim.A1_steps.steps[13]"),
           ("<E> = l_L + sigma >= E_red at fixed J, l_L, Delta", KP, "steps 1 to 14"),
           ("E_red grows with Delta at every J", A_, "reader_checks R9"),
           ("equality at Delta / sigma = 0.1, 0.3, 0.6, 0.9", P_, "claim.A1_equality (C-8's rows)"),
           ("equality at every 0 <= Delta < sigma (the ensemble of R1)", A_, "reader_checks R1"),
           ("equality at a held l_L (R1 with lines along e_L)", A_, "reader_checks R2")],
    "A2a": [("sigma >= sqrt(w^2 J^2 + Delta^2) for every member, the constrained ones included", K_,
             "claim.A2a_steps.steps[1] (rests_on empty; (A1)'s word)"),
            ("sqrt(w^2 J^2 + Delta^2) - w|J| = Delta^2 / (sqrt(w^2 J^2 + Delta^2) + w|J|)", V,
             "claim.A2a_steps.steps[0]"),
            ("the least value l_L + w|J| attained at Delta = 0, nothing held", P_,
             "claim.A2_attained (closed form at c_h = 0, 0.25, 0.5, 0.75, 1)"),
            ("the same for every charge (R1 at rho = 0)", A_, "reader_checks R1"),
            ("attained with l_L held and the eigenvector constraint met", A_, "reader_checks R2"),
            ("Delta(T_bar) = |alpha| Delta(A_bar) for T-avg, so T-avg is uniaxial", KP, "the class's C4"),
            ("d<E>/dJ = w", KP, "from l_L + w|J|")],
    "A2b": [("E - w|L| = (m w^2 / 2)(a - b)^2 for one orbit", V, "claim.A2b_steps.steps[0]"),
            ("|L_k| >= |L_k . e_L| (Cauchy-Schwarz)", A_, "reader_checks R4"),
            ("sum |L_k| >= |sum L_k . e_L|", F_, "claim.A2b_steps.steps[1] (the triangle inequality)"),
            ("equality only for circles with L_k along e_L, one sense", KP, "steps 1 to 3"),
            ("a circle turns rigidly at w", V, "claim.A2b_steps.steps[2]"),
            ("(x1^2 - x2^2, 2 x1 x2) = r^2 (cos 2 theta, sin 2 theta)", V, "claim.A2b_steps.steps[3]"),
            ("the in-plane gap of X_bar at N = 3: Delta^2 = |z|^2", V, "claim.A2b_steps.steps[4] (at N = 3)"),
            ("the same for any N", K_, "claim.A2b_steps.steps[5]"),
            ("tr X_bar = J_par / m w", V, "claim.A2b_steps.steps[6]"),
            ("delta_R = 3 c_h", V, "claim.A2b_steps.steps[7]"),
            ("delta_M = 2 c_h / (1 - c_h), undefined at c_h = 1", V, "claim.A2b_steps.steps[8]"),
            ("X_bar e_L = 0: e_L an eigenvector, l_L = 0", A_, "reader_checks R3"),
            ("e_L carries the smallest eigenvalue of X_bar (X_bar positive semidefinite)", A_,
             "reader_checks R11 with R3"),
            ("v v^T at t is w^2 X at t + pi / 2w, so the same for v v^T", KP,
             "single_orbit.sym_identities.v_is_w_x_quarter"),
            ("for I(t), I e_L = m tr X_bar e_L, and e_L carries the largest eigenvalue", A_,
             "reader_checks R10 (I e_L); the largest rests on R11 through step 13"),
            ("attained in closed form and sampled at c_h = 0, 0.25, 0.5, 0.75, 1", P_, "claim.A2_attained, C-11")],
    "Ra": [("E - |L|^2 / 2 I_max = sum L_i^2 (I_max - I_i) / 2 I_i I_max", V, "part_R.Ra_steps.steps[0]"),
           ("|L|^2 - (L . e)^2 = |L x e|^2", V, "part_R.Ra_steps.steps[1]"),
           ("N sum x^2 - (sum x)^2 = sum_(i<j) (x_i - x_j)^2 at N = 2 to 6", V, "part_R.Ra_steps.steps[2:7]"),
           ("the same for any N: Lagrange's identity", F_, "part_R.Ra_steps.steps[7]"),
           ("<E> >= J_par^2 / 2 I_max", K_, "part_R.Ra_steps.steps[8]"),
           ("R-pin: the inertia along e_L is I_c by the constraint; least J_par^2 / 2 I_c at the rate J_par / I_c",
            KP, "K2 with steps 1 to 5"),
           ("R-free: least J_par^2 / 2 I_max, rate J_par / I_max", KP, "the equality case of steps 1, 2 and 5: every "
            "L_k along a body axis of largest moment and along e_L, so L_k = I_max W e_L"),
           ("the tie: every axis of the plane of tied largest moments", A_, "reader_checks R6"),
           ("a turn about a principal axis is steady", V, "part_R.Ra_steps.steps[9]"),
           ("two entities at phi apart: |z|^2 = cos^2 phi, so every c_theta in [0, 1]", V, "part_R.Ra_steps.steps[10]"),
           ("(F9) per entity", V, "part_R.Ra_steps.steps[11]"),
           ("T_bar turns rigidly at the one rate", P_, "C-24 rows at c_theta = 0, 0.25, 0.5, 0.75, 1"),
           ("its split 2 lam c_theta takes every value of [0, 2 lam]", KP, "steps 10 and 11"),
           ("R-free, a along e_L: gap 1 + lam; b along e_L: 1 - lam", V, "part_R.Ra_steps.steps[12:14]"),
           ("R-free, a or b along e_L: e_L carries lam - 1/3 or -lam - 1/3; c in the plane", A_, "reader_checks R7"),
           ("the period average is uniaxial", A_, "reader_checks R8"),
           ("equality on the states the proof names", P_, "part_R.equality_states (C-20, J = 1, both variants)")],
    "Rb": [("I(T_bar) = 4 lam^2 |z|^2 on (F9)", V, "part_R.Rb_steps.steps[0]"),
           ("per entity (R_k I w_k) . e_L = I_c W", V, "part_R.Rb_steps.steps[1]"),
           ("J_par = I_c W", K_, "part_R.Rb_steps.steps[2]"),
           ("J_kin = 8 lam^2 |z|^2 W", V, "part_R.Rb_steps.steps[3]"),
           ("the two agree only at c_theta^2 = I_c / 8 lam^2 (4.4 and 2.0 at the run's inertias)", KP,
            "steps 3 and 4; part_R.variants[].Ic_vs_8lam2")],
    "Rc": [("R-pin: J = I_c W gives W = J / I_c, exponent 1", V, "part_R.Rc_steps.steps[0]"),
           ("R-free: W = J / I_max", KP, "(Ra) step 7, the equality case of (Ra)"),
           ("the rate tends to zero with the charge", KP, "steps 1 and 2")],
}


def c8_flag_at_30_digits(f):
    """the flagged (A1) ensemble as the result file prints it (30 significant digits): its ratio w |J| / 2 sqrt(det)
    and (A2a)'s margin, in exact arithmetic on the printed strings (m = w = 1, the plan's units)"""
    c = f["part_claim"]["result"]["A1_search"]["check_50"]
    def half_ulp(sv):
        """the absolute rounding of a printed decimal string: half a unit of its last printed digit"""
        frac = sv.split(".")[1] if "." in sv else ""
        return mp.mpf(10) ** (-len(frac)) / 2

    with mp.workdps(60):
        J, det, sig, D = (mp.mpf(c[k]) for k in ("J", "det", "sigma", "Delta"))
        dJ, ddet, dsig, dD = (half_ulp(c[k]) for k in ("J", "det", "sigma", "Delta"))
        ratio = abs(J) / (2 * mp.sqrt(det))
        root = mp.sqrt(J * J + D * D)
        margin = (sig - root) / sig
        b_ratio = dJ / abs(J) + ddet / (2 * det)
        b_margin = (dsig + (D / root) * dD + (abs(J) / root) * dJ) / sig
        return dict(ratio_minus_1=mp.nstr(ratio - 1, 3), ratio_rounding_bound=mp.nstr(b_ratio, 2),
                    sigma_margin_rel=mp.nstr(margin, 3), sigma_margin_rounding_bound=mp.nstr(b_margin, 2),
                    sigma_margin_definition="(sigma - sqrt(J^2 + Delta^2)) / sigma, the same bound (A1) written on "
                                            "sigma",
                    digits_printed="30 significant digits per number",
                    plan_threshold="a counterexample must lie below by more than 1e-30 relative (section 6, C-10's "
                                   "table of ranges)",
                    double_precision_ratio=f["part_claim"]["result"]["A1_search"]["max_ratio"],
                    next_largest_double_ratio="not recorded", ratio_at_50_digits_field="not recorded")


READINGS = [
    dict(reading="the links of the step lists counted as checked", plan="section 5: a step that is neither an "
         "identity verified by sympy nor a fact named in section 10 reads NOT CLOSED",
         record="the run's links: (A1) 1, (A2a) 1 (no step listed), (A2b) 1, (Ra) 1, (Rb) 1, (Rc) 0; links added on "
                "the page: (A1) 1, (A2a) 2, (A2b) 2, (Ra) 3, (Rb) 1, (Rc) 2; steps verified by the reader after the "
                "words: R1 to R4, R6 to R11 (R5 withdrawn). The words file gave PROVED WITHIN at the end of read 3, "
                "before the reader's steps existed", direction="laxer",
         words="all six: (A1), (A2a), (A2b), (Ra), (Rb), (Rc)"),
    dict(reading="C-8's flag discarded", plan="C-8: the largest ratio at most 1 + 1e-12",
         record="double precision 1.0000000004730076; the 50-digit ratio is not a field of the file; at the 30 digits "
                "the file prints, the ratio reads 1 + 2.6e-31, inside the print's rounding (bound 2.5e-30); the "
                "next-largest double-precision ratio is not recorded", direction="laxer",
         words="(A1) and the whole claim"),
    dict(reading="C-10's fourth failing input counted as failing by its miss", plan="a false refutation (a start "
         "below the known minimum)", record="1.0000000003125584, above the known minimum 1", direction="laxer",
         words="(A2a), (A2b)"),
    dict(reading="amendments and second tries", plan="sections 7, 14, 15", record="(Rc) and Part R rest on amendment "
         "2 ((Rc) NOT CLOSED in read 2); (Ra) and (Rc) on amendment 1 through C-22; every REPRODUCED of section 13 on "
         "C-29's second try, made after read 2 had read section 13's numbers, identical in read 3",
         direction="as the amendments record", words="(Ra), (Rc), Part R, every REPRODUCED of section 13"),
    dict(reading="the floor where a standard error is zero", plan="C-5, C-17: within five standard errors",
         record="C-5 (guards a0): three components, standard error 0, difference 0; C-17 (guards the printed remarks): "
                "31 entries, differences 0 or 2.8e-21", direction="laxer", words="a0 through C-5"),
    dict(reading="two bars on turns rigidly", plan="C-11, C-24: within 1e-10",
         record="1e-10 for Part A and C-11, C-24, B1 on C; 1e-6 for B1 on R, where the met R-pin starts read 2.2e-8 "
                "and 3.7e-10", direction="the 1e-6 bar laxer", words="no word; B1's printed status on R"),
]


# ============================================================================ the summary
def build_summary(L, plan, s711, report_sha):
    f = L["f"]
    run = L["run"]
    research_body = [ln for ln in plan.read_text().splitlines() if ln.startswith("**Research body.**")][0]
    return dict(
        task="M5.71.2",
        plan="tasks/m5_71_2_task_details.md",
        review=dict(REVIEW, md5_checked_by_the_run=load_json(run / "summary_run.json")["review_md5"]),
        frozen_import=dict(f["part_v2"]["result"]["frozen"], check="C-25"),
        identity_of_record=L["ident"],
        scripts_of_record=load_json(run / "summary_run.json")["scripts"],
        report_script=dict(name="m5_71_2_report.py", sha256=report_sha,
                           note="written after the words, outside the frozen set; it decides no word"),
        reads=reads_summary(L),
        amendments=amendments(plan),
        checks=checks_rows(L),
        check_files={k[len("check_"):]: strip_check(v) for k, v in f.items() if k.startswith("check_")},
        words=f["words"],
        single_orbit=f["part_orbit"]["result"],
        d=f["part_d"]["result"], e=f["part_e"]["result"],
        claim=claim_summary(f),
        part_R=r_summary(f),
        part_B=b_summary(f),
        section_13=v2_summary(f, s711),
        altered_claimed_side=ALTERED_SIDE,
        reader_checks=dict(note="verified by the reader after the words, exact symbolic algebra on general symbols; "
                                "printed with no word (the plan's section 7)", checks=after_the_words_sympy()),
        proof_steps={k: dict(steps=[dict(n=i + 1, step=a, status=b, rests_on=c) for i, (a, b, c) in enumerate(v)],
                             counts={st: sum(1 for x in v if x[1] == st) for st in (V, P_, F_, K_, KP, A_, N_)})
                     for k, v in PROOF_STEPS.items()},
        c8_flag=c8_flag_at_30_digits(f),
        readings_beyond_the_rule=READINGS,
        compare_exclusions=("the compare counts exclude the fields identity, read, tries_not_met and runs, and the "
                            "fields final, reason and tries_used, which exist only in a check file not met (6 such "
                            "fields in read 1, 3 in read 2); a plain recount gives 1,562 and 46,316"),
        seeds=dict(plan=PLAN_SEEDS, code=CODE_SEEDS),
        deviations=[dict(plan_sentence=a, reading=b, direction=c) for a, b, c in DEVIATIONS],
        research_body_line=research_body,
        audit="the code was audited in a fresh context before any check ran; its findings were folded and a narrow "
              "recheck of the fixes followed before the freeze",
        datasets=dict(heavy="none written",
                      regenerate=["python3 -I m5_71_2_run.py --freeze",
                                  "python3 -I <run folder>/scripts_frozen/m5_71_2_run.py --run",
                                  "python3 -I -B m5_71_2_report.py --summary ../data/m5_71_2_summary.json "
                                  "--plots ../plots --tables <run folder>/m5_71_2_tables.md"],
                      note="a regeneration on a different system math library may differ in the last digits"),
    )


# ============================================================================ the plots
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8, width=0.8)
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_selection(S, path):
    b = S["part_B"]["toys"]
    c21 = S["check_files"]["C-21"]["toys"]
    Js = S["part_B"]["toy_charges"]["values"]
    fig = plt.figure(figsize=(11, 14))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.28)
    names = [("T-half", "T-half (the law)"), ("B2-q1", "B2 dropped, q = 1"), ("B2-q3", "B2 dropped, q = 3"),
             ("T-third", "B3 dropped (kappa delta^4)"), ("cubic", "V = k delta^3, I = I0 delta"),
             ("T-zero", "B2 dropped, q = 0")]
    marks = ["o", "s", "^", "D", "v", "x"]
    ax = fig.add_subplot(gs[0, 0])
    for (k, lab), col, mk in zip(names[:5], COLORS, marks):
        ax.loglog(Js, [r["d"] for r in b[k]["rows"]], color=col, marker=mk, ms=4, lw=1.5, label=lab)
    ax.set_xlabel("charge J")
    ax.set_ylabel("split delta at least energy")
    ax.set_title("Part B toys: split (q = 0 sits on the range's bound, not drawn)", fontsize=9, color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax = fig.add_subplot(gs[0, 1])
    styles = ["-", "-", "-", "--", "-", "-"]
    sizes = [4, 7, 4, 4, 4, 4]
    for (k, lab), col, mk, ls, ms in zip(names, COLORS, marks, styles, sizes):
        ax.loglog(Js, [r["W"] for r in b[k]["rows"]], color=col, marker=mk, ms=ms, lw=1.5, ls=ls, label=lab,
                  mfc=("none" if k == "B2-q1" else col))
    ax.set_xlabel("charge J")
    ax.set_ylabel("rate Omega = J / 2I at least energy")
    ax.set_title("Part B toys: rate", fontsize=9, color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax = fig.add_subplot(gs[1, 0])
    for k, lab, col, mk in (("L", "toy L (inertia ~ split^2, mass term)", COLORS[0], "o"),
                            ("Q", "toy Q (kappa Delta^4)", COLORS[1], "s")):
        ax.loglog(Js, c21[k]["splits"], color=col, marker=mk, ms=4, lw=1.5, label=lab)
    ax.set_xlabel("charge J")
    ax.set_ylabel("split Delta at least energy")
    ax.set_title("C-21 toys in Part R's instrument: split (toy Z: below 1.2e-12, not drawn)", fontsize=9, color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax = fig.add_subplot(gs[1, 1])
    for k, lab, col, mk in (("L", "toy L", COLORS[0], "o"), ("Q", "toy Q", COLORS[1], "s"),
                            ("Z", "toy Z (inertia I0)", COLORS[2], "^")):
        ax.loglog(Js, c21[k]["rates"], color=col, marker=mk, ms=4, lw=1.5, label=lab)
    ax.set_xlabel("charge J")
    ax.set_ylabel("rate at least energy")
    ax.set_title("C-21 toys: rate", fontsize=9, color=INK)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax = fig.add_subplot(gs[2, :])
    v = S["section_13"]
    stored = [r for r in v["record_71_1"]["reading_b"]]
    ax.plot([r["J"] for r in stored], [r["barrier_b"] for r in stored], color=COLORS[0], lw=1.5, marker="o", ms=3,
            label="M5.71.1's stored reading (b), 42 charges")
    sc = [r for r in v["readings"] if r["J"] >= 0.02]
    ax.plot([r["J"] for r in sc], [r["barrier_b"] for r in sc], ls="none", marker="D", ms=8, mfc="none",
            mec=COLORS[1], mew=1.5, label="this run, saddle reading (the string of 40 images agrees)")
    rev = [(0.0, 0.289), (0.02, 0.277), (0.1, 0.231), (0.3, 0.132), (0.5, 0.058)]
    ax.plot([x for x, _ in rev], [y for _, y in rev], ls="none", marker="x", ms=8, color=COLORS[2], mew=1.5,
            label="the review, version 2.0 (Sec. 6)")
    ax.plot([v["end"]["deciding"]["J_star"]] * 2, [0.0, 0.12], color=COLORS[3], lw=1.5, ls="--",
            label="the frozen continuation's end, 0.78850 (no word)")
    ax.plot([v["end"]["own_fold"]["bracket"][0]] * 2, [0.0, 0.12], color=COLORS[4], lw=1.5, ls=":",
            label="the clock's own fold, 0.78662 (printed)")
    ins = ax.inset_axes([0.62, 0.3, 0.27, 0.24])
    ins.axvline(v["end"]["deciding"]["J_star"], color=COLORS[3], lw=1.5, ls="--")
    ins.axvline(v["end"]["own_fold"]["bracket"][0], color=COLORS[4], lw=1.5, ls=":")
    ins.set_xlim(0.7855, 0.7895)
    ins.set_yticks([])
    ins.set_xticks([0.786, 0.787, 0.788, 0.789])
    ins.set_xlabel("charge J (enlarged)", fontsize=7)
    style(ins)
    ins.tick_params(labelsize=7)
    ax.set_xlabel("charge J")
    ax.set_ylabel("barrier above the clock")
    ax.set_title("Section 13: the barrier of the clock branch on the chart (E1)", fontsize=9, color=INK)
    ax.set_xlim(-0.02, 0.85)
    ax.set_ylim(0.0, 0.31)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_rigid(S, path):
    vs = S["part_R"]["variants"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    labels = []
    for i, v in enumerate(vs):
        sp_ = [s["split"] for s in v["starts"] if s["met"]]
        n = len(sp_)
        xs = [i + 0.25 * ((k + 0.5) / n - 0.5) for k in range(n)]
        iv = v["starts"][0]["interval"]
        ax.plot([i - 0.2, i + 0.2], [iv[1], iv[1]], color=COLORS[1], lw=2, label="interval of (Ra)" if i == 0 else None)
        ax.plot([i - 0.2, i + 0.2], [iv[0], iv[0]], color=COLORS[1], lw=2)
        ax.plot([i, i], iv, color=COLORS[1], lw=1, ls=":")
        ax.plot(xs, sp_, ls="none", marker="o", ms=5, color=COLORS[0],
                label="met starts (20 per variant)" if i == 0 else None)
        ax_lab = {2: "c", 0: "a", 1: "b"}[v["starts"][0]["axis"]]
        labels.append(f"R-{v['kind']}\nI = {tuple(v['inertia'])}\naxis {ax_lab} along e_L")
    ax.set_xticks(range(len(vs)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("split Delta of the average (turning frame)")
    ax.set_xlabel("variant of the long axes (lambda = 0.25; the selection ran at the charge J = 1 alone)")
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ============================================================================ the page's tables
def code_map():
    rows = [
        ("(F1), (F2), the five identities", "sym_identities, integrate_orbit, fradkin", "m5_71_2_orbit.py"),
        ("(F3), a6", "averaged_tensors, a6_numeric", "m5_71_2_orbit.py"),
        ("(F4), the splits", "splits", "m5_71_2_orbit.py"),
        ("the exponent rule (C-12)", "exponent_rule, leading_exponent, slope_mp", "m5_71_2_orbit.py"),
        ("a1 to a4, the single orbit", "part_single_orbit, a1_numeric, a3_numeric", "m5_71_2_orbit.py"),
        ("(d), (e)", "part_d, count_e", "m5_71_2_orbit.py"),
        ("(F5) on members, both tensors", "both_tensors, ens_A, ens_J, ens_X", "m5_71_2_class.py"),
        ("(A1), (A2a), (A2b): the steps", "steps_A1, steps_A2a, steps_A2b, check_steps", "m5_71_2_class.py"),
        ("(A1): the search and equality", "search_bound, bound_ratio, attaining_ensemble, sample_attaining",
         "m5_71_2_class.py"),
        ("Sel-min, the 48-variable instrument", "Instrument, class_problem, run_selection, classify_start",
         "m5_71_2_class.py"),
        ("the refutation path at 50 digits", "eval_parts_50", "m5_71_2_class.py"),
        ("(F7), T-inst on circles", "circles, coherence, turning_dev, circles_closed", "m5_71_2_class.py"),
        ("(R1), (R2)", "remarks", "m5_71_2_class.py"),
        ("the claim", "part_claim", "m5_71_2_class.py"),
        ("(F8), the entity", "body_tensor, entity_tensor, I_of, sym_entity", "m5_71_2_rigid.py"),
        ("(F9)", "sym_F9", "m5_71_2_rigid.py"),
        ("the rigid-body integrator", "integrate_body, rigid_turn_dev", "m5_71_2_rigid.py"),
        ("(Ra), (Rb), (Rc): the steps", "steps_Ra, steps_Rb, steps_Rc, rc_measure", "m5_71_2_rigid.py"),
        ("(Ra): the searches", "energy_charge, single_state_bound, search_free, search_pin, equality_states",
         "m5_71_2_rigid.py"),
        ("the selection on R", "PinProblem, FreeProblem, run_starts, read_met_start, set_reader", "m5_71_2_rigid.py"),
        ("(R3), (R4)", "remarks_R", "m5_71_2_rigid.py"),
        ("Part R", "part_R", "m5_71_2_rigid.py"),
        ("(F6), the toys and the law rule", "toy, select_1v, law_rule", "m5_71_2_conditions.py"),
        ("B2, B3, B5, B4", "derive_B2, derive_B3, derive_B5, B4_statement", "m5_71_2_conditions.py"),
        ("the statuses on C and R", "statuses", "m5_71_2_conditions.py"),
        ("section 13, sympy", "sym_saddle, metric_eigs", "m5_71_2_v2_check.py"),
        ("section 13, readings and the end", "read_at, read_end, own_clock_continuation", "m5_71_2_v2_check.py"),
        ("C-29's guards", "grad_guard, energy_guard", "m5_71_2_v2_check.py"),
        ("E_J, its gradient and Hessian (frozen)", "Grad1", "m5_71_1_ldg.py"),
        ("reading (b), the string, J_* (frozen)", "saddle_reading, string_saddle, continue_clock_2d",
         "m5_71_1_ldg.py"),
        ("the checks", "c_1 to c_29", "m5_71_2_controls.py"),
        ("the words", "word_part, word_v2, words_from_files", "m5_71_2_controls.py"),
        ("the driver, the freeze, the compare", "run_sequence, freeze, compare_reads", "m5_71_2_run.py")]
    out = []
    for term, funcs, script in rows:
        text = (HERE / script).read_text().splitlines()
        links = []
        for fn in re.split(r",\s*", funcs):
            name = fn.split()[0]
            ln = next((k + 1 for k, t in enumerate(text) if re.match(rf"(def|class) {re.escape(name)}\b", t)), None)
            links.append(f"[`#L{ln}`](../scripts/{script}#L{ln})" if ln else "")
        out.append((term, ", ".join(f"`{x.strip()}`" for x in re.split(r",\s*", funcs)), f"`{script}` "
                    + ", ".join(x for x in links if x)))
    return out


def md_table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |")
    return "\n".join(lines)


def tables_md(S):
    out = []
    out.append("## code map\n\n" + md_table(["Term Or Rule", "Function", "Script And Line"], code_map()))
    out.append("## checks\n\n" + md_table(
        ["Check", "Parts", "Tries", "Met", "Read", "Plan Time", "Failing Input, As It Read", "Guards"],
        [(c["check"], c["parts"], f"{c['tries_counted']} counted, {c['tries_not_met']} not met",
          g(c["met"]), c["numbers"], c["plan_time"], f"{c['failing_input']}: {c['failing_input_read']}",
          c["guards"]) for c in S["checks"]]))
    w = S["words"]
    so = S["single_orbit"]["statements"]
    out.append("## single orbit\n\n" + md_table(["Statement", "Symbolic", "Numeric", "Word"], [
        ("a0", g(so["a0"]["sym_ok"]), "C-1 to C-5", w["single_orbit"]["a0"]["word"]),
        ("a1", g(so["a1"]["sym_ok"]), f"within {g(so['a1']['numeric']['max_rel'], 3)} (bar 1e-9)",
         w["single_orbit"]["a1"]["word"]),
        ("a2", g(so["a2"]["sym_ok"]), f"within {g(so['a2']['numeric']['max_rel'], 3)} (bar 1e-9)",
         w["single_orbit"]["a2"]["word"]),
        ("a3", g(so["a3"]["sym_ok"]), f"a within {g(so['a3']['numeric']['max_err'], 3)} (bar 1e-8)",
         w["single_orbit"]["a3"]["word"]),
        ("a4", g(so["a4"]["sym_ok"]), f"within {g(so['a4']['numeric']['max_rel'], 3)} (bar 1e-9)",
         w["single_orbit"]["a4"]["word"]),
        ("a6", g(so["a6"]["sym_ok"]), f"within {g(so['a6']['numeric']['max_dev'], 3)} (bar 1e-10)",
         w["single_orbit"]["a6"]["word"]),
        ("d1", g(S["d"]["statements"]["d1"]["sym_ok"]), "C-15", w["single_orbit"]["d1"]["word"])]))
    rows = []
    for o in ("fixa_splits", "fixE_splits", "fixL_splits"):
        for L_, d in S["single_orbit"]["printed"]["a5"][o]:
            rows.append((o.split("_")[0], g(L_, 6), g(d, 10)))
    out.append("## a5\n\n" + md_table(["Fixing", "L", "delta_M"], rows))
    for part in ("A1_steps", "A2a_steps", "A2b_steps"):
        st = S["claim"][part]["steps"]
        out.append(f"## {part}\n\n" + md_table(["#", "Step", "Kind", "Scope", "Symbolic", "Numeric"], [
            (k + 1, s["name"], s["kind"], s["scope"], g(s.get("sym_ok")),
             (g(s["num_worst_rel"], 3) if "num_worst_rel" in s else g(s.get("num_worst"), 3) if "num_worst" in s
              else "rests on: " + ("; ".join(s.get("rests_on", [])) or "none listed") + "; numerical side: "
              + str(s.get("numerical_side")))) for k, s in enumerate(st)]))
    for part in ("Ra_steps", "Rb_steps", "Rc_steps"):
        st = S["part_R"][part]["steps"]
        out.append(f"## {part}\n\n" + md_table(["#", "Step", "Kind", "Scope", "Symbolic", "Numeric"], [
            (k + 1, s["name"], s["kind"], s["scope"], g(s.get("sym_ok")),
             (g(s["num_worst_rel"], 3) if "num_worst_rel" in s else g(s.get("num_worst"), 3) if "num_worst" in s
              else "rests on: " + "; ".join(s.get("rests_on", [])) + "; numerical side: "
              + str(s.get("numerical_side")))) for k, s in enumerate(st)]))
    c = S["claim"]
    out.append("## A1 search\n\n" + json.dumps(c["A1_search"], indent=1))
    out.append("## A1 equality members\n\n" + md_table(
        ["Delta / sigma", "Closed Ratio", "Sampled Ratio", "A_bar Split Delta", "X_bar(0) Split Delta",
         "X_bar Largest Change", "Turns Rigidly"],
        [(e["ratio"], g(e["closed_ratio"], 17), g(e["sampled"]["bound_ratio"], 17),
          g(e["member"]["A_split"]["Delta"], 6), g(e["member"]["X_split_t0"]["Delta"], 6),
          g(e["member"]["X_turning_frame_largest_change"], 4), g(e["member"]["X_turns_rigidly"]))
         for e in c["A1_equality"]]))
    out.append("## A2 attained members\n\n" + md_table(
        ["c_h", "A_bar Delta", "X_bar(0) Delta", "delta_M Of X_bar", "delta_R Of X_bar", "Largest Change",
         "J_par", "J_kin Of X_bar", "Sampled c_h"],
        [(a["c_h"], g(a["member"]["A_split"]["Delta"], 3), g(a["member"]["X_split_t0"]["Delta"], 6),
          g(a["member"]["X_split_t0"]["dM"], 6), g(a["member"]["X_split_t0"]["dR"], 6),
          g(a["member"]["X_turning_frame_largest_change"], 3), g(a["member"]["J_par"]),
          g(a["member"]["J_kin_of_X_at_w"], 6), f"{g(a['sampled']['ch']['est'], 5)} +- {g(a['sampled']['ch']['se'], 2)}")
         for a in c["A2_attained"]]))
    fs = c["A2_free"]["stats"]
    out.append("## A2 free stats\n\n" + json.dumps(fs, indent=1))
    hr = []
    for h in c["A2_held"]:
        s = h["stats"]
        hr.append((g(h["J"], 3), g(h["eigvec"]), h["n_met"], h["n_refutation_path"], g(s["eta_max"], 2),
                   g(s["Delta_over_sigma_max"], 3), g(s["split_over_its_bar_max"], 3), g(h["largest_off_diag"], 3)))
    out.append("## A2 held\n\n" + md_table(["J", "Eigenvector Constraint", "Met", "Refutation Path", "eta Max",
                                            "Delta / sigma Max", "Split / Its Bar Max", "Largest Off-Diagonal"], hr))
    out.append("## remarks\n\n" + json.dumps({k: dict(same_charge=v["same_charge"], splits_differ=v["splits_differ"],
                                              ensembles=[(e["ensemble"], e["Delta_closed"], e["dM_closed"],
                                                          e["J_closed"]) for e in v["ensembles"]])
                                              for k, v in c["remarks"]["R1"].items()}, indent=1)
               + "\n" + json.dumps(c["remarks"]["R2"]) + f"\nlog chart factor {c['log_chart_factor']!r}")
    R = S["part_R"]
    vr = []
    for v in R["variants"]:
        st = v["starts"]
        vr.append((v["kind"], str(tuple(v["inertia"])), g(v["I_least"]), g(v["E_least"], 8), g(v["rate_least"], 8),
                   v["n_met"], str(st[0]["interval"]), f"[{g(v['reader']['interval'][0], 4)}, "
                   f"{g(v['reader']['interval'][1], 4)}]", v["reader"]["reads"],
                   g(max(s["eta"] for s in st), 2), g(v["met_rate_rel_dev_max"], 2), g(v["met_turning_max"], 2),
                   g(v["met_period_average_split_max"], 2), ",".join(sorted(set(str(s["axis"]) for s in st)))))
    out.append("## R variants\n\n" + md_table(
        ["Variant", "Inertia", "I Least", "E Least", "Rate", "Met", "Interval Of (Ra)", "Met Splits", "Reads",
         "eta Max", "Rate Dev Max", "Turning Max", "Period Average Split Max", "Axis"], vr))
    out.append("## R searches\n\n" + json.dumps(R["searches"]) + "\n" + json.dumps(R["equality_states"]) + "\n"
               + json.dumps(R["remarks"]) + "\nIc_vs_8lam2 " + json.dumps([v["Ic_vs_8lam2"] for v in R["variants"]]))
    jk = [s["J_kin_over_J_par"] for v in R["variants"] if v["kind"] == "pin" for s in v["starts"]]
    ct = [s["c_theta"] for v in R["variants"] if v["kind"] == "pin" for s in v["starts"]]
    cv = [s["charge_vs_inertia_rate"] for v in R["variants"] if v["kind"] == "pin" for s in v["starts"]]
    out.append(f"## Rb\n\nJ_kin/J_par {g(min(jk), 4)} to {g(max(jk), 4)}; c_theta {g(min(ct), 4)} to {g(max(ct), 4)}; "
               f"charge vs inertia x rate max {g(max(cv), 3)}")
    B = S["part_B"]
    br = []
    for k, t in B["toys"].items():
        rr = t["rule"]
        br.append((k, rr["reads"], g(rr.get("split_slope"), 9), g(rr.get("rate_slope"), 9),
                   g(t["rows"][0]["d"], 6), g(t["rows"][0]["W"], 7)))
    out.append("## B toys\n\n" + md_table(["Toy", "Reads", "Split Slope", "Rate Slope", "Split At 1e-10",
                                           "Rate At 1e-10"], br)
               + "\n\n" + json.dumps({k: B[k] for k in ("B2_derivation", "B3_derivation", "B5_derivation", "B4",
                                                        "together", "B5_toy", "toy_charges")}, indent=1))
    st = []
    for k, v in B["statuses"].items():
        st.append((k, v["status"], v["cites"], v["expected"]))
    out.append("## B statuses\n\n" + md_table(["Condition", "Status", "Cites", "Expected"], st))
    out.append("## words conditions\n\n" + json.dumps(S["words"]["conditions"], indent=1))
    out.append("## d\n\n" + json.dumps(S["d"], indent=1))
    out.append("## e\n\n" + json.dumps(S["e"], indent=1))
    v = S["section_13"]
    out.append("## s13\n\n" + md_table(["Number", "Version 2.0", "Bar", "Deciding Path", "Second Path",
                                        "Units Of Bar", "Word"],
                                       [(r["number"], r["review"], r["bar"], r["deciding"], r["second"],
                                         g(r["units_of_bar"], 4) if r["units_of_bar"] is not None else "",
                                         r["word"]) for r in v["table"]]))
    rr = []
    for r in v["readings"]:
        rr.append((g(r["J"], 3), repr(r["barrier_b"]), str([round(x, 10) for x in r["saddle"]["x"]]),
                   "/".join(r["saddle"]["ends"]), r.get("string", {}).get("iters", ""),
                   g(r.get("C29_grad_worst"), 3), g(r["C29_energy"]["diff"], 2)))
    out.append("## s13 readings\n\n" + md_table(["J", "Barrier (Reading b)", "Saddle (S, delta)", "Descent Ends",
                                                 "String Iterations", "C-29 Gradient", "C-29 Energy"], rr))
    out.append("## s13 end\n\n" + json.dumps(v["end"], indent=1))
    out.append("## s13 printed\n\n" + json.dumps(v["printed"]["envelope_v2"]) + "\n" + json.dumps(
        v["record_71_1"]["reading_b"][:3] + v["record_71_1"]["reading_b"][-3:]))
    rd = S["reads"]
    out.append("## reads\n\n" + json.dumps({k: rd[k] for k in ("read_1", "read_2", "read_3", "compare_1_2")},
                                           indent=1) + "\n" + json.dumps(
        {k: rd["compare_2_3"][k] for k in ("compared", "differences_by_file", "differences_by_branch")}, indent=1)
               + "\n" + json.dumps(rd["defects_between_tries"], indent=1))
    out.append("## deviations\n\n" + md_table(["#", "The Plan's Sentence", "The Reading Taken", "Direction"],
                                              [(k + 1, d["plan_sentence"], d["reading"], d["direction"])
                                               for k, d in enumerate(S["deviations"])]))
    out.append("## seeds\n\n" + json.dumps(S["seeds"], indent=1))
    out.append(f"## report sha256\n\n{S['report_script']['sha256']}")
    return "\n\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(KDIR))
    ap.add_argument("--summary", required=True)
    ap.add_argument("--plots", required=True)
    ap.add_argument("--tables", required=True)
    a = ap.parse_args()
    L = load_run(a.run)
    plan = RESEARCH / "tasks" / "m5_71_2_task_details.md"
    s711 = load_json(RESEARCH / "data" / "m5_71_1_summary.json")
    S = build_summary(L, plan, s711, sha(__file__))
    Path(a.summary).write_text(json.dumps(S, indent=1) + "\n")
    plot_selection(S, Path(a.plots) / "m5_71_2_selection.png")
    plot_rigid(S, Path(a.plots) / "m5_71_2_rigid.png")
    Path(a.tables).write_text(tables_md(S))
    print(f"summary {Path(a.summary).stat().st_size} bytes; record read {L['read']}; identity {L['ident']}")


if __name__ == "__main__":
    main()
