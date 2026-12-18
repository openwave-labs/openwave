"""M5.71.4, bodies that can stretch, in an elastic medium, against the clock law (m5_71_4_task_details.md, TASK
PLANNING sections 1 to 7): the members, the claims, the checks K-1 to K-8, the words from one function of the result
files, and the driver.

EQUATIONS FIRST (the plan's numbering)
--------------------------------------
    (N1)  T = (m/2) tr(F'^T F'),  F = B U,  B the turn of the body,  U = U^T > 0;  in the cross-section
          F = R(alpha) diag(p, q) R(-beta),  chi = alpha - beta,  the split delta = p - q,  s = p + q.
    (N2)  L = dT/d(alpha'),  C = dT/d(beta');  from F: L = m tr(F'^T G F),  C = -m tr(F'^T F G).
    (N3)  T_turn = (L + C)^2 / (4 m delta^2) + (L - C)^2 / (4 m s^2).
    (N4)  Q = (F F^T)^(1/2) = B U B^T, standing at alpha with the split delta.
    The springs: W(F) = < f(|F n| / r0(n)) >_n,  f(1) = f'(1) = 0,  f''(1) = k;  r0 = 1 in the cross-section,
          r0(n) = |diag(1, 1, ell) n| in three dimensions.  Laws: Hooke (k/2)(r - 1)^2 and (k/8)(r^2 - 1)^2, the
          general one through k3 = f'''(1), k4 = f''''(1).
    The locks: to the displacement, kappa (3 - tr B) (cross-section: 2 kappa (1 - cos chi)); on the twist about the
          material axis only, 2 kappa (1 - cos psi); to the neighbors, (kappa/2) sum (3 - tr(B_k^T B_l)).
    The members at fixed charge (section 2): free and neighbor-locked, L held with C free:
          E = W + L^2 / (m (delta^2 + s^2));  displacement-locked, J = L + C held, P = L - C free:
          E = J^2 / (4 m delta^2) + P^2 / (4 m s^2) + W + 2 kappa (1 - cos chi);  irrotational, C = 0:
          E = (L^2 / 4 m)(1/delta^2 + 1/s^2) + W.  B2: I_eff = J^2 / (4 T_min) on 0 < delta <= 1 at s = 2.
    Three dimensions: locked members  E = W(U) + lock(B) + J^2 / (2 m |[G, F]|^2);  no lock, the vector L = J e_L held:
          E = W(U) + (J^2 / 2) e_L^T I_rig(F)^(-1) e_L,  I_rig = m (tr(F F^T) 1 - F F^T).
    The threshold of part 5:  kappa_c = (1/2) m (ell^2 + 1) Omega_c^2,  Omega_c^2 = c / m,
          c = (k/8) < (n_x^2 - n_y^2)^2 / r0^4 >.
    (N5)  w = mu_e |dev(G - P)|^2 + (K_e/2) tr(G - P)^2 + mu_c |skew(G - P)|^2 + mu_m |dev P|^2 + (K_m/2) tr(P)^2
          + (A/2) |grad P|^2,  t = (rho/2) xi'^2 + (m/2) |P'|^2,  G = grad xi,  k -> (2/a) sin(k a / 2).
          omega0 = sqrt(2 (mu_e + mu_m) / m);  D in omega = omega0 + D k^2 / 2, per branch m about k:
          D_0 = (A + 8 mu_e^2 / (3 rho omega0^2)) / (m omega0),  D_1 = (A + 2 mu_e^2 / (rho omega0^2)) / (m omega0),
          D_2 = A / (m omega0).
    Amendment 1 (section 10; the switches AMEND, all on): the gap of the body's turn sqrt(kappa / m),
          mu_c = kappa / (2 a^3); 6b read along e_L only (one wave, D_2), across e_L the bends and the split's weights
          3/8, 1/2, 1/8 printed; the round body held in the medium at r = mu_e / mu_m:
          q4(r) = c4 - b^T Q^-1 b / (4 (1 + r)); 6c on q_j = (2/a) sin(k_j a / 2) along five directions and a grid of
          the zone, a wave counting where |<wave, split>|^2 >= OVERLAP_BAR; the second harmonic's rule, with
          Z = S1 + i S2: Z Z = 0, tr(Z Z) = 0, (Z Z* + Z* Z) / 2 = 1 - e_L e_L^T (static).

EQUATION-TO-CODE MAP
--------------------
    shared tools                 own_dirs, CodeFault, need_finite, jsonable, write_json, sha256_file, rng_for,
                                 plan_hash, AMEND, gap_num, mu_c_of_kappa
    the steps (M5.71.3 sec. 5)   FACTS, sym_zero, check_step, check_steps, step_word, STEP_POINTS, STEP_REL, SEED
    the readers (K-4)            law_rule, read_B1 to read_B5, read_conditions, read_count; load_readers_713,
                                 synthetic_records, toy_inertia_record
    (N1) to (N4)                 steps_part1 (1.N1, 1.N3, 1.N4), L_C_num, _F2num, _F2dot
    the springs, cross-section   law_g, W2 (on the changes u = p - 1, v = q - 1), to_ds
    the members, cross-section   Member2D (energy, kinetic, rate, t_min_unit), relaxed_in_S, clock_start_2d, start_2d,
                                 free_zero_profile, member2d_record; steps_part2, steps_part3
    Newton, the global least     grad_tol, newton, global_least (K-5), summarize_run
    part 4                       per_angle_poly, avg_taylor, relaxed_quartic_from, relaxed_quartic_claim, _mp_quartic,
                                 steps_part4; ring_coeffs (K-3)
    three dimensions (part 5)    sphere_nodes, W3, Body3D (energy, zero_modes, retract), quat_of, rodrigues, gen,
                                 clock3d_start, start3d, body3d_clock, schur_tilts, long_axis_tilt, threshold_kappa,
                                 thresholds_3d, body3d_record, c3_closed, omega_c3, kappa_c_formula, steps_part5
    5a                           _chain_turns, lock_energies, steps_part5a
    (E1), K-6 first value        E1Tensor, u5_of
    (N5), the waves (part 6)     stiffness, mass_half_inv, lattice_q, lattice_qvec, omega0, poly_parts, w_real,
                                 chain_matrix, formula_spectrum (K-8), long_wave_speeds, dev_basis_P,
                                 effective_matrix, D_closed, rot_generator12, sectors, split_vectors,
                                 second_harmonic_vectors (first wording), content_name, spectrum_at, radial_crossings,
                                 overlap_at, zone_points, channel_finds, channel_word, channel_trends, read_6b,
                                 round_body_quartic, sym_effective, stiffness_mp, bends_exact, steps_part6,
                                 second_harmonic_step
    the count (part 7)           count_relations (per member), count_tally, steps_part7
    the integrator (K-2, K-7)    integrate_2d, turn_time
    the parts, the checks        part_1 to part_7, check_K1 to check_K8
    the words                    GUARDS, ROUTES, words_from_files, sign_word, within_word, expected_words, beside
    the driver                   freeze, verify_frozen, run_sequence, status, launch

MODES
-----
    python3 -I m5_71_4_stretch.py --selftest      (every reader, check and part on constants of its own, the driver
                                                   end to end on them, under the run folder's selftest/)
    python3 -I m5_71_4_stretch.py --selftest-fast (the same without the slowest steps and without the end to end)
    add --first-wording to either selftest: the plan's first wording (AMEND all off) in place of amendment 1
    python3 -I m5_71_4_stretch.py --freeze        (copies this script and M5.71.3's readers, pinned, to
                                                   <run folder>/scripts_frozen, with the manifest)
    python3 -I m5_71_4_stretch.py --launch        (starts the frozen copy with --run, detached: driver_log.txt,
                                                   driver_pid.txt)
    python3 -I <run folder>/scripts_frozen/m5_71_4_stretch.py --run
    python3 -I m5_71_4_stretch.py --status
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
FROZEN = HERE.name == "scripts_frozen"
KDIR = HERE.parent if FROZEN else HERE.parent / "checkpoints" / "m5_71_4" / "run"
RDIR = KDIR.parents[2]
SCRIPT_NAME = "m5_71_4_stretch.py"
READERS_713 = "m5_71_3_readers.py"
READERS_713_PIN = "3a2b7b0984ff2c23f3b107722ad05988fd5e335c20baf428a8ed271e1eb7bf81"


def own_dirs(kdir=None):
    """caches, bytecode and temporary files under the run folder"""
    cache = Path(kdir or KDIR) / "cache"
    for sub in ("tmp", "mpl", "pycache"):
        (cache / sub).mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(cache / "pycache")
    os.environ["TMPDIR"] = str(cache / "tmp")
    os.environ["MPLCONFIGDIR"] = str(cache / "mpl")
    os.environ["PYTHONPYCACHEPREFIX"] = str(cache / "pycache")
    tempfile.tempdir = str(cache / "tmp")


own_dirs()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from fractions import Fraction  # noqa: E402

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

EPS = float(np.finfo(float).eps)
SEED = 71411           # section 5: the seed
STEP_POINTS = 200      # an identity's numerical side: 200 random points
STEP_REL = 1e-10       # within 1e-10 relative
MAX_TRIES = 3          # a check not met after three tries gives no word


# ============================================================================ shared tools
class CodeFault(Exception):
    """a value not finite where a finite one is required, or a state the code does not handle"""


def need_finite(x, name):
    a = np.asarray(x, dtype=complex if np.iscomplexobj(x) else float)
    if not np.all(np.isfinite(a)):
        raise CodeFault(f"{name}: not finite")
    return x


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
    if isinstance(x, (complex, np.complexfloating)):
        return [jsonable(float(np.real(x))), jsonable(float(np.imag(x)))]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, mp.mpf):
        return mp.nstr(x, 30)
    if x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path, obj):
    """atomic: a temporary file, flushed, then renamed"""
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


def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(cond)


def _nonfinite(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _nonfinite(v, f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _nonfinite(v, f"{path}[{i}]")
    elif isinstance(x, (float, np.floating)) and not math.isfinite(float(x)):
        yield path


# ============================================================================ the constants
# The plan's constants (sections 1 to 5). The selftest runs on OWN: other springs, body length, charges, locks and
# waves. A further try of a check may change a defect of the script, never these (their hash is recorded).
LAW_JS_PLAN = tuple(float(10.0 ** (-10 + i / 10)) for i in range(11)) + tuple(float(10.0 ** e) for e in range(-8, -2))
PLAN = dict(
    name="plan",
    k=1.0, m=1.0, ell=2.0,
    laws=("hooke", "r2"),
    kappas=(1e-2, 1.0, 1e2),                 # kappa / k, the displacement lock (section 3); read also for part 5
    neighbor_kappa=1.0,                      # kappa / k of the second lock (its energy is zero on bodies alike)
    law_Js=LAW_JS_PLAN,                      # the 17 charges of the law (M5.71.3's rule)
    tilt_Js=(1e-6, 1e-4, 1e-2),              # the tilts (section 5)
    k6_kappa=0.1,                            # K-6: the full lock at kappa = 0.1 k
    e1=(-1.0, 1.0, 1.0),                     # K-6: M5.71.3's uniform tensor, (E1) at the textbook constants
    waves_units=dict(mu_e=1.0, K_e=1.0, rho=1.0, a=1.0),
    grid=dict(mu_c=(0.0, 0.3, 1.0, 3.0), mu_m=(0.25, 1.0, 4.0), A=(0.0, 0.05, 0.2, 1.0), m=(0.08, 0.25, 1.0, 4.0)),
    k8=dict(mu_e=1.0, K_e=1.0, mu_c=1.0, mu_m=1.0, K_m=1.0, rho=1.0, m=1.0, a=1.0, A=0.2, N=64),
    k7_J=1e-3,                               # K-7: the locked clock at the largest charge of the law, kappa = k
    printed=dict(k6_held_plan=0.072, k6_no_pull_plan=0.200, k8_speeds_plan=(0.7071, 1.0801), kappa_c_plan=None),
)
LAW_JS_OWN = tuple(float(10.0 ** (-10 + 0.1 * i ** 1.0)) * (1.0 if i in (0, 10) else 1.03) for i in range(11)) + \
    tuple(float(x) for x in (3e-8, 2e-7, 4e-6, 3e-5, 2.5e-4, 8e-4))
OWN = dict(
    name="own",
    k=1.7, m=0.6, ell=1.6,
    laws=("hooke", "r2"),
    kappas=(4e-3, 0.7, 40.0),
    neighbor_kappa=0.6,
    law_Js=LAW_JS_OWN,
    tilt_Js=(3e-6, 5e-4, 2e-2),
    k6_kappa=0.15,
    e1=(-0.8, 1.2, 0.9),
    waves_units=dict(mu_e=1.3, K_e=0.8, rho=1.1, a=1.2),
    grid=dict(mu_c=(0.5, 2.0), mu_m=(0.4, 2.5), A=(0.0, 0.1), m=(0.15, 2.0)),
    k8=dict(mu_e=1.3, K_e=0.8, mu_c=0.6, mu_m=0.7, K_m=1.9, rho=1.1, m=0.45, a=1.2, A=0.15, N=64),
    k7_J=8e-4,
    printed=dict(),
)
N_TH = 256             # the cross-section's average over directions: trapezoid on 256 directions
N_Z, N_PHI = 40, 80    # the sphere: Gauss-Legendre in cos(theta) times 80 azimuths
GRAD_REL = 1e-10       # a start has converged when its projected gradient is at or below this times its scale
ULP_FACTOR = 16        # plus the gradient's change over this many roundings of the state (grad_tol)
RES_EPS = 64 * EPS     # the resolution of an energy: this times the sum of the magnitudes of its terms
N_STARTS_2D = 20       # the starts of the cross-section's global least (at least 3 converged, section "lessons")
MIN_CONVERGED = 3
B5_CONVERGED = 20      # B5: the global least among the clock and at least 20 converged starts (section 2)
B5_MAX_STARTS = 60
MAX_NEWTON = 300
TWIST_GUARD = 1e-2     # the twist lock: the swing-twist split is singular where the body is turned upside down
                       # (w^2 + z^2 = 0); states within w^2 + z^2 < TWIST_GUARD are outside the member's domain
B2_FAMILY = tuple(float(i) / 40 for i in range(1, 41))   # 0 < delta <= 1 at p + q = 2
DELTA_PROFILE = tuple(float(x) for x in np.geomspace(1e-4, 1.0, 41))  # the free member: energy at delta and at 0
TURNS = 50             # K-2, K-7: 50 turns of the clock's rate
K3_BAR = 1e-8          # K-3
K6_BAR = 0.02          # K-6, the second value: within 2 %
K6A_BAR = 0.02         # K-6, the first value: 2 % (amendment 1, point 6; the first wording stated no bar)
K7_BAR = 1e-6          # K-7
K8_BAR = 1e-10         # K-8
KC_HELD_BAR = 0.01     # part 5: kappa_c within 1 % of the computed threshold, the stretch held
KC_RELAXED_BAR = 0.05  # part 5: the threshold with the stretch relaxed, printed, within 5 %
N_SCAN = 512           # 6c: the scan of the lattice's wave numbers on (0, pi/a]
# Amendment 1 of the plan (section 10, approved 2026-12-17): each point behind its own named switch, True = amended
# (the default, the plan that governs), False = the plan's first wording, kept reachable.
#   H1  the gap of the body's turn sqrt(kappa / m) (as written sqrt(2 kappa / m)); mu_c = kappa / (2 a^3) (as written
#       kappa / a^3)
#   H2  6b read along e_L only (the turning split is one wave there); across e_L the bends and the split's weights on
#       them printed, no word; the quartic of a round body held in the medium printed beside
#   H3  6c on the lattice's own wave vector in every direction: along e_L, across it on an axis, the two face
#       diagonals, the body diagonal, and a grid of the whole zone (as written: the two axes)
#   H4  a find counts only where the wave overlaps the turning split (OVERLAP_BAR); the turn about k listed beside (as
#       written: any wave of a sector the split feeds)
#   H5  the second harmonic: the selection rule as a step, no scan at 2 omega0 (as written: a scan at 2 omega0)
#   H6  K-6: the second known answer printed as computed from the body of section 1 (as written: the plan's 0.072
#       printed beside); the first value's bar 2 % as the plan's (as written: a reading)
AMEND = dict(H1=True, H2=True, H3=True, H4=True, H5=True, H6=True)
OVERLAP_BAR = 1e-10    # H4: |<wave, split>|^2 at or above this counts (round-off of a decoupled wave: about 1e-30)
ZONE_N = 12            # H3: points per half axis of the zone grid
D_DIRECTION_READING = "every_branch_fed"   # 6b as written, a direction's word when the split feeds branches of
                                           # different bends ("every_branch_fed": the common word, else NOT SHOWN;
                                           # "clock_mode": the bend of the turning split itself, its expectation)


def gap_num():
    """part 3: the factor under the root of the body's turn gap, sqrt(g kappa / m): 2 as written, 1 under H1"""
    return 1.0 if AMEND["H1"] else 2.0


def mu_c_of_kappa(kappa, a):
    """the lock of (N5) per unit volume for a lock kappa per body: kappa / a^3 as written, kappa / (2 a^3) under H1"""
    return kappa / ((2.0 if AMEND["H1"] else 1.0) * a ** 3)


def plan_hash(C):
    txt = json.dumps(jsonable(dict(C=C, N_TH=N_TH, N_Z=N_Z, N_PHI=N_PHI, GRAD_REL=GRAD_REL, RES_EPS=RES_EPS,
                                   starts=(N_STARTS_2D, MIN_CONVERGED, B5_CONVERGED, B5_MAX_STARTS), seed=SEED,
                                   bars=(K3_BAR, K6_BAR, K6A_BAR, K7_BAR, K8_BAR, KC_HELD_BAR, KC_RELAXED_BAR),
                                   held=(dict(AMEND), D_DIRECTION_READING, OVERLAP_BAR, ZONE_N, NEAR_BAR),
                                   turns=TURNS)), sort_keys=True)
    return hashlib.sha256(txt.encode()).hexdigest()


def rng_for(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED] + [int(k) for k in keys]))


# ============================================================================ the steps (M5.71.3, section 5)
FACTS = {
    "f1": "a rotation-invariant bilinear form on an irreducible representation is unique up to a factor",
    "f2": "a Lagrangian invariant under a one-parameter group conserves the group's Noether charge",
    "f3": ("a torque-free rigid body with three distinct positive moments turns steadily about each principal axis, "
           "stably about the axes of the largest and the smallest moment and unstably about the middle one"),
    "f4": "Taylor's theorem, and summation by parts on a periodic lattice",
    "f5": "the Gaussian integral",
    "f6": "an average under a weight invariant under a group is invariant under that group",
    "f7": "the triangle and Cauchy-Schwarz inequalities, and Lagrange's identity",
}
ALT = (sp.Rational(9, 7), sp.Rational(1, 11))  # the altered claimed side: rhs * 9/7 + 1/11


def sym_zero(d):
    """True only when sympy reduces d to the integer zero; an unevaluated result or an exception is never zero"""
    try:
        if isinstance(d, sp.MatrixBase):
            return all(sym_zero(e) for e in d)
        d = sp.sympify(d)
        if d == 0:
            return True
        e = sp.expand(d)
        if e == 0:
            return True
        e = sp.simplify(sp.trigsimp(sp.expand(sp.expand_trig(e))))
        return bool(e == 0)
    except Exception:  # noqa: BLE001  (a caught exception is never "verified")
        return False


def _alt(rhs):
    if isinstance(rhs, sp.MatrixBase):
        return rhs.applyfunc(lambda e: e * ALT[0] + ALT[1])
    return rhs * ALT[0] + ALT[1]


def check_step(st, rng, alter=False):
    """one step. identity (i): the definition's side against the claimed side, built independently, on general
    symbols by sympy, and an independent numerical side from the definitions at STEP_POINTS random points within
    STEP_REL relative. fact (ii), link (iii), computed. alter: the claimed side altered, so that the step must fail"""
    kind = st["kind"]
    if kind == "identity":
        try:
            lhs, rhs = st["sym"]()
            if alter:
                rhs = _alt(rhs)
            d = (sp.Matrix(lhs) - sp.Matrix(rhs)) if isinstance(lhs, sp.MatrixBase) else (lhs - rhs)
            sym_ok, sym_err = sym_zero(d), None
        except Exception as exc:  # noqa: BLE001
            sym_ok, sym_err = False, f"{type(exc).__name__}: {exc}"
        worst, num_ok = None, None
        if st.get("num") is not None:
            worst = 0.0
            for _ in range(st.get("n", STEP_POINTS)):
                out = st["num"](rng)
                lv, rv = np.asarray(out[0], complex), np.asarray(out[1], complex)
                if alter:
                    rv = rv * float(ALT[0]) + float(ALT[1])
                scale = out[2] if len(out) > 2 else max(float(np.max(np.abs(lv))), float(np.max(np.abs(rv))), 1e-300)
                worst = max(worst, float(np.max(np.abs(lv - rv))) / max(scale, 1e-300))
            num_ok = bool(worst <= st.get("rel", STEP_REL))
        ok = bool(sym_ok and (num_ok is None or num_ok))
        return dict(sym_ok=bool(sym_ok), sym_error=sym_err, num_worst_rel=worst, num_ok=num_ok, ok=ok,
                    numbers=st.get("num") is not None)
    if kind == "fact":
        named, hyp = st.get("fact") in FACTS, bool(st.get("hypotheses"))
        return dict(fact=st.get("fact"), fact_text=FACTS.get(st.get("fact")), hypotheses=st.get("hypotheses"),
                    ok=bool(named and hyp))
    if kind == "link":
        return dict(rests_on=list(st["rests_on"]), ok=None)
    if kind == "computed":
        r = st["fn"]()
        return dict(r, ok=bool(r.get("ok")))
    return dict(ok=False, why="a step of no known kind")


def check_steps(steps, alter=False):
    """every step; each numerical side draws from its own generator seeded with SEED; a link is checked when every
    step it rests on is"""
    out = []
    for st in steps:
        r = check_step(st, rng_for(0), alter=alter)
        out.append(dict(name=st["name"], kind=st["kind"], **r))
    byname = {s["name"]: s for s in out}
    missing = []
    for _ in range(len(out)):
        for s in out:
            if s["kind"] == "link":
                miss = [n for n in s["rests_on"] if n not in byname]
                missing += [(s["name"], n) for n in miss]
                s["ok"] = bool(not miss and all(byname[n].get("ok") for n in s["rests_on"]))
    return dict(steps=out, all_checked=all(s["ok"] for s in out), not_closed=[s["name"] for s in out if not s["ok"]],
                missing_links=sorted(set(missing)))


def step_word(res, names):
    """CONFIRMED when every named step was produced and checked; else NOT SHOWN with the steps named"""
    by = {s["name"]: s for s in (res or {}).get("steps", [])}
    miss = [n for n in names if n not in by]
    notc = [n for n in names if n in by and not by[n]["ok"]]
    if miss or notc:
        return dict(word="NOT SHOWN", missing=miss, not_closed=notc)
    return dict(word="CONFIRMED", steps=list(names),
                worst=max([by[n].get("num_worst_rel") or 0.0 for n in names] or [0.0]))


# ============================================================================ the readers, written again (K-4)
# The rules of M5.71.3's readers (its sections 4 and 6), written here; K-4 compares them with m5_71_3_readers.py.
EXP_BAR = 0.005
RATE_FLOOR = 1e-6
ZERO_SPLIT = 1e-12
FIXED_SPREAD = 1e-9
TOL_RIGID = 1e-8
TOL_UNIAX = 1e-12
TOL_RATIO = 1e-9
TOL_KE = 1e-14
REL_CURV = 1e-10


def _slope(Js, ys):
    Js, ys = np.asarray(Js, float), np.asarray(ys, float)
    if np.any(ys <= 0) or not np.all(np.isfinite(ys)):
        return None
    return float(np.polyfit(np.log(Js), np.log(ys), 1)[0])


def _lead_power(expr, J):
    expr = sp.sympify(expr)
    lt = sp.simplify(expr.as_leading_term(J))
    coeff, p = lt.as_coeff_exponent(J)
    return p, bool(coeff.has(J) or lt.has(sp.log))


def law_rule(Js, splits, rates, scale=1.0, closed=None):
    """ZERO AT EVERY CHARGE, FIXED AT EVERY CHARGE, THE LAW (exponent 1/2 over the lowest decade [1e-10, 1e-9] with
    11 charges, the rate's exponent 0, the rate above RATE_FLOOR, and the closed form's powers where given), NOT THE
    LAW, or NOT SHOWN (fewer than 11 charges in the lowest decade)"""
    Js, ds, Ws = np.asarray(Js, float), np.abs(np.asarray(splits, float)), np.asarray(rates, float)
    need_finite(ds, "law splits")
    if np.all(ds <= ZERO_SPLIT * scale):
        return dict(word="ZERO AT EVERY CHARGE", exponent=None)
    if np.min(ds) > ZERO_SPLIT * scale and (np.max(ds) - np.min(ds)) <= FIXED_SPREAD * np.max(ds):
        return dict(word="FIXED AT EVERY CHARGE", exponent=None, split=float(ds[0]))
    low = (Js >= 1e-10 * (1 - 1e-12)) & (Js <= 1e-9 * (1 + 1e-12))
    if low.sum() < 11:
        return dict(word="NOT SHOWN", why=f"{int(low.sum())} charges in the lowest decade, 11 needed")
    s_d, s_W = _slope(Js[low], ds[low]), _slope(Js[low], np.abs(Ws[low]))
    out = dict(split_slope=s_d, rate_slope=s_W, exponent=s_d)
    half = s_d is not None and abs(s_d - 0.5) <= EXP_BAR
    flat = s_W is not None and abs(s_W) <= EXP_BAR
    nonzero = bool(np.min(np.abs(Ws)) > RATE_FLOOR)
    sym_half = sym_flat = True
    if closed is not None and closed.get("split") is not None:
        p, lg = _lead_power(closed["split"], closed["J"])
        out["split_power"] = str(p)
        sym_half = bool(p == sp.Rational(1, 2) and not lg)
    if closed is not None and closed.get("rate") is not None:
        p, lg = _lead_power(closed["rate"], closed["J"])
        out["rate_power"] = str(p)
        sym_flat = bool(p == 0 and not lg)
    out["word"] = "THE LAW" if (half and flat and nonzero and sym_half and sym_flat) else "NOT THE LAW"
    return out


def _signs(values, scales=None, res=None):
    out = []
    for i, v in enumerate(values):
        r = res[i] if res is not None else (REL_CURV * scales[i] if scales is not None else None)
        out.append(None if r is None else (1 if v > r else (-1 if v < -r else None)))
    return out


def read_B1(rec):
    rows = rec.get("rows") or []
    if not rows:
        return dict(word="NOT SHOWN", why="no row on the selected set")
    uni = [r["J"] for r in rows if r["split"] <= TOL_UNIAX * r.get("scale", 1.0)]
    bad = [r["J"] for r in rows if not (r["rigid_residual"] <= TOL_RIGID)]
    if uni or bad:
        return dict(word="LACKS", uniaxial_at=uni[:20], not_rigid_at=bad[:20], n=len(rows))
    return dict(word="MET", n=len(rows), smallest_split=min(r["split"] for r in rows),
                largest_rigid_residual=max(r["rigid_residual"] for r in rows))


def read_B2(rec):
    if rec.get("step_routed") is False:
        return dict(word="NOT SHOWN", why=f"the family rests on {rec.get('needs_step')}, a step not in the route")
    fam = rec.get("family") or []
    if not fam:
        return dict(word="NOT SHOWN", why="no family")
    sp_ = np.array([f["split"] for f in fam], float)
    if np.max(sp_) - np.min(sp_) <= TOL_UNIAX * max(np.max(np.abs(sp_)), 1e-300):
        return dict(word="NOT READ", why="the split takes one value")
    ke = np.array([f["KE"] for f in fam], float)
    ref = np.array([f["I"] * f["Omega"] ** 2 for f in fam], float)
    need_finite(ke, "B2 KE")
    need_finite(ref, "B2 I W^2")
    scale = max(float(np.max(np.abs(ke))), float(np.max(np.abs(ref))), 1e-300)
    if np.all(np.abs(ke) <= TOL_KE * scale):
        return dict(word="LACKS", why="the kinetic energy vanishes on the family", subset=[])
    zr, zk = np.abs(ref) <= TOL_KE * scale, np.abs(ke) <= TOL_KE * scale
    und = zr & zk
    ratios = np.where(zr, np.nan, ke / np.where(zr, 1.0, ref))
    c0 = ratios[int(np.argmax(sp_))]
    same = np.isfinite(ratios) & (np.abs(ratios - c0) <= TOL_RATIO * abs(c0))
    subset = [float(sp_[i]) for i in range(len(fam)) if same[i]]
    bad = bool(np.any(zr & ~zk) or np.any(~zr & zk))
    fin = ratios[np.isfinite(ratios)]
    diff = dict(ratio_min=float(np.min(fin)) if fin.size else None, ratio_max=float(np.max(fin)) if fin.size else None,
                points_with_zero_I_and_nonzero_KE=int(np.sum(zr & ~zk)),
                points_with_zero_KE_and_nonzero_I=int(np.sum(~zr & zk)), points_inside_resolution=int(np.sum(und)))
    const = bool(np.all(same[~und]) and not bad and np.isfinite(c0) and c0 > 0)
    if not const:
        return dict(word="LACKS", difference=diff, subset=subset[:50], subset_size=len(subset), n=len(fam),
                    why=("the constant is not positive" if np.isfinite(c0) and c0 <= 0 else "the ratio varies or a "
                         "point vanishes on one side only"))
    if np.any(und):
        return dict(word="NOT SHOWN", why="points inside the resolution of both sides", difference=diff)
    return dict(word="MET", constant=float(c0), n=len(fam))


def read_B3(rec):
    s0, scale = rec.get("split_at_J0"), rec.get("scale")
    if s0 is None or scale is None:
        return dict(word="NOT SHOWN", why="no least value at J = 0, or no scale, recorded")
    if abs(s0) > TOL_UNIAX * scale:
        return dict(word="LACKS", why="the least value at J = 0 has a nonzero split", split=s0,
                    curvature=rec.get("curvature"))
    curv = rec.get("curvature")
    if curv is None:
        return dict(word="NOT SHOWN", why="no curvature along the split computed", reason=rec.get("curvature_why"))
    if rec.get("curvature_exact"):
        return dict(word="MET", curvature=curv) if curv > 0 else \
            dict(word="LACKS", why="the curvature along the split is zero or negative (exact)", curvature=curv)
    if rec.get("curvature_res") is None and rec.get("curvature_scale") is None:
        raise CodeFault("read_B3: a computed curvature without its scale or resolution")
    s = _signs([curv], None if rec.get("curvature_scale") is None else [rec["curvature_scale"]],
               None if rec.get("curvature_res") is None else [rec["curvature_res"]])[0]
    if s is None:
        return dict(word="NOT SHOWN", why="the curvature lies inside the resolution of its computation", curvature=curv)
    if s < 0:
        return dict(word="LACKS", why="the curvature along the split is negative", curvature=curv)
    return dict(word="MET", curvature=curv)


def read_B4(rec):
    if rec.get("noether") and rec.get("least_energy_fixed_charge_rate_free"):
        return dict(word="MET", by="the definitions")
    return dict(word="LACKS", noether=rec.get("noether"), selection=rec.get("least_energy_fixed_charge_rate_free"))


def read_B5(rec):
    if rec.get("pinned"):
        if rec.get("constrained_least_on_branch") is None:
            return dict(word="NOT SHOWN", why="the least state within the constraint was not read")
        if rec["constrained_least_on_branch"]:
            return dict(word="MET BY A STATED PIN")
        return dict(word="LACKS", why="within the constraint the least state is off the branch")
    tc, g = rec.get("tilt_curvatures"), rec.get("global_on_branch")
    if g is None and tc is None:
        return dict(word="NOT SHOWN", why="neither the tilt curvatures nor the global state were read")
    sg = _signs(tc, rec.get("tilt_scales"), rec.get("tilt_res")) if tc else []
    if any(s == -1 for s in sg):
        return dict(word="LACKS", why="the selected state is a saddle along a tilt", smallest=min(tc))
    if g is False:
        return dict(word="LACKS", why="the global least-energy state at fixed charge turns about another axis",
                    global_state=rec.get("global_state"))
    if g is None or tc is None:
        return dict(word="NOT SHOWN", why="one of the two readings is missing")
    if not tc:
        return dict(word="NOT SHOWN", why="the variant has no tilt coordinate; the tilt clause of MET is not read "
                    "(HELD H1 as written)", global_on_branch=True)
    if any(s is None for s in sg):
        return dict(word="NOT SHOWN", why="a tilt curvature lies inside the resolution of its computation", values=tc)
    if rec.get("step_routed") is False:
        return dict(word="NOT SHOWN", why=f"the tilt clause rests on {rec.get('needs_step')}, a step not in the route")
    return dict(word="MET", smallest=min(tc), tilts=len(tc))


READERS = dict(B1=read_B1, B2=read_B2, B3=read_B3, B4=read_B4, B5=read_B5)


def read_conditions(rec):
    out = {}
    for b, fn in READERS.items():
        if b in rec:
            out[b] = fn(rec[b])
    if "law" in rec:
        L = rec["law"]
        closed = L.get("closed")
        if closed is not None:
            Js = sp.Symbol("J", positive=True)
            closed = {k: (sp.sympify(v, locals=dict(J=Js)) if k != "J" else Js) for k, v in closed.items()}
            closed["J"] = Js
        out["law"] = law_rule(L["Js"], L["splits"], L["rates"], L.get("scale", 1.0), closed)
        if out["law"]["word"] == "ZERO AT EVERY CHARGE" and L.get("zero_needs_steps") and not L.get("zero_steps_closed"):
            out["law"] = dict(word="NOT SHOWN", why="ZERO AT EVERY CHARGE needs its steps; a step is not closed",
                              steps=L.get("zero_steps"))
    return out


def read_count(tally):
    """the rules of M5.71.3's section 6: per input UNTOUCHED, NOT PRODUCED, REPLACED or REMOVED (by its group), or
    NOT DECIDED; the outcomes FIXES AN INPUT, PREDICTS A DIFFERENCE, REBUILDS WITH MORE FREEDOM, DOES NOT GIVE THE
    LAW, every one that applies; NOT DECIDED when an input or the law word is undecided"""
    per, und, present = {}, [], []
    for name, inp in tally["inputs"].items():
        st = inp.get("state")
        if st == "no counterpart":
            per[name] = dict(word="UNTOUCHED")
        elif st == "DIFFERS":
            per[name] = dict(word="NOT PRODUCED", term=inp.get("term"))
        elif st == "REPRODUCES":
            present.append(name)
        else:
            per[name] = dict(word="NOT DECIDED", why=f"its term ({inp.get('term')}) reads {st}")
            und.append(name)
    for g in tally.get("groups", []):
        ins = [n for n in g["inputs"] if n in present]
        if len(ins) != len(g["inputs"]):
            continue
        k, m = len(g["inputs"]), len(g["member_numbers"])
        if m == 0:
            w, note = "NOT DECIDED", "no member number given"
        elif k >= 2 and m < k:
            w, note = "REMOVED", None
        else:
            w, note = "REPLACED", (f"{m} numbers of the member enter {k} input{'s' if k > 1 else ''}" if m > k else None)
        for name in ins:
            per[name] = dict(word=w, relation=g.get("relation"), member_numbers=g["member_numbers"], note=note)
            if w == "NOT DECIDED":
                und.append(name)
    for name in present:
        if name not in per:
            per[name] = dict(word="NOT DECIDED", why="in no group of the member's numbers")
            und.append(name)
    removed = [n for n, v in per.items() if v["word"] == "REMOVED"]
    law, diffs = tally.get("law_word"), tally.get("differences") or []
    if und or law in (None, "no word", "NOT SHOWN"):
        return dict(per_input=per, outcomes=["NOT DECIDED"], removed=removed,
                    why=dict(undecided_inputs=und, law_word=law))
    outcomes = []
    if removed:
        outcomes.append("FIXES AN INPUT")
    if law == "THE LAW" and diffs:
        outcomes.append("PREDICTS A DIFFERENCE")
    if law == "THE LAW" and not removed and not diffs:
        outcomes.append("REBUILDS WITH MORE FREEDOM")
    if law != "THE LAW" and not removed:
        outcomes.append("DOES NOT GIVE THE LAW")
    beside = None
    if removed:
        beside = "the member gives the field's law" if law == "THE LAW" else "the member does not give the field's law"
    return dict(per_input=per, outcomes=outcomes, removed=removed, beside=beside)


# ============================================================================ the springs, the cross-section
def law_g(law, k, e, rho):
    """g(rho) = f(sqrt(rho)) and its first two derivatives in rho, from the change e = rho - 1"""
    if law == "hooke":
        sr = np.sqrt(rho)
        x = e / (1.0 + sr)                       # sqrt(rho) - 1, from the change
        return 0.5 * k * x * x, 0.5 * k * x / sr, 0.25 * k / (rho * sr)
    if law == "r2":
        return 0.125 * k * e * e, 0.25 * k * e, 0.25 * k * np.ones_like(e)
    raise CodeFault(f"unknown law {law}")


_TH = 2 * np.pi * np.arange(N_TH) / N_TH
_C2, _S2 = np.cos(_TH) ** 2, np.sin(_TH) ** 2


def W2(u, v, law, k, nth=None):
    """the cross-section's spring energy <f(|F n|)> and its gradient and Hessian in (p, q) = (1 + u, 1 + v), by the
    trapezoid rule on N_TH directions (exact for the harmonics below N_TH); written on the changes u, v"""
    if nth is None:
        c2, s2 = _C2, _S2
    else:
        th = 2 * np.pi * np.arange(nth) / nth
        c2, s2 = np.cos(th) ** 2, np.sin(th) ** 2
    p, q = 1.0 + u, 1.0 + v
    e = u * (2.0 + u) * c2 + v * (2.0 + v) * s2
    rho = 1.0 + e
    if np.any(rho <= 0):
        raise CodeFault("W2: a spring of zero length")
    g0, g1, g2 = law_g(law, k, e, rho)
    rp, rq = 2 * p * c2, 2 * q * s2
    W = float(np.mean(g0))
    gr = np.array([np.mean(g1 * rp), np.mean(g1 * rq)])
    H = np.array([[np.mean(g2 * rp * rp + g1 * 2 * c2), np.mean(g2 * rp * rq)],
                  [np.mean(g2 * rp * rq), np.mean(g2 * rq * rq + g1 * 2 * s2)]])
    gabs = np.array([np.mean(np.abs(g1 * rp)), np.mean(np.abs(g1 * rq))])
    habs = float(np.mean(np.abs(g2) * (rp * rp + rq * rq) + np.abs(g1) * 2))
    return dict(W=W, g=gr, H=H, Wabs=float(np.mean(np.abs(g0))), gabs=gabs, habs=habs)


def to_ds(gpq, Hpq):
    """gradient and Hessian in (delta, S) from those in (p, q), with p = 1 + S + delta/2, q = 1 + S - delta/2"""
    A = np.array([[0.5, -0.5], [1.0, 1.0]])     # rows: d/d(delta), d/dS in terms of d/dp, d/dq
    return A @ gpq, A @ Hpq @ A.T


# ============================================================================ the members, the cross-section
class Member2D:
    """one body of the cross-section and its surroundings, at fixed charge (section 2). kind: free, neighbor, locked,
    irrotational, toy_I0 (K-4's failing input: an inertia I0 + m delta^2 that does not vanish with the split).
    Variables: the changes (u, v) = (p - 1, q - 1) and, for locked, (chi, P = L - C)"""

    def __init__(self, kind, law, C, kappa=0.0, I0=0.0, n_cluster=4):
        self.kind, self.law, self.k, self.m = kind, law, C["k"], C["m"]
        self.kappa = kappa * C["k"]
        self.kappa_n = C["neighbor_kappa"] * C["k"]
        self.I0 = I0
        self.n_cluster = n_cluster
        self.nvar = 4 if kind == "locked" else 2

    def neighbor_energy(self, chis):
        """the second lock on a cluster: (kappa_n/2) sum over pairs of (2 - tr(R(chi_k)^T R(chi_l))), written with the
        relative turn, 2 - 2 cos(chi_l - chi_k)"""
        e = 0.0
        for a, b in itertools.combinations(range(len(chis)), 2):
            e += 0.5 * self.kappa_n * (2.0 - 2.0 * math.cos(chis[b] - chis[a]))
        return e

    def kinetic(self, x, J):
        """the least turning energy at the held charge with the free momentum relaxed, and its derivatives in
        (delta, s) (and in chi, P for locked); returns (T, g_ds, H_ds, extra)"""
        d, s, m = x[0] - x[1], 2.0 + x[0] + x[1], self.m
        J2 = J * J
        if self.kind in ("free", "neighbor"):
            u = d * d + s * s
            T = J2 / (m * u)
            gd, gs = -J2 / m * 2 * d / u ** 2, -J2 / m * 2 * s / u ** 2
            Hdd = J2 / m * (8 * d * d / u ** 3 - 2 / u ** 2)
            Hss = J2 / m * (8 * s * s / u ** 3 - 2 / u ** 2)
            Hds = J2 / m * 8 * d * s / u ** 3
            return T, np.array([gd, gs]), np.array([[Hdd, Hds], [Hds, Hss]]), None
        if self.kind == "irrotational":
            if J == 0:
                return 0.0, np.zeros(2), np.zeros((2, 2)), None
            T = J2 / (4 * m) * (d ** -2 + s ** -2)
            return T, np.array([-J2 / (2 * m) * d ** -3, -J2 / (2 * m) * s ** -3]), \
                np.array([[1.5 * J2 / m * d ** -4, 0.0], [0.0, 1.5 * J2 / m * s ** -4]]), None
        if self.kind == "toy_I0":
            I = self.I0 + m * d * d
            T = J2 / (4 * I)
            gd = -J2 / (4 * I * I) * 2 * m * d
            Hdd = J2 / 4 * (8 * m * m * d * d / I ** 3 - 2 * m / I ** 2)
            return T, np.array([gd, 0.0]), np.array([[Hdd, 0.0], [0.0, 0.0]]), None
        if self.kind == "locked":
            P = x[3]
            Td = 0.0 if J == 0 else J2 / (4 * m * d * d)
            Ts = P * P / (4 * m * s * s)
            gd = 0.0 if J == 0 else -J2 / (2 * m) * d ** -3
            gs = -P * P / (2 * m) * s ** -3
            Hdd = 0.0 if J == 0 else 1.5 * J2 / m * d ** -4
            Hss = 1.5 * P * P / m * s ** -4
            extra = dict(gP=P / (2 * m * s * s), HPP=1.0 / (2 * m * s * s), HPs=-P / (m * s ** 3))
            return Td + Ts, np.array([gd, gs]), np.array([[Hdd, 0.0], [0.0, Hss]]), extra
        raise CodeFault(f"unknown kind {self.kind}")

    def energy(self, x, J):
        w = W2(float(x[0]), float(x[1]), self.law, self.k)
        T, gds, Hds, extra = self.kinetic(x, J)
        # the kinetic derivatives from (delta, s) to (p, q): d/dp = d/d(delta) + d/ds, d/dq = -d/d(delta) + d/ds
        Mt = np.array([[1.0, 1.0], [-1.0, 1.0]])
        gk = Mt @ gds
        Hk = Mt @ Hds @ Mt.T
        n = self.nvar
        g, H = np.zeros(n), np.zeros((n, n))
        g[:2], H[:2, :2] = w["g"] + gk, w["H"] + Hk
        E = w["W"] + T
        eabs = w["Wabs"] + abs(T)
        gabs = float(np.sum(w["gabs"]) + np.sum(np.abs(gk)))
        habs = w["habs"] + float(np.sum(np.abs(Hk)))
        if self.kind == "locked":
            chi, P = x[2], x[3]
            lock = 2 * self.kappa * (1 - math.cos(chi))
            E += lock
            eabs += abs(lock)
            g[2], H[2, 2] = 2 * self.kappa * math.sin(chi), 2 * self.kappa * math.cos(chi)
            g[3], H[3, 3] = extra["gP"], extra["HPP"]
            H[3, 0] = H[0, 3] = extra["HPs"]      # d/dp of d/dP: through s only
            H[3, 1] = H[1, 3] = extra["HPs"]
            gabs += abs(g[2]) + abs(g[3])
            habs += abs(H[2, 2]) + abs(H[3, 3]) + 2 * abs(extra["HPs"])
        if self.kind == "neighbor":
            # the bodies of the cluster alike: every one turned by the same angle (any value; 0.7 here)
            e_n = self.neighbor_energy([0.7] * self.n_cluster)
            E += e_n
            eabs += abs(e_n)
        return dict(E=float(E), g=g, H=H, gscale=gabs, eres=RES_EPS * eabs, escale=eabs, hscale=habs, Z=None,
                    xscale=float(np.max(np.abs(x))))

    def valid(self, x):
        if not (-0.95 < x[0] < 4 and -0.95 < x[1] < 4):
            return False
        if self.kind in ("locked", "irrotational") and x[0] == x[1]:
            return False
        return True

    def rate(self, x, J):
        """the rate conjugate to the held charge, dE/dJ at the state"""
        d, s, m = x[0] - x[1], 2.0 + x[0] + x[1], self.m
        if self.kind in ("free", "neighbor"):
            return 2 * J / (m * (d * d + s * s))
        if self.kind == "irrotational":
            return J / (2 * m) * (d ** -2 + s ** -2)
        if self.kind == "locked":
            return J / (2 * m * d * d)
        if self.kind == "toy_I0":
            return J / (2 * (self.I0 + m * d * d))
        raise CodeFault("rate")

    def t_min_unit(self, delta):
        """the least turning energy at unit charge on the family p + q = 2 (B2), the free momentum relaxed"""
        x = np.array([delta / 2, -delta / 2, 0.0, 0.0][:self.nvar])
        return self.kinetic(x, 1.0)[0]


def relaxed_in_S(mem, J, delta, S0=0.0):
    """the energy at fixed delta with the size S relaxed (Newton in S, its gradient converged)"""
    S = S0
    for _ in range(100):
        x = np.array([S + delta / 2, S - delta / 2, 0.0, 0.0][:mem.nvar])
        ev = mem.energy(x, J)
        gS = ev["g"][0] + ev["g"][1]
        HS = ev["H"][0, 0] + 2 * ev["H"][0, 1] + ev["H"][1, 1]
        if abs(gS) <= grad_tol(ev) or gS == 0:
            return dict(S=S, E=ev["E"], eres=ev["eres"], converged=True, ev=ev)
        S -= gS / HS
    return dict(S=S, E=ev["E"], eres=ev["eres"], converged=False, ev=ev)


# ============================================================================ Newton and the global least (K-5)
def _orth(Z, n):
    if Z is None or len(Z) == 0:
        return np.zeros((n, 0))
    Z = np.asarray(Z, float).reshape(-1, n).T
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    keep = s > 1e-10 * max(float(np.max(s)), 1e-300)
    return U[:, keep]


def grad_tol(ev):
    """a solver's tolerance above its own round-off: GRAD_REL times the gradient's scale, plus the change of the
    gradient over a few roundings of the state (ULP_FACTOR eps times the Hessian's scale times the state's size)"""
    return GRAD_REL * ev["gscale"] + ULP_FACTOR * EPS * ev["hscale"] * ev.get("xscale", 1.0)


def newton(evalf, x0, retract=None, valid=None, max_iter=MAX_NEWTON):
    """Newton on the complement of the zero modes, the Hessian's eigenvalues taken by magnitude (a descent step),
    backtracking on the energy with its resolution. Converged when the projected gradient is at or below grad_tol"""
    retract = retract or (lambda x, d: x + d)
    valid = valid or (lambda x: True)
    x = x0
    if not valid(x):
        return dict(x=x, ev=None, converged=False, iters=0, why="invalid start")
    ev = evalf(x)
    it = 0
    for it in range(max_iter + 1):
        n = len(ev["g"])
        Z = _orth(ev.get("Z"), n)
        Pm = np.eye(n) - Z @ Z.T
        gp = Pm @ ev["g"]
        gn = float(np.linalg.norm(gp))
        if gn <= grad_tol(ev):
            return dict(x=x, ev=ev, converged=True, iters=it, gnorm=gn)
        if it == max_iter:
            break
        U, _, _ = np.linalg.svd(np.hstack([Z, np.eye(n)]), full_matrices=True)
        Bc = U[:, Z.shape[1]:n]
        Hc = Bc.T @ ev["H"] @ Bc
        Hc = 0.5 * (Hc + Hc.T)
        w, V = np.linalg.eigh(Hc)
        wm = np.maximum(np.abs(w), 1e-12 * max(float(np.max(np.abs(w))), 1e-300))
        d = -Bc @ (V @ ((V.T @ (Bc.T @ ev["g"])) / wm))
        slope = float(ev["g"] @ d)
        t, accepted = 1.0, False
        while t > 1e-14:
            xn = retract(x, t * d)
            if valid(xn):
                evn = evalf(xn)
                if evn["E"] <= ev["E"] + 1e-4 * t * slope + ev["eres"] + evn["eres"]:
                    x, ev, accepted = xn, evn, True
                    break
            t *= 0.5
        if not accepted:
            break
    n = len(ev["g"])
    Z = _orth(ev.get("Z"), n)
    gn = float(np.linalg.norm((np.eye(n) - Z @ Z.T) @ ev["g"]))
    return dict(x=x, ev=ev, converged=bool(gn <= grad_tol(ev)), iters=it, gnorm=gn)


def global_least(evalf, clock_x, start_fn, n_needed, n_max, retract=None, valid=None, on_branch=None,
                 include_clock=True, accept_unconverged=False, start_iter=MAX_NEWTON, stop_early=True):
    """the global least at fixed charge: the clock state is always a candidate (it must converge itself); a start
    counts only when its gradient converged; fewer than n_needed converged starts reads None (NOT SHOWN); a state
    above the clock is never the least. include_clock, accept_unconverged: K-5's failing input only"""
    on_branch = on_branch or (lambda r: True)
    clock = newton(evalf, clock_x, retract, valid) if include_clock else None
    runs = []
    n_conv = 0
    for i in range(n_max):
        if stop_early and n_conv >= n_needed:
            break
        x0 = start_fn(i)
        r = newton(evalf, x0, retract, valid, max_iter=start_iter)
        runs.append(r)
        if r["converged"]:
            n_conv += 1
    conv = [r for r in runs if (r["converged"] or accept_unconverged) and r["ev"] is not None]
    if include_clock and not clock["converged"]:
        return dict(verdict=None, why="the clock state did not converge", clock=clock, runs=runs, n_converged=n_conv)
    if n_conv < n_needed and not accept_unconverged:
        return dict(verdict=None, why=f"{n_conv} converged starts, {n_needed} needed", clock=clock, runs=runs,
                    n_converged=n_conv)
    if include_clock:
        Ec, rc = clock["ev"]["E"], clock["ev"]["eres"]
        lower = [r for r in conv if r["ev"]["E"] < Ec - (rc + r["ev"]["eres"])]
        least = min(lower, key=lambda r: r["ev"]["E"]) if lower else clock
        is_clock = not lower
    else:
        least = min(conv, key=lambda r: r["ev"]["E"])
        is_clock = False
    return dict(verdict=True, least=least, least_is_clock=is_clock, on_branch=bool(is_clock or on_branch(least)),
                clock=clock, runs=runs, n_converged=n_conv,
                energies=sorted(float(r["ev"]["E"]) for r in conv))


def summarize_run(r):
    if r is None:
        return None
    ev = r.get("ev") or {}
    x = r["x"]
    xs = x.tolist() if isinstance(x, np.ndarray) else (x if isinstance(x, (list, float)) else str(x))
    return dict(x=xs, E=ev.get("E"), eres=ev.get("eres"), converged=r.get("converged"), iters=r.get("iters"),
                gnorm=r.get("gnorm"))


# ============================================================================ the cross-section's records
def clock_start_2d(mem, J, C):
    """a start on the branch continuous with the static state: the split of the law's leading order for members that
    split; zero split otherwise"""
    if mem.kind in ("locked", "irrotational"):
        d0 = (4 * J * J / (mem.m * mem.k)) ** 0.25 if J > 0 else 0.0
        x = [d0 / 2, -d0 / 2, 0.0, 0.0]
    else:
        x = [0.0, 0.0, 0.0, 0.0]
    return np.array(x[:mem.nvar])


def start_2d(mem, J, i, tag):
    r = rng_for(tag, i)
    u, v = r.uniform(-0.4, 0.4), r.uniform(-0.4, 0.4)
    if mem.kind in ("locked",):
        return np.array([u, v, r.uniform(-math.pi, math.pi), r.normal() * max(J, 1e-12)])
    return np.array([u, v])


def free_zero_profile(mem, J, least):
    """the free member's ZERO AT EVERY CHARGE from the symmetry of the least state (section 2): the energy with the
    size relaxed at each delta of DELTA_PROFILE against the energy at delta = 0, and the curvature at 0 in closed
    form (the size relaxed: E_dd - E_dS^2 / E_SS, every term a quadrature)"""
    r0 = relaxed_in_S(mem, J, 0.0)
    rows, ok = [], bool(r0["converged"])
    for d in DELTA_PROFILE:
        r = relaxed_in_S(mem, J, d, S0=r0["S"])
        diff = r["E"] - r0["E"]
        res = r["eres"] + r0["eres"]
        rows.append(dict(delta=d, diff=diff, res=res, above=bool(diff > res), converged=r["converged"]))
        ok = ok and r["converged"] and diff > res
    g, H = to_ds(r0["ev"]["g"][:2], r0["ev"]["H"][:2, :2])
    curv = H[0, 0] - H[0, 1] ** 2 / H[1, 1]
    cres = REL_CURV * r0["ev"]["hscale"]
    ok = ok and curv > cres
    return dict(ok=bool(ok), curvature_at_zero=float(curv), curvature_res=float(cres), S0=r0["S"],
                worst_margin=min(rw["diff"] - rw["res"] for rw in rows), rows=rows[::5])


def member2d_record(mem, C, key, logf=print):
    """the conditions B1 to B4 and the law of one cross-section member (section 4 by M5.71.3's rules, section 2's
    readings): the global least at each charge of the law, the family of B2, the least at J = 0"""
    tag = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    rows, splits, rates, printed, shown, zero_rows = [], [], [], [], True, []
    xprev = None
    for iJ, J in enumerate(C["law_Js"]):
        xc = clock_start_2d(mem, J, C) if xprev is None or mem.kind in ("free", "neighbor") else xprev
        gl = global_least(lambda x, J=J: mem.energy(x, J), xc, lambda i, J=J: start_2d(mem, J, i, tag * 100 + iJ),
                          MIN_CONVERGED, N_STARTS_2D, valid=mem.valid, stop_early=False)
        if gl["verdict"] is None:
            shown = False
            printed.append(dict(J=J, why=gl["why"]))
            splits.append(None)
            rates.append(None)
            continue
        st = gl["least"]
        xprev = gl["clock"]["x"]
        x = st["x"]
        d = abs(float(x[0] - x[1]))
        Z = _orth(st["ev"].get("Z"), len(x))
        resid = float(np.linalg.norm((np.eye(len(x)) - Z @ Z.T) @ st["ev"]["g"]) / max(st["ev"]["gscale"], 1e-300))
        rows.append(dict(J=J, split=d, scale=1.0, rigid_residual=resid))
        splits.append(d)
        rates.append(float(mem.rate(x, J)))
        printed.append(dict(J=J, least=summarize_run(st), least_is_clock=gl["least_is_clock"],
                            clock=summarize_run(gl["clock"]), n_converged=gl["n_converged"]))
        if mem.kind in ("free", "neighbor"):
            zero_rows.append(dict(J=J, **free_zero_profile(mem, J, st)))
    # B3: the least at J = 0
    g0 = global_least(lambda x: mem.energy(x, 0.0), clock_start_2d(mem, 0.0, C),
                      lambda i: start_2d(mem, 0.0, i, tag * 100 + 99), MIN_CONVERGED, N_STARTS_2D, stop_early=False,
                      valid=(lambda x: -0.95 < x[0] < 4 and -0.95 < x[1] < 4))
    B3 = dict(split_at_J0=None, scale=1.0)
    if g0["verdict"]:
        x0 = g0["least"]["x"]
        ev0 = g0["least"]["ev"]
        _, Hds = to_ds(ev0["g"][:2], ev0["H"][:2, :2])
        B3 = dict(split_at_J0=abs(float(x0[0] - x0[1])), scale=1.0, curvature=float(Hds[0, 0]),
                  curvature_scale=float(ev0["hscale"]))
    # B2: the family at p + q = 2
    fam = [dict(split=d, KE=1.0 / (4 * mem.t_min_unit(d)), I=d * d, Omega=1.0) for d in B2_FAMILY]
    law = dict(Js=list(C["law_Js"]), splits=splits, rates=rates, scale=1.0)
    if mem.kind in ("free", "neighbor"):
        law.update(zero_needs_steps=True, zero_steps_closed=bool(zero_rows and all(z["ok"] for z in zero_rows) and
                                                                  len(zero_rows) == len(C["law_Js"])),
                   zero_steps=[dict(J=z["J"], ok=z["ok"], curvature_at_zero=z["curvature_at_zero"],
                                    worst_margin=z["worst_margin"]) for z in zero_rows])
    rec = dict(key=key, member=mem.kind, law_f=mem.law, kappa_over_k=mem.kappa / mem.k if mem.k else None,
               least_shown=shown,
               B1=dict(rows=rows), B2=dict(family=fam), B3=B3,
               B4=dict(noether=True, least_energy_fixed_charge_rate_free=True), law=law,
               printed=dict(states=printed[::4] + printed[-1:], zero_profile=zero_rows[::4] + zero_rows[-1:],
                            I_eff_ends=[fam[0], fam[-1]]))
    logf(f"  member {key}: done")
    return rec


# ============================================================================ three dimensions
def sphere_nodes(nz=N_Z, nphi=N_PHI):
    z, wz = np.polynomial.legendre.leggauss(nz)
    phi = 2 * np.pi * (np.arange(nphi) + 0.5) / nphi
    Zg, Pg = np.meshgrid(z, phi, indexing="ij")
    st = np.sqrt(1 - Zg ** 2)
    n = np.stack([st * np.cos(Pg), st * np.sin(Pg), Zg], axis=-1).reshape(-1, 3)
    w = (np.repeat(wz, nphi) / 2.0 / nphi)
    return n, w


_SN, _SW = sphere_nodes()
SBASIS = []
for _i, _j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
    _S = np.zeros((3, 3))
    if _i == _j:
        _S[_i, _i] = 1.0
    else:
        _S[_i, _j] = _S[_j, _i] = 1 / math.sqrt(2)
    SBASIS.append(_S)
SBASIS = np.array(SBASIS)


def gen(a):
    """the generator of turns about the axis a: gen(a) v = e_a x v"""
    Gm = np.zeros((3, 3))
    i, j = (a + 1) % 3, (a + 2) % 3
    Gm[j, i], Gm[i, j] = 1.0, -1.0
    return Gm


GEN = np.array([gen(0), gen(1), gen(2)])
GZ = GEN[2]


def rodrigues(w):
    th = float(np.linalg.norm(w))
    K = np.einsum("a,aij->ij", w, GEN)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + math.sin(th) / th * K + (1 - math.cos(th)) / th ** 2 * K @ K


def u_of(U):
    return np.array([np.sum(U * S) for S in SBASIS])


def U_of(u):
    return np.einsum("i,ijk->jk", u, SBASIS)


def W3(U, law, k, ell, nodes=None):
    """the body's spring energy <f(|U n| / r0(n))>, r0(n) = |diag(1, 1, ell) n|, and its gradient and Hessian in the
    six coordinates of U (orthonormal for tr(dU dU)); from the change U - diag(1, 1, ell)"""
    n, w = nodes if nodes is not None else (_SN, _SW)
    U0 = np.diag([1.0, 1.0, ell])
    D = U - U0
    r02 = 1.0 + (ell * ell - 1.0) * n[:, 2] ** 2
    Un, Dn, U0n = n @ U.T, n @ D.T, n @ U0.T
    e = (np.einsum("ni,ni->n", Dn, U0n + Un)) / r02           # (|U n|^2 - r0^2) / r0^2 from the change
    rho = 1.0 + e
    if np.any(rho <= 0):
        raise CodeFault("W3: a spring of zero length")
    g0, g1, g2 = law_g(law, k, e, rho)
    Sn = np.einsum("ijk,nk->inj", SBASIS, n)                  # (6, nodes, 3): S_i n
    ri = 2 * np.einsum("inj,nj->in", Sn, Un) / r02            # d rho / d u_i
    rij = 2 * np.einsum("inj,knj->ikn", Sn, Sn) / r02         # d2 rho / d u_i d u_j
    W = float(np.sum(w * g0))
    gr = ri @ (w * g1)
    H = np.einsum("in,jn,n->ij", ri, ri, w * g2) + np.einsum("ijn,n->ij", rij, w * g1)
    gabs = float(np.sum(np.abs(ri) @ (w * np.abs(g1))))
    habs = float(np.sum(np.abs(np.einsum("in,jn,n->ij", ri, ri, w * np.abs(g2)))) +
                 np.sum(np.abs(np.einsum("ijn,n->ij", rij, w * np.abs(g1)))))
    return dict(W=W, g=gr, H=H, Wabs=float(np.sum(w * np.abs(g0))), gabs=gabs, habs=habs)


def c3_closed(k, ell, nodes=None):
    """c = (k/8) < (n_x^2 - n_y^2)^2 / r0^4 >, the coefficient of delta^2 at rest; Omega_c^2 = c / m"""
    n, w = nodes if nodes is not None else (_SN, _SW)
    r02 = 1.0 + (ell * ell - 1.0) * n[:, 2] ** 2
    return float(k / 8 * np.sum(w * (n[:, 0] ** 2 - n[:, 1] ** 2) ** 2 / r02 ** 2))


def omega_c3(C):
    return math.sqrt(c3_closed(C["k"], C["ell"]) / C["m"])


def kappa_c_formula(C):
    return 0.5 * C["m"] * (C["ell"] ** 2 + 1) * omega_c3(C) ** 2


class Body3D:
    """a body of three dimensions with a material long axis; the state (B, U); Newton in the local coordinates
    (omega, u): B -> B exp([omega]), U -> U + sum u_i S_i. lock: none (the vector L = J e_L held, C free), twist
    (2 kappa (1 - cos psi) on the twist about the material axis), full (kappa (3 - tr B)); the locked members hold
    J = L + C. inertia_tilt False: K-6's failing input (the change of the inertia with the tilt left out)"""

    def __init__(self, lock, law, C, kappa=0.0, inertia_tilt=True):
        self.lock, self.law, self.k, self.m, self.ell = lock, law, C["k"], C["m"], C["ell"]
        self.kappa = kappa * C["k"]
        self.inertia_tilt = inertia_tilt

    # -- the kinetic terms at fixed charge
    def _ke_locked(self, B, U, J):
        """J^2 / (2 I), I = m |[G, F]|^2, F = B E(omega) U; derivatives at omega = 0 in (omega, u)"""
        m = self.m
        F = B @ U
        Kc = lambda X: GZ @ X - X @ GZ  # noqa: E731
        Fx = [B @ GEN[a] @ U for a in range(3)] + [B @ SBASIS[i] for i in range(6)]
        Fxy = np.zeros((9, 9, 3, 3))
        for a in range(3):
            for b in range(3):
                Fxy[a, b] = B @ (0.5 * (GEN[a] @ GEN[b] + GEN[b] @ GEN[a])) @ U
            for i in range(6):
                Fxy[a, 3 + i] = Fxy[3 + i, a] = B @ GEN[a] @ SBASIS[i]
        KF = Kc(F)
        KFx = [Kc(X) for X in Fx]
        I = m * float(np.sum(KF * KF))
        Ix = np.array([2 * m * np.sum(KF * X) for X in KFx])
        Ixy = np.array([[2 * m * (np.sum(KFx[a] * KFx[b]) + np.sum(KF * Kc(Fxy[a, b]))) for b in range(9)]
                        for a in range(9)])
        self._rel_I = 2 * EPS * float(np.linalg.norm(F)) / max(float(np.linalg.norm(KF)), 1e-300)
        if J == 0:
            return 0.0, np.zeros(9), np.zeros((9, 9)), I
        if I <= 0:
            raise CodeFault("an inertia of zero at a charge")
        T = J * J / (2 * I)
        g = -J * J * Ix / (2 * I * I)
        H = J * J * (np.outer(Ix, Ix) / I ** 3 - Ixy / (2 * I * I))
        if not self.inertia_tilt:
            H[:2, :] = 0.0
            H[:, :2] = 0.0
        return T, g, H, I

    def _ke_free(self, B, U, J):
        """(J^2 / 2) n^T N^-1 n, n = E(omega)^T B^T e_L, N = m (tr(U^2) 1 - U^2): the vector L = J e_L held"""
        m = self.m
        c = B.T @ np.array([0.0, 0.0, 1.0])
        U2 = U @ U
        N = m * (np.trace(U2) * np.eye(3) - U2)
        A = np.linalg.inv(N)
        n0 = c
        na = [-GEN[a] @ c for a in range(3)]
        nab = [[0.5 * (GEN[a] @ GEN[b] + GEN[b] @ GEN[a]) @ c for b in range(3)] for a in range(3)]
        Ni = []
        for i in range(6):
            X = SBASIS[i] @ U + U @ SBASIS[i]
            Ni.append(m * (np.trace(X) * np.eye(3) - X))
        Nij = [[m * (np.trace(SBASIS[i] @ SBASIS[j] + SBASIS[j] @ SBASIS[i]) * np.eye(3) -
                     (SBASIS[i] @ SBASIS[j] + SBASIS[j] @ SBASIS[i])) for j in range(6)] for i in range(6)]
        J2 = J * J
        T = 0.5 * J2 * n0 @ A @ n0
        g, H = np.zeros(9), np.zeros((9, 9))
        An = A @ n0
        for a in range(3):
            g[a] = J2 * na[a] @ An
            for b in range(3):
                H[a, b] = J2 * (nab[a][b] @ An + na[a] @ A @ na[b])
        ANA = [A @ Ni[i] @ A for i in range(6)]
        for i in range(6):
            g[3 + i] = -0.5 * J2 * n0 @ ANA[i] @ n0
            for a in range(3):
                H[a, 3 + i] = H[3 + i, a] = -J2 * na[a] @ ANA[i] @ n0
            for j in range(6):
                H[3 + i, 3 + j] = 0.5 * J2 * n0 @ (ANA[j] @ Ni[i] @ A + ANA[i] @ Ni[j] @ A - A @ Nij[i][j] @ A) @ n0
        if not self.inertia_tilt:
            H[:2, :] = 0.0
            H[:, :2] = 0.0
        return T, g, H, None

    # -- the locks
    def _lock(self, B):
        if self.lock in ("none",) or self.kappa == 0:
            return 0.0, np.zeros(3), np.zeros((3, 3))
        kap = self.kappa
        if self.lock == "full":
            _, x, y, z = quat_of(B)
            E = 4 * kap * (x * x + y * y + z * z)     # kappa (3 - tr B), written from the turn's own size
            g = np.array([-kap * np.trace(B @ GEN[a]) for a in range(3)])
            H = np.array([[-kap * np.trace(B @ (0.5 * (GEN[a] @ GEN[b] + GEN[b] @ GEN[a]))) for b in range(3)]
                          for a in range(3)])
            return float(E), g, H
        if self.lock == "twist":
            w, x, y, z = quat_of(B)
            # B E(omega): q' = q (x) (1 - |omega|^2 / 8, omega / 2) to second order
            Dn = w * w + z * z
            if Dn < 1e-12:
                raise CodeFault("the twist is undefined (the body turned upside down)")
            E = 4 * kap * z * z / Dn
            gz_w = -8 * kap * z * z * w / Dn ** 2
            gz_z = 8 * kap * z * w * w / Dn ** 2
            gww = 8 * kap * z * z * (3 * w * w - z * z) / Dn ** 3
            gzz = 8 * kap * w * w * (w * w - 3 * z * z) / Dn ** 3
            gwz = -16 * kap * z * w * (w * w - z * z) / Dn ** 3
            dw = np.array([-x / 2, -y / 2, -z / 2])
            dz = np.array([-y / 2, x / 2, w / 2])
            ddw = -w / 4 * np.eye(3)
            ddz = -z / 4 * np.eye(3)
            g = gz_w * dw + gz_z * dz
            H = (gww * np.outer(dw, dw) + gzz * np.outer(dz, dz) + gwz * (np.outer(dw, dz) + np.outer(dz, dw)) +
                 gz_w * ddw + gz_z * ddz)
            return float(E), g, H
        raise CodeFault(f"unknown lock {self.lock}")

    def zero_modes(self, B, U):
        ez = np.array([0.0, 0.0, 1.0])
        right = np.concatenate([-ez, u_of(GZ @ U - U @ GZ)])
        left = np.concatenate([B.T @ ez, np.zeros(6)])
        if self.lock == "none":
            return [left, right]
        return [left + right]

    def energy(self, state, J):
        B, U = state
        w = W3(U, self.law, self.k, self.ell)
        self._rel_I = 0.0
        if self.lock == "none":
            T, gk, Hk, _ = self._ke_free(B, U, J)
        else:
            T, gk, Hk, _ = self._ke_locked(B, U, J)
        El, gl, Hl = self._lock(B)
        g = gk.copy()
        H = Hk.copy()
        g[3:] += w["g"]
        H[3:, 3:] += w["H"]
        g[:3] += gl
        H[:3, :3] += Hl
        E = w["W"] + T + El
        eabs = w["Wabs"] + abs(T) + abs(El)
        gscale = w["gabs"] + float(np.sum(np.abs(gk)) + np.sum(np.abs(gl)))
        hscale = w["habs"] + float(np.sum(np.abs(Hk)) + np.sum(np.abs(Hl)))
        # the resolution: the terms' round-off, and the inertia's from the commutator of entries of order one
        eres = RES_EPS * eabs + 64 * abs(T) * self._rel_I
        return dict(E=float(E), g=g, H=0.5 * (H + H.T), gscale=gscale, eres=eres, escale=eabs,
                    hscale=hscale, Z=self.zero_modes(B, U), parts=dict(W=w["W"], T=T, lock=El),
                    xscale=float(np.max(np.abs(U))))

    def lock_hessian_unit(self, B):
        """the Hessian of the lock per unit kappa (the threshold of part 5)"""
        k0, self.kappa = self.kappa, 1.0
        try:
            return self._lock(B)[2]
        finally:
            self.kappa = k0

    @staticmethod
    def retract(state, d):
        """B exp([omega]), kept orthogonal (its nearest turn), and U + sum u_i S_i"""
        B, U = state
        Bn = B @ rodrigues(d[:3])
        X, _, Yt = np.linalg.svd(Bn)
        return (X @ Yt, U + U_of(d[3:]))

    def valid(self, state):
        B, U = state
        ev = np.linalg.eigvalsh(U)
        if not (np.min(ev) > 0.2 and np.max(ev) < 5 * max(self.ell, 1.0)):
            return False
        if self.lock == "twist":
            w, _, _, z = quat_of(B)
            if w * w + z * z < TWIST_GUARD:
                return False
        return True


def quat_of(B):
    """the unit quaternion (w, x, y, z) of a turn, w >= 0"""
    tr = np.trace(B)
    if tr > -0.5:
        w = 0.5 * math.sqrt(max(1 + tr, 0.0))
        x = (B[2, 1] - B[1, 2]) / (4 * w)
        y = (B[0, 2] - B[2, 0]) / (4 * w)
        z = (B[1, 0] - B[0, 1]) / (4 * w)
    else:
        i = int(np.argmax(np.diag(B)))
        j, k = (i + 1) % 3, (i + 2) % 3
        r = math.sqrt(max(1 + B[i, i] - B[j, j] - B[k, k], 0.0))
        v = [0.0, 0.0, 0.0]
        v[i] = 0.5 * r
        v[j] = (B[j, i] + B[i, j]) / (2 * r)
        v[k] = (B[k, i] + B[i, k]) / (2 * r)
        w = (B[k, j] - B[j, k]) / (2 * r)
        x, y, z = v
    q = np.array([w, x, y, z])
    if q[0] < 0:
        q = -q
    return q


def clock3d_start(body, J, C):
    if body.lock == "none" or J == 0:
        return (np.eye(3), np.diag([1.0, 1.0, C["ell"]]))
    c = c3_closed(C["k"], C["ell"])
    d0 = (J * J / (4 * body.m * c)) ** 0.25
    return (np.eye(3), np.diag([1 + d0 / 2, 1 - d0 / 2, C["ell"]]))


def start3d(C, i, tag):
    """a random turn with the material axis in the upper half (B e_z . e_z > 0: the swing below a right angle; the
    long axis is a line, and the upside-down body is where the twist lock is singular), a small random stretch"""
    r = rng_for(tag, i)
    qv = r.normal(size=4)
    qv /= np.linalg.norm(qv)
    w, x, y, z = qv
    B = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    if B[2, 2] < 0:                                   # the half turn about e_x brings the material axis up
        B = np.diag([1.0, -1.0, -1.0]) @ B
    D = r.normal(size=(3, 3)) * 0.05
    U = np.diag([1.0, 1.0, C["ell"]]) + 0.5 * (D + D.T)
    return (B, U)


def schur_tilts(H, T_idx, Z, relax="all"):
    """the curvatures along the tilts (coordinates T_idx) with the rest relaxed (relax "all": the complement of the
    tilts and the zero modes; "turn": the turn about the long axis only, the stretch held): the eigenvalues of
    H_TT - H_TO H_OO^-1 H_OT"""
    n = H.shape[0]
    Tm = np.zeros((n, len(T_idx)))
    for c, i in enumerate(T_idx):
        Tm[i, c] = 1.0
    if relax == "turn":
        Om = np.zeros((n, 1))
        Om[2, 0] = 1.0
    else:
        Zo = _orth(Z, n)
        base = np.hstack([Tm, Zo])
        U_, _, _ = np.linalg.svd(np.hstack([base, np.eye(n)]), full_matrices=True)
        Om = U_[:, base.shape[1]:n]
    HTT, HTO, HOO = Tm.T @ H @ Tm, Tm.T @ H @ Om, Om.T @ H @ Om
    S = HTT - HTO @ np.linalg.solve(HOO, HTO.T)
    # the scale of the curvatures: the sizes of the terms that enter them (the tilt block, and the relaxation's term)
    scale = float(np.sum(np.abs(HTT)) + np.linalg.norm(HTO) ** 2 * np.linalg.norm(np.linalg.inv(HOO), 2))
    return np.linalg.eigvalsh(0.5 * (S + S.T)), dict(HOO_min_eig=float(np.min(np.linalg.eigvalsh(HOO))),
                                                     HTO_norm=float(np.linalg.norm(HTO)), scale=scale)


def long_axis_tilt(state):
    B, U = state
    F = B @ U
    w, V = np.linalg.eigh(F @ F.T)
    ax = V[:, int(np.argmax(w))]
    return float(math.degrees(math.acos(min(1.0, abs(ax[2])))))


def body3d_clock(body, J, C):
    r = newton(lambda s: body.energy(s, J), clock3d_start(body, J, C), body.retract, body.valid)
    return r


def threshold_kappa(Hk_nolock, Hl_unit, T_idx, Z, relax, kmax):
    """the kappa at which the least tilt curvature at the clock crosses zero; the clock does not move with kappa
    (the lock and its gradient vanish there), so H(kappa) = H_0 + kappa H_lock; a root of an exact function"""
    def f(kap):
        H = Hk_nolock.copy()
        H[:3, :3] += kap * Hl_unit
        return float(np.min(schur_tilts(H, T_idx, Z, relax)[0]))
    lo, hi = 1e-9 * kmax, kmax      # at kappa = 0 the turn about e_L costs nothing: the bracket starts above it
    flo, fhi = f(lo), f(hi)
    if flo >= 0 or fhi <= 0:
        return None, dict(f0=flo, fmax=fhi)
    return float(brentq(f, lo, hi, xtol=1e-15 * kmax, rtol=1e-13, maxiter=200)), dict(f0=flo, fmax=fhi)


def body3d_record(lock, kappa, law, C, key, logf=print):
    """B5 of one three-dimensional member at each tilt charge: the tilt curvatures at the clock (every variable
    relaxed), the stretch-held curvatures beside, the global least among the clock and at least B5_CONVERGED starts"""
    body = Body3D(lock, law, C, kappa)
    tag = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    tilts, scales, res, held, gstate, glob = [], [], [], [], [], True
    for iJ, J in enumerate(C["tilt_Js"]):
        ck = body3d_clock(body, J, C)
        if not ck["converged"]:
            glob = None
            gstate.append(dict(J=J, why="the clock did not converge"))
            continue
        ev = ck["ev"]
        curv, info = schur_tilts(ev["H"], [0, 1], ev["Z"], "all")
        hcurv, hinfo = schur_tilts(ev["H"], [0, 1], ev["Z"], "turn")
        tilts += [float(c) for c in curv]
        scales += [info["scale"]] * 2
        res += [float(REL_CURV * info["scale"])] * 2
        held.append(dict(J=J, held=[float(c) for c in hcurv], relaxed=[float(c) for c in curv], info=info,
                         held_info=hinfo, split=float(np.linalg.eigvalsh(ck["x"][1])[1] - np.linalg.eigvalsh(ck["x"][1])[0]),
                         rate=None))
        gl = global_least(lambda s, J=J: body.energy(s, J), ck["x"], lambda i, J=J: start3d(C, i, tag * 10 + iJ),
                          B5_CONVERGED, B5_MAX_STARTS, retract=body.retract, valid=body.valid,
                          on_branch=lambda r: long_axis_tilt(r["x"]) < 1e-3)
        if gl["verdict"] is None:
            glob = None if glob is not False else False
            gstate.append(dict(J=J, why=gl["why"], n_converged=gl["n_converged"]))
            continue
        lst = gl["least"]
        gstate.append(dict(J=J, least_is_clock=gl["least_is_clock"], on_branch=gl["on_branch"],
                           E_clock=ck["ev"]["E"], E_least=lst["ev"]["E"], least_axis_tilt_deg=long_axis_tilt(lst["x"]),
                           n_converged=gl["n_converged"], lowest_energies=gl["energies"][:5]))
        if not gl["on_branch"]:
            glob = False
        elif glob is not False and glob is not None:
            glob = True
    printed = dict(held=held)
    neg = [c for c, r_ in zip(tilts, res) if c < -r_]
    printed["rests_on"] = ("the saddle along a tilt at the clock" if neg else
                           ("the global least" if glob is not None else "the tilt curvatures; the global reading empty"))
    if lock == "twist":
        prof, reading = [], []
        for J in C["tilt_Js"]:
            ck = body3d_clock(body, J, C)
            if not ck["converged"]:
                prof.append(dict(J=J, skipped="the twist clock did not converge at this charge"))
                reading.append(dict(J=J, skipped=True))
                continue
            Uc = ck["x"][1]
            rows = []
            for sw in (0.0, 0.5, 1.0, 2.0, 2.8, 2.9, 3.0):
                st = (rodrigues(np.array([sw, 0.0, 0.0])), Uc)
                rows.append(dict(swing=sw, inside_domain=bool(body.valid(st)), E=body.energy(st, J)["E"]))
            prof.append(dict(J=J, rows=rows))
            inside = [r_ for r_ in rows if r_["inside_domain"]]
            es = [r_["E"] for r_ in inside]
            falls = bool(len(es) > 1 and all(b_ < a_ for a_, b_ in zip(es, es[1:])))
            low = min(inside, key=lambda r_: r_["E"]) if inside else None
            gs = [g_ for g_ in gstate if g_.get("J") == J]
            reading.append(dict(J=J, falls_along_the_swing=falls, least_on_the_profile_swing=low and low["swing"],
                                least_at_the_domain_edge=bool(low and inside and low is inside[-1]),
                                global_reading_empty=bool(gs and gs[0].get("least_is_clock") is None),
                                n_converged=gs[0].get("n_converged") if gs else None))
        printed["swing_profile"] = prof
        printed["global_reading"] = reading
    rec = dict(key=key, member="3D", lock=lock, kappa_over_k=kappa, law_f=law,
               B5=dict(tilt_curvatures=tilts or None, tilt_scales=scales, tilt_res=res, global_on_branch=glob,
                       global_state=gstate),
               printed=printed)
    logf(f"  member {key}: done")
    return rec


def thresholds_3d(law, C):
    """the thresholds of the full lock at each tilt charge, the stretch held and relaxed, against kappa_c"""
    body = Body3D("full", law, C, 1.0)
    out = []
    for J in C["tilt_Js"]:
        ck = body3d_clock(body, J, C)
        if not ck["converged"]:
            out.append(dict(J=J, why="the clock did not converge"))
            continue
        B, U = ck["x"]
        ev = ck["ev"]
        Hl = body.lock_hessian_unit(B)
        H0 = ev["H"].copy()
        H0[:3, :3] -= body.kappa * Hl
        kc = kappa_c_formula(C)
        kh, ih = threshold_kappa(H0, Hl, [0, 1], ev["Z"], "turn", 50 * kc / C["k"] * C["k"] + 1e-3)
        kr, ir = threshold_kappa(H0, Hl, [0, 1], ev["Z"], "all", 50 * kc + 1e-3)
        out.append(dict(J=J, kappa_held=kh, kappa_relaxed=kr, kappa_c=kc, held_info=ih, relaxed_info=ir))
    return out


# ============================================================================ (E1): M5.71.3's uniform tensor (K-6)
QB5 = np.array([np.diag([1.0, -1.0, 0.0]) / math.sqrt(2), np.diag([1.0, 1.0, -2.0]) / math.sqrt(6),
                (np.eye(3)[[0]].T @ np.eye(3)[[1]] + np.eye(3)[[1]].T @ np.eye(3)[[0]]) / math.sqrt(2),
                (np.eye(3)[[0]].T @ np.eye(3)[[2]] + np.eye(3)[[2]].T @ np.eye(3)[[0]]) / math.sqrt(2),
                (np.eye(3)[[1]].T @ np.eye(3)[[2]] + np.eye(3)[[2]].T @ np.eye(3)[[1]]) / math.sqrt(2)])


class E1Tensor:
    """the uniform traceless tensor Q under (E1), V = (A/2) tr Q^2 - (B/3) tr Q^3 + (C/4)(tr Q^2)^2, and the raw
    kinetic term at fixed charge, J^2 / (2 |[G, Q]|^2); coordinates orthonormal for tr(dQ dQ), the long axis on e_L;
    the tilts are the coordinates 3 and 4 (the xz and yz shears)"""

    def __init__(self, ABC, inertia_tilt=True):
        self.A, self.B, self.C = ABC
        self.inertia_tilt = inertia_tilt

    def energy(self, x, J):
        Q = np.einsum("i,ijk->jk", x, QB5)
        A, B, C = self.A, self.B, self.C
        t2 = float(np.trace(Q @ Q))
        V = A / 2 * t2 - B / 3 * np.trace(Q @ Q @ Q) + C / 4 * t2 * t2
        gV = np.array([A * np.trace(Q @ X) - B * np.trace(Q @ Q @ X) + C * t2 * np.trace(Q @ X) for X in QB5])
        HV = np.array([[A * np.trace(X @ Y) - 2 * B * np.trace(Q @ X @ Y) + C * (2 * np.trace(Q @ X) * 2 *
                        np.trace(Q @ Y) / 2 + t2 * np.trace(X @ Y)) for Y in QB5] for X in QB5])
        Kc = lambda X: GZ @ X - X @ GZ  # noqa: E731
        KQ = Kc(Q)
        KX = [Kc(X) for X in QB5]
        I = float(np.sum(KQ * KQ))
        Ix = np.array([2 * np.sum(KQ * X) for X in KX])
        Ixy = np.array([[2 * np.sum(KX[a] * KX[b]) for b in range(5)] for a in range(5)])
        T = J * J / (2 * I)
        gT = -J * J * Ix / (2 * I * I)
        HT = J * J * (np.outer(Ix, Ix) / I ** 3 - Ixy / (2 * I * I))
        if not self.inertia_tilt:
            HT[3:, :] = 0.0
            HT[:, 3:] = 0.0
        eabs = abs(A / 2 * t2) + abs(B / 3 * np.trace(Q @ Q @ Q)) + abs(C / 4 * t2 * t2) + abs(T)
        return dict(E=float(V + T), g=gV + gT, H=0.5 * ((HV + HT) + (HV + HT).T), gscale=float(np.sum(np.abs(gV)) +
                    np.sum(np.abs(gT))), eres=RES_EPS * eabs, escale=eabs,
                    hscale=float(np.sum(np.abs(HV)) + np.sum(np.abs(HT))), Z=[u5_of(KQ)])

    def S0(self):
        A, B, C = self.A, self.B, self.C
        return (3 * B + math.sqrt(9 * B * B - 216 * A * C)) / (18 * C)

    def vdd(self):
        return 3 * self.B * self.S0() / 4

    def clock(self, J):
        S = self.S0()
        d0 = (J * J / (2 * self.vdd())) ** 0.25
        Q = np.diag([-S / 2 + d0 / 2, -S / 2 - d0 / 2, S])
        return newton(lambda x: self.energy(x, J), u5_of(Q))


def u5_of(Q):
    return np.array([np.sum(Q * X) for X in QB5])


# ============================================================================ (N5), the waves
def _devsym(X):
    s = 0.5 * (X + X.T)
    return s - np.trace(s) / 3 * np.eye(3)


def _skew(X):
    return 0.5 * (X - X.T)


_E12 = np.eye(12)
_XI = _E12[:, :3]                         # (12, 3): the displacement part of each basis vector
_PB = _E12[:, 3:].reshape(12, 3, 3)       # (12, 3, 3): the body's part


def _devsym_b(X):
    s_ = 0.5 * (X + np.swapaxes(X, 1, 2))
    return s_ - np.einsum("aii->a", s_)[:, None, None] / 3 * np.eye(3)


def stiffness(qvec, par, drop_lock=False):
    """the Hermitian stiffness of (N5) on a plane wave of the lattice wave vector qvec: the Hessian of w in the
    complex amplitudes (xi, P), G_ij = i q_j xi_i; the mass diag(rho, m)"""
    mu_c = 0.0 if drop_lock else par["mu_c"]
    qvec = np.asarray(qvec, float)
    qq = float(qvec @ qvec)
    X = 1j * np.einsum("ai,j->aij", _XI, qvec) - _PB
    dX, sX, tX = _devsym_b(X), 0.5 * (X - np.swapaxes(X, 1, 2)), np.einsum("aii->a", X)
    dP, tP = _devsym_b(_PB), np.einsum("aii->a", _PB)
    ip = lambda A, B: np.einsum("aij,bij->ab", np.conj(A), B)  # noqa: E731
    return (2 * par["mu_e"] * ip(dX, dX) + par["K_e"] * np.outer(np.conj(tX), tX) + 2 * mu_c * ip(sX, sX) +
            2 * par["mu_m"] * ip(dP, dP) + par["K_m"] * np.outer(tP, tP) + par["A"] * qq * ip(_PB, _PB))


def mass_half_inv(par):
    return np.diag([par["rho"] ** -0.5] * 3 + [par["m"] ** -0.5] * 9)


def lattice_q(k, a):
    return 2.0 / a * math.sin(k * a / 2)


def omega0(par):
    return math.sqrt(2 * (par["mu_e"] + par["mu_m"]) / par["m"])


def w_real(y, par, edir, drop_lock=False):
    """the energy of one place of the chain, (N5) written in real space: y = (xi_j, xi_j+1, P_j, P_j+1)"""
    a = par["a"]
    xi0, xi1, P0, P1 = y[:3], y[3:6], y[6:15].reshape(3, 3), y[15:24].reshape(3, 3)
    G = np.outer((xi1 - xi0) / a, edir)
    X = G - P0
    mu_c = 0.0 if drop_lock else par["mu_c"]
    return (par["mu_e"] * np.sum(_devsym(X) ** 2) + par["K_e"] / 2 * np.trace(X) ** 2 + mu_c * np.sum(_skew(X) ** 2) +
            par["mu_m"] * np.sum(_devsym(P0) ** 2) + par["K_m"] / 2 * np.trace(P0) ** 2 +
            par["A"] / 2 * np.sum(((P1 - P0) / a) ** 2))


def chain_matrix(par, edir, N, drop_lock=False):
    """(N5) on a periodic chain of N places along edir, as a real matrix: the local Hessian by polarization (exact
    for a quadratic form), assembled"""
    E = np.eye(24)
    w1 = np.array([w_real(E[i], par, edir, drop_lock) for i in range(24)])
    Hl = np.zeros((24, 24))
    for i in range(24):
        Hl[i, i] = 2 * w1[i]
        for j in range(i + 1, 24):
            Hl[i, j] = Hl[j, i] = w_real(E[i] + E[j], par, edir, drop_lock) - w1[i] - w1[j]
    K = np.zeros((12 * N, 12 * N))
    for j in range(N):
        jn = (j + 1) % N
        idx = list(range(12 * j, 12 * j + 3)) + list(range(12 * jn, 12 * jn + 3)) + \
            list(range(12 * j + 3, 12 * j + 12)) + list(range(12 * jn + 3, 12 * jn + 12))
        K[np.ix_(idx, idx)] += Hl
    Mh = np.tile(np.r_[[par["rho"] ** -0.5] * 3, [par["m"] ** -0.5] * 9], N)
    return Mh[:, None] * K * Mh[None, :]


def formula_spectrum(par, edir, N, continuum=False, drop_lock=False):
    Mh = mass_half_inv(par)
    out = []
    for n in range(N):
        k = 2 * math.pi * n / (N * par["a"])
        q = k if continuum else lattice_q(k, par["a"])
        K = stiffness(q * np.asarray(edir, float), par, drop_lock)
        out += list(np.linalg.eigvalsh(Mh @ K @ Mh))
    return np.sort(np.array(out))


def poly_parts(par, khat):
    """K(q khat) = K0 + q K1 + q^2 K2 exactly (a quadratic in q): the parts from q = 0, 1, -1"""
    K0 = stiffness(0 * khat, par)
    Kp, Km = stiffness(khat, par), stiffness(-khat, par)
    return K0, 0.5 * (Kp - Km), 0.5 * (Kp + Km) - K0


def long_wave_speeds(par, khat):
    """the speeds of the displacement's waves at long wavelength: the P block eliminated (its inertia drops out as
    k -> 0), c^2 = eig(K2_xx - K1_xP pinv(K0_PP) K1_Px) / rho, a closed form"""
    K0, K1, K2 = poly_parts(par, np.asarray(khat, float))
    S1 = K2[:3, :3] - K1[:3, 3:] @ np.linalg.pinv(K0[3:, 3:], rcond=1e-12, hermitian=True) @ K1[3:, :3]
    c2 = np.linalg.eigvalsh(0.5 * (S1 + S1.conj().T)) / par["rho"]
    return np.sqrt(np.clip(c2, 0, None))


def dev_basis_P():
    """five orthonormal traceless symmetric 3x3 matrices, as vectors of the 12 coordinates"""
    out = []
    for M in QB5:
        v = np.zeros(12)
        v[3:] = M.reshape(-1)
        out.append(v)
    return np.array(out).T


def effective_matrix(par, khat):
    """the second-order operator of the stretch level (degenerate perturbation in q): in the mass-normalized
    coordinates, M_eff = P^H K2 P + P^H K1 Qc (omega0^2 - Qc^H K0 Qc)^-1 Qc^H K1 P; omega^2 = omega0^2 + q^2 eig"""
    khat = np.asarray(khat, float)
    Mh = mass_half_inv(par)
    K0, K1, K2 = (Mh @ X @ Mh for X in poly_parts(par, khat))
    P = dev_basis_P()
    U_, _, _ = np.linalg.svd(np.hstack([P, np.eye(12)]), full_matrices=True)
    Qc = U_[:, 5:]
    w02 = omega0(par) ** 2
    R = np.linalg.solve(w02 * np.eye(7) - Qc.conj().T @ K0 @ Qc, Qc.conj().T @ K1 @ P)
    Meff = P.T @ K2 @ P + P.T @ K1 @ Qc @ R
    return 0.5 * (Meff + Meff.conj().T), P


def D_closed(par):
    w0 = omega0(par)
    return {0: (par["A"] + 8 * par["mu_e"] ** 2 / (3 * par["rho"] * w0 ** 2)) / (par["m"] * w0),
            1: (par["A"] + 2 * par["mu_e"] ** 2 / (par["rho"] * w0 ** 2)) / (par["m"] * w0),
            2: par["A"] / (par["m"] * w0)}


def rot_generator12(khat):
    L = np.einsum("a,aij->ij", np.asarray(khat, float), GEN)
    Gm = np.zeros((12, 12))
    Gm[:3, :3] = L
    E = np.eye(9)
    for c in range(9):
        P = E[c].reshape(3, 3)
        Gm[3:, 3 + c] = (L @ P - P @ L).reshape(-1)
    return Gm


def sectors(khat, basis=None):
    """the eigenspaces of the turn about khat, by the value m of i Gamma (m in -2..2); within basis if given"""
    Gm = rot_generator12(khat)
    if basis is not None:
        Gm = basis.T @ Gm @ basis
    w, V = np.linalg.eigh(1j * Gm)
    out = {}
    for mval in range(-2, 3):
        sel = np.abs(w - mval) < 1e-8
        if np.any(sel):
            Vm = V[:, sel]
            out[mval] = Vm if basis is None else basis @ Vm
    return out


def split_vectors(eL):
    """the split about eL: the two traceless tensors with m = +-2 about eL, as 12-vectors (their circular sum is the
    turning split)"""
    eL = np.asarray(eL, float)
    t = np.array([1.0, 0, 0]) if abs(eL[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = t - eL * (t @ eL)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(eL, e1)
    S1 = (np.outer(e1, e1) - np.outer(e2, e2)) / math.sqrt(2)
    S2 = (np.outer(e1, e2) + np.outer(e2, e1)) / math.sqrt(2)
    v = []
    for S in (S1, S2):
        x = np.zeros(12, complex)
        x[3:] = S.reshape(-1)
        v.append(x)
    return v


def second_harmonic_vectors(eL):
    eL = np.asarray(eL, float)
    d0 = (3 * np.outer(eL, eL) - np.eye(3)) / math.sqrt(6)
    tr = np.eye(3) / math.sqrt(3)
    out = []
    for S in (d0, tr):
        x = np.zeros(12, complex)
        x[3:] = S.reshape(-1)
        out.append(x)
    return out


def content_name(vec, khat):
    """the wave named by its content (the kinetic share in the mass-normalized eigenvector): the longitudinal or a transverse wave of the
    displacement, the body's turn, its change of size, a stretch wave"""
    khat = np.asarray(khat, float)
    xi = vec[:3]
    P = vec[3:].reshape(3, 3)
    par_ = abs(np.vdot(khat, xi)) ** 2
    w = dict(longitudinal=par_, transverse=float(np.vdot(xi, xi).real) - par_,
             turn=float(np.sum(np.abs(_skew(P)) ** 2)), size=float(abs(np.trace(P)) ** 2 / 3),
             stretch=float(np.sum(np.abs(_devsym(P)) ** 2)))
    names = dict(longitudinal="the longitudinal wave of the displacement",
                 transverse="a transverse wave of the displacement (the review's light)", turn="the body's turn",
                 size="the body's change of size", stretch="a stretch wave")
    top = max(w, key=w.get)
    return names[top], {k_: float(v) for k_, v in w.items()}


def spectrum_at(par, qvec, Vm):
    """the eigenvalues (omega^2) and eigenvectors (mass-normalized) of (N5) within the span Vm at the lattice wave
    vector qvec"""
    Mh = mass_half_inv(par)
    K = Mh @ stiffness(np.asarray(qvec, float), par) @ Mh
    Km = Vm.conj().T @ K @ Vm
    w, V = np.linalg.eigh(0.5 * (Km + Km.conj().T))
    return w, Vm @ V


def _basis(qhat, incompressible):
    """the incompressible medium: the longitudinal displacement (along q) removed from the basis"""
    if not incompressible:
        return None
    U_, _, _ = np.linalg.svd(np.hstack([np.r_[np.asarray(qhat, float), np.zeros(9)][:, None], np.eye(12)]),
                             full_matrices=True)
    return U_[:, 1:]


def radial_crossings(par, target, exclude_stretch=True, incompressible=False, qmax=None, n_scan=N_SCAN):
    """the medium's waves depend on the lattice wave vector q only through |q| (w is isotropic: a turn of q turns its
    waves), so the crossings are read once, along e_z: per sector m >= 0 of the turn about q (the sector -m has the
    same waves), the levels by their order at each |q| (in m = 0 the turn about q, which no other wave couples to,
    crosses the other levels, so an order is not one wave along the scan: the wave found is named by its content at
    q_* itself), the clock's stretch level excluded when exclude_stretch; the |q| at which a level takes the
    frequency target on (0, qmax], a root of an exact function"""
    qhat = np.array([0.0, 0.0, 1.0])
    secs = sectors(qhat, _basis(qhat, incompressible))
    w02, t2 = omega0(par) ** 2, target ** 2
    qs = np.linspace(qmax / n_scan, qmax, n_scan)
    out = []
    for mval in (0, 1, 2):
        if mval not in secs:
            continue
        Vm = secs[mval]
        w0s, _ = spectrum_at(par, 0 * qhat, Vm)
        st = [i for i in range(len(w0s)) if abs(w0s[i] - w02) <= 1e-9 * w02] if exclude_stretch else []
        amb = [i for i in range(len(w0s)) if i not in st and abs(w0s[i] - w02) <= 1e-6 * w02]
        spec = np.array([spectrum_at(par, q * qhat, Vm)[0] for q in qs])
        for i in range(spec.shape[1]):
            if i in st:
                continue
            seq = np.r_[w0s[i] - t2, spec[:, i] - t2]
            qseq = np.r_[0.0, qs]
            idx = [j for j in np.where(np.sign(seq[:-1]) * np.sign(seq[1:]) <= 0)[0] if qseq[j + 1] > 0]
            if not idx:
                continue
            j = idx[0]
            qstar = float(qseq[j]) if seq[j] == 0 else float(brentq(
                lambda qq: spectrum_at(par, qq * qhat, Vm)[0][i] - t2, max(qseq[j], 1e-300), qseq[j + 1],
                xtol=1e-14, rtol=1e-12))
            out.append(dict(sector=mval, branch=i, q_star=qstar, ambiguous_at_zero=bool(amb)))
    return sorted(out, key=lambda r: r["q_star"])


def overlap_at(par, qvec, mval, branch, fed, incompressible=False):
    """the wave (sector +-m about q, its order) at qvec: its overlap with the fed vectors, sum |<wave, f>|^2 (H4),
    the sectors' weight on them (as written), its name by content"""
    qvec = np.asarray(qvec, float)
    qhat = qvec / np.linalg.norm(qvec)
    secs = sectors(qhat, _basis(qhat, incompressible))
    ov, wt, main = 0.0, 0.0, None
    for mv in sorted({mval, -mval}):
        if mv not in secs:
            continue
        Vm = secs[mv]
        _, V = spectrum_at(par, qvec, Vm)
        v = V[:, branch]
        ov += float(sum(abs(np.vdot(v, f)) ** 2 for f in fed))
        wt += float(sum(np.linalg.norm(Vm.conj().T @ f) ** 2 for f in fed))
        main = v if main is None else main
    name, content = content_name(main, qhat)
    return ov, wt, name, content


def lattice_qvec(kvec, a):
    return 2.0 / a * np.sin(np.asarray(kvec, float) * a / 2)


SCAN_WRITTEN = (("along", (0.0, 0.0, 1.0)), ("across", (1.0, 0.0, 0.0)))
SCAN_H3 = SCAN_WRITTEN + (("face diagonal across", (1.0, 1.0, 0.0)), ("face diagonal through e_L", (1.0, 0.0, 1.0)),
                          ("body diagonal", (1.0, 1.0, 1.0)))


def zone_points(a, n=ZONE_N):
    """the zone [0, pi/a]^3 on n points per half axis, the symmetry used: the reflections, and x <-> y (e_L = e_z)"""
    out = []
    for i in range(n + 1):
        for j in range(i + 1):
            for l_ in range(n + 1):
                if i == j == l_ == 0:
                    continue
                out.append(np.array([i, j, l_], float) * math.pi / (a * n))
    return out


def channel_word(finds, beside=()):
    """6c: NO CHANNEL when nothing counts; CHANNEL AT k_* with the direction, k_*, the wave and its overlap"""
    beside = list(beside)
    if not finds:
        return dict(word="NO CHANNEL", not_fed=beside[:6])
    f = finds[0]
    return dict(word="CHANNEL AT k_*", k_star=f["k_star"], k_star_a=f["k_star_a"], wave=f["wave"],
                direction=f.get("direction"), overlap=f.get("overlap"), others=list(finds[1:6]), not_fed=beside[:6])


NEAR_BAR = (1e-12, 1e-8)   # 6c: a find whose overlap lies here is near the bar; it reads CHANNEL only where the same
                           # crossing is confirmed at a larger angle from e_L with an overlap of NEAR_BAR[1] or more


def channel_finds(par, target, fed, exclude_stretch=True, incompressible=False):
    """6c: the scan directions (as written the two axes; H3 also the face and body diagonals and the zone grid), each
    a ray of the lattice's wave vector q_j = (2/a) sin(k_j a / 2); a crossing found at |q_*| counts on a ray that
    reaches it where the wave overlaps the split (H4) or lies in a sector the split feeds (as written). Every find is
    kept with its direction, k_*, wave and overlap; one near the bar (NEAR_BAR) reads CHANNEL only where a larger
    angle from e_L confirms the same crossing"""
    a = par["a"]
    h3, h4 = AMEND["H3"], AMEND["H4"]
    qmax = 2 * math.sqrt(3) / a if h3 else 2.0 / a
    cr = radial_crossings(par, target, exclude_stretch, incompressible, qmax)

    def judge(qvec, c):
        ov, wt, name, content = overlap_at(par, qvec, c["sector"], c["branch"], fed, incompressible)
        counts = (ov >= OVERLAP_BAR) if h4 else (wt > 1e-20)
        qh = np.asarray(qvec, float) / np.linalg.norm(qvec)
        return counts, dict(sector=c["sector"], branch=c["branch"], q_star=c["q_star"], overlap=ov,
                            sector_weight=wt, wave=name, content=content,
                            angle_from_eL=float(math.degrees(math.acos(min(1.0, abs(float(qh[2])))))))

    places = []                          # (place, counted finds, not counted)
    for name, d in (SCAN_H3 if h3 else SCAN_WRITTEN):
        d = np.asarray(d, float)
        reach = float(np.linalg.norm(lattice_qvec(d * math.pi / a, a)))
        finds, beside = [], []
        for c in cr:
            if c["q_star"] > reach:
                continue
            t = 1.0 if c["q_star"] == reach else brentq(
                lambda tt: float(np.linalg.norm(lattice_qvec(tt * d * math.pi / a, a))) - c["q_star"], 0.0, 1.0,
                xtol=1e-15, rtol=1e-13)
            kvec = t * d * math.pi / a
            counts, info = judge(lattice_qvec(kvec, a), c)
            info.update(direction=name, k_star=float(np.linalg.norm(kvec)), k_star_a=float(np.linalg.norm(kvec)) * a)
            (finds if counts else beside).append(info)
        places.append((name, finds, beside))
    if h3:
        finds, beside, seen = [], [], set()
        for kp in zone_points(a):
            qv = lattice_qvec(kp, a)
            reach = float(np.linalg.norm(qv))
            qhat = qv / reach
            for c in cr:
                if c["q_star"] > reach:
                    continue
                key = (c["sector"], c["branch"], round(float(qhat[2]), 12), round(float(abs(qhat[0] * qhat[1])), 12))
                if key in seen:
                    continue
                seen.add(key)
                qvec = c["q_star"] * qhat
                counts, info = judge(qvec, c)
                ks = 2.0 / a * np.arcsin(np.clip(qvec * a / 2, -1, 1))
                info.update(direction="zone point", k_vector_a=list(ks * a), k_star=float(np.linalg.norm(ks)),
                            k_star_a=float(np.linalg.norm(ks)) * a)
                (finds if counts else beside).append(info)
        finds.sort(key=lambda r: r["q_star"])
        places.append(("zone", finds, beside))
    allf = [f for _, fs, bs in places for f in fs + bs]

    def confirmed(f):
        return any(g["sector"] == f["sector"] and g["branch"] == f["branch"] and g["q_star"] == f["q_star"] and
                   g["angle_from_eL"] > f["angle_from_eL"] and g["overlap"] >= NEAR_BAR[1] for g in allf)

    near = [f for f in allf if NEAR_BAR[0] <= f["overlap"] < NEAR_BAR[1]]
    words, every, every_b, unconf_all = {}, [], [], []
    for name, fs, bs in places:
        ok_ = [f for f in fs if not (NEAR_BAR[0] <= f["overlap"] < NEAR_BAR[1]) or confirmed(f)]
        unconf = [f for f in fs if f not in ok_]
        w = channel_word(ok_, bs + unconf)
        if unconf:
            w["near_bar_unconfirmed"] = len(unconf)
        words[name] = w
        every += ok_
        every_b += bs + unconf
        unconf_all += unconf
    if h3:
        every.sort(key=lambda r: r["q_star"])
        words["all"] = channel_word(every, every_b)
        if unconf_all:
            words["all"]["near_bar_unconfirmed"] = len(unconf_all)

    def compact(fs):
        return [dict({k_: f.get(k_) for k_ in ("direction", "k_star", "k_star_a", "wave", "overlap", "sector",
                                               "angle_from_eL")}) for f in fs]
    record = {}
    for name, fs, bs in places:
        if name == "zone":
            byc = {}
            for f in fs:
                byc.setdefault((f["sector"], f["branch"], f["q_star"]), []).append(f)
            record[name] = dict(finds=[dict(sector=k_[0], branch=k_[1], q_star=k_[2], wave=v[0]["wave"],
                                            k_star_a_and_overlap=[[f["k_star_a"], f["overlap"]] for f in v])
                                       for k_, v in byc.items()],
                                not_fed=sorted({f["wave"] for f in bs}), n_not_fed=len(bs))
        else:
            record[name] = dict(finds=compact(fs), not_fed=compact(bs))
    return dict(words=words, crossings=cr, record=record, near_bar=len(near))


def read_6b(branches, law_sign):
    """6b: per branch fed, HOLDS TOGETHER (D > 0, the rate falls), SPREADS (D > 0, the rate rises), FLAT (D = 0); the
    direction's word under D_DIRECTION_READING"""
    words = []
    for b in branches:
        if b["D_sign"] == 0:
            w = "FLAT"
        elif b["D_sign"] == 1:
            w = "HOLDS TOGETHER" if law_sign < 0 else ("SPREADS" if law_sign > 0 else "NOT SHOWN")
        else:                                   # negative, or a sign sympy could not decide
            w = "NOT SHOWN"
        words.append(dict(sector=b["sector"], weight=b["weight"], word=w))
    if D_DIRECTION_READING == "clock_mode":
        if any(b["D_sign"] not in (-1, 0, 1) for b in branches) or law_sign not in (-1, 1):
            return dict(word="NOT SHOWN", why="a sign not decided", branches=words, reading="clock_mode")
        ds = sum(b["weight"] * b["D_value_sign_weight"] for b in branches)
        w = "FLAT" if ds == 0 else (("HOLDS TOGETHER" if law_sign < 0 else "SPREADS") if ds > 0 else "NOT SHOWN")
        return dict(word=w, branches=words, reading="clock_mode")
    ws = sorted(set(x["word"] for x in words))
    if len(ws) == 1:
        return dict(word=ws[0], branches=words, reading=D_DIRECTION_READING)
    return dict(word="NOT SHOWN", why="the split feeds branches of different words", branches=words,
                reading=D_DIRECTION_READING)


# ============================================================================ the symbolic steps
_m, _k, _k3, _k4, _kap = sp.symbols("m k k3 k4 kappa", positive=True)
_al, _be, _ad, _bd, _pd, _qd = sp.symbols("alpha beta alpha_d beta_d p_d q_d", real=True)
_p, _q = sp.symbols("p q", positive=True)


def _R2(a):
    return sp.Matrix([[sp.cos(a), -sp.sin(a)], [sp.sin(a), sp.cos(a)]])


def _R2n(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


G2 = np.array([[0.0, -1.0], [1.0, 0.0]])


def _F2num(al, be, p, q):
    return _R2n(al) @ np.diag([p, q]) @ _R2n(-be)


def _F2dot(al, be, p, q, ad, bd, pd, qd):
    """F' by the product rule, numerically: R(alpha)' = alpha' G R(alpha), R(-beta)' = -beta' R(-beta) G"""
    Ra, Rb, D = _R2n(al), _R2n(-be), np.diag([p, q])
    return ad * G2 @ Ra @ D @ Rb + Ra @ np.diag([pd, qd]) @ Rb - bd * Ra @ D @ Rb @ G2


def L_C_num(F, Fd, m):
    """(N2) from F: L = m tr(F'^T G F), C = -m tr(F'^T F G)"""
    return m * np.trace(Fd.T @ G2 @ F), -m * np.trace(Fd.T @ F @ G2)


def _rand2(r):
    return (r.uniform(-3, 3), r.uniform(-3, 3), r.uniform(0.3, 2.0), r.uniform(0.3, 2.0), r.normal(), r.normal(),
            r.normal(), r.normal(), r.uniform(0.3, 3.0))


def steps_part1(failing=False):
    """(N1), (N3), (N4). failing: K-1's failing input, U read in place of (N4) on a turned body"""
    def n1_sym():
        F = _R2(_al) * sp.diag(_p, _q) * _R2(-_be)
        Fd = F.diff(_al) * _ad + F.diff(_be) * _bd + F.diff(_p) * _pd + F.diff(_q) * _qd
        T = _m / 2 * (Fd.T * Fd).trace()
        claim = _m / 2 * (_pd ** 2 + _qd ** 2 + (_p ** 2 + _q ** 2) * (_ad ** 2 + _bd ** 2) - 4 * _p * _q * _ad * _bd)
        return T, claim

    def n1_num(r):
        al, be, p, q, ad, bd, pd, qd, m = _rand2(r)
        Fd = _F2dot(al, be, p, q, ad, bd, pd, qd)
        T = m / 2 * np.sum(Fd * Fd)
        return T, m / 2 * (pd * pd + qd * qd + (p * p + q * q) * (ad * ad + bd * bd) - 4 * p * q * ad * bd)

    def n3_sym():
        Tr = _m / 2 * ((_p ** 2 + _q ** 2) * (_ad ** 2 + _bd ** 2) - 4 * _p * _q * _ad * _bd)
        L, Cc = sp.diff(Tr, _ad), sp.diff(Tr, _bd)
        claim = (L + Cc) ** 2 / (4 * _m * (_p - _q) ** 2) + (L - Cc) ** 2 / (4 * _m * (_p + _q) ** 2)
        return Tr, claim

    def n3_num(r):
        al, be, p, q, ad, bd, _, _, m = _rand2(r)
        F, Fd = _F2num(al, be, p, q), _F2dot(al, be, p, q, ad, bd, 0.0, 0.0)
        L, Cc = L_C_num(F, Fd, m)
        return m / 2 * np.sum(Fd * Fd), (L + Cc) ** 2 / (4 * m * (p - q) ** 2) + (L - Cc) ** 2 / (4 * m * (p + q) ** 2)

    def n4_sym():
        F = _R2(_al) * sp.diag(_p, _q) * _R2(-_be)
        Qc = (_R2(_be) if failing else _R2(_al)) * sp.diag(_p, _q) * _R2(-_be if failing else -_al)
        return (F * F.T).applyfunc(sp.simplify), (Qc * Qc).applyfunc(sp.simplify)

    def n4_num(r):
        al, be, p, q = r.uniform(-3, 3), r.uniform(-3, 3), r.uniform(0.3, 2.0), r.uniform(0.3, 2.0)
        F = _F2num(al, be, p, q)
        w, V = np.linalg.eigh(F @ F.T)
        Qn = V @ np.diag(np.sqrt(w)) @ V.T
        ang = be if failing else al
        return Qn, _R2n(ang) @ np.diag([p, q]) @ _R2n(-ang)

    return [dict(name="1.N1", kind="identity", sym=n1_sym, num=n1_num),
            dict(name="1.N3", kind="identity", sym=n3_sym, num=n3_num),
            dict(name="1.N4", kind="identity", sym=n4_sym, num=n4_num)]


def steps_part2():
    def nb_sym():
        a = sp.Symbol("a", real=True)
        return 2 - (_R2(a).T * _R2(a)).trace(), sp.Integer(0)

    def nb_num(r):
        a = r.uniform(-3, 3)
        Rm = _R2n(a)
        return 2 - np.trace(Rm.T @ Rm), 0.0, 1.0

    return [dict(name="2.neighbor_alike", kind="identity", sym=nb_sym, num=nb_num)]


def steps_part3():
    def t_sym():
        Tr = _m / 2 * ((_p ** 2 + _q ** 2) * (_ad ** 2 + _ad ** 2) - 4 * _p * _q * _ad * _ad)
        return Tr, _m * (_p - _q) ** 2 * _ad ** 2

    def t_num(r):
        al, be, p, q, ad, _, _, _, m = _rand2(r)
        Fd = _F2dot(al, be, p, q, ad, ad, 0.0, 0.0)
        return m / 2 * np.sum(Fd * Fd), m * (p - q) ** 2 * ad * ad

    Jy, Py, chi = sp.symbols("J P chi", real=True)

    def h_sym():
        L, Cc = (Jy + Py) / 2, (Jy - Py) / 2
        H = (L + Cc) ** 2 / (4 * _m * (_p - _q) ** 2) + (L - Cc) ** 2 / (4 * _m * (_p + _q) ** 2) + \
            2 * _kap * (1 - sp.cos(chi))
        return H - Jy ** 2 / (4 * _m * (_p - _q) ** 2), Py ** 2 / (4 * _m * (_p + _q) ** 2) + 4 * _kap * sp.sin(chi / 2) ** 2

    def h_num(r):
        p, q, J, P, c, m, kap = r.uniform(.3, 2), r.uniform(.3, 2), r.normal(), r.normal(), r.uniform(-3, 3), \
            r.uniform(.3, 3), r.uniform(.1, 3)
        L, Cc = (J + P) / 2, (J - P) / 2
        H = (L + Cc) ** 2 / (4 * m * (p - q) ** 2) + (L - Cc) ** 2 / (4 * m * (p + q) ** 2) + 2 * kap * (1 - math.cos(c))
        return H - J * J / (4 * m * (p - q) ** 2), P * P / (4 * m * (p + q) ** 2) + 4 * kap * math.sin(c / 2) ** 2, \
            abs(H) + 1.0

    a1, a2, a3, a4, a5, a6 = sp.symbols("a1:7", real=True)

    def raw2_sym():
        Ud = sp.Matrix([[a1, a2], [a2, a3]])
        dev = Ud - Ud.trace() / 2 * sp.eye(2)
        return _m / 2 * (Ud.T * Ud).trace(), _m * sp.Rational(1, 2) * (dev * dev).trace() + _m / 4 * Ud.trace() ** 2

    def raw2_num(r):
        x = r.normal(size=3)
        m = r.uniform(.3, 3)
        Ud = np.array([[x[0], x[1]], [x[1], x[2]]])
        dev = Ud - np.trace(Ud) / 2 * np.eye(2)
        return m / 2 * np.sum(Ud * Ud), m / 2 * np.trace(dev @ dev) + m / 4 * np.trace(Ud) ** 2

    def raw3_sym():
        Ud = sp.Matrix([[a1, a4, a5], [a4, a2, a6], [a5, a6, a3]])
        dev = Ud - Ud.trace() / 3 * sp.eye(3)
        return _m / 2 * (Ud.T * Ud).trace(), _m * sp.Rational(1, 2) * (dev * dev).trace() + _m / 6 * Ud.trace() ** 2

    def raw3_num(r):
        x = r.normal(size=(3, 3))
        Ud = x + x.T
        m = r.uniform(.3, 3)
        dev = Ud - np.trace(Ud) / 3 * np.eye(3)
        return m / 2 * np.sum(Ud * Ud), m / 2 * np.trace(dev @ dev) + m / 6 * np.trace(Ud) ** 2

    def irr_sym():
        Tr = _m / 2 * ((_p ** 2 + _q ** 2) * (_ad ** 2 + _bd ** 2) - 4 * _p * _q * _ad * _bd)
        bsol = sp.solve(sp.diff(Tr, _bd), _bd)[0]
        L = sp.diff(Tr, _ad).subs(_bd, bsol)
        return sp.simplify(L ** 2 / (4 * Tr.subs(_bd, bsol))), _m * (_p ** 2 - _q ** 2) ** 2 / (2 * (_p ** 2 + _q ** 2))

    def irr_num(r):
        al, be, p, q, ad, _, _, _, m = _rand2(r)
        F = _F2num(al, be, p, q)
        # C = 0: C is linear in beta'; solve it from two evaluations of the definition (exact for a linear function)
        c0 = L_C_num(F, _F2dot(al, be, p, q, ad, 0.0, 0, 0), m)[1]
        c1 = L_C_num(F, _F2dot(al, be, p, q, ad, 1.0, 0, 0), m)[1]
        bd = -c0 / (c1 - c0)
        Fd = _F2dot(al, be, p, q, ad, bd, 0, 0)
        L = L_C_num(F, Fd, m)[0]
        T = m / 2 * np.sum(Fd * Fd)
        return L * L / (4 * T), m * (p * p - q * q) ** 2 / (2 * (p * p + q * q))

    return [dict(name="3.T_locked", kind="identity", sym=t_sym, num=t_num),
            dict(name="3.least_locked", kind="identity", sym=h_sym, num=h_num),
            dict(name="3.raw_term_2d", kind="identity", sym=raw2_sym, num=raw2_num),
            dict(name="3.raw_term_3d", kind="identity", sym=raw3_sym, num=raw3_num),
            dict(name="3a.I_eff", kind="identity", sym=irr_sym, num=irr_num)]


_PER_ANGLE = {}


def per_angle_poly():
    """f(r(theta)) - with r^2 = (1 + S + delta/2)^2 c2 + (1 + S - delta/2)^2 (1 - c2) - as a polynomial in (S, delta)
    to total order 4, for the general law f = k x^2/2 + k3 x^3/6 + k4 x^4/24, x = r - 1; c2 = cos^2(theta)"""
    if "poly" in _PER_ANGLE:
        return _PER_ANGLE["poly"]
    S, d, c2, t = sp.symbols("S delta c2 t", real=True)
    gens = (t, S, d, c2, _k, _k3, _k4)

    def tr(P):                                          # the terms up to t^4 (the order of the expansion)
        return sp.Poly.from_dict({m_: c for m_, c in P.as_dict().items() if m_[0] <= 4}, *gens, domain="QQ")

    e = sp.Poly(sp.expand(((1 + t * S + t * d / 2) ** 2 * c2 + (1 + t * S - t * d / 2) ** 2 * (1 - c2)) - 1), *gens,
                domain="QQ")
    e2 = tr(e * e)
    e3 = tr(e2 * e)
    e4 = tr(e3 * e)
    x = e * sp.Rational(1, 2) - e2 * sp.Rational(1, 8) + e3 * sp.Rational(1, 16) - e4 * sp.Rational(5, 128)
    x2 = tr(x * x)
    x3 = tr(x2 * x)
    x4 = tr(x3 * x)
    kk = sp.Poly(_k, *gens, domain="QQ")
    k3p = sp.Poly(_k3, *gens, domain="QQ")
    k4p = sp.Poly(_k4, *gens, domain="QQ")
    f = tr(kk * x2 * sp.Rational(1, 2) + k3p * x3 * sp.Rational(1, 6) + k4p * x4 * sp.Rational(1, 24))
    poly = sp.Poly(sp.expand(f.as_expr().subs(t, 1)), S, d)
    _PER_ANGLE["poly"] = (poly, S, d, c2)
    return _PER_ANGLE["poly"]


def avg_taylor():
    """the averaged spring energy of the cross-section to order 4: <c2^n> = binomial(2n, n) / 4^n"""
    if "avg" in _PER_ANGLE:
        return _PER_ANGLE["avg"]
    poly, S, d, c2 = per_angle_poly()
    out = {}
    for mon, coef in poly.terms():
        cp = sp.Poly(sp.expand(coef), c2)
        val = sum(cc * sp.binomial(2 * n[0], n[0]) / sp.Integer(4) ** n[0] for n, cc in cp.terms())
        out[mon] = sp.simplify(val)
    _PER_ANGLE["avg"] = out
    return out


def relaxed_quartic_from(coeffs):
    """V = a d^2 + b S^2 + c S d^2 + e d^4 (+ odd terms, which the average has none of): the size relaxed,
    e - c^2 / (4 b)"""
    a = coeffs.get((0, 2), 0)
    b = coeffs.get((2, 0), 0)
    c = coeffs.get((1, 2), 0)
    e4 = coeffs.get((0, 4), 0)
    return a, e4 - c ** 2 / (4 * b)


LAW_K34 = {"hooke": (0, 0), "r2": (3, 3)}      # (k3/k, k4/k) of the two laws carried


def relaxed_quartic_claim():
    return -(3 * _k ** 2 + 2 * _k * _k3 - _k * _k4 + 2 * _k3 ** 2) / (1024 * _k)


def _mp_quartic(k, k3, k4):
    """the relaxed quartic from the definitions at 80 digits: V(S, delta) = <f(r)> on 64 directions (the trapezoid
    is exact for the harmonics below 64), S relaxed at delta = 1e-15, (V* - k delta^2 / 16) / delta^4"""
    with mp.workdps(80):
        k, k3, k4 = mp.mpf(k), mp.mpf(k3), mp.mpf(k4)
        d = mp.mpf("1e-15")
        ths = [2 * mp.pi * j / 64 for j in range(64)]
        c2 = [mp.cos(t) ** 2 for t in ths]

        def V(S):
            tot = mp.mpf(0)
            for c in c2:
                r = mp.sqrt((1 + S + d / 2) ** 2 * c + (1 + S - d / 2) ** 2 * (1 - c))
                x = r - 1
                tot += k * x ** 2 / 2 + k3 * x ** 3 / 6 + k4 * x ** 4 / 24
            return tot / 64

        S = mp.findroot(lambda s: mp.diff(V, s), -d * d * (k + k3) / (16 * k))
        return float((V(S) - k * d * d / 16) / d ** 4)


def steps_part4():
    def q_sym():
        a, q4 = relaxed_quartic_from(avg_taylor())
        return q4, relaxed_quartic_claim()

    def q_num(r):
        k, k3, k4 = r.uniform(0.5, 2.0), r.uniform(-3, 3), r.uniform(-3, 3)
        cl = -(3 * k * k + 2 * k * k3 - k * k4 + 2 * k3 * k3) / (1024 * k)
        return _mp_quartic(k, k3, k4), cl, abs(cl) + 1e-3 * k

    def gap_sym():
        co = avg_taylor()
        S, d = per_angle_poly()[1], per_angle_poly()[2]
        quad = sum(v * S ** i * d ** j for (i, j), v in co.items() if i + j == 2)
        return quad, _k * (8 * S ** 2 + d ** 2) / 16

    def gap_num(r):
        k, S, d = r.uniform(0.5, 2), r.normal(), r.normal()
        eps_ = mp.mpf("1e-20")
        with mp.workdps(60):
            tot = mp.mpf(0)
            for j in range(64):
                c = mp.cos(2 * mp.pi * j / 64) ** 2
                rr = mp.sqrt((1 + eps_ * S + eps_ * d / 2) ** 2 * c + (1 + eps_ * S - eps_ * d / 2) ** 2 * (1 - c))
                tot += mp.mpf(k) / 2 * (rr - 1) ** 2
            val = float(tot / 64 / eps_ ** 2)
        return val, k * (8 * S * S + d * d) / 16

    return [dict(name="4.relaxed_quartic", kind="identity", sym=q_sym, num=q_num, n=STEP_POINTS),
            dict(name="4.gap_and_size", kind="identity", sym=gap_sym, num=gap_num)]


def steps_part5(C):
    """kappa_c as a limit, in symbols; the numerical side from the parts' three-dimensional Hessian: the two tilts
    averaged at fixed U are a quadratic in the split, so their limit is (4 f(e) - f(2 e)) / 3 at e = 1e-3"""
    ph, eps_, Om, ell = sp.symbols("phi epsilon Omega ell", positive=True)

    def kc_sym():
        p, q = 1 + eps_ / 2, 1 - eps_ / 2
        Rx = sp.Matrix([[1, 0, 0], [0, sp.cos(ph), -sp.sin(ph)], [0, sp.sin(ph), sp.cos(ph)]])
        G = sp.Matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]])
        F = Rx * sp.diag(p, q, ell)
        X = G * F - F * G
        I = _m * (X.T * X).trace()
        J = 2 * _m * (p - q) ** 2 * Om
        E = 2 * _kap * (1 - sp.cos(ph)) + J ** 2 / (2 * I)
        curv = sp.diff(E, ph, 2).subs(ph, 0)
        lim = sp.limit(sp.simplify(curv), eps_, 0)
        kc = sp.solve(sp.Eq(lim, 0), _kap)[0]
        return sp.Matrix([lim, kc]), sp.Matrix([2 * _kap - _m * (ell ** 2 + 1) * Om ** 2,
                                                sp.Rational(1, 2) * _m * (ell ** 2 + 1) * Om ** 2])

    def kc_num(r):
        k, m, ell_, kap, Omv = r.uniform(.5, 2), r.uniform(.3, 2), r.uniform(1.2, 3), r.uniform(.01, 1), \
            r.uniform(.05, .5)
        Cl = dict(C, k=k, m=m, ell=ell_)
        body = Body3D("full", "hooke", Cl, kap / k)

        def avg(e):
            U = np.diag([1 + e / 2, 1 - e / 2, ell_])
            H = body.energy((np.eye(3), U), 2 * m * e * e * Omv)["H"]
            return 0.5 * (H[0, 0] + H[1, 1])
        # the two tilts averaged are a quadratic in the split at fixed U: the limit from two splits, exactly
        num = (4 * avg(1e-3) - avg(2e-3)) / 3
        cl = 2 * kap - m * (ell_ ** 2 + 1) * Omv ** 2
        return num, cl, abs(2 * kap) + m * (ell_ ** 2 + 1) * Omv ** 2

    return [dict(name="5.kappa_c_limit", kind="identity", sym=kc_sym, num=kc_num)]


def _chain_turns(axis, th0, g, N):
    return [rodrigues(np.asarray(axis, float) * (th0 + g * j)) for j in range(N)]


def lock_energies(Bs, Bxi, kappa):
    """a chain of bodies turned by Bs, the medium's turn at each place Bxi: the first lock
    sum kappa (3 - tr(Bxi^T B)), the second (kappa/2) sum over neighbors (3 - tr(B_j^T B_j+1)) counted once per bond"""
    full = sum(kappa * (3 - np.trace(X.T @ B)) for X, B in zip(Bxi, Bs))
    nb = sum(kappa * (3 - np.trace(Bs[j].T @ Bs[j + 1])) for j in range(len(Bs) - 1))
    return float(full), float(nb)


def steps_part5a():
    """5a on a chain of N = 5 bodies whose turn about an axis n grows by g per place from th0: (i) the neighbor lock
    prices the gradient only: its energy does not move with th0 and equals (N - 1) kappa 2 (1 - cos g); (ii) the
    full lock with the medium at rest costs every body 2 kappa (1 - cos th_j), with no gradient in it, nonzero at g = 0;
    (iii) with the medium's displacement following the texture (B_xi = B) the full lock costs nothing. The symbolic
    side about e_z, the numerical side about a random axis from rotation matrices"""
    th0, g, kap = sp.symbols("theta0 g kappa", real=True)
    N = 5

    def Rz(t):
        return sp.Matrix([[sp.cos(t), -sp.sin(t), 0], [sp.sin(t), sp.cos(t), 0], [0, 0, 1]])

    def nb_sym():
        Bs = [Rz(th0 + g * j) for j in range(N)]
        e = sum(kap * (3 - (Bs[j].T * Bs[j + 1]).trace()) for j in range(N - 1))
        return e, (N - 1) * kap * 2 * (1 - sp.cos(g))

    def nb_num(r):
        ax = r.normal(size=3)
        ax /= np.linalg.norm(ax)
        t0, gg, kk = r.uniform(-3, 3), r.uniform(-1, 1), r.uniform(.1, 3)
        Bs = _chain_turns(ax, t0, gg, N)
        _, e = lock_energies(Bs, [np.eye(3)] * N, kk)
        return e, (N - 1) * kk * 2 * (1 - math.cos(gg)), kk

    def rest_sym():
        Bs = [Rz(th0 + g * j) for j in range(N)]
        e = sum(kap * (3 - B.trace()) for B in Bs)
        return e, sum(2 * kap * (1 - sp.cos(th0 + g * j)) for j in range(N))

    def rest_num(r):
        ax = r.normal(size=3)
        ax /= np.linalg.norm(ax)
        t0, gg, kk = r.uniform(-3, 3), r.uniform(-1, 1), r.uniform(.1, 3)
        Bs = _chain_turns(ax, t0, gg, N)
        e, _ = lock_energies(Bs, [np.eye(3)] * N, kk)
        return e, sum(2 * kk * (1 - math.cos(t0 + gg * j)) for j in range(N)), kk

    def follow_sym():
        Bs = [Rz(th0 + g * j) for j in range(N)]
        return sum(kap * (3 - (B.T * B).trace()) for B in Bs), sp.Integer(0)

    def follow_num(r):
        ax = r.normal(size=3)
        ax /= np.linalg.norm(ax)
        t0, gg, kk = r.uniform(-3, 3), r.uniform(-1, 1), r.uniform(.1, 3)
        Bs = _chain_turns(ax, t0, gg, N)
        e, _ = lock_energies(Bs, Bs, kk)
        return e, 0.0, kk

    return [dict(name="5a.neighbor_gradient_only", kind="identity", sym=nb_sym, num=nb_num),
            dict(name="5a.full_at_rest_per_body", kind="identity", sym=rest_sym, num=rest_num),
            dict(name="5a.full_following_free", kind="identity", sym=follow_sym, num=follow_num)]


_WP = {}


def _sym_waves():
    """(N5) in symbols: the stiffness on a plane wave along khat, its parts in q, the effective matrix of the
    stretch level (definition side of 6a)"""
    if "sym" in _WP:
        return _WP["sym"]
    mu_e, K_e, mu_c, mu_m, K_m, A, rho, m = sp.symbols("mu_e K_e mu_c mu_m K_m A rho m", positive=True)
    _WP["sym"] = (mu_e, K_e, mu_c, mu_m, K_m, A, rho, m)
    return _WP["sym"]


def sym_effective(khat_idx):
    mu_e, K_e, mu_c, mu_m, K_m, A, rho, m = _sym_waves()
    q = sp.Symbol("q", real=True)
    kv = [0, 0, 0]
    kv[khat_idx] = 1

    def dev(X):
        s = (X + X.T) / 2
        return s - s.trace() / 3 * sp.eye(3)

    def skw(X):
        return (X - X.T) / 2

    def ip(X, Y):
        return sum(sp.conjugate(X[i, j]) * Y[i, j] for i in range(3) for j in range(3))

    basis = []
    for a in range(12):
        xi = sp.zeros(3, 1)
        P = sp.zeros(3, 3)
        if a < 3:
            xi[a] = 1
        else:
            P[(a - 3) // 3, (a - 3) % 3] = 1
        X = sp.I * q * xi * sp.Matrix([kv]) - P
        basis.append((X, P))
    K = sp.zeros(12, 12)
    for a in range(12):
        for b in range(12):
            Xa, Pa = basis[a]
            Xb, Pb = basis[b]
            K[a, b] = sp.expand(2 * mu_e * ip(dev(Xa), dev(Xb)) + K_e * sp.conjugate(Xa.trace()) * Xb.trace() +
                                2 * mu_c * ip(skw(Xa), skw(Xb)) + 2 * mu_m * ip(dev(Pa), dev(Pb)) +
                                K_m * sp.conjugate(Pa.trace()) * Pb.trace() + A * q ** 2 * ip(Pa, Pb))
    Mh = sp.diag(*([1 / sp.sqrt(rho)] * 3 + [1 / sp.sqrt(m)] * 9))
    Kt = Mh * K * Mh
    K0 = Kt.subs(q, 0)
    K1 = Kt.diff(q).subs(q, 0)
    K2 = (Kt.diff(q, 2) / 2).subs(q, 0)
    Pm = sp.zeros(12, 5)
    devb = [sp.diag(1, -1, 0) / sp.sqrt(2), sp.diag(1, 1, -2) / sp.sqrt(6)]
    for (i, j) in ((0, 1), (0, 2), (1, 2)):
        Mx = sp.zeros(3, 3)
        Mx[i, j] = Mx[j, i] = 1 / sp.sqrt(2)
        devb.append(Mx)
    for c, Mx in enumerate(devb):
        for i in range(3):
            for j in range(3):
                Pm[3 + 3 * i + j, c] = Mx[i, j]
    # the complement: the displacement (3), the turn (3), the size (1), orthonormal
    Qc = sp.zeros(12, 7)
    for i in range(3):
        Qc[i, i] = 1
    col = 3
    for (i, j) in ((1, 2), (2, 0), (0, 1)):
        Qc[3 + 3 * i + j, col] = 1 / sp.sqrt(2)
        Qc[3 + 3 * j + i, col] = -1 / sp.sqrt(2)
        col += 1
    for i in range(3):
        Qc[3 + 4 * i, 6] = 1 / sp.sqrt(3)
    w02 = 2 * (mu_e + mu_m) / m
    Dm = (w02 * sp.eye(7) - Qc.T * K0 * Qc).applyfunc(sp.simplify)
    Meff = Pm.T * K2 * Pm + Pm.T * K1 * Qc * Dm.inv() * Qc.T * K1 * Pm
    Meff = Meff.applyfunc(lambda e: sp.simplify(sp.expand(e)))
    # the claimed side: (A/m) 1 + (4 mu_e^2 / (rho m omega0^2)) (e_a khat) . (e_b khat)
    kvec = sp.Matrix(kv)
    Gram = sp.zeros(5, 5)
    for a in range(5):
        for b in range(5):
            Gram[a, b] = ((devb[a] * kvec).T * (devb[b] * kvec))[0, 0]
    claim = A / m * sp.eye(5) + 4 * mu_e ** 2 / (rho * m * w02) * Gram
    return Meff, claim


def stiffness_mp(q, par, khat):
    """(N5) on a plane wave q khat written again in mpmath (the working precision of the caller), mass-normalized:
    the definitions of dev, skew and tr, without the float code"""
    I = mp.mpc(0, 1)
    pr = {k_: mp.mpf(v) for k_, v in par.items()}
    kh = [mp.mpf(x) for x in khat]
    mats = []
    for a_ in range(12):
        X = mp.matrix(3, 3)
        P = mp.matrix(3, 3)
        if a_ < 3:
            for j in range(3):
                X[a_, j] = I * q * kh[j]
        else:
            P[(a_ - 3) // 3, (a_ - 3) % 3] = 1
            X -= P
        mats.append((X, P))

    def dev(X):
        S_ = (X + X.T) * mp.mpf(0.5)
        t = (S_[0, 0] + S_[1, 1] + S_[2, 2]) / 3
        return S_ - t * mp.eye(3)

    def ip(A_, B_):
        return mp.fsum(mp.conj(A_[i, j]) * B_[i, j] for i in range(3) for j in range(3))

    pre = [(dev(X), (X - X.T) * mp.mpf(0.5), X[0, 0] + X[1, 1] + X[2, 2], dev(P), P[0, 0] + P[1, 1] + P[2, 2], P)
           for X, P in mats]
    K = mp.matrix(12, 12)
    for a_ in range(12):
        for b_ in range(12):
            dXa, sXa, tXa, dPa, tPa, Pa = pre[a_]
            dXb, sXb, tXb, dPb, tPb, Pb = pre[b_]
            K[a_, b_] = (2 * pr["mu_e"] * ip(dXa, dXb) + pr["K_e"] * mp.conj(tXa) * tXb +
                         2 * pr["mu_c"] * ip(sXa, sXb) + 2 * pr["mu_m"] * ip(dPa, dPb) +
                         pr["K_m"] * mp.conj(tPa) * tPb + pr["A"] * q * q * ip(Pa, Pb))
            K[a_, b_] /= mp.sqrt((pr["rho"] if a_ < 3 else pr["m"]) * (pr["rho"] if b_ < 3 else pr["m"]))
    return K


def bends_exact(par, khat, dps=60, q="1e-15"):
    """the five stretch waves' bends read from the exact spectrum: at the wave number q (1e-15, at 60 digits), the
    five eigenvalues next to omega0^2, D = (omega^2 - omega0^2) / (q^2 omega0); the remainder is of order q^2"""
    with mp.workdps(dps):
        q = mp.mpf(q)
        K = stiffness_mp(q, par, khat)
        E, _ = mp.eighe(K)
        w02 = 2 * (mp.mpf(par["mu_e"]) + mp.mpf(par["mu_m"])) / mp.mpf(par["m"])
        near = sorted([mp.re(x) for x in E], key=lambda x: abs(x - w02))[:5]
        return sorted(float((x - w02) / (q * q * mp.sqrt(w02))) for x in near)


def steps_part6():
    """6a: the symbolic side, the second-order operator of the stretch level against the claimed closed forms; the
    numerical side, the bends read from the exact spectrum at 200 random points against the closed forms D_0, D_1,
    D_1, D_2, D_2 (no perturbation formula on the numerical side). H5: the second harmonic's selection rule"""
    def mk(idx):
        def s_():
            return sym_effective(idx)

        def n(r):
            par = dict(mu_e=r.uniform(.3, 3), K_e=r.uniform(.3, 3), mu_c=r.uniform(0.05, 3), mu_m=r.uniform(.2, 4),
                       K_m=r.uniform(.2, 4), A=r.uniform(0, 1), rho=r.uniform(.3, 3), m=r.uniform(.05, 4), a=1.0)
            Dc = D_closed(par)
            cl = sorted([Dc[0], Dc[1], Dc[1], Dc[2], Dc[2]])
            return np.array(bends_exact(par, np.eye(3)[idx])), np.array(cl), max(abs(x) for x in cl) + 1e-300
        return s_, n

    out = []
    for idx, nm in ((2, "along_eL"), (0, "across_eL")):
        s_, n = mk(idx)
        out.append(dict(name=f"6a.effective_{nm}", kind="identity", sym=s_, num=n, n=STEP_POINTS))
    if AMEND["H5"]:
        out.append(second_harmonic_step())
    return out


def second_harmonic_step():
    """H5: the turning split Z = S1 + i S2 about e_L (S1, S2 the two tensors of the split): Z Z = 0 and tr(Z Z) = 0,
    so no term of second order in Z drives the frequency 2 omega0; the second order that is left, (Z Z* + Z* Z) / 2,
    is static: 1 - e_L e_L^T, a stretch of size in the plane of the turn"""
    th, ph = sp.symbols("theta phi", real=True)

    def sym():
        eL = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
        e1 = sp.Matrix([sp.cos(th) * sp.cos(ph), sp.cos(th) * sp.sin(ph), -sp.sin(th)])
        e2 = sp.Matrix([-sp.sin(ph), sp.cos(ph), 0])
        Z = ((e1 * e1.T - e2 * e2.T) + sp.I * (e1 * e2.T + e2 * e1.T)) / sp.sqrt(2)
        Zb = Z.applyfunc(sp.conjugate)
        ZZ = (Z * Z).applyfunc(lambda e: sp.simplify(sp.expand(e)))
        st = ((Z * Zb + Zb * Z) / 2).applyfunc(lambda e: sp.simplify(sp.expand(e)))
        lhs = sp.Matrix.vstack(ZZ.reshape(9, 1), sp.Matrix([sp.simplify(ZZ.trace())]), st.reshape(9, 1))
        rhs = sp.Matrix.vstack(sp.zeros(9, 1), sp.Matrix([0]), (sp.eye(3) - eL * eL.T).reshape(9, 1))
        return lhs, rhs

    def num(r):
        eL = r.normal(size=3)
        eL /= np.linalg.norm(eL)
        v = split_vectors(eL)
        Z = (v[0] + 1j * v[1])[3:].reshape(3, 3)
        lhs = np.r_[(Z @ Z).reshape(-1), np.trace(Z @ Z), ((Z @ Z.conj() + Z.conj() @ Z) / 2).reshape(-1)]
        rhs = np.r_[np.zeros(9), 0.0, (np.eye(3) - np.outer(eL, eL)).reshape(-1)]
        return lhs, rhs, 1.0

    return dict(name="6.second_harmonic_rule", kind="identity", sym=sym, num=num)


def steps_part7():
    e = sp.symbols("e11 e22 e33 e12 e13 e23", real=True)

    def cauchy_sym():
        E = sp.Matrix([[e[0], e[3], e[4]], [e[3], e[1], e[5]], [e[4], e[5], e[2]]])
        th, ph = sp.symbols("theta phi", real=True)
        n = sp.Matrix([sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)])
        val = sp.expand(((n.T * E * n)[0, 0]) ** 2)
        avg = sp.integrate(sp.integrate(val * sp.sin(th), (ph, 0, 2 * sp.pi)), (th, 0, sp.pi)) / (4 * sp.pi)
        return sp.expand(avg), sp.expand((2 * (E * E).trace() + E.trace() ** 2) / 15)

    def cauchy_num(r):
        x = r.normal(size=(3, 3))
        E = x + x.T
        n, w = _SN, _SW
        val = float(np.sum(w * np.einsum("ni,ij,nj->n", n, E, n) ** 2))
        return val, (2 * np.trace(E @ E) + np.trace(E) ** 2) / 15

    return [dict(name="7.cauchy_3d", kind="identity", sym=cauchy_sym, num=cauchy_num)]


# ============================================================================ the count (part 7)
def count_relations(kind="locked"):
    """part 7 for one member, from its own inertia and energy. The inertia I_eff(delta) at s = 2 (section 2): free and
    neighbor-locked m (delta^2 + 4) / 4, displacement-locked m delta^2, irrotational 4 m delta^2 / (4 + delta^2); the
    kinetic normalization REPRODUCES where I_eff vanishes with the split as a constant times delta^2 (the terms beyond
    listed), DIFFERS where it does not vanish. The field's quantities the member's potential reaches as functions of
    (m, k, k3, k4): the split's quadratic k/16 and the relaxed quartic b; a relation counts only for every law (the
    Jacobian's rank). The differences (members that give the law): the second-order observables of the clock, the
    rate's Omega_1 (Omega = Omega_c + Omega_1 J; the irrotational member's 1/s^2 term adds J / (8 m)) and the split's
    a3 (delta_r = a1 J^1/2 + a3 J^3/2) under each reading r of Q (Q, F F^T, ln Q; the size relaxed,
    S = -delta^2 (k + k3) / (16 k)); a difference is a relation between Omega_1 and a3 that the member forces for
    every law and that the field (the same energy in the split, b free, no further term) does not have, under all
    three readings"""
    m, k, y, d, a1 = sp.symbols("m k y delta a1", positive=True)
    k3, k4, a3, bf = sp.symbols("k3 k4 a3 b_f", real=True)
    inertia = {"free": m * (d ** 2 + 4) / 4, "neighbor": m * (d ** 2 + 4) / 4, "locked": m * d ** 2,
               "irrotational": 4 * m * d ** 2 / (4 + d ** 2)}[kind]
    ser = sp.series(inertia, d, 0, 6).removeO()
    i0, i2 = ser.coeff(d, 0), ser.coeff(d, 2)
    if i0 != 0 or i2 == 0:
        kin = dict(state="DIFFERS", why="the inertia does not vanish with the split" if i0 != 0 else "no delta^2 term",
                   inertia=str(inertia))
    else:
        extra = sp.simplify(inertia - i2 * d ** 2)
        kin = dict(state="REPRODUCES", constant=str(i2), inertia=str(inertia),
                   beyond=None if extra == 0 else str(sp.series(extra, d, 0, 6).removeO()))
    q4 = -(3 * k ** 2 + 2 * k * k3 - k * k4 + 2 * k3 ** 2) / (1024 * k)
    quant = sp.Matrix([k / 16, q4]) if kin["state"] != "REPRODUCES" else sp.Matrix([m, k / 16, q4])
    nums = [m, k, k3, k4]
    rank_general = quant.jacobian(nums).rank()
    per_law = {}
    for law, (r3, r4) in LAW_K34.items():
        ql = quant.subs({k3: r3 * k, k4: r4 * k})
        rk = ql.jacobian([m, k]).rank()
        per_law[law] = dict(rank=int(rk), quantities=len(quant),
                            relation=str(sp.simplify(ql[-1] / ql[-2])) if rk < len(quant) else None)
    out = dict(kind=kind, kinetic=kin, rank_general=int(rank_general), quantities=len(quant),
               relation_general=None if rank_general == len(quant) else "found", per_law=per_law,
               size_relation="k (8 S^2 + delta^2) / 16 for every central law (step 4.gap_and_size); in three "
                             "dimensions lambda = mu (step 7.cauchy_3d); the field has no size variable, so it "
                             "reaches no input of the field")
    if kind not in ("locked", "irrotational"):
        out.update(rate=None, difference_under_all_readings=False, why_no_rate="the member gives no split at small "
                   "charge: no second-order observable of a clock")
        return out
    c0 = sp.Integer(0) if kind == "locked" else 1 / (16 * m)

    def second_order(a_, b_, c0_):
        """the clock of E = J^2 / (4 m delta^2) + c0 J^2 + a delta^2 + b delta^4: J^2 = 2 m delta^3 V'(delta);
        delta(J) and Omega(J) = dE/dJ = J / (2 m delta^2) + 2 c0 J, to the second order"""
        Jd = 2 * sp.sqrt(m * a_) * d ** 2 * sp.sqrt(1 + 2 * b_ * d ** 2 / a_)
        sr = sp.expand(sp.series(Jd.subs(d, a1 * y + a3 * y ** 3), y, 0, 5).removeO())
        a1v = [v for v in sp.solve(sp.Eq(sr.coeff(y, 2), 1), a1) if v.is_positive is not False][0]
        a3v = sp.solve(sp.Eq(sr.coeff(y, 4).subs(a1, a1v), 0), a3)[0]
        Om = sp.series(y ** 2 / (2 * m * (a1v * y + a3v * y ** 3) ** 2) + 2 * c0_ * y ** 2, y, 0, 3).removeO()
        return sp.simplify(a1v), sp.simplify(a3v), sp.simplify(Om.coeff(y, 0)), sp.simplify(Om.coeff(y, 2))

    a1m, a3m, Omc, Om1 = second_order(k / 16, q4, c0)
    af = sp.Symbol("a_f", positive=True)
    _, a3f, _, Om1f = second_order(af, bf, sp.Integer(0))
    field_ratio = sp.simplify((a3f / Om1f).subs(af, k / 16))   # the field's own relation a3 = ratio Omega_1
    Sx = -d ** 2 * (k + k3) / (16 * k)
    readings = {"Q": d, "FFT": sp.expand(d * (2 + 2 * Sx)),
                "lnQ": sp.series(sp.log((1 + Sx + d / 2) / (1 + Sx - d / 2)), d, 0, 4).removeO()}
    rr = {}
    for r, dr in readings.items():
        dr = sp.expand(dr)
        c1, c3 = dr.coeff(d, 1), dr.coeff(d, 3)
        a3r = sp.simplify(c1 * a3m + c3 * a1m ** 3)
        rk = sp.Matrix([Om1, a3r]).jacobian([k3, k4]).rank()
        same = None
        if rk < 2:
            same = bool(sym_zero(sp.simplify(a3r - c1 * field_ratio * Om1)))
        rr[r] = dict(rank=int(rk), a3=str(a3r), forced_relation=bool(rk < 2), same_as_field=same,
                     difference=bool(rk < 2 and same is False))
    out.update(rate=dict(Omega_c=str(Omc), Omega_1=str(Om1), a1=str(a1m), readings=rr),
               difference_under_all_readings=bool(all(v["difference"] for v in rr.values())))
    return out


def count_tally(key, law_from, rel):
    """the tally of one member, by M5.71.3's section 6 lists: the review's field's inputs the member reaches (the
    kinetic normalization by its own inertia, A and C through the split's quadratic and quartic terms) in one group
    of the member's numbers (m, k, k3, k4); the others have no counterpart in a body of the cross-section"""
    removed = rel["rank_general"] < rel["quantities"]
    kin = rel["kinetic"]["state"]
    inputs = {"kinetic normalization": dict(term="R-can", state=kin),
              "A (the split's quadratic term)": dict(term="V along the split", state="REPRODUCES"),
              "C (the split's quartic term)": dict(term="V along the split", state="REPRODUCES"),
              "B (the cubic term)": dict(term=None, state="no counterpart"),
              "gradient stiffness": dict(term=None, state="no counterpart"),
              "w, g, delta, c2, the sign, units (the action of record)": dict(term=None, state="no counterpart")}
    grp = ["A (the split's quadratic term)", "C (the split's quartic term)"]
    if kin == "REPRODUCES":
        grp = ["kinetic normalization"] + grp
    group = dict(inputs=grp, member_numbers=(["m", "k", "k3", "k4"] if not removed else ["m", "k"]),
                 relation=rel.get("relation_general"))
    differences = ["a relation between the rate and the split at second order"] if \
        rel["difference_under_all_readings"] else []
    return dict(key=key, law_from=law_from, kind=rel["kind"], inputs=inputs, groups=[group], differences=differences,
                kinetic=rel["kinetic"])


# ============================================================================ the parts
def part_1(C, logf=print):
    res = check_steps(steps_part1())
    return dict(steps=res)


def _members_2d(C):
    out = []
    for law in C["laws"]:
        out.append(("free", law, 0.0, f"2|free|{law}"))
        out.append(("neighbor", law, 0.0, f"2|neighbor|{law}"))
    return out


def part_2(C, logf=print):
    recs = []
    for kind, law, kap, key in _members_2d(C):
        recs.append(member2d_record(Member2D(kind, law, C, kap), C, key, logf))
    return dict(steps=check_steps(steps_part2()), members=recs)


def part_3(C, logf=print):
    recs = []
    for law in C["laws"]:
        for kap in C["kappas"]:
            recs.append(member2d_record(Member2D("locked", law, C, kap), C, f"3|locked kappa/k={kap:g}|{law}", logf))
        recs.append(member2d_record(Member2D("irrotational", law, C, 0.0), C, f"3a|irrotational|{law}", logf))
    # the options of the review's Table 7, printed: the body's gap read for a body at rest against the clock's rate
    Om = math.sqrt(C["k"] / C["m"]) / 4
    opts = []
    for kap in C["kappas"]:
        g_used = math.sqrt(gap_num() * kap * C["k"] / C["m"])
        g_writ = math.sqrt(2.0 * kap * C["k"] / C["m"])
        g_def = math.sqrt(kap * C["k"] / C["m"])
        opts.append(dict(kappa_over_k=kap, gap=g_used, gap_as_written=g_writ, gap_from_definitions=g_def,
                         clock_rate=Om, option="(iii)" if g_used > Om else "(iv)",
                         option_as_written="(iii)" if g_writ > Om else "(iv)",
                         option_from_definitions="(iii)" if g_def > Om else "(iv)",
                         mu_c_per_unit_a=mu_c_of_kappa(kap * C["k"], 1.0)))
    return dict(steps=check_steps(steps_part3()), members=recs,
                printed=dict(options=opts, clock_rate_leading=Om, H1=AMEND["H1"]))


def part_4(C, logf=print):
    res = check_steps(steps_part4())
    signs = {}
    for law in C["laws"]:
        r3, r4 = LAW_K34[law]
        val = relaxed_quartic_claim().subs({_k3: r3 * _k, _k4: r4 * _k})
        num = sp.nsimplify(val.subs(_k, sp.nsimplify(C["k"])))
        signs[law] = dict(value_in_k=str(sp.simplify(val / _k)), value=float(num),
                          sign=int(sp.sign(sp.simplify(val / _k))))
    # the split at which each law's rate has fallen by 1 % (printed in part 6), on the locked member
    falls = {}
    for law in C["laws"]:
        mem = Member2D("locked", law, C, 1.0)
        W0 = W2(0.0, 0.0, law, C["k"])
        _, Hd = to_ds(W0["g"], W0["H"])
        Om0 = math.sqrt(Hd[0, 0] / (2 * C["m"]))

        def ratio(d, mem=mem, Om0=Om0):
            r = relaxed_in_S(mem, 0.0, d)
            gd, _ = to_ds(r["ev"]["g"][:2], r["ev"]["H"][:2, :2])
            return math.sqrt(gd[0] / (2 * C["m"] * d)) / Om0 - 0.99

        try:
            dfall = float(brentq(ratio, 1e-3, 0.9, xtol=1e-12))
        except ValueError:
            dfall = None
        falls[law] = dict(split_at_1pct=dfall, Omega0=Om0)
    return dict(steps=res, signs=signs, falls=falls)


def part_5(C, logf=print):
    """B5 under both spring laws: kappa_c and Omega_c rest on f''(1) = k alone, but the clock at a finite charge and
    the global least rest on the law's higher derivatives, so every member runs under each law"""
    recs, th = [], {}
    for law in C["laws"]:
        recs.append(body3d_record("none", 0.0, law, C, f"5|no lock|{law}", logf))
        for kap in C["kappas"]:
            recs.append(body3d_record("twist", kap, law, C, f"5|twist lock kappa/k={kap:g}|{law}", logf))
        for kap in C["kappas"]:
            recs.append(body3d_record("full", kap, law, C, f"5|full lock kappa/k={kap:g}|{law}", logf))
        th[law] = thresholds_3d(law, C)
    kc = kappa_c_formula(C)
    return dict(steps=check_steps(steps_part5(C) + steps_part5a()), members=recs, thresholds=th, kappa_c=kc,
                omega_c=omega_c3(C), laws=list(C["laws"]),
                printed=dict(kappa_c_rests_on="f''(1) = k only; the thresholds at finite charge and the global least "
                                              "rest on the whole law"))


def _grid_points(C):
    u = C["waves_units"]
    g = C["grid"]
    for mu_c, mu_m, A, m in itertools.product(g["mu_c"], g["mu_m"], g["A"], g["m"]):
        yield dict(mu_e=u["mu_e"], K_e=u["K_e"], rho=u["rho"], a=u["a"], mu_c=mu_c, mu_m=mu_m, K_m=mu_m, A=A, m=m)


def _dfact(n):
    return 1 if n <= 0 else n * _dfact(n - 2)


def round_body_quartic():
    """H2, printed beside 6b: a round body (r0 = 1) of central springs, U = diag(1 + S + delta/2, 1 + S - delta/2,
    1 + T), S and T of order delta^2; the average over the sphere by its moments
    <n_x^2i n_z^2l> = (2i - 1)!! (2l - 1)!! / (2i + 2l + 1)!!. Held in a medium that resists its stretch r times as
    much as the body itself (r = mu_e / mu_m, with K_e / K_m = r as on the grid), the (S, T) block of the quartic
    order is (1 + r) times the body's own; the relaxed quartic q4(r) = c4 - b^T Q^-1 b / (4 (1 + r)), Q the body's
    (S, T) form, b the couplings to delta^2"""
    t, S, T, d, cx, cz, r = sp.symbols("t S T delta cx cz r", real=True)
    gens = (t, S, T, d, cx, cz, _k, _k3, _k4)

    def tr(P):
        return sp.Poly.from_dict({m_: c for m_, c in P.as_dict().items() if m_[0] <= 4}, *gens, domain="QQ")

    e = sp.Poly(sp.expand((1 + t ** 2 * S + t * d / 2) ** 2 * cx + (1 + t ** 2 * S - t * d / 2) ** 2 * (1 - cx - cz) +
                          (1 + t ** 2 * T) ** 2 * cz - 1), *gens, domain="QQ")
    e2 = tr(e * e)
    e3 = tr(e2 * e)
    e4 = tr(e3 * e)
    x = e * sp.Rational(1, 2) - e2 * sp.Rational(1, 8) + e3 * sp.Rational(1, 16) - e4 * sp.Rational(5, 128)
    x2 = tr(x * x)
    x3 = tr(x2 * x)
    x4 = tr(x3 * x)
    f = tr(sp.Poly(_k, *gens, domain="QQ") * x2 * sp.Rational(1, 2) + sp.Poly(_k3, *gens, domain="QQ") * x3 *
           sp.Rational(1, 6) + sp.Poly(_k4, *gens, domain="QQ") * x4 * sp.Rational(1, 24))
    V = 0
    for mon, c in f.as_dict().items():
        i, l_ = mon[4], mon[5]
        V += c * sp.Rational(_dfact(2 * i - 1) * _dfact(2 * l_ - 1), _dfact(2 * (i + l_) + 1)) * \
            t ** mon[0] * S ** mon[1] * T ** mon[2] * d ** mon[3] * _k ** mon[6] * _k3 ** mon[7] * _k4 ** mon[8]
    V = sp.expand(V)
    V2, V4 = V.coeff(t, 2), V.coeff(t, 4)
    Q = sp.Matrix([[V4.coeff(S, 2).subs({T: 0, d: 0}), V4.coeff(S, 1).coeff(T, 1).subs(d, 0) / 2],
                   [V4.coeff(S, 1).coeff(T, 1).subs(d, 0) / 2, V4.coeff(T, 2).subs({S: 0, d: 0})]])
    bv = sp.Matrix([V4.coeff(S, 1).coeff(d, 2).subs(T, 0), V4.coeff(T, 1).coeff(d, 2).subs(S, 0)])
    c4 = V4.subs({S: 0, T: 0}).coeff(d, 4)
    q4 = sp.simplify(c4 - (bv.T * Q.inv() * bv)[0, 0] / (4 * (1 + r)))
    out = dict(gap=str(sp.factor(V2)), body_form=str(Q), couplings=str(list(bv)), unrelaxed=str(sp.factor(c4)),
               laws={})
    for law, (r3, r4) in LAW_K34.items():
        ql = sp.factor(sp.simplify(q4.subs({_k3: r3 * _k, _k4: r4 * _k})))
        num_ = sp.numer(sp.together(ql))
        roots = [float(z) for z in sp.solve(sp.Eq(num_, 0), r) if z.is_real and z > 0]
        out["laws"][law] = dict(q4_of_r=str(ql), free=str(sp.factor(ql.subs(r, 0))), sign_turns_at_r=roots,
                                q4=ql)
    return out


def part_6(C, logf=print):
    res = check_steps(steps_part6())
    eL = np.array([0.0, 0.0, 1.0])
    dirs = dict(along=np.array([0.0, 0.0, 1.0]), across=np.array([1.0, 0.0, 0.0]))
    split = split_vectors(eL)
    circ = [(split[0] + 1j * split[1]) / math.sqrt(2)]
    # 6b: from the closed forms (6a's claimed side) and the sign of part 4's quartic (the body's own nonlinearity)
    mu_e, K_e, mu_c, mu_m, K_m, Asym, rho, m = _sym_waves()
    w0 = sp.sqrt(2 * (mu_e + mu_m) / m)
    Dsym = {0: (Asym + 8 * mu_e ** 2 / (3 * rho * w0 ** 2)) / (m * w0), 1: (Asym + 2 * mu_e ** 2 / (rho * w0 ** 2)) /
            (m * w0), 2: Asym / (m * w0)}
    fed = {}
    for dn, kh in dirs.items():
        tot = {}
        for mv, Vm in sectors(kh).items():
            tot[abs(mv)] = tot.get(abs(mv), 0.0) + float(sum(np.linalg.norm(Vm.conj().T @ v) ** 2 for v in circ))
        fed[dn] = tot
    w6b, across_printed = {}, {}
    for law in C["laws"]:
        r3, r4 = LAW_K34[law]
        lsign = int(sp.sign(sp.simplify(relaxed_quartic_claim().subs({_k3: r3 * _k, _k4: r4 * _k}) / _k)))
        for dn in dirs:
            for acase, Aval in (("A=0", 0), ("A>0", sp.Symbol("A_pos", positive=True))):
                brs = []
                for mv, wt in fed[dn].items():
                    if wt <= 1e-20 or mv not in Dsym:
                        continue
                    Dv = sp.simplify(Dsym[mv].subs(Asym, Aval))
                    sg = 0 if Dv == 0 else (1 if Dv.is_positive else (-1 if Dv.is_negative else None))
                    brs.append(dict(sector=mv, weight=wt, D=str(Dv), D_sign=sg if sg is not None else 99,
                                    D_value_sign_weight=sg or 0))
                if AMEND["H2"] and dn == "across":
                    across_printed[f"{law}|{dn}|{acase}"] = dict(branches=brs, word=None,
                                                                 why="the turning split is three waves here")
                    continue
                w6b[f"{law}|{dn}|{acase}"] = dict(read_6b(brs, lsign), law_sign=lsign,
                                                  sign_named="the body's own nonlinearity (part 4, the free body)")
    medium = None
    if AMEND["H2"]:
        rb = round_body_quartic()
        rs = sorted({p_["mu_e"] / p_["mu_m"] for p_ in _grid_points(C)})
        medium = dict(rb, laws={})
        for law, v in rb["laws"].items():
            sides = {}
            for rv in rs:
                val = float(v["q4"].subs({sp.Symbol("r", real=True): rv, _k: 1}))
                sides[f"{rv:g}"] = "negative" if val < 0 else ("positive" if val > 0 else "zero")
            medium["laws"][law] = dict({k_: v[k_] for k_ in ("q4_of_r", "free", "sign_turns_at_r")},
                                       grid_r_signs=sides)
        medium["reading"] = ("the medium taken as r = mu_e / mu_m times the central-spring body, in its size and in "
                             "its stretch alike; the grid's (N5) body, with K_m = mu_m, is not a central-spring body "
                             "(that body has K = 5 mu / 3): printed, no word")
    # 6c: the grid's points (192 at the plan's constants)
    sh_rule = AMEND["H5"]
    pts = []
    for par in _grid_points(C):
        w0n = omega0(par)
        ch = channel_finds(par, w0n, circ)
        row = dict(par=par, omega0=w0n, w=ch["words"], crossings=ch["crossings"], finds=ch["record"],
                   near_bar=ch["near_bar"],
                   kappa_per_body=par["mu_c"] * (2.0 if AMEND["H1"] else 1.0) * par["a"] ** 3)
        row["incompressible"] = channel_finds(par, w0n, circ, incompressible=True)["words"]
        if not sh_rule:
            row["second_harmonic"] = channel_finds(par, 2 * w0n, second_harmonic_vectors(eL),
                                                   exclude_stretch=False)["words"]
        sp_ = long_wave_speeds(par, dirs["across"])
        Me, _ = effective_matrix(par, dirs["across"])
        row["speeds"] = dict(transverse=float(sp_[0]), longitudinal=float(sp_[-1]),
                             stretch=[float(math.sqrt(max(x, 0))) for x in np.linalg.eigvalsh(Me)])
        row["D"] = D_closed(par)
        pts.append(row)
    near_total = sum(r_["near_bar"] for r_ in pts)
    return dict(steps=res, words_6b=w6b, across_printed=across_printed, fed=fed, medium_quartic=medium, points=pts,
                near_bar=dict(points=sum(1 for r_ in pts if r_["near_bar"]), finds=near_total, band=NEAR_BAR),
                trends=channel_trends(pts), n_points=len(pts), amend=dict(AMEND),
                printed=dict(review_demand="one speed for light and matter, to one part in 1e11 (review Sec. 13.1)",
                             second_harmonic=("the selection rule, step 6.second_harmonic_rule" if sh_rule else
                                              "the scan at 2 omega0")))


def channel_trends(pts):
    """the direction in which each parameter moves k_*: over pairs of points that differ in that parameter only and
    both carry a channel of the same wave (the overall word under H3, the word across e_L as written)"""
    key = "all" if AMEND["H3"] else "across"
    out = {}
    for prm in ("mu_c", "mu_m", "A", "m"):
        up = down = same = 0
        for a_, b_ in itertools.combinations(pts, 2):
            pa, pb = a_["par"], b_["par"]
            if any(pa[o] != pb[o] for o in ("mu_c", "mu_m", "A", "m") if o != prm) or pa[prm] == pb[prm]:
                continue
            wa, wb = a_["w"][key], b_["w"][key]
            if wa["word"] != "CHANNEL AT k_*" or wb["word"] != "CHANNEL AT k_*" or wa["wave"] != wb["wave"]:
                continue
            lo, hi = (wa, wb) if pa[prm] < pb[prm] else (wb, wa)
            up += hi["k_star"] > lo["k_star"]
            down += hi["k_star"] < lo["k_star"]
            same += hi["k_star"] == lo["k_star"]
        out[prm] = dict(raises_k_star=int(up), lowers_k_star=int(down), unchanged=int(same))
    return dict(per_parameter=out, word_read=key)


def part_7(C, state, logf=print):
    rel = {kind: count_relations(kind) for kind in ("free", "neighbor", "locked", "irrotational")}
    tallies = []
    for law in C["laws"]:
        for kind, key in (("free", f"2|free|{law}"), ("neighbor", f"2|neighbor|{law}")):
            tallies.append(count_tally(f"7|{kind}|{law}", key, rel[kind]))
        for kap in C["kappas"]:
            tallies.append(count_tally(f"7|locked kappa/k={kap:g}|{law}", f"3|locked kappa/k={kap:g}|{law}",
                                       rel["locked"]))
        tallies.append(count_tally(f"7|irrotational|{law}", f"3a|irrotational|{law}", rel["irrotational"]))
    return dict(steps=check_steps(steps_part7()), relations=rel, tallies=tallies)


PARTS = ("1", "2", "3", "4", "5", "6", "7")


def run_part(name, C, state, logf=print):
    fn = {"1": part_1, "2": part_2, "3": part_3, "4": part_4, "5": part_5, "6": part_6}.get(name)
    if name == "7":
        return part_7(C, state, logf)
    return fn(C, logf)


# ============================================================================ the checks K-1 to K-8
def check_K1(C):
    res = check_steps(steps_part1())
    fail = check_steps(steps_part1(failing=True))
    n4f = [s for s in fail["steps"] if s["name"] == "1.N4"][0]
    return dict(met=bool(res["all_checked"]), known=res, failing_input=dict(
        what="U read in place of (N4) on a turned body: it stands at beta", fails=not n4f["ok"],
        num_worst_rel=n4f["num_worst_rel"], sym_ok=n4f["sym_ok"]))


def integrate_2d(F0, Fd0, law, C, kappa, t_end, n_out=2001, rtol=1e-13):
    """the cross-section's full F (four coordinates): m F'' = -dW/dF - d(lock)/dF, DOP853"""
    k, m = C["k"], C["m"]
    kap = kappa * k
    n = np.stack([np.cos(_TH), np.sin(_TH)], axis=1)

    def grad(F):
        Fn = n @ F.T
        Dn = Fn - n
        e = np.einsum("ni,ni->n", Dn, Fn + n)
        _, g1, _ = law_g(law, k, e, 1.0 + e)
        gW = 2 * np.einsum("n,ni,nj->ij", g1, Fn, n) / len(n)
        if kap:
            a, b = F[0, 0] + F[1, 1], F[1, 0] - F[0, 1]
            r = math.hypot(a, b)
            dca, dcb = b * b / r ** 3, -a * b / r ** 3
            gL = -2 * kap * np.array([[dca, -dcb], [dcb, dca]])
            gW = gW + gL
        return gW

    def energy(F, Fd):
        Fn = n @ F.T
        Dn = Fn - n
        e = np.einsum("ni,ni->n", Dn, Fn + n)
        g0, _, _ = law_g(law, k, e, 1.0 + e)
        E = m / 2 * np.sum(Fd * Fd) + float(np.mean(g0))
        if kap:
            a, b = F[0, 0] + F[1, 1], F[1, 0] - F[0, 1]
            E += 2 * kap * (1 - a / math.hypot(a, b))
        return E

    def rhs(t, y):
        F, Fd = y[:4].reshape(2, 2), y[4:].reshape(2, 2)
        return np.r_[Fd.reshape(-1), (-grad(F) / m).reshape(-1)]

    ts = np.linspace(0, t_end, n_out)
    sol = solve_ivp(rhs, (0, t_end), np.r_[F0.reshape(-1), Fd0.reshape(-1)], method="DOP853", rtol=rtol,
                    atol=rtol * 1e-3, t_eval=ts)
    if not sol.success:
        raise CodeFault(f"the integrator failed: {sol.message}")
    out = []
    for i in range(len(sol.t)):
        F, Fd = sol.y[:4, i].reshape(2, 2), sol.y[4:, i].reshape(2, 2)
        L, Cc = L_C_num(F, Fd, m)
        out.append((sol.t[i], F, Fd, L, Cc, energy(F, Fd)))
    return out


def turn_time(C):
    return TURNS * 2 * math.pi / (math.sqrt(C["k"] / C["m"]) / 4)


def min_det(tr):
    """the smallest det F along a trajectory: the body stays inside its domain (section 1, det F > 0) while it is
    above zero"""
    return float(min(np.linalg.det(x[1]) for x in tr))


def check_K2(C):
    """the known answer from the start (alpha, beta, p, q) = (0.3, 1.1, 1.15, 0.9) with its rates; the failing input
    (amendment 2) from a start one fifth as strong, (0.3, 1.1, 1.03, 0.98) with one fifth of the rates, which keeps
    the locked body inside det F > 0; each start's smallest det F is tested (zero or below: the check is not met)"""
    law = C["laws"][0]
    T = turn_time(C)

    def drift(kap, sc):
        p, q = 1 + 0.15 * sc, 1 - 0.1 * sc
        F0 = _F2num(0.3, 1.1, p, q)
        Fd0 = _F2dot(0.3, 1.1, p, q, 0.31 * sc, -0.12 * sc, 0.02 * sc, -0.015 * sc)
        tr = integrate_2d(F0, Fd0, law, C, kap, T)
        L0, C0, E0 = tr[0][3], tr[0][4], tr[0][5]
        sc_ = max(abs(L0), abs(C0), 1e-300)
        return dict(L=max(abs(x[3] - L0) for x in tr) / sc_, C=max(abs(x[4] - C0) for x in tr) / sc_,
                    E=max(abs(x[5] - E0) for x in tr) / abs(E0),
                    J=max(abs(x[3] + x[4] - L0 - C0) for x in tr) / sc_, min_det_F=min_det(tr), start_scale=sc)
    free = drift(0.0, 1.0)
    met = free["L"] <= 1e-10 and free["C"] <= 1e-10 and free["E"] <= 1e-10 and free["min_det_F"] > 0
    lk = drift(C["kappas"][1], 0.2)
    inside = lk["min_det_F"] > 0
    return dict(met=bool(met and inside), known=free, failing_input=dict(
        what="the displacement lock on: C drifts while J holds (a start one fifth as strong, amendment 2)",
        fails=bool(lk["C"] > 1e-10 and lk["J"] <= 1e-10), C_drifts=bool(lk["C"] > 1e-10),
        J_holds=bool(lk["J"] <= 1e-10), inside_domain=bool(inside), drifts=lk))


_RING_FN = {}


def ring_coeffs(N, phi, law, C):
    """the Taylor coefficients of a ring of N masses tied to the center, at the angle phi: the per-direction
    polynomial summed over the ring's directions"""
    poly, S, d, c2 = per_angle_poly()
    r3, r4 = LAW_K34[law]
    key = (law, C["k"])
    if key not in _RING_FN:
        _RING_FN[key] = {mon: sp.lambdify(c2, coef.subs({_k: C["k"], _k3: r3 * C["k"], _k4: r4 * C["k"]}), "math")
                         for mon, coef in poly.terms()}
    angs = [2 * math.pi * j / N + phi for j in range(N)]
    return {mon: math.fsum(f(math.cos(a) ** 2) for a in angs) / N for mon, f in _RING_FN[key].items()}


def check_K3(C):
    """the averaged spring energy (the parts' functions avg_taylor and W2) against rings of N masses tied to the
    center at the angle phi: the gap, the third order (no angle), the relaxed quartic"""
    rows, met = [], True
    avg = avg_taylor()
    for law in C["laws"]:
        r3, r4 = LAW_K34[law]
        sub = {_k: C["k"], _k3: r3 * C["k"], _k4: r4 * C["k"]}
        av = {mon: float(v.subs(sub)) for mon, v in avg.items()}
        W0 = W2(0.0, 0.0, law, C["k"])
        _, Hd = to_ds(W0["g"], W0["H"])
        gap_W2 = Hd[0, 0] / 2
        for N in (5, 12):
            worst_gap, worst3, worstq = 0.0, 0.0, 0.0
            for phi in (0.0, 0.37, 1.1):
                rc = ring_coeffs(N, phi, law, C)
                worst_gap = max(worst_gap, abs(rc[(0, 2)] - av[(0, 2)]) / abs(av[(0, 2)]),
                                abs(rc[(0, 2)] - gap_W2) / abs(gap_W2))
                for mon in [m_ for m_ in av if sum(m_) == 3]:
                    worst3 = max(worst3, abs(rc.get(mon, 0.0) - av[mon]) / C["k"])
                _, qr = relaxed_quartic_from(rc)
                _, qa = relaxed_quartic_from(av)
                worstq = max(worstq, abs(qr - qa) / abs(qa))
            ok = worst_gap <= K3_BAR and worst3 <= K3_BAR and worstq <= K3_BAR
            met = met and ok
            rows.append(dict(law=law, N=N, gap=worst_gap, third=worst3, quartic=worstq, ok=ok))
    law = C["laws"][0]
    g4 = [ring_coeffs(4, phi, law, C)[(0, 2)] for phi in (0.0, math.pi / 8, math.pi / 4)]
    spread = (max(g4) - min(g4)) / abs(float(avg[(0, 2)].subs({_k: C["k"], _k3: 0, _k4: 0})))
    return dict(met=bool(met), known=rows, failing_input=dict(
        what="4 masses: the gap depends on the angle", fails=bool(spread > K3_BAR), gap_spread=spread, gaps=g4))


def load_readers_713(kdir):
    src = (HERE / READERS_713) if FROZEN else (RDIR / "scripts" / READERS_713)
    got = sha256_file(src)
    if got != READERS_713_PIN:
        raise CodeFault(f"{READERS_713}: sha256 {got} is not the pin")
    dst = Path(kdir) / "cache" / "m5_71_3_import" / "scripts_frozen"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst / READERS_713)
    if sha256_file(dst / READERS_713) != READERS_713_PIN:
        raise CodeFault("the copy of the readers differs from the pin")
    name = "m5_71_3_readers_pinned"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, dst / READERS_713)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    own_dirs(kdir)
    return mod


def synthetic_records():
    """twenty records for K-4, each of one reader"""
    Js = list(LAW_JS_PLAN)
    J = np.array(Js)
    recs = [
        ("law", dict(Js=Js, splits=list(0.7 * J ** 0.5), rates=[0.31] * 17)),
        ("law", dict(Js=Js, splits=list(0.7 * J ** (1 / 3)), rates=[0.31] * 17)),
        ("law", dict(Js=Js, splits=[0.0] * 17, rates=list(2 * J))),
        ("law", dict(Js=Js, splits=[0.2] * 17, rates=list(J))),
        ("law", dict(Js=Js, splits=list(0.7 * J ** 0.49), rates=[0.31] * 17)),
        ("law", dict(Js=Js, splits=[0.0] * 17, rates=list(J), zero_needs_steps=True, zero_steps_closed=False)),
        ("B1", dict(rows=[dict(J=j, split=0.1 * j ** 0.5, scale=1.0, rigid_residual=1e-12) for j in Js])),
        ("B1", dict(rows=[dict(J=j, split=0.0, scale=1.0, rigid_residual=0.0) for j in Js])),
        ("B2", dict(family=[dict(split=d, KE=0.6 * d * d, I=d * d, Omega=1.0) for d in B2_FAMILY])),
        ("B2", dict(family=[dict(split=d, KE=0.6 + 0.1 * d * d, I=d * d, Omega=1.0) for d in B2_FAMILY])),
        ("B2", dict(family=[dict(split=d, KE=0.6 * d, I=d * d, Omega=1.0) for d in B2_FAMILY])),
        ("B2", dict(family=[dict(split=d, KE=0.0, I=d * d, Omega=1.0) for d in B2_FAMILY])),
        ("B2", dict(family=[dict(split=0.3, KE=0.5, I=0.09, Omega=1.0)] * 5)),
        ("B3", dict(split_at_J0=0.0, scale=1.0, curvature=0.21, curvature_scale=1.0)),
        ("B3", dict(split_at_J0=0.3, scale=1.0, curvature=0.21, curvature_scale=1.0)),
        ("B3", dict(split_at_J0=0.0, scale=1.0, curvature=-0.1, curvature_scale=1.0)),
        ("B4", dict(noether=True, least_energy_fixed_charge_rate_free=True)),
        ("B5", dict(tilt_curvatures=[0.1, 0.2], tilt_scales=[1.0, 1.0], global_on_branch=True)),
        ("B5", dict(tilt_curvatures=[-0.1, 0.2], tilt_scales=[1.0, 1.0], global_on_branch=True)),
        ("B5", dict(pinned=True, constrained_least_on_branch=True)),
    ]
    return recs


def toy_inertia_record(C):
    """K-4's failing input: a member whose inertia I0 + m delta^2 does not vanish with the split, through the parts'
    machinery; its law word against the known word THE LAW"""
    mem = Member2D("toy_I0", "hooke", C, I0=0.5)
    splits, rates = [], []
    for J in C["law_Js"]:
        r = newton(lambda x, J=J: mem.energy(x, J), np.array([0.05, -0.05]), valid=mem.valid)
        splits.append(abs(float(r["x"][0] - r["x"][1])))
        rates.append(mem.rate(r["x"], J))
    return dict(Js=list(C["law_Js"]), splits=splits, rates=rates)


def check_K4(C, kdir):
    old = load_readers_713(kdir)
    rows, met = [], True
    for i, (kind, rec) in enumerate(synthetic_records()):
        if kind == "law":
            mine = read_conditions(dict(law=rec))["law"]["word"]
            theirs = old.read_conditions(dict(law=rec))["law"]["word"]
        else:
            mine = READERS[kind](rec)["word"]
            theirs = old.READERS[kind](rec)["word"]
        rows.append(dict(i=i, reader=kind, mine=mine, theirs=theirs, same=mine == theirs))
        met = met and mine == theirs
    toy = toy_inertia_record(C)
    w = read_conditions(dict(law=toy))["law"]["word"]
    return dict(met=bool(met and len(rows) == 20), known=rows, failing_input=dict(
        what="an inertia that does not vanish with the split, against the word THE LAW", word=w,
        fails=bool(w != "THE LAW"), splits_head=toy["splits"][:3]))


def _toy_energy(beta):
    def f(x):
        X, Y = x
        E = X * X * (X - 2) ** 2 - beta * X ** 3 + Y * Y
        gX = 2 * X * (X - 2) ** 2 + 2 * X * X * (X - 2) - 3 * beta * X * X
        HXX = 2 * (X - 2) ** 2 + 8 * X * (X - 2) + 2 * X * X - 6 * beta * X
        eabs = abs(X * X * (X - 2) ** 2) + abs(beta * X ** 3) + Y * Y
        return dict(E=float(E), g=np.array([gX, 2 * Y]), H=np.array([[HXX, 0.0], [0.0, 2.0]]),
                    gscale=abs(2 * X * (X - 2) ** 2) + abs(2 * X * X * (X - 2)) + abs(3 * beta * X * X) + abs(2 * Y),
                    eres=RES_EPS * eabs, escale=eabs, hscale=1.0, Z=None)
    return f


def check_K5(C):
    """the global least on toys: (A) the other state lower by construction (beta = 0.1, at x near 2); (B) the clock
    lowest (beta = -0.1); (C) the starts stopped before converging: fewer than 3 converged, NOT SHOWN"""
    st = lambda i: np.array([rng_for(5, i).uniform(-1, 3), rng_for(6, i).normal()])  # noqa: E731
    onb = lambda r: abs(r["x"][0]) < 0.5  # noqa: E731
    A = global_least(_toy_energy(0.1), np.array([0.01, 0.0]), st, MIN_CONVERGED, 20, on_branch=onb)
    B = global_least(_toy_energy(-0.1), np.array([0.01, 0.0]), st, MIN_CONVERGED, 20, on_branch=onb)
    Cc = global_least(_toy_energy(-0.1), np.array([0.01, 0.0]), lambda i: st(i) + np.array([0.0, 0.5]),
                      MIN_CONVERGED, 20, on_branch=onb, start_iter=1)
    okA = A["verdict"] and not A["on_branch"] and abs(A["least"]["x"][0] - 2) < 0.3 and A["least"]["ev"]["E"] < 0
    okB = B["verdict"] and B["least_is_clock"] and B["on_branch"]
    okC = Cc["verdict"] is None
    F = global_least(_toy_energy(-0.1), np.array([0.01, 0.0]), lambda i: st(i) + np.array([0.0, 0.5]),
                     MIN_CONVERGED, 20, on_branch=onb, include_clock=False, accept_unconverged=True, start_iter=1)
    fE = F["least"]["ev"]["E"] if F.get("verdict") else None
    fails = not (F.get("verdict") and fE is not None and fE <= 1e-12)
    return dict(met=bool(okA and okB and okC), known=dict(
        A=dict(on_branch=A.get("on_branch"), least_x=summarize_run(A.get("least"))),
        B=dict(least_is_clock=B.get("least_is_clock")), C=dict(verdict=Cc["verdict"], why=Cc.get("why"))),
        failing_input=dict(what="the clock left out, an unconverged start read as the least", fails=bool(fails),
                           least_E=fE))


def k6_values(C, inertia_tilt=True):
    e1 = E1Tensor(C["e1"], inertia_tilt)
    J = C["tilt_Js"][0]
    ck = e1.clock(J)
    curv_a, _ = schur_tilts(ck["ev"]["H"], [3, 4], ck["ev"]["Z"], "all")
    known_a = -e1.vdd() / 2
    body = Body3D("full", C["laws"][0], C, C["k6_kappa"], inertia_tilt)
    c3 = body3d_clock(Body3D("full", C["laws"][0], C, C["k6_kappa"]), J, C)
    ev = body.energy(c3["x"], J)
    curv_b, _ = schur_tilts(ev["H"], [0, 1], ev["Z"], "turn")
    known_b = 2 * C["k6_kappa"] * C["k"] - C["m"] * (C["ell"] ** 2 + 1) * omega_c3(C) ** 2
    return dict(a=[float(x) for x in curv_a], known_a=known_a, b=[float(x) for x in curv_b], known_b=known_b,
                converged=bool(ck["converged"] and c3["converged"]))


def check_K6(C):
    v = k6_values(C)
    ra = max(abs(x - v["known_a"]) / abs(v["known_a"]) for x in v["a"])
    rb = max(abs(x - v["known_b"]) / abs(v["known_b"]) for x in v["b"])
    met = v["converged"] and ra <= K6A_BAR and rb <= K6_BAR
    f = k6_values(C, inertia_tilt=False)
    fa = max(abs(x - f["known_a"]) / abs(f["known_a"]) for x in f["a"])
    fb = max(abs(x - f["known_b"]) / abs(f["known_b"]) for x in f["b"])
    if AMEND["H6"]:
        labels = dict(known_b="2 kappa - m (ell^2 + 1) Omega_c^2 from the body of section 1 (amendment 1, point 6; "
                                "the plan's first 0.072 came from another construction)",
                      bar_a="2 %, the plan's (amendment 1, point 6)")
    else:
        labels = dict(known_b="2 kappa - m (ell^2 + 1) Omega_c^2, the plan's printed 0.072 beside",
                      printed_plan=C["printed"].get("k6_held_plan"), bar_a="2 %, a reading (the first wording states "
                                                                               "no bar)")
    return dict(met=bool(met), known=dict(values=v, rel_a=ra, rel_b=rb, labels=labels), failing_input=dict(
        what="the change of the inertia with the tilt left out", fails=bool(fa > K6A_BAR and fb > K6_BAR),
        rel_a=fa, rel_b=fb, values=f))


def check_K7(C):
    law = C["laws"][0]
    kap = C["kappas"][1]
    mem = Member2D("locked", law, C, kap)
    J = C["k7_J"]
    r = newton(lambda x: mem.energy(x, J), clock_start_2d(mem, J, C), valid=mem.valid)
    p, q = 1.0 + float(r["x"][0]), 1.0 + float(r["x"][1])
    Om = mem.rate(r["x"], J)
    F0 = np.diag([p, q])
    T = turn_time(C)

    dets = {}

    def run(ad, bd, tag):
        Fd0 = _F2dot(0.0, 0.0, p, q, ad, bd, 0.0, 0.0)
        tr = integrate_2d(F0, Fd0, law, C, kap, T)
        dets[tag] = min_det(tr)
        d0 = p - q
        wsplit, wang = 0.0, 0.0
        for t, F, _, _, _, _ in tr:
            Uu, s, _ = np.linalg.svd(F)
            wsplit = max(wsplit, abs((s[0] - s[1]) - d0) / d0)
            ang = math.atan2(Uu[1, 0], Uu[0, 0])
            dang = (ang - Om * t + math.pi / 2) % math.pi - math.pi / 2
            wang = max(wang, abs(dang))
        return wsplit, wang
    ws, wa = run(Om, Om, "known")
    met = r["converged"] and ws <= K7_BAR and wa <= K7_BAR
    m = C["m"]
    ad = J / (m * ((p * p + q * q) - 4 * p * p * q * q / (p * p + q * q)))
    bd = 2 * p * q * ad / (p * p + q * q)
    fs, fa = run(ad, bd, "failing")
    return dict(met=bool(met), known=dict(split=ws, angle=wa, J=J, kappa_over_k=kap, p=p, q=q, rate=Om,
                                          min_det_F=dets["known"]),
                failing_input=dict(what="started with C = 0", fails=bool(fs > K7_BAR or fa > K7_BAR), split=fs,
                                   angle=fa, min_det_F=dets["failing"]))


def check_K8(C):
    par = dict(C["k8"])
    N = par.pop("N")
    rows, met = [], True
    for dn, ed in (("x", np.array([1.0, 0, 0])), ("z", np.array([0, 0, 1.0]))):
        ev = np.sort(np.linalg.eigvalsh(chain_matrix(par, ed, N)))
        fo = formula_spectrum(par, ed, N)
        rel = float(np.max(np.abs(ev - fo)) / np.max(np.abs(fo)))
        rows.append(dict(direction=dn, rel=rel))
        met = met and rel <= K8_BAR
    par0 = dict(par, A=0.0)
    ev0 = np.linalg.eigvalsh(chain_matrix(par0, np.array([1.0, 0, 0]), N))
    zero_tol = 1e-9 * float(np.max(np.abs(ev0)))
    nzero = int(np.sum(np.abs(ev0) <= zero_tol))
    met = met and nzero == 3
    sp_ = long_wave_speeds(par, np.array([1.0, 0, 0]))
    mus = par["mu_e"] * par["mu_m"] / (par["mu_e"] + par["mu_m"])
    Ks = par["K_e"] * par["K_m"] / (par["K_e"] + par["K_m"])
    known = np.array([math.sqrt(mus / par["rho"])] * 2 + [math.sqrt((Ks + 4 * mus / 3) / par["rho"])])
    srel = float(np.max(np.abs(np.sort(sp_) - known) / known))
    met = met and srel <= K8_BAR
    fo_c = formula_spectrum(par, np.array([1.0, 0, 0]), N, continuum=True)
    evx = np.sort(np.linalg.eigvalsh(chain_matrix(par, np.array([1.0, 0, 0]), N)))
    f1 = float(np.max(np.abs(evx - fo_c)) / np.max(np.abs(fo_c)))
    evd = np.linalg.eigvalsh(chain_matrix(par0, np.array([1.0, 0, 0]), N, drop_lock=True))
    fod = formula_spectrum(par0, np.array([1.0, 0, 0]), N, drop_lock=True)
    agree_d = float(np.max(np.abs(np.sort(evd) - fod)) / np.max(np.abs(fod)))
    nzero_d = int(np.sum(np.abs(evd) <= 1e-9 * float(np.max(np.abs(evd)))))
    return dict(met=bool(met), known=dict(spectra=rows, zero_waves=nzero, speeds=list(sp_), speeds_known=list(known),
                                          speeds_rel=srel, plan_printed=C["printed"].get("k8_speeds_plan")),
                failing_input=dict(
                    continuum=dict(what="the continuum's k in place of the lattice's", rel=f1, fails=bool(f1 > K8_BAR),
                                   edge_ratio=math.pi / 2),
                    lock_dropped=dict(what="the lock's term dropped on both sides at A = 0", agree=agree_d,
                                      zero_waves=nzero_d, fails=bool(nzero_d != 3)),
                    fails=bool(f1 > K8_BAR and nzero_d != 3)))


CHECKS = ("K-1", "K-2", "K-3", "K-4", "K-5", "K-6", "K-7", "K-8")


def run_check(cid, C, kdir):
    return {"K-1": lambda: check_K1(C), "K-2": lambda: check_K2(C), "K-3": lambda: check_K3(C),
            "K-4": lambda: check_K4(C, kdir), "K-5": lambda: check_K5(C), "K-6": lambda: check_K6(C),
            "K-7": lambda: check_K7(C), "K-8": lambda: check_K8(C)}[cid]()


# ============================================================================ the words, from the result files
GUARDS = {  # part -> the checks that guard it (section 5, the last column; a sub-part carries its part's)
    "1": ["K-1"], "2": ["K-1", "K-2", "K-3", "K-4", "K-5"], "3": ["K-1", "K-2", "K-3", "K-4", "K-5", "K-7"],
    "3a": ["K-1", "K-2", "K-3", "K-4", "K-5", "K-7"], "4": ["K-1", "K-3", "K-4"], "5": ["K-1", "K-4", "K-5", "K-6"],
    "5a": ["K-1", "K-4", "K-5", "K-6"], "6": ["K-1", "K-8"], "7": ["K-1", "K-3"],
}
ROUTES = {  # the steps each claim rests on (section 4, "Rests On")
    "1": ["1.N1", "1.N3", "1.N4"], "2.neighbor": ["2.neighbor_alike"],
    "3": ["3.T_locked", "3.least_locked", "3.raw_term_2d", "3.raw_term_3d"], "3a": ["3a.I_eff"],
    "4": ["4.relaxed_quartic", "4.gap_and_size"], "5": ["5.kappa_c_limit"],
    "5a": ["5a.neighbor_gradient_only", "5a.full_at_rest_per_body", "5a.full_following_free"],
    "6a": ["6a.effective_along_eL", "6a.effective_across_eL"], "7": ["4.gap_and_size", "7.cauchy_3d"],
}


def _load(items, name):
    p = Path(items) / name
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if r.get("status") == "done" else None


def checks_met(items):
    met = {}
    for cid in CHECKS:
        r = _load(items, f"check_{cid}.json")
        met[cid] = bool(r and r.get("met") and r.get("failing_input", {}).get("fails"))
    return met


def _guard(part, met):
    failed = [c for c in GUARDS[part] if not met.get(c)]
    return dict(word="no word", checks_not_met=failed) if failed else None


def words_from_files(items):
    """the words of section 4 from the result files; no expected word enters this function"""
    items = Path(items)
    met = checks_met(items)
    P = {n: _load(items, f"part_{n}.json") for n in PARTS}
    W = {}

    def steps_of(*names):
        allst = []
        for n in names:
            if P.get(n):
                allst += P[n]["result"]["steps"]["steps"] if "steps" in P[n]["result"] else []
        return dict(steps=allst)

    def put(key, part, fn):
        g = _guard(part, met)
        if g:
            W[key] = g
            return
        src = P.get(part.rstrip("a")) if part not in P else P.get(part)
        if src is None:
            W[key] = dict(word="no word", why=f"part {part} has no result file with status done")
            return
        W[key] = fn()

    # part 1
    for nm in ("1.N1", "1.N3", "1.N4"):
        put(f"1|{nm[2:]}", "1", lambda nm=nm: step_word(steps_of("1"), [nm]))
    # parts 2, 3, 3a: the members
    for part in ("2", "3"):
        pr = P.get(part)
        recs = pr["result"]["members"] if pr else []
        for rec in recs:
            sub = "3a" if rec["key"].startswith("3a") else part
            for b in ("B1", "B2", "B3", "B4", "law"):
                key = f"{rec['key']}|{b}"

                def fn(rec=rec, b=b):
                    if b in ("B1", "law") and not rec.get("least_shown", True):
                        return dict(word="NOT SHOWN", why="fewer than 3 converged starts, or the clock not "
                                    "converged, at a charge")
                    return read_conditions({b: rec[b]})[b]
                put(key, sub, fn)
    put("2|neighbor step", "2", lambda: step_word(steps_of("2"), ROUTES["2.neighbor"]))
    put("3|steps", "3", lambda: step_word(steps_of("3"), ROUTES["3"]))
    put("3a|step", "3a", lambda: step_word(steps_of("3"), ROUTES["3a"]))
    # part 4
    put("4|relaxed quartic", "4", lambda: step_word(steps_of("4"), ROUTES["4"]))
    if P.get("4"):
        for law, s in P["4"]["result"]["signs"].items():
            put(f"4|sign|{law}", "4", lambda s=s: (sign_word(s["sign"], s["value"])
                                                   if step_word(steps_of("4"), ROUTES["4"])["word"] == "CONFIRMED" else
                                                   dict(word="NOT SHOWN", why="the relaxed quartic is not confirmed")))
    # part 5
    if P.get("5"):
        r5 = P["5"]["result"]
        for rec in r5["members"]:
            put(f"{rec['key']}|B5", "5", lambda rec=rec: read_B5(rec["B5"]))
        put("5|kappa_c limit", "5", lambda: step_word(steps_of("5"), ROUTES["5"]))
        for law, ths in r5["thresholds"].items():
            th0 = ths[0] if ths else {}

            def within(key, bar, th0=th0):
                return within_word(th0.get(key), r5["kappa_c"], bar, th0.get("J"))
            put(f"5|kappa_c against the threshold, stretch held|{law}", "5",
                lambda within=within: within("kappa_held", KC_HELD_BAR))
            put(f"5|kappa_c against the threshold, stretch relaxed|{law}", "5",
                lambda within=within: within("kappa_relaxed", KC_RELAXED_BAR))
        put("5a|cost", "5a", lambda: step_word(steps_of("5"), ROUTES["5a"]))
    # part 6
    if P.get("6"):
        r6 = P["6"]["result"]
        put("6a|closed form", "6", lambda: step_word(steps_of("6"), ROUTES["6a"]))
        for key, w in r6["words_6b"].items():
            put(f"6b|{key}", "6", lambda w=w: (w if step_word(steps_of("6"), ROUTES["6a"])["word"] == "CONFIRMED" else
                                               dict(word="NOT SHOWN", why="6a's closed form is not confirmed")))
        if r6.get("amend", {}).get("H5"):
            put("6|second harmonic rule", "6", lambda: step_word(steps_of("6"), ["6.second_harmonic_rule"]))
        for i, row in enumerate(r6["points"]):
            for dn, wd in row["w"].items():
                put(f"6c|{i}|{dn}", "6", lambda wd=wd: dict(
                    word=wd["word"], **{k: wd.get(k) for k in ("k_star", "k_star_a", "wave", "direction", "overlap")}))
    # part 7
    if P.get("7"):
        r7 = P["7"]["result"]
        for t in r7["tallies"]:
            def fn(t=t):
                lw = (W.get(f"{t['law_from']}|law") or {}).get("word")
                rel = step_word(steps_of("4", "7"), ROUTES["7"])
                tally = dict(t, law_word=lw)
                if rel["word"] != "CONFIRMED":
                    tally["law_word"] = "NOT SHOWN"
                return read_count(tally)
            put(t["key"], "7", fn)
    return dict(words=W, checks_met=met)


def sign_word(sign, value=None):
    """part 4: the relaxed quartic's sign"""
    return dict(word={-1: "NEGATIVE", 1: "POSITIVE", 0: "ZERO"}[int(sign)], value=value)


def within_word(threshold, kappa_c, bar, J=None):
    """part 5: kappa_c against a computed threshold, WITHIN or OUTSIDE the bar (relative to the threshold)"""
    if threshold is None:
        return dict(word="NOT SHOWN", why="no threshold computed")
    rel = abs(kappa_c - threshold) / abs(threshold)
    return dict(word="WITHIN" if rel <= bar else "OUTSIDE", rel=rel, kappa_c=kappa_c, threshold=threshold, bar=bar, J=J)


def word_of(w):
    if isinstance(w, dict):
        if "outcomes" in w:
            return " + ".join(w["outcomes"])
        return w.get("word")
    return w


def expected_words(C, kappa_c=None):
    """the expected words of section 4 (and section 10, amendment 1, where its switches are on), as data (printed
    beside, never read by words_from_files)"""
    E = {"1|N1": "CONFIRMED", "1|N3": "CONFIRMED", "1|N4": "CONFIRMED", "2|neighbor step": "CONFIRMED",
         "3|steps": "CONFIRMED", "3a|step": "CONFIRMED", "4|relaxed quartic": "CONFIRMED", "5|kappa_c limit": "CONFIRMED",
         "5a|cost": "CONFIRMED", "6a|closed form": "CONFIRMED"}
    if AMEND["H5"]:
        E["6|second harmonic rule"] = "CONFIRMED"
    for law in C["laws"]:
        for kind in ("free", "neighbor"):
            E.update({f"2|{kind}|{law}|B1": "LACKS", f"2|{kind}|{law}|B2": "LACKS", f"2|{kind}|{law}|B3": "MET",
                      f"2|{kind}|{law}|B4": "MET", f"2|{kind}|{law}|law": "ZERO AT EVERY CHARGE"})
        for kap in C["kappas"]:
            k_ = f"3|locked kappa/k={kap:g}|{law}"
            E.update({f"{k_}|B1": "MET", f"{k_}|B2": "MET", f"{k_}|B3": "MET", f"{k_}|B4": "MET",
                      f"{k_}|law": "THE LAW", f"7|locked kappa/k={kap:g}|{law}": "REBUILDS WITH MORE FREEDOM"})
        k_ = f"3a|irrotational|{law}"
        E.update({f"{k_}|B1": "MET", f"{k_}|B2": "LACKS", f"{k_}|B3": "MET", f"{k_}|B4": "MET", f"{k_}|law": "THE LAW",
                  f"7|irrotational|{law}": "REBUILDS WITH MORE FREEDOM", f"4|sign|{law}": "NEGATIVE"})
        E[f"6b|{law}|along|A=0"] = "FLAT"
        if AMEND["H2"]:
            E[f"6b|{law}|along|A>0"] = "HOLDS TOGETHER"      # the sign of the body's own quartic, negative
        else:
            E[f"6b|{law}|across|A=0"] = "HOLDS TOGETHER"
            E[f"6b|{law}|across|A>0"] = "HOLDS TOGETHER"
    kc = kappa_c if kappa_c is not None else kappa_c_formula(C)
    for law in C["laws"]:
        E[f"5|kappa_c against the threshold, stretch held|{law}"] = "WITHIN"
        E[f"5|kappa_c against the threshold, stretch relaxed|{law}"] = "WITHIN"
        E[f"5|no lock|{law}|B5"] = "LACKS"
        for kap in C["kappas"]:
            E[f"5|twist lock kappa/k={kap:g}|{law}|B5"] = "LACKS"
            E[f"5|full lock kappa/k={kap:g}|{law}|B5"] = "MET" if kap * C["k"] > kc else "LACKS"
    return E


def beside(words, C, numbers=None):
    """the words with the expected words beside, and every word that differs from its expected one"""
    E = expected_words(C)
    rows, diff = [], []
    for key, w in sorted(words["words"].items()):
        got = word_of(w)
        exp = E.get(key)
        rows.append(dict(key=key, word=got, expected=exp))
        if exp is not None and got != exp:
            diff.append(dict(key=key, word=got, expected=exp, numbers=w))
    missing = [k for k in E if k not in words["words"]]
    return dict(rows=rows, differ=diff, expected_not_given=missing)


# ============================================================================ the driver
def log(msg, kdir=None):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
    print(line, flush=True)


def manifest(folder):
    return {n: sha256_file(Path(folder) / n) for n in (SCRIPT_NAME, READERS_713)}


def freeze(kdir=KDIR, src_script=None):
    kdir = Path(kdir)
    dst = kdir / "scripts_frozen"
    if dst.exists():
        n = 1
        while (kdir / f"scripts_frozen_prev{n}").exists():
            n += 1
        shutil.move(str(dst), str(kdir / f"scripts_frozen_prev{n}"))
    dst.mkdir(parents=True)
    shutil.copy2(src_script or Path(__file__).resolve(), dst / SCRIPT_NAME)
    rsrc = (HERE / READERS_713) if FROZEN else (RDIR / "scripts" / READERS_713)
    if sha256_file(rsrc) != READERS_713_PIN:
        raise CodeFault("the readers of M5.71.3 do not match their pin")
    shutil.copy2(rsrc, dst / READERS_713)
    man = manifest(dst)
    (dst / "MANIFEST.txt").write_text("".join(f"{man[n]}  {n}\n" for n in sorted(man)))
    return man


def verify_frozen(kdir=KDIR, src_script=None):
    dst = Path(kdir) / "scripts_frozen"
    try:
        rec = {ln.split("  ")[1]: ln.split("  ")[0] for ln in (dst / "MANIFEST.txt").read_text().splitlines()
               if ln.strip()}
    except (OSError, IndexError) as exc:
        return False, f"no frozen set: {exc}"
    now = manifest(dst)
    if now != rec:
        return False, "a frozen copy changed"
    if now[READERS_713] != READERS_713_PIN:
        return False, "the frozen readers of M5.71.3 are not the pin"
    tracked = sha256_file(src_script or (RDIR / "scripts" / SCRIPT_NAME))
    if tracked != now[SCRIPT_NAME]:
        return False, "the tracked script changed after the freeze"
    return True, now


def next_read(kdir):
    n = 1
    while (Path(kdir) / f"read_{n}").exists():
        n += 1
    (Path(kdir) / f"read_{n}").mkdir()
    return n


def keep_read(kdir, n):
    kdir = Path(kdir)
    dst = kdir / f"read_{n}"
    if (kdir / "items").exists():
        if (dst / "items").exists():
            shutil.rmtree(dst / "items")
        shutil.copytree(kdir / "items", dst / "items")
    for f in ("CODE_FAULT", "ALL_DONE", "words.json", "summary_run.json", "CHECKS_NOT_MET"):
        if (kdir / f).exists():
            shutil.copy2(kdir / f, dst / f)


def run_sequence(kdir, C, verify, logf=log, parts=None, checks=None):
    """the checks first (each with its failing input), then the parts in order; each ends with its JSON; an exception
    or a value not finite writes CODE_FAULT and stops; words.json, summary_run.json, ALL_DONE at the end"""
    kdir = Path(kdir)
    for f in ("CODE_FAULT", "ALL_DONE", "REFUSED", "CHECKS_NOT_MET", "words.json", "summary_run.json"):
        if (kdir / f).exists():
            (kdir / f).unlink()
    ok, man = verify()
    if not ok:
        (kdir / "REFUSED").write_text(f"{man}\n")
        logf(f"REFUSED: {man}")
        return "refused"
    tf = kdir / "check_tries.json"
    tries = json.loads(tf.read_text()) if tf.exists() else {}
    tcf = kdir / "try_changes.json"
    changes = json.loads(tcf.read_text()) if tcf.exists() else {}
    n_next = 1
    while (kdir / f"read_{n_next}").exists():
        n_next += 1
    entry = changes.get(str(n_next))
    prev_not_met = [c for c, t in tries.items() if t["history"] and not t["history"][-1]["met"]]
    if prev_not_met:
        named = (entry or {}).get("checks", [])
        if not entry or not entry.get("defect") or not set(prev_not_met) <= set(named):
            why = f"checks not met at the last read ({prev_not_met}): a further try needs a logged defect of the script"
            (kdir / "REFUSED").write_text(why + "\n")
            logf(f"REFUSED: {why}")
            return "refused"
        spent = [c for c in named if tries.get(c, {}).get("tries_not_met", 0) >= MAX_TRIES]
        if spent:
            (kdir / "REFUSED").write_text(f"three tries used: {spent}\n")
            logf(f"REFUSED: three tries used {spent}")
            return "refused"
        if any(man[SCRIPT_NAME] == tries[c]["history"][-1]["script"] for c in prev_not_met):
            (kdir / "REFUSED").write_text("a further try with the script unchanged\n")
            logf("REFUSED: the script is unchanged since the try not met")
            return "refused"
    pdata = plan_hash(C)
    n = next_read(kdir)
    items = kdir / "items"
    if items.exists():
        shutil.rmtree(items)
    items.mkdir(parents=True)
    logf(f"read {n}; script {man[SCRIPT_NAME][:16]}; constants {C['name']} {pdata[:16]}")
    try:
        for cid in CHECKS:
            logf(f"check {cid}: start")
            r = checks[cid]() if checks is not None else run_check(cid, C, kdir)
            bad = list(_nonfinite(r))
            if bad:
                raise CodeFault(f"check {cid}: values not finite at {bad[:5]}")
            met = bool(r.get("met") and r.get("failing_input", {}).get("fails"))
            t = tries.setdefault(cid, dict(tries_not_met=0, history=[]))
            if not met:
                t["tries_not_met"] += 1
            t["history"].append(dict(read=n, met=met, script=man[SCRIPT_NAME], constants=pdata))
            write_json(items / f"check_{cid}.json", dict(r, id=cid, status="done", read=n,
                                                         tries_not_met=t["tries_not_met"]))
            write_json(tf, tries)
            logf(f"check {cid}: met {r.get('met')}, failing input fails {r.get('failing_input', {}).get('fails')}")
        unmet = [c for c in CHECKS if not tries[c]["history"][-1]["met"]]
        if unmet:
            (kdir / "CHECKS_NOT_MET").write_text("".join(f"{c}: tries used {tries[c]['tries_not_met']} of "
                                                         f"{MAX_TRIES}; no word for what it guards\n" for c in unmet))
        state = {}
        for name in (parts or PARTS):
            logf(f"part {name}: start")
            ok, why = verify()
            if not ok:
                raise CodeFault(f"the frozen set failed before part {name}: {why}")
            res = run_part(name, C, state, logf) if not isinstance(parts, dict) else parts[name](C, state)
            bad = list(_nonfinite(res))
            if bad:
                raise CodeFault(f"part {name}: values not finite at {bad[:5]}")
            state[name] = res
            write_json(items / f"part_{name}.json", dict(part=name, status="done", result=res, read=n))
            logf(f"part {name}: done")
        words = words_from_files(items)
        bs = beside(words, C)
        write_json(kdir / "words.json", dict(words=words, beside=bs, read=n, status="done"))
        write_json(kdir / "summary_run.json", dict(task="M5.71.4", read=n, scripts=man, constants=C["name"],
                                                   constants_hash=pdata, checks_met=words["checks_met"],
                                                   n_words=len(words["words"]), n_differ=len(bs["differ"]),
                                                   differ=[dict(key=d["key"], word=d["word"], expected=d["expected"])
                                                           for d in bs["differ"]], check_tries=tries))
    except Exception:  # noqa: BLE001  (every exception is a code fault: written and the run stops)
        tb = traceback.format_exc()
        (kdir / "CODE_FAULT").write_text(tb)
        logf("CODE_FAULT")
        keep_read(kdir, n)
        return "fault"
    (kdir / "ALL_DONE").write_text(f"read {n}\n")
    keep_read(kdir, n)
    logf("ALL_DONE")
    return "done"


def status(kdir=KDIR):
    k = Path(kdir)
    marks = [m for m in ("ALL_DONE", "CODE_FAULT", "REFUSED", "CHECKS_NOT_MET") if (k / m).exists()]
    done = sorted(p.name for p in (k / "items").glob("*.json")) if (k / "items").exists() else []
    return dict(markers=marks, items=done, pid=(k / "driver_pid.txt").read_text().strip()
                if (k / "driver_pid.txt").exists() else None)


def launch(kdir=KDIR, args=("--run",)):
    """the frozen copy started detached (setsid, no terminal input), its output in driver_log.txt, its pid in
    driver_pid.txt"""
    kdir = Path(kdir)
    env = dict(os.environ, PYTHONPYCACHEPREFIX=str(kdir / "cache" / "pycache"), TMPDIR=str(kdir / "cache" / "tmp"),
               MPLCONFIGDIR=str(kdir / "cache" / "mpl"))
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[v] = "1"
    lf = open(kdir / "driver_log.txt", "a")
    p = subprocess.Popen([sys.executable, "-I", str(kdir / "scripts_frozen" / SCRIPT_NAME)] + list(args),
                         stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                         preexec_fn=os.setsid, cwd=str(kdir))
    (kdir / "driver_pid.txt").write_text(f"{p.pid}\n")
    return p


# ============================================================================ selftest (constants of its own)
def selftest(fast=False):
    C = OWN
    res = []
    setting = "amended" if all(AMEND.values()) else ("first_wording" if not any(AMEND.values()) else "mixed")
    base = KDIR / "selftest" / setting
    print(f"== the setting: {AMEND}")
    base.mkdir(parents=True, exist_ok=True)
    print("== the step checker")
    x = sp.Symbol("x", real=True)
    good = dict(name="t.good", kind="identity", sym=lambda: (sp.sin(x) ** 2 + sp.cos(x) ** 2, sp.Integer(1)),
                num=lambda r: (lambda u: (math.sin(u) ** 2 + math.cos(u) ** 2, 1.0))(r.normal()))
    bad = dict(name="t.bad", kind="identity", sym=lambda: (sp.sin(x), sp.cos(x)), num=lambda r: (1.0, 2.0))
    boom = dict(name="t.boom", kind="identity", sym=lambda: 1 / 0, num=None)
    link = dict(name="t.link", kind="link", rests_on=["t.good"])
    link2 = dict(name="t.link2", kind="link", rests_on=["t.none"])
    r1 = check_steps([good, link])
    r2 = check_steps([good], alter=True)
    r3 = check_steps([bad, boom, link2])
    res.append(_ok("an identity and a link check", r1["all_checked"]))
    res.append(_ok("the altered claim fails", not r2["all_checked"]))
    res.append(_ok("a false identity, an exception and a missing link fail", r3["not_closed"] == ["t.bad", "t.boom",
                                                                                                  "t.link2"]))
    for nm, stl in (("part 1", steps_part1()), ("part 2", steps_part2()), ("part 3", steps_part3()),
                    ("part 5a", steps_part5a()), ("part 7", steps_part7())):
        a, b = check_steps(stl), check_steps(stl, alter=True)
        res.append(_ok(f"{nm}: every step checked; every altered claim fails", a["all_checked"] and
                       all(not s["ok"] for s in b["steps"]), str(a["not_closed"]) + " " +
                       str([s['name'] for s in b['steps'] if s['ok']])))
    if not fast:
        for nm, stl in (("part 4", steps_part4()), ("part 5", steps_part5(C)), ("part 6", steps_part6())):
            a, b = check_steps(stl), check_steps(stl, alter=True)
            res.append(_ok(f"{nm}: every step checked; every altered claim fails", a["all_checked"] and
                           all(not s["ok"] for s in b["steps"]),
                           str([(s['name'], s.get('num_worst_rel'), s.get('sym_ok')) for s in a['steps']])))

    print("== the readers: every word reachable (the word, the record that gives it)")
    reach = []

    def got(word, produced, record):
        reach.append((word, produced, record))
    got("CONFIRMED", step_word(r1, ["t.good"])["word"], "a true identity")
    got("NOT SHOWN", step_word(r3, ["t.bad"])["word"], "an identity that fails")
    for i, (kind, rec) in enumerate(synthetic_records()):
        w = read_conditions(dict(law=rec))["law"]["word"] if kind == "law" else READERS[kind](rec)["word"]
        got(w, w, f"{kind}: synthetic record {i} (K-4)")
    got("THE LAW", read_conditions(dict(law=synthetic_records()[0][1]))["law"]["word"], "law: split 0.7 J^1/2")
    got("NOT SHOWN", law_rule([1e-5, 1e-4], [0.1, 0.2], [1, 1])["word"], "law: no charge in the lowest decade")
    got("LACKS", read_B4(dict(noether=False))["word"], "B4: no Noether charge")
    got("NOT SHOWN", read_B3(dict(split_at_J0=None))["word"], "B3: no least value at J = 0")
    got("NOT SHOWN", read_B5(dict(tilt_curvatures=[1e-30, 0.2], tilt_scales=[1.0, 1.0], global_on_branch=True))
        ["word"], "B5: a tilt curvature inside its resolution")
    got("LACKS", read_B5(dict(tilt_curvatures=[0.1, 0.2], tilt_scales=[1.0, 1.0], global_on_branch=False))["word"],
        "B5: the global least off the branch")
    got("NOT SHOWN", read_B5(dict(tilt_curvatures=[-0.1, 0.2], global_on_branch=None) | dict(tilt_scales=None,
        tilt_curvatures=None))["word"], "B5: nothing read")
    for nm, tally in (
            ("REBUILDS WITH MORE FREEDOM", dict(inputs=dict(a=dict(state="REPRODUCES")),
                                                groups=[dict(inputs=["a"], member_numbers=["m"])], law_word="THE LAW")),
            ("FIXES AN INPUT + PREDICTS A DIFFERENCE", dict(inputs=dict(a=dict(state="REPRODUCES"),
                                                                        b=dict(state="REPRODUCES")),
                                                            groups=[dict(inputs=["a", "b"], member_numbers=["m"])],
                                                            law_word="THE LAW", differences=["x"])),
            ("FIXES AN INPUT", dict(inputs=dict(a=dict(state="REPRODUCES"), b=dict(state="REPRODUCES")),
                                    groups=[dict(inputs=["a", "b"], member_numbers=["m"])], law_word="NOT THE LAW")),
            ("DOES NOT GIVE THE LAW", dict(inputs=dict(a=dict(state="REPRODUCES"), c=dict(state="DIFFERS"),
                                                       d=dict(state="no counterpart")),
                                           groups=[dict(inputs=["a"], member_numbers=["m"])],
                                           law_word="ZERO AT EVERY CHARGE")),
            ("NOT DECIDED", dict(inputs=dict(a=dict(state="REPRODUCES")), groups=[dict(inputs=["a"],
                                 member_numbers=["m"])], law_word="no word"))):
        out = read_count(tally)
        got(nm, " + ".join(out["outcomes"]), "count: " + "; ".join(f"{k}={v['word']}" for k, v in
                                                                 out["per_input"].items()))
    got("HOLDS TOGETHER", read_6b([dict(sector=1, weight=1, D_sign=1, D_value_sign_weight=1)], -1)["word"],
        "6b: D > 0, the rate falls")
    got("SPREADS", read_6b([dict(sector=1, weight=1, D_sign=1, D_value_sign_weight=1)], 1)["word"],
        "6b: D > 0, the rate rises")
    got("FLAT", read_6b([dict(sector=2, weight=1, D_sign=0, D_value_sign_weight=0)], -1)["word"], "6b: D = 0")
    got("NOT SHOWN", read_6b([dict(sector=2, weight=1, D_sign=0, D_value_sign_weight=0),
                              dict(sector=1, weight=1, D_sign=1, D_value_sign_weight=1)], -1)["word"],
        "6b: branches of both kinds fed")
    got("NO CHANNEL", channel_word([])["word"], "6c: no wave found")
    got("CHANNEL AT k_*", channel_word([dict(k_star=1.0, k_star_a=1.0, wave="w", direction="d", overlap=0.1)])["word"],
        "6c: a wave found")
    for sg, nm in ((-1, "NEGATIVE"), (1, "POSITIVE"), (0, "ZERO")):
        got(nm, sign_word(sg)["word"], f"4: the sign {sg}")
    got("WITHIN", within_word(1.0, 1.005, 0.01)["word"], "5: 0.5 % off")
    got("OUTSIDE", within_word(1.0, 1.05, 0.01)["word"], "5: 5 % off")
    got("NOT SHOWN", within_word(None, 1.0, 0.01)["word"], "5: no threshold")
    got("no word", _guard("3", {c: c != "K-7" for c in CHECKS})["word"], "a guard not met")
    for word, produced, record in reach:
        print(f"    {word:40s} {'ok ' if word == produced else 'NO '} {record}")
    res.append(_ok("every word reached by its record", all(w == p_ for w, p_, _ in reach)))
    plan_words = {"CONFIRMED", "NOT SHOWN", "MET", "LACKS", "NOT READ", "MET BY A STATED PIN", "THE LAW", "NOT THE LAW",
                  "ZERO AT EVERY CHARGE", "FIXED AT EVERY CHARGE", "REBUILDS WITH MORE FREEDOM", "FIXES AN INPUT",
                  "DOES NOT GIVE THE LAW", "NOT DECIDED", "HOLDS TOGETHER", "SPREADS", "FLAT", "NO CHANNEL",
                  "CHANNEL AT k_*", "NEGATIVE", "POSITIVE", "ZERO", "WITHIN", "OUTSIDE", "no word"}
    missing_words = plan_words - {w for w, _, _ in reach} - {"FIXES AN INPUT + PREDICTS A DIFFERENCE"}
    res.append(_ok("no word of the lists without a record", not missing_words, str(missing_words)))

    print("== the springs and the derivatives (finite differences in the selftest only)")
    for law in C["laws"]:
        a = W2(0.07, -0.04, law, C["k"])
        h = 1e-6
        fd_g = np.array([(W2(0.07 + h, -0.04, law, C["k"])["W"] - W2(0.07 - h, -0.04, law, C["k"])["W"]) / (2 * h),
                         (W2(0.07, -0.04 + h, law, C["k"])["W"] - W2(0.07, -0.04 - h, law, C["k"])["W"]) / (2 * h)])
        fd_H = np.array([(W2(0.07 + h, -0.04, law, C["k"])["g"] - W2(0.07 - h, -0.04, law, C["k"])["g"]) / (2 * h),
                         (W2(0.07, -0.04 + h, law, C["k"])["g"] - W2(0.07, -0.04 - h, law, C["k"])["g"]) / (2 * h)])
        res.append(_ok(f"W2 {law}: gradient and Hessian", np.allclose(a["g"], fd_g, rtol=1e-7, atol=1e-10) and
                       np.allclose(a["H"], fd_H, rtol=1e-6, atol=1e-9)))
        conv = abs(W2(0.4, -0.3, law, C["k"])["W"] - W2(0.4, -0.3, law, C["k"], nth=512)["W"])
        res.append(_ok(f"W2 {law}: 256 directions converged at delta = 0.7", conv <= 1e-15, f"{conv:.1e}"))
        _, Hd = to_ds(W2(0.0, 0.0, law, C["k"])["g"], W2(0.0, 0.0, law, C["k"])["H"])
        res.append(_ok(f"W2 {law}: the gap k/16 (curvature k/8)", abs(Hd[0, 0] - C["k"] / 8) <= 1e-14 * C["k"]))
        U = np.diag([1.0, 1.0, C["ell"]]) + 0.03 * np.array([[1, .5, .2], [.5, -1, .3], [.2, .3, .4]])
        w = W3(U, law, C["k"], C["ell"])
        u0 = u_of(U)
        fdg = np.array([(W3(U_of(u0 + h * e), law, C["k"], C["ell"])["W"] - W3(U_of(u0 - h * e), law, C["k"],
                         C["ell"])["W"]) / (2 * h) for e in np.eye(6)])
        fdH = np.array([(W3(U_of(u0 + h * e), law, C["k"], C["ell"])["g"] - W3(U_of(u0 - h * e), law, C["k"],
                         C["ell"])["g"]) / (2 * h) for e in np.eye(6)])
        res.append(_ok(f"W3 {law}: gradient and Hessian", np.allclose(w["g"], fdg, rtol=1e-6, atol=1e-10) and
                       np.allclose(w["H"], fdH, rtol=1e-5, atol=1e-8)))
        wn = W3(U, law, C["k"], C["ell"], nodes=sphere_nodes(80, 160))["W"]
        res.append(_ok(f"W3 {law}: the sphere's nodes converged", abs(wn - w["W"]) <= 1e-13 * max(abs(w["W"]), 1e-12),
                       f"{abs(wn - w['W']):.1e}"))
    for lock in ("none", "twist", "full"):
        body = Body3D(lock, "hooke", C, 0.7)
        B0 = rodrigues(np.array([0.2, -0.1, 0.4]))
        U = np.diag([1.04, 0.97, C["ell"]]) + 0.02 * np.array([[0, .5, .2], [.5, 0, .3], [.2, .3, .1]])
        J = 0.03
        ev = body.energy((B0, U), J)
        h = 1e-4
        fdg, fdH = [], []
        for e in np.eye(9):
            sp_, sm_ = body.retract((B0, U), h * e), body.retract((B0, U), -h * e)
            fdg.append((body.energy(sp_, J)["E"] - body.energy(sm_, J)["E"]) / (2 * h))
        for i in range(9):
            row = []
            for j in range(9):
                ei, ej = np.eye(9)[i] * h, np.eye(9)[j] * h
                fpp = body.energy(body.retract((B0, U), ei + ej), J)["E"]
                fpm = body.energy(body.retract((B0, U), ei - ej), J)["E"]
                fmp = body.energy(body.retract((B0, U), -ei + ej), J)["E"]
                fmm = body.energy(body.retract((B0, U), -ei - ej), J)["E"]
                row.append((fpp - fpm - fmp + fmm) / (4 * h * h))
            fdH.append(row)
        fdH = np.array(fdH)
        # the chart B exp([omega]) is not a group coordinate at second order across omega and its own symmetric part:
        # the Hessian at omega = 0 is compared on its symmetric part
        okg = np.allclose(ev["g"], fdg, rtol=1e-6, atol=1e-8)
        okH = np.allclose(ev["H"], 0.5 * (fdH + fdH.T), rtol=1e-5, atol=1e-7)
        res.append(_ok(f"Body3D {lock}: gradient and Hessian in the chart", okg and okH,
                       f"g {np.max(np.abs(ev['g'] - fdg)):.1e} H {np.max(np.abs(ev['H'] - fdH)):.1e}"))
        for z in ev["Z"]:
            zz = np.asarray(z)
            res.append(_ok(f"Body3D {lock}: the zero mode leaves the energy", abs(float(ev['g'] @ zz)) <=
                           1e-9 * ev["gscale"]))
    for kind in ("free", "neighbor", "locked", "irrotational"):
        mem = Member2D(kind, "hooke", C, 0.7)
        x0 = np.array([0.06, -0.05, 0.2, 0.01][:mem.nvar])
        ev = mem.energy(x0, 0.01)
        h = 1e-6
        fdg = np.array([(mem.energy(x0 + h * e, 0.01)["E"] - mem.energy(x0 - h * e, 0.01)["E"]) / (2 * h)
                        for e in np.eye(mem.nvar)])
        fdH = np.array([(mem.energy(x0 + h * e, 0.01)["g"] - mem.energy(x0 - h * e, 0.01)["g"]) / (2 * h)
                        for e in np.eye(mem.nvar)])
        res.append(_ok(f"Member2D {kind}: gradient and Hessian", np.allclose(ev["g"], fdg, rtol=1e-6, atol=1e-10) and
                       np.allclose(ev["H"], fdH, rtol=1e-5, atol=1e-8)))
    e1 = E1Tensor(C["e1"])
    x0 = u5_of(np.diag([-0.5, -0.4, 0.9]) + 0.05 * np.array([[0, 1, .3], [1, 0, .2], [.3, .2, 0]]))
    ev = e1.energy(x0, 0.02)
    fdg = np.array([(e1.energy(x0 + 1e-6 * e, 0.02)["E"] - e1.energy(x0 - 1e-6 * e, 0.02)["E"]) / 2e-6
                    for e in np.eye(5)])
    fdH = np.array([(e1.energy(x0 + 1e-6 * e, 0.02)["g"] - e1.energy(x0 - 1e-6 * e, 0.02)["g"]) / 2e-6
                    for e in np.eye(5)])
    res.append(_ok("E1Tensor: gradient and Hessian", np.allclose(ev["g"], fdg, rtol=1e-6, atol=1e-9) and
                   np.allclose(ev["H"], fdH, rtol=1e-5, atol=1e-7)))

    print("== the waves")
    par = dict(C["k8"])
    par.pop("N")
    for kh in (np.array([1.0, 0, 0]), np.array([0, 0.6, 0.8])):
        K = stiffness(0.7 * kh, par)
        Gm = rot_generator12(kh)
        res.append(_ok("the stiffness commutes with the turn about k", np.allclose(K @ Gm, Gm @ K, atol=1e-12)))
    Me, _ = effective_matrix(par, np.array([1.0, 0, 0]))
    Dn = sorted(np.linalg.eigvalsh(Me) / omega0(par))
    Dc = D_closed(par)
    res.append(_ok("D: the closed forms against the operator (k along x)",
                   np.allclose(Dn, sorted([Dc[0], Dc[1], Dc[1], Dc[2], Dc[2]]), rtol=1e-10)))
    hq = 1e-4
    Mh = mass_half_inv(par)
    w_lo = np.linalg.eigvalsh(Mh @ stiffness(hq * np.array([1.0, 0, 0]), par) @ Mh)
    w02 = omega0(par) ** 2
    near = sorted([x for x in w_lo if abs(x - w02) < 0.01 * w02])
    res.append(_ok("D: the operator against the spectrum at small q",
                   np.allclose([(x - w02) / hq ** 2 / omega0(par) for x in near], Dn, rtol=1e-5)))
    sp_ = long_wave_speeds(par, np.array([1.0, 0, 0]))
    kq = 1e-4
    w_s = np.sort(np.linalg.eigvalsh(Mh @ stiffness(kq * np.array([1.0, 0, 0]), par) @ Mh))[:3]
    res.append(_ok("the long-wave speeds against the spectrum at small q", np.allclose(np.sqrt(w_s) / kq, sp_,
                                                                                         rtol=1e-6)))

    print("== the checks on constants of their own (each met; each failing input fails)")
    kd = base / "checks"
    kd.mkdir(parents=True, exist_ok=True)
    chk = {}
    for cid in CHECKS:
        if fast and cid in ("K-2", "K-7"):
            continue
        r = run_check(cid, C, kd)
        chk[cid] = r
        res.append(_ok(f"{cid} met at constants of its own", r["met"], json.dumps(jsonable(r.get("known")))[:300]))
        res.append(_ok(f"{cid} failing input fails", r["failing_input"]["fails"],
                       json.dumps(jsonable(r["failing_input"]))[:300]))

    print("== the words from files: guards, NOT DECIDED")
    wd = base / "words"
    if wd.exists():
        shutil.rmtree(wd)
    (wd / "items").mkdir(parents=True)
    for cid in CHECKS:
        write_json(wd / "items" / f"check_{cid}.json", dict(id=cid, status="done", met=cid != "K-7",
                                                            failing_input=dict(fails=True)))
    mem = dict(key="3|locked kappa/k=0.7|hooke", least_shown=True,
               B1=dict(rows=[dict(J=1e-5, split=0.1, scale=1.0, rigid_residual=0.0)]),
               B2=dict(family=[dict(split=d, KE=0.6 * d * d, I=d * d, Omega=1.0) for d in B2_FAMILY]),
               B3=dict(split_at_J0=0.0, scale=1.0, curvature=0.2, curvature_scale=1.0),
               B4=dict(noether=True, least_energy_fixed_charge_rate_free=True),
               law=dict(Js=list(LAW_JS_PLAN), splits=list(0.3 * np.array(LAW_JS_PLAN) ** 0.5), rates=[0.2] * 17))
    mem2 = dict(mem, key="2|free|hooke")
    write_json(wd / "items" / "part_2.json", dict(status="done", result=dict(steps=dict(steps=[]), members=[mem2])))
    write_json(wd / "items" / "part_3.json", dict(status="done", result=dict(steps=dict(steps=[]), members=[mem])))
    rel = count_relations("locked")
    relf = count_relations("free")
    write_json(wd / "items" / "part_7.json", dict(status="done", result=dict(
        steps=dict(steps=[dict(name="4.gap_and_size", ok=True), dict(name="7.cauchy_3d", ok=True)]), relations=rel,
        tallies=[count_tally("7|locked kappa/k=0.7|hooke", "3|locked kappa/k=0.7|hooke", rel),
                 count_tally("7|free|hooke", "2|free|hooke", relf)])))
    ww = words_from_files(wd / "items")["words"]
    res.append(_ok("a guard not met (K-7): the words of part 3 read no word",
                   ww["3|locked kappa/k=0.7|hooke|B1"]["word"] == "no word"))
    res.append(_ok("a part 2 word with its guards met", ww["2|free|hooke|B1"]["word"] == "MET"))
    res.append(_ok("a count resting on a withheld word: NOT DECIDED",
                   ww["7|locked kappa/k=0.7|hooke"]["outcomes"] == ["NOT DECIDED"]))
    res.append(_ok("the count rule on a member that gives the law: REBUILDS WITH MORE FREEDOM",
                   ww["7|free|hooke"]["outcomes"] == ["REBUILDS WITH MORE FREEDOM"]))
    res.append(_ok("the relations: nothing removed for every law, a relation for each law alone",
                   rel["rank_general"] == 3 and all(v["rank"] == 2 for v in rel["per_law"].values())))
    res.append(_ok("part 7: each member its own kinetic state (free DIFFERS, locked and irrotational REPRODUCES)",
                   relf["kinetic"]["state"] == "DIFFERS" and rel["kinetic"]["state"] == "REPRODUCES" and
                   count_relations("irrotational")["kinetic"]["beyond"] is not None))
    rb = round_body_quartic()
    res.append(_ok("the round body held in the medium: Hooke negative at every r, the second law turns at r = 16/5",
                   not rb["laws"]["hooke"]["sign_turns_at_r"] and
                   abs(rb["laws"]["r2"]["sign_turns_at_r"][0] - 3.2) < 1e-12, str({k_: v["q4_of_r"] for k_, v in
                                                                                   rb["laws"].items()})))
    print("== the waves of 6c on the lattice in every direction (constants of the selftest's own)")
    pz = dict(mu_e=1.3, K_e=0.8, rho=1.1, mu_c=0.8, mu_m=0.4, K_m=0.55, A=0.3, m=0.15, a=1.2)
    sv = split_vectors(np.array([0.0, 0.0, 1.0]))
    circ = [(sv[0] + 1j * sv[1]) / math.sqrt(2)]
    keep = dict(AMEND)
    try:
        AMEND.update(H3=True, H4=True)
        chA = channel_finds(pz, omega0(pz), circ)["words"]
        AMEND.update(H3=False, H4=False)
        chW = channel_finds(pz, omega0(pz), circ)["words"]
    finally:
        AMEND.update(keep)
    res.append(_ok("H3: a diagonal channel the axes do not have", chA["all"]["word"] == "CHANNEL AT k_*" and
                   chA["along"]["word"] == "NO CHANNEL" and chA["across"]["word"] == "NO CHANNEL" and
                   chW["across"]["word"] == "NO CHANNEL", f"{chA['all'].get('direction')} {chA['all'].get('k_star_a')}"))
    finds = [chA["all"]] + chA["all"]["others"]
    res.append(_ok("H4: every counted wave overlaps the split at or above the bar",
                   all(f["overlap"] >= OVERLAP_BAR for f in finds if f.get("overlap") is not None)))

    print("== the driver on stand-ins: a code fault, a non-finite value, refusals")
    sd = base / "driver"
    if sd.exists():
        shutil.rmtree(sd)
    sd.mkdir(parents=True)
    fake_ok = lambda: (True, {SCRIPT_NAME: "s1", READERS_713: READERS_713_PIN})  # noqa: E731
    stand = {c: (lambda: dict(met=True, failing_input=dict(fails=True))) for c in CHECKS}

    def boom_part(C_, st):
        raise RuntimeError("a fault of its own")
    r = run_sequence(sd, C, fake_ok, logf=lambda m: None, parts={"1": lambda C_, st: dict(x=1.0)}, checks=stand)
    res.append(_ok("stand-ins: ALL_DONE, files written", r == "done" and (sd / "ALL_DONE").exists() and
                   (sd / "items" / "part_1.json").exists() and (sd / "read_1" / "items").exists()))
    r = run_sequence(sd, C, fake_ok, logf=lambda m: None, parts={"1": boom_part}, checks=stand)
    res.append(_ok("an exception: CODE_FAULT, the read kept", r == "fault" and (sd / "CODE_FAULT").exists() and
                   "a fault of its own" in (sd / "CODE_FAULT").read_text() and (sd / "read_2").exists()))
    r = run_sequence(sd, C, fake_ok, logf=lambda m: None, parts={"1": lambda C_, st: dict(x=float("nan"))},
                     checks=stand)
    res.append(_ok("a value not finite: CODE_FAULT", r == "fault" and "not finite" in (sd / "CODE_FAULT").read_text()))
    stand2 = dict(stand, **{"K-3": lambda: dict(met=False, failing_input=dict(fails=True))})
    r = run_sequence(sd, C, fake_ok, logf=lambda m: None, parts={"1": lambda C_, st: dict(x=1.0)}, checks=stand2)
    res.append(_ok("a check not met: recorded, the parts run", r == "done" and (sd / "CHECKS_NOT_MET").exists()))
    r = run_sequence(sd, C, fake_ok, logf=lambda m: None, parts={"1": lambda C_, st: dict(x=1.0)}, checks=stand)
    res.append(_ok("a further try without a logged defect: REFUSED", r == "refused"))
    write_json(sd / "try_changes.json", {"5": dict(defect="a stand-in defect", checks=["K-3"])})
    r = run_sequence(sd, C, fake_ok, logf=lambda m: None, parts={"1": lambda C_, st: dict(x=1.0)}, checks=stand)
    res.append(_ok("a further try with the script unchanged: REFUSED", r == "refused"))
    fake2 = lambda: (True, {SCRIPT_NAME: "s2", READERS_713: READERS_713_PIN})  # noqa: E731
    r = run_sequence(sd, C, fake2, logf=lambda m: None, parts={"1": lambda C_, st: dict(x=1.0)}, checks=stand)
    res.append(_ok("a further try after a logged defect, the script changed: runs", r == "done"))
    r = run_sequence(sd, C, lambda: (False, "a frozen copy changed"), logf=lambda m: None)
    res.append(_ok("a frozen set that fails its check: REFUSED", r == "refused"))
    st = status(sd)
    res.append(_ok("status reads the markers", "REFUSED" in st["markers"]))

    print("== the detached launch (a stand-in child: --status on a folder of its own)")
    ld = base / "launch"
    if ld.exists():
        shutil.rmtree(ld)
    (ld / "scripts_frozen").mkdir(parents=True)
    shutil.copy2(Path(__file__).resolve(), ld / "scripts_frozen" / SCRIPT_NAME)
    p = launch(ld, args=("--status",))
    p.wait(timeout=300)
    res.append(_ok("launch: the pid and the log written, the child ended", (ld / "driver_pid.txt").exists() and
                   "markers" in (ld / "driver_log.txt").read_text() and p.returncode == 0))

    if not fast:
        print("== the driver end to end on constants of its own (the real checks and parts)")
        ed = base / "e2e"
        if ed.exists():
            shutil.rmtree(ed)
        ed.mkdir(parents=True)
        man = freeze(ed)
        verify = lambda: verify_frozen(ed, src_script=Path(__file__).resolve())  # noqa: E731
        r = run_sequence(ed, C, verify, logf=log)
        res.append(_ok("end to end: ALL_DONE", r == "done", (ed / "CODE_FAULT").read_text()[-2000:]
                       if (ed / "CODE_FAULT").exists() else ""))
        if r == "done":
            wj = json.loads((ed / "words.json").read_text())
            print("    words that differ from the expected ones (constants of its own):")
            for d in wj["beside"]["differ"]:
                print(f"      {d['key']}: {d['word']} (expected {d['expected']})")
            print(f"    {len(wj['words']['words'])} words; {len(wj['beside']['differ'])} differ; expected not given: "
                  f"{wj['beside']['expected_not_given'][:10]}")
    n_ok = sum(res)
    print(f"selftest: {n_ok} of {len(res)} passed")
    return n_ok == len(res)


def main():
    ap = argparse.ArgumentParser()
    for m in ("selftest", "selftest-fast", "freeze", "run", "status", "launch", "first-wording"):
        ap.add_argument(f"--{m}", action="store_true")
    a = ap.parse_args()
    if a.first_wording:
        if a.run or a.launch or a.freeze:
            print("--first-wording is for the selftest only")
            sys.exit(2)
        for h in AMEND:
            AMEND[h] = False
    if a.selftest or a.selftest_fast:
        ok = selftest(fast=a.selftest_fast)
        sys.exit(0 if ok else 1)
    if a.freeze:
        man = freeze(KDIR)
        print(json.dumps(man, indent=1))
        return
    if a.status:
        print(json.dumps(status(KDIR if not FROZEN else HERE.parent), indent=1))
        return
    if a.launch:
        p = launch(KDIR)
        print(f"launched pid {p.pid}")
        return
    if a.run:
        if not FROZEN:
            print("the run starts only from the frozen copy (<run folder>/scripts_frozen/m5_71_4_stretch.py --run)")
            sys.exit(2)
        r = run_sequence(KDIR, PLAN, lambda: verify_frozen(KDIR))
        print(r)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
