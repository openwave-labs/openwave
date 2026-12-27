# M13.8 Method Note: Zero-Fit `P282`/`P283` Charge-Split Barrier, Gauged Baryons, Deuteron ($`B = 2`$) & Light Nuclei ($`B = 3, 4`$)

> Task: [`../tasks/m13_8_task_details.md`](../tasks/m13_8_task_details.md) (pre-registered in `#851`, merged 2026-12-26). Active candidate pin: `vantasnerdan/emergence` `v0.2.1` (`5f409928a37a2bb99b100a798d293ae198895e66`, zero fitted baryon or nuclear parameters). Archive commit: `vantasnerdan/emergence@d9bbb313a1f52afcc8ac776e2281966a88287443` (branch `collab/openwave-m13-8-p282`, preserving original `m13_8_pass1_raw.json.gz` and `m13_8_final_raw.json.gz` byte-identically alongside the recovered original radial producer record `m13_8_p283_radial.json.gz`). Standalone hardened replay: [`../scripts/m13_8_replay.py`](../scripts/m13_8_replay.py) (`82/82` exposing fixtures; CLI exits `1` by design because Row 1 is Priority 1). Summary figure: [`../figures/m13_8_summary.png`](../figures/m13_8_summary.png) (`368 KB < 1 MB`). Target `MODELS.md` rows: **Row 1 (Charge quantization)**, **Row 13 (Baryons: bound state $`(p, n)`$)**, **Row 14 (Baryons: mass ordering + charge profile)**, **Row 16 (Deuteron: binding + quadrupole)**, and **Row 17 (Nuclear structure: levels, halos)** — `MODELS.md` untouched (maintainer-owned).

## 1. Executive Summary: Registered Pass 1 Verdicts vs. Supplemental Rerun Evidence

All four row groups were executed on a single local RTX 3070 (8 GB) after `#851` merged. Per PR `#851` maintainer comment `8121616198` §§ 1–2, **the registered `M13.8` verdicts are strictly the Pass 1 scores (`1 / 3 / 1 / 2` for Row 1 / Rows 13–14 / Row 16 / Row 17)**:

- **Rows 13 & 14:** **Registered Priority 3 (`PASSES ON P282 BENCHMARK`)** on Pass 1 (unchanged; zero re-runs).
- **Row 16:** **Registered Priority 1 (`INCONCLUSIVE — NUMERICS`)** on Pass 1.
- **Row 17:** **Registered Priority 2 (`AUDIT CONFLICT — UNRESOLVED`)** on Pass 1.
- **Row 1:** **Registered Priority 1 (`INCONCLUSIVE — NUMERICS`)** on Pass 1 (and remains Priority 1 on the refined `100³`/`128³` grids).

The subsequent `e5007432e2d1786f3e3666eee9b5cdc4062be661` reruns archived in `m13_8_final_raw.json.gz` are **supplemental evidence only** — they are explicitly **NOT** § 5 Pass 2 and do **NOT** constitute green registered Priority 3 verdicts for Rows 16 or 17. Both archives (`m13_8_pass1_raw.json.gz` and `m13_8_final_raw.json.gz`) are preserved intact and independently replayed by [`m13_8_replay.py`](../scripts/m13_8_replay.py):

| Row Group (`MODELS.md` Rows) | Registered Pass 1 Verdict (`m13_8_pass1_raw.json.gz`) | Supplemental Rerun Archive (`m13_8_final_raw.json.gz`; NOT § 5 Pass 2) | Summary of Registered Pass 1 Triggers & Physical Evidence |
| --- | --- | --- | --- |
| **Rows 13 & 14** (Gauged baryons, proton/neutron profiles) | **Priority 3: `PASSES ON P282 BENCHMARK`** (**Registered PASS**) | Unchanged from Pass 1 (zero re-runs) | Clean registered Pass 1 pass: zero-fit $`\mu_p/\mu_n = -1.4431`$ (`1.15%` vs PDG `-1.4599`), $`g_A = 0.8209`$, $`\langle r_n^2\rangle = -0.2476\ \mathrm{fm}^2`$ (positive core $`+0.1473`$, negative shell $`-0.1473`$, flip $`0.536\ \mathrm{fm}`$), $`r_p = 0.6961\ \mathrm{fm}`$, $`E_{\mathrm{EM}}^p - E_{\mathrm{EM}}^n = +1.153\ \mathrm{MeV}`$, $`\Delta - N = 392.3\ \mathrm{MeV}`$, 3D `R1`/`R2` cross-check (worst `R2` neutron $`\langle r_n^2\rangle`$ `4.644%`, shrinking from `5.250%`), external-field probes $`\le 7.85\times 10^{-8}`$, all 3 mutations & `G6` radial/3D pass |
| **Row 17** (Light nuclei $`B = 3, 4`$) | **Priority 2: `AUDIT CONFLICT — UNRESOLVED`** (**Registered**) | Supplemental `G6` rerun clears `pre_tang` (supplemental `P3` score; **NOT** registered P3) | Pass 1 primary was `num_ok = true, phys_ok = true`; sole registered Pass 1 miss was `G6 D4_A3` `pre_tang_max_step = 2.354e-4` (limit $`\lt 10^{-5}`$) from missing midpoint unit-norm in IIM. Supplemental `G6` fix drops `pre_tang` $`836\times`$ to `2.817e-7` at identical inclusive `[4, 8]` `r_late = 0.42235262`. Monotonic $`E_4/4 \lt E_3/3 \lt E_2/2 \lt E_1`$, breakup $`\Delta_3 = +175.0\ \mathrm{MeV}`$, $`\Delta_4 = +215.1\ \mathrm{MeV}`$, 3D `D4_A3` persists, `D4_C0` collapses |
| **Row 16** (Deuteron $`B = 2`$) | **Priority 1: `INCONCLUSIVE — NUMERICS`** (**Registered**) | Supplemental rerun clears `sep11` stop, `SetA` box, and `G6` IIM norm (supplemental `P3` score; **NOT** registered P3) | Pass 1 had `phys_ok = true` with 3 solver/control failures: `R2 B2_seed_sep11` stopped at `grad = 2.643e-4`, `SetA` on `L = 4.0` collapsed to $`\sim 10^{-12}`$ vacuum energies (primary & `G6`), and `G6 D2_A3` hit the IIM midpoint bug (`pre_tang = 1.762e-4`, limit $`\lt 10^{-5}`$). Supplemental rerun clears all three (`grad = 4.605e-5`, $`\Delta E = -6.715\times 10^{-8}`$; `SetA` unbound $`\Delta_{\mathrm{cl}} = -1.5647`$ vs `G6` `-1.5280`, `2.347%`; `G6 pre_tang = 2.511e-7`): $`\Delta_{\mathrm{cl}} = +116.52\ \mathrm{MeV}`$, Schur $`\Delta_{\mathrm{rot}} = +236.53\ \mathrm{MeV}`$, $`Q_d = +0.04551\ \mathrm{fm}^2`$, 3D `D2_A0`/`D2_A3`/`dt2` persist, `D2_C0`/`D2_C1` pass |
| **Row 1** (Charge quantization / split barrier) | **Priority 1: `INCONCLUSIVE — NUMERICS`** (**Registered**) | **Priority 1: `INCONCLUSIVE — NUMERICS`** (`phys_ok = true, audit_ok = true` on `100³`/`128³`) | Registered Pass 1 hit `fd_grad_err`, `R1 80³` unwinding, `CFL = 0.20` pre-projection defects, and `G6` IIM `pre_tang`. Refined supplemental suite (`R1 = 100³`, `R2 = 128³`) clears every physical & `G6` clause (`R2` barrier `+98.27%`/`+104.39%` vs own `128³` `B1_ref`, snap-back, `B2_split_ctrl`, dynamical late $`f_{\mathrm{core}} \ge 0.99585`$) while remaining Priority 1 on two static-`R1` diagnostics: `fd_grad_rel_err = 3.001e-8` (vs `1e-8`) and `R1 split_z d=1.2` hysteresis `2.83101%` (vs `2%`; `R2 128³` is `0.08257%`) |

![M13.8 zero-fit P282/P283 four-panel summary](../figures/m13_8_summary.png)

## 2. Maintainer Review Transparency Tables (`#851` § 3 Items 1–4) & Honest Provenance Disclosures

### 2.1 Item 1 — Exact Per-Run Commit Provenance & Component Assembly

Every 40-hex commit SHA below is verified directly against `git rev-parse` on `vantasnerdan/emergence` and matches the `#851` pre-execution thread:

| Commit (`vantasnerdan/emergence`, branch `collab/openwave-m13-8-p282`) | Scope of Change | Actual Component Runs & Cache Provenance |
| --- | --- | --- |
| `f2913704f44babef07cb35a208d270bf7d5662ea` | Pre-execution pin filed ahead of any registered run: `m13_8_p283_radial.py`, `m13_8_solver.py`, `m13_8_g6_auditor.py`, `m13_8_replay.py` | **Rows 13 & 14** primary 1D radial BVP (`r_max = 7, 9`), `mut_no_omega`, and uneliminated external-field probes (`m13_8_p283_radial.json`, archived intact as `results/m13_8/m13_8_p283_radial.json.gz`). Note: `G6` radial profiles were NOT produced by `m13_8_p283_radial.py` — they were generated by `m13_8_g6_auditor.py:1519-1525` (`solve_p283_chebyshev_bvp`) |
| `c986f27ab96b3476ff556f3531e6390f3605b71a` | Zero-physics memory fix: offload cached static 3D arrays to CPU/disk (`ckpt_m13_8`) and free CuPy memory pool between rungs (prevents 8 GB RTX 3070 OOM) | **Registered Pass 1** full 3D primary suite (`m13_8_solver.py`, incl. Rows 13–14 3D `R1`/`R2`, Row 16 static+dyn, Row 17 static+dyn, Row 1 static+dyn) and **Pass 1** `G6` 3D + Chebyshev radial audit (`m13_8_g6_auditor.py`) — assembled into `m13_8_pass1_raw.json.gz` |
| `e5007432e2d1786f3e3666eee9b5cdc4062be661` | **Supplemental rerun** fixes (disclosed on `#851`; per maintainer comment `8121616198`, supplemental evidence only, NOT § 5 Pass 2): (a) `G6` IIM midpoint unit-norm (`lam / max(phi2, 1e-30)`), (b) `max_lbfgs_steps = 1500` on cache miss (re-solved `R2 B2_seed_sep11` after clearing its cached checkpoint), (c) `SetA` unbound control on native `v0.1.0`/`M13.2` `L = 6.0, m_pi = 1.0` box, (d) Row 1 `R1 = 100³`, `R2 = 128³` (`solver:1955,2042`) & `CFL = 0.10` + perturbed FD check | Re-executed strictly: `G6` `D4_A3`/`D4_C0` (Row 17), `R2 B2_seed_sep11` + `SetA` + `G6` `D2_A3`/`D2_C0`/`D2_C1`/`SetA` (Row 16), and Row 1 primary + `G6` (`100³`/`128³`). **Cache reuse disclosure:** Rows 13–14 (primary + `G6`), Row 17 primary (static + dynamical) and `G6` static `B3`/`B4`, Row 16 primary `R1`/`R3` static, `R2 B1`/`B2_seed_torus`, `G6` static `B1`/`B2_seed_torus`, and **all** Row 16 primary dynamics (`D2_A0`, `D2_A3`, `D2_C0`, `D2_C1`, `D2_A3_dt2`) are byte-identical to Pass 1 (not re-solved). Assembled into `m13_8_final_raw.json.gz` |
| `7a066cc0d7e87bf7e1f5a3e8d87440d5484c2cd9` | Initial archive commit: gzips Pass 1 + supplemental raw JSONs intact and adds receipt/summaries | Original `m13_8_pass1_raw.json.gz` and `m13_8_final_raw.json.gz` (preserved byte-identically) |
| `23f89ce7eafdee03942d057ec5a6dc9409d95ff7` | Audit remediation commit: archives recovered original `m13_8_p283_radial.json.gz`, corrects Pass 1 40-hex SHAs in receipt, hardens `m13_8_replay.py`, regenerates receipt & summaries (zero edits to solver code or to `m13_8_pass1_raw.json.gz` / `m13_8_final_raw.json.gz`) | Archived original `m13_8_p283_radial.json.gz` intact |
| `d9bbb313a1f52afcc8ac776e2281966a88287443` | Final replay hardening (`82/82` fixtures): requires & replays all 5 numerical probe responses in `m13_8_p283_radial.json.gz` against independently integrated targets (true relative error), gates all recorded dynamical fields in-window, validates synchronized `D2_A3_dt2` cadence/bounds through first in-window event, and binds/emits `archive_framing` verbatim | Current archive pin referenced by [`m13_8_receipt.json`](../data/m13_8_receipt.json) |

### 2.2 Item 2 — Archived Pass 1 Raw Record & Exact Registered P1/P2 Triggers

The complete Pass 1 dataset is preserved untouched at `results/m13_8/m13_8_pass1_raw.json.gz` (decompressed `4,789,728` bytes, SHA-256 `f2cee155f03b00e9fbffd91c66fba3694007c7d8fc74f7973fb41442dbfa5d38`), with its full replay output in [`m13_8_pass1_summary.json`](../data/m13_8_pass1_summary.json):

- **Rows 13 & 14 (Registered Pass 1):** `num_ok = true`, `audit_ok = true`, `phys_ok = true` -> **Priority 3 (`PASSES ON P282 BENCHMARK`)** (`0` triggers; unchanged).
- **Row 17 (Registered Pass 1):** `num_ok = true`, `phys_ok = true`, `audit_ok = false` -> **Priority 2 (`AUDIT CONFLICT — UNRESOLVED`)**, single trigger `g6_D4_A3_native_fail` (`pre_tang_max_step = 2.354e-4 >= 1e-5` from unnormalized midpoint `Phi_mid` in `G6` IIM).
- **Row 16 (Registered Pass 1):** `phys_ok = true`, `num_ok = false`, `audit_ok = false` -> **Priority 1 (`INCONCLUSIVE — NUMERICS`)**, triggers: `R2_B2_sep11:stationarity(2.64e-04)`, `setA_ctrl_invalid_vacuum_energy(2.806e-12,2.016e-12)`, `g6_setA_invalid_vacuum_energy(-2.085e-12,-9.744e-13)`, and `g6_D2_A3_native_fail` (`pre_tang_max_step = 1.762e-4 >= 1e-5`).
- **Row 1 (Registered Pass 1):** `num_ok = false`, `audit_ok = false`, `phys_ok = false` -> **Priority 1 (`INCONCLUSIVE — NUMERICS`)**, triggers: `fd_grad_err(1.027e-3)` (evaluated at near-zero stationary gradient), `R1 80³` split-path unwinding on `d >= 0.80` (`bad_deg`, `occupancy`, `hysteresis`, `snap_wrong_deg`), `R1_dyn`/`R3_dyn` `CFL = 0.20` pre-projection defects (`1.80e-5`–`5.26e-5 >= 1e-5`), and `G6` `S1_sub_z` / `S1_sup_z` IIM midpoint `pre_tang` (`7.915e-4` / `1.854e-3 >= 1e-5`).

### 2.3 Item 3 — Side-by-Side Before/After Tables (`seed_sep11` and `G6` on Rows 16 & 17)

Every cell below is computed directly by Python reduction from `m13_8_pass1_raw.json.gz` and `m13_8_final_raw.json.gz`. Note the frozen pre-projection tangency limit in `#851` § 3 is $`\lt 10^{-5}`$ (not $`10^{-4}`$):

| Observable / Run | Pass 1 (Before Fix) | Supplemental Rerun (After Fix) | Exact Difference / Change |
| --- | --- | --- | --- |
| `R2 B2_seed_sep11` total energy $`E_2`$ ($`f_\pi`$) | `27.84153662` | `27.84153655` | $`\Delta E = -6.715\times 10^{-8}`$ (final `torus` `27.84153469` vs `sep11` `27.84153655` seed spread is `1.868e-6`) |
| `R2 B2_seed_sep11` $`r_{\mathrm{rms}}`$ ($`f_\pi^{-1}`$) | `0.31910984` | `0.31911064` | $`+8.00\times 10^{-7}`$ |
| `R2 B2_seed_sep11` `grad_norm_rel` (limit $`\lt 10^{-4}`$) | `2.643e-4` (MISS) | `4.605e-5` (PASS) | `5.74×` reduction via fresh `max_lbfgs_steps = 1500` solve on cache clear |
| `G6 D2_A3` `pre_tang_max_step` (limit $`\lt 10^{-5}`$) | `1.762e-4` (MISS) | `2.511e-7` (PASS) | `702×` reduction (IIM midpoint norm fix) |
| `G6 D2_A3` late `[6, 12]` $`r_{\mathrm{rms},B^+}`$ / ledger | `0.32116957` / `9.179e-7` | `0.32116957` / `9.181e-7` | Radius identical to 8 digits; ledger `+1.8e-10` |
| `G6 D2_C0` § 2.6 collapse / first `deg=[0,0,0]` / `D2_C1` $`t_{\mathrm{con}}`$ | `0.30` / `0.40` / `0.30` | `0.30` / `0.40` / `0.30` | Unchanged |
| `G6 D4_A3` `pre_tang_max_step` (limit $`\lt 10^{-5}`$) | `2.354e-4` (MISS) | `2.817e-7` (PASS) | `836×` reduction (IIM midpoint norm fix) |
| `G6 D4_A3` inclusive `[4, 8]` $`r_{\mathrm{rms},B^+}`$ / ledger | `0.42235262` / `6.182e-7` | `0.42235262` / `6.184e-7` | Radius identical to 8 digits; ledger `+2.6e-10` |
| `G6 D4_C0` § 2.6 collapse / first `deg=[0,0,0]` | `0.45` / `1.25` | `0.45` / `1.30` | § 2.6 collapse unchanged (`0.45`); first `deg=[0,0,0]` shifted **`1.25 -> 1.30`** |

### 2.4 Item 4 — Full Static `SetA` Unbound Control Records (Pass 1 vs. Supplemental Rerun)

| Field | Pass 1 (`c986f27a`) | Supplemental Rerun (`e5007432`) |
| --- | --- | --- |
| Grid & Box $`L`$ | $`80^3`$, $`L = 4.0`$ (too small for `SetA` core radius $`\sim 0.8`$) | $`80^3`$, $`L = 6.0`$ (native `v0.1.0` / `M13.2` Set A box) |
| Parameters | $`\kappa_4 = 0, m_V = \sqrt{3}, g_\omega = 15.0, m_\pi = 1.5105`$ (`P282` $`m_\pi`$ inherited) | $`\kappa_4 = 0, m_V = \sqrt{3}, g_\omega = 15.0, m_\pi = 1.0`$ (exact `v0.1.0` Set A) |
| Seeds ($`B = 1`$, $`B = 2`$) | `P282` narrow scales (`rsc = 0.28, 0.38`) | Native Set A scales: primary `rsc = 0.55, 0.85`; `G6` `rsc = 0.70, 0.90` |
| Primary result ($`E_1`$, $`E_2`$, $`\Delta_{\mathrm{cl}} = 2 E_1 - E_2`$) | `2.806e-12`, `2.016e-12`, $`+3.596\times 10^{-12}`$ (`MISS`) | `26.708811`, `54.982345`, $`\Delta_{\mathrm{cl}} = -1.564723 \lt 0`$ (**unbound**, `PASS`) |
| `G6` result ($`E_1`$, $`E_2`$, $`\Delta_{\mathrm{cl}}`$) | `-2.085e-12`, `-9.744e-13`, $`-3.195\times 10^{-12}`$ (`MISS`) | `26.752034`, `55.032066`, $`\Delta_{\mathrm{cl}} = -1.527998 \lt 0`$ (**unbound**, `PASS`, **`2.347%`** vs primary on $`\Delta_{\mathrm{cl}}`$) |

**Honest `SetA` scope disclosures:** (1) Both `setA_unbound_ctrl` records archive only scalar `(E1, E2)` energies (no archived `B_int`, `grad_norm_rel`, or `deg`), so vacuum collapse on Pass 1 is inferred from $`\sim 10^{-12}`$ energy magnitudes rather than proved from an archived degree certificate, and supplemental `SetA` stationarity/topology relies on source-auditing the producer convergence loop (`m13_8_solver.py:2174-2185`, `m13_8_g6_auditor.py:1533-1540`) rather than raw-replayed `SetA` field checks. (2) The separate descriptive § 2.4 matched `P282` $`\kappa_4 = 0`$ static ablation was not executed or archived.

### 2.5 Equation-to-Code Crosswalk, Producer Disclosures & Hardened Replay Deltas

Because `g6_audit.equation_to_code_fidelity` in the archived JSON is a literal boolean (`True` at `m13_8_g6_auditor.py:1460`) rather than an automated proof, the crosswalk below maps each frozen `#851` mathematical object directly to its source lines and states what is raw-replayed versus source-audited only:

| `#851` Equation / Operator | Primary Producer (`collab/openwave-m13-8-p282`) | Independent `G6` Auditor (`m13_8_g6_auditor.py`) | Verification Mode (Raw-Replayed vs. Source-Audited) |
| --- | --- | --- | --- |
| 1D `P283` BVP $`(F, u = r\omega_0, \psi)`$ & `mut_no_omega` | `m13_8_p283_radial.py:57-194` (`solve_bvp`, `N_q = 5000`) | `m13_8_g6_auditor.py:619-847` (Chebyshev collocation `M = 128`, `1519-1525`) | **Raw-replayed** directly from dense 5000-node radial profiles by `m13_8_replay.py` (`eval_radial_p283_profile`) |
| Uneliminated external-field probes ($`v_0^3 = \delta f`$, $`\mathbf{A}^3`$) | `m13_8_p283_radial.py:316-500` (`diagnostics` at `565-571`) | n/a (primary-only per `#851` § 2.6) | **Partially raw-replayed:** numerical probe responses & analytic targets archived in `m13_8_p283_radial.json.gz`; individual $`\pm\delta`$ perturbed action samples are not archived (source-audited) |
| 3D static functional $`E_h[\Phi]`$ & exact 4-slot adjoint $`\nabla E_{\omega,h}`$ | `m13_8_solver.py:104-319` (`D_4`, `Delta_4`, L-BFGS `346-489`) | `m13_8_g6_auditor.py:101-389` (`D_6`, `Delta_6`, SPG-BB) | Energies/stationarity/norm/degree **raw-replayed** from state summaries; full 3D fields $`\Phi(\mathbf{x})`$ not archived (operator fidelity source-audited) |
| 6-generator inertia $`L = L_\pi + L_\omega`$ & $`Q_{ij}`$ | `m13_8_solver.py:562-758` (`compute_inertia_6x6_and_3d_currents`) | `m13_8_g6_auditor.py:959-1064` (`compute_inertia6_and_baryon3d`) | Raw `6x6` `L_pi`/`L_omega` and `3x3` `Q_ij_fm2` matrices **raw-replayed** (`analyze_inertia_6x6`, `analyze_quadrupole`); 3D field integrals source-audited |
| Row 1 constrained split barrier, `d = 1.00` snap-back & `B2_split_ctrl` | `m13_8_solver.py:936-1158, 2039-2125` (`100³`/`128³` on `e5007432`) | `m13_8_g6_auditor.py:1407-1517` (`100³`, `D_6`) | Ladder energies, hysteresis, occupancy, cut values, degrees **raw-replayed**; pullback/AL internals source-audited |
| 3D dynamical PDE, Woodbury / Cholesky $`M_T^{-1}`$, all-direction $`\eta`$ | `m13_8_solver.py:1160-1346, 1572-1688` (`RK4`, `D_4`) | `m13_8_g6_auditor.py:391-583, 1245-1405` (`IIM`, `4x4` Cholesky, `D_6`) | Uniform snapshot series, `dt`/`n_sub`, and extrema **raw-replayed**; PDE RHS & per-step substepping source-audited |

**Disclosed producer & archive discrepancies (preserved honestly without hiding via replay edits):**
1. **`A3` initial shear/skew formula:** Both `m13_8_solver.py:1474-1482` and `m13_8_g6_auditor.py:1257-1265` apply a half-strength tangent linearized shear/skew (`dx_s = 0.025 v + 0.020 w + 0.030 u near`, etc.) rather than the exact coordinate-shifted map referenced at `M13.3:109`.
2. **Producer `f_core` reference radii vs. frozen § 2.6 radii:** Inside the producers, `f_core` balls used `2.5 * 0.22790543` (`solver:65`, `auditor:64`, not `2.5 * 0.228`) on Row 1 and `2.5 * 0.31943` (`solver:66`, `auditor:65`, not `2.5 * 0.319`) on Row 16. Because full 3D fields are not archived, `f_core` cannot be re-integrated from raw snapshots; `m13_8_replay.py` strictly enforces the frozen § 2.6 radii `0.228 / 0.319 / 0.400` on every replayed radius bound.
3. **Snapshot-cadence ledger & Gauss extrema:** In both `m13_8_solver.py:1621-1642` and `m13_8_g6_auditor.py:1372-1379`, `eta_max_step`, `pre_norm_max_step`, and `pre_tang_max_step` are true per-step extrema, whereas `ledger_max_step`, `gauss_core_max_step`, and `gauss_full_max_step` are evaluated at snapshot cadence.
4. **Row 1 coarse dynamical seed grid asymmetry:** On the `e5007432` Row 1 refinement, primary `R1_dyn` (`80³`) embedded the cached `80³ R1` static `B=1` checkpoint (`m13_8_solver.py:1984-1990`) whereas `G6` embedded the newly relaxed `100³ R1` static `B=1` state (`m13_8_g6_auditor.py:1462,1495-1503`), so their coarse dynamical initial seeds were not interpolated from identical static grids.
5. **Disclosed deltas in hardened [`m13_8_replay.py`](../scripts/m13_8_replay.py) vs. frozen `#851` replay:** Without changing any physics equation or gate threshold, the replay script was hardened to close audit blind spots: binds decompressed `--input` bytes strictly to the two legal scored archive entries (`pass1`/`final`), requires all three receipt files (including `m13_8_p283_radial.json.gz`) + exact 40-hex commit pins + receipt registered framing, and in receipt mode loads `m13_8_p283_radial.json.gz`, ties its profiles/probes to the scored data, and checks all five numerical probe responses directly against independently integrated targets using true relative error; verifies & emits exact bound `archive_framing` (`archive_role` + `registered_pass1_verdicts`) alongside all verdict fields (`phys_ok`, `num_ok`, `audit_ok`, reason lists, scalars) in `--summary-json` and `--write-summary`; catches malformed JSON cleanly without traceback; uses frozen § 2.6 radii (`0.228/0.319/0.400`) instead of fitted static radii; computes Row 1 `R2` split fractions against Row 1's own `B1_ref` and compares `G6` `d = 1.00` against primary `d = 1.00` (plus individual `G6` Row 1 checks); gates all recorded dynamical fields (including `r_rms_E`) in their required windows while detecting events before rejecting post-event `null` per `#851` readings 6–7 and rejecting negative extrema, invalid `dt`, and `D4` launch `eta0 > 0.25`; validates synchronized cadence/time bounds `[0, 2.0]` and complete finite event evidence through the first actual in-window event on `D2_A3_dt2`; scopes `G16_dyn`/`G17_dyn` P4 predicates to `R2_dyn` while comparing `G6` clause-by-clause against `R1_dyn` (incl. `E_abs/H0`); checks both `B2` seeds, `B3`/`B4` `seed_asym`, `G6` axial/anisotropy/SetA, and routes transverse degeneracy to P1; enforces distinct `r_max = 7, 9`, `G6` radial/PCAC/`Delta_N`/controls, `mut_no_omega` topology & zero vector fields, non-negative residuals, and reports both the original one-sided and corrected two-sided Noether boundary diagnostics (`82/82` exposing fixtures).

## 3. Physical Results by Row Group (Zero Fitted Baryon Parameters)

All table cells below are generated directly from raw archive reductions of `m13_8_pass1_raw.json.gz`, `m13_8_final_raw.json.gz`, and `m13_8_p283_radial.json.gz`.

### 3.1 Rows 13 & 14 — Gauged Baryons, Proton/Neutron Charge Profiles & Mutations (**Registered Pass 1 Priority 3**)

| Observable | 1D `rmax = 7` | 1D `rmax = 9` | `G6` 1D `rmax = 9` | 3D `R1` ($`80^3`$) | 3D `R2` ($`120^3`$) | `G6` 3D `R1` ($`80^3, D_6`$) | Reference / Role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $`\Lambda_{\mathrm{tot}}`$ ($`\Lambda_\pi + \Lambda_{\mathrm{tor}}`$) | `0.35329739` | `0.35329740` | `0.35329740` | `0.347043` | `0.351505` | `0.352218` | `R2` within `0.507%` of 1D (`R1` `1.770%`) |
| $`\Delta - N`$ ($`\mathrm{MeV}`$) | `392.3041` | `392.3040` | `392.3040` | `399.3742` | `394.3045` | `393.5065` | PDG `293 MeV` (classical; `R2` `0.510%`) |
| Proton RMS $`r_p`$ ($`\mathrm{fm}`$) | `0.696058` | `0.696058` | `0.696058` | `0.683806` | `0.687168` | `0.688155` | PDG `0.841 fm` (`R2` `1.277%`) |
| Neutron $`\langle r_n^2 \rangle_{\mathrm{full}}`$ ($`\mathrm{fm}^2`$) | `-0.247611` | `-0.247611` | `-0.247611` | `-0.234612` | `-0.236111` | `-0.237015` | Worst 3D `R2` error **`4.644%`** (shrinks from **`5.250%`** on `R1`; zero sign reversal) |
| $`E_{\mathrm{EM}}^p - E_{\mathrm{EM}}^n`$ ($`\mathrm{MeV}`$) | `+1.152608` | `+1.152608` | `+1.152608` | — | — | — | Positive EM self-energy (isosymmetric $`m_d - m_u`$ absent) |
| $`g_A`$ (full PCAC / $`r \le 1.80`$ ball) | `0.820925` / `0.477700` | `0.820925` / `0.477525` | `0.820925` / `0.477525` | `0.459323` (ball) | `0.464458` (ball) | `0.466149` (ball) | `R2` ball within `2.772%` of 1D (`R1` `3.847%`) |
| Minimally gauged $`\mu_p/\mu_n`$ | `-1.443088` | `-1.443088` | `-1.443088` | `-1.452696` | `-1.446504` | `-1.445432` | PDG `-1.4599` (`1.152%` miss; `R2` `0.237%` vs 1D) |

- **Exact radial quadrature residuals & Noether lower-end diagnostic:** Primary and `G6` 1D quadrature agree within $`\approx 1.2\times 10^{-8}`$ relative on all headline observables. Exact non-zero residuals at `r_max = 7`: `tor_src_eng_err = 1.7291e-7`, `wrong_rad_err = 1.3481e-11`, `g_A_rel_diff = 6.9766e-8` (frozen one-sided upper boundary; `2.1218e-8` with both ends), `id_801_err = 2.1815e-12` (at `r_max = 9`: `1.7291e-7`, `1.3766e-11`, `9.7991e-8` one-sided / `7.1151e-9` two-sided, `2.2765e-12`). On the `mut_no_omega` profile, the frozen one-sided upper-boundary Noether error (`replay` original formula, preserved for compatibility) is `1.2193e-6`, dropping to **`1.1922e-8`** when the lower `r = 0.001` boundary term is included (disclosed separately as `g_A_rel_diff_twosided`).
- **Recovered uneliminated external-field source variation table (from archived `m13_8_p283_radial.json.gz`, `diagnostics.external_field_variations_detail`):**

| External-Field Probe (Uneliminated Action, `r_max = 7.0`) | Numerical Probe Response | Analytic Radial Integral Target | Relative Error (limit $`\lt 10^{-6}`$) |
| --- | --- | --- | --- |
| Temporal isovector charge $`f(r) = 1`$ ($`Q_{I=1}`$) | `1.0000000349` | `1.0000000000` | `3.487e-8` |
| Temporal isovector radius $`f(r) = r^2`$ ($`\langle r^2 \rangle_{I=1}`$, $`\mathrm{fm}^2`$) | `0.7321072676` | `0.7321072639` | `5.172e-9` |
| Localized core probe | `0.3217469814` | `0.3217469561` | `7.854e-8` |
| Localized shell probe | `0.2940936547` | `0.2940936532` | `5.127e-9` |
| Spatial magnetic probe $`\mathbf{A}^3`$ ($`\Lambda_{\mu_V}^{\mathrm{min}}`$) | `0.4053107164` | `0.4053107249` | `2.079e-8` |

- **Three exposing mutations:** (1) `mut_no_omega` ($`g_\omega = 0`$ fresh BVP, $`B = 0.9999998`$, zero vector fields): $`g_A`$ drops `60.26%` (`0.820925 -> 0.326254`), $`\Lambda_{\mathrm{tor}} = 0`$, $`\mu_p/\mu_n = -9.5072`$; (2) `mut_no_mingauge`: $`\mu_p/\mu_n = -1.525459`$ (`4.491%` PDG miss vs `1.152%`, $`3.90\times`$ worse); (3) `mut_trunc_rho`: $`\langle r_n^2\rangle = -0.310891\ \mathrm{fm}^2`$ (`167.8%` PDG miss vs `113.3%`, `+48.1%` worse).
- **Row 13 vs. Row 14 separation:** Row 13 rests on the bound $`N_c = 3`$ topological chiral soliton ($`B = 1`$, $`r_p = 0.696\ \mathrm{fm}`$, $`\Delta - N = 392.3\ \mathrm{MeV}`$, $`g_A = 0.821`$, $`\mu_p/\mu_n = -1.443`$, not explicit three valence quarks); Row 14 rests on the zero-fit positive-core (`+0.1473`) / negative-pion-shell (`-0.1473`, flip `0.536 fm`) neutron charge profile ($`\langle r_n^2\rangle = -0.2476\ \mathrm{fm}^2`$) and $`E_{\mathrm{EM}}^p - E_{\mathrm{EM}}^n = +1.153\ \mathrm{MeV}`$ while explicitly disclosing that isosymmetric `P282` omits the strong $`m_d - m_u`$ quark mass splitting (and Row 15 classical mass $`1345.3\ \mathrm{MeV}`$ omits 1-loop Casimir).

### 3.2 Row 16 — Deuteron ($`B = 2`$) Binding, Quadrupole & 3D Dynamics (**Registered Pass 1 Priority 1; Supplemental Rerun Evidence Below**)

| Rung | $`E_1`$ ($`f_\pi`$) | $`E_2`$ (`torus` / `sep11`) | $`\Delta_{\mathrm{cl}}`$ ($`\mathrm{MeV}`$ / `%`) | Schur $`\Delta_{\mathrm{rot}}`$ ($`\mathrm{MeV}`$) | $`\Lambda_1`$ / $`\bar\Theta_\perp`$ | $`\Theta_\parallel / \bar\Theta_\perp`$ | $`Q_d`$ (`torus` / `sep11`, $`\mathrm{fm}^2`$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`R1`** ($`80^3, L=4`$) | `14.514785` | `27.790740` / `27.790741` | `+114.468` (`+4.268%`) | **`+236.289`** | `0.347043` / `1.186655` | `0.000507` | `+0.045132` / `+0.045133` |
| **`R2`** ($`120^3, L=4`$) | `14.551283` | `27.841535` / `27.841537` | `+116.519` (`+4.333%`) | **`+236.525`** | `0.351505` / `1.197723` | `0.000504` | `+0.045513` / `+0.045513` |
| **`R3`** ($`120^3, L=6`$) | `14.514236` | `27.790050` / `27.790051` | `+114.430` (`+4.266%`) | **`+235.889`** | `0.347725` / `1.187098` | `0.000035` | `+0.045141` / `+0.045141` |
| **`G6`** ($`80^3, D_6`$) | `14.557406` | `27.850604` (`torus`) | `+116.813` (`+4.342%`) | **`+236.544`** | `0.352218` / `1.199654` | `0.000518` | `+0.045577` |

- **Separated reference (`R3`):** `B2_sep_ref_E = 29.018262 > E_2 = 27.790050`.
- **Dynamical 3D persistence (`T = 12.0`; primary trajectories unchanged from Pass 1, `G6` from supplemental rerun):** `R1_dyn`/`R2_dyn` `D2_A0` and `R1_dyn`/`R2_dyn`/`R3_dyn` + `G6` `D2_A3` all maintain `deg = [2,2,2]` (`amb = 0`), minimum whole-series $`f_{\mathrm{core}} = 0.99929095`$ (`R2_dyn D2_A3`), $`\max\eta = 0.04437 \ll 0.999`$, ledger drift $`\le 9.181\times 10^{-7}`$ (`9.512e-8` on `R2_dyn D2_A3`), and strictly positive $`Q_d(t)`$ throughout (`R2_dyn D2_A3`: late `[6, 12]` mean `+0.046537 fm^2`, late min `+0.045109 fm^2`, whole-series min **`+0.044202 fm^2`**; `G6 D2_A3` late mean `+0.046625 fm^2`).
- **Unsponged `R2_dyn_D2_A3_dt2` over `[0, 2.0]`:** Recorded at `0.5` cadence (`m13_8_solver.py:2234-2246`) with CFL halved (`dt = 0.5/59` vs `0.5/117`, actual step ratio `117/59 = 1.983`); absolute $`H`$ drift drops `1.966e-6 -> 6.434e-8` and relative drift drops **`7.0272e-8 -> 2.2994e-9`** (both $`\lt 10^{-7}`$, ratio `30.56×`, effective order `4.93`), with matched-time $`r_{\mathrm{rms},B^+}`$ max abs diff `3.191e-9` (`1.000e-8` relative to `0.319`).
- **Exposing controls:** `D2_C0` (pure-$`\pi`$) triggers § 2.6 first collapse at $`t_{\mathrm{col}} = 0.30 / 0.35 / 0.30`$ on `R1_dyn`/`R2_dyn`/`G6` (distinct from first `deg = [0,0,0]` at `0.40 / 0.40 / 0.40`); `D2_C1` (zero-$`\omega`$) contracts past $`0.78\,r_2`$ at $`t_{\mathrm{con}} = 0.30 / 0.30 / 0.30`$ while preserving `deg = [2,2,2]`, intact charge, $`\eta \le 0.999`$, and post-quench ledger $`\lt 0.05`$ on $`[0, t_{\mathrm{con}}]`$.
- **Known classical magnitude misses disclosed:** Classical binding ($`+116.5\ \mathrm{MeV}`$ vs physical $`2.22\ \mathrm{MeV}`$) and $`Q_d`$ ($`+0.0455\ \mathrm{fm}^2`$ vs PDG $`+0.286\ \mathrm{fm}^2`$) are honest zero-fit classical magnitudes (quantum/1-loop corrections remain open).

### 3.3 Row 17 — Light Nuclei ($`B = 3, 4`$) Binding, Multi-Channel Breakup & 3D Persistence (**Registered Pass 1 Priority 2; Supplemental `G6` Rerun Evidence Below**)

| Rung | $`E_1`$ | $`E_2 / 2`$ | $`E_3 / 3`$ (`sym` / `asym`) | $`E_4 / 4`$ (`sym` / `asym`) | $`\Delta_3 = E_2 + E_1 - E_3`$ | $`\Delta_4 = \min(2 E_2, E_3 + E_1) - E_4`$ |
| --- | --- | --- | --- | --- | --- | --- |
| **`R1`** ($`80^3, L=4`$) | `14.514785` | `13.895370` | `13.477452` / `13.477453` | `13.164277` / `13.164276` | `+1.873170` (`+173.081 MeV`) | `+2.290033` (`+211.599 MeV`) |
| **`R2`** ($`120^3, L=4`$) | `14.551283` | `13.920767` | `13.499804` / `13.499804` | `13.180808` / `13.180808` | `+1.893405` (`+174.951 MeV`) | `+2.327465` (`+215.058 MeV`) |
| **`R3`** ($`120^3, L=6`$) | `14.514236` | `13.895025` | `13.477026` / `13.477026` | `13.164702` / `13.164702` | `+1.873207` (`+173.084 MeV`) | `+2.286506` (`+211.273 MeV`) |
| **`G6`** ($`80^3, D_6`$) | `14.557406` | `13.925302` | `13.503399` | **`13.184087`** | **`+1.897814`** (`+175.358 MeV`) | **`+2.331252`** (**`+215.408 MeV`**) |

- **3D $`B = 4`$ dynamical persistence (`T = 8.0`; primary unchanged from Pass 1, `G6` from supplemental rerun):** `R1_dyn`, `R2_dyn`, and `G6` `D4_A3` all maintain `deg = [4,4,4]` (`amb = 0`), $`\max\eta \le 0.10173 \ll 0.999`$, ledger drift $`\le 6.184\times 10^{-7}`$ (`6.224e-8` on `R2_dyn`), $`f_{\mathrm{core}} \ge 0.99979`$, and inclusive `[4, 8]` late mean radius **`R1 / R2 / G6 = 0.42064215 / 0.42199306 / 0.42235262`** (`0.32%` `R1 -> R2` shift, `0.41%` `G6` vs `R1`). Exposing `D4_C0` triggers § 2.6 first collapse at $`t_{\mathrm{col}} = 0.40 / 0.50 / 0.45`$ on `R1_dyn`/`R2_dyn`/`G6` (distinct from first `deg = [0,0,0]` at `1.65 / 1.50 / 1.30`, with `G6` shifting `1.25 -> 1.30` after the IIM midpoint fix). Excited nuclear levels and halo-nuclei lifetimes remain outside `M13.8`.

### 3.4 Row 1 — Static Split Barrier & 3D Dynamical Split-Attempt (**Registered Pass 1 Priority 1; Refined Supplemental Suite Still Priority 1**)

- **Static `R1 100³` & `R2 128³` half-charge split barrier (referenced to Row 1's OWN `B1_ref`):** On the `e5007432` refinement (`m13_8_solver.py:1955,2042`), Row 1 ran on `R1 = 100³` (`B1_ref E1 = 14.541774518`) and **`R2 = 128³`** (NOT `120³`, own `B1_ref E1 = 14.553289389`). Along $`\hat{\mathbf{e}}_z`$, `R2` forward energy rises monotonically to `28.85419` (**`+98.266%`** vs own `128³` `B1_ref`) and along $`(1,1,1)/\sqrt{3}`$ to `29.74613` (**`+104.395%`**), with `deg = [1,1,1]`, `min_phi0_cut <= -0.9857`, and `cap_status = undefined` at every step. Comparing at the same separation **`d = 1.00`** along $`\hat{\mathbf{e}}_z`$, `G6` (`100³`, `D_6`) gives `+83.948%` vs primary `R1` (`100³`, `D_4`) `+83.526%` (`0.51%` relative difference). Perturbed release at `d = 1.00` snaps cleanly back to $`B = 1`$ (`R2`: `E = 14.55329`, `r_rms = 0.22760`, **`grad = 4.51014e-5`**). On identical machinery, `B2_split_ctrl` cleanly separates into two vacuum-cappable integer `+1` lobes (`cap_status = admissible`, `min_phi0_cut`: primary **`R1 / R2 = 0.974341 / 0.971784`**, **`G6 = 0.943893`**).
- **Exact `G1_static` hysteresis ($`\lvert E_{\mathrm{fwd}} - E_{\mathrm{bwd}} \rvert / E_1 \le 2\%`$):** `R1 split_z d = 1.2` is **`2.83101%`** (fails `2%`), whereas fine `R2 128³` passes everywhere (`R2 z d = 1.2 = 0.08257%`; `R2` max `z = 0.89152%` at `d = 1.0`; `R2` max `diag = 0.46474%` at `d = 1.2`).
- **3D dynamical split-attempt (`T = 12.0`):** `S1_sub_z`, `S1_sub_diag`, and `S1_sup_z` (`R1_dyn`, `R2_dyn`, `R3_dyn`, and `G6`) all stay bounded (`max eta = 0.3714396` on `R2_dyn S1_sup_z`, ledger $`\le 6.238\times 10^{-6}`$, `6.620e-8` on `R2_dyn S1_sup_z`), radiate $`E_{\mathrm{abs}} = 1.6637`$ (`R2_dyn S1_sup_z`), and retain intact `deg = [1,1,1]` with late `[6, 12]` minimum $`f_{\mathrm{core}} = 0.99584572`$ across all `S1_*` runs including `G6` (whole-series minimum `0.98552316`). Exposing `S1_C0` triggers § 2.6 first collapse at $`t_{\mathrm{col}} = 0.20 / 0.25 / 0.20`$ on `R1_dyn`/`R2_dyn`/`G6` (first `deg = [0,0,0]` at `0.25 / 0.25 / 0.25`).
- **Exact literal Priority 1 causes on refined Row 1:** (1) `fd_grad_rel_err = 3.001e-8` (limit $`\lt 10^{-8}`$, finite-difference cancellation on random white-noise tangent direction at `eps = 1e-6`), and (2) `R1 100³` `split_z d = 1.2` hysteresis **`2.83101%`** (limit $`\le 2\%`$; fine `R2 128³` is `0.08257%`).

## 4. Independent Reproduction Command

Both real archive CLI calls exit with **status code `1` by design** because `m13_8_replay.py` returns `0` only when all four row groups score Priority 3 (Row 1 is Priority 1 on both archives). Receipt verification binds the actual decompressed `--input` bytes to the matching required archive entry (`m13_8_pass1_raw.json` or `m13_8_final_raw.json`), verifies all three archived files including `m13_8_p283_radial.json.gz`, and checks exact 40-hex pins and every summary verdict field and scalar:

```bash
# 1. Verify standalone hardened replay mutation suite (82/82 PASS; exits 0)
python3 openwave/xperiments/m13_emergence/research/scripts/m13_8_replay.py --run-fixtures

# 2. Fetch archived raw .json.gz records from vantasnerdan/emergence@d9bbb313 (results/m13_8/)
#    and replay BOTH registered Pass 1 and supplemental final archives (both exit 1 by design):
python3 openwave/xperiments/m13_emergence/research/scripts/m13_8_replay.py \
  --input <archive_dir>/m13_8_pass1_raw.json.gz \
  --receipt-json openwave/xperiments/m13_emergence/research/data/m13_8_receipt.json \
  --data-dir <archive_dir> \
  --summary-json openwave/xperiments/m13_emergence/research/data/m13_8_pass1_summary.json

python3 openwave/xperiments/m13_emergence/research/scripts/m13_8_replay.py \
  --input <archive_dir>/m13_8_final_raw.json.gz \
  --receipt-json openwave/xperiments/m13_emergence/research/data/m13_8_receipt.json \
  --data-dir <archive_dir> \
  --summary-json openwave/xperiments/m13_emergence/research/data/m13_8_summary.json
```
