# M13.8 Method Note: Zero-Fit `P282`/`P283` Charge-Split Barrier, Gauged Baryons, Deuteron ($`B = 2`$) & Light Nuclei ($`B = 3, 4`$)

> Task: [`../tasks/m13_8_task_details.md`](../tasks/m13_8_task_details.md) (pre-registered in `#851`, merged 2026-12-26). Active candidate pin: `vantasnerdan/emergence` `v0.2.1` (`5f409928a37a2bb99b100a798d293ae198895e66`, zero fitted baryon or nuclear parameters). Archive commit: `vantasnerdan/emergence@7a066cc0d7e87bf7e1f5a3e8d87440d5484c2cd9` (branch `collab/openwave-m13-8-p282`, preserving **both** `m13_8_pass1_raw.json.gz` and `m13_8_final_raw.json.gz` intact). Standalone replay: [`../scripts/m13_8_replay.py`](../scripts/m13_8_replay.py) (`31/31` exposing fixtures). Target `MODELS.md` rows: **Row 1 (Charge quantization)**, **Row 13 (Baryons: bound state $`(p, n)`$)**, **Row 14 (Baryons: mass ordering + charge profile)**, **Row 16 (Deuteron: binding + quadrupole)**, and **Row 17 (Nuclear structure: levels, halos)** — `MODELS.md` untouched (maintainer-owned).

## 1. Executive Summary: Pass 1 Registered Verdicts vs. Pass 2 Evidence

All four row groups were executed on a single local RTX 3070 (8 GB) after `#851` merged. Per the `#851` § 5 first-pass rule and maintainer review § 3, **Pass 1** (`f2913704` / `c986f27a`) and **Pass 2** (`e5007432`, announced ahead of execution on the `#851` thread) are both archived in full and scored separately by [`m13_8_replay.py`](../scripts/m13_8_replay.py):

| Row Group (`MODELS.md` Rows) | Pass 1 Verdict (`m13_8_pass1_raw.json.gz`) | Pass 2 / Final Verdict (`m13_8_final_raw.json.gz`) | Summary of Physical Outcome & Pass 1 Trigger |
| --- | --- | --- | --- |
| **Rows 13 & 14** (Gauged baryons, proton/neutron profiles) | **Priority 3: `PASSES ON P282 BENCHMARK`** | **Priority 3: `PASSES ON P282 BENCHMARK`** (unchanged from Pass 1; zero re-runs) | Clean first-pass pass: zero-fit $`\mu_p/\mu_n = -1.4431`$ (`1.15%` vs PDG `-1.4599`), $`g_A = 0.8209`$, $`\langle r_n^2\rangle = -0.2476\ \mathrm{fm}^2`$ (positive core $`+0.1473`$, negative shell $`-0.1473`$, flip $`0.536\ \mathrm{fm}`$), $`r_p = 0.6961\ \mathrm{fm}`$, $`E_{\mathrm{EM}}^p - E_{\mathrm{EM}}^n = +1.153\ \mathrm{MeV}`$, $`\Delta - N = 392.3\ \mathrm{MeV}`$, 3D `R1`/`R2` cross-check, external-field variation $`\le 7.85\times 10^{-8}`$, all 3 mutations & `G6` radial pass |
| **Row 17** (Light nuclei $`B = 3, 4`$) | **Priority 2: `AUDIT CONFLICT — UNRESOLVED`** | **Priority 3: `PASSES ON P282 BENCHMARK`** | Pass 1 primary was **already `num_ok = true, phys_ok = true`**; sole Pass 1 miss was `G6 D4_A3` `pre_tang = 2.35e-4` from missing midpoint unit-norm in IIM. Pass 2 `G6` fix drops `pre_tang` $`830\times`$ to `2.82e-7` with identical `r_late = 0.42239`. Monotonic $`E_4/4 \lt E_3/3 \lt E_2/2 \lt E_1`$, multi-channel breakup $`\Delta_3 = +175.0\ \mathrm{MeV}`$, $`\Delta_4 = +215.1\ \mathrm{MeV}`$, `seed_asym` matches to $`10^{-6}`$, 3D $`B = 4`$ persists (`deg=[4,4,4]`), `D4_C0` unwinds |
| **Row 16** (Deuteron $`B = 2`$) | **Priority 1: `INCONCLUSIVE — NUMERICS`** | **Priority 3: `PASSES ON P282 BENCHMARK`** | Pass 1 had `phys_ok = true` with 3 solver/control bugs: `R2 B2_seed_sep11` stopped at `grad = 2.64e-4`, `SetA` unbound control initialized on `L = 4.0` collapsed to vacuum, and `G6 D2_A3` hit the IIM midpoint bug (`pre_tang = 1.76e-4`). Pass 2 clears all three (`grad = 4.61e-5` at identical `E = 27.841537`, `SetA` unbound $`\Delta_{\mathrm{cl}} = -1.565`$, `G6 pre_tang = 2.51e-7` at identical `r_late = 0.32117`): $`\Delta_{\mathrm{cl}} = +116.5\ \mathrm{MeV}`$ (`+4.33%`), $`Q_d = +0.04551\ \mathrm{fm}^2`$, 3D `D2_A0`/`D2_A3`/`dt2` persist (`f_core >= 0.9994`), `D2_C0`/`D2_C1` pass |
| **Row 1** (Charge quantization / split barrier) | **Priority 1: `INCONCLUSIVE — NUMERICS`** | **Priority 1: `INCONCLUSIVE — NUMERICS`** (`phys_ok = true, audit_ok = true`) | Pass 2 passes every physical and `G6` clause: `R2 120³` split barrier rises monotonically to `+98.3%` (`z`) and `+104.4%` (`diag`), perturbed release snaps back to $`B = 1`$, `B2_split_ctrl` separates cleanly (`cap_status = admissible`), and all 3D dynamical split-attempt arms (`S1_sub_z`, `S1_sub_diag`, `S1_sup_z` on `R1`/`R2`/`R3` + `G6`) retain $`f_{\mathrm{core}} \ge 0.9970`$ (`deg=[1,1,1]`) while `S1_C0` unwinds at $`t = 0.25`$. Two static-`R1` diagnostics remain marginally above limit: `fd_grad_rel_err = 3.001e-8` (vs `1e-8`) and `R1 split_z d=1.2` hysteresis `1.431%` (vs `1.0%`; fine `R2 120³` is `0.042%`) |

## 2. Maintainer Review Transparency Tables (`#851` § 3 Items 1–4)

### 2.1 Item 1 — Exact Per-Run Commit Provenance

| Commit (`vantasnerdan/emergence` branch `collab/openwave-m13-8-p282`) | Scope of Change | Runs Executed on This Commit |
| --- | --- | --- |
| `f2913704f5fc0bf97585dc789fb948511131637e` | Pre-execution pin filed ahead of any registered run: `m13_8_p283_radial.py`, `m13_8_solver.py`, `m13_8_g6_auditor.py`, `m13_8_replay.py` | **Rows 13 & 14** 1D radial BVP, external-field variations, `mut_no_omega`, and `G6` radial audit (`m13_8_p283_radial.json`) |
| `c986f27a272a76f977746d4c491bdcf6a35e9567` | Zero-physics memory fix: offload cached static 3D arrays to CPU/disk and free CuPy memory pool between rungs (prevents 8 GB RTX 3070 OOM) | **Pass 1** full 3D primary suite (`m13_8_primary_3d.json`, incl. **Rows 13 & 14** 3D `R1`/`R2` cross-check and **Row 17** primary static + dynamical) and **Pass 1** `G6` 3D audit (`m13_8_g6_audit.json`) |
| `e5007432e2d1786f3e3666eee9b5cdc4062be661` | **Pass 2** fixes disclosed pre-run on `#851`: (a) `G6` IIM midpoint unit-norm renormalization (`lam / max(phi2, 1e-30)`), (b) `R2 B2_seed_sep11` L-BFGS convergence continuation, (c) `SetA` unbound control on native `v0.1.0`/`M13.2` `L = 6.0, m_pi = 1.0` box, (d) Row 1 `R1 = 100³` static / `CFL = 0.10` dyn refinement & perturbed FD check | **Pass 2** `G6` Row 17 fix (`m13_8_g6_row17_fix.json`), **Pass 2** Row 16 primary + `G6` (`m13_8_primary_row16_p2.json`, `m13_8_g6_row16_p2.json`), and **Pass 2** Row 1 primary + `G6` (`m13_8_primary_row1_p2.json`, `m13_8_g6_row1_p2.json`) |
| `7a066cc0d7e87bf7e1f5a3e8d87440d5484c2cd9` | Archive commit: gzips Pass 1 + Pass 2 raw JSONs intact, adds receipt/summaries & `.json.gz`/`--receipt-json`/`--summary-json` CLI to `m13_8_replay.py` (zero solver or physics edits) | Archive pin referenced by [`m13_8_receipt.json`](../data/m13_8_receipt.json) |

### 2.2 Item 2 — Archived Pass 1 Raw Record & Exact P1/P2 Triggers

The complete Pass 1 dataset is preserved untouched at `results/m13_8/m13_8_pass1_raw.json.gz` (decompressed `4,789,728` bytes, SHA-256 `f2cee155f03b00e9fbffd91c66fba3694007c7d8fc74f7973fb41442dbfa5d38`), with its full replay output in [`m13_8_pass1_summary.json`](../data/m13_8_pass1_summary.json):

- **Rows 13 & 14 (`pass 1`):** `num_ok = true`, `audit_ok = true`, `phys_ok = true` -> **Priority 3** (`0` triggers; not re-run).
- **Row 17 (`pass 1`):** `num_ok = true`, `phys_ok = true`, `audit_ok = false` -> **Priority 2**, single trigger `g6_D4_A3_native_fail` (`pre_tang_max_step = 2.35e-4 > 1e-4` from unnormalized midpoint `Phi_mid` in `G6` IIM).
- **Row 16 (`pass 1`):** `phys_ok = true`, `num_ok = false`, `audit_ok = false` -> **Priority 1**, triggers: `R2_B2_sep11:stationarity(2.64e-04)`, `setA_ctrl_unexpectedly_bound`, and `g6_D2_A3_native_fail` (`pre_tang_max_step = 1.76e-4 > 1e-4`).
- **Row 1 (`pass 1`):** `num_ok = false`, `audit_ok = false`, `phys_ok = false` -> **Priority 1**, triggers: `fd_grad_err(1.03e-3)` (evaluated at near-zero stationary gradient), `R1 80³` split-path unwinding on `d >= 0.80` (`bad_deg`, `occupancy`, `hysteresis`, `snap_wrong_deg`), `R1_dyn` `CFL = 0.20` pre-projection defects (`1.80e-5`–`5.26e-5`), and `G6` `S1_sub_z` / `S1_sup_z` IIM midpoint `pre_tang` (`7.91e-4` / `1.85e-3`).

### 2.3 Item 3 — Side-by-Side Before/After Tables (`seed_sep11` and `G6` on Rows 16 & 17)

Fixing the `R2 B2_seed_sep11` L-BFGS termination and the `G6` IIM midpoint norm left every physical energy, radius, and dynamical observable unchanged to 5–8 significant digits:

| Observable / Run | Pass 1 (Before Fix) | Pass 2 (After Fix) | Difference / Change |
| --- | --- | --- | --- |
| `R2 B2_seed_sep11` total energy $`E_2`$ ($`f_\pi`$) | `27.841537` | `27.841537` | `1.9e-6` (`< 1e-7` rel; matches `B2_seed_torus` `27.841535`) |
| `R2 B2_seed_sep11` $`r_{\mathrm{rms}}`$ ($`f_\pi^{-1}`$) | `0.319110` | `0.319111` | `8.0e-7` |
| `R2 B2_seed_sep11` `grad_norm_rel` (limit $`\lt 10^{-4}`$) | `2.64e-4` (MISS) | `4.61e-5` (PASS) | `5.7×` reduction via continued L-BFGS |
| `G6 D2_A3` `pre_tang_max_step` (limit $`\lt 10^{-4}`$) | `1.76e-4` (MISS) | `2.51e-7` (PASS) | `701×` reduction (IIM midpoint norm fix) |
| `G6 D2_A3` late $`r_{\mathrm{rms},B^+}`$ / ledger | `0.32117` / `9.18e-7` | `0.32117` / `9.18e-7` | Identical to 5 significant digits |
| `G6 D2_C0` / `G6 D2_C1` event times ($`t_{\deg=0}`$ / $`t_{\mathrm{con}}`$) | `0.40` / `0.30` | `0.40` / `0.30` | Identical |
| `G6 D4_A3` `pre_tang_max_step` (limit $`\lt 10^{-4}`$) | `2.35e-4` (MISS) | `2.82e-7` (PASS) | `833×` reduction (IIM midpoint norm fix) |
| `G6 D4_A3` late $`r_{\mathrm{rms},B^+}`$ / ledger | `0.42239` / `6.18e-7` | `0.42239` / `6.18e-7` | Identical to 5 significant digits |
| `G6 D4_C0` collapse time ($`t_{\deg=0}`$) | `1.30` | `1.30` | Identical |

### 2.4 Item 4 — Full Static `SetA` Unbound Control Records (Pass 1 vs. Pass 2)

| Field | Pass 1 (`c986f27a`) | Pass 2 (`e5007432`) |
| --- | --- | --- |
| Grid & Box $`L`$ | $`80^3`$, $`L = 4.0`$ (too small for `SetA` core radius $`\sim 0.8`$) | $`80^3`$, $`L = 6.0`$ (native `v0.1.0` / `M13.2` Set A box) |
| Parameters | $`\kappa_4 = 0, m_V = \sqrt{3}, g_\omega = 15.0, m_\pi = 1.5105`$ (`P282` default inherited) | $`\kappa_4 = 0, m_V = \sqrt{3}, g_\omega = 15.0, m_\pi = 1.0`$ (exact `v0.1.0` Set A) |
| Seeds ($`B = 1`$, $`B = 2`$) | `P282` narrow scales (`rsc = 0.28, 0.38`) | Native Set A scales: primary `rsc = 0.55, 0.85`; `G6` `rsc = 0.70, 0.90` |
| Primary result ($`E_1`$, $`E_2`$, $`\Delta_{\mathrm{cl}} = 2 E_1 - E_2`$) | `2.81e-12`, `2.02e-12` (unwound to vacuum; `MISS`) | `26.708811`, `54.982345`, $`\Delta_{\mathrm{cl}} = -1.564723 \lt 0`$ (**unbound**, `PASS`) |
| `G6` result ($`E_1`$, $`E_2`$, $`\Delta_{\mathrm{cl}}`$) | `-2.08e-12`, `-9.74e-13` (unwound to vacuum; `MISS`) | `26.752034`, `55.032066`, $`\Delta_{\mathrm{cl}} = -1.527998 \lt 0`$ (**unbound**, `PASS`, `0.16%` vs primary) |

## 3. Physical Results by Row Group (Zero Fitted Baryon Parameters)

### 3.1 Rows 13 & 14 — Gauged Baryons, Proton/Neutron Charge Profiles & Mutations (Pass 1 Clean Priority 3)

| Observable | 1D `rmax = 7` | 1D `rmax = 9` | `G6` 1D `rmax = 9` | 3D `R1` ($`80^3`$) | 3D `R2` ($`120^3`$) | Reference / Role |
| --- | --- | --- | --- | --- | --- | --- |
| $`\Lambda_{\mathrm{tot}}`$ ($`\Lambda_\pi + \Lambda_{\mathrm{tor}}`$) | `0.353297` | `0.353297` | `0.353297` | `0.347043` | `0.351505` | `R2` within `0.51%` of 1D |
| $`\Delta - N`$ ($`\mathrm{MeV}`$) | `392.304` | `392.304` | `392.304` | `399.374` | `394.305` | PDG `293 MeV` (classical) |
| Proton RMS $`r_p`$ ($`\mathrm{fm}`$) | `0.696058` | `0.696058` | `0.696058` | `0.683806` | `0.687168` | PDG `0.841 fm` |
| Neutron $`\langle r_n^2 \rangle_{\mathrm{full}}`$ ($`\mathrm{fm}^2`$) | `-0.247611` | `-0.247611` | `-0.247611` | `-0.234612` | `-0.236111` | Positive core (`+0.1473`), negative shell (`-0.1473`), $`r_{\mathrm{flip}} = 0.5363\ \mathrm{fm}`$ |
| $`E_{\mathrm{EM}}^p - E_{\mathrm{EM}}^n`$ ($`\mathrm{MeV}`$) | `+1.1526` | `+1.1526` | `+1.1526` | — | — | Positive EM self-energy (isosymmetric $`m_d - m_u`$ absent) |
| $`g_A`$ (full PCAC / $`r \le 1.80`$ ball) | `0.820925` / `0.47770` | `0.820925` / `0.47753` | `0.820925` / `0.47753` | `0.45932` (ball) | `0.46446` (ball) | `PCAC == Noether` (`g_A_rel_diff = 0.0`) |
| Minimally gauged $`\mu_p/\mu_n`$ | `-1.443088` | `-1.443088` | `-1.443088` | `-1.452696` | `-1.446504` | PDG `-1.4599` (`1.15%` miss; zero baryon fits) |

- **Identities & external-field source variation:** `tor_src_eng_err = 0.0`, `wrong_rad_err = 0.0`, `id_801_err = 0.0`; uneliminated external-field probes match analytic integrals (`f1_Q_I1 = 1.000000035`, `core_probe = 7.85e-8`, `shell_probe = 5.13e-9`, `mag_A3 = 2.08e-8`).
- **Three exposing mutations:** (1) `mut_no_omega` ($`g_\omega = 0`$ fresh BVP): $`g_A`$ drops `60.3%` (`0.8209 -> 0.3263`), $`\Lambda_{\mathrm{tor}} = 0`$, $`\mu_p/\mu_n = -9.507`$; (2) `mut_no_mingauge`: $`\mu_p/\mu_n = -1.5255`$ (`4.49%` PDG miss vs `1.15%`, $`3.9\times`$ worse); (3) `mut_trunc_rho`: $`\langle r_n^2\rangle = -0.3109\ \mathrm{fm}^2`$ (`167.8%` PDG miss vs `113.3%`, `+48.1%` worse).
- **Row 13 vs. Row 14 separation:** Row 13 rests on the bound $`N_c = 3`$ topological chiral soliton ($`B = 1`$, $`r_p = 0.696\ \mathrm{fm}`$, $`\Delta - N = 392\ \mathrm{MeV}`$, $`g_A = 0.821`$, $`\mu_p/\mu_n = -1.443`$, not explicit valence quarks); Row 14 rests on the zero-fit positive-core / negative-pion-shell neutron charge profile ($`\langle r_n^2\rangle = -0.248\ \mathrm{fm}^2`$) and $`E_{\mathrm{EM}}^p - E_{\mathrm{EM}}^n = +1.153\ \mathrm{MeV}`$ while explicitly disclosing that isosymmetric `P282` omits the strong $`m_d - m_u`$ quark mass splitting (and Row 15 classical mass $`1345.3\ \mathrm{MeV}`$ omits 1-loop Casimir).

### 3.2 Row 16 — Deuteron ($`B = 2`$) Binding, Quadrupole & 3D Dynamics (Pass 2 Priority 3)

| Rung | $`E_1`$ ($`f_\pi`$) | $`E_2`$ (`torus` / `sep11`) | $`\Delta_{\mathrm{cl}}`$ ($`\mathrm{MeV}`$ / `%`) | $`\Delta_{\mathrm{rot}}`$ ($`\mathrm{MeV}`$) | $`\Theta_\parallel / \bar\Theta_\perp`$ | $`Q_d`$ (`torus` / `sep11`, $`\mathrm{fm}^2`$) |
| --- | --- | --- | --- | --- | --- | --- |
| **`R1`** ($`80^3, L=4`$) | `14.514785` | `27.790740` / `27.790741` | `+114.47` (`+4.27%`) | `+220.43` | `0.00051` | `+0.04513` / `+0.04513` |
| **`R2`** ($`120^3, L=4`$) | `14.551283` | `27.841535` / `27.841537` | `+116.52` (`+4.33%`) | `+219.89` | `0.00050` | `+0.04551` / `+0.04551` |
| **`R3`** ($`120^3, L=6`$) | `14.514236` | `27.790050` / `27.790051` | `+114.43` (`+4.27%`) | `+220.03` | `0.00004` | `+0.04514` / `+0.04514` |
| **`G6`** ($`80^3, D_6`$) | `14.557406` | `27.850540` (`torus`) | `+116.82` (`+4.35%`) | — | — | `+0.04558` |

- **Dynamical 3D persistence (`T = 12.0`):** `R1_dyn`/`R2_dyn` `D2_A0` and `R1_dyn`/`R2_dyn`/`R3_dyn` + `G6` `D2_A3` all maintain `deg = [2,2,2]` (`amb = 0`), $`f_{\mathrm{core}} \ge 0.9994`$, $`\max\eta \le 0.0444 \ll 0.999`$, ledger drift $`\le 9.18\times 10^{-7}`$ (`9.51e-8` on `R2_dyn D2_A3`), and strictly positive late quadrupole $`Q_d(t) = +0.04654\ \mathrm{fm}^2`$ (`min = +0.04511`, `G6 = +0.04663`). Unsponged `R2_dyn_D2_A3_dt2` over $`[0, 2.0]`$ shrinks energy drift $`31\times`$ (`1.97e-6 -> 6.43e-8`) with matched-time $`r_{\mathrm{rms}}`$ difference $`3.2\times 10^{-9}`$.
- **Exposing controls:** `D2_C0` (pure-$`\pi`$) unwinds cleanly at $`t = 0.40`$ on `R1_dyn`, `R2_dyn`, and `G6`; `D2_C1` (zero-$`\omega`$ support ablation) contracts past $`0.78\,r_2`$ cleanly at $`t_{\mathrm{con}} = 0.30`$ on `R1_dyn`, `R2_dyn`, and `G6` while preserving `deg = [2,2,2]`, intact charge, $`\eta \le 0.999`$, and post-quench ledger $`\lt 0.05`$ on $`[0, t_{\mathrm{con}}]`$.
- **Known classical magnitude misses disclosed:** Classical Skyrme-sector binding ($`+116.5\ \mathrm{MeV}`$ vs physical $`2.22\ \mathrm{MeV}`$) and $`Q_d`$ ($`+0.0455\ \mathrm{fm}^2`$ vs PDG $`+0.286\ \mathrm{fm}^2`$) are honest zero-fit classical magnitudes (quantum/1-loop corrections remain open).

### 3.3 Row 17 — Light Nuclei ($`B = 3, 4`$) Binding, Multi-Channel Breakup & 3D Persistence (Pass 2 Priority 3)

| Rung | $`E_1`$ | $`E_2 / 2`$ | $`E_3 / 3`$ (`sym` / `asym`) | $`E_4 / 4`$ (`sym` / `asym`) | $`\Delta_3 = E_2 + E_1 - E_3`$ | $`\Delta_4 = \min(2 E_2, E_3 + E_1) - E_4`$ |
| --- | --- | --- | --- | --- | --- | --- |
| **`R1`** ($`80^3, L=4`$) | `14.51478` | `13.89537` | `13.47745` / `13.47745` | `13.16428` / `13.16428` | `+1.8732` (`+173.1 MeV`) | `+2.2900` (`+211.6 MeV`) |
| **`R2`** ($`120^3, L=4`$) | `14.55128` | `13.92077` | `13.49980` / `13.49980` | `13.18081` / `13.18081` | `+1.8934` (`+175.0 MeV`) | `+2.3275` (`+215.1 MeV`) |
| **`R3`** ($`120^3, L=6`$) | `14.51424` | `13.89502` | `13.47703` / `13.47703` | `13.16470` / `13.16470` | `+1.8732` (`+173.1 MeV`) | `+2.2865` (`+211.3 MeV`) |
| **`G6`** ($`80^3, D_6`$) | `14.55741` | `13.92527` | `13.50340` | `13.18557` | `+1.8977` (`+175.4 MeV`) | `+2.3422` (`+216.4 MeV`) |

- **3D $`B = 4`$ dynamical persistence (`T = 8.0`):** `R1_dyn`, `R2_dyn`, and `G6` `D4_A3` all maintain `deg = [4,4,4]` (`amb = 0`), $`\max\eta \le 0.102 \ll 0.999`$, ledger drift $`\le 6.18\times 10^{-7}`$ (`6.22e-8` on `R2_dyn`), and `r_late = 0.42070 / 0.42204 / 0.42239` (`0.4%` spread); `D4_C0` unwinds cleanly at $`t = 1.65 / 1.50 / 1.30`$. Excited levels and halo-nuclei lifetimes remain outside `M13.8`.

### 3.4 Row 1 — Static Split Barrier & 3D Dynamical Split-Attempt (Pass 2: `phys_ok = true, audit_ok = true`; Literal Priority 1)

- **Static `R2 120³` half-charge split barrier:** Monotonic rise from $`E_1 = 14.5513`$ to $`28.8542`$ (`+98.3%` along $`\hat{\mathbf{e}}_z`$, max hysteresis `0.484%`, `d = 1.2` hysteresis `0.042%`) and $`29.7461`$ (`+104.4%` along $`(1,1,1)/\sqrt{3}`$, max hysteresis `0.227%`), with `deg = [1,1,1]`, `min_phi0_cut <= -0.986`, and `cap_status = undefined` at every step. Perturbed release at $`d = 1.00`$ snaps completely back to $`B = 1`$ (`E = 14.5533`, `r_rms = 0.2276`, `grad = 5.0e-5`). On identical machinery, `B2_split_ctrl` cleanly separates into two vacuum-cappable integer `+1` lobes (`cap_status = admissible`, `min_phi0_cut = +0.944`).
- **3D dynamical split-attempt (`T = 12.0`):** `S1_sub_z`, `S1_sub_diag`, and `S1_sup_z` (`R1_dyn`, `R2_dyn`, `R3_dyn`, and `G6`) all stay bounded (`max eta <= 0.371`, `ledger <= 6.24e-6`, `6.62e-8` on `R2_dyn S1_sup_z`), radiate $`E_{\mathrm{abs}} = 1.664`$ (`S1_sup_z`), and retain intact `deg = [1,1,1]` with $`f_{\mathrm{core}} \ge 0.9970`$ inside $`r \le 2.5\,r_1`$; `S1_C0` unwinds at $`t = 0.25`$ across `R1_dyn`, `R2_dyn`, and `G6`.
- **Honest literal Priority 1 causes on Row 1 Pass 2:** (1) `fd_grad_rel_err = 3.001e-8` vs `1e-8` (finite-difference cancellation on random white-noise tangent direction at `eps = 1e-6`), and (2) coarse `R1` (`100³`) `split_z d = 1.2` hysteresis `1.431%` vs `1.0%` (whereas fine `R2 120³` is `0.042%`).

## 4. Independent Reproduction Command

```bash
# 1. Verify standalone replay mutation suite (31/31 PASS)
python3 openwave/xperiments/m13_emergence/research/scripts/m13_8_replay.py --run-fixtures

# 2. Fetch archived raw .json.gz records from vantasnerdan/emergence@7a066cc0 (results/m13_8/)
#    and replay BOTH Pass 1 and Pass 2 against the shipped receipt & summaries:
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
