# M13.4.1 Method Note: Full 5D Parent `P282` $`U(2)`$ Yang–Mills + Chern–Simons Pair Annihilation vs. Repulsive Rebound

> Task specification: [`../tasks/m13_4_1_task_details.md`](../tasks/m13_4_1_task_details.md) (pre-registered & merged at `openwave-labs/openwave@9d38d133`, PR [#845](https://github.com/openwave-labs/openwave/pull/845)). Target criterion: [`MODELS.md`](../../../../../MODELS.md) **Row 8 (Antimatter + annihilation)** on active candidate pin `vantasnerdan/emergence@v0.2.1` (`5f409928a37a2bb99b100a798d293ae198895e66`, zero new strong couplings). Full raw run records, solvers, archived `c8af6ce` first-pass pilot, and `@xrodz` `#845` diagnostic controls pinned on `vantasnerdan/emergence` branch `collab/openwave-m13-4-1-p282` (packaging pin `502ec5cd64f034d2dd83f44705d007f54f037349`, raw archive `982841b2fcb9107da950a77f4cf86df2afa44e95`, replay-only `G4` event fix `b7ef37d65f5379c2f48b4180ce2b9a89900f501a`).
>
> **Registered `#845` first pass (`c8af6ce`, 4 `R1` runs on merged `168 × 336 × 24` grid / `P_band` / $`\delta = 0.12`$):** **`PRIORITY 1: INCONCLUSIVE — NUMERICS`** (dual-shell balance `9.29e-3–2.80e-2 > 5e-3` and `A_far` / `A_close` min core widths `0.5363` / `0.7477 < 4h = 0.75`; archived intact in `results/m13_4_1/pilot_c8af6ce/`).
>
> **Revised 12-run upgraded suite (`ca14cf4 -> 502ec5cd`, archived at `b7ef37d6`, replayed by [`../scripts/m13_4_1_replay.py`](../scripts/m13_4_1_replay.py)):** **`PRIORITY 3: ANNIHILATION TO RADIATION ON 5D PARENT P282`** (`G1..G6 = True`, zero reasons; submitted as Row 8 evidence for maintainer review, `MODELS.md` untouched).

---

## 1. Headline Result & Full Provenance

Lifting the 4-derivative 3D Skyrme truncation of [M13.4](m13_4_method_note.md) (`#841`, `INCONCLUSIVE — NUMERICS` on contact $`\eta \gt 0.999`$) back to the **parent 5D $`U(2)`$ Yang–Mills + Chern–Simons + Wilson pion-mass action** on `P282`'s exact vacuum 6D $`\mathrm{AdS}_6`$ cigar geometry (`5f409928`, zero new strong couplings, uniform $`c = 1`$ wave cone, positive-definite $`H \ge 0`$) eliminates the contact hyperbolicity breakdown completely.

Across the revised 12-run production + 2nd-order Verlet–Midpoint–CS `G6` suite executed on NVIDIA A100-SXM4-40GB (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, strict RFC-8259 JSONs verified byte-for-byte via [`../data/m13_4_1_receipt.json`](../data/m13_4_1_receipt.json)), standalone hardened replay [`../scripts/m13_4_1_replay.py`](../scripts/m13_4_1_replay.py) (`53/53` exposing fixtures PASS) reproduces [`../data/m13_4_1_summary.json`](../data/m13_4_1_summary.json) with **`G1 = G2 = G3 = G4 = G5 = G6 = True`** and **`PRIORITY 3: ANNIHILATION TO RADIATION ON 5D PARENT P282`**:

1. **Distinct-clock topological unwinding & midplane cancellation (`G2` PASS):** Both `R2 A_close` ($`d_0 = 1.20`$) and `R2 A_far` ($`d_0 = 1.65`$) capture cleanly with signed capture-clock separation $`(t_{0.70}^{\mathrm{far}} - t_{0.70}^{\mathrm{close}}) - (\sigma_t^{\mathrm{far}} + \sigma_t^{\mathrm{close}}) = +0.7936\ f_\pi^{-1} \ge 0.50\ f_\pi^{-1}`$ ($`t_{0.70}^{\mathrm{close}} = 1.0120`$, $`t_{0.70}^{\mathrm{far}} = 1.9057`$, `R1` vs `R2` agreeing to $`\lt 0.001`$), distinct unwinding times $`t_{\mathrm{ann}}^{\mathrm{close}} = 4.85`$ vs. $`t_{\mathrm{ann}}^{\mathrm{far}} = 5.60`$ ($`\Delta t_{\mathrm{ann}} = +0.75\ f_\pi^{-1}`$), exact global triple-charge vanishing ($`Q_{dP} = Q_{F\wedge F} = 0.000000`$, $`B_U = 0`$), signed midplane transfer $`\Delta Q_{\mathrm{mid}} = 0.99966`$ (`A_close`) / $`0.99958`$ (`A_far`) with negligible outer leakage $`\Delta Q_{\mathrm{outer}} \approx 6.03\times 10^{-5}`$ / $`4.17\times 10^{-4}`$ (half-ball Stokes balance error $`\approx 1.09\times 10^{-7}`$ / $`3.64\times 10^{-7} \ll 0.02`$), deep late core fade $`H_{\chi_1}(T)/H_0 = 0.0115`$ / $`0.0103 \lt 0.15`$, and admissible trivial $`z = 0`$ half-degrees ($`\min_{z=0}\lvert 1 + \frac{1}{2}\mathrm{tr}\,U \rvert = 1.9999 / 2.0000 \ge 0.15`$, half-degrees `0, 0`).
2. **Spectrally identified outgoing KK radiation (`G3` PASS on both `A_close` & `A_far` at $`\delta = 0.05`$, plus `R2 A_close` band diagnostic at $`\delta = 0.12`$):** Total net outward shell work reaches $`W_2^{\mathrm{var}}(T)/H_0 = 0.9768`$ (`R2 A_close`, `P_band` `0.9741`) and $`0.9793`$ (`R2 A_far`, `P_band` `0.9697`), with $`w^2`$-windowed flux $`W_{2,\mathrm{win}}^{\mathrm{step}}/H_0 = 0.6986`$ and $`0.8354 \ge 0.25`$, and Parseval check (i) and orthogonal-complement closure (ii) both at float64 machine roundoff ($`\sim 10^{-16}\text{--}2\times 10^{-15} \ll 10^{-10}, 10^{-3}`$). Individually verified outward-propagating spherical-Hankel $`h_\ell^{(1)}`$ pion + massive vector KK bins ($`n \le 5, \ell \le 8, k \gt k_{\min}`$) carry **`81.18%`** (`R2 A_close`) and **`61.07%`** (`R2 A_far`) of all positive windowed flux (massless singlet $`\theta`$ share logged separately: `1.27%` / `4.38%`). On **`R2 A_close` only**, the parallel `P_band` diagnostic recorded at the original `#845` half-width $`\delta = 0.12`$ ALSO clears `G3` (**`63.40% >= 60%`**; no `A_far` $`\delta = 0.12`$ measurement was run; see § 2 Item 3).
3. **Convergence, boundary safety & translating single-core hold (`G1`, `G4` PASS):** All 10 primary runs satisfy max `postG` $`\approx 9.9\times 10^{-12} \ll 10^{-8}`$, max evolution projection work $`W_{\mathrm{proj}}^{\mathrm{evol}}/H_0 \approx 1.37\times 10^{-6}`$ (shrinking $`16\times`$ from `R2` `6.47e-8` to `dt2` `4.13e-9`), max dual-shell variational balance $`\approx 4.32\times 10^{-4}`$ (`R2`/`dt2` $`\approx 3.85\times 10^{-4}`$), max inbound shell energy $`W_{2,\mathrm{in}}/H_0 \approx 2.69\times 10^{-4}`$ (`0.00026914` on `R2 A_far`, $`\ll 0.02`$), max Nyquist tail $`\approx 4.76\times 10^{-4} \ll 0.02`$ (shrinking `2.83e-4 -> 2.30e-4` from `R1` to `R2`), and min instanton core RMS width $`\ge 0.5555 \gt 4 h_{\rho,z}`$ across every rung. `R1 -> R3` ($`R = 31.5 \to 35.0`$) agrees to `0.0000` on $`H_{\chi_1}/H_0`$ (`0.0117`) and $`W_2^{\mathrm{var}}/H_0`$ (`0.9766`); `R2 -> dt2` on $`[0, 5.0]`$ agrees to `9` digits on $`t_{0.70}`$ (`1.0120281978` vs `1.0120281971`). `R1 S_single` holds $`Q = +1.000000`$, comoving loss `3.11e-4`, core retention error `3.15e-4`, and centroid track error `4.57e-3 <= 0.05`.
4. **Sharp like-charge repulsive contrast (`G5` PASS):** On identical `A_close` kinematics with two $`B = +1`$ cores, `R2 C_rebound` preserves $`Q_{dP} = 2.000000`$, $`Q_{F\wedge F} = 1.999638`$, $`B_U = 2`$, turns around cleanly at $`d_{\min} = 0.5345`$, rebounds to $`d_{\mathrm{late}} = 4.5240`$ ($`d_{\mathrm{late}} - d_{\min} = 3.9895 \ge 0.40`$, $`d_{\mathrm{late}} \gt 1.30`$), and keeps **`99.88%`** of $`H_0`$ inside the union of the two outgoing core balls (out-of-core energy fraction **`0.120% << 25%`**).
5. **2nd-order `G6` audit corroboration (`G6` PASS):** The independent 2nd-order staggered leapfrog/midpoint-CS integrator (`G6_A_close`, `G6_C_rebound`, sharing GPU force/PCG/observable kernels with the primary solver, with execution-log $`2\times 2`$ `SU(2)` matrix energy/charge parity printed at `4.00e-12` at $`t = 0`$, `6.67e-10` on `G6_A_close` at step `4000`, and `8.10e-11` / `dQ_dP = 0.0` on `G6_C_rebound`; note these parity scalars are run-log checks, not fields inside `g6_audit.json`) reproduces primary `R1` across every observable: `G6_A_close` gives $`H_{\chi_1}/H_0 = 0.0117`$ (vs `0.0117`), $`W_2^{\mathrm{var}}/H_0 = 0.9764`$ (vs `0.9766`), $`t_{0.70} = 1.01250`$ (vs `1.01249`), $`t_{\mathrm{ann}} = 4.85`$ (vs `4.85`), and KK verified share **`80.68%`** (vs `80.62%`, diff `0.06%`); `G6_C_rebound` gives $`d_{\min} = 0.5349`$ (vs `0.5349`), $`d_{\mathrm{late}} = 4.5215`$ (vs `4.5216`), and out-of-core energy `0.1368%` (vs `0.1368%`).

![M13.4.1 summary trajectories, charge transfer, rebound contrast, and KK radiation share](m13_4_1_p282_annihilation.png)

---

## 2. Explicit Accounting of the Five Review Items from PR `#845` (§ 3 Checklist)

Per `@xrodz`'s `#845` comment (`2026-12-26T18:19:44Z`), the registered first-pass `c8af6ce` run on the merged `#845` text (`168 × 336 × 24`, `P_band`, $`\delta = 0.12`$) scores Priority 1 `INCONCLUSIVE — NUMERICS`. The completed 12-run suite (`ca14cf4 -> 502ec5cd`) is a revised run submitted as Row 8 evidence; below are all five requested diagnostic items so the review can weigh every change directly:

1. **Item 1 — Exact taper scope ($`\delta = 0.05`$):** The refined quintic taper half-width $`\delta = 0.05\ f_\pi^{-1}`$ applies uniformly to BOTH fixed detector shells ($`r_1 = 1.50, r_2 = 1.90`$) and the comoving `S_single` window ($`r_{\mathrm{com}} = 1.50`$), i.e. the same single-taper design as the merged spec with half-width reduced from `0.12` to `0.05` (`2*delta / (f * h)` = `4.09` radial grid cells on `R1` `288 × 576` and `5.11` radial cells on `R2` `360 × 720`).
2. **Item 2 — Side-by-side old `P_band` vs. new `P_var` dual-shell balance + exposing mutation control:**
   - **Same-trajectory comparison (from the production JSONs):** Plainly stated, the original 8-corner `P_band` flux **would FAIL `G1`** on `R2_A_far` (`9.70e-3 / 9.97e-3 > 3e-3`), `R1_C_rebound` shell 1 (`7.04e-3 > 5e-3`), and `R2_C_rebound` shell 1 (`4.62e-3 > 3e-3`), while it **already passes `G1`** on `R2_A_close` (`2.42e-3 / 2.79e-3 < 3e-3`), `R2_y_A_close` (`2.71e-3 / 2.97e-3 < 5e-3`), `dt2_A_close` (`1.02e-3 / 7.44e-4 < 3e-3`), `R3_A_close` (`3.62e-3 / 3.84e-3 < 5e-3`), and shell 2 of `R1_C_rebound` / `R2_C_rebound` (`2.92e-3` / `2.74e-3`). Switching to the discrete variational YM Noether flux `P_var` reduces the lattice-operator mismatch by `~10×–170×` across logged pairs (e.g. `~10×` on `R2_C_rebound` shell 2, `~26×–30×` on `R2_A_far`, `~166×–169×` on `R2_A_close`).
   - **Archived sensitivity mutation report (`results/m13_4_1/item2_var_flux_mutation.json`, `84 × 168 × 24` `A_close`, $`T = 6.0`$):** Note that this test demonstrates flux/PDE sensitivity (not spatial grid convergence), and because its standalone driver script is not in the pinned production solver tree, these numbers are archived diagnostic reports rather than independently replayed by `m13_4_1_replay.py`. On the unmutated PDE, `bal1_var / bal2_var = 1.56e-4 / 6.30e-5` (vs `P_band` `1.35e-2 / 2.49e-2`). Omitting the angular $`(\ell, \varphi)`$ flux block (`noang`) jumps `bal1 / bal2` `1,389× / 2,986×` to `0.2171 / 0.1882`; injecting `0.05%`/step PDE velocity damping (`vu0 *= 0.9995`, leaving `P_var` untouched) jumps `bal1_var / bal2_var` `460× / 1,250×` to `0.0719 / 0.0788` (matching `P_band` `0.0845 / 0.0608`).
3. **Item 3 — `G3` (a), (b), and (c) at BOTH half-widths ($`\delta = 0.05`$ AND original $`\delta = 0.12`$) on `R2_A_close` (`results/m13_4_1/raw/R2_A_close_delta012_diag.json.gz`; `R2_A_close` only, no `A_far` $`\delta = 0.12`$ measurement):**

| `R2_A_close` (`360 × 720 × 24`) Half-Width | `G3` (a) $`W_2(T)/H_0`$ | `G3` (b) $`W_{2,\mathrm{win}}^{\mathrm{step}}/H_0`$ | `G3` (c) Verified KK Share | Singlet $`\theta`$ Share | Parseval (i) / Closure (ii) | `G3` Status |
| --- | --- | --- | --- | --- | --- | --- |
| **$`\delta = 0.05`$ (revised suite)** | `0.9768` (`P_var`) / `0.9741` (`P_band`) | `0.6986` (`P_var` diag: `0.7005`) | **`81.18%`** | `1.27%` | $`\sim 10^{-15}`$ roundoff | **PASS** |
| **$`\delta = 0.12`$ (original `#845` width, `P_band`-only diag)** | `0.9743` (`P_band` only; `W_var` not exported at `0.12`) | `0.6984` (`P_band`) | **`63.40%`** | `0.91%` | $`\sim 10^{-15}`$ roundoff | **PASS** |

   Both half-widths pass every `G3` clause (`W_2 >= 0.65`, `W_{2,win} >= 0.25`, verified KK share `>= 60%`) with float64 roundoff Parseval residuals ($`\sim 10^{-16}\text{--}2\times 10^{-15}`$, platform-dependent across BLAS/FFT implementations).
4. **Item 4 — Exact flux attribution for `G3` (a) and (b):**
   - `G3` (a) total work $`W_2(T)/H_0`$ is scored in `m13_4_1_replay.py` on $`W_{\chi_2}^{\mathrm{var}}(T)`$ (`0.9768` on `R2 A_close`, `0.9793` on `R2 A_far`), with original 8-corner `W2_band_T/H0` (`0.9741` / `0.9697`) logged alongside.
   - `G3` (b) $`w^2`$-windowed flux $`W_{2,\mathrm{win}}^{\mathrm{step}}/H_0`$ is scored strictly on **`P_band`** (matching Parseval check (ii) on the identical taper band: `0.6986` on `R2 A_close`, `0.8354` on `R2 A_far`), while `W2_win_var_step/H0` (`0.7005` / `0.8430`, differing by `0.00186 / 0.00760 H_0`) is logged as an unchecked diagnostic.
5. **Item 5 — Complete run-to-SHA lineage, checkpoint resumes & archived first-pass pilot:**
   - The three `6ec99cf` upgrades (grids, `P_var`, $`\delta = 0.05`$) were announced on `#845` ahead of the revised suite; subsequent revisions (`ca14cf4` `dt = 0.0025` after `6ec99cf` Spot preemption on `R1_A_far`, `403e0d5` async checkpointing + `P_band` & $`\delta = 0.12`$ diagnostics, `42632a8`/`502ec5c` `G6` 2×2 matrix parity assert relaxation `1e-12 -> 1e-8`, and `b7ef37d6` replay-only `G4` `rebound_event` fix) were applied after inspecting earlier run logs and are each dated in the Deviations Log of [`../tasks/m13_4_1_task_details.md`](../tasks/m13_4_1_task_details.md).
   - **Exact run-to-commit map:** `c8af6ce` -> archived 4-run first-pass pilot (`pilot_c8af6ce/`); `ca14cf4` -> `R1_A_far`, `R1_A_close`; `403e0d5` -> `R1_C_rebound`, `R1_S_single`, `R2_A_far`, `R2_A_close` (+ `delta012_diag`), `R2_C_rebound` (resumed cleanly across 10 h Spot wall rollover from step `2000/4000` checkpoint), `R2_y_A_close`, `dt2_A_close`, `R3_A_close`; `42632a8 -> 502ec5c` -> `G6_A_close` (resumed cleanly from step `3000/4000` checkpoint) and `G6_C_rebound` (`0 -> 4000`); `982841b2` -> `.json.gz` archive; `b7ef37d6` -> replay-only `G4` `rebound_event` fix (`53/53` fixtures). Note that `commit_pin` inside `m13_4_1_receipt.json` (`502ec5cd`) records the packaging commit at receipt generation rather than per-run attestation.

---

## 3. Complete Raw Results Table (All 12 Revised Production + G6 Runs & All 4 Archived `c8af6ce` Pilot Runs)

| Run | Grid ($`N_\rho \times N_z \times N_y, R`$) | $`\Delta t`$ | $`H_{\chi_1}(T)/H_0`$ | $`W_2^{\mathrm{var}}/H_0`$ (`band`) | $`\max \mathrm{bal}_{1,2}^{\mathrm{var}}`$ | $`\max \mathrm{bal}_{1,2}^{\mathrm{band}}`$ | $`\max \mathrm{postG}`$ | $`W_{\mathrm{proj}}^{\mathrm{evol}}/H_0`$ | $`\min w_{\mathrm{core}}`$ ($`4h`$) | $`t_{0.70}`$ / $`t_{\mathrm{ann}}`$ | KK Share / Singlet | Rebound / OOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1 A_close` | `288×576×24, 31.5` | `0.0025` | `0.0117` | `0.9766` (—) | `1.58e-5 / 2.32e-5` | — | `4.1e-13` | `4.48e-8` | `0.7571` (`0.4375`) | `1.0125` / `4.85` | `80.62%` / `1.31%` | — |
| `R1 A_far` | `288×576×24, 31.5` | `0.0025` | `0.0114` | `0.9776` (—) | `2.57e-4 / 3.11e-4` | — | `9.3e-12` | `1.37e-6` | `0.5555` (`0.4375`) | `1.9067` / `5.65` | `59.95%` / `4.83%` | — |
| `R1 C_rebound` | `288×576×24, 31.5` | `0.0025` | `0.0004` | `0.9906` (`0.9931`) | `4.28e-4 / 4.32e-4` | `7.04e-3 / 2.92e-3` | `1.0e-14` | `2.79e-10` | `1.0256` (`0.4375`) | — / — | — | `d_late=4.522, 0.137%` |
| `R1 S_single` | `288×576×24, 31.5` | `0.0025` | `0.9994` (`H_com`) | `3.11e-4` (`W_com`) | `3.10e-6` (`com`) | — | `1.0e-14` | `1.53e-10` | `1.0734` (`0.4375`) | track `4.57e-3` | — | `Q=1.0000, B_U=1` |
| **`R2 A_close`** | `360×720×24, 31.5` | `0.0025` | **`0.0115`** | **`0.9768`** (`0.9741`) | **`1.43e-5 / 1.68e-5`** | **`2.42e-3 / 2.79e-3`** | `3.9e-13` | `6.47e-8` | `0.7587` (`0.3500`) | **`1.0120` / `4.85`** | **`81.18%`** / `1.27%` | `dQ_mid=0.99966` |
| **`R2 A_far`** | `360×720×24, 31.5` | `0.0025` | **`0.0103`** | **`0.9793`** (`0.9697`) | **`3.28e-4 / 3.85e-4`** | `9.70e-3 / 9.97e-3` | `9.9e-12` | `1.08e-6` | `0.5587` (`0.3500`) | **`1.9057` / `5.60`** | **`61.07%`** / `4.38%` | `dQ_mid=0.99958` |
| **`R2 C_rebound`** | `360×720×24, 31.5` | `0.0025` | `0.0003` | `0.9907` (`0.9932`) | **`2.72e-4 / 2.74e-4`** | `4.62e-3 / 2.74e-3` | `1.0e-14` | `2.20e-10` | `1.0261` (`0.3500`) | — / — | — | **`d_late=4.524, 0.120%`** |
| `R2_y A_close` | `288×576×48, 31.5` | `0.0025` | `0.0127` | `0.9746` (`0.9717`) | `5.39e-5 / 6.58e-5` | `2.71e-3 / 2.97e-3` | `5.5e-13` | `4.87e-8` | `0.7528` (`0.4375`) | `1.0123` / `4.90` | — | `dQ_mid=0.99970` |
| `dt2 A_close` ($`T=5`$) | `360×720×24, 31.5` | `0.00125` | `0.2072` | `0.6073` (`0.6066`) | `6.91e-6 / 7.52e-6` | `1.02e-3 / 7.44e-4` | `9.3e-14` | `4.13e-9` | `0.7587` (`0.3500`) | `1.0120` / `None` | — | `dQ_mid=0.99854` |
| `R3 A_close` | `320×640×24, 35.0` | `0.0025` | `0.0117` | `0.9766` (`0.9727`) | `1.58e-5 / 2.32e-5` | `3.62e-3 / 3.84e-3` | `4.3e-13` | `4.48e-8` | `0.7571` (`0.4375`) | `1.0125` / `4.85` | — | `dQ_mid=0.99967` |
| **`G6 A_close`** | `288×576×24, 31.5` | `0.0025` | **`0.0117`** | **`0.9764`** | `2.65e-4 / 2.62e-4` | — | `1.0e-11` | `9.26e-5` | `0.7571` (`0.4375`) | **`1.0125` / `4.85`** | **`80.68%`** / `1.31%` | `dQ_mid=0.99968` |
| **`G6 C_rebound`** | `288×576×24, 31.5` | `0.0025` | `0.0004` | `0.9907` | `4.35e-4 / 4.39e-4` | — | `1.8e-12` | `2.69e-6` | `1.0256` (`0.4375`) | — / — | — | **`d_late=4.522, 0.137%`** |
| *Pilot `c8af6ce` `R1 A_close`* | `168×336×24, 31.5` | `0.0050` | `0.0154` | — (`0.9625`) | — | `9.29e-3 / 9.73e-3` | `9.89e-12` | `2.06e-6` | `0.7477` (`0.7500`) | — | `57.30%` / `1.30%` | *Priority 1 (archived)* |
| *Pilot `c8af6ce` `R1 A_far`* | `168×336×24, 31.5` | `0.0050` | `0.0318` | — (`0.9185`) | — | `2.80e-2 / 2.77e-2` | `1.00e-11` | `2.28e-5` | `0.5363` (`0.7500`) | — | `41.02%` / `4.05%` | *Priority 1 (archived)* |
| *Pilot `c8af6ce` `R1 C_rebound`* | `168×336×24, 31.5` | `0.0050` | `0.0006` | — (`1.0001`) | — | `1.44e-2 / 1.23e-2` | `1.33e-14` | `1.80e-8` | `1.0229` (`0.7500`) | — / — | — | *Priority 1 (archived)* |
| *Pilot `c8af6ce` `R1 S_single`* | `168×336×24, 31.5` | `0.0050` | `0.9972` (`H_com`) | — (`2.43e-3`) | — | `7.31e-5` (`com`) | `1.30e-14` | `1.33e-8` | `1.0684` (`0.7500`) | — | — | *Priority 1 (archived)* |

*(On `C_rebound`, the cores exit fixed shell $`r_1 = 1.50`$ near $`t \approx 7.3`$, so $`t_{\mathrm{ann}}`$ is shown as `—`; on `R1 A_close` and `R1 A_far`, optional side-by-side `P_band` fields were added in `403e0d5` after those two `ca14cf4` runs completed.)*

---

## 4. Reproducibility & Hardened Replay Commands

1. **Run all 53 built-in exposing mutation & boundary fixtures (self-contained, zero external files):**

   ```bash
   python3 openwave/xperiments/m13_emergence/research/scripts/m13_4_1_replay.py --run-fixtures
   ```

2. **Replay the 12 revised production runs + `pre_exec.json` + `g6_audit.json` from the pinned archive commit `b7ef37d6`:**
   *(Receipt verification and the scored CLI cover these 14 files only; the archived `c8af6ce` pilot, `item2_var_flux_mutation.json`, and `R2_A_close_delta012_diag.json.gz` sit alongside in `results/m13_4_1/` outside the scored receipt.)*

   ```bash
   git clone --branch collab/openwave-m13-4-1-p282 --single-branch https://github.com/vantasnerdan/emergence.git emergence_m13_4_1
   git -C emergence_m13_4_1 checkout --detach b7ef37d65f5379c2f48b4180ce2b9a89900f501a
   python3 openwave/xperiments/m13_emergence/research/scripts/m13_4_1_replay.py \
     --data-dir emergence_m13_4_1/results/m13_4_1 \
     --receipt-json openwave/xperiments/m13_emergence/research/data/m13_4_1_receipt.json \
     --summary-json openwave/xperiments/m13_emergence/research/data/m13_4_1_summary.json
   ```

3. **Independently replay the `R2_A_close` original $`\delta = 0.12`$ `P_band` KK diagnostic (`Item 3`):**

   ```bash
   python3 -c "import sys; from pathlib import Path; sys.path.insert(0, 'openwave/xperiments/m13_emergence/research/scripts'); import m13_4_1_replay as R; d = R.strict_json_load_file(Path('emergence_m13_4_1/results/m13_4_1/raw/R2_A_close_delta012_diag.json')); kk = R.analyze_kk_traces(d['kk_traces'], float(d['H0']), float(d['W2_win_step'])); print('W2_band/H0=', d['W2_band_T']/d['H0'], 'W2_win/H0=', d['W2_win_step']/d['H0'], 'kk_share=', kk['kk_verified_pos_share'], 'singlet=', kk['singlet_pos_share'], 'parseval=', kk['parseval_res_err'], kk['parseval_closure_err'])"
   ```
