# M13.4.1 Method Note: Full 5D Parent `P282` $`U(2)`$ Yang–Mills + Chern–Simons Pair Annihilation vs. Repulsive Rebound

> Task specification: [`../tasks/m13_4_1_task_details.md`](../tasks/m13_4_1_task_details.md) (pre-registered & merged at `openwave-labs/openwave@9d38d133`, PR [#845](https://github.com/openwave-labs/openwave/pull/845)). Target criterion: [`MODELS.md`](../../../../../MODELS.md) **Row 8 (Antimatter + annihilation)** on active candidate pin `vantasnerdan/emergence@v0.2.1` (`5f409928a37a2bb99b100a798d293ae198895e66`, zero new strong couplings). Full raw run records, solvers, archived `c8af6ce` first-pass pilot, and `@xrodz` `#845` diagnostic controls pinned on `vantasnerdan/emergence` branch `collab/openwave-m13-4-1-p282` (solver pin `502ec5cd64f034d2dd83f44705d007f54f037349`, archive commit `982841b2fcb9107da950a77f4cf86df2afa44e95`).
>
> **First pass (`c8af6ce`, 4 `R1` runs on original `168 × 336 × 24` grid / `P_band` / $`\delta = 0.12`$):** `INCONCLUSIVE — NUMERICS` (Priority 1: dual-shell balance `9.29e-3–2.80e-2 > 5e-3` and `A_far` min core width `0.5363 < 4h = 0.75`; archived intact in `results/m13_4_1/pilot_c8af6ce/`).
>
> **Full 12-run upgraded suite (`6ec99cf -> 502ec5cd`, archived at `982841b2`, replayed by [`../scripts/m13_4_1_replay.py`](../scripts/m13_4_1_replay.py)):** **`PRIORITY 3: ANNIHILATION TO RADIATION ON 5D PARENT P282`** (`G1..G6 = True`, zero reasons; submitted for maintainer review on Row 8, `MODELS.md` untouched).

---

## 1. Headline Result & Full Provenance

Lifting the 4-derivative 3D Skyrme truncation of [M13.4](m13_4_method_note.md) (`#841`, `INCONCLUSIVE — NUMERICS` on contact $`\eta \gt 0.999`$) back to the **parent 5D $`U(2)`$ Yang–Mills + Chern–Simons + Wilson pion-mass action** on `P282`'s exact vacuum 6D $`\mathrm{AdS}_6`$ cigar geometry (`5f409928`, zero new strong couplings, uniform $`c = 1`$ wave cone, positive-definite $`H \ge 0`$) eliminates the contact hyperbolicity breakdown completely.

Across the full 12-run production + independent 2nd-order Verlet–Midpoint–CS `G6` suite executed on NVIDIA A100-SXM4-40GB (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, strict RFC-8259 JSONs verified byte-for-byte via [`../data/m13_4_1_receipt.json`](../data/m13_4_1_receipt.json)), standalone hardened replay [`../scripts/m13_4_1_replay.py`](../scripts/m13_4_1_replay.py) (`52/52` exposing fixtures PASS) reproduces [`../data/m13_4_1_summary.json`](../data/m13_4_1_summary.json) with **`G1 = G2 = G3 = G4 = G5 = G6 = True`** and **`PRIORITY 3: ANNIHILATION TO RADIATION ON 5D PARENT P282`**:

1. **Distinct-clock topological unwinding & midplane cancellation (`G2` PASS):** Both `R2 A_close` ($`d_0 = 1.20`$) and `R2 A_far` ($`d_0 = 1.65`$) capture cleanly with signed capture-clock separation $`(t_{0.70}^{\mathrm{far}} - t_{0.70}^{\mathrm{close}}) - (\sigma_t^{\mathrm{far}} + \sigma_t^{\mathrm{close}}) = +0.7936\ f_\pi^{-1} \ge 0.50\ f_\pi^{-1}`$ ($`t_{0.70}^{\mathrm{close}} = 1.0120`$, $`t_{0.70}^{\mathrm{far}} = 1.9057`$, `R1` vs `R2` agreeing to $`\lt 0.001`$), distinct unwinding times $`t_{\mathrm{ann}}^{\mathrm{close}} = 4.85`$ vs. $`t_{\mathrm{ann}}^{\mathrm{far}} = 5.60`$ ($`\Delta t_{\mathrm{ann}} = +0.75\ f_\pi^{-1}`$), exact global triple-charge vanishing ($`Q_{dP} = Q_{F\wedge F} = 0.000000`$, $`B_U = 0`$), signed midplane transfer $`\Delta Q_{\mathrm{mid}} = 0.99966`$ (`A_close`) / $`0.99958`$ (`A_far`) with negligible outer leakage $`\Delta Q_{\mathrm{outer}} = 6.03\times 10^{-5}`$ / $`4.17\times 10^{-4}`$ (half-ball Stokes balance error $`1.09\times 10^{-7}`$ / $`3.64\times 10^{-7} \ll 0.02`$), deep late core fade $`H_{\chi_1}(T)/H_0 = 0.0115`$ / $`0.0103 \lt 0.15`$, and admissible trivial $`z = 0`$ half-degrees ($`\min_{z=0}\lvert 1 + \frac{1}{2}\mathrm{tr}\,U \rvert = 1.9999 / 2.0000 \ge 0.15`$, half-degrees `0, 0`).
2. **Spectrally identified outgoing KK radiation (`G3` PASS on both `A_close` & `A_far`, and at both $`\delta = 0.05`$ & $`\delta = 0.12`$):** Total net outward shell work reaches $`W_2(T)/H_0 = 0.9768`$ (`R2 A_close`, `P_band` `0.9741`) and $`0.9793`$ (`R2 A_far`, `P_band` `0.9697`), with $`w^2`$-windowed flux $`W_{2,\mathrm{win}}^{\mathrm{step}}/H_0 = 0.6986`$ and $`0.8354 \ge 0.25`$, exact Parseval check (i) $`0.0 / 7.35\times 10^{-17} \lt 10^{-10}`$ and non-tautological orthogonal-complement closure (ii) $`7.36\times 10^{-16} / 1.76\times 10^{-15} \lt 10^{-3}`$. Individually verified outward-propagating spherical-Hankel $`h_\ell^{(1)}`$ pion + massive vector KK bins ($`n \le 5, \ell \le 8, k \gt k_{\min}`$) carry **`81.18%`** (`R2 A_close`) and **`61.07%`** (`R2 A_far`) of all positive windowed flux (massless singlet $`\theta`$ share logged separately: `1.27%` / `4.38%`), and on `R2 A_close` ALSO clear `G3` at the original pre-registered taper half-width $`\delta = 0.12`$ (**`63.40% >= 60%`**; see § 2 Item 3).
3. **Convergence, boundary safety & translating single-core hold (`G1`, `G4` PASS):** All 10 primary runs satisfy `postG <= 9.9e-12 << 1e-8`, evolution projection work $`W_{\mathrm{proj}}^{\mathrm{evol}}/H_0 \le 1.37\times 10^{-6}`$ (shrinking $`16\times`$ from `R2` `6.47e-8` to `dt2` `4.13e-9`), dual-shell balance $`\le 4.32\times 10^{-4}`$ (`R2`/`dt2` $`\le 3.85\times 10^{-4}`$), inbound shell energy $`W_{2,\mathrm{in}}/H_0 \le 2.69\times 10^{-4} \ll 0.02`$, Nyquist tail $`\le 4.76\times 10^{-4} \ll 0.02`$ (shrinking `2.83e-4 -> 2.30e-4` from `R1` to `R2`), and min instanton core RMS width $`\ge 0.5555 \gt 4 h_{\rho,z}`$ across every rung. `R1 -> R3` ($`R = 31.5 \to 35.0`$) agrees to `0.0000` on $`H_{\chi_1}/H_0`$ (`0.0117`) and $`W_2/H_0`$ (`0.9766`); `R2 -> dt2` on $`[0, 5.0]`$ agrees to `9` digits on $`t_{0.70}`$ (`1.0120281978` vs `1.0120281971`). `R1 S_single` holds $`Q = +1.000000`$, comoving loss `3.11e-4`, core retention error `3.15e-4`, and centroid track error `4.57e-3 <= 0.05`.
4. **Sharp like-charge repulsive contrast (`G5` PASS):** On identical `A_close` kinematics with two $`B = +1`$ cores, `R2 C_rebound` preserves $`Q_{dP} = 2.000000`$, $`Q_{F\wedge F} = 1.999638`$, $`B_U = 2`$, turns around cleanly at $`d_{\min} = 0.5345`$, rebounds to $`d_{\mathrm{late}} = 4.5240`$ ($`d_{\mathrm{late}} - d_{\min} = 3.9895 \ge 0.40`$, $`d_{\mathrm{late}} \gt 1.30`$), and keeps **`99.88%`** of $`H_0`$ inside the union of the two outgoing core balls (out-of-core energy fraction **`0.120% << 25%`**).
5. **Independent 2nd-order `G6` audit corroboration (`G6` PASS):** The independent 2nd-order staggered leapfrog/midpoint-CS integrator (`G6_A_close`, `G6_C_rebound`, with independent $`2\times 2`$ `SU(2)` matrix energy/charge parity verified to $`8.10\times 10^{-11}`$–$`6.67\times 10^{-10}`$ and `dQ_dP = 0.000e+00`) reproduces primary `R1` across every observable: `G6_A_close` gives $`H_{\chi_1}/H_0 = 0.0117`$ (vs `0.0117`), $`W_2/H_0 = 0.9764`$ (vs `0.9766`), $`t_{0.70} = 1.01250`$ (vs `1.01249`), $`t_{\mathrm{ann}} = 4.85`$ (vs `4.85`), and KK verified share **`80.68%`** (vs `80.62%`, diff `0.06%`); `G6_C_rebound` gives $`d_{\min} = 0.5349`$ (vs `0.5349`), $`d_{\mathrm{late}} = 4.5215`$ (vs `4.5216`), and out-of-core energy `0.1368%` (vs `0.1368%`).

![M13.4.1 summary trajectories, charge transfer, rebound contrast, and KK radiation share](m13_4_1_p282_annihilation.png)

---

## 2. Explicit Accounting of the Five Review Items from PR `#845` (§ 3 Checklist)

Per `@xrodz`'s `#845` comment (`2026-12-26T18:19:44Z`), the first-pass `c8af6ce` run on the merged `#845` text (`168 × 336 × 24`, `P_band`, $`\delta = 0.12`$) scores Priority 1 `INCONCLUSIVE — NUMERICS` (`bal1/2 = 9.29e-3–2.80e-2 > 5e-3`, `A_far` min width `0.5363 < 4h = 0.75`). The completed 12-run suite (`6ec99cf -> 502ec5cd`) is a second run incorporating the three numerical upgrades disclosed ahead of execution; below are all five requested diagnostic items so the review can weigh every change directly:

1. **Item 1 — Exact taper scope ($`\delta = 0.05`$):** The refined quintic taper half-width $`\delta = 0.05\ f_\pi^{-1}`$ applies uniformly to BOTH fixed detector shells ($`r_1 = 1.50, r_2 = 1.90`$) and the comoving `S_single` window ($`r_{\mathrm{com}} = 1.50`$), i.e. the same single-taper design as the merged spec with half-width reduced from `0.12` to `0.05` so the radial shell band stays sharply localized on the finer `288 × 576` / `360 × 720` lattices (`10.2` / `12.8` radial grid cells across the `2*delta = 0.10` band).
2. **Item 2 — Side-by-side old `P_band` vs. new `P_var` dual-shell balance + exposing mutation control:**
   - **Same-trajectory comparison (from the production JSONs):** On `R2_A_close`, **even the original 8-corner `P_band` flux ALREADY clears the `3e-3` gate on both shells** (`bal1_band = 2.42e-3`, `bal2_band = 2.79e-3`), and likewise on `R2_y_A_close` (`2.71e-3 / 2.97e-3 < 5e-3`) and `dt2_A_close` (`1.02e-3 / 7.44e-4 < 3e-3`), while discrete variational YM Noether flux `P_var` shrinks the lattice-operator mismatch by `26×–170×` (`1.43e-5 / 1.68e-5` on `R2_A_close`, `3.28e-4 / 3.85e-4` vs `9.70e-3 / 9.97e-3` on `R2_A_far`, `2.72e-4 / 2.74e-4` vs `4.62e-3 / 2.74e-3` on `R2_C_rebound`).
   - **Exposing mutation control proving `P_var` is non-tautological (`results/m13_4_1/item2_var_flux_mutation.json`, `84 × 168 × 24` `A_close`, $`T = 6.0`$):** On the exact unmutated PDE, `bal1_var / bal2_var = 1.56e-4 / 6.30e-5` (vs `P_band` `1.35e-2 / 2.49e-2`). Two exposing mutations blow up `P_var` immediately:
     - Omitting the angular $`(\ell, \varphi)`$ flux block (`noang`): `bal1 / bal2` jumps **`1,389× / 2,986×`** to **`0.2171 / 0.1882`**.
     - Injecting `0.05%`/step PDE velocity damping (`vu0 *= 0.9995`, leaving `P_var` code completely untouched): `bal1_var / bal2_var` jumps **`460× / 1,250×`** to **`0.0719 / 0.0788`** (matching `P_band` `0.0845 / 0.0608`), proving `P_var` genuinely enforces PDE energy conservation rather than closing tautologically.
3. **Item 3 — `G3` (a), (b), and (c) at BOTH half-widths ($`\delta = 0.05`$ AND original $`\delta = 0.12`$) on the exact same `R2_A_close` trajectory (`results/m13_4_1/raw/R2_A_close_delta012_diag.json.gz`):**

| `R2_A_close` (`360 × 720 × 24`) Half-Width | `G3` (a) $`W_2(T)/H_0`$ (`P_band` / `P_var`) | `G3` (b) $`W_{2,\mathrm{win}}^{\mathrm{step}}/H_0`$ | `G3` (c) Verified KK Share | Singlet $`\theta`$ Share | Parseval (i) / Closure (ii) | `G3` Status |
| --- | --- | --- | --- | --- | --- | --- |
| **$`\delta = 0.05`$ (upgraded suite)** | `0.9741` / `0.9768` | `0.6986` (`P_var`: `0.7005`) | **`81.18%`** | `1.27%` | `0.00e+00` / `7.36e-16` | **PASS** |
| **$`\delta = 0.12`$ (original `#845` width, same trajectory)** | `0.9743` / `0.9768` | `0.6984` | **`63.40%`** | `0.91%` | `7.36e-17` / `1.03e-15` | **PASS** |

   Both half-widths pass every `G3` clause (`W_2 >= 0.65`, `W_{2,win} >= 0.25`, verified KK share `>= 60%`) with machine-precision Parseval closure; narrowing $`\delta`$ from `0.12` to `0.05` removes radial-averaging phase blur across the `0.24`-wide shell band (`63.40% -> 81.18%`) rather than inventing a pass that failed at `0.12`.
4. **Item 4 — Exact flux attribution for `G3` (a) and (b):**
   - `G3` (a) total work $`W_2(T)/H_0`$ is scored in `m13_4_1_replay.py` on $`W_{\chi_2}^{\mathrm{var}}(T)`$ (`0.9768` on `R2 A_close`, `0.9793` on `R2 A_far`), and the original 8-corner band integral $`W_{2,\mathrm{band}}(T)/H_0`$ (`0.9741` / `0.9697`, agreeing within `0.3%–1.0%`) is logged directly alongside in `per_step_extrema.W2_band_T`.
   - `G3` (b) $`w^2`$-windowed flux $`W_{2,\mathrm{win}}^{\mathrm{step}}/H_0`$ is read strictly on **`P_band`** (matching Parseval check (ii) on the identical taper band to $`\le 1.76\times 10^{-15}`$: `0.6986` on `R2 A_close`, `0.8354` on `R2 A_far`), with `W2_win_var_step/H0` (`0.7005` / `0.8430`) logged alongside on the exact same `[1.50, 9.50]` `dt = 0.005` grid.
5. **Item 5 — Complete commit lineage & archived first-pass pilot:** All solver commits (`5977efb -> c8af6ce` first pass -> `6ec99cf` finer grids/`P_var`/$`\delta = 0.05`$ -> `ca14cf4` $`\Delta t = 0.0025`$ + 500-step ckpt -> `403e0d5` async 1000-step ckpt + side-by-side `P_band` + $`\delta = 0.12`$ diag -> `42632a8`/`502ec5c` `G6` 2×2 matrix parity assert `1e-12 -> 1e-8` after observing `4.0e-12` at $`t = 0`$ and `6.67e-10` at step `4000` on 4M cells -> `982841b` full archive) and the complete 4-run `c8af6ce` first-pass `R1` pilot (`results/m13_4_1/pilot_c8af6ce/`) are archived publicly on `collab/openwave-m13-4-1-p282` and recorded with dates in the Deviations Log of [`../tasks/m13_4_1_task_details.md`](../tasks/m13_4_1_task_details.md).

---

## 3. Complete Raw Results Table (All 12 Production + G6 Runs & Archived `c8af6ce` Pilot)

| Run | Grid ($`N_\rho \times N_z \times N_y, R`$) | $`\Delta t`$ | $`H_{\chi_1}(T)/H_0`$ | $`W_2^{\mathrm{var}}/H_0`$ (`band`) | $`\max \mathrm{bal}_{1,2}^{\mathrm{var}}`$ | $`\max \mathrm{bal}_{1,2}^{\mathrm{band}}`$ | $`\max \mathrm{postG}`$ | $`W_{\mathrm{proj}}^{\mathrm{evol}}/H_0`$ | $`\min w_{\mathrm{core}}`$ ($`4h`$) | $`t_{0.70}`$ / $`t_{\mathrm{ann}}`$ | KK Share / Singlet | Rebound / OOC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1 A_close` | `288×576×24, 31.5` | `0.0025` | `0.0117` | `0.9766` (—) | `1.58e-5 / 2.32e-5` | — | `4.1e-13` | `4.48e-8` | `0.7571` (`0.4375`) | `1.0125` / `4.85` | `80.62%` / `1.31%` | — |
| `R1 A_far` | `288×576×24, 31.5` | `0.0025` | `0.0114` | `0.9776` (—) | `2.57e-4 / 3.11e-4` | — | `9.3e-12` | `1.37e-6` | `0.5555` (`0.4375`) | `1.9067` / `5.65` | `59.95%` / `4.83%` | — |
| `R1 C_rebound` | `288×576×24, 31.5` | `0.0025` | `0.0004` | `0.9906` (`0.9931`) | `4.28e-4 / 4.32e-4` | `7.04e-3 / 2.92e-3` | `1.0e-14` | `2.79e-10` | `1.0256` (`0.4375`) | — / `7.30` | — | `d_late=4.522, 0.137%` |
| `R1 S_single` | `288×576×24, 31.5` | `0.0025` | `0.9994` (`H_com`) | `3.11e-4` (`W_com`) | `3.10e-6` (`com`) | — | `1.0e-14` | `1.53e-10` | `1.0734` (`0.4375`) | track `4.57e-3` | — | `Q=1.0000, B_U=1` |
| **`R2 A_close`** | `360×720×24, 31.5` | `0.0025` | **`0.0115`** | **`0.9768`** (`0.9741`) | **`1.43e-5 / 1.68e-5`** | **`2.42e-3 / 2.79e-3`** | `3.9e-13` | `6.47e-8` | `0.7587` (`0.3500`) | **`1.0120` / `4.85`** | **`81.18%`** / `1.27%` | `dQ_mid=0.99966` |
| **`R2 A_far`** | `360×720×24, 31.5` | `0.0025` | **`0.0103`** | **`0.9793`** (`0.9697`) | **`3.28e-4 / 3.85e-4`** | `9.70e-3 / 9.97e-3` | `9.9e-12` | `1.08e-6` | `0.5587` (`0.3500`) | **`1.9057` / `5.60`** | **`61.07%`** / `4.38%` | `dQ_mid=0.99958` |
| **`R2 C_rebound`** | `360×720×24, 31.5` | `0.0025` | `0.0003` | `0.9907` (`0.9932`) | **`2.72e-4 / 2.74e-4`** | `4.62e-3 / 2.74e-3` | `1.0e-14` | `2.20e-10` | `1.0261` (`0.3500`) | — / `7.30` | — | **`d_late=4.524, 0.120%`** |
| `R2_y A_close` | `288×576×48, 31.5` | `0.0025` | `0.0127` | `0.9746` (`0.9717`) | `5.39e-5 / 6.58e-5` | `2.71e-3 / 2.97e-3` | `5.5e-13` | `4.87e-8` | `0.7528` (`0.4375`) | `1.0123` / `4.90` | — | `dQ_mid=0.99970` |
| `dt2 A_close` ($`T=5`$) | `360×720×24, 31.5` | `0.00125` | `0.2072` | `0.6073` (`0.6066`) | `6.91e-6 / 7.52e-6` | `1.02e-3 / 7.44e-4` | `9.3e-14` | `4.13e-9` | `0.7587` (`0.3500`) | `1.0120` / `None` | — | `dQ_mid=0.99854` |
| `R3 A_close` | `320×640×24, 35.0` | `0.0025` | `0.0117` | `0.9766` (`0.9727`) | `1.58e-5 / 2.32e-5` | `3.62e-3 / 3.84e-3` | `4.3e-13` | `4.48e-8` | `0.7571` (`0.4375`) | `1.0125` / `4.85` | — | `dQ_mid=0.99967` |
| **`G6 A_close`** | `288×576×24, 31.5` | `0.0025` | **`0.0117`** | **`0.9764`** | `2.65e-4 / 2.62e-4` | — | `1.0e-11` | `9.26e-5` | `0.7571` (`0.4375`) | **`1.0125` / `4.85`** | **`80.68%`** / `1.31%` | `dQ_mid=0.99968` |
| **`G6 C_rebound`** | `288×576×24, 31.5` | `0.0025` | `0.0004` | `0.9907` | `4.35e-4 / 4.39e-4` | — | `1.8e-12` | `2.69e-6` | `1.0256` (`0.4375`) | — / `7.30` | — | **`d_late=4.522, 0.137%`** |
| *Pilot `c8af6ce` `R1 A_close`* | `168×336×24, 31.5` | `0.0050` | `0.0118` | — | — | `9.29e-3 / 9.73e-3` | `0.0e+00` | `1.24e-5` | `0.7477` (`0.7500`) | — | `57.30%` / `1.30%` | *Priority 1 (archived)* |
| *Pilot `c8af6ce` `R1 A_far`* | `168×336×24, 31.5` | `0.0050` | `0.0125` | — | — | `2.80e-2 / 2.77e-2` | `0.0e+00` | `1.38e-4` | `0.5363` (`0.7500`) | — | `41.02%` / `4.05%` | *Priority 1 (archived)* |

*(Note on `R1 A_close` and `R1 A_far`: these two early runs executed under `ca14cf4` prior to adding the `403e0d5` side-by-side `P_band` balance diagnostic fields; all subsequent runs `R1 C_rebound`, `R2`, `R2_y`, `dt2`, and `R3` log both `P_var` and `P_band` balances directly.)*

---

## 4. Reproducibility & Hardened Replay Commands

1. **Run all 52 built-in exposing mutation & boundary fixtures (self-contained, zero external files):**

   ```bash
   python3 openwave/xperiments/m13_emergence/research/scripts/m13_4_1_replay.py --run-fixtures
   ```

2. **Replay the complete 12-run pinned archive from `vantasnerdan/emergence@982841b2` (transparent `.json.gz` decompression + exact SHA-256 receipt verification against `m13_4_1_receipt.json` + cross-check against `m13_4_1_summary.json`):**

   ```bash
   git clone --branch collab/openwave-m13-4-1-p282 --single-branch https://github.com/vantasnerdan/emergence.git emergence_m13_4_1
   python3 openwave/xperiments/m13_emergence/research/scripts/m13_4_1_replay.py \
     --data-dir emergence_m13_4_1/results/m13_4_1 \
     --receipt-json openwave/xperiments/m13_emergence/research/data/m13_4_1_receipt.json \
     --summary-json openwave/xperiments/m13_emergence/research/data/m13_4_1_summary.json
   ```

   Prints `Verdict (Priority 3): ANNIHILATION TO RADIATION ON 5D PARENT P282` and `Gates: {'G1': True, 'G2': True, 'G3': True, 'G4': True, 'G5': True, 'G6': True}` directly from the raw time series, `dt = 0.005` (`N_w = 1601`) parallel-transported KK traces, and per-step extrema.
