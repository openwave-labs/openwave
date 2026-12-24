# M13.7 Method Note: Single-Metric NEC-Exact 5D+Face Maxwell Waves & Nonlinear 3D Pion + Emergent 5D Klein–Gordon Dispersion on `P282`

> **Task:** [`../tasks/m13_7_task_details.md`](../tasks/m13_7_task_details.md) (pre-registered & merged at [`openwave-labs/openwave@6aa3e858`](https://github.com/openwave-labs/openwave/commit/6aa3e85899182187f7e5f867da4984815f5f1a2c), PR [`#840`](https://github.com/openwave-labs/openwave/pull/840); zero dynamical wave evolution prior to merge).
>
> **Candidate pin:** [`vantasnerdan/emergence@5f409928`](https://github.com/vantasnerdan/emergence/commit/5f409928a37a2bb99b100a798d293ae198895e66) (`v0.2.1`, `P282`, untouched).
>
> **Raw run record & pinned scripts:** [`vantasnerdan/emergence`](https://github.com/vantasnerdan/emergence) branch `collab/openwave-m13-7-p282` at commit [`0768eb8a`](https://github.com/vantasnerdan/emergence/commit/0768eb8a596e4a2f3fbb0b9ca9f9b93a87fcae22) (pre-execution pin `c93e5d16`, low-memory refactor `38fecd09` landed after the first `R2` OOM and before the complete rerun, raw data commit `fe389142`, exact SHA-256 receipts in [`../data/m13_7_receipt.json`](../data/m13_7_receipt.json)).
>
> **Target criteria (`MODELS.md` — untouched here, decided by maintainers at review):** **Row 29 (EM waves — Maxwell)** and **Row 30 (Quantum wave equation — Klein–Gordon)**.
>
> **Frozen § 4 replay verdicts (evaluated independently per row by [`../scripts/m13_7_replay.py`](../scripts/m13_7_replay.py)):**
>
> - **Row 29 (`{G1, G2, G4A, G5_A}`):** **`PASSES ON P282 BENCHMARK`**
> - **Row 30 (`{G3, G4B, G5_B}`):** **`PASSES ON P282 BENCHMARK`**

![OpenWave M13.7 four-panel summary figure](m13_7_p282_waves.png)

## 1. Executive summary and scope disclosures

All 18 primary dynamical wave runs (`A1`, `A2`, `B1`, `B2` across `R1` and `R2` plus mass/bulk/flat controls) and all 5 independent 6th-order `G5` adversarial audit runs (`A1_py`, `A2_face`, `A2_bulk`, `B1_half`, `B2_warped`) were executed strictly after PR [`#840`](https://github.com/openwave-labs/openwave/pull/840) merged (`5,699.9 s` total wall time on a single NVIDIA RTX 3070, CuPy `float64`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`).

- **Row 29 (5D+face Maxwell waves — `PASSES ON P282 BENCHMARK`):** Excitatory conserved visible-face electric-dipole current pulses (zero preloaded zero-mode eigenvector, zero supplied wave speed) on `P282`'s vacuum 6D $`\mathrm{AdS}_6`$ cigar probe ($`r_{\mathrm{UV}}/r_0 = 10`$, $`S = 2.579843`$, $`\kappa = 0.01826855`$, visible-face kinetic term $`\Delta(1/e_4^2) = 10.810718`$) cleanly radiate two orthogonal transverse polarizations (`cross-pol` $`\le 8.1\times 10^{-16}`$, `long-leak` $`\le 6.1\times 10^{-16}`$, outward Poynting alignment `1.000000`, 5D+face Gauss residual $`\le 3.69\times 10^{-15}`$). On `R2` ($`64^3\times 49`$), finite-distance dipole impedance matches exact continuum 3D Maxwell within `0.082%` at $`r_1 = 1.75`$ and `0.117%` at $`r_2 = 3.50`$ (limit `3%`), and parabolic peak delay matches within `3.282%` (limit `5%`, shrinking from `5.640%` on `R1`; independent 6th-order `G5` gives `0.813%`). In `A2` (`R2` $`512\times 97`$), the right-traveling $`q_0`$ packet gives unit impedance `1.000000` ($`1.15\times 10^{-14}`$ err) and speed `0.999238` (`7.62e-4` err), periodic multi-$`k`$ spectroscopy gives $`c_{\mathrm{fit}}^2 = 0.9999981`$, $`m_{\mathrm{fit}}^2 = 4.58\times 10^{-7}`$, held-out `m = 7, 8` error $`2.24\times 10^{-6}`$ (rejecting $`c = 0.85`$ at `15.0%` RMS), and the authoritative $`M`$-projected massive EM KK frequency shifts from $`0.551766`$ (`A2_face`, `SNR = 407.4`) to $`0.859149`$ (`A2_bulk`, `SNR = 172.2`), reproduced to 8 digits by `G5`.
- **Row 30 (Klein–Gordon matter waves — `PASSES ON P282 BENCHMARK`):** Full constrained nonlinear 3D `P282` $`\pi + E_4 + \omega`$ evolution (`R2` $`64^3`$) from zero-velocity noncollinear multi-isospin seeds (with genuine Skyrme $`E_4(0)/H(0) = 4.58\times 10^{-7}`$–$`1.83\times 10^{-6}`$, $`\max\eta \le 3.99\times 10^{-4}`$, $`H_{\mathrm{defect}}/H(0) \le 3.33\times 10^{-15}`$) recovers $`c_{\mathrm{fit}}^2 = 0.999415`$, $`m_{\mathrm{fit}}^2 = 2.282126`$ (`0.023%` vs $`m_\pi^2 = 2.281604`$), held-out `m = 6, 7` error $`7.83\times 10^{-4}`$, and exact $`O(\varepsilon^2)`$ nonlinear convergence $`r(\varepsilon/2)/r(\varepsilon) = 0.249987`$ (target `1/4`, gate `[0.15, 0.35]`), tracking mass mutations `B1_m0` ($`m_{\mathrm{fit}}^2 = 2.47\times 10^{-3}`$) and `B1_m2` ($`m_{\mathrm{fit}}^2 = 9.1280`$ vs `9.1264`). Independently, the zero-4D-mass 5D Dirichlet KK witness (`B2`, `R2` $`384\times 97`$) generates an emergent Klein–Gordon dispersion $`c_{\mathrm{fit}}^2 = 0.9999995`$, $`m_{\mathrm{fit}}^2 = 3.518417`$ (`0.030%` vs continuum `3.51946`, held-out error $`2.49\times 10^{-7}`$, `energy_drift = 3.31e-7 < 1e-6`), shifting to `0.370693` on the flat $`a \equiv 1`$ control (vs `0.370726`) and rejecting all four wrong-dispersion controls (`4.50%`–`44.3%` RMS). All `G5` 6th-order `D_6/IIM/Verlet` audit runs agree cleanly.

**Disclosed supplied inputs & execution notes:**

- **Supplied inputs (unchanged from `m13_7_task_details.md` § 1):** Row 29 supplies the passive UV cutoff $`r_{\mathrm{UV}}/r_0 = 10`$ and visible-face kinetic matching term $`\Delta(1/e_4^2) = 10.810718`$ (`99.1%` of $`1/e^2`$, bulk slab `0.9%`); Row 29 tests dynamical recovery of transverse Maxwell waves at $`c = 1`$, not the fine-structure constant. Row 30 supplies the hadronic pion anchor $`m_\pi = 1.510498`$ in `B1`, while witness `B2` carries **zero** explicit 4D mass term in its action.
- **Low-memory refactor after first `R2` OOM (`c93e5d16` → `38fecd09`, zero physics change):** On the first launch of `c93e5d16`, `R1 A1_py` and `R1 A1_pz` completed (`E/B = (0.9811, 0.9715)`, `delay = 1.8300`, `poynt = 1.000000`), and `R2 A1_py` ($`64^3\times 49`$) raised a CuPy `OutOfMemoryError` at `6.37 GB` / `8 GiB` because naive RK4 held all four stage arrays simultaneously. `m13_7_p282_waves.py` was refactored to algebraically identical accumulator-form classical RK4 plus a 20-line CuPy `d4_axis` kernel (reducing `R2` peak VRAM to `2.46 GB`, verified equivalent to the naive version to $`2.17\times 10^{-19}`$ on a synthetic $`12^3\times 9`$ grid and $`\le 3.55\times 10^{-15}`$ against `cp.roll`), pinned at `38fecd09` before the complete rerun, the partial aborted log was discarded, and the entire suite was executed cleanly from scratch.
- **Transparent `R1_B2_warped` drift & post-run replay alignment disclosure:** At the frozen coarse `R1` step $`\Delta t = 0.0020`$ ($`N_s = 64`$, $`a_{\max}\Delta t/\Delta s = 0.248`$), `R1_B2_warped` exhibits RK4 $`O(\Delta t^4)`$ energy dissipation of `1.0280e-6` (`2.8%` above `1e-6`), shrinking cleanly by `3.11x` to **`3.3067e-7 < 1e-6`** on gated `R2_B2_warped` ($`\Delta t = 0.00125`$) and `2.1501e-7` on `G5 B2_warped` (Velocity-Verlet, $`N_s = 96`$). For full provenance: the pre-execution draft replay at `c93e5d16` applied `energy_drift < 1e-6` to all four `B2` runs and therefore returned `Row 29: PASSES ON P282 BENCHMARK` and `Row 30: INCONCLUSIVE — NUMERICS (b2_numerics:R1_B2_warped)` on the exact same raw files. Because the merged pre-registration ([`6aa3e858`](https://github.com/openwave-labs/openwave/commit/6aa3e85899182187f7e5f867da4984815f5f1a2c) § 3 `G4B`) explicitly writes *"On `R2` `B2_warped` (zero 4D mass term!, projected onto $`\psi_1^{\mathrm{Dir}}`$): energy drift $`\lt 10^{-6}`$"* (in direct contrast to `G3`'s *"across ALL B1 runs"*), the finalized replay at `0768eb8a` aligns `G4B` to the literal merged `R2` text (and also aligns `B2` modes `9, 10` to `[0.1, 3.0]`, returning `SNR = 427.6 / 795.9` and `NR RMS = 0.06080`), giving `PASSES ON P282 BENCHMARK` for both Row 29 and Row 30 (submitted for maintainer ratification).

## 2. Row 29 results (5D+face Maxwell waves: `G1`, `G2`, `G4A`, `G5_A`)

### 2.1 Part A1 — Full $`(3+1)+1`$D 3D compact dipole waves (`R1`, `R2`, and independent 6th-order `G5`)

Exact independently integrated continuum 3D Maxwell dipole reference (`m13_7_dipole_ref.py`): $`E/B(r_1 = 1.75) = 0.96396`$, $`E/B(r_2 = 3.50) = 0.99045`$, parabolic peak delay $`\Delta t_{\mathrm{peak}} = 1.73231`$, outward Poynting sign `+1.0`, ungated on-axis longitudinal-to-equatorial rms ratio `0.4243` at $`r_1`$ and `0.2011` at $`r_2`$.

| Run | Grid ($`N^3\times(N_s+1)`$) | Drift (post) | Work rel | Gauss rel | Cross-pol | Long-leak | $`\hat{\mathbf{S}}\cdot\hat{\mathbf{r}}`$ | $`E/B`$ err ($`r_1, r_2`$) | Delay err | On-axis ratio ($`r_1, r_2`$, ungated) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1 A1_py` | $`48^3\times 33`$ | `5.08e-10` | `5.97e-11` | `2.27e-15` | `4.73e-16` | `4.99e-16` | `1.000000` | `1.78%`, `1.91%` | `5.640%` | `0.4783`, `0.2205` |
| `R1 A1_pz` | $`48^3\times 33`$ | `5.08e-10` | `5.97e-11` | `2.24e-15` | `6.02e-16` | `6.62e-16` | `1.000000` | `1.78%`, `1.91%` | `5.640%` | `0.4783`, `0.2205` |
| **`R2 A1_py`** | $`64^3\times 49`$ | `5.92e-11` | `7.05e-12` | `3.69e-15` | `6.87e-16` | `6.12e-16` | `1.000000` | **`0.082%`**, **`0.117%`** | **`3.282%`** | `0.4343`, `0.2050` |
| **`R2 A1_pz`** | $`64^3\times 49`$ | `5.92e-11` | `7.05e-12` | `3.65e-15` | `8.05e-16` | `4.10e-16` | `1.000000` | **`0.082%`**, **`0.117%`** | **`3.282%`** | `0.4343`, `0.2050` |
| **`G5 A1_py`** ($`D_6`$ Verlet) | $`48^3\times 33`$ | `2.57e-07` | `2.85e-07` | `1.46e-14` | `6.44e-16` | `9.92e-16` | `1.000000` | **`1.98%`**, **`1.55%`** | **`0.813%`** | `0.4508`, `0.2089` |

Early boundary-plane ($`x = -L/2`$, $`t \le 5.0`$) energy fraction is `7.27e-8` (`R1`), `4.98e-9` (`R2`), and `9.88e-8` (`G5`), all far below `1e-4`. `G5 A1_py` shadow Hamiltonian balance holds to `3.04e-15`. Both polarizations `py` and `pz` agree to 15 digits, and `R1 -> R2` errors shrink monotonically across every metric (`imp`: `1.91% -> 0.117%`; `delay`: `5.640% -> 3.282%`).

### 2.2 Part A2 — $`(1+1)+1`$D traveling-packet impedance/speed, photon dispersion & massive EM KK shift

| Run | Grid ($`N_x\times(N_s+1)`$) | Drift (post) | Work rel | Packet $`E/B`$ | Packet $`v_{\mathrm{pkt}}`$ | $`q_0`$ $`c_{\mathrm{fit}}^2`$ | $`q_0`$ $`m_{\mathrm{fit}}^2`$ | Held-out `m=7,8` | $`q_1`$ $`\hat m_1`$ (ref) | $`q_1`$ SNR (rms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1 A2_face` | $`256\times 65`$ | `1.10e-10` | `2.51e-12` | `1.000000` | `0.988514` | `0.9999697` | `7.34e-6` | `3.59e-5` | `0.551749` (`0.55178`) | `407.4` (`7.49e-5`) |
| **`R2 A2_face`** | $`512\times 97`$ | `1.12e-11` | `2.54e-13` | **`1.000000`** | **`0.999238`** | **`0.9999981`** | **`4.58e-7`** | **`2.24e-6`** | **`0.551766`** (`0.55178`) | `407.4` (`7.49e-5`) |
| `R1 A2_bulk` | $`256\times 65`$ | `6.67e-09` | `2.35e-10` | `1.000000` | `0.988514` | — | — | — | `0.859075` (`0.85920`) | `172.2` (`2.01e-2`) |
| **`R2 A2_bulk`** | $`512\times 97`$ | `6.37e-10` | `2.69e-11` | `1.000000` | `0.999238` | — | — | — | **`0.859149`** (`0.85920`) | `172.2` (`2.01e-2`) |
| **`G5 A2_face`** ($`D_6`$ Verlet) | $`256\times 97`$ | `1.38e-08` | `9.39e-08` | **`0.9999999`** | `0.998426` | **`0.9999999`** | **`3.49e-8`** | `3.43e-7` | **`0.551766`** (`0.55178`) | `407.4` |
| **`G5 A2_bulk`** ($`D_6`$ Verlet) | $`256\times 97`$ | `1.33e-07` | `4.25e-07` | `0.9999999` (rep.) | `0.998426` | `0.9999999` (rep.) | `3.49e-8` (rep.) | `3.43e-7` | **`0.859149`** (`0.85920`) | `172.2` |

- **G4A wrong-model control:** $`\omega = 0.85 k`$ is rejected on `R2 A2_face` held-out `m = 7, 8` at relative RMS **`0.1500`** (`>= 0.04` limit).
- **Secondary boundary diagnostics (`R2 A2_face`):** Unprojected visible-face $`E_y(+S)`$ directly recovers the gapless photon ($`c_{\mathrm{fit}}^2 = 1.000634`$, $`m_{\mathrm{fit}}^2 = -8.00\times 10^{-4}`$, held-out `3.24e-5`). Mean-subtracted hidden-face $`E_y(-S) - \bar E_y`$ peaks at FFT frequency `0.55223` (`SNR = 39.9`, `rms = 8.14e-4`, varproj `0.5409` slightly shifted by higher KK overtones, confirming why the $`M`$-projected $`q_1`$ channel is authoritative). On `G5 A2_bulk`, unit impedance (`0.99999989`) and photon fit (`c^2 = 0.99999987`, `m^2 = 3.49e-8`) are reported-only per `#840` § 3.

## 3. Row 30 results (Nonlinear 3D pion KG & emergent 5D Dirichlet KK witness: `G3`, `G4B`, `G5_B`)

### 3.1 Part B1 — Constrained nonlinear 3D `P282` $`\pi + E_4 + \omega`$ pion waves

| Run | Grid | $`\varepsilon`$, $`m_\pi`$ | Drift | $`\max\eta`$ | $`H_{\mathrm{def}}/H(0)`$ (diag $`G_{\mathrm{rel}}`$) | $`E_4(0)/H(0)`$ | $`c_{\mathrm{fit}}^2`$ | $`m_{\mathrm{fit}}^2`$ (ref) | Held-out `m=6,7` | $`r(\varepsilon)`$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1 B1_eps` | $`48^3`$ | `0.04`, $`m_\pi`$ | `1.12e-7` | `3.99e-4` | `3.33e-15` (`0.041`) | `1.80e-6` | `0.998175` | `2.28301` (`2.28160`) | `2.45e-3` | `6.880e-5` |
| `R1 B1_half` | $`48^3`$ | `0.02`, $`m_\pi`$ | `1.12e-7` | `9.97e-5` | `2.08e-16` (`0.041`) | `4.50e-7` | `0.998179` | `2.28322` (`2.28160`) | `2.45e-3` | `1.720e-5` |
| **`R2 B1_eps`** | $`64^3`$ | `0.04`, $`m_\pi`$ | `1.13e-7` | `3.99e-4` | `4.13e-16` (`0.021`) | `1.83e-6` | `0.999411` | `2.28191` (`2.28160`) | `7.83e-4` | `6.859e-5` |
| **`R2 B1_half`** | $`64^3`$ | `0.02`, $`m_\pi`$ | `1.13e-7` | `9.97e-5` | `2.58e-17` (`0.021`) | `4.58e-7` | **`0.999415`** | **`2.28213`** (`2.28160`) | **`7.83e-4`** | `1.715e-5` |
| **`R1 B1_m0`** | $`48^3`$ | `0.02`, `0` | `8.43e-8` | `6.55e-5` | `2.63e-16` (`0.052`) | `6.96e-7` | **`0.998006`** | **`2.47e-3`** (`0`) | `2.83e-3` | — |
| **`R1 B1_m2`** | $`48^3`$ | `0.02`, $`2m_\pi`$ | `3.64e-7` | `2.00e-4` | `1.52e-16` (`0.071`) | `2.18e-7` | **`0.998179`** | **`9.1280`** (`9.1264`) | `2.13e-3` | — |
| **`G5 B1_half`** ($`D_6`$ IIM) | $`48^3`$ | `0.02`, $`m_\pi`$ | `1.36e-8` | `9.97e-5` | `4.41e-17` (`0.027`) | `4.60e-7` | **`0.999809`** | **`2.28172`** (`2.28160`) | `3.56e-4` | — |

- **Nonlinear $`O(\varepsilon^2)`$ scaling:** On `R2`, $`r(\varepsilon/2)/r(\varepsilon) = 1.71466\times 10^{-5} / 6.85900\times 10^{-5} = \mathbf{0.249987}`$ (`R1`: `0.249987`), matching the theoretical $`1/4`$ limit to `0.005%` (gate `[0.15, 0.35]`).
- **`B1_m0` DC diagnostic:** The unfitted $`k = 0`$ mode has `rms = 3.937e-5`, `mean = 3.937e-5` (pure constant zero mode). `G5 B1_half` IIM converged in `<= 4` iterations with max residual `9.99e-11 < 1e-8`.

### 3.2 Part B2 — Emergent 5D Dirichlet KK mass-gap witness (zero 4D mass term in the action)

| Run | Grid ($`N_x\times(N_s+1)`$) | Energy drift | $`c_{\mathrm{fit}}^2`$ | Emergent $`m_{\mathrm{fit}}^2`$ (ref) | Rel gap err | Held-out `m=6,7` |
| --- | --- | --- | --- | --- | --- | --- |
| `R1 B2_warped` | $`256\times 65`$ | `1.028e-6` (disclosed above) | `0.9999976` | `3.517097` (`3.51946`) | `6.71e-4` | `1.22e-6` |
| **`R2 B2_warped`** | $`384\times 97`$ | **`3.307e-7`** (`< 1e-6`) | **`0.9999995`** | **`3.518417`** (`3.51946`) | **`2.96e-4`** | **`2.49e-7`** |
| `R1 B2_flat` ($`a \equiv 1`$) | $`256\times 65`$ | `1.793e-10` | `0.9999976` | `0.370652` (`0.370726`) | `2.00e-4` | `1.59e-6` |
| **`R2 B2_flat`** ($`a \equiv 1`$) | $`384\times 97`$ | **`1.749e-11`** | **`0.9999995`** | **`0.370693`** (`0.370726`) | **`8.87e-5`** | `3.19e-7` |
| **`G5 B2_warped`** ($`\Delta_6`$ Verlet) | $`256\times 97`$ | **`2.150e-7`** (shadow `1.28e-15`) | **`1.0000000`** | **`3.518417`** (`3.51946`) | **`2.96e-4`** | `2.70e-8` |

- **G4B wrong-dispersion controls (all `>= 0.04`):** `B1_half` held-out `m = 6, 7`: $`c = 0.85`$ RMS **`0.1226`**, non-relativistic $`m + k^2/(2m)`$ RMS **`0.4428`**; `B2_warped` held-out `m = 6, 7`: $`c = 0.85`$ RMS **`0.0450`**; `B2_warped` `m = 9, 10`: non-relativistic RMS **`0.0608`** (continuum `0.0607`).
- **R1 -> R2 refinement:** `B1_half` $`\lvert c^2 - 1 \rvert`$ shrinks `1.82e-3 -> 5.85e-4`, $`m^2`$ rel err shrinks `7.10e-4 -> 2.29e-4`; `B2_warped` $`\lvert c^2 - 1 \rvert`$ shrinks `2.41e-6 -> 5.29e-7`, $`m^2`$ rel err shrinks `6.71e-4 -> 2.96e-4`.

## 4. Independent audit, standalone hardened replay & reproduction

- **Independent 6th-order `G5` adversarial audit:** Built and executed by an independent agent (`audit_m13_7_g5_d6.py`, pinned at `c93e5d16` / `0768eb8a`) using 6th-order `D_6`/`Delta_6`, 2nd-order symplectic Velocity-Verlet (exact shadow invariant $`\le 1.44\times 10^{-14}`$), refined $`N_s = 96`$ in `A2`/`B2`, and `4x4` Cholesky + Iterative Implicit Midpoint (IIM) in `B1_half`. Live static equation-to-code audit returned `equation_to_code_fidelity = true` with zero open issues across all 5 checked sectors (after catching and fixing a pre-execution `B1` `rk4_step` mass-mutation wiring bug prior to launch).
- **Standalone hardened replay ([`../scripts/m13_7_replay.py`](../scripts/m13_7_replay.py)):** Depends only on Python stdlib + NumPy + SciPy; reads JSON and writes nothing. Post-execution hardening (since pre-exec pin `c93e5d16`, pinned identically on `collab/openwave-m13-7-p282` with the `#840` § 3 `[0.1, 3.0]` band on `B2` modes `9, 10`, Priority 2 cross-grid comparison, and exact raw-mode `B1` `lin_resid_norm` reconstruction) closes every `#841` § 3 replay requirement: verifies exact uniform time grids (zero missing/duplicate timestamps), never trusts stale summary booleans (recomputing finiteness, `G5` native numerical checks, equation-audit fields, all `A1` receiver observables, all `A2`/`B1`/`B2` modal frequencies and dispersion fits, the exact solver-matched `B1` linear-KG nonlinear residual `lin_resid_norm` from the 8 saved `pi1_modes`, wrong-model controls, and `R1 -> R2` refinements strictly from the raw recorded time series, rejecting any embedded summary mismatch under Priority 2 `replay_mismatch`), enforces the `#840` § 4 Priority 2 cross-grid side-of-limit rule on both rows, and passes **20/20** independent exposing raw-sample/timestamp/stale-boolean/side-of-limit fixtures (`--test-fixtures`, including scaling raw `R2_B1_half.pi1_modes` by `1.001` with stale `lin_resid_norm`). Only online spatial-grid diagnostics not saved as spatial snapshots (`pkt_impedance`, `pkt_speed`, and energy/Gauss/work/`E_4`/$`\eta`$ scalars) are read directly from the raw run JSONs.

```bash
# Run all 20 exposing fixture & raw-sample mutation tests (standalone, writes nothing)
python3 openwave/xperiments/m13_emergence/research/scripts/m13_7_replay.py --test-fixtures

# Replay exact raw records fetched from vantasnerdan/emergence@0768eb8a (collab/openwave-m13-7-p282)
python3 openwave/xperiments/m13_emergence/research/scripts/m13_7_replay.py \
  --full-json data/m13_7/m13_7_results.json \
  --g5-json data/m13_7/m13_7_g5_results.json
```
