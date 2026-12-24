# M13.4 Method Note: 3D Pair Annihilation ($`B = +1 / -1`$) vs. Repulsive Rebound ($`B = +1 / +1`$) on `P282` (`v0.2.1`)

> Task specification: [`../tasks/m13_4_task_details.md`](../tasks/m13_4_task_details.md) (pre-registered & merged at `openwave-labs/openwave@32264648`, PR [#835](https://github.com/openwave-labs/openwave/pull/835)). Target criterion: [`MODELS.md`](../../../../../MODELS.md) **Row 8 (Antimatter + annihilation)** on active candidate pin `vantasnerdan/emergence@v0.2.1` (`5f409928a37a2bb99b100a798d293ae198895e66`, `P282`). Full raw run records & solvers pinned on `vantasnerdan/emergence` branch `collab/openwave-m13-4-p282` (`7c7777444d08ebf1fb6efd525173a576cabce24c`).
>
> **Registered § 5 Verdict: `INCONCLUSIVE — NUMERICS`** (no `MODELS.md` cell moves; exact cause and every raw observable reported below).

---

## 1. Headline Verdict & Exact Trigger

Executing the full pre-registered 13-run 3D GPU + independent 6th-order `D_6/IIM` adversarial audit suite (`14,897.0 s` total on NVIDIA RTX 3070, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, strict RFC-8259 JSONs) and replaying all four raw JSONs directly through [`../scripts/m13_4_replay.py`](../scripts/m13_4_replay.py) yields the exact frozen § 5 Priority 1 verdict:

> **`INCONCLUSIVE — NUMERICS`**

**Exact pre-registered G2 admissibility triggers (no physics claim made under § 5):**

1. **All-direction sufficient Skyrme hyperbolicity bound $`\eta \le 0.999`$ crossed during contact unwinding on every annihilation arm:** On every $`B = +1/-1`$ run (`R1`/`R2`/`R3`/`dt1`/`dt2`/`G6` `A_headon` and non-blocking `R1`/`R2`/`G6` `A_gentle`), the sufficient all-direction hyperbolicity invariant $`\eta = \min_b(\lvert b \rvert^2 + \kappa_4 \lvert v_T + X b \rvert^2)`$ crossed `0.999` during rapid topological unwinding (first flagged step times $`t = \mathrm{step}\cdot\Delta t = 2.0083\text{--}2.0125`$ on `A_headon`, $`2.0042`$ on `dt2`, $`2.0083\text{--}2.0250`$ on `A_gentle`, logged at step completion rather than exact substage time, so no tight causal ordering against interpolated $`t_{\mathrm{ann}}`$ is asserted) at a cell immediately adjacent to the collision origin ($`\lvert x \rvert = \lvert y \rvert = \lvert z \rvert = h/2`$), peaking at $`\max\eta = 3.618`$ on `R2 A_headon` ($`3.559`$ at $`\Delta t/2`$, $`4.955`$ on `R1`, $`5.046`$ on `R3`, $`4.876`$ on 6th-order `D_6/IIM` `G6`) before dropping back below $`0.4`$ by $`t = 3.2`$ and $`0.05`$ by $`t = 4.0`$. Per frozen § 2 and § 5, crossing $`\eta \gt 0.999`$ is a failure of the all-direction sufficient hyperbolicity guarantee (NOT proof of complex characteristic roots, and NOT eligible for the § 5 $`\Delta t/2`$ second attempt), so every annihilation arm is classified `INVALID_NUMERICS` and the suite scores **`INCONCLUSIVE — NUMERICS`**.
2. **Coarse-grid pre-projection tangency defect on `R1`/`R3`:** On `R2 A_headon` (`8.92e-4 < 1e-3`) and 6th-order `D_6/IIM` `G6 A_headon` (`3.72e-10 << 1e-3`) pre-projection tangency passed cleanly, while on coarse `R1 A_headon` (`1.56e-3`) and `R3 A_headon` (`1.66e-3`) it slightly exceeded `1e-3` (consistent with shrinking cleanly below `1e-3` under refinement to `R2`).

**Measured raw transport & core-loss observations on the invalid runs (disclosed strictly as raw diagnostics alongside `INCONCLUSIVE — NUMERICS`, not established annihilation):**

- **Measured core loss & midplane baryon-current transfer:** Across all four `A_headon` solvers (`R1`, `R2`, `R3`, `G6 D_6/IIM`) and `A_gentle`, $`B_+, \lvert B_- \rvert`$ dropped from $`\approx 1`$ to $`0.00000`$ at $`t_{\mathrm{ann}} = 2.0010`$ (`R2`), $`2.0028`$ (`R1`, `R3`), and $`1.9996`$ (`G6 D_6/IIM`), with $`F_{\mathrm{mid}} = 0.9926`$ (`R2`), $`0.9847`$ (`G6`), $`\lvert F_{\mathrm{seam}} \rvert \le 3.5\times 10^{-8}`$, charge-balance error $`0.0054`$ (`R2`), and $`\min\phi_0(T) = 0.9999`$, $`\deg(T) = [0,0,0]`$ (`amb = 0`).
- **Measured pre-sponge energy transport (`99.19%` of $`H_0`$):** Outer sponge-free commutator shell flux reached $`W_{\mathrm{comm}}(S_2; T)/H_0 = 0.9919`$ (`R2`), $`0.9844`$ (`R1`), $`0.9831`$ (`R3`), and $`0.9859`$ (`G6`), with unsigned nonlinear $`E_4`$ shell fraction $`0.0002`$, outward two-shell lag $`t_{\mathrm{pulse}}(S_1) = 3.35 \lt t_{\mathrm{pulse}}(S_2) = 3.65`$ identical on the four `A_headon` runs and `G6 A_gentle` ($`3.45`$ and $`3.75`$ on `R1` and `R2` `A_gentle`), and Tukey-windowed 26-direction Parseval propagating fraction $`(W_{\pi,\mathrm{prop}} + W_{\omega,\mathrm{prop}})/W_{\mathrm{pos,tot}} = 0.999334`$ (separate $`\omega \ge m_\pi`$ pion and $`\omega \ge m_V`$ Proca mass thresholds; windowed surface total $`W_{\mathrm{pars,tot}}/H_0 = 0.9497`$, Parseval error `0.00e+00`, 26-point vs full-3D Tukey commutator ratio `0.958908`).
- **Monotonic convergence & tight $`\Delta t`$-halving (`unit_ok = true`, `dt_ok = true`):** Global ledger drift shrank from $`3.73\times 10^{-3}`$ (`R1`) to $`1.39\times 10^{-3}`$ (`R2`), and reads $`2.66\times 10^{-4}`$ on `G6 D_6/IIM`, another solver on the grid of `R1`; `S2` mismatch shrank $`2.37\times 10^{-3} \to 8.85\times 10^{-4}`$; $`H_{\mathrm{defect}}/H_0`$ shrank $`7.68\times 10^{-3} \to 1.81\times 10^{-3}`$ ($`1.03\times 10^{-2}`$ on `G6`); high-$`k`$ fraction shrank $`1.84\times 10^{-2} \to 3.20\times 10^{-3}`$. Matched-boundary `R2 A_headon` $`\Delta t`$-halving ($`H_{\mathrm{target}} = T_{\mathrm{actual}} = 4.0`$) agreed to $`\lvert \Delta t_{\mathrm{ann}} \rvert = 1.02\times 10^{-8}`$, $`\Delta W_2/H_0 = 1.14\times 10^{-4}`$, $`\Delta B_{\mathrm{left}} = 1.35\times 10^{-10}`$, and post-annihilation 3D field $`L^2`$ difference $`7.54\times 10^{-4}`$ at $`t = 4.0`$.
- **Like-charge $`B = +1/+1`$ comparator `C_rebound` (G5 PASS on all 4 solvers — primary `R1`/`R2`/`R3` plus per-arm `G6_C_rebound`):** Clean elastic turnaround ($`d_{\min} = 0.5384`$) and sustained outward re-separation ($`d_{\mathrm{late}} = 2.1472`$, outward duration $`4.30`$, box shift `R1` vs `R3` $`0.026\%`$, `deg = [2,2,2]`, `amb = 0`, $`\max\eta = 0.0811 \ll 0.999`$, ledger drift $`7.25\times 10^{-9}`$ on `R2`). Per-arm G6 scoring (`G6_A_headon`, `G6_C_rebound`, and `g6_equation_to_code_fidelity = true` from `m13_4_g6_results.json`) is surfaced directly alongside the Priority 1 short-circuit verdict in `m13_4_replay.py`.

![M13.4 summary trajectories and contact eta crossing](m13_4_p282_annihilation.png)

---

## 2. Provenance & Pre-Run G6 Audit Catch Disclosure

1. **Zero 3D pair evolution before PR [#835](https://github.com/openwave-labs/openwave/pull/835) merge:** Pre-registration merged at `32264648` (`2026-12-24T13:25:15Z`), strictly ahead of any 3D pair evolution.
2. **Pre-execution solver pin & G6 audit catch (clean restart disclosed):** The initial pre-execution solver was pinned at `vantasnerdan/emergence@a37c8123` (`collab/openwave-m13-4-p282`). Concurrently with the start of `R1 A_headon`, the independent 6th-order G6 equation-to-code auditor inspected `m13_4_p282_physics.py` line by line and exposed a real sign bug in `build_shell_masks` (`w_seam = +dpsi_dz` instead of `-dpsi_dz`, flipping the sign of `F_seam`). That early partial `R1` run was immediately stopped and discarded (excluded completely from all reported JSONs), `w_seam` was fixed (`slab_partition_err = 0.0`), GPU 26-point shell gather was added (bit-for-bit identical float64 math), programmatic `equation_to_code_fidelity = true` was verified by `audit_m13_4_3d_d6.py --unit-test`, the fixed solver + G6 auditor were committed at `169ca8a8`, and the entire 13-run production + G6 suite was executed cleanly from scratch and pinned at `7c777744`.

---

## 3. Complete Raw Results Table (All 11 Primary & G6 Runs + $`\Delta t`$-Halving)

| Run | Grid ($`N^3, L`$) | $`t_{\mathrm{ann}}`$ | $`W_2(T)/H_0`$ | $`F_{\mathrm{mid}}(T)`$ | $`\lvert F_{\mathrm{seam}}(T) \rvert`$ | Prop. band | $`\max \mathrm{ledg}`$ | $`\max \mathrm{s2m}`$ | $`\max H_{\mathrm{def}}`$ | $`\max\eta`$ | First $`\eta \gt 0.999`$ ($`t, \text{xyz}`$) | Replay State |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `R1 A_headon` | $`80^3, 5`$ | `2.0028` | `0.9844` | `0.9722` | `2.24e-8` | `0.9993` | `3.73e-3` | `2.37e-3` | `7.68e-3` | `4.955` | `2.0125`, `(+0.031,+0.031,-0.031)` | `INVALID_NUMERICS` |
| `R2 A_headon` | $`120^3, 5`$ | `2.0010` | `0.9919` | `0.9926` | `1.95e-8` | `0.9993` | `1.39e-3` | `8.85e-4` | `1.81e-3` | `3.618` | `2.0083`, `(-0.021,+0.021,+0.021)` | `INVALID_NUMERICS` |
| `R3 A_headon` | $`112^3, 7`$ | `2.0028` | `0.9831` | `0.9722` | `4.71e-10` | `0.9993` | `4.75e-3` | `2.35e-3` | `7.79e-3` | `5.046` | `2.0125`, `(-0.031,-0.031,-0.031)` | `INVALID_NUMERICS` |
| `G6 A_headon` (`D_6/IIM`) | $`80^3, 5`$ | `1.9996` | `0.9859` | `0.9847` | `3.50e-8` | `0.9993` | `2.66e-4` | `2.66e-4` | `1.03e-2` | `4.876` | `2.0125`, `(+0.031,-0.031,+0.031)` | `INVALID_NUMERICS` |
| `R1 A_gentle` (diag.) | $`80^3, 5`$ | `1.9974` | `0.9917` | `0.9855` | `6.78e-9` | `0.9992` | `1.36e-3` | `8.58e-4` | `2.15e-3` | `3.418` | `2.0250`, `(+0.031,-0.031,+0.031)` | `INVALID_NUMERICS` |
| `R2 A_gentle` (diag.) | $`120^3, 5`$ | `1.9919` | `0.9935` | `0.9978` | `1.14e-10` | `0.9992` | `7.92e-4` | `4.96e-4` | `9.15e-4` | `3.581` | `2.0083`, `(+0.021,-0.021,+0.021)` | `INVALID_NUMERICS` |
| `G6 A_gentle` (diag.) | $`80^3, 5`$ | `1.9909` | `0.9932` | `0.9943` | `1.73e-9` | `0.9992` | `1.68e-4` | `1.68e-4` | `2.00e-3` | `3.356` | `2.0125`, `(-0.031,-0.031,+0.031)` | `INVALID_NUMERICS` |
| `R1 C_rebound` | $`80^3, 5`$ | `None` | `0.1294` | `0.0000` | `4.92e-22` | `0.1893` | `1.21e-7` | `7.31e-8` | `1.14e-5` | `0.085` | none (`d_min=0.536`, `d_late=2.126`) | `RETAINED_OR_RESEPARATED` (G5 PASS) |
| `R2 C_rebound` | $`120^3, 5`$ | `None` | `0.1471` | `0.0000` | `1.74e-22` | `0.1870` | `7.25e-9` | `5.00e-9` | `4.33e-7` | `0.081` | none (`d_min=0.538`, `d_late=2.147`) | `RETAINED_OR_RESEPARATED` (G5 PASS) |
| `R3 C_rebound` | $`112^3, 7`$ | `None` | `0.1291` | `0.0000` | `3.83e-25` | `0.1906` | `1.16e-7` | `5.17e-8` | `1.14e-5` | `0.085` | none (`d_min=0.536`, `d_late=2.126`) | `RETAINED_OR_RESEPARATED` (G5 PASS) |
| `G6 C_rebound` (`D_6/IIM`) | $`80^3, 5`$ | `None` | `0.1509` | `0.0000` | `8.71e-22` | `0.1761` | `1.51e-7` | `4.77e-7` | `9.38e-7` | `0.080` | none (`d_min=0.539`, `d_late=2.151`) | `RETAINED_OR_RESEPARATED` (G5 PASS) |

**Matched-boundary $`\Delta t`$-halving (`R2 A_headon`, $`H_{\mathrm{target}} = T_{\mathrm{actual}} = 4.0`$, truncated observation):**

- `dt1` ($`\Delta t = 0.008333`$): $`t_{\mathrm{ann}} = 2.00100353`$, $`\max\eta = 3.6184`$ (first crossing `t = 2.0083`).
- `dt2` ($`\Delta t = 0.004167`$): $`t_{\mathrm{ann}} = 2.00100354`$ ($`\lvert \Delta t_{\mathrm{ann}} \rvert = 1.02\times 10^{-8}`$), $`\max\eta = 3.5586`$ (first crossing `t = 2.0042`).
- Matched-time differences at $`t = 4.0`$: $`\Delta W_2/H_0 = 1.14\times 10^{-4}`$, $`\Delta B_{\mathrm{left}} = 1.35\times 10^{-10}`$, 3D field $`L^2`$ relative difference `2.92e-7` ($`t = 1`$), `6.53e-7` ($`t = 2`$), and `7.54e-4` ($`t = 4`$).

**G2 synthetic unit tests (`m13_4_unit_tests.json`, all passed):**

- Exact semidiscrete `D_4` commutator shell ledger (`eps = 1e-5`): `6.70e-12 < 1e-8`; slab partition `w_mid + w_seam == -D_4 psi_L`: `0.0`.
- Direct `compute_rhs` $`O(h^4)`$ magnetic force $`F_B`$ order: `3.760` (`drop = 0.9985`, `flip = 1.9985`).
- All-direction $`\eta`$ unit check: free `1.500000`, stabilized `0.5185`.
- Tukey Parseval outgoing (`prop = 0.9978`, `err = 1.97e-16`), inward (`W < 0`, `prop = 0.0`), standing (`|W|/RMS = 4.1e-5`).
- Independent 6th-order `D_6/IIM` G6 unit tests: positive $`\Delta_6`$ decomposition `2.20e-15`, `D_6` shell ledger `9.33e-13`, $`4\times 4`$ Cholesky vs primary Woodbury `1.67e-16`, `equation_to_code_fidelity = true`.

---

## 4. Reproducibility & Replay Commands

1. **Verify all 14 verdict fixtures & mutations (self-contained):**

   ```bash
   python3 openwave/xperiments/m13_emergence/research/scripts/m13_4_replay.py --test-fixtures
   ```

2. **Replay all 4 pinned raw JSONs from `vantasnerdan/emergence@7c777744`:**

   ```bash
   python3 openwave/xperiments/m13_emergence/research/scripts/m13_4_replay.py \
     --full-json results/m13_4/m13_4_results.json \
     --g6-json results/m13_4/m13_4_g6_results.json \
     --dt-json results/m13_4/m13_4_dt_results.json \
     --unit-json results/m13_4/m13_4_unit_tests.json
   ```

   Reproduces the exact frozen verdict (`"INCONCLUSIVE — NUMERICS"`), all primary/G6 per-arm classifications (`G6 C_rebound` `g5_pass = true`, `g6_equation_to_code_fidelity = true`), and `unit_ok = dt_ok = true` matching [`../data/m13_4_summary.json`](../data/m13_4_summary.json) directly from the four pinned raw JSONs.
