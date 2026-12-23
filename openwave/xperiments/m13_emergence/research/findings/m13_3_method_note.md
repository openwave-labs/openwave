# M13.3: Free-evolution persistence of the $`B = 1`$ `P282` ($`\pi + E_4 + \omega`$) soliton (method note)

> **Task**: [`m13_3_task_details.md`](../tasks/m13_3_task_details.md) · **Date**: 2026-12-23 · **Candidate**: `vantasnerdan/emergence` at `v0.2.1` (`5f409928a37a2bb99b100a798d293ae198895e66`, `P282` zero-fit derived constants $`\kappa_4 = 0.0189270, g_\omega = 8.68840, m_V = 8.390260, m_\pi = 1.510498`$ in $`f_\pi = 1`$ units) · **Pinned run record**: [`vantasnerdan/emergence@53a00299`](https://github.com/vantasnerdan/emergence/tree/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3) (pre-execution solver pinned ahead of launch at `4f3b43dc`; complete raw GPU dataset + G6 3D/radial audit + direct `compute_rhs` $`F_B`$ test archived at `f4802209`; plot titles polished at `53a00299`; `main` / `v0.2.1` untouched).

**Verdict (pre-registered § 5, Priority 2 — literal reading): `AUDIT CONFLICT — UNRESOLVED`** — triggered solely by a **control-rule mismatch on `radial_C0_T9` in G6(b)**: merged `m13_3_task_details.md` requires BOTH 3D and radial `C0` to trigger the same G5 finite event rule before $`t = 5.0`$, whereas in exact $`(1+1)`$D spherical symmetry $`F(0) = \pi`$ is topologically pinned ($`B \equiv 1.000000`$, no 3D degree) and the outgoing $`c = 1`$ radiation shell keeps full-volume $`r_{\mathrm{rms},E} \ge 0.3071 = 1.347\ r_0 \gt 0.70\ r_0`$ even as the baryon core collapses to $`r_{\mathrm{rms},B^+} = 0.0245 = 0.107\ r_0`$ at $`t = 0.30`$ and $`0.0082\ r_0`$ by $`t = 9`$ with $`95.7\%`$ of mass radiated (`c0_first_collapse_t = null` in `m13_3_g6_radial.json`). **Primary Row 4 gates G1–G5 all PASS**, **3D G6 (`A0, A2, A3, C0`) passes**, **radial G6 (`A0, A1` to $`T = 60`$) passes**, and **standalone zero-$`\omega`$ ablation `A_C1` ($`128^3`$ + radial) passes**. Rather than redefine the radial `C0` criterion retroactively, we record the literal § 5 Priority 2 verdict honestly and leave `MODELS.md` Row 4 to the maintainers at review.

**Scope**: unconstrained $`(3+1)`$D classical damped finite-box free time evolution of one $`B = 1`$ hedgehog soliton of the pinned `v0.2.1` `P282` $`\pi + E_4 + \omega`$ action over $`t \in [0, 18]\ f_\pi^{-1}`$ ($`79.0\ r_0`$) on two grid spacings ($`h = 0.0625, 0.04167`$) and two box sizes ($`L = 4.0, 6.0`$), plus independent 3D matching-boundary and $`(1+1)`$D radial audits ($`T = 60\ f_\pi^{-1}`$) and a dedicated fine $`128^3`$ zero-$`\omega`$ ablation; it licenses persistence of the classical `P282` $`\pi + E_4 + \omega`$ soliton on this benchmark and does not license quantum-loop stability, multi-soliton scattering, full 5D bulk instanton dynamics, or any `MODELS.md` cell status (decided by maintainers at review).

---

## 1. Equations and Discretization

Units $`f_\pi = 1`$, $`\hbar = 1`$, $`c = 1`$, signature $`(+,-,-,-)`$, Euclidean $`\epsilon_{abcd}`$ ($`\epsilon_{0123} = +1`$). With $`U = \phi_0 + i\boldsymbol{\phi}\cdot\boldsymbol{\tau} \in SU(2)`$ represented by $`\Phi \in S^3 \subset \mathbb{R}^4`$ ($`\Phi\cdot\Phi = 1`$) and massive Proca 4-vector $`\omega_\mu = (\omega_0, -\boldsymbol{\omega})`$ ($`\mathbf{E}_\omega = -\nabla\omega_0 - \partial_t\boldsymbol{\omega}`$, $`\mathbf{B}_\omega = \nabla\times\boldsymbol{\omega}`$):

```math
\mathcal{L} = \frac{1}{2}\partial_\mu \Phi \cdot \partial^\mu \Phi - m_\pi^2 (1 - \phi_0) - \frac{\kappa_4}{4}\Bigl[ (\partial_\mu\Phi\cdot\partial^\mu\Phi)^2 - (\partial_\mu\Phi\cdot\partial_\nu\Phi)(\partial^\mu\Phi\cdot\partial^\nu\Phi) \Bigr] - \frac{1}{4}\Omega_{\mu\nu}\Omega^{\mu\nu} + \frac{1}{2}m_V^2 \omega_\mu \omega^\mu - g_\omega \omega_\mu B^\mu
```

Writing $`v \equiv \dot\Phi`$ and $`G_{ij} = \partial_i\Phi\cdot\partial_j\Phi`$, the $`\lvert v \rvert^4`$ terms cancel identically so $`\mathcal{L}_2 + \mathcal{L}_4 = \frac{1}{2} v^T M(\nabla\Phi) v - \frac{1}{2}\lvert \nabla\Phi \rvert^2 - \frac{\kappa_4}{4}[(\mathrm{tr}\,G)^2 - \mathrm{tr}(G^2)]`$ with SPD mass matrix $`M_{ab} = (1+\kappa_4\,\mathrm{tr}\,G)\delta_{ab} - \kappa_4\sum_i (\partial_i\Phi_a)(\partial_i\Phi_b) \succeq I_4`$. Introducing the tangent kinetic/mechanical momentum $`P \in T_\Phi S^3`$ ($`\Phi\cdot P = 0`$) via $`M v + \mu\Phi = P`$, $`\Phi\cdot v = 0`$, closed-form $`3\times 3`$ Woodbury yields $`\mu = (\Phi\cdot M^{-1}P)/(\Phi\cdot M^{-1}\Phi)`$ and $`v = M^{-1}P - \mu M^{-1}\Phi`$. With outer sponge $`\gamma(r_{\mathrm{box}}) = 4.0\,\mathrm{clip}((r_{\mathrm{box}} - 0.75 L/2)/(0.25 L/2), 0, 1)^2`$:

```math
\partial_t \Phi = v, \qquad
\partial_t P_a = \nabla^2\Phi_a + \partial_i K_4^{i,a} + m_\pi^2\delta_{a0} + F_{\mathrm{int},a} + \mu v_a - \gamma v_a - \lambda\Phi_a ,
```

```math
\partial_t\boldsymbol{\omega} = -\mathbf{E}_\omega - \nabla\omega_0, \qquad
\partial_t\mathbf{E}_\omega = \nabla\times(\nabla\times\boldsymbol{\omega}) + m_V^2\boldsymbol{\omega} - g_\omega\mathbf{B} - \gamma\mathbf{E}_\omega, \qquad
\partial_t\omega_0 = -\nabla\cdot\boldsymbol{\omega} ,
```

where $`\lambda = \Phi\cdot(\nabla^2\Phi + \partial_i K_4^i + m_\pi^2 e_0 + F_{\mathrm{int}} + \mu v - \gamma v) + v\cdot P`$. Spatial derivatives use 4th-order skew $`D_4`$ and symmetric $`\Delta_4`$ on periodic cell-centered grids, with $`C^2`$ quintic box-radius vacuum taper in $`[0.80 L/2, 0.96 L/2]`$, exact $`D_4`$-FFT initial Gauss solve, eroded $`2h`$ interior Gauss mask ($`r_{\mathrm{box}} \lt 0.75 L/2 - 2h`$), monitored Skyrme sufficient hyperbolicity bound $`\max(\kappa_4\lvert v \rvert^2) \lt 1.0`$, RK4 at $`\mathrm{CFL} = 0.20`$, and exact derivative-free periodic tetrahedral degree + open-hemisphere certificate.

---

## 2. Equation-to-Code Map

All primary physics and the shared offline estimator live in [`m13_3_p282_physics.py`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py) (pinned ahead of launch at `4f3b43dc`, unchanged through `53a00299`):

| Term / Observable | Function | Pinned Source Link |
| --- | --- | --- |
| Static 1D `P282` & pure-Skyrme radial BVP | `solve_1d_static_bvp` | [`m13_3_p282_physics.py#L62-L150`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py#L62-L150) |
| Skew $`D_4`$, symmetric $`\Delta_4`$, `cross4`, `curl4`, `div4`, `grad4` | `d1`..`grad4_scalar` | [`m13_3_p282_physics.py#L157-L227`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py#L157-L227) |
| Constrained $`3\times 3`$ Woodbury inverse $`M_T^{-1}`$ ($`v, \mu`$) | `solve_M_tangent` | [`m13_3_p282_physics.py#L229-L277`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py#L229-L277) |
| Coupled Skyrme-Proca RHS ($`K_4^i, F_E, F_B, +\mu v, v\cdot P`$) | `compute_rhs` | [`m13_3_p282_physics.py#L280-L338`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py#L280-L338) |
| RK4 step with pre-projection defect & stage $`\kappa_4\lvert v \rvert^2`$ | `rk4_step` | [`m13_3_p282_physics.py#L341-L373`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py#L341-L373) |
| Tapered `A0`–`A3`/`C0`/`C1` initializer + `A3` $`M`$-proj + FFT Gauss | `init_arm_numpy` | [`m13_3_p282_physics.py#L380-L493`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py#L380-L493) |
| Periodic tetrahedral degree + hemisphere certificate | `degree_and_hemisphere_cert` | [`m13_3_p282_physics.py#L509-L571`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py#L509-L571) |
| Positive $`\Delta_4`$-compatible energy density & common estimator | `local_lap4_grad_density`, `evaluate_common_observables` | [`m13_3_p282_physics.py#L574-L723`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/m13_3_p282_physics.py#L574-L723) |
| Direct `compute_rhs` $`F_B`$ action-variation & mutation test (`#830` § 5.5) | `run_direct_compute_rhs_fb_test` | [`test_compute_rhs_magnetic_force.py`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/test_compute_rhs_magnetic_force.py) |
| Independent G6 3D & $`(1+1)`$D radial audit solvers (`#830` § 5.3) | `audit_m13_3_3d.py`, `audit_m13_3_radial.py` | [`audit/`](https://github.com/vantasnerdan/emergence/tree/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/audit) |
| Lightweight in-repo replay & 9 exposing mutations | `main` | [`m13_3_replay.py`](../scripts/m13_3_replay.py) |

---

## 3. Primary Production Results (RTX 3070 GPU Suite, 803 Recomputed Samples)

Executed on an RTX 3070 workstation (`cupy-14.3.0`, float64; total wall time 6,009.5 s). Every primary run achieved complete finite coverage. Static continuum `P282` reference: $`M_0 = 14.559515\ f_\pi`$ ($`1345.30\ \mathrm{MeV}`$), $`r_0 = 0.227905\ f_\pi^{-1}`$ ($`0.48671\ \mathrm{fm}`$); pure-Skyrme ($`g_\omega = 0`$) static reference: $`M_{\mathrm{Sk}} = 10.167950\ f_\pi`$, $`r_{\mathrm{Sk}} = 0.139620\ f_\pi^{-1} = 0.61262\ r_0`$.

![M13.3 4-panel summary plot](m13_3_p282_persistence.png)

### 3.1 Per-Arm Summary Across R1 ($`64^3, L=4`$), R2 ($`96^3, L=4`$), R3 ($`96^3, L=6`$), and R_C1 ($`128^3, L=3.2`$)

| Run | $`H(0)`$ | $`B(0)`$ | $`\max\lvert\Delta B\rvert/B(0)`$ | $`\deg`$ / `amb` | $`r_{\mathrm{rms},B^+}/r_0`$ range | Late $`\bar r_{\mathrm{rms},B^+}`$ | $`\min f_{\mathrm{core}}`$ | Axis ratio | $`E_{\mathrm{abs}}/H(0)`$ | Ledger | $`\max(\kappa_4 v^2)`$ | $`\mathcal{G}_{\mathrm{core}}/\mathcal{G}_{\mathrm{full}}`$ | Outcome |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **R2 A0** | $`14.5445`$ | $`0.99811`$ | $`5.57\times 10^{-5}`$ | `[1,1,1]` / `0` | $`[0.9933, 1.0046]`$ | $`0.22740`$ | $`0.9860`$ | $`1.000 \to 1.000`$ | $`0.0004`$ | $`2.26\times 10^{-8}`$ | $`0.0005`$ | $`1.82\times 10^{-4} / 1.22\times 10^{-3}`$ | **G1 ✅** |
| **R2 A1** | $`14.5683`$ | $`0.99771`$ | $`5.05\times 10^{-4}`$ | `[1,1,1]` / `0` | $`[0.9527, 1.0208]`$ | $`0.22737`$ | $`0.9835`$ | $`1.000 \to 1.000`$ | $`0.0022`$ | $`2.01\times 10^{-8}`$ | $`0.0025`$ | $`8.43\times 10^{-4} / 1.77\times 10^{-3}`$ | **G1 ✅** |
| **R2 A2** | $`14.5795`$ | $`0.99809`$ | $`3.81\times 10^{-5}`$ | `[1,1,1]` / `0` | $`[0.9935, 1.0050]`$ | $`0.22740`$ | $`0.9860`$ | $`1.105 \to 1.000`$ | $`0.0028`$ | $`2.49\times 10^{-8}`$ | $`0.0059`$ | $`5.80\times 10^{-4} / 1.35\times 10^{-3}`$ | **G1 ✅** |
| **R2 A3** | $`14.6582`$ | $`0.99796`$ | $`1.90\times 10^{-4}`$ | `[1,1,1]` / `0` | $`[0.9882, 1.0072]`$ | $`0.22752`$ | $`0.9850`$ | $`1.110 \to 1.000`$ | $`0.0077`$ | $`1.07\times 10^{-7}`$ | $`0.0280`$ | $`6.82\times 10^{-3} / 6.82\times 10^{-3}`$ | **G1 ✅** |
| **R2 C0** | $`8.5327`$ | $`0.99811`$ | $`1.47`$ | `[0,0,0]` @ $`0.30`$ | $`[0.6724, 9.415]`$ | *(post-unwind)* | $`0.0000`$ | $`1.000 \to 1.000`$ | $`0.9970`$ | $`1.06\times 10^{-3}`$ | $`0.0000`$ | N/A | **G5 ✅** |
| **R1 A0** | $`14.4624`$ | $`0.99079`$ | $`8.58\times 10^{-4}`$ | `[1,1,1]` / `0` | $`[0.9835, 1.0015]`$ | $`0.22545`$ | $`0.9865`$ | $`1.000 \to 1.000`$ | $`0.0006`$ | $`1.45\times 10^{-7}`$ | $`0.0006`$ | $`2.11\times 10^{-3} / 2.20\times 10^{-3}`$ | **G3/G4 ✅** |
| **R1 A2** | $`14.4960`$ | $`0.99068`$ | $`7.40\times 10^{-4}`$ | `[1,1,1]` / `0` | $`[0.9847, 1.0032]`$ | $`0.22544`$ | $`0.9862`$ | $`1.105 \to 1.000`$ | $`0.0029`$ | $`1.68\times 10^{-7}`$ | $`0.0068`$ | $`3.01\times 10^{-3} / 3.01\times 10^{-3}`$ | **G3 ✅** |
| **R1 A3** | $`14.5665`$ | $`0.99008`$ | $`3.30\times 10^{-4}`$ | `[1,1,1]` / `0` | $`[0.9855, 0.9978]`$ | $`0.22553`$ | $`0.9862`$ | $`1.109 \to 1.000`$ | $`0.0075`$ | $`7.60\times 10^{-7}`$ | $`0.0270`$ | $`3.08\times 10^{-2} / 3.08\times 10^{-2}`$ | **G3/G4 ✅** |
| **R1 C0** | $`8.5277`$ | $`0.99079`$ | $`1.39`$ | `[0,0,0]` @ $`0.30`$ | $`[0.6631, 9.488]`$ | *(post-unwind)* | $`0.0000`$ | $`1.000 \to 1.000`$ | $`0.9966`$ | $`1.36\times 10^{-3}`$ | $`0.0000`$ | N/A | **G5 ✅** |
| **R3 A0** | $`14.4565`$ | $`0.99079`$ | $`8.58\times 10^{-4}`$ | `[1,1,1]` / `0` | $`[0.9836, 1.0015]`$ | $`0.22547`$ | $`0.9865`$ | $`1.000 \to 1.000`$ | $`0.0002`$ | $`5.51\times 10^{-8}`$ | $`0.0005`$ | $`2.11\times 10^{-3} / 2.11\times 10^{-3}`$ | **G4 ✅** |
| **R3 A3** | $`14.5606`$ | $`0.99008`$ | $`3.30\times 10^{-4}`$ | `[1,1,1]` / `0` | $`[0.9882, 0.9970]`$ | $`0.22557`$ | $`0.9862`$ | $`1.109 \to 1.000`$ | $`0.0071`$ | $`8.88\times 10^{-7}`$ | $`0.0270`$ | $`3.15\times 10^{-2} / 3.15\times 10^{-2}`$ | **G4 ✅** |
| **R_C1 C1** ($`128^3`$) | $`11.7472`$ | $`0.99975`$ | $`5.91\times 10^{-3}`$ | `[1,1,1]` / `0` | $`[0.4600, 1.0000]`$ | $`0.13802`$ ($`0.6056\ r_0`$) | $`0.9862`$ | $`1.000 \to 1.000`$ | $`0.1354`$ | $`2.78\times 10^{-8}`$ | $`0.1957`$ | N/A | **A_C1 ✅** (`G5=False`) |
| *R2 C1 (desc)* | $`11.7192`$ | $`0.99811`$ | $`1.01`$ | `[0,0,0]` @ $`0.60`$ | $`[0.5043, 8.111]`$ | *(under-resolved)* | $`0.0007`$ | $`1.000 \to 1.000`$ | $`0.8770`$ | $`0.119`$ | $`193.4`$ | N/A | *Coarse grid limit* |

Additional G1/G2 metrics across all persistent R2 arms (`A0`–`A3`): max $`\lvert B_- \rvert / B_+ = 2.30\times 10^{-7} \ll 0.02`$; max pre-projection norm defect $`2.05\times 10^{-9} \ll 10^{-5}`$; max pre-projection tangency defect $`5.10\times 10^{-7} \ll 10^{-5}`$; max centroid displacement $`\lvert \mathbf{x}_c \rvert = 0.0365`$ (`R2 A3`), giving $`\lvert \mathbf{x}_c \rvert + 2 r_0 = 0.492 \ll 1.50`$ sponge onset; late-window mean $`r_{\mathrm{rms},B^+}`$ within $`0.17\%`$–$`0.23\%`$ of continuum $`r_0 = 0.227905`$.

### 3.2 G2 Conservation, Unsponged $`\Delta t`$-Halving, and Direct `compute_rhs` $`F_B`$ Check

- **Unsponged $`\Delta t`$-halving on fastest kicked arm `R2 A3` ($`t \in \{0.5, 1.0, 1.5, 2.0\}`$, $`\mathrm{CFL} = 0.20`$ vs $`0.10`$):** max ledger drift $`8.00\times 10^{-8} \to 2.50\times 10^{-9}`$ ($`\log_2 = 5.00 \ge 1.8`$), max matched-time radius difference $`\lvert r_{\mathrm{rms}}(\Delta t) - r_{\mathrm{rms}}(\Delta t/2) \rvert / r_0 = 2.97\times 10^{-8} \lt 10^{-4}`$, max matched-time field difference $`\lVert \Phi(\Delta t) - \Phi(\Delta t/2) \rVert_2 / \lVert \Phi - \Phi_{\mathrm{vac}} \rVert_2 = 2.65\times 10^{-6} \lt 10^{-4}`$.
- **G2 synthetic $`12^3`$ unit tests:** $`\Delta_4`$ positive gradient-energy identity err $`1.65\times 10^{-16}`$; Woodbury vs dense $`5\times 5`$ KKT err $`1.11\times 10^{-16}`$; unsponged semidiscrete $`\lvert \dot H \rvert / H = 6.16\times 10^{-13}`$; $`\Phi\cdot v = 3.62\times 10^{-17}`$; $`\frac{d}{dt}(\Phi\cdot P) = 1.28\times 10^{-15}`$.
- **Direct `compute_rhs` magnetic-force $`F_B`$ test (answering `#830` § 5.5):** [`test_compute_rhs_magnetic_force.py`](https://github.com/vantasnerdan/emergence/blob/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/test_compute_rhs_magnetic_force.py) isolates $`F_B`$ directly from `compute_rhs` via `compute_rhs(..., Ew=0, w=w) - compute_rhs(..., Ew=0, w=0)` (zero duplicated formula), matching the continuum action variation at $`O(h^4)`$: `rel_err` $`2.09\times 10^{-2} \to 1.55\times 10^{-3} \to 1.01\times 10^{-4}`$ across $`N = 12, 24, 48`$ (**order `3.935`**), while drop (`0`) and sign-flip (`-F_B`) mutations fail with relative errors `1.000` and `2.000`.

### 3.3 G3 Refinement, G4 Box-Size Isolation, G5 Collapse Branches, and Standalone `A_C1`

- **G3 (R1 vs R2 at $`L = 4.0`$):** `A0` initial energy approaches $`M_0 = 14.559515`$ monotonically ($`14.4624 \to 14.5445`$, error $`0.0971 \to 0.0150`$). All three arms (`A0, A2, A3`) have identical `persistence` verdicts on R1 and R2, with late-time $`r_{\mathrm{rms},B^+}`$ shifts **`0.856%` (`A0`), `0.858%` (`A2`), and `0.873%` (`A3`)** ($`\ll 5\%`$).
- **G4 (R1 vs R3 at fixed $`h = 0.0625`$):** Both `A0` and `A3` have identical `persistence` verdicts on $`L = 4`$ and $`L = 6`$, with late-time $`r_{\mathrm{rms},B^+}`$ shifts **`0.0101%` (`A0`) and `0.0158%` (`A3`)** ($`\ll 5\%`$), and acoustic wrap-window ($`t \in [3.5, 5.0]`$) shifts **`0.0372%` (`A0`) and `0.0494%` (`A3`)**.
- **G5 exact branch firing (answering `#830` § 5.4):** On both `R1_C0` and `R2_C0`, the first finite sample crossing a G5 criterion is **$t = 0.30$** (`< 5.0`), where **both** `degree_zero` (`deg = [0,0,0]`, `amb = 0`) and `B_loss_0.85` (`B = -0.3888` on R1, `-0.4726` on R2) fire simultaneously on finite fields (before $`B \to 0`$ and $`99.7\%`$ of energy radiates into the sponge). The contraction branch did not fire prior to unwind.
- **Standalone zero-$`\omega`$ ablation `A_C1` (`R_C1_C1` on $`128^3, h = 0.025`$ + radial continuum):**
  - On `R_C1_C1`, the quenched soliton stays strictly finite with `deg = [1,1,1]`, `amb = 0`, ledger drift **`2.78e-8`**, $`\max(\kappa_4 v^2) = 0.1957 \lt 1.0`$, radiates $`13.54\%`$ of post-quench $`H_{\mathrm{C1}}(0^+) = 11.7472`$ down to $`H_{\mathrm{fin}} = 10.1568`$ (within **`0.05%`** of the same-grid static pure-Skyrme reference $`10.1518`$), and contracts cleanly to late-window mean $`r_{\mathrm{rms},B^+} = \mathbf{0.13802 = 0.6056\ r_0}`$ (vs pure-Skyrme static $`0.6126\ r_0`$ and same-grid static $`0.6130\ r_0`$).
  - **G5 event check on `C1` (answering `#830` § 4):** **`False` on both `R_C1_C1` and `radial_C1_T9`** — degree remains `[1,1,1]`, $`B \ge 0.994`$, and $`r_{\mathrm{rms},E}`$ stays above $`0.70\ r_0`$, confirming that the G5 collapse rule cleanly separates Derrick collapse (`C0`) from finite-radius resettling (`C1`).
  - By contrast, descriptive coarse `R2_C1_desc` ($`h = 0.0417`$) confirms `@xrodz`'s and Marvin's resolution warning: during the quench overshoot to $`0.46\ r_0 \approx 2.5 h`$, coarse $`h`$ trips $`\kappa_4 v^2 = 193 \gt 1`$ and loses degree, proving the coarse failure is purely a grid-spacing limit.

---

## 4. Independent Adversarial Audit (Gate G6 — 3D & Radial `A0`/`A1` PASS; Literal Radial-`C0` Control-Rule Mismatch)

An independent second agent implemented both G6 solvers from `m13_3_task_details.md` alone (zero solver imports from `m13_3_p282_physics.py`; pinned at [`scripts/m13_3/audit/`](https://github.com/vantasnerdan/emergence/tree/53a0029922fea5c7d793ba888463368c03851358/scripts/m13_3/audit)). `A2` was added to the 3D audit at ~19:46 UTC immediately following the `#830` review (`19:38:55 UTC`), ahead of the auditor's `20:02:17 UTC` completion (`#830` § 5.3). Both primary and G6 3D solvers apply the identical in-memory `evaluate_common_observables` function to their raw snapshots (`#830` § 5.2), with G6 additionally computing independent 2nd-order `B_D2` drift and exact-cull tetrahedral degree.

**Literal G6(b) radial-`C0` control mismatch (caught in independent peer audit by Marvin, Fleet `entry_837`/`839`, ahead of maintainer review):** Merged G6(b) asks both 3D and radial `C0` to trigger the same G5 finite event before $`t = 5.0`$. While 3D `G6_R1_C0` passes literally at $`t = 0.30`$ (`degree_zero` + `B_loss_0.85`), in `radial_C0_T9` ($`34`$ samples at $`t \lt 5`$, cutoff $`0.70\ r_0 = 0.15953`$) spherical symmetry pins $`F(0) = \pi`$ so $`\min B = 1.000000`$, there is no 3D degree, and although $`r_{\mathrm{rms},B^+}`$ drops below $`0.70\ r_0`$ at $`t = 0.15`$ ($`0.15916`$) and hits $`0.02449`$ ($`0.107\ r_0`$) at $`t = 0.30`$, the outgoing $`c = 1`$ radiation shell keeps full-volume $`r_{\mathrm{rms},E} \ge 0.30706`$ ($`1.347\ r_0`$, never $`\lt 0.70\ r_0`$). Thus `c0_first_collapse_t` is `null` in `m13_3_g6_radial.json`, failing literal G6(b) and forcing the literal § 5 Priority 2 verdict **`AUDIT CONFLICT — UNRESOLVED`** without retroactively altering the radial rule. This is strictly a radial control-rule mismatch, not evidence that the coupled `P282` soliton fails.

### 4.1 Independent 3D Matching-Boundary Audit on R1 (`audit_m13_3_3d.py`)

Uses the exact eliminated 2nd-order spatial Proca wave equation $`\ddot{\boldsymbol{\omega}} = -\nabla\times(\nabla\times\boldsymbol{\omega}) - m_V^2\boldsymbol{\omega} + g_\omega\mathbf{B} - \nabla\dot\omega_0 - \gamma(\dot{\boldsymbol{\omega}} + \nabla\omega_0)`$ with $`\dot\omega_0 = -\nabla\cdot\boldsymbol{\omega}`$, direct $`4\times 4`$ Cholesky $`M_T^{-1}`$ (no Woodbury), and 2nd-order Iterative Implicit Midpoint (3 corrector passes, verified $`\log_2`$ order `2.02` in field and `2.00` in radius on unsponged `R1 A3`).

| Audit Case | Fin | Ledger | $`\max\lvert\Delta B\rvert/B_0`$ | Indep $`\Delta B_{\mathrm{D2}}`$ | $`\deg`$ / `amb` / `cull_mism` | Late $`\bar r_{\mathrm{rms},B^+}`$ | Diff vs Primary R1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **G6_R1_A0** | Yes | $`1.92\times 10^{-7}`$ | $`8.58\times 10^{-4}`$ | $`4.78\times 10^{-3}`$ | `[1,1,1]` / `0` / `0` | $`0.225452`$ | **`1.81e-7`** (`< 5%` ✅) |
| **G6_R1_A2** | Yes | $`2.42\times 10^{-7}`$ | $`7.40\times 10^{-4}`$ | $`4.28\times 10^{-3}`$ | `[1,1,1]` / `0` / `0` | $`0.225445`$ | **`2.30e-7`** (`< 5%` ✅) |
| **G6_R1_A3** | Yes | $`9.64\times 10^{-7}`$ | $`3.29\times 10^{-4}`$ | $`2.56\times 10^{-3}`$ | `[1,1,1]` / `0` / `0` | $`0.225533`$ | **`3.63e-7`** (`< 5%` ✅) |
| **G6_R1_C0** | Yes | $`7.49\times 10^{-3}`$ | $`1.39`$ | $`1.27`$ | `[0,0,0]` @ **$t=0.30$** / `0` / `0` | *(post-unwind)* | **G5 fires @ $`t=0.30`$** (`degree_zero` + `B_loss_0.85` ✅) |

### 4.2 Independent $`(1+1)`$D Spherical Radial PDE (`audit_m13_3_radial.py`)

Exact variational staggered SBP discretization on $`R_{\max} = 8.0, N_r = 1600`$ ($`\Delta r = 0.005`$, exact nonzero $`B^r = \frac{1}{2\pi^2}\frac{\sin^2 F}{r^2}\dot F`$; unsponged synthetic $`\lvert\dot H\rvert/H = 5.52\times 10^{-13}`$, $`\Delta t`$-refinement order `4.55`):

- **`radial_A0_T60`** ($`T = 60 = 263\ r_0`$): ledger $`6.09\times 10^{-14}`$, $`\Delta B = 2.22\times 10^{-16}`$, matched $`[9, 18]`$ mean $`0.227905`$ (**`0.223%`** vs `R2 A0`, **`1.09%`** vs `R1 A0`), long-time $`(18, 60]`$ mean $`0.227905`$.
- **`radial_A1_T60`** ($`5\%`$ compression, $`T = 60`$): ledger $`3.96\times 10^{-13}`$, $`\Delta B = 2.22\times 10^{-16}`$, matched $`[9, 18]`$ mean $`0.227895`$ (**`0.231%`** vs `R2 A1`, $`\ll 5\%`$ ✅), long-time $`(18, 60]`$ mean $`0.227908`$.
- **`radial_C0_T9`**: rapid Derrick collapse to $`r = 0`$ ($`r_{\mathrm{rms},B^+} \lt 0.70\ r_0`$ at $`t = 0.15`$, shrinking to $`0.0082\ r_0`$ with $`95.7\%`$ radiated; $`F(0) = \pi`$ is pinned in spherical symmetry while 3D `G6_R1_C0` unwinds directly at $`t = 0.30`$).
- **`radial_C1_T9`** (`A_C1` ✅): ledger $`4.98\times 10^{-12}`$, $`B \equiv 1.000000`$, $`\max(\kappa_4\dot F^2) = 0.1930`$, late $`[4.5, 9]`$ mean $`0.139748 = 0.61319\ r_0`$ (**`0.09%`** from static $`r_{\mathrm{Sk}}`$), G5 rule = `False`.

### 4.3 Equation-to-Code Audit Notes (Disclosed Transparently)

Line-by-line review confirmed exact fidelity of every sign, factor, mask, and gate in `m13_3_p282_physics.py` and `run_m13_3_p282_gpu.py`. Two minor non-blocking hardening findings were noted for future reuse (zero impact on M13.3): (1) `reach > 0` pre-cull in `degree_and_hemisphere_cert` tests $`q\cdot\sum v_m \gt 0`$ rather than $`\max_m(q\cdot v_m) \gt 0`$ — cross-checked against exact culling across every snapshot of `G6_R1_A0/A2/A3/C0` with `deg_cull_mismatch_count == 0` everywhere; (2) the early finiteness guard at line 125 of `run_m13_3_p282_gpu.py` checks `Phi, P, E_abs` before `evaluate_common_observables` (still failing closed via `math.isfinite(samp["H"])` and `allow_nan=False`).

---

## 5. Reproduction & Mutation Commands

```bash
# Lightweight summary replay + equatorial magnetic-force check (exits 0):
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_3_replay.py

# Full raw-series recomputation across all 803 samples (using pinned m13_3_primary_results.json):
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_3_replay.py --full-json path/to/m13_3_primary_results.json

# Exposing mutation controls (each MUST exit 1):
for m in mag_drop mag_flip gauss_blowup c0_pinned g6_3d_c0_pinned hyperbolicity_cross; do
  python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_3_replay.py --mutate "$m"
done
for m in sample_gauss_blowup sample_drop_interior sample_deg_drop; do
  python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_3_replay.py --full-json path/to/m13_3_primary_results.json --mutate "$m"
done
```
