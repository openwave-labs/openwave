# M13.2: Free-evolution persistence of the $B = 1$ Adkins-Nappi soliton (method note)

> **Task**: [`m13_2_task_details.md`](../tasks/m13_2_task_details.md) · **Date**: 2026-12-23 · **Candidate**: `vantasnerdan/emergence` at `v0.1.0` (`e627fb68cca78b54fb0bf9f22cd6f3396c600804`), Adkins-Nappi soliton sector at disclosed toy Set A $(f_\pi, m_\pi, m_V, g_\omega) = (1, 1, \sqrt{3}, 15)$ · **Pinned run record**: [`vantasnerdan/emergence@40355bba`](https://github.com/vantasnerdan/emergence/tree/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2) (raw commit `b6f91fe6` preserved intact; strict RFC-8259 audit JSON copies and summary plot added at `40355bba`).

**Scope**: unconstrained $(3+1)$D free time evolution of one $B = 1$ hedgehog soliton of the pinned `v0.1.0` Adkins-Nappi action at disclosed toy parameters $(1, 1, \sqrt{3}, 15)$ over $t \in [0, 30] f_\pi^{-1}$ on two grid spacings ($h = 0.125, 0.0833$) and two box sizes ($L = 8, 12$), plus independent qualitative corroboration by 2nd-order geodesic Velocity-Verlet (3D) and staggered radial PDE ($T = 100 f_\pi^{-1}$); it licenses a finite-window bounded-persistence finding at that toy benchmark and does not license a literal § 5 `PERSISTS AT TOY BENCHMARK` badge (G6 is logged as qualitative corroboration rather than a literal pass), physical QCD ratios, electron identity, quantum-loop stability, or any `MODELS.md` cell status (decided by maintainers at review).

---

## 1. Equations and Discretization

Units $f_\pi = 1$, $\hbar = 1$, $c = 1$, spacetime signature $(+,-,-,-)$, and Euclidean internal Levi-Civita tensor $\epsilon_{abcd}$ ($\epsilon_{0123} = +1$). With $U(\mathbf{x}, t) = \phi_0 + i\boldsymbol{\phi}\cdot\boldsymbol{\tau} \in SU(2)$ represented by $\Phi = (\phi_0, \phi_1, \phi_2, \phi_3) \in S^3 \subset \mathbb{R}^4$ ($\Phi\cdot\Phi = 1$) and massive Proca 4-vector $\omega_\mu = (\omega_0, -\boldsymbol{\omega})$ ($\mathbf{E}_\omega = -\nabla\omega_0 - \partial_t\boldsymbol{\omega}$, $\mathbf{B}_\omega = \nabla\times\boldsymbol{\omega}$):

```math
\mathcal{L} = \frac{1}{2}\partial_\mu \Phi \cdot \partial^\mu \Phi - m_\pi^2 (1 - \phi_0) - \frac{1}{4}\Omega_{\mu\nu}\Omega^{\mu\nu} + \frac{1}{2}m_V^2 \omega_\mu \omega^\mu - g_\omega \omega_\mu B^\mu
```

with conserved topological baryon 4-current ($\epsilon^{0123} = +1$):

```math
B^\mu = -\frac{1}{12\pi^2}\,\epsilon^{\mu\nu\rho\sigma}\,\epsilon_{abcd}\,\Phi_a\,\partial_\nu\Phi_b\,\partial_\rho\Phi_c\,\partial_\sigma\Phi_d .
```

Adding the outer absorbing sponge damping $\gamma(\mathbf{x}) = \gamma_{\max} s^2$ ($\gamma_{\max} = 1.5$, $\gamma \equiv 0$ inside the free interior $\lvert \mathbf{x} \rvert \lt 0.75 L/2$, $s = \mathrm{clip}((\lvert \mathbf{x} \rvert - 0.75 L/2)/(0.25 L/2), 0, 1)$), the evolved coupled system is:

```math
\Box \Phi_a + \gamma \dot\Phi_a = m_\pi^2 \delta_{a0} + F_{\mathrm{int}, a} - \lambda \Phi_a,
\qquad
\lambda = \Phi\cdot(\nabla^2\Phi + m_\pi^2 e_0) + \lvert \dot\Phi \rvert^2
```

```math
F_{\mathrm{int}, a} = -\frac{g_\omega}{2\pi^2}\Big[ E_x T(\Phi,\partial_y\Phi,\partial_z\Phi)_a + E_y T(\Phi,\partial_z\Phi,\partial_x\Phi)_a + E_z T(\Phi,\partial_x\Phi,\partial_y\Phi)_a - B_x T(\Phi,\dot\Phi,\partial_x\Phi)_a - B_y T(\Phi,\dot\Phi,\partial_y\Phi)_a - B_z T(\Phi,\dot\Phi,\partial_z\Phi)_a \Big]
```

where $T(u, v, w)_a = \epsilon_{abcd} u_b v_c w_d$, $\Phi\cdot F_{\mathrm{int}} \equiv 0$, and $\dot\Phi\cdot F_{\mathrm{int}} \equiv g_\omega (\mathbf{E}_\omega \cdot \mathbf{B})$. Using the Proca dynamical identity $\partial_\mu \omega^\mu = 0$ (implied by $m_V \gt 0$ and $\partial_\mu B^\mu = 0$ in the continuum):

```math
\partial_t \boldsymbol{\omega} = -\mathbf{E}_\omega - \nabla\omega_0, \qquad
\partial_t \mathbf{E}_\omega = \nabla\times(\nabla\times\boldsymbol{\omega}) + m_V^2\boldsymbol{\omega} - g_\omega\mathbf{B} - \gamma\mathbf{E}_\omega, \qquad
\partial_t \omega_0 = -\nabla\cdot\boldsymbol{\omega} .
```

**Spatial discretization, ledger, and Gauss constraint:**

- Cell-centered periodic 3D Cartesian grid $x_i = -L/2 + (i + 1/2)h$.
- $D_4$: 4th-order skew-symmetric central first derivative (used for `grad`, `div`, `curl`, $B^\mu$, $F_{\mathrm{int}}$). $\Delta_4$: 5-point 4th-order symmetric negative-semidefinite Laplacian (distinct from $D_4\cdot D_4$).
- Off-constraint positive energy ledger uses $-\frac{1}{2}\Phi\cdot\Delta_4\Phi$ for pion gradients so $\dot H = -\int \gamma(\lvert \dot\Phi \rvert^2 + \lvert \mathbf{E}_\omega \rvert^2) d^3x$ holds semidiscretely even off $\mathcal{G} = 0$.
- Discrete Proca Gauss constraint $\mathcal{G} \equiv D_4\cdot\mathbf{E}_\omega + m_V^2\omega_0 - g_\omega B_h^0$ is solved at $t = 0$ to machine precision via 3D FFT using the exact $D_4$ symbol $k_{\mathrm{eff}}(k) = (8\sin(kh) - \sin(2kh))/(6h)$. Because $\dot{\mathcal{G}} = -D_4\cdot(\gamma\mathbf{E}_\omega) - g_\omega(\partial_t B_h^0 + D_4\cdot\mathbf{B}_h)$, both fixed-origin interior-core ($\lvert \mathbf{x} \rvert \lt 0.75 L/2$, $\gamma \equiv 0$) and full-volume relative Gauss residuals are tracked separately.
- Classical RK4 time integration ($\mathrm{CFL} = 0.22$, $n_{\mathrm{steps}} = \mathrm{round}(T/(\mathrm{CFL}\cdot h))$, $\Delta t = T/n_{\mathrm{steps}}$) with pre-projection norm and tangency defects logged before every $TS^3$ projection.

---

## 2. Equation-to-Code Map

All primary physics lives in one small auditable module (`m13_2_physics.py`, 471 lines) pinned at [`vantasnerdan/emergence@40355bba`](https://github.com/vantasnerdan/emergence/tree/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2):

| Term / Observable | Function | Pinned Source Link |
| --- | --- | --- |
| Static Set A radial BVP | `solve_static_hedgehog_bvp` | [`m13_2_physics.py#L47-L82`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L47-L82) |
| Skew $D_4$, symmetric $\Delta_4$, `curl`, `div`, `grad` | `d1_4th`, `lap_4th`, `curl_4th`, `div_4th`, `grad_4th` | [`m13_2_physics.py#L85-L125`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L85-L125) |
| 4D Hodge cross product $T(u,v,w)$ and $B^0$ | `cross4`, `baryon_density` | [`m13_2_physics.py#L128-L149`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L128-L149) |
| Spatial current $\mathbf{B}$ and force $F_{\mathrm{int}}$ | `compute_interaction_force` | [`m13_2_physics.py#L152-L174`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L152-L174) |
| `P268` nonzero magnetic-force unit test (+ drop/flip mutations) | `verify_magnetic_force_p268` | [`m13_2_physics.py#L177-L224`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L177-L224) |
| Discrete 3D FFT Gauss solver ($D_4\cdot D_4$) & arm initializer | `solve_discrete_gauss_w0`, `init_3d_soliton` | [`m13_2_physics.py#L227-L296`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L227-L296) |
| Coupled RHS with sponge damping and $S^3$ multiplier | `compute_rhs` | [`m13_2_physics.py#L299-L324`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L299-L324) |
| RK4 step with pre-projection norm/tangency logging | `rk4_step` | [`m13_2_physics.py#L327-L370`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L327-L370) |
| Ledger, signed $B_\pm$, $B^+$ centroid, $f_{\mathrm{core}}$, core/global Gauss | `measure_observables` | [`m13_2_physics.py#L373-L458`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py#L373-L458) |
| Lightweight in-repo replay & exposing mutations | `main` | [`m13_2_replay.py`](../scripts/m13_2_replay.py) |

**Minimal inspection set (physics-first):** (1) [`m13_2_physics.py`](https://github.com/vantasnerdan/emergence/blob/40355bba4561d082b94621f26b3bfab4c06553da/openwave-m13-2/m13_2_physics.py), (2) [`m13_2_summary.json`](../data/m13_2_summary.json), (3) [`m13_2_replay.py`](../scripts/m13_2_replay.py), (4) [`m13_2_receipt.json`](../data/m13_2_receipt.json).

---

## 3. Primary Production Results (v2 GPU Suite, 556 Total Samples)

Executed on an RTX 3070 workstation (`cupy-14.3.0`, float64; total wall time 2,607 s). All primary runs achieved complete finite time coverage (`complete = true`, `nonfinite_at = null`).

### 3.1 Per-Arm Summary Across R1 ($64^3, L=8$), R2 ($96^3, L=8$), and R3 ($96^3, L=12$)

| Run | $H(0)$ | $B(0)$ | $\max \lvert \Delta B \rvert / B(0)$ | $r_{\mathrm{rms},B^+} / r_0$ range | Late $\bar r_{\mathrm{rms},B^+}$ | $\min f_{\mathrm{core}}$ | Worst $\min \phi_0$ | $E_{\mathrm{abs}}/H(0)$ | Ledger drift | Pre-proj norm | $\mathcal{G}_{\mathrm{core}}$ / $\mathcal{G}_{\mathrm{global}}$ | G1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **R2 A0** | $26.6895$ | $0.99686$ | $4.08\times 10^{-5}$ | $[0.9978, 1.0000]$ | $0.40528$ | $0.9894$ | $-0.9615$ | $1.1\times 10^{-4}$ | $6.61\times 10^{-7}$ | $3.70\times 10^{-10}$ | $4.18\times 10^{-4}$ / $5.86\times 10^{-3}$ | ✅ |
| **R2 A1** | $26.7243$ | $0.99621$ | $8.29\times 10^{-4}$ | $[1.0000, 1.0672]$ | $0.40518$ | $0.9820$ | $-0.9575$ | $1.98\times 10^{-3}$ | $5.11\times 10^{-7}$ | $5.82\times 10^{-9}$ | $2.47\times 10^{-3}$ / $6.18\times 10^{-3}$ | ✅ |
| **R2 A2** | $26.7277$ | $0.99682$ | $5.10\times 10^{-5}$ | $[0.9963, 1.0000]$ | $0.40527$ | $0.9891$ | $-0.9611$ | $1.57\times 10^{-3}$ | $7.08\times 10^{-7}$ | $1.05\times 10^{-9}$ | $2.33\times 10^{-3}$ / $6.02\times 10^{-3}$ | ✅ |
| **R2 C0** | $15.6866$ | $0.99686$ | $1.531$ | $[0.5352, 11.016]$ | $2.64965$ | $0.0000$ | $+0.9999$ | $0.9932$ | $2.42\times 10^{-3}$ | $2.49\times 10^{-3}$ | N/A | **Collapse (G5 ✅)** |
| **R1 A0** | $26.4410$ | $0.98508$ | $8.92\times 10^{-4}$ | $[0.9892, 1.0000]$ | $0.40315$ | $0.9877$ | $-0.9116$ | $1.4\times 10^{-4}$ | $5.32\times 10^{-7}$ | $4.51\times 10^{-9}$ | $3.13\times 10^{-3}$ / $6.13\times 10^{-3}$ | ✅ |
| **R1 A2** | $26.4759$ | $0.98490$ | $9.80\times 10^{-4}$ | $[0.9883, 1.0000]$ | $0.40310$ | $0.9874$ | $-0.9114$ | $1.64\times 10^{-3}$ | $6.02\times 10^{-7}$ | $1.67\times 10^{-8}$ | $8.79\times 10^{-3}$ / $8.82\times 10^{-3}$ | ✅ |
| **R1 C0** | $15.6676$ | $0.98508$ | $1.266$ | $[0.4527, 10.977]$ | $2.63030$ | $0.0000$ | $+0.9999$ | $0.9918$ | $3.08\times 10^{-3}$ | $2.45\times 10^{-3}$ | N/A | **Collapse (G5 ✅)** |
| **R3 A0** | $26.4394$ | $0.98508$ | $8.92\times 10^{-4}$ | $[0.9892, 1.0000]$ | $0.40316$ | $0.9877$ | $-0.9116$ | $7.0\times 10^{-5}$ | $3.36\times 10^{-7}$ | $4.51\times 10^{-9}$ | $3.13\times 10^{-3}$ / $3.13\times 10^{-3}$ | ✅ |
| **R3 A2** | $26.4742$ | $0.98490$ | $9.80\times 10^{-4}$ | $[0.9883, 1.0000]$ | $0.40311$ | $0.9874$ | $-0.9114$ | $1.56\times 10^{-3}$ | $4.15\times 10^{-7}$ | $1.67\times 10^{-8}$ | $8.79\times 10^{-3}$ / $8.79\times 10^{-3}$ | ✅ |

### 3.2 Pre-Registered Gate Tally (G1–G6)

The gates as amended on 2026-12-23, after the R1 pilot and once after the launch: see the [Deviations Log](../tasks/m13_2_task_details.md#deviations-log).

| Gate | Status | Quantitative Evidence |
| --- | --- | --- |
| **G1** (free persistence on R2 A0, A1, A2) | ✅ **PASS** | Complete finite $t \in [0, 30]$; $B(0) \in [0.9962, 0.9969]$; $\max \lvert \Delta B \rvert / B_0 \le 8.29\times 10^{-4}$; $\max \lvert B_- \rvert / B_+ \approx 1.15\times 10^{-7}$ ($\le 1.16\times 10^{-7}$); $f_{\mathrm{core}} \ge 0.982$; $E_{\mathrm{abs}}/H_0 \le 0.198\%$; late $\bar r_{\mathrm{rms},B^+} = 0.4052\text{--}0.4053$ ($\lt 0.16\%$ from continuum $0.40582$). |
| **G2** (conservation, constraints, magnetic test) | ✅ **PASS** | Unsponged R2 $\Delta t$-halving ($T=4$) ledger drift $1.422\times 10^{-6} \to 4.621\times 10^{-8}$ (observed ratio $p = 4.94 \ge 1.8$); pre-projection norm $\le 5.82\times 10^{-9}$, tangency $\le 1.48\times 10^{-7}$; interior Gauss $\le 2.47\times 10^{-3}$, global Gauss $\le 6.18\times 10^{-3}$; `P268` equatorial magnetic-force test `err_F = 0.0`, `err_By = 0.0` (drop/flip mutations `0.1037` / `0.2073`). |
| **G3** (grid refinement R1 $\to$ R2) | ✅ **PASS** | Complete finite coverage on both; A0 initial energy error drops $5\times$ ($0.3106 \to 0.0621$); $H_0(\mathrm{R2, A2}) - H_0(\mathrm{R2, A0}) = +0.03813$ (finite-grid R2 A2 $26.7277$ sits slightly below the infinite-space lower bound $26.7748$ due to spacing bias); late-time radius shifts $0.527\%$ (A0) and $0.536\%$ (A2) ($\lt 5\%$). |
| **G4** (box isolation R1 $L=8$ vs R3 $L=12$) | ✅ **PASS** | Complete finite coverage and identical G1 pass on both boxes; late-time radius shifts $0.002337\%$ (A0) and $0.002335\%$ (A2) ($\lt 5\%$). |
| **G5** (exposing Derrick-collapse control C0) | ✅ **PASS** | Strictly finite throughout $T = 15$; finite downward charge-loss crossings ($B \lt 0.85 B_0$) bracketed in $(0.2477, 0.4954]$ on R1 (`B: 0.8832 -> -0.2622`) and $(0.2567, 0.5134]$ on R2 (`B: 0.9620 -> -0.5289`, after inward contraction to $r_{\mathrm{rms},B^+} = 0.715 r_0$ at $t=0.2567$); $>99.1\%$ of energy absorbed in sponge with $\min \phi_0 \to +0.9999$. |
| **G6** (independent audit) | ⚠️ **QUALITATIVE CORROBORATION (NOT LITERAL PASS)** | Both independent solvers qualitatively corroborate persistence (coupled) and collapse (C0), and Marvin independently recomputed gate metrics from all 556 recorded primary samples; logged protocol deviations (geodesic Velocity-Verlet vs RK2, vacuum ghosts, 4-test subset, raw D2 $B(0) = 0.860 / 0.935$ outside literal `[0.98, 1.02]`) mean G6 is recorded honestly as qualitative corroboration rather than a literal pass (§ 5). |

![M13.2 summary panel](../plots/m13_2_panel.png)

---

## 4. What Was Not Computed

- Measured QCD parameter ratios ($m_\pi/f_\pi \approx 1.5, m_V/f_\pi \approx 8.5$): all runs use the disclosed `v0.1.0` toy benchmark $(1, 1, \sqrt{3}, 15)$.
- Dynamical rotating solitons ($\Omega \gt 0$), multi-soliton ($B = 2$) scattering, electromagnetic $U(1)$ coupling, or quantum-loop / Casimir corrections.
- Inner radial quantile bounds (as noted in `m13_2_task_details.md`, `f_core` bounds outward dispersion beyond $2 r_0$, not inner central contraction).
- Perturbations without mirror symmetry: A0, A1 and A2 keep the three mirror planes of the grid, so no arm kicks a translation, a rotation or an odd-parity mode (maintainer note, 2026-12-23; the [maintainer review](m13_2_maintainer_review.md) ran one such kick).
- A1 on R1 or R3: the radial compression ran in three dimensions on R2 only, so G3 and G4 rest on A0 and A2 (maintainer note, 2026-12-23).
- No `MODELS.md` cell status is asserted here; maintainers decide row 4 at review.

---

## 5. Independent Adversarial Audit Record

Two independent audit passes were conducted (both preserved verbatim at `vantasnerdan/emergence@40355bba` and in Fleet project `emergence` entries `522`–`554`):

### 5.1 Independent Solver Pass (Separate Agent, Zero Primary Code Read)

Built from scratch from `m13_2_task_details.md` alone:

1. **3D Cartesian 2nd-order central FD + 2nd-order geodesic Velocity-Verlet** (`cartesian_3d_audit.py` on R1, `cartesian_3d_r2_audit.py` on R2; Dirichlet vacuum-ghost boundaries; older 4-test G1 subset using fixed-origin clipped signed second moment, without $B^+$ centroid or `f_core`):
   - Unsponged $\Delta t$-halving on R1 ($T=4$): exact 2nd-order convergence $p = 2.00$ ($1.112\times 10^{-5} \to 2.774\times 10^{-6}$).
   - **Disclosed coarse-grid R1 ($h=0.125$) misses & raw D2 $B(0)$ bias:** Raw 2nd-order `B(0) = 0.8600` (R1) / `0.9350` (R2) fails literal G1 `[0.98, 1.02]` before stepping due to $O(h^2)$ derivative-readout bias (unrenormalized). On coarse R1, A0/A2 also brushed the 4-test thresholds ($\min \phi_0 = -0.8954 / -0.8936$, A2 $\max \lvert \Delta B \rvert / B_0 = 5.008\%$, $\max \mathcal{G}_{\mathrm{rel}} = 0.0612 / 0.0629$).
   - **Resolution at R2 ($h=0.0833$):** All four subset metrics pass cleanly (`max_dB = 0.84% / 0.85%`, `phi0_min = -0.9588 / -0.9582`, `G_rel = 0.0107 / 0.0126`, ledger drift `2.38e-6 / 2.34e-6`, late-time A0 vs A2 radius agreeing to `0.015%`).
   - **C0 collapse (G5):** First D2 finite charge-loss crossings at $t = 0.30$ (`B = 0.49894`, R1) and $t = 0.288$ (`B = 0.74584`, R2), subsequently unwinding to $B = 0$, $\min \phi_0 \to +0.99996$, $99.55\%$ energy absorbed.
2. **$(1+1)$D staggered conservative radial PDE to $T = 100 f_\pi^{-1}$** (`radial_1d_audit.py`, scoped to spherical modes only):
   - **A0** ($\Delta r = 0.01$): $H: 26.75107 \to 26.75107$, ledger drift $3.06\times 10^{-12}$, $r_{\mathrm{rms}}: 0.40585 \to 0.40583$.
   - **A1** (5% radial compression, $\Delta r = 0.005$, 80,000 RK4 steps): $r_{\mathrm{rms}}$ rebounds to $1.070 r_0$, radiates $E_{\mathrm{abs}} = 0.054757$ ($0.00204267$ of initial $H$) into the sponge, and relaxes to near-static $r_{\mathrm{rms}}(100) = 0.405815$ (fitted $t \in [50, 100]$ slope $-1.765\times 10^{-9}$, ledger drift $4.70\times 10^{-13}$, $\mathcal{G}_{\mathrm{cons}} \le 6.87\times 10^{-4}$).
   - **C0** ($g_\omega = 0$): resolved inward contraction before loss of resolution — at $t = 0.35$, $r_{\mathrm{rms}} = 0.1718 / 0.1717$ with slopes $22.61 / 22.80$ ($B_{\mathrm{fd}} \approx 1$); at $t = 0.40$, $r_{\mathrm{rms}} = 0.1024 / 0.1022$ with slopes $55.68 / 57.77$; by $t = 0.45$, $B_{\mathrm{fd}} \approx -0.843 / -0.982$ (resolution lost; no post-loss slope scaling is claimed).

### 5.2 Independent Reviewer Verification (Marvin, GPT-6.3 Astra, Fleet Entries `522`–`554`)

- Independently verified all continuum $(3+1)$D signs and coefficients, independently reconstructed $t = 0$ D2 and D4 charges and D4 energies from `M13.1/solver_2`, and recomputed gate metrics from all **556 recorded primary samples** in `m13_2_results_v2.json` — confirming G1–G5 support (`G3: 0.526948% / 0.536270%`, `G4: 0.002337% / 0.002335%`, worst R2 global Gauss `0.00618324`).
- Caught and forced fixes for: (i) nonstandard bare `NaN`s in the three raw audit JSONs at `b6f91fe6` (resolved by strict RFC-8259 copies at `40355bba` with `allow_nan=False`, preserving `b6f91fe6` in history), (ii) post-loss unwrapped radial slope overclaim on C0 (dropped), (iii) Velocity-Verlet / D2 readout protocol deviations in G6 (kept honestly logged rather than patched post-hoc to force a green badge).
- **Agreed technical verdict:** None of the five § 5 verdict labels literally fits: primary sampled G1–G5 pass, while the pre-registered G6 second-order central-difference estimator reads $B_{\mathrm{D2}}(0) = 0.860$ on R1 before any time evolution (outside G1's $[0.98, 1.02]$ window), so G6 is logged as qualitative corroboration rather than a literal pass or an unresolved conflict. Supports a **finite-window bounded-persistence finding at disclosed toy Set A**; no formal § 5 `PERSISTS AT TOY BENCHMARK` badge is claimed.

---

## 6. Reproduction Commands

```bash
# 1. Verify shipped summary, P268 magnetic unit test, and primary G1-G5 gates (exit 0)
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py

# 2. Exposing mutation controls (every command must exit 1)
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --mutate mag_drop
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --mutate mag_flip
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --mutate gauss_blowup
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --mutate c0_pinned

# 3. Full raw JSON sample-level recomputation (against pinned m13_2_results_v2.json; sample-only mutations must exit 1)
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --full-json m13_2_results_v2.json
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --full-json m13_2_results_v2.json --mutate sample_gauss_blowup
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --full-json m13_2_results_v2.json --mutate sample_drop_interior
python3 -B openwave/xperiments/m13_emergence/research/scripts/m13_2_replay.py --full-json m13_2_results_v2.json --mutate sample_empty
```
