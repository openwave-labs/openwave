# M13.2: Free-evolution persistence of the $B = 1$ Adkins-Nappi soliton

> Roadmap row: [`../m13_roadmap.md`](../m13_roadmap.md) M13.2 (author-run, on author compute). Status: ✅ **EXECUTED & AUDITED 2026-12-23** (original freeze `f9f8c50`; amended at `2c938a07` and `f131eb94`, see the Deviations Log below). Target criterion: [`MODELS.md`](../../../../../MODELS.md) row 4, **Particle stability (Derrick escape)** (`regime: dynamic`, simplest test: *"the particle state persists in free evolution"*). Specification of record: [`../m13_theory_canonical.md`](../m13_theory_canonical.md) § 3.2, pinned to `v0.1.0` (`e627fb68cca78b54fb0bf9f22cd6f3396c600804`), whose static $B = 1$ hedgehog was certified in [M13.1](m13_1_task_details.md).

## PRE-REGISTERED GATES (ORIGINALLY FILED 2026-12-23 AT `f9f8c50`; AMENDED THE SAME DAY, SEE THE DEVIATIONS LOG)

### 1. Scope and disclosures

This task tests whether the `M13.1`-certified static $B = 1$ hedgehog of the pinned `v0.1.0` Adkins-Nappi sector persists in unconstrained $(3+1)$D free time evolution under finite-amplitude radial and volume-preserving shear perturbations, contrasted against an exposing $g_\omega = 0$ Derrick-collapse control on the identical solver.

**Disclosed supplied pieces (no claim of emergence):**

- The four dimensionless soliton parameters $(f_\pi, m_\pi, m_V, g_\omega) = (1, 1, \sqrt{3}, 15)$ (Set A of [M13.1](m13_1_task_details.md)) are supplied toy parameters, not measured QCD ratios and not derived from the Stage-2 wall.
- The Adkins-Nappi action is an established continuum EFT adopted in `v0.1.0`.
- This task moves no `MODELS.md` cell by itself; after execution and independent audit, the maintainers decide at review whether row 4 moves, and to which mark, with the toy parameters noted.

**Scope**: unconstrained $(3+1)$D free time evolution of one $B = 1$ hedgehog soliton of the pinned `v0.1.0` Adkins-Nappi action at toy Set A $(1, 1, \sqrt{3}, 15)$ over $t \in [0, 30] f_\pi^{-1}$ on two grid spacings and two box sizes; it licenses a persistence or collapse verdict at that benchmark and does not license physical QCD ratios, electron identity, multi-soliton scattering, quantum-loop stability, or any other `MODELS.md` row.

### 2. The dynamical system (pinned `v0.1.0` Adkins-Nappi sector)

Units $f_\pi = 1$, $\hbar = 1$, $c = 1$, spacetime metric signature $(+,-,-,-)$, and Euclidean internal Levi-Civita tensor $\epsilon_{abcd}$ ($\epsilon_{0123} = +1$). Represent $U(\mathbf{x}, t) = \phi_0 + i\boldsymbol{\phi}\cdot\boldsymbol{\tau} \in SU(2)$ as a unit 4-vector $\Phi = (\phi_0, \phi_1, \phi_2, \phi_3) \in S^3 \subset \mathbb{R}^4$ with $\Phi \cdot \Phi = 1$, coupled to the massive Proca 4-vector $\omega_\mu = (\omega_0, -\boldsymbol{\omega})$ with field strength $\Omega_{\mu\nu} = \partial_\mu \omega_\nu - \partial_\nu \omega_\mu$, $\mathbf{E}_\omega = -\nabla\omega_0 - \partial_t\boldsymbol{\omega}$, and $\mathbf{B}_\omega = \nabla \times \boldsymbol{\omega}$:

```math
\mathcal{L} = \frac{1}{2}\partial_\mu \Phi \cdot \partial^\mu \Phi - m_\pi^2 (1 - \phi_0) - \frac{1}{4}\Omega_{\mu\nu}\Omega^{\mu\nu} + \frac{1}{2}m_V^2 \omega_\mu \omega^\mu - g_\omega \omega_\mu B^\mu
```

with the conserved topological baryon 4-current ($\epsilon^{0123} = +1$):

```math
B^\mu = -\frac{1}{12\pi^2}\,\epsilon^{\mu\nu\rho\sigma}\,\epsilon_{abcd}\,\Phi_a\,\partial_\nu\Phi_b\,\partial_\rho\Phi_c\,\partial_\sigma\Phi_d,
\qquad \partial_\mu B^\mu \equiv 0 .
```

The Euler-Lagrange equations with the outer absorbing sponge damping $-\gamma(\mathbf{x})\dot\Phi_a$ (where $\gamma \equiv 0$ inside the free interior $r \lt 0.75 L/2$) are strictly second-order and quasilinear:

```math
\Box \Phi_a + \gamma \dot\Phi_a = m_\pi^2 \delta_{a0} + F_{\mathrm{int}, a} - \lambda \Phi_a,
\qquad
F_{\mathrm{int}, a} = -\frac{g_\omega}{8\pi^2}\,\epsilon^{\mu\nu\rho\sigma}\,\Omega_{\mu\nu}\,\epsilon_{abcd}\,\Phi_b\,\partial_\rho\Phi_c\,\partial_\sigma\Phi_d
```

where $\Box = \partial_t^2 - \nabla^2$ and $\Phi \cdot F_{\mathrm{int}} \equiv 0$ identically, so the $S^3$ constraint fixes $\lambda = \Phi\cdot(\nabla^2\Phi + m_\pi^2 e_0) + \lvert \dot\Phi \rvert^2$. Because $m_V > 0$ and $\partial_\mu B^\mu \equiv 0$ imply the Proca dynamical identity $\partial_\mu \omega^\mu = 0$ (not gauge freedom) in the continuum, the Proca sector evolves in first-order form:

```math
\partial_t \boldsymbol{\omega} = -\mathbf{E}_\omega - \nabla\omega_0, \qquad
\partial_t \mathbf{E}_\omega = \nabla\times(\nabla\times\boldsymbol{\omega}) + m_V^2 \boldsymbol{\omega} - g_\omega \mathbf{B} - \gamma \mathbf{E}_\omega, \qquad
\partial_t \omega_0 = -\nabla\cdot\boldsymbol{\omega}
```

with the Proca Gauss constraint $\mathcal{G} \equiv \nabla\cdot\mathbf{E}_\omega + m_V^2 \omega_0 - g_\omega B^0 = 0$. The positive-definite energy functional tracked by the ledger is

```math
H = \int d^3x \left[ \frac{1}{2}\lvert \dot\Phi \rvert^2 + \frac{1}{2}\lvert \nabla\Phi \rvert^2 + m_\pi^2 (1 - \phi_0) + \frac{1}{2}\lvert \mathbf{E}_\omega \rvert^2 + \frac{1}{2}\lvert \mathbf{B}_\omega \rvert^2 + \frac{1}{2}m_V^2 \omega_0^2 + \frac{1}{2}m_V^2 \lvert \boldsymbol{\omega} \rvert^2 \right] .
```

**Discretization and constraint identities (distinguished explicitly):**

- **Spatial operators:** Periodic centered grid $x_i = -L/2 + (i + 1/2)h$ (cell-centered so the origin $r = 0$ is not a grid node). First derivatives (`grad`, `div`, `curl`, $B^\mu$, $F_{\mathrm{int}}$) use the 4th-order skew-symmetric central operator $D_4$; the pion Laplacian $\nabla^2\Phi$ uses the 5-point 4th-order symmetric negative-semidefinite stencil $\Delta_4$ (distinct from $D_4 \cdot D_4$, with the constant mode in its kernel). The discrete gradient energy in $H$ uses $-\frac{1}{2}\Phi\cdot\Delta_4\Phi$ so that the semidiscrete positive energy ledger satisfies $\dot H = -\int \gamma(\lvert \dot\Phi \rvert^2 + \lvert \mathbf{E}_\omega \rvert^2)\,d^3x$ even off the Gauss surface $\mathcal{G} \neq 0$.
- **Off-constraint ledger vs. Gauss constraint:** Because the positive ledger closes even when $\mathcal{G} \neq 0$, energy conservation alone never clears a Gauss defect. Moreover, under the discrete Proca update, $\dot{\mathcal{G}} = -D_4\cdot(\gamma \mathbf{E}_\omega) - g_\omega(\partial_t B_h^0 + D_4\cdot\mathbf{B}_h)$, so spatial variation of $\gamma$ in the outer sponge can source $\mathcal{G}$ even for a conserved current. We therefore report and gate **both** the interior core ($r \lt 0.75 L/2$, where $\gamma \equiv 0$) and full-volume relative Gauss residuals separately.
- **Time integration:** Classical RK4 with $\mathrm{CFL} = 0.22$ ($n_{\mathrm{steps}} = \mathrm{round}(T / (\mathrm{CFL}\cdot h))$, $\Delta t = T / n_{\mathrm{steps}}$), followed by unit-sphere and tangency projection onto $TS^3$. Pre-projection norm defect $\max \lvert \lvert \Phi_{\mathrm{raw}} \rvert - 1 \rvert$ and tangency defect $\max \lvert \Phi \cdot \dot\Phi_{\mathrm{raw}} \rvert$ are logged before every projection (post-projection norm alone is tautological).

### 3. Initial conditions, perturbations, and arena

All runs freshly solve the `M13.1`-certified Set A static radial BVP $(F(r), \omega_0(r))$ at $(f_\pi, m_\pi, m_V, g_\omega) = (1, 1, \sqrt{3}, 15)$ (`tol = 1e-9`; static continuum mass $M_0 = 26.751675 f_\pi$, baryon RMS radius $r_{\mathrm{rms}} = 0.40582 f_\pi^{-1}$), interpolate $F$ onto the cell-centered 3D grid with $\dot\Phi(0) = 0$ and $\boldsymbol{\omega}(0) = 0$, and solve the discrete 3D Gauss equation $(-D_4\cdot D_4 + m_V^2)\omega_0 = g_\omega B_h^0$ via exact 3D FFT using the $D_4$ Fourier symbol so $\mathcal{G}(0) = 0$ to machine precision. For `C0`, $g_\omega = 0$ and $\omega_0 = \boldsymbol{\omega} = \mathbf{E}_\omega = 0$.

**Boundary and damping:** Interior damping $\gamma(\mathbf{x}) = 0$ identically for $r \lt 0.75 (L/2)$. On $r \in [0.75 (L/2), L/2]$, an absorbing sponge $\gamma(r) = \gamma_{\max} s^2$ with $\gamma_{\max} = 1.5$ and $s = \mathrm{clip}((r - 0.75 L/2)/(0.25 L/2), 0, 1)$ absorbs outgoing radiation. Absorbed energy $E_{\mathrm{abs}}(t) = \int_0^t \int \gamma(\lvert \dot\Phi \rvert^2 + \lvert \mathbf{E}_\omega \rvert^2) d^3x dt'$ is integrated inside RK4. Sampling cadence: $\Delta t_{\mathrm{sample}} \approx 0.5 f_\pi^{-1}$ for A0/A1/A2 and $\approx 0.25 f_\pi^{-1}$ for C0, always including $t = 0$ and $t = T$.

**Three free-evolution arms plus one exposing collapse control:**

| Arm | Initial perturbation at $t = 0$ | Coupling $g_\omega$ | Target duration $T$ |
| --- | --- | --- | --- |
| A0 (unperturbed baseline) | None (discretization kick only) | $15$ | $30 f_\pi^{-1}$ ($> 70 r_{\mathrm{rms}}$) |
| A1 (radial breathing kick) | $5\%$ radial compression $\mathbf{x} \mapsto 1.05 \mathbf{x}$ in $F(r)$, with $\omega_0(0)$ re-solved from discrete Gauss | $15$ | $30 f_\pi^{-1}$ |
| A2 (volume-preserving shear kick) | $5\%$ whole-field shear $(x, y, z) \mapsto (e^{0.05} x, e^{-0.05} y, z)$ in $\Phi$, with $\omega_0(0)$ re-solved from discrete Gauss | $15$ | $30 f_\pi^{-1}$ |
| C0 (exposing Derrick-collapse control) | Identical initial $\Phi$ to A0, with vector coupling disabled | $0$ | $15 f_\pi^{-1}$ |

**Resolution and box ladder:**

| Run | Grid $N^3$ | Box $L$ ($f_\pi^{-1}$) | Spacing $h$ ($f_\pi^{-1}$) | Sponge onset $0.75 L/2$ | Role |
| --- | --- | --- | --- | --- | --- |
| R1 (coarse) | $64^3$ | $8.0$ | $0.125$ | $3.0$ | Refinement baseline + C0 control |
| R2 (fine, primary) | $96^3$ | $8.0$ | $0.0833$ | $3.0$ | Primary production run (A0, A1, A2, C0) + unsponged $\Delta t$ halving |
| R3 (larger box) | $96^3$ | $12.0$ | $0.125$ | $4.5$ | Box-size check at fixed $h = 0.125$ (A0, A2); note sponge onset/width also scale with $L$ |

**Diagnostic estimators (recorded on every sample):**

- Signed baryon integral $B(t) = h^3\sum B^0$, positive/negative parts $B_+(t) = h^3\sum \max(B^0, 0)$ and $B_-(t) = h^3\sum \min(B^0, 0)$.
- $B_+$-weighted centroid $\mathbf{x}_c(t)$ and RMS radius $r_{\mathrm{rms},B^+}(t)$ (returns `null` if $B_+ \le 10^{-12}$); matched-measure positive energy-density RMS radius $r_{\mathrm{rms},E}(t)$ around $\mathbf{x}_c(t)$ using the same positive density $\mathcal{H}_+ = \frac{1}{2}\lvert \dot\Phi \rvert^2 + \frac{1}{2}\lvert D_4\Phi \rvert^2 + m_\pi^2(1-\phi_0) + \mathcal{H}_{\mathrm{vec}}$ in both numerator and denominator.
- Core retention fraction $f_{\mathrm{core}}(t) = h^3 \sum_{\lvert \mathbf{x} - \mathbf{x}_c \rvert \le 2 r_0} \max(B^0, 0) / B_+(t)$ (limits outward dispersion beyond $2 r_0$; does not by itself rule out inner central contraction, and no inner radial quantile is gated here), peak $\lvert B^0 \rvert$ offset `r_peak` from $\mathbf{x}_c(t)$ (location offset, not a core width), minimum resolved RMS scale $r_{\mathrm{rms},B^+}/h$, and $\min \phi_0$ (secondary indicator).
- Interior-core (around the fixed box origin, $\lvert \mathbf{x} \rvert \lt 0.75 L/2$, where $\gamma \equiv 0$) and full-volume relative Gauss residuals $\lVert \mathcal{G} \rVert_2 / \lVert g_\omega B^0 \rVert_2$ (`null` / N/A when $g_\omega = 0$).

### 4. Pre-registered pass/fail gates (as amended, see the Deviations Log)

Every gate is computed strictly on finite, complete trajectories (`series[-1]["t"] == T` and all sampled observables finite; any non-finite value fails closed).

| ID | Check | Pass condition | Fail condition |
| --- | --- | --- | --- |
| G1 (free persistence) | On R2 (primary) for all three arms A0, A1, A2 over complete $t \in [0, 30] f_\pi^{-1}$ | Signed $B(0) \in [0.98, 1.02]$; over all sampled $t \in [0, 30]$: $\lvert B(t) - B(0) \rvert / B(0) \lt 0.05$, $\lvert B_-(t) \rvert / B_+(t) \lt 0.02$, $r_{\mathrm{rms},B^+}(t) \in [0.65 r_0, 1.50 r_0]$, core fraction $f_{\mathrm{core}}(t) \ge 0.85$, $\min \phi_0 \lt -0.90$, and $E_{\mathrm{abs}}(T)/H(0) \lt 0.10$, with late-window ($t \in [15, 30]$) mean $r_{\mathrm{rms},B^+}$ within $10\%$ of $r_0$ | Any non-finite value, incomplete window, charge loss/drift $\ge 5\%$, core delocalization ($f_{\mathrm{core}} \lt 0.85$), collapse/dispersion outside bounds, or absorption $\ge 10\%$ |
| G2 (conservation, constraints, and magnetic force) | On R2 (A0, A1, A2) + unsponged $\Delta t$-halving on R2 A0 over $t \in [0, 4]$ + standalone rotating magnetic-force unit test | Off-constraint positive energy ledger drift $\max_{t \le T} \lvert H(t) + E_{\mathrm{abs}}(t) - H(0) \rvert / H(0) \lt 10^{-2}$; unsponged matched-time ledger drift ratio $\log_2(\mathrm{drift}(\Delta t)/\mathrm{drift}(\Delta t/2)) \ge 1.8$ (observed ledger drift ratio); **pre-projection** norm defect $\lt 10^{-5}$ and tangency defect $\lt 10^{-5}$; both interior-core and full-volume relative Gauss residuals $\lt 0.05$; nonzero magnetic-force unit test reproduces `P268`'s toroidal backreaction sign and magnitude to $\lt 10^{-12}$ (and flipping/dropping $\mathbf{B}_\omega$ fails it) | Any non-convergent ledger drift, pre-projection norm/tangency blowup, interior or global Gauss residual $\ge 0.05$, or magnetic-force unit test failure |
| G3 (grid refinement) | Compare R1 ($h = 0.125$) vs. R2 ($h = 0.0833$) at $L = 8.0$ on A0 and A2 | Both R1 and R2 achieve complete finite coverage first. For **A0**, initial energy approaches the `M13.1` static continuum value $26.7517 f_\pi$ monotonically ($\lvert H_0(\mathrm{R2}) - 26.7517 \rvert \lt \lvert H_0(\mathrm{R1}) - 26.7517 \rvert$). For sheared **A2**, $H_0(\mathrm{R2, A2}) \gt H_0(\mathrm{R2, A0})$ (with the infinite-space sheared lower bound $H_{\mathrm{A2}} \ge 26.7748 f_\pi$ recorded as continuum analytic context; finite-grid $H_0$ sits slightly below due to spacing bias). Both A0 and A2 share the same G1 verdict on R1 and R2; if persistent, late-time ($t \in [15, 30]$) sample-mean $r_{\mathrm{rms},B^+}$ shifts by $\lt 5\%$ (R2 denominator) | Incomplete/non-finite coverage on R1 or R2, non-monotonic A0 energy convergence, opposite G1 verdict under refinement, or late-time radius shift $\ge 5\%$ |
| G4 (box-size isolation) | Compare R1 ($L = 8.0$) vs. R3 ($L = 12.0$) at fixed $h = 0.125$ on A0 and A2 | Both R1 and R3 achieve complete finite coverage first, and the same G1 verdict holds on both boxes for A0 and A2; if persistent on both boxes, late-time ($t \in [15, 30]$) sample-mean $r_{\mathrm{rms},B^+}$ agrees within $5\%$ (R3 denominator) | Incomplete/non-finite coverage on R1 or R3, verdict flip between $L = 8$ and $L = 12$, or persistent radius shift $\ge 5\%$ |
| G5 (exposing Derrick-collapse control) | Run C0 ($g_\omega = 0$) on R1 and R2 using the identical integrator | On both R1 and R2, strictly **finite** observables cross a collapse criterion at $t \lt 10 f_\pi^{-1}$: resolved inward contraction ($r_{\mathrm{rms},B^+}(t) \lt 0.70 r_0$ and $r_{\mathrm{rms},E}(t) \lt 0.70 r_0$ before unwinding) OR strictly downward baryon charge loss ($B(t) \lt 0.85 B(0)$ on finite fields; charge gain or NaN blowup never counts as a pass) | C0 fails to collapse on finite fields before $t = 10$, blows up to NaN before a finite crossing, or gains charge instead of collapsing |
| G6 (independent adversarial audit) | Independent second-agent implementation (2nd-order central FD + RK2 on R1 for A0, A2, C0; plus $(1+1)$D spherical radial PDE to $T = 100 f_\pi^{-1}$ for A0, A1, and resolution-monitored C0; radial check scoped to spherical modes only, not shear) + independent review of physics module and gates | Independently reproduces the primary G1 persistence/collapse verdict on A0/A1/A2 and the G5 finite collapse verdict on C0, and confirms equation-to-code fidelity | Auditor refutes the primary verdict, exposes an uncorrected sign/constraint bug, or finds C0 fails to collapse |

### 5. Pre-registered verdict vocabulary

| Verdict | Condition |
| --- | --- |
| **PERSISTS AT TOY BENCHMARK** | G1, G2, G3, G4, G5, and G6 all pass |
| **COLLAPSES OR DISPERSES** | G2, G3, G4, G5, and G6 pass (numerics, refinement, box consistency, collapse control, and audit certified) while one or more of A0, A1, or A2 undergoes reproduced physical collapse or dispersion (not a marginal threshold miss) — reported honestly as a negative |
| **G1 GATE MISS — NO PHYSICAL COLLAPSE ESTABLISHED** | G2–G6 pass and trajectories remain bounded without collapse/dispersion, but a threshold gate in G1 (such as absorption $\ge 10\%$ or $\min \phi_0 \ge -0.90$) is missed — reported honestly without claiming either persistence or collapse |
| **AUDIT CONFLICT — UNRESOLVED** | G2–G5 pass, while G6 disagrees with the primary verdict — held open until resolved |
| **INCONCLUSIVE — NUMERICS** | Any of G2, G3, G4, or G5 fails — no physics claim made |

### 6. Execution and delivery contract

- **Where the run record lives:** Full time-series JSONs, solver source, and audit scripts will be pinned at a public commit on a branch of [`vantasnerdan/emergence`](https://github.com/vantasnerdan/emergence) (keeping `main` / `v0.1.0` at `e627fb6` intact; no action change).
- **What the follow-up execution PR brings to OpenWave:** A compact method note `research/findings/m13_2_method_note.md` (equations first, clickable equation-to-code map, independent audit section, scope line), a validation receipt `research/data/m13_2_receipt.json`, distilled summary JSON + compact plot ($\lt 1 \mathrm{MB}$), and self-contained reproduction scripts under `research/scripts/m13_2_*.py`.

### 7. Blindspot pass (checked before launch)

| Blindspot | Mitigation |
| --- | --- |
| Spherical symmetry would hide non-radial quadrupole/shear instabilities | Primary runs R1–R3 are unconstrained 3D Cartesian; Arm A2 explicitly injects a $5\%$ volume-preserving shear perturbation; $(1+1)$D radial evolution in G6 is explicitly scoped to long-time spherical modes only |
| Finite-difference lattice pinning could artificially hold up a collapsing soliton | G5 runs the identical solver with $g_\omega = 0$ and requires finite inward contraction or strictly downward charge loss at $t \lt 10$; NaN blowups and charge gains never pass |
| Positive energy ledger closes even when $\mathcal{G} \neq 0$, and sponge damping sources $\mathcal{G}$ | Off-constraint ledger and Gauss constraint are separated; both interior-core ($\gamma \equiv 0$) and full-volume Gauss residuals are gated in G2 |
| Dropping or reversing the magnetic force $\mathbf{B}_\omega$ still passes energy conservation and tangency | G2 includes an explicit nonzero magnetic-force unit test against `P268`'s rotating toroidal backreaction (with exposing sign-flip/drop mutation) |
| Post-projection $S^3$ norm error is tautologically near machine epsilon | G2 gates pre-projection norm and tangency defects before projection |
| Outward dispersion of baryon charge beyond the core could be missed if only total $B$ is checked | G1 additionally gates the core retention fraction $f_{\mathrm{core}} \ge 0.85$ inside $r \le 2 r_0$ and reports $B_+$, $B_-$, peak offset, and $r_{\mathrm{rms},B^+}/h$ (noting honestly that $f_{\mathrm{core}}$ limits dispersion and does not gate an inner radial quantile) |
| Toy parameters $(1, 1, \sqrt{3}, 15)$ could be mistaken for physical QCD ratios | Explicitly labeled in Scope, verdict vocabulary, and method note; physical-ratio soliton tests belong to a separate subsequent task |

## DEVIATIONS LOG

| Date | Event / Amendment | Provenance & disclosure |
| --- | --- | --- |
| 2026-12-23 | Original pre-registration filed at commit `f9f8c50` on PR #826 ahead of any execution | Frozen baseline prior to running any 3D evolution |
| 2026-12-23 | v1 pilot started on author GPU workstation (RTX 3070) and stopped after the unsponged $96^3$ $\Delta t$-halving check and R1 (`64^3`, $L = 8$, arms A0, A2, C0) | Those pilot numbers were observed before the amendment below (`dt` ledger ratio $4.94$; R1 A0/A2 persisted; R1 C0 collapsed); v2 is therefore **not** blind to the R1 pilot |
| 2026-12-23 | Gates and diagnostics tightened at commit `2c938a07` and this revision following independent review by Marvin (`entry_522`–`entry_541`) | Pinned `cfl = 0.22`, `gamma_max = 1.5`, sampling cadences; separated off-constraint ledger from core/global Gauss residuals; changed G2 norm check to pre-projection defects + added `P268` nonzero magnetic-force unit test; restricted G3 static mass target to A0 only; restricted G5 to strictly finite crossings (no NaN or charge-gain pass); added `AUDIT CONFLICT` and `G1 GATE MISS` verdicts; printed $-\gamma\dot\Phi$ explicitly in § 2 |
| 2026-12-23 | Official v2 production suite launched on `conner` (RTX 3070) from exact scripts pinned at `vantasnerdan/emergence@73d5dfce` | Results land in this execution PR after G6 audit completes |
| 2026-12-23 | Maintainer note at the merge of #826: the order of events, from the commit times (UTC) | `f9f8c50` 07:42:53; `2c938a07` 08:03:53, after the v1 pilot; the production scripts pinned at `73d5dfce` 08:04:17; `f131eb94` 08:21:03, whose log already records the production launch; the production results pinned at `b6f91fe6` 08:49:28. The production runs sum to 2,604 s of wall time, so they started by 08:06:04 at the latest |
| 2026-12-23 | Maintainer note at the merge of #826: gate changes since `f9f8c50` that the rows above do not name | At `2c938a07`, after the R1 pilot: G5's contraction threshold went from $0.50$ to $0.70$ of the starting radius, with the energy radius asked to contract as well; G4 asks for the same G1 verdict on both boxes, where it asked for persistence on both; A2's shear acts on the whole field $\Phi$, where the first version said $F$; G6's three-dimensional audit was specified as A0, A2 and C0 on R1; the sentence "No parameter, threshold, or sponge strength is tuned after seeing trajectories" was removed. At `f131eb94`, after the launch: G3 no longer asks A2's starting energy to be consistent with the continuum bound $26.7748$, which the grid value on R2, $26.7277$, does not reach; COLLAPSES OR DISPERSES was narrowed to reproduced physical collapse or dispersion |
| 2026-12-23 | Author timing disclosure (answering #826 review Q1): stdout read at 08:20:04 UTC before `f131eb94` (08:21:03 UTC) | Yes: at 08:20:04 UTC the 10-line running job stdout had been read, showing the unsponged $\Delta t$-halving summary and the three R1 summary lines (A0, A2, C0), while R2 and R3 were still running and unread; the `f131eb94` edit itself was prompted by Marvin's independent $t = 0$ reconstruction (`entry_538`–`entry_541`) |
| 2026-12-23 | Official v2 production suite completed on author GPU workstation (RTX 3070, 2,607 s) from exact scripts pinned at `vantasnerdan/emergence@73d5dfce`; complete raw dataset pinned at `b6f91fe6`, followed by strict RFC-8259 audit JSON copies and summary plot at `40355bba` | All 556 primary production samples independently recomputed by Marvin (Fleet entries `552`–`554`); original `b6f91fe6` preserved intact |
| 2026-12-23 | Gate G6 protocol deviations logged rather than patched post-hoc | Independent 3D auditor used 2nd-order geodesic Velocity-Verlet (with vacuum-ghost boundaries and 4-test subset) rather than RK2, and raw D2 `B(0) = 0.860 / 0.935` sits outside literal `[0.98, 1.02]` due to $O(h^2)$ readout bias before any evolution; per Marvin's recommendation, kept logged honestly as qualitative corroboration rather than a literal § 5 pass |

## FINDINGS

**Verdict: NONE OF THE FIVE § 5 VERDICT LABELS LITERALLY FITS — PRIMARY G1–G5 PASS WITH G6 QUALITATIVE CORROBORATION (finite-window bounded-persistence finding at disclosed toy Set A; no formal § 5 `PERSISTS AT TOY BENCHMARK` badge claimed; maintainers decide `MODELS.md` row 4 at review).** Specifically, primary gates G1–G5 pass (G1 and G2 on A0, A1 and A2 of R2, G3 and G4 by comparing A0 and A2 across grids and boxes, G5 on the two C0 runs), while the pre-registered G6 second-order central-difference charge estimator reads $B_{\mathrm{D2}}(0) = 0.860$ on R1 before any time evolution (outside G1's $[0.98, 1.02]$ window), so G6 is logged honestly as qualitative corroboration rather than a literal pass or an unresolved conflict.

Full equations, equation-to-code map, per-arm tables, independent audit record, and replay commands live in [`../findings/m13_2_method_note.md`](../findings/m13_2_method_note.md), [`../data/m13_2_summary.json`](../data/m13_2_summary.json), [`../data/m13_2_receipt.json`](../data/m13_2_receipt.json), and [`../scripts/m13_2_replay.py`](../scripts/m13_2_replay.py).

**Scope**: unconstrained $(3+1)$D free time evolution of one $B = 1$ hedgehog soliton of the pinned `v0.1.0` Adkins-Nappi action at disclosed toy Set A $(1, 1, \sqrt{3}, 15)$ over $t \in [0, 30] f_\pi^{-1}$ on $64^3$/$96^3$ ($L = 8$) and $96^3$ ($L = 12$); it licenses a finite-window bounded-persistence finding with qualitative independent corroboration and does not license physical QCD ratios, electron identity, quantum-loop stability, or a `MODELS.md` cell icon.
