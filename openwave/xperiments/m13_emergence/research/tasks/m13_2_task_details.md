# M13.2: Free-evolution persistence of the $B = 1$ Adkins-Nappi soliton

> Roadmap row: [`../m13_roadmap.md`](../m13_roadmap.md) M13.2 (author-run, on author compute). Status: 🚧 **PRE-REGISTERED 2026-12-23**, not run. Target criterion: [`MODELS.md`](../../../../../MODELS.md) row 4, **Particle stability (Derrick escape)** (`regime: dynamic`, simplest test: *"the particle state persists in free evolution"*). Specification of record: [`../m13_theory_canonical.md`](../m13_theory_canonical.md) § 3.2, pinned to `v0.1.0` (`e627fb68cca78b54fb0bf9f22cd6f3396c600804`), whose static $B = 1$ hedgehog was certified in [M13.1](m13_1_task_details.md).

## PRE-REGISTERED GATES (FILED 2026-12-23, BEFORE ANY EXECUTION)

### 1. Scope and disclosures

This task tests whether the `M13.1`-certified static $B = 1$ hedgehog of the pinned `v0.1.0` Adkins-Nappi sector persists in unconstrained $(3+1)$D free time evolution under finite-amplitude radial and volume-preserving shear perturbations, contrasted against an exposing $g_\omega = 0$ Derrick-collapse control on the identical solver.

**Disclosed supplied pieces (no claim of emergence):**
- The four dimensionless soliton parameters $(f_\pi, m_\pi, m_V, g_\omega) = (1, 1, \sqrt{3}, 15)$ (Set A of [M13.1](m13_1_task_details.md)) are supplied toy parameters, not measured QCD ratios and not derived from the Stage-2 wall.
- The Adkins-Nappi action is an established continuum EFT adopted in `v0.1.0`.
- This task moves no `MODELS.md` cell by itself; after execution and independent audit, the maintainers decide at review whether the result earns ⚠️ partial (noting the toy parameters) or ✅ on row 4.

**Scope**: unconstrained $(3+1)$D free time evolution of one $B = 1$ hedgehog soliton of the pinned `v0.1.0` Adkins-Nappi action at toy Set A $(1, 1, \sqrt{3}, 15)$ over $t \in [0, 30] f_\pi^{-1}$ on two grid spacings and two box sizes; it licenses a persistence or collapse verdict at that benchmark and does not license physical QCD ratios, electron identity, multi-soliton scattering, quantum-loop stability, or any other `MODELS.md` row.

### 2. The dynamical system (pinned `v0.1.0` Adkins-Nappi sector)

Units $f_\pi = 1$, $\hbar = 1$, $c = 1$, metric signature $(+,-,-,-)$. Represent $U(\mathbf{x}, t) = \phi_0 + i\boldsymbol{\phi}\cdot\boldsymbol{\tau} \in SU(2)$ as a unit 4-vector $\Phi = (\phi_0, \phi_1, \phi_2, \phi_3) \in S^3 \subset \mathbb{R}^4$ with $\Phi \cdot \Phi = 1$, coupled to the massive Proca 4-vector $\omega_\mu = (\omega_0, -\boldsymbol{\omega})$ with field strength $\Omega_{\mu\nu} = \partial_\mu \omega_\nu - \partial_\nu \omega_\mu$, $\mathbf{E}_\omega = -\nabla\omega_0 - \partial_t\boldsymbol{\omega}$, and $\mathbf{B}_\omega = \nabla \times \boldsymbol{\omega}$:

```math
\mathcal{L} = \frac{1}{2}\partial_\mu \Phi \cdot \partial^\mu \Phi - m_\pi^2 (1 - \phi_0) - \frac{1}{4}\Omega_{\mu\nu}\Omega^{\mu\nu} + \frac{1}{2}m_V^2 \omega_\mu \omega^\mu - g_\omega \omega_\mu B^\mu
```

with the conserved topological baryon 4-current ($\epsilon^{0123} = +1$, $\epsilon_{0123} = +1$):

```math
B^\mu = -\frac{1}{12\pi^2}\,\epsilon^{\mu\nu\rho\sigma}\,\epsilon_{abcd}\,\Phi_a\,\partial_\nu\Phi_b\,\partial_\rho\Phi_c\,\partial_\sigma\Phi_d,
\qquad \partial_\mu B^\mu \equiv 0 .
```

The Euler-Lagrange equations are strictly second-order, quasilinear, and ghost-free (verified symbolically in SymPy against both the static `P264`/`P268` equation and the rotating toroidal backreaction of `P268`):

```math
\Box \Phi_a = m_\pi^2 \delta_{a0} + F_{\mathrm{int}, a} - \lambda \Phi_a,
\qquad
F_{\mathrm{int}, a} = -\frac{g_\omega}{8\pi^2}\,\epsilon^{\mu\nu\rho\sigma}\,\Omega_{\mu\nu}\,\epsilon_{abcd}\,\Phi_b\,\partial_\rho\Phi_c\,\partial_\sigma\Phi_d
```

where $\Box = \partial_t^2 - \nabla^2$ and $\Phi \cdot F_{\mathrm{int}} \equiv 0$ identically, so the $S^3$ constraint fixes $\lambda = \Phi\cdot(\nabla^2\Phi + m_\pi^2 e_0) + \lvert \dot\Phi \rvert^2$. Because $m_V > 0$ and $\partial_\mu B^\mu \equiv 0$ imply the Lorenz condition $\partial_\mu \omega^\mu = 0$ identically, the Proca sector evolves in first-order Hamiltonian form:

```math
\partial_t \boldsymbol{\omega} = -\mathbf{E}_\omega - \nabla\omega_0, \qquad
\partial_t \mathbf{E}_\omega = \nabla\times(\nabla\times\boldsymbol{\omega}) + m_V^2 \boldsymbol{\omega} - g_\omega \mathbf{B}, \qquad
\partial_t \omega_0 = -\nabla\cdot\boldsymbol{\omega}
```

with the Proca Gauss constraint $\mathcal{G} \equiv \nabla\cdot\mathbf{E}_\omega + m_V^2 \omega_0 - g_\omega B^0 = 0$ initialized at $t = 0$ and tracked throughout the run. On the constraint surface $\mathcal{G} = 0$, the canonical Hamiltonian is strictly positive definite:

```math
H = \int d^3x \left[ \frac{1}{2}\lvert \dot\Phi \rvert^2 + \frac{1}{2}\lvert \nabla\Phi \rvert^2 + m_\pi^2 (1 - \phi_0) + \frac{1}{2}\lvert \mathbf{E}_\omega \rvert^2 + \frac{1}{2}\lvert \mathbf{B}_\omega \rvert^2 + \frac{1}{2}m_V^2 \omega_0^2 + \frac{1}{2}m_V^2 \lvert \boldsymbol{\omega} \rvert^2 \right] .
```

### 3. Initial conditions, perturbations, and arena

All runs start from the `M13.1`-certified Set A static hedgehog profile $(F(r), \omega_0(r))$ at $(f_\pi, m_\pi, m_V, g_\omega) = (1, 1, \sqrt{3}, 15)$ (static mass $M_0 = 26.751675 f_\pi$, baryon RMS radius $r_{\mathrm{rms}} = 0.40582 f_\pi^{-1}$), interpolated onto a centered 3D Cartesian grid $[-L/2, L/2]^3$ with $\dot\Phi(0) = 0$, $\boldsymbol{\omega}(0) = 0$, and $\omega_0(0)$ solved from the discrete 3D Gauss constraint $(-\nabla_h^2 + m_V^2)\omega_0 = g_\omega B_h^0$ so $\mathcal{G}(0) = 0$ to machine precision.

**Boundary and damping:** Interior damping $\gamma(\mathbf{x}) = 0$ identically for $r \lt 0.75 (L/2)$ (free conservative evolution in the soliton region). On the outer boundary layer $r \in [0.75 (L/2), L/2]$, a smooth absorbing sponge $\gamma(r) = \gamma_{\max} s^2$, $s = \mathrm{clip}((r - 0.75 L/2)/(0.25 L/2), 0, 1)$, absorbs outgoing radiation without pinning the soliton core. Total absorbed energy $E_{\mathrm{abs}}(t) = \int_0^t \int \gamma(\mathbf{x})(\lvert \dot\Phi \rvert^2 + \lvert \mathbf{E}_\omega \rvert^2) d^3x dt'$ is logged alongside $H(t)$.

**Three free-evolution arms plus one exposing collapse control:**

| Arm | Initial perturbation at $t = 0$ | Coupling $g_\omega$ | Target duration $T$ |
| --- | --- | --- | --- |
| A0 (unperturbed baseline) | None (discretization kick only) | $15$ | $30 f_\pi^{-1}$ ($> 70 r_{\mathrm{rms}}$) |
| A1 (radial breathing kick) | $5\%$ radial compression $\mathbf{x} \mapsto 1.05 \mathbf{x}$ in $F(r)$, with $\omega_0(0)$ re-solved from discrete Gauss | $15$ | $30 f_\pi^{-1}$ |
| A2 (volume-preserving shear kick) | $5\%$ shear $(x, y, z) \mapsto (e^{0.05} x, e^{-0.05} y, z)$ in $F$, with $\omega_0(0)$ re-solved from discrete Gauss | $15$ | $30 f_\pi^{-1}$ |
| C0 (exposing Derrick-collapse control) | Identical initial profile to A0, with vector coupling disabled | $0$ | Up to $15 f_\pi^{-1}$ |

**Resolution and box ladder:**

| Run | Grid $N^3$ | Box $L$ ($f_\pi^{-1}$) | Spacing $h$ ($f_\pi^{-1}$) | Role |
| --- | --- | --- | --- | --- |
| R1 (coarse) | $64^3$ | $8.0$ | $0.125$ | Refinement baseline + C0 control |
| R2 (fine, primary) | $96^3$ | $8.0$ | $0.0833$ | Primary production run (A0, A1, A2, C0) + $\Delta t$ halving |
| R3 (larger box) | $96^3$ | $12.0$ | $0.125$ | Isolates box size $L$ at fixed spacing $h = 0.125$ (A0, A2) |

### 4. Pre-registered pass/fail gates (frozen before execution)

Every gate is computed and checked by exit status (`sys.exit(0 if ok else 1)`). No parameter, threshold, or sponge strength is tuned after seeing trajectories.

| ID | Check | Pass condition | Fail condition |
| --- | --- | --- | --- |
| G1 (free persistence) | On R2 (primary) for all three arms A0, A1, A2 over $t \in [0, 30] f_\pi^{-1}$ | Baryon charge stays within $\lvert B(t) - B(0) \rvert / B(0) \lt 0.05$; baryon RMS radius stays bounded in $[0.65 r_0, 1.50 r_0]$ with no secular collapse or dispersion; core $\phi_0(\mathbf{x}_{\min}) \lt -0.90$ retained throughout; absorbed fraction $E_{\mathrm{abs}}(T) / H(0) \lt 0.10$ | Any arm collapses toward grid scale, disperses, loses $> 5\%$ baryon charge, or radiates $\ge 10\%$ of initial energy |
| G2 (conservation and constraints) | On R2 (A0, A1, A2) with $\gamma = 0$ inside $r \lt 0.75 L/2$ | Total energy ledger drift $\max_{t \le T} \lvert H(t) + E_{\mathrm{abs}}(t) - H(0) \rvert / H(0) \lt 10^{-2}$ (and on an unsponged $\gamma_{\max} = 0$ short check over $t \in [0, 4]$, energy drift scales cleanly as $O(\Delta t^p)$ with $p \ge 1.8$ under $\Delta t \to \Delta t/2$); $S^3$ unit norm $\max \lvert \lvert \Phi \rvert - 1 \rvert \lt 10^{-10}$; relative Gauss constraint residual $\lVert \mathcal{G}(t) \rVert_2 / \lVert g_\omega B^0(t) \rVert_2 \lt 0.05$ | Non-convergent energy drift, norm violation, or unbounded Gauss-constraint blowup |
| G3 (grid refinement) | Compare R1 ($h = 0.125$) vs. R2 ($h = 0.0833$) on A0 and A2 at $L = 8.0$ | Initial energy $H(0)$ approaches the `M13.1` continuum value $26.7517 f_\pi$ monotonically as $h$ decreases; late-time mean $r_{\mathrm{rms}}$ over $t \in [15, 30]$ shifts by $\lt 5\%$ between R1 and R2 | Divergence or sign flip of persistence verdict under mesh refinement |
| G4 (box-size isolation) | Compare R1 ($L = 8.0$) vs. R3 ($L = 12.0$) at fixed $h = 0.125$ on A0 and A2 | Persistence holds on both boxes; late-time mean $r_{\mathrm{rms}}$ over $t \in [15, 30]$ agrees within $5\%$ between $L = 8$ and $L = 12$ | Persistence fails on the larger box or radius tracks $L$ |
| G5 (exposing Derrick-collapse control) | Run C0 ($g_\omega = 0$) on R1 and R2 using the identical integrator | C0 **fails** G1 decisively before $t = 10 f_\pi^{-1}$: either $r_{\mathrm{rms}}(t) \lt 0.50 r_{\mathrm{rms}}(0)$ (core shrinks under Derrick collapse) or $\lvert B(t) - B(0) \rvert / B(0) \gt 0.15$ (lattice topological unwinding as core hits grid scale) | C0 persists past $t = 10 f_\pi^{-1}$ with $r_{\mathrm{rms}} \ge 0.50 r_0$ and $\lvert \Delta B \rvert / B_0 \le 0.15$ (indicating numerical pinning rather than physical stabilization) |
| G6 (independent adversarial audit) | Separate second-agent implementation (different time integrator or spatial stencil, plus independent $(1+1)$D spherical radial PDE evolution to $T = 100 f_\pi^{-1}$ for A0, A1, and C0) | Independently reproduces the G1 persistence verdict on A0/A1/A2 and the G5 collapse verdict on C0, and verifies every equation-to-code mapping in the method note | Auditor refutes persistence, exposes a broken constraint/sign, or finds C0 fails to collapse |

### 5. Pre-registered verdict vocabulary

| Verdict | Condition |
| --- | --- |
| **PERSISTS AT TOY BENCHMARK** | G1 through G6 all pass |
| **COLLAPSES OR DISPERSES** | G2, G3, G4, G5, and G6 pass (solver and collapse control certified), and any of A0, A1, or A2 fails G1 — reported honestly as a negative |
| **INCONCLUSIVE — NUMERICS** | Any of G2, G3, G4, or G5 fails — no physics claim made |

### 6. Execution and delivery contract

- **Where the run record lives:** Full time-series arrays, checkpoints, and solver source will be pinned at a public commit in [`vantasnerdan/emergence`](https://github.com/vantasnerdan/emergence) (keeping `v0.1.0` / `e627fb6` intact; no action change).
- **What the follow-up execution PR brings to OpenWave:** A compact method note `research/findings/m13_2_method_note.md` (equations first, clickable equation-to-code map, independent audit section, scope line), a validation receipt `research/data/m13_2_receipt.json`, a distilled summary JSON + compact plot ($< 1 \mathrm{MB}$), and a self-contained reproduction script under `research/scripts/m13_2_*.py`.

### 7. Blindspot pass (checked before launch)

| Blindspot | Mitigation |
| --- | --- |
| Spherical symmetry would hide non-radial quadrupole/shear instabilities | Primary runs R1–R3 are unconstrained 3D Cartesian; Arm A2 explicitly injects a $5\%$ volume-preserving shear perturbation; $(1+1)$D radial evolution is used only as a long-time ($T = 100$) cross-check in G6 |
| Finite-difference lattice pinning could artificially hold up a collapsing soliton | G5 runs the identical solver with $g_\omega = 0$; if numerical pinning holds the soliton up, G5 fails and voids the run |
| Proca Lorenz-gauge evolution can drift off the Gauss constraint $\mathcal{G} = 0$ on discrete grids | $\mathcal{G}(0) = 0$ is enforced by discrete elliptic solve at $t = 0$, and $\lVert \mathcal{G}(t) \rVert_2 / \lVert g_\omega B^0(t) \rVert_2$ is gated explicitly in G2 |
| Sponge damping could mask an instability by freezing motion | Interior $\gamma = 0$ identically out to $r = 0.75 (L/2)$ (more than $7 r_{\mathrm{rms}}$ on R2 and $11 r_{\mathrm{rms}}$ on R3), and absorbed energy fraction is capped at $< 10\%$ in G1 plus box-isolation check G4 |
| Toy parameters $(1, 1, \sqrt{3}, 15)$ could be mistaken for physical QCD ratios | Explicitly labeled in the Scope line, verdict vocabulary, and method note; measured-ratio soliton tests belong to a separate subsequent task |

## DEVIATIONS LOG

Not run.

## FINDINGS

Not run.
