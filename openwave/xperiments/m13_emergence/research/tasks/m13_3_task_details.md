# M13.3: Free-evolution persistence of the $B = 1$ `P282` ($\pi + E_4 + \omega$) soliton

> Roadmap row: [`../m13_roadmap.md`](../m13_roadmap.md) M13.3 (author-run, on author compute). Status: 🚧 **PRE-REGISTERED (BLIND TO ALL 3D TIME EVOLUTION — ZERO SOLITON TIME STEPS EXECUTED BEFORE FREEZE; ONLY STATIC $t = 0$ INITIAL-CONDITION CHECKS AND SYNTHETIC $12^3$ LEDGER UNIT TESTS VERIFIED BEFORE FREEZE)**. Target criterion: [`MODELS.md`](../../../../../MODELS.md) row 4, **Particle stability (Derrick escape)** (`regime: dynamic`, simplest test: *"the particle state persists in free evolution"*) on the active `v0.2.1` candidate pin. Specification of record: [`../m13_theory_canonical.md`](../m13_theory_canonical.md) §§ 3.1–3.2, pinned to `v0.2.1` (`5f409928a37a2bb99b100a798d293ae198895e66`, `P282`). Preserves Row 4's existing `v0.1.0` toy Set A validation ([M13.2](m13_2_task_details.md)) as frozen ancestry.

## PRE-REGISTERED GATES (FROZEN AHEAD OF EXECUTION)

### 1. Scope and disclosures

This task tests whether the static $B = 1$ hedgehog soliton of the pinned `v0.2.1` `P282` induced chiral action ($\pi + E_4 + \omega$, derived with zero fitted baryon parameters from the bulk-NEC-exact UV-capped vacuum 6D $`\mathrm{AdS}_6`$ 5D antipodal diameter probe at $r_{\mathrm{UV}}/r_0 = 10$) persists in unconstrained $`(3+1)`$D damped finite-box free time evolution under radial, volume-preserving shear, and mirror-asymmetric lopsided perturbations, contrasted against an exposing pure-$`\pi`$ Derrick-collapse control **`C0`** ($\kappa_4 = 0, g_\omega = 0$) on the identical solver. Separately from the Row 4 persistence/collapse verdict, we also pre-register a standalone **zero-$`\omega`$ ablation diagnostic `C1`** ($\kappa_4 = 0.0189270, g_\omega = 0$, $\omega_\mu = \mathbf{E}_\omega = 0$ post-quench) on a finely resolved dedicated grid (`R_C1`: $128^3, L = 3.2, h = 0.025, r_{\mathrm{Sk}}/h = 5.58$) and $`(1+1)`$D radial continuum PDE to quantify $`\omega_\mu`$'s active core support without risking under-resolved Skyrme quench overshoot contaminating Row 4.

**Disclosed supplied pieces (no claim of emergence):**

- The four physical hadronic inputs are PDG $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$ and $N_c = 3$, together with the passive UV probe cutoff $r_{\mathrm{UV}}/r_0 = 10$ ($S = 2.57986$) on the vacuum 6D $`\mathrm{AdS}_6`$ soliton antipodal diameter probe (`P282`). We explicitly freeze `v0.2.1`'s `P282` GPU / `P283` 6-digit derived convention $\kappa_4 = 0.0189270, g_\omega = 8.68840$ (differing from full-precision spectral JSON `0.01892710885, 8.6883538` by $\Delta M / M = 8.1\times 10^{-7}$ and $\Delta r / r = 1.7\times 10^{-6}$), with $m_\pi = 139.57/92.4 = 1.510498$ and $m_V = 775.26/92.4 = 8.390260$ in $f_\pi = 1$ units — **zero fitted baryon parameters**.
- Truncating the 5D Yang-Mills + Chern-Simons tower to $\pi + E_4 + \omega$ is an explicit low-energy EFT truncation (as documented in [`m13_theory_canonical.md`](../m13_theory_canonical.md) §§ 4, 10; full 5D YM tower without CS shrinks a charge-1 instanton).
- **Pre-freeze provenance disclosure:** Zero 3D time-evolution steps of any soliton were executed prior to freezing this document. Static $t = 0$ tapered grid initializations (confirming $B(0)$, $\deg(\Phi(0)) = [1,1,1]$ with `deg_ambiguous_count == 0`, `A3` axis ratio $1.110$, `A3` initial $\max(\kappa_4\lvert v \rvert^2) = 0.0238 \ll 0.25$ and translation overlap $\le 6\times 10^{-17}$, and `A0` initial energy $H_0(\mathrm{R1}) = 14.462 \to H_0(\mathrm{R2}) = 14.544$ approaching $14.5595$) and synthetic $12^3$ periodic-field ledger/magnetic-variation unit tests were verified prior to freeze.
- This task moves no `MODELS.md` cell by itself; after execution and independent audit, the maintainers decide at review how Row 4 reads on `v0.2.1`.

**Scope**: unconstrained $`(3+1)`$D classical damped finite-box free time evolution of one $B = 1$ hedgehog soliton of the pinned `v0.2.1` `P282` $\pi + E_4 + \omega$ action over $t \in [0, 18] f_\pi^{-1}$ ($79.0\ r_0$) on two grid spacings ($h = 0.0625, 0.04167$) and two box sizes ($L = 4.0, 6.0$); it licenses a persistence or collapse verdict for the classical `P282` $\pi + E_4 + \omega$ soliton and does not license quantum-loop stability, multi-soliton scattering, full 5D bulk instanton dynamics, or any other `MODELS.md` row.

### 2. The dynamical system (pinned `v0.2.1` `P282` $\pi + E_4 + \omega$ sector)

Units $f_\pi = 1$, $\hbar = 1$, $c = 1$, spacetime signature $(+,-,-,-)$, Euclidean internal Levi-Civita tensor $\epsilon_{abcd}$ ($\epsilon_{0123} = +1$). Represent $U(\mathbf{x}, t) = \phi_0 + i\boldsymbol{\phi}\cdot\boldsymbol{\tau} \in SU(2)$ by $\Phi = (\phi_0, \phi_1, \phi_2, \phi_3) \in S^3 \subset \mathbb{R}^4$ with $\Phi\cdot\Phi = 1$, coupled to the massive Proca 4-vector $\omega_\mu = (\omega_0, -\boldsymbol{\omega})$ with $\Omega_{\mu\nu} = \partial_\mu \omega_\nu - \partial_\nu \omega_\mu$, $\mathbf{E}_\omega = -\nabla\omega_0 - \partial_t\boldsymbol{\omega}$, and $\mathbf{B}_\omega = \nabla \times \boldsymbol{\omega}$:

```math
\mathcal{L} = \frac{1}{2}\partial_\mu \Phi \cdot \partial^\mu \Phi - m_\pi^2 (1 - \phi_0) - \frac{\kappa_4}{4}\Bigl[ (\partial_\mu\Phi\cdot\partial^\mu\Phi)^2 - (\partial_\mu\Phi\cdot\partial_\nu\Phi)(\partial^\mu\Phi\cdot\partial^\nu\Phi) \Bigr] - \frac{1}{4}\Omega_{\mu\nu}\Omega^{\mu\nu} + \frac{1}{2}m_V^2 \omega_\mu \omega^\mu - g_\omega \omega_\mu B^\mu
```

with the conserved topological baryon 4-current ($\epsilon^{0123} = +1$):

```math
B^\mu = -\frac{1}{12\pi^2}\,\epsilon^{\mu\nu\rho\sigma}\,\epsilon_{abcd}\,\Phi_a\,\partial_\nu\Phi_b\,\partial_\rho\Phi_c\,\partial_\sigma\Phi_d,
\qquad \partial_\mu B^\mu \equiv 0 .
```

**First-order kinetic/mechanical momentum $(\Phi, P)$ Skyrme-Proca formulation:**

Because the $\lvert \dot\Phi \rvert^4$ terms cancel identically in the Skyrme quartic invariant, $\mathcal{L}_2 + \mathcal{L}_4$ is strictly quadratic in $v \equiv \dot\Phi$:

```math
\mathcal{L}_2 + \mathcal{L}_4 = \frac{1}{2} v_a M_{ab}(\nabla\Phi) v_b - \frac{1}{2}\lvert \nabla\Phi \rvert^2 - \frac{\kappa_4}{4}\Bigl[ (\mathrm{tr}\,G)^2 - \mathrm{tr}(G^2) \Bigr] ,
```

where $G_{ij} = \partial_i\Phi\cdot\partial_j\Phi$ and the $4\times 4$ symmetric positive-definite mass matrix is

```math
M_{ab}(\nabla\Phi) = (1 + \kappa_4\,\mathrm{tr}\,G)\,\delta_{ab} - \kappa_4 \sum_{i=1}^3 (\partial_i\Phi_a)(\partial_i\Phi_b) \succeq I_4 \qquad (\forall \kappa_4 \ge 0) .
```

Introducing the tangent **kinetic/mechanical** momentum $P_a \in T_\Phi S^3$ ($\Phi\cdot P = 0$, distinct from the full canonical momentum which would also carry $+g_\omega\boldsymbol{\omega}\cdot\partial\mathbf{B}/\partial v$) via the constrained relation $M v + \mu\Phi = P$ with $\Phi\cdot v = 0$, the exact constrained tangent inverse $M_T^{-1}$ recovers both $v = \dot\Phi$ and $\mu$ in closed form via the $3\times 3$ Woodbury identity (avoiding implicit $\nabla v$ solves, though the eliminated second-order $\Phi$ PDE retains mixed space-time derivatives via the velocity-dependent Skyrme spatial flux $K_4^i$):

```math
\mu = \frac{\Phi \cdot (M^{-1} P)}{\Phi \cdot (M^{-1}\Phi)}, \qquad
v = \dot\Phi = M^{-1} P - \mu\, M^{-1}\Phi .
```

In the continuum $\Phi\cdot\partial_i\Phi = 0 \implies \mu \equiv 0$; retaining $\mu$ on the discrete grid enforces $\Phi\cdot v = 0$ to machine precision and supplies the exact constrained-Hamiltonian term $-\partial H_{\mathrm{kin}}/\partial\Phi\vert_{M\text{ fixed}} = +\mu v$ so the semidiscrete energy ledger closes even when $\Phi\cdot D_4\Phi = O(h^4) \ne 0$. With the outer absorbing sponge $\gamma(\mathbf{x})$ ($\gamma \equiv 0$ for $r \lt 0.75 L/2$), the evolution equations are:

```math
\partial_t \Phi = v, \qquad
\partial_t P_a = \nabla^2 \Phi_a + \partial_i K_4^{i,a} + m_\pi^2 \delta_{a0} + F_{\mathrm{int}, a} + \mu v_a - \gamma v_a - \lambda \Phi_a ,
```

where the Skyrme spatial flux $K_4^i = -J_4^i$ and explicit field-strength Proca force $F_{\mathrm{int}}$ are

```math
K_4^{i,a} = \kappa_4 \Bigl[ (\mathrm{tr}\,G - \lvert v \rvert^2)\,\partial_i\Phi_a + (v\cdot\partial_i\Phi)\,v_a - \sum_{j=1}^3 G_{ij}\,\partial_j\Phi_a \Bigr] ,
```

```math
F_{\mathrm{int}, a} = -\frac{g_\omega}{2\pi^2} \Bigl[ E_{\omega,i}\,\frac{1}{2}\epsilon_{ijk}\epsilon_{abcd}\Phi_b\partial_j\Phi_c\partial_k\Phi_d - B_{\omega,i}\,\epsilon_{abcd}\Phi_b v_c\partial_i\Phi_d \Bigr] ,
```

and the $TS^3$ tangency multiplier $\lambda = \Phi\cdot(\nabla^2\Phi + \partial_i K_4^i + m_\pi^2 e_0 + F_{\mathrm{int}} + \mu v - \gamma v) + v\cdot P$ (note $v\cdot P$, not $\lvert v \rvert^2$) keeps $\frac{d}{dt}(\Phi\cdot P) = 0$ identically. The Proca sector evolves identically to [M13.2](m13_2_task_details.md):

```math
\partial_t \boldsymbol{\omega} = -\mathbf{E}_\omega - \nabla\omega_0, \qquad
\partial_t \mathbf{E}_\omega = \nabla\times(\nabla\times\boldsymbol{\omega}) + m_V^2 \boldsymbol{\omega} - g_\omega \mathbf{B} - \gamma \mathbf{E}_\omega, \qquad
\partial_t \omega_0 = -\nabla\cdot\boldsymbol{\omega} ,
```

with Gauss constraint $\mathcal{G} \equiv \nabla\cdot\mathbf{E}_\omega + m_V^2 \omega_0 - g_\omega B^0 = 0$. The positive-definite energy functional tracked by the ledger is

```math
H = \int d^3x \left[ \frac{1}{2} P \cdot v + \frac{1}{2}\lvert \nabla\Phi \rvert^2 + m_\pi^2 (1 - \phi_0) + \frac{\kappa_4}{4}\bigl((\mathrm{tr}\,G)^2 - \mathrm{tr}(G^2)\bigr) + \frac{1}{2}\lvert \mathbf{E}_\omega \rvert^2 + \frac{1}{2}\lvert \mathbf{B}_\omega \rvert^2 + \frac{1}{2}m_V^2 \omega_0^2 + \frac{1}{2}m_V^2 \lvert \boldsymbol{\omega} \rvert^2 \right] .
```

**Monitored hyperbolicity & discretization identities:**

- **Monitored sufficient hyperbolicity condition:** Freezing $(\Phi, \nabla\Phi, v)$, the principal symbol for tangent polarization $a$ along unit direction $\hat n$ has quadratic form $(c^2 - 1)[\lvert a \rvert^2 + \kappa_4\sum_{i\perp\hat n}\lvert a\wedge X_i\rvert^2] + \kappa_4\lvert a\wedge(c X_n + v)\rvert^2$. Positive $M \succeq I_4$ alone does not rule out elliptic loss at large velocity ($X_i = 0, a\perp v \implies c^2 = 1 - \kappa_4\lvert v \rvert^2$); the sufficient condition $\kappa_4 \lvert v \rvert^2 \lt 1$ ($\lvert v \rvert \lt 7.268$ on `P282`) guarantees all characteristic speeds are real and subluminal ($\lvert c \rvert \le 1$). We monitor and log $\max_{\mathbf{x}}(\kappa_4 \lvert v \rvert^2)$ at every sample and RK4 stage; any crossing $\ge 1$ flags an unresolved hyperbolicity loss (`INCONCLUSIVE — NUMERICS`) rather than physical collapse.
- **Spatial operators:** Periodic cell-centered grid $x_i = -L/2 + (i + 1/2)h$. First derivatives ($D_4$, 4th-order skew-symmetric) are used for `Px, Py, Pz`, $G_{ij}$, $M$, $K_4^i$, $D_{4,i} K_4^i$, $B^\mu$, $F_{\mathrm{int}}$, `grad`, `div`, `curl`; $\Delta_4$ (5-point 4th-order symmetric negative-semidefinite) is used for $\nabla^2\Phi$ and $-\frac{1}{2}\Phi\cdot\Delta_4\Phi$. Because $D_4$ is exactly skew-symmetric and $M_T^{-1}$ retains $+\mu v$, the semidiscrete positive ledger satisfies $\dot H = -\int \gamma(\lvert v \rvert^2 + \lvert \mathbf{E}_\omega \rvert^2)\ d^3x$ to machine precision ($\lvert \dot H \rvert / H \lt 10^{-12}$ verified on a synthetic $12^3$ periodic field; pointwise power cancellation $v\cdot F_E + \mathbf{E}_\omega\cdot(-g_\omega\mathbf{B}) = 0$, $v\cdot F_B = 0$ is exact, distinct from the $O(h^4)$ continuum convergence of $D_4$-evaluated $F_B$ to the discrete action variation because $D_4$ lacks a discrete product rule).
- **Off-constraint ledger vs. eroded Gauss interior mask:** Because $D_4\cdot(\gamma \mathbf{E}_\omega)$ has stencil half-width $2h$, the strictly sponge-free interior Gauss mask is eroded by $2h$: $\lvert \mathbf{x} \rvert \lt 0.75 L/2 - 2h$. Both eroded interior-core and full-volume relative Gauss residuals $\lVert \mathcal{G} \rVert_2 / \lVert g_\omega B^0 \rVert_2$ are reported and gated separately.
- **Time integration:** Classical RK4 with $\mathrm{CFL} = 0.20$ ($n_{\mathrm{steps}} = \mathrm{round}(T / (\mathrm{CFL}\cdot h))$, $\Delta t = T / n_{\mathrm{steps}}$; linear vacuum $\Delta t\ \omega_{\Delta_4} \approx 0.80$, $\Delta t\ \omega_{\mathrm{curl}} \approx 0.50$, and $m_V \Delta t = 0.105$ on R1/R3 and $0.070$ on R2, inside RK4's imaginary-axis stability bound $2\sqrt{2} \approx 2.83$), followed by unit-sphere and tangency projection ($\Phi \mapsto \Phi/\lvert\Phi\rvert, P \mapsto P - (\Phi\cdot P)\Phi$). Pre-projection norm defect $\max\lvert \lvert \Phi_{\mathrm{raw}} \rvert - 1 \rvert$ and tangency defect $\max\lvert \Phi\cdot P_{\mathrm{raw}} \rvert$ are logged before every projection.

### 3. Initial conditions, perturbations, and arena

All runs freshly solve the pinned `v0.2.1` `P282` static 1D radial BVP $(F(r), \omega_0(r))$ at $(f_\pi, m_\pi, m_V, \kappa_4, g_\omega) = (1, 139.57/92.4, 775.26/92.4, 0.0189270, 8.68840)$ (`tol = 1e-9, bc_tol = 1e-11`; static continuum mass $M_0 = 14.559515 f_\pi = 1345.30\ \mathrm{MeV}$, baryon RMS radius $r_0 = 0.227905 f_\pi^{-1} = 0.48671\ \mathrm{fm}$, virial residual $5.2\times 10^{-8}$; for reference, the pure-Skyrme $g_\omega = 0$ equilibrium has $M_{\mathrm{Sk}} = 10.16795 f_\pi$, $r_{\mathrm{Sk}} = 0.139620 f_\pi^{-1} = 0.61262\ r_0$).

**Smooth periodic-boundary tail taper:** Because $m_\pi (L/2) \approx 3.02$ at $L = 4.0$, sampling an untapered infinite-space hedgehog on a periodic box produces a small sign jump in the normal pion component at the periodic faces. On every box, resolution, and arm (including displaced/sheared `A1`–`A3`), the profile $F$ is multiplied by a smooth $C^2$ quintic radial taper in **box radius** $r_{\mathrm{box}} = \lvert \mathbf{x} \rvert$ over $[0.80 L/2, 0.96 L/2]$: $w(s) = 1 - 10 s^3 + 15 s^4 - 6 s^5$, $s = \mathrm{clip}((r_{\mathrm{box}} - 0.80 L/2)/(0.16 L/2), 0, 1)$, sending $\Phi \to (1,0,0,0)$ smoothly before the periodic faces **prior** to computing $B^0(0)$ and solving the discrete 3D $D_4$-FFT Gauss equation $(-D_4\cdot D_4 + m_V^2)\omega_0(0) = g_\omega B_h^0$. For each arm, $\Phi = (\cos F, \sin F\ (a,b,c)/R)$ normalized to $S^3$, $v(0)$ is tangent to $S^3$, $P(0) = (I - \Phi(0)\Phi(0)^T) M(\nabla\Phi(0)) v(0)$, and $\boldsymbol{\omega}(0) = 0$ so $\mathcal{G}(0) = 0$ to machine precision. For `C0` and `C1`, $g_\omega = 0$ and $\omega_0 = \boldsymbol{\omega} = \mathbf{E}_\omega = 0$ post-quench.

**Damped finite-box boundary:** Interior damping $\gamma(\mathbf{x}) = 0$ identically for $r_{\mathrm{box}} \lt 0.75 (L/2)$. On $r_{\mathrm{box}} \ge 0.75(L/2)$ (extending with constant saturation $\gamma = \gamma_{\max}$ into the cube corners where $r_{\mathrm{box}} \gt L/2$), $\gamma(r_{\mathrm{box}}) = \gamma_{\max}\ s^2$ with $\gamma_{\max} = 4.0$ and $s = \mathrm{clip}((r_{\mathrm{box}} - 0.75 L/2)/(0.25 L/2), 0, 1)$ ($\gamma_{\max}\Delta t \le 0.05$; high-frequency axial round-trip transmission estimate $\exp(-2\gamma_{\max}(L/8)/3) \approx 0.264$ at $L = 4.0$, so this is explicitly a **damped finite-box test** checked for box-size sensitivity across $L = 4.0$ and $L = 6.0$ rather than perfect outgoing isolation). Absorbed energy $E_{\mathrm{abs}}(t) = \int_0^t \int \gamma(\lvert v \rvert^2 + \lvert \mathbf{E}_\omega \rvert^2)\ d^3x\ dt'$ is integrated inside RK4. Sampling cadence: $\Delta t_{\mathrm{sample}} \approx 0.30 f_\pi^{-1}$ for A0–A3 and $\approx 0.15 f_\pi^{-1}$ for C0–C1, always including $t = 0$ and $t = T$.

**Four primary free-evolution arms, one Row 4 collapse control (`C0`), and one separately scored ablation (`C1`):**

| Arm | Initial perturbation at $t = 0$ | $(\kappa_4, g_\omega)$ | Target duration $T$ | Role |
| --- | --- | --- | --- | --- |
| A0 (unperturbed baseline) | Tapered static hedgehog; $v(0) = 0$ | $(0.0189270, 8.68840)$ | $18.0 f_\pi^{-1}$ ($79.0\ r_0$) | Primary Row 4 |
| A1 (radial breathing kick) | $`5\%`$ radial compression $(a,b,c) = 1.05\ \mathbf{x}$, $v(0) = 0$, tapered in $r_{\mathrm{box}}$, $\omega_0(0)$ re-solved | $(0.0189270, 8.68840)$ | $18.0 f_\pi^{-1}$ | Primary Row 4 |
| A2 (volume-preserving shear kick) | $`5\%`$ whole-field shear $(a,b,c) = (e^{0.05}x, e^{-0.05}y, z)$, $v(0) = 0$, tapered in $r_{\mathrm{box}}$, $\omega_0(0)$ re-solved | $(0.0189270, 8.68840)$ | $18.0 f_\pi^{-1}$ | Primary Row 4 |
| A3 (mirror-asymmetric lopsided kick) | Breaks all 3 mirror planes (even after recentering): off-center shift $\mathbf{u} = \mathbf{x} - (0.018, -0.026, 0.013)$, oblique shear + quadratic skew $(a,b,c) = (u + 0.05 v + 0.04 w + 0.06 u e^{-4 r_u^2}, v + 0.05 w - 0.03 u + 0.05 w^2 e^{-4 r_u^2}, w + 0.04 u + 0.05 u v e^{-4 r_u^2})$ (axis ratio $1.110$), tapered in $r_{\mathrm{box}}$, plus tangent velocity $v_{\mathrm{raw}} = (0, 0.25 e, -0.15 e(1+2x), 0.35 e\cdot 2y)$ ($e = \exp(-((x-0.10)^2+(y+0.05)^2+(z-0.08)^2)/0.08)$) **projected $M$-orthogonal to the three tangent translation modes** $T_i = (I-\Phi\Phi^T) D_4\Phi_i$ (report initial translational overlap & centroid) and scaled to fixed kinetic energy $\frac{1}{2}\int v\cdot M v\ d^3x = 0.005\ H_{\mathrm{A0}}$ ($`0.5\%`$ kinetic kick; verified $\max(\kappa_4\lvert v \rvert^2) = 0.0238 \le 0.25$ at $t=0$ — initialization aborts rather than silently clipping if the $0.25$ cap is exceeded), $P(0) = (I-\Phi\Phi^T)Mv(0)$, $\omega_0(0)$ re-solved | $(0.0189270, 8.68840)$ | $18.0 f_\pi^{-1}$ | Primary Row 4 |
| C0 (pure-$`\pi`$ Derrick-collapse control) | Identical initial $\Phi(0)$ to A0, both stabilizers disabled ($\omega_\mu = \mathbf{E}_\omega = 0$) | $(0, 0)$ | $9.0 f_\pi^{-1}$ | Row 4 exposing control |
| C1 (zero-$`\omega`$ ablation — **scored separately**) | Identical initial $\Phi(0)$ to A0, Skyrme $E_4$ retained, $\omega_\mu = \mathbf{E}_\omega = 0$ post-quench ($H_{\mathrm{C1}}(0^+) = M_0 - E_\omega^{\mathrm{stat}} \approx 11.72 f_\pi$, leaving $`13.24\%`$ of $H_{\mathrm{C1}}(0^+)$ — i.e. $`15.26\%`$ above $M_{\mathrm{Sk}}$ — available to radiate) | $(0.0189270, 0)$ | $9.0 f_\pi^{-1}$ | Standalone $`\omega`$-support ablation (not Row 4 gate) |

**Resolution and box ladder:**

| Run | Grid $N^3$ | Box $L$ ($f_\pi^{-1}$) | Spacing $h$ ($f_\pi^{-1}$) | $r_0 / h$ | Sponge onset $0.75 L/2$ | Role |
| --- | --- | --- | --- | --- | --- | --- |
| R1 (coarse) | $64^3$ | $4.0$ | $0.0625$ | $3.65$ | $1.50$ ($6.58\ r_0$) | Refinement baseline (A0, A2, A3, C0) |
| R2 (fine, primary) | $96^3$ | $4.0$ | $0.04167$ | $5.47$ | $1.50$ ($6.58\ r_0$) | Primary production run (A0, A1, A2, A3, C0) + unsponged $\Delta t$-halving on R2 A3 over $t \in [0, 2]$ |
| R3 (larger box) | $96^3$ | $6.0$ | $0.0625$ | $3.65$ | $2.25$ ($9.87\ r_0$) | Box-size check at fixed $h = 0.0625$ (A0, A3) |
| R_C1 (dedicated fine ablation rung) | $128^3$ | $3.2$ | $0.0250$ | $9.12$ ($r_{\mathrm{Sk}}/h = 5.58$) | $1.20$ ($5.27\ r_0$) | Dedicated fine resolution for standalone C1 zero-$`\omega`$ ablation (paired with $`(1+1)`$D radial continuum C1) |

**Diagnostic estimators (recorded on every sample):**

- Signed baryon integral $B(t) = h^3\sum B^0$, positive/negative parts $B_+(t)$, $B_-(t)$.
- **Derivative-free discrete topological degree & hemisphere certificate:** On a single fixed conforming periodic 6-tetrahedra-per-cell triangulation (with orientation matching the minus sign in $B^0$), evaluate the piecewise-linear normalized $S^3$ degree $\deg(\Phi; q_k) \in \mathbb{Z}$ at three fixed generic target vectors `[-0.31, 0.52, 0.43, -0.67]`, `[0.12, -0.71, 0.55, 0.41]`, `[-0.83, 0.11, -0.37, 0.40]` (normalized; three consistency checks of **one** piecewise-linear map, not three independent degrees, with strict barycentric tie-breaking $x_m \ge 0$ and flagging any degenerate tetrahedron failing the open-hemisphere certificate $\min_j (u\cdot\Phi_j) \gt 0$ for $u = \sum_j \Phi_j$, falling back to exact 0-in-convex-hull check; any ambiguous tetrahedron increments `deg_ambiguous_count`, never silently dropped).
- $B_+$-weighted centroid $\mathbf{x}_c(t)$, RMS radius $r_{\mathrm{rms},B^+}(t)$, shape-tensor axis ratio $\sqrt{\lambda_{\max}/\lambda_{\min}}$, centroid displacement $\lvert \mathbf{x}_c(t) \rvert$, and matched-measure positive $\Delta_4$-compatible energy-density RMS radius $r_{\mathrm{rms},E}(t)$ (using the strictly non-negative local $\Delta_4$-compatible gradient density per direction $\frac{1}{2}[(\delta^+\Phi/h)^2 + (\delta^+\delta^-\Phi/h)^2/12]$).
- Core retention fraction $f_{\mathrm{core}}(t)$ centered at $\mathbf{x}_c(t)$ inside $\lvert \mathbf{x} - \mathbf{x}_c(t) \rvert \le 2 r_0$, separate fixed-origin core-to-sponge clearance $\lvert \mathbf{x}_c(t) \rvert + 2 r_0 \lt 0.75 L/2$, peak offset `r_peak`, $r_{\mathrm{rms},B^+}/h$, **descriptive** single-site $\min\phi_0$ (logged as descriptive only — NOT a veto gate because centered R1 nearest node $r = \frac{\sqrt{3}}{2}h = 0.0541$ sits at $\cos F \approx -0.909$, where minor translation/compression alone crosses $-0.90$ without losing degree or localization), and monitored hyperbolicity margin $\max_{\mathbf{x}}(\kappa_4 \lvert v \rvert^2)$ (over all RK4 stages).
- Eroded interior-core ($\lvert \mathbf{x} \rvert \lt 0.75 L/2 - 2h$) and full-volume relative Gauss residuals $\lVert \mathcal{G} \rVert_2 / \lVert g_\omega B^0 \rVert_2$ (`null` when $g_\omega = 0$).

### 4. Pre-registered pass/fail gates (Row 4: G1–G6; Standalone ablation: A_C1)

Every gate is computed strictly on finite, complete trajectories (`series[-1]["t"] == T` and all sampled observables finite; any non-finite value fails closed).

| ID | Check | Pass condition | Fail condition |
| --- | --- | --- | --- |
| G1 (free persistence) | On R2 (primary) for all four arms A0, A1, A2, A3 over complete $t \in [0, 18] f_\pi^{-1}$ | Signed $B(0) \in [0.98, 1.02]$, $\deg(\Phi(0)) = [1, 1, 1]$, `deg_ambiguous_count == 0`; over all sampled $t \in [0, 18]$: $\deg(\Phi(t)) = [1, 1, 1]$ with `deg_ambiguous_count == 0`, $\lvert B(t) - B(0) \rvert / B(0) \lt 0.05$, $\lvert B_-(t) \rvert / B_+(t) \lt 0.02$, $r_{\mathrm{rms},B^+}(t) \in [0.65 r_0, 1.50 r_0]$, centered core fraction $f_{\mathrm{core}}(t) \ge 0.85$, $\max(\kappa_4 \lvert v \rvert^2) \lt 1.0$, $E_{\mathrm{abs}}(T)/H(0) \lt 0.10$, fixed-origin core-to-sponge clearance $\lvert \mathbf{x}_c(t) \rvert + 2 r_0 \lt 0.75 L/2$, and late-window ($t \in [9, 18]$) mean $r_{\mathrm{rms},B^+}$ within $`10\%`$ of $r_0$ | Any non-finite value, incomplete window, degree drop or ambiguous-tetrahedron failure, hyperbolicity crossing $\kappa_4 \lvert v \rvert^2 \ge 1.0$, charge drift $`\ge 5\%`$, core delocalization ($f_{\mathrm{core}} \lt 0.85$), core encroaching on sponge, collapse/dispersion outside bounds, or absorption $`\ge 10\%`$ |
| G2 (conservation, constraints, and Skyrme+magnetic unit tests) | On R2 (A0–A3) + unsponged $\Delta t$-halving on R2 A3 (fastest kicked arm) over $t \in [0, 2]$ + standalone canonical ledger & magnetic-force unit tests | Off-constraint positive energy ledger drift $\max_{t \le T} \lvert H(t) + E_{\mathrm{abs}}(t) - H(0) \rvert / H(0) \lt 10^{-2}$; unsponged matched-time R2 A3 convergence at $\Delta t$ vs $\Delta t/2$ (evaluated at prespecified matched times $t \in \{0.5, 1.0, 1.5, 2.0\}$): ledger drift $\lt 10^{-4}$ with $\log_2(\mathrm{drift}(\Delta t)/\mathrm{drift}(\Delta t/2)) \ge 1.8$ (or both below $10^{-7}$ floor) AND max matched-time radius/field difference $\lvert r_{\mathrm{rms}}(\Delta t) - r_{\mathrm{rms}}(\Delta t/2) \rvert / r_0 \lt 10^{-4}$ and $\lVert \Phi(\Delta t) - \Phi(\Delta t/2) \rVert_2 / \lVert \Phi - \Phi_{\mathrm{vac}} \rVert_2 \lt 10^{-4}$; pre-projection norm defect $\lt 10^{-5}$ and tangency defect $\max\lvert \Phi\cdot P_{\mathrm{raw}} \rvert \lt 10^{-5}$; both eroded interior-core ($\lvert\mathbf{x}\rvert \lt 0.75 L/2 - 2h$) and full-volume relative Gauss residuals $\lt 0.05$; unit tests verify semidiscrete $\lvert \dot H \rvert / H \lt 10^{-11}$ on a synthetic $12^3$ $S^3$+Proca field AND $O(h^4)$ magnetic-force $F_B$ action variation (dropping/flipping $F_B$ fails) | Non-convergent matched-time fields or ledger drift, pre-projection defect blowup, eroded-core or global Gauss residual $\ge 0.05$, or unit test failure |
| G3 (grid refinement) | Compare R1 ($h = 0.0625$) vs. R2 ($h = 0.04167$) at $L = 4.0$ on A0, A2, A3 | Complete finite coverage on both; for **A0**, initial energy approaches the continuum BVP mass $14.559515 f_\pi$ monotonically ($\lvert H_0(\mathrm{R2}) - 14.559515 \rvert \lt \lvert H_0(\mathrm{R1}) - 14.559515 \rvert$, noting static $t = 0$ check disclosed in § 1); A0, A2, A3 share the same G1 verdict on R1 and R2; if persistent, late-time ($t \in [9, 18]$) sample-mean $r_{\mathrm{rms},B^+}$ shifts by $`\lt 5\%`$ (R2 denominator) | Incomplete/non-finite coverage, non-monotonic A0 energy convergence, verdict flip under refinement, or late-time radius shift $`\ge 5\%`$ |
| G4 (box-size isolation) | Compare R1 ($L = 4.0$) vs. R3 ($L = 6.0$) at fixed $h = 0.0625$ on A0 and A3 | Complete finite coverage on both; same G1 verdict on both boxes for A0 and A3; if persistent, late-time ($t \in [9, 18]$) sample-mean $r_{\mathrm{rms},B^+}$ agrees within $`5\%`$ (R3 denominator); core histories compared explicitly around first acoustic wrap/return ($t \approx 4$) and late window ($t \in [9, 18]$) | Incomplete/non-finite coverage, verdict flip between $L = 4$ and $L = 6$, or persistent radius shift $`\ge 5\%`$ |
| G5 (exposing pure-$`\pi`$ Derrick-collapse control C0) | Run C0 ($\kappa_4 = 0, g_\omega = 0$) on R1 and R2 over $T = 9.0 f_\pi^{-1}$ | On both R1 and R2, strictly finite observables cross a **Derrick-collapse event** at $t \lt 5.0 f_\pi^{-1}$: discrete degree drops from `[1,1,1]` to `[0,0,0]` on finite fields, OR resolved inward contraction ($r_{\mathrm{rms},B^+} \lt 0.70 r_0$ and $r_{\mathrm{rms},E} \lt 0.70 r_0$ prior to unwind), OR strictly downward charge loss $B(t) \lt 0.85 B(0)$ on finite fields (NaN blowup or charge gain never passes; post-unwind radius is never gated) | C0 fails to trigger a finite Derrick-collapse event before $t = 5.0$ (or blows up to NaN before any finite crossing), or gains charge instead of collapsing |
| G6 (independent adversarial audit) | Independent second-agent implementation: (i) **3D matching-boundary audit** on R1 for **A0, A3, C0**, evolving spatial $(\boldsymbol{\omega}, \dot{\boldsymbol{\omega}})$ via the exact eliminated Proca wave equation $\ddot{\boldsymbol{\omega}} = -\nabla\times(\nabla\times\boldsymbol{\omega}) - m_V^2\boldsymbol{\omega} + g_\omega\mathbf{B} - \nabla\dot\omega_0 - \gamma(\dot{\boldsymbol{\omega}} + \nabla\omega_0)$ coupled to $\dot\omega_0 = -\nabla\cdot\boldsymbol{\omega}$ (with compatible `div`/`grad`/`curl` and $\dot{\boldsymbol{\omega}}(0) = 0$) and a distinct stage-consistent time integrator for $(\Phi, P)$ (reporting step-refinement error directly, not explicit RK2); (ii) **$`(1+1)`$D spherical radial PDE** for `P282` on **A0, A1, C0** over $t \in [0, 18]$ (plus long-time spherical context $t \in (18, 60]$ reported separately; radial explicitly cannot audit A3 or tetrahedral degree) + equation-to-code review | Applying the **same common offline estimator** (matched $B^+$, centering, masks, physical timestamps) to both solvers' raw $\Phi$ fields (plus independent D2 drift/degree): (a) **A0 & A3 (3D) and A0 & A1 (radial over $[9,18]$):** reproduce $\deg(\Phi) = [1,1,1]$ (`deg_ambiguous_count == 0`), relative baryon drift $\lvert B(t)-B(0) \rvert / B(0) \lt 0.05$, and late-time ($t \in [9, 18]$) mean $r_{\mathrm{rms},B^+}$ agreement with primary R1 within $`5\%`$; (b) **C0 (3D & radial):** independently triggers the **same G5 finite Derrick-collapse event rule** before $t = 5.0$ (never gating post-unwind radius); (c) confirms equation-to-code fidelity | Auditor refutes primary verdict on A0/A1/A3, exposes an uncorrected sign/constraint bug, or finds C0 fails the finite Derrick-collapse rule |
| **A_C1 (separately scored zero-$`\omega`$ ablation — non-blocking for Row 4)** | Run C1 ($\kappa_4 = 0.0189270, g_\omega = 0$, $\omega_\mu = \mathbf{E}_\omega = 0$ post-quench) on dedicated fine rung `R_C1` ($128^3, L = 3.2, h = 0.025, r_{\mathrm{Sk}}/h = 5.58$) AND $`(1+1)`$D radial continuum PDE over $T = 9.0 f_\pi^{-1}$ (also report coarse R2 behavior descriptively without gating it) | Reported separately from Row 4: checks $\deg(\Phi) = [1,1,1]$, `deg_ambiguous_count == 0`, $\max(\kappa_4\lvert v \rvert^2) \lt 1.0$, post-quench ledger $\lvert H + E_{\mathrm{abs}} - H_{\mathrm{C1}}(0^+) \rvert / H_{\mathrm{C1}}(0^+) \lt 10^{-2}$ (no $`10\%`$ absorption cap; compares remaining energy against same-grid pure-Skyrme static reference), and inward contraction on `R_C1` + radial continuum to late-window ($t \in [4.5, 9]$) mean $r_{\mathrm{rms},B^+} \in [0.50 r_0, 0.80 r_0]$ (comparing against pure-Skyrme static $r_{\mathrm{Sk}} = 0.613 r_0$, without requiring breathing oscillations to damp completely by $T = 9$) | Reported honestly as ablation pass or unresolved/inconclusive independently of Row 4 verdict |

### 5. Pre-registered verdict vocabulary & exhaustive precedence (Row 4, decided strictly by G1–G6)

Precedence is evaluated top-to-bottom so every outcome maps to exactly one verdict:

| Priority | Verdict | Exact condition |
| --- | --- | --- |
| 1 | **INCONCLUSIVE — NUMERICS** | Any of G2, G3 (coverage / A0 convergence / $`\gt 5\%`$ refinement shift), G4 (coverage / $`\gt 5\%`$ box shift), or G5 fails, OR any primary arm hits a non-finite value, `deg_ambiguous_count > 0`, or hyperbolicity crossing $\max(\kappa_4 \lvert v \rvert^2) \ge 1.0$ — no physics claim made |
| 2 | **AUDIT CONFLICT — UNRESOLVED** | G2–G5 pass with clean numerics, while G6 disagrees with the primary verdict on A0/A1/A3 or fails C0 / equation-to-code fidelity — held open until resolved |
| 3 | **PERSISTS ON P282 BENCHMARK** | G1, G2, G3, G4, G5, and G6 all pass |
| 4 | **COLLAPSES OR DISPERSES** | G2–G6 pass while one or more of A0–A3 undergoes reproduced physical collapse or dispersion (degree loss, $B$ loss $`\ge 5\%`$, core delocalization $f_{\mathrm{core}} \lt 0.85$, or radius escaping $[0.65 r_0, 1.50 r_0]$) — reported honestly as a negative |
| 5 | **G1 GATE MISS — NO PHYSICAL COLLAPSE ESTABLISHED** | G2–G6 pass and all A0–A3 retain $\deg = [1,1,1]$, $f_{\mathrm{core}} \ge 0.85$, and bounded radius inside $[0.65 r_0, 1.50 r_0]$, while a secondary G1 threshold (e.g. $E_{\mathrm{abs}}/H(0) \ge 0.10$, late mean outside $`10\%`$ of $r_0$, or clearance margin) is missed |

### 6. Execution and delivery contract

- **Zero 3D evolution runs before freeze:** No time-evolution step of the `P282` soliton is executed prior to committing and filing this pre-registration PR.
- **Where the run record lives:** Complete raw time-series JSONs, exact solver source, audit scripts, and summary plot will be pinned on a dedicated branch `collab/openwave-m13-3-p282` of [`vantasnerdan/emergence`](https://github.com/vantasnerdan/emergence), leaving `main` / `v0.2.1` (`5f409928`) untouched.
- **What the follow-up execution PR brings to OpenWave:** `research/findings/m13_3_method_note.md`, `research/data/m13_3_summary.json`, `research/data/m13_3_receipt.json`, compact plot ($\lt 1\ \mathrm{MB}$), and raw-series hardened `research/scripts/m13_3_replay.py` with mutation controls.

### 7. Blindspot pass (checked before launch)

| Blindspot | Mitigation |
| --- | --- |
| Turning off $g_\omega$ alone leaves Skyrme $E_4$ active, so $g_\omega = 0$ does NOT Derrick-collapse, and pure-Skyrme $r_{\mathrm{Sk}} = 0.140$ can under-resolve on $h = 0.0417$ during quench overshoot | Split into Row 4 exposing Derrick-collapse control `C0` ($\kappa_4 = 0, g_\omega = 0$) and separately scored standalone ablation `C1` ($\kappa_4 = 0.0189270, g_\omega = 0$) run on dedicated fine grid `R_C1` ($128^3, h = 0.025, r_{\mathrm{Sk}}/h = 5.58$) + $`(1+1)`$D radial continuum, measured against its own post-quench $H_{\mathrm{C1}}(0^+)$ |
| Untapered periodic sampling of $F(r)$ at $m_\pi L/2 \approx 3.02$ creates a face sign jump in normal pion components | Smooth $C^2$ quintic taper in **box radius** $r_{\mathrm{box}} \in [0.80 L/2, 0.96 L/2]$ to vacuum $(1,0,0,0)$ on all arms before computing $B^0$ and solving discrete Gauss $\omega_0(0)$ |
| Centered R1 nearest node $r = \frac{\sqrt{3}}{2}h = 0.0541$ sits at $\cos F \approx -0.909$, so minor translation/compression can cross $\min\phi_0 = -0.90$ without losing localization | Keep single-site $\min\phi_0$ as descriptive only; gate derivative-free topological degree, centered $f_{\mathrm{core}} \ge 0.85$, $B$ conservation, and $r_{\mathrm{rms},B^+}$ |
| Mirror-symmetric starts (A0–A2) cannot excite odd-parity modes; unprojected velocity kicks can drift into the sponge | Include `A3` (off-center oblique shear + quadratic skew + tangent velocity projected $M$-orthogonal to translations $T_i$, scaled to $`0.5\%`$ kinetic energy, $\kappa_4\lvert v \rvert^2 = 0.0238 \le 0.25$) with separate fixed-origin clearance $\lvert \mathbf{x}_c \rvert + 2 r_0 \lt 0.75 L/2$ |
| Positive $M \succeq I_4$ alone does not rule out Skyrme hyperbolicity loss at large velocity ($c^2 = 1 - \kappa_4 \lvert v \rvert^2$) | Monitor and gate $\max(\kappa_4 \lvert v \rvert^2) \lt 1.0$ over all samples and stages; any crossing flags `INCONCLUSIVE — NUMERICS` |
| $D_4\cdot(\gamma\mathbf{E}_\omega)$ reaches $2h$ across the sponge boundary; discrete $\Phi\cdot D_4\Phi \ne 0$ breaks unconstrained $M$ tangency | Erode interior Gauss mask to $r_{\mathrm{box}} \lt 0.75 L/2 - 2h$; saturate $\gamma = \gamma_{\max}$ into cube corners; use exact constrained tangent inverse $M_T^{-1}$ with $+\mu v$ in $\dot P$ |
| Eliminating $\mathbf{E}_\omega$ gives $-\gamma(\dot{\boldsymbol{\omega}}+\nabla\omega_0)$, not $-\gamma\dot{\boldsymbol{\omega}}$; C0 unwind paths need not match literally between solvers; degenerate tetrahedra invalidate degree | G6 evolves exact matching-boundary $(\boldsymbol{\omega}, \dot{\boldsymbol{\omega}}, \omega_0)$ + stage-consistent $(\Phi, P)$ integrator; both primary and G6 C0 check the same finite-event collapse rule independently (never post-unwind radius); hemisphere certificate flags `deg_ambiguous_count`; $\Delta t$-halving normalizes $\Delta\Phi$ to $\lVert \Phi - \Phi_{\mathrm{vac}} \rVert_2$ |
