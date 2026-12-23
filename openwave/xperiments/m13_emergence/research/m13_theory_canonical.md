# M13 Emergence: theory canonical

> Canonical when later documents in this column disagree. Originally drafted by the
> maintainers at scaffold time (2026-12-22) from the application thread
> ([discussion #815](https://github.com/openwave-labs/openwave/discussions/815)),
> the paper of record and `v0.1.0`; updated by the author on 2026-12-23 to settle the
> § 11 clarifications and then to advance the candidate pin from `v0.1.0` to `v0.2.0`
> with full `v0.1.0` ancestry preserved. The author owns it: corrections by pull
> request. Nothing on this page is an in-platform result.

## 1. Specification of record, and the pin

| Item | Value |
| --- | --- |
| Active candidate pin | [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at tag `v0.2.0`, commit `a3d31398b511c398764efdfff0bce338fec2ff65`, proposals `P254` to `P281` (`16` Lean 4.37.1 modules / `677` theorems, `28/28` Python oracles), MIT license |
| Ancestry baseline (`v0.1.0`, frozen) | [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at tag `v0.1.0`, commit `e627fb68cca78b54fb0bf9f22cd6f3396c600804`, proposals `P254` to `P270`; remains the exact specification scored by closed tasks [M13.1](tasks/m13_1_task_details.md) and [M13.2](tasks/m13_2_task_details.md) |
| The paper of record (`v0.1.0`) | D. Woods and `@CharlesScottBradley`, "Chiral Gauge Matter, Soliton Clocks, and Bimetric Gravity in a Shared Effective Field Theory Window" (December 18, 2026), [Zenodo 25399376](https://zenodo.org/records/25399376); source at [`paper/main.tex`](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/paper/main.tex) |
| The application & `v0.1.0` thread posts | Opening post of discussion #815 (2026-12-21, 08:12 UTC); admission answers ([discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585), 2026-12-22); § 11 clarifications ([discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694), 2026-12-23). Verbatim copy and SHA-256 hashes in [`archive/d815/`](archive/d815/_INDEX.md) (`7774f9f6…`, `49b6abc8…`, `57fd85e8…`) |
| Refereed status | The `v0.1.0` paper is published in the author's own journal and on Zenodo; `v0.2.0` proposals `P271`–`P281` live in the public repository. No refereed venue is named |

**One candidate at a time, ancestry preserved.** Moving the pin from `v0.1.0` to
`v0.2.0` upgrades the column's active specification while keeping `v0.1.0`'s frozen
tag and existing [M13.2](findings/m13_2_maintainer_review.md) validation scoped
strictly to `v0.1.0`'s classical toy Set A Adkins-Nappi action (no automatic transfer
to `v0.2.0`'s modified $\pi + E_4 + \omega$ soliton; carry-over or re-validation is
for the maintainers).

### Summary of changes from `v0.1.0` (`P254`–`P270`) to `v0.2.0` (`P254`–`P281`)

1. **Single-metric warped stereoma unification (`P280`, superseding the two opposite dielectrics of `P259`/`P272`):** Replaces the supplied $Z_\gamma = \mathrm{sech}^4$ (`P259`) and $Z_{\mathrm{chiral}} = \cosh^4$ (`P272`) profiles with pure 5D Yang-Mills on ONE phenomenological finite-$b$ warped metric $ds_5^2 = \cosh^2(y/w)\eta_{\mu\nu}dx^\mu dx^\nu + dy^2$ ($y \in [-bw, bw]$, $b = 2.0$, zero supplied $Z$), deriving the emergent pion, vector/axial meson tower, induced Skyrme $E_4$ term, and 5D $U(2)$ Chern-Simons $\omega$ coupling from $N_c = 3$ and PDG $(f_\pi, m_\pi, m_\rho)$. Documents the NEC-exact vacuum 6D $\mathrm{AdS}_6$ soliton 5D antipodal diameter probe separately as a NEC-clean flavor alternative.
2. **Non-rigid rotating soliton clock (`P271`):** Resolves the full 2D axisymmetric sub-pion rotating branch ($\Omega_h = 0.93505 < m_\pi = 1$, $\Delta E = 0.80079$) and neutral WZW radiative portal on the `v0.1.0` toy benchmark.
3. **5D $\mathcal{N}=1$ BPS wall UV Lorentz protection (`P273` Attempt `0002`):** Moves `P269`'s Wess-Zumino regulator onto a 4D $\mathcal{N}=1$ wall superspace on compatible adjoint finite-interval domains ($H_-/H_+$ split $2.09\times 10^{-13}$) with two-face sequestering ($\Delta c = 1.23\times 10^{-17}$).
4. **Fermion-to-tetrad gravity, optics, dark matter proxy & self-acceleration (`P274` Attempt `0002`, `P275` Attempt `0002`):** Establishes the corrected visible-face mixing $\chi = b/a = (C_R^-/C_R^+)(\Lambda_-/\Lambda_+)^2 = 6.80\times 10^{-6}$ at $\Lambda_-/\Lambda_+ = 1/420$, full $(3+1)$D ADM double-coupling Hessian rank 4, algebraic 6D relative-Lorentz elimination, numerical null-geodesic light deflection and Shapiro delay, geometric shadow-soliton DM proxy, and shared $c_{\mathrm{dS}} = 1$ zero-bare-$\Lambda$ Hassan-Rosen self-acceleration.
5. **Physical-scale baryons, zero-fit hadron estimates, overconstrained $T^2/\mathbb{Z}_2$ flavor & full 31-row compatibility workspaces (`P276`–`P279`, `P281`):** Adds common-$f_\pi$ vectorlike wall electron ($0.511\ \mathrm{MeV}$), 3D GPU $B=1$ split barrier and bound $B=2, 3, 4$ nuclei, zero-fit Target A 5D CS + toroidal-inertia baryon estimates ($\mu_p/\mu_n = -1.522$ vs PDG $-1.460$), and overconstrained magnetized $T^2/\mathbb{Z}_2$ coprime $(4, 5, -9)$ 3-generation flavor (`P281`) alongside architectural compatibility checks covering the remaining rows of the 31-row matrix.

## 2. Arena

Continuum fields in natural units ($\hbar = c = 1$ on the active `v0.2.0` warped slab,
anchored to SI/MeV via PDG $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$).
The active gauge/matter stereoma lives in $(4+1)$ dimensions on the finite warped
interval $y \in [-bw, bw]$ ($b = 2.0$); the reduced nonlinear pion-vector soliton and
two-face induced gravity sectors live in $(3+1)$ dimensions; the optional flavor
compactification (`P281` B2) adds a magnetized orbifold $T^2/\mathbb{Z}_2$.

## 3. Dynamics (Active `v0.2.0` Canonical Specification)

To keep **one unambiguous candidate action** per OpenWave rules, the active `v0.2.0`
specification fixes the following sector actions and boundary conditions (with
alternative probes and frozen `v0.1.0` benchmarks clearly labeled as secondary):

### 3.1 Single-metric 5D warped stereoma & chiral wall (`P259`, `P261`, `P272`, `P273`, `P280`)

Pure 5D $U(2)$ (and $U(1)_Y$) Yang-Mills with **zero supplied dielectric function $Z(y)$** on the phenomenological finite-$b$ warped metric ($b = 2.0$, $t = \tanh b = 0.96403$):

```math
ds_5^2 = a(y)^2 \eta_{\mu\nu} dx^\mu dx^\nu + dy^2, \qquad a(y) = \cosh(y/w), \qquad S_{\mathrm{YM}} = -\frac{1}{2 g_5^2}\int_{-bw}^{bw} dy \int d^4x\,\sqrt{-g}\,\mathrm{Tr}(F_{MN} F^{MN}) .
```

- **Boundary conditions & permitted gauge transformations:** Neumann $\partial_y A_\mu(\pm bw) = 0$ selects the flat massless 4D photon ($v_g = c = 1$, bulk term $2 b \kappa$ with $\kappa \equiv w/g_5^2$, requiring a positive visible-face kinetic matching input $\Delta(1/e_4^2) = 1/e_4^2 - 2 b \kappa_2 = 10.8443$ at $b = 2.0$ to hit $\alpha^{-1} = 137.036$). Dirichlet $A_\mu(\pm bw) = 0$ (quotiented by $g(\pm bw) = I$) yields the physical Wilson-line pion $U(x) = \mathcal{P}\exp\bigl(i\int_{-bw}^{bw} A_y\,dy\bigr)$ with $f_\pi^2 = 2\kappa/(w^2 t)$ and discrete vector/axial-vector meson tower $-(1-z^2)\psi_n'' = \lambda_n \psi_n$ ($z = \tanh(y/w) \in [-t, t]$), obeying the universal all-$b$ sum rule $\sum_V g_n^2/m_n^2 = 1/(3 f_\pi^2)$ ($\mathrm{KSRF\text{-}II} \ge 3/2$) and exact Dirichlet-to-Neumann $\Pi_{V-A}(Q^2) = -(f_\pi^2/Q^2)\,2t/u(t)$.
- **Bulk-NEC status & NEC-exact alternative probe:** In 5D Einstein gravity with flat slices, $R_5 = (-20 + 12\mathrm{sech}^2(y/w))/w^2$ and $R_{MN}k^M k^N = -3\mathrm{sech}^2(y/w)/w^2 < 0$, so Route A1 is explicitly a phenomenological warped geometry. `P280` Route A2 documents a distinct NEC-exact vacuum 6D $\mathrm{AdS}_6$ soliton cigar ($R_{MN} = -5 g_{MN}$, smooth cap $\Delta\theta = 4\pi/5$) with a 5D antipodal diameter flavor probe ($\theta = 0, 2\pi/5$; $m_{a_1}/m_\rho = 1.6679$, $m_{\rho'}/m_\rho = 2.3498$, same universal $\mathrm{KSRF\text{-}II} \ge 3/2$); because $\int W_4\,du$ diverges on the infinite probe, Route A2 is kept strictly as a documented NEC-clean flavor probe rather than a competing full action.
- **Wall fermions & anomaly cancellation (`P259`, `P261`, `P272`):** Minimal anomaly-free 5-Weyl chiral set $\lbrace 1, 5, -7, -8, 9 \rbrace$ ($\sum q_i = \sum q_i^3 = 0$, Stora-Zumino descent ratio 3) plus a vectorlike 4D wall electron ($m_e = 0.511\ \mathrm{MeV}$ at common hadronic scale, `P272` Attempt `0002`, `P276`). `P258` remains the Stage $1 \to 2$ UV Wilson-curvature diagnostic.

### 3.2 Induced $\pi + E_4 + \omega$ soliton & non-rigid clock (`P264`, `P268`, `P271`, `P277`, `P279`, `P280`, `P281`)

Reducing the 5D $U(2)$ Yang-Mills + Chern-Simons action of § 3.1 onto the emergent pion $U(x)$ and lowest isoscalar vector $\omega_\mu(x)$ yields the 4D static energy (in $f_\pi = 1$ units):

```math
E_{\mathrm{stat}}[U,\omega_0] = \int d^3x \left[ \frac{1}{4}\mathrm{Tr}(\partial_i U^\dagger \partial_i U) + \frac{m_\pi^2}{2}\mathrm{Tr}(1 - U) + \frac{\kappa_4}{32}\mathrm{Tr}\bigl(-[L_i, L_j]^2\bigr) - \frac{1}{2}(\nabla\omega_0)^2 - \frac{1}{2}m_V^2 \omega_0^2 + g_\omega\,\omega_0 B^0 \right] ,
```

where **zero baryon parameters are fitted**: fixing $N_c = 3$ and PDG $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$ ($m_\rho/f_\pi = 8.3903$) determines $\kappa_4 = 0.018931$ and $g_\omega = 8.7387$ on the $b = 2.0$ slab ($\kappa_4 = 0.018940$, $g_\omega = 8.7194$ at $b \to \infty$, shifting baryon observables by $< 0.25\%$).
- **Frozen `v0.1.0` benchmark (`M13.1`, `M13.2`, `P271`):** Setting $\kappa_4 = 0$ and $(f_\pi, m_\pi, m_V, g_\omega) = (1, 1, \sqrt{3}, 15)$ recovers the `v0.1.0` toy Set A Adkins-Nappi benchmark used for `M13.1`, `M13.2`, `M13.3`–`M13.5`, and `P271`'s 2D non-rigid sub-pion rotating clock ($\Omega_h = 0.93505 < m_\pi = 1$).
- **Multi-baryon & nuclei (`P277`, `P279`, `P280`):** Unlike pure toy Set A ($\kappa_4 = 0$, which fails to bind $B=2$), the induced Skyrme $E_4$ + short-range $m_V = 8.39 f_\pi$ action binds $B = 2$ ($+4.28\%$ classical on Target A; $+4.08\%$ on `P272` ancestor) with oblate $Q_{zz}^{\mathrm{body}} < 0 \implies$ positive axial $J=M=1, K=0$ Braaten-Carson lab quadrupole $Q_d = -\frac{1}{5} Q_{zz}^{\mathrm{body}} > 0$, and yields a monotonic classical binding curve $B = 1 \to 2 \to 3 \to 4$ (`P279`).

### 3.3 Two-face induced tetrad gravity, optics, dark matter proxy & cosmology (`P262`, `P265`, `P270`, `P274`, `P275`)

Retains the Hassan-Rosen two-metric / two-tetrad polynomial 4-form interaction $V(\beta; E_+, E_-) = \sum_{n=0}^4 \beta_n \det(E_+)\,e_n(E_+^{-1} E_-)$ with matter on the visible metric $g$ only. `P274` Attempt `0002` derives the corrected visible-face mixing $\chi = b/a = (C_R^-/C_R^+)(\Lambda_-/\Lambda_+)^2 = 6.80\times 10^{-6}$ at $\Lambda_-/\Lambda_+ = 1/420$ (replacing bulk 5D EH gravity with two-face induced gravity), proves rank-4 $(3+1)$D ADM double-coupling lapse obstruction, and eliminates the 6D relative-Lorentz modes algebraically. `P275` Attempt `0002` adds numerical null-geodesic light deflection and Shapiro delay ($\gamma - 1 = -4.535\times 10^{-6}$, Cassini-safe), a geometric shadow-soliton DM cross-section proxy (noting linear $c=1$ bimetric $f$-matter repulsion at $r < m_{\mathrm{FP}}^{-1}$ requires nonlinear Vainshtein screening or a $g$-coupled neutral sector), and shared $c_{\mathrm{dS}} = 1$ zero-bare-$\Lambda$ Hassan-Rosen self-acceleration (Higuchi ratio $36{,}751 \gg 1$, $q_0 = -0.5275$).

### 3.4 Wall-realized 5D $\mathcal{N}=1$ BPS UV Lorentz protection (`P269`, `P273`)

`P273` Attempt `0002` realizes `P269`'s Wess-Zumino speed-splitting cancellation directly on the wall via a 4D $\mathcal{N}=1$ wall superspace on compatible adjoint finite-interval domains ($H_-/H_+$ split $2.09\times 10^{-13}$), eigenfunction-derived Yukawa overlaps, and two-face sequestering ($\Delta c = 1.23\times 10^{-17}$ on the `P272` slab).

### 3.5 Flavor, weak/strong compatibility & internal modules (`P254`, `P256`, `P260`, `P263`, `P278`, `P279`, `P281` B2)

- **Overconstrained magnetized $T^2/\mathbb{Z}_2$ flavor (`P281` B2):** On untwisted $T^2/\mathbb{Z}_2$ with coprime fluxes $(M_L, M_R, M_H) = (4, 5, -9)$ ($3$ even left $\times$ $3$ even right $\times$ single fixed even Higgs mode $k=4$, zero free VEV weights), calibrating ONE real modulus $T^* = 1.24297$ ($\mathrm{Re}\,\tau = 0$) to $m_\mu/m_e = 206.768$ predicts $m_\tau/m_\mu = 19.115$ (PDG $16.817$, $+13.7\%$); at the zero-continuous-parameter algebraic modulus $\tau = i\sqrt{3/2}$, $m_\mu/m_e = 189.14$ and $m_\tau/m_\mu = 18.45$. Cross-sector overlap $|U_L(k=0)^\dagger U_L(k=4)|$ is mass-ordering inverted ($|V_{13}| = 0.966$, $|V_{31}| = 0.997$, not near-diagonal CKM).
- **Compatibility workspaces (`P278`, `P279`):** Smooth continuum multi-center stereoma overlaps and 3-flavor PMNS ODE (`P278`); anomaly-forced fractional quark hypercharges ($Q_u = +2/3, Q_d = -1/3$), dual-superconductor Cornell flux-tube BVP ($\sigma = 0.950\ \mathrm{GeV/fm}$), and chiral $V-A$ muon/beta decay templates (`P279`). Internal modules (`P254`, `P256`, `P260`, `P263`) carry no `MODELS.md` row.

## 4. What is the column's own, what is supplied, and the tier of each sector

| Sector | Tier claimed | What the assembly computes | Supplied, chosen or assumed |
| --- | --- | --- | --- |
| Single-metric stereoma & chiral wall (`P259`, `P261`, `P272`, `P280`) | 1 | Massless Neumann photon + Dirichlet emergent pion/meson tower (`m_{a1}/m_rho`, exact `Pi_{V-A}`, universal `KSRF-II >= 3/2`), anomaly descent, 5-charge minimum, positive Sakharov weight `C_R = +10` (`+14` minimal) | Warped metric `a(y) = cosh(y/w)` on `[-bw, bw]` (`b = 2.0`, bulk-NEC-violating phenomenological metric), positive face EM kinetic matching input `Delta(1/e^2) = 10.8443`, charge set |
| Induced `pi + E_4 + omega` soliton & clock (`P264`, `P268`, `P271`, `P277`, `P279`–`P281`) | 1 | Zero-fit `kappa_4, g_omega` from 5D YM+CS; 1D/3D `B = 1..4` solitons, bound `B = 2` deuteron (`+Q_d`), `B = 1` split barrier, 2D/3D non-rigid sub-pion clock (`P271`), truncated charge radii & conventional rotor estimates (`Delta-N`, `mu_p/mu_n`) | Meson scale anchors `(f_pi, m_pi, m_rho)` and `N_c = 3`; truncation to `pi + E_4 + omega` (full 5D YM tower without CS shrinks instanton); toy Set A retained for frozen `v0.1.0` benchmarks |
| Gravity, optics, DM proxy & cosmology (`P262`, `P265`, `P270`, `P274`, `P275`) | 1 | Corrected face mixing `chi = 6.80e-6`, ADM rank-4 obstruction, 6D relative-Lorentz elimination, numerical null-geodesic deflection & Shapiro delay, shared `c_{dS} = 1` zero-bare-`Lambda` HR self-acceleration | Hassan-Rosen / two-tetrad action structure and cutoff ratio `Lambda_-/Lambda_+ = 1/420`; non-perturbative fermion-to-tetrad path-integral measure remains open; DM proxy is geometric (linear `f`-matter repulsion noted) |
| Wall UV Lorentz protection (`P269`, `P273`) | 1 | Adjoint finite-interval 4D `N = 1` wall superspace (`H_-/H_+` split `2.09e-13`), eigenfunction Yukawa overlaps, two-face sequestering `Delta c = 1.23e-17` | 5D `N = 1` BPS wall superpotential and soft-breaking sequestering geometry |
| Flavor & SM compatibility (`P276`–`P279`, `P281` B2) | 1 (B2) / 2 (compat) | Negative `T^2` discriminators; 1-parameter `(4,5,-9)` `Z_2`-even holdout (`m_tau/m_mu = 19.12`); dual-superconductor flux-tube BVP; Hydrogen radial orbitals & 3-flavor PMNS ODE | Discrete flux triple `(4,5,-9)` and Higgs mode `k = 4` selection; fitted separations (`P278`), strong isospin shift (`P277`), and SM weak templates (`P279`) explicitly flagged as compatibility checks |
| Internal modules (`P254`, `P256`, `P260`, `P263`) | Auxiliary, 2 or 3 | Motivation for the wall | No row rests on them |

## 5. Particle and charge

- **Baryons & nuclei (`B = 1..4`):** Topological $SU(2)$ chiral solitons stabilized by induced Skyrme $E_4$ + 5D CS $\omega_\mu$, with fermionic 720° WZW spin-$\frac{1}{2}$ sign $(-1)^{N_c B}$ (`P277`), positive-core/negative-shell neutron charge profile ($\langle r_n^2\rangle < 0$), and bound $B = 2, 3, 4$ multi-solitons (`P277`, `P279`, `P280`).
- **Electron & leptons:** Vectorlike 4D wall electron ($m_e = 0.511\ \mathrm{MeV}$) anchored to the common hadronic scale (`P272`, `P276`); 3-generation lepton hierarchy modeled via overconstrained magnetized $T^2/\mathbb{Z}_2$ $(4, 5, -9)$ overlaps (`P281` B2) and smooth multi-center compatibility overlaps (`P278`).
- **Charge:** Chiral anomaly-free wall charges (including anomaly-forced fractional quark hypercharges $Q_u = +2/3, Q_d = -1/3$, `P279`) alongside topological baryon number $B \in \mathbb{Z}$ coupled via Gell-Mann-Nishijima $Q = B/2 + I_3$.

## 6. The ledger: inputs, calibration targets, predictions

| Kind | On the active `v0.2.0` candidate |
| --- | --- |
| Inputs | Warped slab half-width $b = 2.0$, PDG meson anchors $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$ and $N_c = 3$; positive face EM kinetic matching input $\Delta(1/e_4^2) = 10.8443$; wall Yukawa coupling $g_Y$ (clearing the `#825` review note) and anomaly-free charge set; two-face cutoff ratio $\Lambda_-/\Lambda_+ = 1/420$ and HR scales $(M_g, M_f, \beta_n)$; UV soft-breaking parameters $(m_f/\Lambda, m_{\mathrm{soft}}/\Lambda)$; discrete magnetized-$T^2/\mathbb{Z}_2$ flux triple $(4, 5, -9)$ and Higgs mode $k = 4$ (with 1 real modulus $T$ in the 1-parameter holdout). Toy Set A $(1, 1, \sqrt{3}, 15)$ retained only for frozen `v0.1.0` / `P271` benchmarks |
| Calibration targets | $(f_\pi, m_\pi, m_\rho)$ fix the hadronic scale and $w, \kappa$ (zero baryon parameters fitted); $m_\mu/m_e = 206.768$ calibrates $T^* = 1.24297$ in the 1-parameter `P281` B2 holdout; compatibility workspaces (`P276`–`P279`) explicitly flag calibrated anchors ($m_e$, strong $m_d - m_u$ shift, `P278` centers) |
| Predictions | **Structural & dimensionless (`v0.1.0` + `v0.2.0`):** 5-charge minimum, descent ratio 3, $r_u \ge -1/3$, shear margin $> 31/30$, $F_\Psi \equiv F_\Phi$, $\delta \le 27/236$, universal all-geometry $\mathrm{KSRF\text{-}II} \ge 3/2$, exact $\kappa$-independent $m_\rho r_{I=0} = 1.2217$ and $g_A^2(\mu_S/\mu_V) = 0.06985$. **Quantitative zero-fit / overconstrained (`P280`–`P281`):** $m_{a_1}/m_\rho = 1.776$ ($b=2$ slab) / $1.668$ (6D $\mathrm{AdS}_6$ probe, PDG $1.59$–$1.63$); zero-fit 5D CS + toroidal-inertia conventional rotor $\mu_p/\mu_n = -1.522$ (PDG $-1.460$, $4.2\%$), $\Delta - N = 390.5\ \mathrm{MeV}$ (PDG $293.7$), truncated $r_p = 0.741\ \mathrm{fm}$, $\langle r_n^2\rangle = -0.312\ \mathrm{fm}^2 < 0$; 3D GPU $B=2$ classical binding $+4.28\%$ and axial $Q_d = +0.0458\ \mathrm{fm}^2 > 0$; 1-parameter $T^2/\mathbb{Z}_2$ holdout $m_\tau/m_\mu = 19.12$ (PDG $16.82$, $+13.7\%$) |

## 7. The 31-row matrix map (`v0.2.0`)

Explicitly separates **Dynamical PDE / BVP / Zero-Fit** tasks (`M13.3`–`M13.7`) from the **Architectural & Analytical Compatibility Subset** (`M13.8`). Existing `MODELS.md` icons are unchanged by this pin PR; only Row 4 is currently ✅ (scored on `v0.1.0`).

| Matrix rows | `v0.2.0` proposals | Track & status | What is computed vs. supplied / caveats |
| --- | --- | --- | --- |
| Row 4 (Particle stability) | `P264`, `P268`, `P271`, `P280` | ✅ on `v0.1.0` ([M13.2](findings/m13_2_maintainer_review.md)); `M13.5`/`M13.7` on `v0.2.0` | Validated on `v0.1.0` toy Set A; `v0.2.0` changes soliton action to $\pi + E_4 + \omega$ (carry-over/re-validation is maintainer-gated) |
| Row 8 (Pair annihilation) | `P264` + 3D GPU prior pilot (`collab/openwave-m13-3`) | Track 1 (`M13.3`, queued) | Unconstrained 8-arm 3D $B=+1/-1$ annihilation vs $B=+1/+1$ rebound (toy Set A, prior author pilot) |
| Row 21 (Lorentz covariance) | `P269`, `P273` + 3D GPU prior pilot (`collab/openwave-m13-4`) | Track 1 (`M13.4`, queued) | 3D boosted Lorentz contraction ($0.015\%$–$0.204\%$) + magnetic pinch controls (prior pilot) + 5D $\mathcal{N}=1$ BPS wall sequestering ($\Delta c = 1.23\times 10^{-17}$) |
| Row 3 (de Broglie clock) | `P271` + 3D GPU prior pilot (`collab/openwave-m13-5`) | Track 1 (`M13.5`, queued) | 2D/3D seeded non-rigid sub-pion rotating branch ($\Omega_h = 0.93505 < m_\pi = 1$, $4.008$ turns on $160^3$, prior pilot; rotating-branch benchmark, not self-starting $\omega = mc^2/\hbar$) |
| Rows 29–30 (Maxwell EM waves, Klein-Gordon) | `P280`, `P276` | Track 1 (`M13.6`, queued) | Single-metric 5D Maxwell+$\rho$ waves on $a(y)=\cosh(y/w)$ (zero supplied $Z$; bulk Neumann energy drift $9.7\times 10^{-9}$) + 3D $64^3$ nonlinear $S^3$ pion KG dispersion |
| Rows 1, 13–17 (Charge quant., baryons, deuteron, nuclei) | `P280`, `P281`, `P277`, `P279` | Track 1 (`M13.7`, queued) | Zero-fit 5D CS $B=1$ BVP + toroidal inertia ($\mu_p/\mu_n = -1.522$, $\langle r_n^2\rangle < 0$), 3D GPU $B=1$ split barrier, bound $B=2$ deuteron ($+Q_d$), and $B=3, 4$ binding curve (classical/truncated estimates noted; includes `v0.2.0` Row 4 recheck if requested) |
| Rows 2, 5–7, 9–12, 18–20, 22–28, 31 (Remaining 19 rows) | `P275`–`P279`, `P281` B2 | Track 2 (`M13.8`, compatibility & analytical subset) | Bundled reproducible Python/Lean oracles: numerical null-geodesic deflection/Shapiro & zero-bare-$\Lambda$ HR self-acceleration (`P275`), geometric DM proxy (`P275`), wall electron/$g=2$/Belinfante $J=\hbar/2$/KK Coulomb/Hydrogen (`P276`), WZW 720° sign & $SU(3)$ GMO (`P277`), overconstrained $T^2/\mathbb{Z}_2$ $(4,5,-9)$ flavor (`P281` B2) & PMNS ODE (`P278`), fractional quarks/flux-tube BVP/$V-A$ weak templates (`P279`) — architectural compatibility items explicitly labeled as such |

## 8. Consumption rules: how this column is scored

Unchanged from `v0.1.0` (admission reply [discussioncomment-20598757](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20598757) and [the bar](../../../../MODELS.md#summary-status)): declared or supplied pieces earn no icon of their own; maintainers decide every cell one at a time from in-platform artifacts; Lean theorems certify their stated reduced identities; toy benchmarks and compatibility checks are explicitly labeled.

## 9. Falsifiers

Unchanged from `v0.1.0` (§ 9: solar-system $\chi > 3\times 10^{-5}$ or $F_\Psi \ne F_\Phi$, preferred-frame $\Delta c > 10^{-16}$ at $m_{\mathrm{soft}}/\Lambda \le 10^{-6}$, detuned bimetric ghost $\delta > 27/236$, and sub-pion clock gap $\ge m_\pi$), plus two new `v0.2.0` structural tests:
- **Minimal-YM KSRF-II bound (`P280`):** Any minimal single-metric stereoma YM reduction predicts $\mathrm{KSRF\text{-}II} \ge 3/2$ (deviations below $3/2$ require higher-derivative bulk operators).
- **Pion-only $\kappa$-invariant test (`P281` B1):** Pure $E_2 + E_4$ predicts $g_A^2(\mu_S/\mu_V) = 0.06985$ vs PDG $0.3041$, quantifying the vector-meson deficit.

## 10. Open tensions and documented negatives

- **Resolved since `v0.1.0`:** Opposite supplied dielectrics (replaced by `P280`), missing vectorlike electron (`P272`/`P276`), rigid-rotor-only clock (`P271`), off-wall UV regulator (`P273` Attempt `0002`), and $C_R = +1$ margin (raised to $+10/+14$ in `P272`).
- **Remaining open tensions & frontiers (`v0.2.0`):** (1) Route A1's 5D $\cosh(y/w)$ metric violates bulk 5D Einstein NEC ($-3\mathrm{sech}^2/w^2 < 0$), while Route A2's NEC-exact 6D $\mathrm{AdS}_6$ probe has divergent infinite-probe photon norm; (2) full 5D YM instanton tower restoration without CS shrinks a charge-1 soliton toward $8\pi^2/g_5^2$; (3) non-perturbative fermion-to-tetrad measure inducing $S_{\mathrm{EH}}[E_\pm]$ (`P270`/`P274`); (4) linear $c=1$ bimetric $f$-matter repulsion at $r < m_{\mathrm{FP}}^{-1}$ (`P275`); (5) dynamical Higgs-mode selection and inverted cross-sector ordering (`|V_13|=0.966`) in `P281` B2; (6) 1-loop 3D soliton Casimir determinant and quantum dressed clock lifetime (`P268`/`P271`).
- **Documented negatives preserved from `v0.1.0`:** `P254`, `P255`, `P257`, `P264` (NJL $O(\partial^4)$), `P265` (24D flat embedding), `P269` (unprotected cutoffs & weak 5-Weyl running), plus `v0.2.0` controls: pure toy Set A fails to bind $B=2$ (`-3.41%`, `P277`), single-$g_5$ zero-boundary-kinetic EM + bulk 5D EH has no joint window (`b \ge 383.8` vs `b \le 43.6`, `P280`), and magnetized-$T^2$ $(3,-3,0)$ / $(3,3,-6)$ discriminators (`P281`).

## 11. Open, and author-gated

All three `v0.1.0` § 11 clarifications were settled on 2026-12-23 ([discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694)). Remaining author-gated / maintainer-coordination items for `v0.2.0`:
- **Carry-over of Row 4 (`M13.2`):** Confirm with maintainers whether Row 4 retains its `v0.1.0` toy Set A ✅ cell alongside a new `v0.2.0` $\pi + E_4 + \omega$ free-evolution check under `M13.7`.
- **Execution order:** `M13.3`–`M13.8` queued on [`m13_roadmap.md`](m13_roadmap.md); each execution PR follows pre-registered gates and carries independent replay scripts.
