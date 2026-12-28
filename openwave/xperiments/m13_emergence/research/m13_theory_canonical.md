# M13 Emergence: theory canonical

> Canonical when later documents in this column disagree. Originally drafted by the
> maintainers at scaffold time (2026-12-22) from the application thread
> ([discussion #815](https://github.com/openwave-labs/openwave/discussions/815)),
> the paper of record and `v0.1.0`; updated by the author on 2026-12-23 to settle the
> § 11 clarifications and then to advance the candidate pin from `v0.1.0` to `v0.2.1`
> with full `v0.1.0` ancestry preserved. The author owns it: corrections by pull
> request. Nothing on this page is an in-platform result.

## 1. Specification of record, and the pin

| Item | Value |
| --- | --- |
| Active candidate pin | [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at tag `v0.2.1`, commit `5f409928a37a2bb99b100a798d293ae198895e66`, proposals `P254` to `P283` (`18` Lean 4.37.1 modules / `686` theorems, `30/30` Python oracles), MIT license (task-branch execution archives: `M13.4.1` Row 8 at `collab/openwave-m13-4-1-p282@b7ef37d6`, [note](findings/m13_4_1_method_note.md)) |
| Ancestry baseline (`v0.1.0`, frozen) | [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at tag `v0.1.0`, commit `e627fb68cca78b54fb0bf9f22cd6f3396c600804`, proposals `P254` to `P270`; remains the exact specification scored by closed tasks [M13.1](tasks/m13_1_task_details.md) and [M13.2](tasks/m13_2_task_details.md). Its canonical page is kept word for word in [`m13_theory_canonical_v0_1_0.md`](m13_theory_canonical_v0_1_0.md) |
| The paper of record (`v0.1.0`) | D. Woods and `@CharlesScottBradley`, "Chiral Gauge Matter, Soliton Clocks, and Bimetric Gravity in a Shared Effective Field Theory Window" (December 18, 2026), [Zenodo 25399376](https://zenodo.org/records/25399376); source at [`paper/main.tex`](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/paper/main.tex) |
| The application & `v0.1.0` thread posts | Opening post of discussion #815 (2026-12-21, 08:12 UTC); admission answers ([discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585), 2026-12-22); § 11 clarifications ([discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694), 2026-12-23). Verbatim copy and SHA-256 hashes in [`archive/d815/`](archive/d815/_INDEX.md) (`7774f9f6…`, `49b6abc8…`, `57fd85e8…`) |
| Refereed status | The `v0.1.0` paper is published in the author's own journal and on Zenodo; `v0.2.1` proposals `P271`–`P283` live in the public repository. No refereed venue is named |

**One candidate at a time, ancestry preserved.** Moving the pin from `v0.1.0` to
`v0.2.1` upgrades the column's active specification while keeping `v0.1.0`'s frozen
tag and existing [M13.2](findings/m13_2_maintainer_review.md) validation scoped
strictly to `v0.1.0`'s classical toy Set A Adkins-Nappi action (no automatic transfer
to `v0.2.1`'s modified $\pi + E_4 + \omega$ soliton: the re-validation run is the
author's, `M13.3`, and the maintainers decide the cell from it).

### Summary of changes from `v0.1.0` (`P254`–`P270`) to `v0.2.1` (`P254`–`P283`)

1. **Bulk-NEC-exact single-metric warped stereoma unification (`P280`, `P282`):** Replaces the two opposite supplied dielectrics ($Z_\gamma = \mathrm{sech}^4$ of `P259` vs. $Z_{\mathrm{chiral}} = \cosh^4$ of `P272`) AND resolves `P280` Route A1's bulk-NEC violation by placing pure 5D Yang-Mills on ONE UV-capped vacuum 6D Einstein $`\mathrm{AdS}_6`$ soliton 5D antipodal diameter probe ($`r \in [r_0, r_{\mathrm{UV}}]`$, $r_{\mathrm{UV}}/r_0 = 10$, $S = 2.5799$, $a(s) = \cosh^{2/5}(5s/2)$, smooth interior bulk $R_{MN} = -5 g_{MN} \implies R_{MN}k^M k^N \equiv 0$, zero supplied $Z$), unifying the finite-norm Neumann 4D photon and the Dirichlet emergent pion/meson/baryon tower ($m_{a_1}/m_\rho = 1.6802$, universal $\mathrm{KSRF\text{-}II} = 1.5013 \ge 3/2$, derived $\kappa_4 = 0.018927$, $g_\omega = 8.6884$). Keeps `P280` Route A1 ($`a(y) = \cosh(y/w)`$) as the exact Gegenbauer analytic benchmark.
2. **Non-rigid rotating soliton clock (`P271`):** Resolves the full 2D axisymmetric sub-pion rotating branch ($`\Omega_h = 0.93505 < m_\pi = 1`$, $\Delta E = 0.80079$) and neutral WZW radiative portal on the `v0.1.0` toy benchmark.
3. **5D $\mathcal{N}=1$ BPS wall UV Lorentz protection (`P273` Attempt `0002`):** Moves `P269`'s Wess-Zumino regulator onto a 4D $\mathcal{N}=1$ wall superspace on compatible adjoint finite-interval domains ($H_-/H_+$ split $2.09\times 10^{-13}$) with two-face sequestering ($\Delta c = 1.23\times 10^{-17}$).
4. **Fermion-to-tetrad gravity, optics, dark matter proxy & self-acceleration (`P274` Attempt `0002`, `P275` Attempt `0002`):** Establishes the corrected visible-face mixing $\chi = b/a = (C_R^-/C_R^+)(\Lambda_-/\Lambda_+)^2 = 6.80\times 10^{-6}$ at $\Lambda_-/\Lambda_+ = 1/420$, full $`(3+1)`$D ADM double-coupling Hessian rank 4, algebraic 6D relative-Lorentz elimination, numerical null-geodesic light deflection and Shapiro delay, geometric shadow-soliton DM proxy, and shared $c_{\mathrm{dS}} = 1$ zero-bare-$`\Lambda`$ Hassan-Rosen self-acceleration.
5. **Full gauged baryon currents, aligned $T^2/\mathbb{Z}_2$ flavor & 31-row compatibility workspaces (`P276`–`P279`, `P281`, `P283`):** Adds common-$`f_\pi`$ vectorlike wall electron ($0.511\ \mathrm{MeV}$), 3D GPU $B=1$ split barrier and bound $B=2, 3, 4$ nuclei, full consistent gauged baryon currents on `P282` (`P283`: toroidal wrong-radius discriminator to $1.35\times 10^{-11}$, consistent $\langle r_n^2\rangle = -0.2476\ \mathrm{fm}^2$, direct $E_2+E_4+\omega$ Noether $g_A = 0.8209$ matching PCAC Ward identity to $7\times 10^{-8}$, and minimally gauged zero-fit $\mu_p/\mu_n = -1.4431$ within $`1.15\%`$ of PDG $-1.4599$), and true near-diagonal mass-ordered $`T^2/\mathbb{Z}_2`$ alignment on $`Q=(5,0,0,+)`$ vs $`R=6,7`$ (`diag = 0.999, 0.988, 0.989`; 16 exact 3-generation bundles classified; single-Higgs $`J_{\mathrm{CP}} = 0`$ theorem proved), alongside compatibility checks for the remaining rows.

## 2. Arena

Continuum fields in natural units ($\hbar = c = 1$ on the active `v0.2.1` `P282` probe,
anchored to SI/MeV via PDG $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$).
The active gauge/matter stereoma lives in $(4+1)$ dimensions on the proper-coordinate
interval $s \in [-S, S]$ ($S = 2.580$ at passive UV cutoff $r_{\mathrm{UV}}/r_0 = 10$)
of the 5D antipodal diameter probe inside the 6D $\mathrm{AdS}_6$ soliton; the reduced
nonlinear pion-vector soliton and two-face induced gravity sectors live in $(3+1)$
dimensions; the optional flavor compactification (`P281` B2, `P283`) adds a magnetized
orbifold $T^2/\mathbb{Z}_2$.

## 3. Dynamics (Active `v0.2.1` Canonical Specification)

To keep **one unambiguous candidate action** per OpenWave rules, the active `v0.2.1`
specification fixes the following sector actions and boundary conditions (with
alternative probes and frozen `v0.1.0` benchmarks clearly labeled as secondary):

### 3.1 Bulk-NEC-exact single-metric UV-capped 6D $\mathrm{AdS}_6$ stereoma & chiral wall (`P259`, `P261`, `P272`, `P273`, `P280`, `P282`)

Pure 5D $U(2)$ (and $`U(1)_Y`$) Yang-Mills with **zero supplied dielectric function $`Z(y)`$** on the 5D antipodal diameter probe ($`\theta = 0, 2\pi/5`$, proper coordinate $`s \in [-S, S]`$, $`S = \frac{2}{5}\mathrm{asinh}\sqrt{(r_{\mathrm{UV}}/r_0)^5 - 1} = 2.5799`$ at passive UV cutoff $r_{\mathrm{UV}}/r_0 = 10$) inside the exact vacuum 6D Einstein $`\mathrm{AdS}_6`$ soliton cigar ($`R_{MN} = -5 g_{MN} \implies R_{MN}k^M k^N \equiv 0`$ everywhere in the smooth interior bulk):

```math
ds_5^2 = a(s)^2 \eta_{\mu\nu} dx^\mu dx^\nu + ds^2, \qquad a(s) = \cosh^{2/5}\!\left(\frac{5s}{2}\right), \qquad S_{\mathrm{YM}} = -\frac{1}{2 g_5^2}\int_{-S}^{S} ds \int d^4x\,\sqrt{-g}\,\mathrm{Tr}(F_{MN} F^{MN}) .
```

- **Boundary conditions & permitted gauge transformations:** Neumann $\partial_s A_\mu(\pm S) = 0$ selects the flat massless 4D photon ($v_g = c = 1$, finite bulk term $2S/g_5^2 = 0.0943$, requiring a positive visible-face kinetic matching input $\Delta(1/e_4^2) = 10.8107$ at $r_{\mathrm{UV}} = 10$; single-$`g_5`$ zero-face-term scaling requires $S \approx 303$). Nonconstant EM modes carry mixed BCs sensitive to the face prescription and are kept separate from the ungauged Dirichlet flavor tower. Dirichlet $A_\mu(\pm S) = 0$ (quotiented by $g(\pm S) = I$) yields the physical Wilson-line pion $U(x) = \mathcal{P}\exp\bigl(i\int_{-S}^{S} A_s\ ds\bigr)$ and discrete vector/axial-vector meson tower $-(a^2\psi_n')' = m_n^2 \psi_n$ ($m_{a_1}/m_\rho = 1.6802$, $m_{\rho'}/m_\rho = 2.3811$), obeying the universal sum rule $\sum_V g_n^2/m_n^2 = 1/(3 f_\pi^2)$ ($\mathrm{KSRF\text{-}II} = 1.5013 \ge 3/2$).
- **UV cutoff boundary scope & `P280` Gegenbauer benchmark:** The UV cutoff $r = r_{\mathrm{UV}}$ is a passive probe boundary with fixed Dirichlet/Neumann data; if promoted to a gravitating 6D cap, $K^\mu_\nu = \sqrt{f}\ \delta^\mu_\nu$ while $K^\theta_\theta = \sqrt{f} + \frac{5}{2 r^5\sqrt{f}} \ne K^\mu_\mu$ (requiring anisotropic junction stress). `P280` Route A1 ($`a(y) = \cosh(y/w)`$) is retained strictly as the exact analytic Gegenbauer/$`\Pi_{V-A}(Q^2)`$ benchmark (flagging its 5D bulk NEC violation).
- **Wall fermions & anomaly cancellation (`P259`, `P261`, `P272`):** Minimal anomaly-free 5-Weyl chiral set $\lbrace 1, 5, -7, -8, 9 \rbrace$ ($\sum q_i = \sum q_i^3 = 0$, Stora-Zumino descent ratio 3) plus a vectorlike 4D wall electron ($m_e = 0.511\ \mathrm{MeV}$ at common hadronic scale, `P272` Attempt `0002`, `P276`). `P258` remains the Stage $1 \to 2$ UV Wilson-curvature diagnostic.

### 3.2 Induced $\pi + E_4 + \omega$ soliton, full gauged currents & non-rigid clock (`P264`, `P268`, `P271`, `P277`, `P279`–`P283`)

Reducing the 5D $U(2)$ Yang-Mills + Chern-Simons action of § 3.1 onto the emergent pion $U(x)$ and lowest isoscalar vector $\omega_\mu(x)$ yields the 4D static energy (in $f_\pi = 1$ units):

```math
E_{\mathrm{stat}}[U,\omega_0] = \int d^3x \left[ \frac{1}{4}\mathrm{Tr}(\partial_i U^\dagger \partial_i U) + \frac{m_\pi^2}{2}\mathrm{Tr}(1 - U) + \frac{\kappa_4}{32}\mathrm{Tr}\bigl(-[L_i, L_j]^2\bigr) - \frac{1}{2}(\nabla\omega_0)^2 - \frac{1}{2}m_V^2 \omega_0^2 + g_\omega\,\omega_0 B^0 \right] ,
```

where **zero baryon parameters are fitted**: fixing $N_c = 3$ and PDG $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$ ($m_\rho/f_\pi = 8.3903$) determines $\kappa_4 = 0.018927$ and $g_\omega = 8.6884$ on the `P282` $r_{\mathrm{UV}} = 10$ probe. `P283` derives the full consistent gauged isovector charge density $\rho_{I=1}^{\mathrm{full}} = (\lambda_{\pi+E_4} + \lambda_{\mathrm{tor}})/\Lambda_{\mathrm{tot}}$ ($\langle r_n^2\rangle = -0.2476\ \mathrm{fm}^2$, $r_p = 0.696\ \mathrm{fm}$, $\Delta - N = 392.3\ \mathrm{MeV}$), verifies the exact PCAC–Noether axial coupling ($g_A = 0.8209$, matching to $6.98\times 10^{-8}$), and proves the minimally gauged isovector magnetic-moment identity ($\Delta\Lambda_{\mu_V}^{\mathrm{min}} = \frac{8\pi}{3}\int g_\omega r^4 B^0\omega_0\ dr = \Lambda_{\mathrm{tor}} - \frac{16\pi}{3}\int r\psi\omega_0'\ dr$, matching to $2.18\times 10^{-12}$), yielding zero-fit minimally gauged $\mu_p/\mu_n = -1.4431$ ($`1.15\%`$ from PDG $-1.4599$, vs conventional rotor $-1.5255$).

- **Frozen `v0.1.0` benchmark (`M13.1`, `M13.2`, `P271`):** Setting $\kappa_4 = 0$ and $(f_\pi, m_\pi, m_V, g_\omega) = (1, 1, \sqrt{3}, 15)$ recovers the `v0.1.0` toy Set A Adkins-Nappi benchmark used for `M13.1`, `M13.2`, the prior author-side pilots (`collab/openwave-m13-3..5`), and `P271`'s 2D non-rigid sub-pion rotating clock ($`\Omega_h = 0.93505 < m_\pi = 1`$).
- **Multi-baryon & nuclei (`P277`, `P279`, `P280`, `P282`):** Unlike pure toy Set A ($\kappa_4 = 0$, which fails to bind $B=2$), the induced Skyrme $E_4$ + short-range $m_V = 8.39 f_\pi$ action binds $B = 2$ ($`+4.27\%`$ classical on `P282`; $`+4.28\%`$ on `P280`; $`+4.08\%`$ on `P272` ancestor) with oblate $`Q_{zz}^{\mathrm{body}} < 0 \implies`$ positive axial $J=M=1, K=0$ Braaten-Carson lab quadrupole $`Q_d = -\frac{1}{5} Q_{zz}^{\mathrm{body}} > 0`$, and yields a monotonic classical binding curve $B = 1 \to 2 \to 3 \to 4$ (`P279`).

### 3.3 Two-face induced tetrad gravity, optics, dark matter proxy & cosmology (`P262`, `P265`, `P270`, `P274`, `P275`)

Retains the Hassan-Rosen two-metric / two-tetrad polynomial 4-form interaction $V(\beta; E_+, E_-) = \sum_{n=0}^4 \beta_n \det(E_+)\ e_n(E_+^{-1} E_-)$ with matter on the visible metric $g$ only. `P274` Attempt `0002` derives the corrected visible-face mixing $\chi = b/a = (C_R^-/C_R^+)(\Lambda_-/\Lambda_+)^2 = 6.80\times 10^{-6}$ at $\Lambda_-/\Lambda_+ = 1/420$ (replacing bulk 5D EH gravity with two-face induced gravity), proves rank-4 $`(3+1)`$D ADM double-coupling lapse obstruction, and eliminates the 6D relative-Lorentz modes algebraically. `P275` Attempt `0002` adds numerical null-geodesic light deflection and Shapiro delay ($\gamma - 1 = -4.535\times 10^{-6}$, Cassini-safe), a geometric shadow-soliton DM cross-section proxy (noting linear $c=1$ bimetric $f$-matter repulsion at $`r < m_{\mathrm{FP}}^{-1}`$ requires nonlinear Vainshtein screening or a $g$-coupled neutral sector), and shared $c_{\mathrm{dS}} = 1$ zero-bare-$`\Lambda`$ Hassan-Rosen self-acceleration (Higuchi ratio $36{,}751 \gg 1$, $q_0 = -0.5275$).

### 3.4 Wall-realized 5D $\mathcal{N}=1$ BPS UV Lorentz protection (`P269`, `P273`)

`P273` Attempt `0002` realizes `P269`'s Wess-Zumino speed-splitting cancellation directly on the wall via a 4D $\mathcal{N}=1$ wall superspace on compatible adjoint finite-interval domains ($H_-/H_+$ split $2.09\times 10^{-13}$), eigenfunction-derived Yukawa overlaps, and two-face sequestering ($\Delta c = 1.23\times 10^{-17}$ on the `P272` slab).

### 3.5 Flavor, weak/strong compatibility & internal modules (`P254`, `P256`, `P260`, `P263`, `P278`, `P279`, `P281` B2)

- **Overconstrained & aligned magnetized $T^2/\mathbb{Z}_2$ flavor (`P281` B2, `P283`):** On untwisted $`T^2/\mathbb{Z}_2`$ with the minimal coprime flux triple $`(M_L, M_R, M_H) = (4, 5, -9)`$ ($`k = 4`$), 1-parameter calibration ($`T^* = 1.24297`$) to $`m_\mu/m_e = 206.768`$ gives $m_\tau/m_\mu = 19.115$ (PDG $16.817$, $`+13.7\%`$). Because $`> 30`$ untwisted 3-generation single-Higgs choices across $M \in \lbrace 4, 5, 7, 8\rbrace$ span $m_\tau/m_\mu \in [1, 60+]$ (including $(7, 7, -14) \to 16.6$ and $(5, 8, -13) \to 17.3$), the discrete sector choice carries the quantitative value until a dynamical selection principle fixes the fluxes and Higgs mode. Classifying all 16 exact Abe-Kobayashi-Ohki 3-generation bundles ($M = 4..8$, twists $\alpha,\beta \in \lbrace 0, \frac{1}{2}\rbrace$), `P283` resolves `P281`'s inverted $(k=0, k=4)$ overlap into **true near-diagonal mass-ordered alignment** (`diag = 0.9988, 0.9880, 0.9892`, no permutation) on shared $Q=(5,0,0,+)$ vs $R_1=(6,0,\frac{1}{2},-)$ and $R_2=(7,0,\frac{1}{2},-)$, while proving that single-Higgs phase factorization forces $J_{\mathrm{CP}} = 0$ even at $\mathrm{Re}\ \tau \ne 0$.
- **Compatibility workspaces (`P278`, `P279`):** Smooth continuum multi-center stereoma overlaps and 3-flavor PMNS ODE (`P278`); anomaly-forced fractional quark hypercharges ($Q_u = +2/3, Q_d = -1/3$), dual-superconductor Cornell flux-tube BVP ($\sigma = 0.950\ \mathrm{GeV/fm}$), and chiral $V-A$ muon/beta decay templates (`P279`). Internal modules (`P254`, `P256`, `P260`, `P263`) carry no `MODELS.md` row.

## 4. What is the column's own, what is supplied, and the tier of each sector

| Sector | Tier claimed | What the assembly computes | Supplied, chosen or assumed |
| --- | --- | --- | --- |
| Single-metric stereoma & chiral wall (`P259`, `P261`, `P272`, `P280`, `P282`) | 1 | Massless Neumann photon + Dirichlet emergent pion/meson tower (`m_{a1}/m_rho = 1.6802`, `m_{rho'}/m_rho = 2.38`, universal `KSRF-II >= 3/2`), anomaly descent, 5-charge minimum, positive Sakharov weight `C_R = +10` (`+14` minimal) | Vacuum 6D `AdS_6` 5D antipodal diameter probe (`r_UV/r_0 = 10`, `S = 2.580`, passive UV cutoff; smooth interior bulk NEC `= 0`), positive face EM kinetic matching input `Delta(1/e^2) = 10.8107` (slab gives `0.9%` of `1/e^2`, face term supplies `99.1%`), charge set |
| Induced `pi + E_4 + omega` soliton & clock (`P264`, `P268`, `P271`, `P277`, `P279`–`P283`) | 1 | Zero-fit `kappa_4 = 0.018927`, `g_omega = 8.6884` from 5D YM+CS; 1D/3D `B = 1..2` solitons (`M_cl = 1345 MeV`, bound `B = 2` deuteron `+4.27%`, `+Q_d`), full consistent gauged currents (`rho_{I=1}^{full}`, PCAC–Noether `g_A = 0.821`, minimally gauged `mu_p/mu_n = -1.443`), 2D/3D non-rigid sub-pion clock (`P271` on toy Set A) | Meson scale anchors `(f_pi, m_pi, m_rho)` and `N_c = 3`; truncation to `pi + E_4 + omega` (full 5D YM tower without CS shrinks instanton); toy Set A retained for frozen `v0.1.0` benchmarks |
| Gravity, optics, DM proxy & cosmology (`P262`, `P265`, `P270`, `P274`, `P275`) | 1 | Corrected face mixing `chi = 6.80e-6`, ADM rank-4 obstruction, 6D relative-Lorentz elimination, numerical null-geodesic deflection & Shapiro delay, shared `c_{dS} = 1` zero-bare-`Lambda` HR self-acceleration | Hassan-Rosen / two-tetrad action structure and cutoff ratio `Lambda_-/Lambda_+ = 1/420`; non-perturbative fermion-to-tetrad path-integral measure remains open; DM proxy is geometric (linear `f`-matter repulsion noted) |
| Wall UV Lorentz protection (`P269`, `P273`) | 1 | Adjoint finite-interval 4D `N = 1` wall superspace (`H_-/H_+` split `2.09e-13`), eigenfunction Yukawa overlaps, two-face sequestering `Delta c = 1.23e-17` | 5D `N = 1` BPS wall superpotential and soft-breaking sequestering geometry |
| Flavor & SM compatibility (`P276`–`P279`, `P281` B2, `P283`) | 1 (B2/`P283`) / 2 (compat) | Negative `T^2` discriminators; 1-parameter `(4,5,-9)` `Z_2`-even holdout (`m_tau/m_mu = 19.12`); 16-bundle aligned `Q=(5,0,0,+)` overlap (`diag = 0.999, 0.988, 0.989`) & single-Higgs `J_CP = 0` theorem; dual-superconductor flux-tube BVP; Hydrogen radial orbitals & 3-flavor PMNS ODE | Discrete flux triple `(4,5,-9)` and Higgs mode `k = 4` selection (one of `> 30` untwisted choices); fitted separations (`P278`), strong isospin shift (`P277`), and SM weak templates (`P279`) explicitly flagged as compatibility checks |
| Internal modules (`P254`, `P256`, `P260`, `P263`) | Auxiliary, 2 or 3 | Motivation for the wall | No row rests on them |

The author agrees that a gravity cell resting on $S_{\mathrm{HR}}[g,f]$ or
$S_{\mathrm{EH}}[E_\pm]$ stays marked as resting on supplied kinetic terms and is judged
under the shared bar at review.

## 5. Particle and charge

- **Baryons & nuclei (`B = 1..4`):** Topological $SU(2)$ chiral solitons stabilized by induced Skyrme $E_4$ + 5D CS $\omega_\mu$, with fermionic 720° WZW spin-$`\frac{1}{2}`$ sign $(-1)^{N_c B}$ (`P277`), positive-core/negative-shell neutron charge profile ($`\langle r_n^2\rangle < 0`$), and bound $B = 2, 3, 4$ multi-solitons (`P277`, `P279`, `P280`).
- **Electron & leptons:** Vectorlike 4D wall electron with calibrated input mass $m_e = 0.511\ \mathrm{MeV}$ anchored to the common hadronic scale (`P272`, `P276`); 3-generation lepton hierarchy modeled via magnetized $T^2/\mathbb{Z}_2$ overlaps (`P281` B2, `P283`) and smooth multi-center compatibility overlaps (`P278`).
- **Charge:** Chiral anomaly-free wall charges (including anomaly-forced fractional quark hypercharges $Q_u = +2/3, Q_d = -1/3$, `P279`) alongside topological baryon number $B \in \mathbb{Z}$ coupled via Gell-Mann-Nishijima $Q = B/2 + I_3$.

## 6. The ledger: inputs, calibration targets, predictions

| Kind | On the active `v0.2.1` candidate |
| --- | --- |
| Inputs | `P282` UV cutoff $r_{\mathrm{UV}}/r_0 = 10$ ($S = 2.580$), PDG meson anchors $(f_\pi = 92.4, m_\pi = 139.57, m_\rho = 775.26)\ \mathrm{MeV}$ and $N_c = 3$; positive face EM kinetic matching input $\Delta(1/e_4^2) = 10.8107$ (supplying $`99.1\%`$ of $1/e^2$); wall Yukawa coupling $g_Y$ (clearing the `#825` review note) and anomaly-free charge set; calibrated electron mass anchor $m_e = 0.511\ \mathrm{MeV}$; two-face cutoff ratio $\Lambda_-/\Lambda_+ = 1/420$ and HR scales $(M_g, M_f, \beta_n)$; UV soft-breaking parameters $(m_f/\Lambda, m_{\mathrm{soft}}/\Lambda)$; discrete magnetized-$`T^2/\mathbb{Z}_2`$ flux choice $(4, 5, -9)$ ($k = 4$, one of $`> 30`$ untwisted solutions) and 1 real modulus $T$ in the `P281` B2 holdout. Toy Set A $(1, 1, \sqrt{3}, 15)$ retained only for frozen `v0.1.0` / `P271` benchmarks |
| Calibration targets | $(f_\pi, m_\pi, m_\rho)$ fix the hadronic scale and $r_0, g_5$ (zero baryon parameters fitted); $m_\mu/m_e = 206.768$ calibrates $T^* = 1.24297$ in `P281` B2; compatibility workspaces (`P276`–`P279`) explicitly flag calibrated anchors ($m_e$, strong $m_d - m_u$ shift, `P278` centers) |
| Predictions | **Structural & dimensionless (`v0.1.0` + `v0.2.1`):** 5-charge minimum, descent ratio 3, $r_u \ge -1/3$, shear margin $`> 31/30`$, $F_\Psi \equiv F_\Phi$, $\delta \le 27/236$, universal minimal-YM $\mathrm{KSRF\text{-}II} \ge 3/2$ (documented miss vs measured $0.99$, § 9), exact $\kappa$-independent $m_\rho r_{I=0} = 1.2217$ and $g_A^2(\mu_S/\mu_V) = 0.06985$, toroidal wrong-radius excess $(8\pi/3)\int\psi^2 dr$, and single-Higgs $J_{\mathrm{CP}} = 0$. **Quantitative zero-fit on `P282` (`P282`–`P283`, with measured values):** $m_{a_1}/m_\rho = 1.680$ (PDG $1.59$–$`1.63`$); $m_{\rho'}/m_\rho = 2.38$ (PDG $\approx 1.89$); minimally gauged $\mu_p/\mu_n = -1.443$ (PDG $-1.460$, $`1.15\%`$; conventional rotor $-1.525$); PCAC–Noether $g_A = 0.821$ (PDG $1.275$); $\Delta - N = 392.3\ \mathrm{MeV}$ (PDG $293.7\ \mathrm{MeV}$); $r_p = 0.696\ \mathrm{fm}$ (PDG $0.841\ \mathrm{fm}$); $\langle r_n^2\rangle = -0.248\ \mathrm{fm}^2$ (PDG $-0.116\ \mathrm{fm}^2$); deuteron axial quadrupole $Q_d = +0.046\ \mathrm{fm}^2$ (PDG $0.286\ \mathrm{fm}^2$); **classical** soliton mass $M_{\mathrm{cl}} = 1345\ \mathrm{MeV}$ (`1341.5 MeV` on $80^3$ grid; nucleon $939\ \mathrm{MeV}$) and **classical** $B=2$ binding $115\ \mathrm{MeV}$ (`+4.27%`; deuteron $2.22\ \mathrm{MeV}$). **Discrete-choice flavor (`P281` B2, `P283`):** $(4,5,-9)$ $k=4$ gives $m_\tau/m_\mu = 19.12$ (PDG $16.82$, sector choice carries the value); `Q=(5,0,0,+)` vs $R=6,7$ gives near-diagonal overlap (`diag = 0.999, 0.988, 0.989`) |

## 7. The 31-row matrix map (`v0.2.1`)

Explicitly separates **Dynamical PDE / BVP / Zero-Fit** tasks (`M13.3`–`M13.8`) from **Sector-Split Analytical & Compatibility Tasks** (`M13.9`–`M13.12`) and names the exact action each existing author-side number was computed on. Existing `MODELS.md` icons are unchanged by this pin PR; only Row 4 is currently ✅ (earned on `v0.1.0`; to move any cell on `v0.2.1`, the run must be on the pinned `P282` candidate).

| Matrix rows | `v0.2.1` proposals | Action computed on & task | What is computed vs. supplied / caveats |
| --- | --- | --- | --- |
| Row 4 (Particle stability) | `P264`, `P282` | ✅ on `v0.1.0` toy Set A ([M13.2](findings/m13_2_maintainer_review.md)) and on `v0.2.1` ([M13.3](findings/m13_3_maintainer_review.md)) | Free evolution of `P282`'s $\pi + E_4 + \omega$ soliton ($\kappa_4 = 0.018927, g_\omega = 8.6884$); the caveats are in the cell |
| Row 8 (Pair annihilation) | `P264` + prior pilot (`collab/openwave-m13-3`) | Prior pilot on `v0.1.0` toy Set A ($\kappa_4 = 0$); run on `P282` as `M13.4` (2026-12-24), inconclusive on its numerics; run on the five-dimensional parent action as `M13.4.1` (2026-12-27), registered verdict inconclusive on numerics, row at ⚠️ on the evidence of its revised suite | Unconstrained 8-arm 3D $B=+1/-1$ annihilation vs $B=+1/+1$ rebound (must run on `P282` to move cell) |
| Row 21 (Lorentz covariance) | `P269`, `P273` + prior pilot (`collab/openwave-m13-4`) | Boost pilot on `v0.1.0` toy Set A; wall shift (`P273`) on `P272` slab ($d/w = 5.0209$); queued on `P282` as `M13.5` | 3D boosted Lorentz contraction + magnetic pinch controls + 5D $\mathcal{N}=1$ BPS wall sequestering ($\Delta c = 1.23\times 10^{-17}$) |
| Row 3 (de Broglie clock) | `P271` + prior pilot (`collab/openwave-m13-5`) | Prior pilot on `v0.1.0` toy Set A ($\kappa_4 = 0$); queued as `M13.6` | 2D/3D seeded non-rigid sub-pion rotating branch ($`\Omega_h = 0.93505 < m_\pi = 1`$, $4.008$ turns; rotating benchmark, not self-starting $\omega = mc^2/\hbar$) |
| Rows 29–30 (Maxwell EM waves, Klein-Gordon) | `P282`, `P276` | Row 29 on `P282` ($r_{\mathrm{UV}} = 10$); Row 30 on 3D $S^3$ pion (`P276`); run on `P282` as `M13.7` (2026-12-24), registered gates passed, both rows at ⚠️ | Bulk-NEC-exact 5D Maxwell+$`\rho`$ waves on `P282` (zero supplied $Z$; bulk slab gives $`0.9\%`$ of $1/e^2$, supplied face term $`99.1\%`$) + 3D $64^3$ $S^3$ pion KG dispersion |
| Rows 1, 13–17 (Charge quant., baryons, deuteron, nuclei) | `P282`, `P283`, `P277`, `P279` | Rows 13–16 on `P282`/`P283` (the mass-ordering part of Row 14 on `P272`, `P277`); Row 1 split barrier & Row 17 ($B=3,4$) on `P272` ($m_V=8.41, g_\omega=7.8451, \kappa_4=0.01733$); run on `P282` as `M13.8` (2026-12-27), registered verdicts a pass on Rows 13 and 14, inconclusive on numerics on Rows 16 and 1, an audit conflict on Row 17; Rows 13, 14, 16 and 17 at ⚠️, Row 1 at 🚧, Row 15 not claimed | Zero-fit `P282`/`P283` $B=1$ gauged currents ($\mu_p/\mu_n = -1.443, g_A = 0.821, \langle r_n^2\rangle = -0.248\ \mathrm{fm}^2, \Delta-N = 392.3\ \mathrm{MeV}$), 3D $B=2$ binding ($`+4.27\%`$, $Q_d = +0.046\ \mathrm{fm}^2$), plus `P282` reruns for Rows 1 & 17 |
| Rows 19, 26–28 (Gravity, optics, DM proxy, cosmology) | `P274`, `P275` | Two-face Hassan-Rosen / tetrad action (`P274`/`P275`); queued as `M13.9` | Numerical null-geodesic deflection & Shapiro delay, geometric DM proxy, shared $c_{\mathrm{dS}} = 1$ zero-bare-$`\Lambda`$ HR self-acceleration (supplied gravity actions noted) |
| Rows 2, 5, 6, 20, 23, 31 (Electron, EM, Hydrogen) | `P272`, `P276` | Row 2 on `P272` slab ($d/w = 5.0209$, calibrated $m_e = 0.511\ \mathrm{MeV}$); Rows 5 and 6 on the wall electron of `P276` (`P259` + `P261` + `P272`); Rows 20, 23, 31 on `P259` $\mathrm{sech}^4$ dielectric (Row 20 photon coupling $`99.1\%`$ supplied face term on `P282`); queued as `M13.10` | Calibrated wall electron, Gordon $g=2$ + Schwinger/Larmor, Belinfante $J=\hbar/2$, KK $1/r$ Coulomb & running, radial Hydrogen orbitals (compatibility scope labeled) |
| Rows 9–11 (Flavor, neutrinos, PMNS) | `P278`, `P281` B2, `P283` | Magnetized $T^2/\mathbb{Z}_2$ (`P281`/`P283`) + smooth continuum wall overlaps (`P278`, on the `P272` mainline); queued as `M13.11` | Discrete-choice $T^2/\mathbb{Z}_2$ $(4,5,-9)$ holdout & aligned $Q=(5,0,0,+)$ overlap + smooth-overlap neutrino/PMNS ODE (compatibility scope labeled) |
| Rows 7, 12, 18, 22, 24–25 (Spin-$`\frac{1}{2}`$, quarks, mesons, confinement, weak) | `P277`, `P279` | WZW/$`SU(3)`$ (`P277`), anomaly inflow + dual-superconductor flux-tube BVP + $V-A$ weak templates (`P279`), both on the `P272` mainline; queued as `M13.12` | 720° WZW sign $(-1)^{N_c B}$, $`SU(3)`$ GMO, anomaly-forced $Q_u=+2/3, Q_d=-1/3$, flux-tube BVP ($\sigma = 0.950\ \mathrm{GeV/fm}$), and chiral $V-A$ weak templates (compatibility scope labeled) |

## 8. Consumption rules: how this column is scored

These rules are drawn from the admission reply
([discussioncomment-20598757](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20598757)),
the review standards, and [the bar](../../../../MODELS.md#summary-status): "A cell reports what the
model's own process returns." They are unchanged from `v0.1.0`, and compatibility
checks are labeled as such.

| Rule | Statement |
| --- | --- |
| A declared or supplied piece is inherited | A property fixed by what the model declares before any run is recorded in the cell's text and earns no icon of its own. The precedents are M9's installed Standard Model rows and M8's imported Einstein equations, in [`MODELS.md`](../../../../MODELS.md) |
| Established results are named | Several sectors build on established physics. A row is read on what the assembly produces |
| What moves a row | Its observable computed on the column's own process in-platform, with the supplied pieces named |
| Who decides a cell | The maintainers, at review, one cell at a time, from the artifact ([`dev_docs/PR_REVIEW_STANDARDS.md`](../../../../dev_docs/PR_REVIEW_STANDARDS.md) § 7) |
| Strength clauses | The Coulomb, Newton and cosmology rows credit a strength only when it follows from the model's own mechanism, never fitted or supplied (the rows' own simplest tests) |
| A toy benchmark is labeled | A number at the toy ratios says so, in the cell and in the finding |
| A Lean theorem certifies its statement | It covers the reduced identity it states, not the physical identification (the author's FAQ says the same) |
| The author's map is not the platform's score | Statuses in the author's repository or paper are the author's. The platform's claims are the cells in `MODELS.md` and the scripts behind them |

## 9. Falsifiers & documented minimal-truncation misses

Unchanged from `v0.1.0` ([its page](m13_theory_canonical_v0_1_0.md) § 9: solar-system $`\chi > 3\times 10^{-5}`$ or $F_\Psi \ne F_\Phi$, preferred-frame $`\Delta c > 10^{-16}`$ at $m_{\mathrm{soft}}/\Lambda \le 10^{-6}$, detuned bimetric ghost $`\delta > 27/236`$, and sub-pion clock gap $\ge m_\pi$), plus two `v0.2.1` structural diagnostics that **already expose quantitative limits of the minimal 2-derivative truncation against measured data**:

- **Minimal-YM KSRF-II miss (`P280`, `P282`):** Every minimal 2-derivative single-metric Yang-Mills stereoma obeys the exact lower bound $\mathrm{KSRF\text{-}II} = m_\rho^2 / (2 g_{\rho\pi\pi}^2 f_\pi^2) \ge 3/2$ (`1.5013` on `P282`), which caps the tree-level $\rho \to \pi\pi$ width at $\Gamma_\rho \le 98\ \mathrm{MeV}$. **Measured value:** $\Gamma_\rho \approx 149\ \mathrm{MeV}$ gives $\mathrm{KSRF\text{-}II}_{\mathrm{exp}} \approx \mathbf{0.99}$. **Author's conclusion:** This is an **honest documented miss of the minimal 2-derivative 5D YM truncation**, showing that matching the physical $\rho \to \pi\pi$ width requires higher-derivative bulk operators (e.g. $F^4$/DBI) or subleading-$`N_c`$/loop corrections beyond minimal 5D YM.
- **Pion-only $\kappa$-invariant deficit (`P281` B1, `P283`):** Pure $E_2 + E_4$ predicts $g_A^2(\mu_S/\mu_V) = 0.06985$ vs measured $0.3041$. Including 5D CS $\omega_\mu$ in `P283` raises $g_A^2(\mu_S/\mu_V)$ by $2.0\times$ (to $0.140$) under the conventional rotor ratio $\mu_p/\mu_n = -1.5255$ and by $1.75\times$ (to $0.122$) under the minimally gauged ratio $\mu_p/\mu_n = -1.4431$, while $g_A$ itself rises from pion-only $0.609$ to $0.821$ vs measured $1.275$ (still leaving a documented $`36\%`$ axial deficit in the classical truncation).

## 10. Open tensions and documented negatives

- **Resolved since `v0.1.0`:** Opposite supplied dielectrics (replaced by `P280`/`P282`), missing vectorlike electron (`P272`/`P276`), rigid-rotor-only clock (`P271`), off-wall UV regulator (`P273` Attempt `0002`), and $C_R = +1$ margin (raised to $+10/+14$ in `P272`).
- **Remaining open tensions & frontiers (`v0.2.1`):** (1) Promoting `P282`'s passive UV cutoff $r = r_{\mathrm{UV}}$ to a dynamical 6D gravitating cap requires anisotropic junction stress ($K^\theta_\theta \ne K^\mu_\mu$); (2) full 5D YM instanton tower restoration without CS shrinks a charge-1 soliton toward $8\pi^2/g_5^2$; (3) non-perturbative fermion-to-tetrad measure inducing $S_{\mathrm{EH}}[E_\pm]$ (`P270`/`P274`); (4) linear $c=1$ bimetric $f$-matter repulsion at $`r < m_{\mathrm{FP}}^{-1}`$ (`P275`); (5) generating nonzero Jarlskog $J_{\mathrm{CP}} \ne 0$ beyond single-Higgs phase factorization (`P283`) and dynamical Higgs-mode selection; (6) 1-loop 3D soliton Casimir determinant and quantum dressed clock lifetime (`P268`/`P271`).
- **Documented negatives preserved from `v0.1.0`:** `P254`, `P255`, `P257`, `P264` (NJL $`O(\partial^4)`$), `P265` (24D flat embedding), `P269` (unprotected cutoffs & weak 5-Weyl running), plus `v0.2.1` controls: pure toy Set A fails to bind $B=2$ (`-3.41%`, `P277`), single-$`g_5`$ zero-boundary-kinetic EM + bulk 5D EH has no joint window on `P280` Route A1 (`b \ge 383.8` vs `b \le 43.6`, `P280`), and magnetized-$`T^2`$ $(3,-3,0)$ / $(3,3,-6)$ discriminators (`P281`).

## 11. Open, and author-gated

All three `v0.1.0` § 11 clarifications were settled on 2026-12-23 ([discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694)). Active `v0.2.1` execution order:

- **Row 4 (`v0.2.1` re-validation, closed 2026-12-23):** Row 4 is at ✅ on `v0.1.0` from `M13.2` and on `v0.2.1` from `M13.3`, the standalone free evolution of `P282`'s $\pi + E_4 + \omega$ soliton, run ahead of the remaining soliton rows (`M13.4` to `M13.8`) and sector-split compatibility tasks (`M13.9` to `M13.12`) on [`m13_roadmap.md`](m13_roadmap.md).
- **Pin stability:** `v0.2.1` (`5f409928`) is held fixed while `M13.3`–`M13.12` execute against it.
