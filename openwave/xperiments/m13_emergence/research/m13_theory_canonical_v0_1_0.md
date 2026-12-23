# M13 Emergence: theory canonical, `v0.1.0` (kept as ancestry)

> **Kept as it stood on 2026-12-23, when the pin moved to `v0.2.1`.** Everything
> below this note is the canonical page of `v0.1.0`, word for word. The current
> specification is [`m13_theory_canonical.md`](m13_theory_canonical.md), and it governs
> where the two differ. This page is what [M13.1](tasks/m13_1_task_details.md),
> [M13.2](tasks/m13_2_task_details.md) and the `MODELS.md` cells written on `v0.1.0`
> rest on.

---

> Canonical when later documents in this column disagree. Drafted by the
> maintainers at scaffold time (2026-12-22) from the application thread
> ([discussion #815](https://github.com/openwave-labs/openwave/discussions/815)),
> the paper of record and the author's repository at the pin, all read as text;
> updated by the author on 2026-12-23 to settle the three § 11 clarifications.
> The author owns it: corrections by pull request. It records what the column is
> scored against and what is not claimed. Nothing on this page is an in-platform
> result.

## 1. Specification of record, and the pin

| Item | Value |
| --- | --- |
| The paper of record | D. Woods and `@CharlesScottBradley`, "Chiral Gauge Matter, Soliton Clocks, and Bimetric Gravity in a Shared Effective Field Theory Window" (December 18, 2026), [Zenodo 25399376](https://zenodo.org/records/25399376); source at [`paper/main.tex`](https://github.com/vantasnerdan/emergence/blob/e627fb68cca78b54fb0bf9f22cd6f3396c600804/paper/main.tex) |
| The author's repository | [vantasnerdan/emergence](https://github.com/vantasnerdan/emergence) at tag `v0.1.0`, commit `e627fb68cca78b54fb0bf9f22cd6f3396c600804`, proposals `P254` to `P270`, MIT license |
| The application | The opening post of discussion #815 as last edited on 2026-12-21 at 08:12 UTC |
| The sector split, the tiers, the FAQ | The author's answers of 2026-12-22 to the admission questions ([discussioncomment-20619585](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20619585)), as last edited that day at 09:03 UTC |
| Canonical clarifications (§ 11) | The author's follow-up of 2026-12-23 ([discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694)) settling the Klein-Gordon row, the placement of `P255`/`P257`/`P262`, and the `P259` vs. `P258` wall fermion specification |
| Hashes of the three posts | SHA-256 of each post's `body` field exactly as the GitHub GraphQL API returned it (UTF-8, nothing canonicalized): `7774f9f69f79bdcd6e222e37669c0008e4d186d57fbc0ee671b6b04bf0cc995f` (the opening post, 19,537 bytes), `49b6abc87e9da572dce50053d8579234dbaa6380bd9a817a825c2355c212c529` (20619585, 8,222 bytes), and `57fd85e8bf1e5d959aeb3d8d8322bb01ea3b39a7b7917d2d419985b93037000f` (20652694, 2,900 bytes). A copy of the thread is in [`archive/d815/`](archive/d815/_INDEX.md); its file of the opening post adds one final line feed, so that file's header hash is `035d7570b8148635e1cc13e200bb182bbf32c6abb2f3436e4067c1b3cad194b1` |
| Refereed status | The paper is published in the author's own journal and on Zenodo. The application names no refereed venue |

**One candidate at a time.** The column scores `v0.1.0`. A changed action or an
added sector is a new candidate, with its ancestry kept visible (admission term 6).
Moving the pin is a pull request that says what changed.

## 2. Arena

Continuum fields. The paper states no unit convention: its formulas are written with
$\hbar = 1$ and, in the soliton and gravity sectors, with the limiting speed set to one.
The wall's speed $v_F$ stays a parameter, one of the listed inputs (§ 6). The wall sector lives in $(4+1)$ dimensions with the transverse coordinate $y$;
the soliton and gravity sectors are written in $(3+1)$ dimensions. The author
organizes the sectors as five stages plus ultraviolet frontiers, joined in one
infrared window (the paper, section 5). No parameter of one sector is
derived from another in the ledger; the author states it for the soliton's four
(the author's table, § 4).

## 3. Dynamics

Tier 1 in the terms of [`ONBOARDING_MODELS.md`](../../../../ONBOARDING_MODELS.md#fit-scorecard)
for the wall, the soliton and gravity: an action per sector. § 4 has the tier of each
as the author claims it.

### 3.1 The wall (`P258`, `P259`, `P261`)

The paper gives this sector's pieces in its text rather than as one displayed
action. A scalar kink and the wall-shaped dielectric profile of a five-dimensional
Maxwell term (the profile in the paper, the formula in `P259`, attempt `0001`):

```math
\phi(y) = v \tanh(y/w), \qquad Z(\phi) = \left( 1 - \phi^2 / v^2 \right)^2 = \mathrm{sech}^4(y/w), \qquad \mathcal{L}_{\mathrm{gauge}} = - \frac{Z(\phi)}{4 e_5^2} F_{MN} F^{MN} .
```

Bulk fermions coupled to the kink leave one chiral zero mode per species. **Wall fermion specification (settled 2026-12-23):** `P259` (Yukawa coupling to the dynamical $\phi^4$ kink $\phi(y) = v\tanh(y/w)$, paired with dielectric gauge localization $Z(\phi) = \mathrm{sech}^4(y/w)$ and Stora-Zumino anomaly inflow) is the canonical Stage-2 wall specification used downstream in `P261` and `P267`; `P258` (kink condensate plus bulk Wilson band-curvature term $M_k = m + b_W \lvert \mathbf{k} \rvert^2$) is the Stage 1 $\to$ 2 UV diagnostic testing how nonzero $b_W$ splits $c_B$ from $c_F = v_F$ (reducing to the continuum Dirac wall limit at $b_W = 0$). The paper samples that split numerically in a homogeneous bulk background of constant mass $m$, not on the kink, and calls it a numerical sample rather than a universal theorem. The gauge
field has a massless four-dimensional mode, with the first massive mode at
$m_1^2 = 3/w^2$. An anomaly-free set of chiral charges satisfies

```math
\sum_i q_i = 0, \qquad \sum_i q_i^3 = 0 ,
```

and has at least five members when the charges are nonzero and no two are opposite. The column uses
$\lbrace 1, 5, -7, -8, 9 \rbrace$, a choice among such sets.

### 3.2 The soliton (`P264`, `P266`, `P268`)

An $SU(2)$ chiral field $U$ coupled to a massive vector $\omega_\mu$ through the
baryon current (the Adkins-Nappi model). The static energy (the paper, `eq:an-energy`):

```math
E_{\mathrm{stat}}[U,\omega_0] = \int d^3x \left[ \frac{f_\pi^2}{4} \mathrm{Tr}\left(\partial_i U^\dagger \partial_i U\right) + \frac{f_\pi^2 m_\pi^2}{2} \mathrm{Tr}(1 - U) - \frac{1}{2} (\nabla\omega_0)^2 - \frac{1}{2} m_V^2 \omega_0^2 + g_\omega\, \omega_0 B^0 \right]
```

with $\omega_0$ fixed by $(-\nabla^2 + m_V^2) \omega_0 = g_\omega B^0$. The radial
equations, the moment of inertia and its toroidal part are written out in the
[M13.1 document](tasks/m13_1_task_details.md#the-system-the-authors-specification-restated),
and the author confirmed them there line by line on 2026-12-22.

The benchmark is a toy parameter set, $(f_\pi, m_\pi, m_V, g_\omega) = (1, 1, \sqrt{3}, 15)$,
not the measured ratios. The rotor levels come from rigid collective quantization,
$E_J = M + J(J+1)/(2\Lambda)$.

### 3.3 Gravity, on supplied actions (`P262`, `P265`, `P267`, `P270`)

`P262` provides the Stage 2 $\to$ Gravity bridge: the positive-matrix spin-2 spectral-cone obstruction ($r_u \ge -1/3$) and the two-reservoir slab zero-atom check motivating the two-metric split. The Hassan-Rosen action with matter coupled to $g$ only (the paper, `eq:hr-action`):

```math
S_{\mathrm{HR}}[g,f] = \frac{M_g^2}{2}\int d^4x \sqrt{-g}\, R(g) + \frac{M_f^2}{2}\int d^4x \sqrt{-f}\, R(f) - m_0^4 \int d^4x \sqrt{-g} \sum_{n=0}^{4} \beta_n\, e_n\left(\sqrt{g^{-1}f}\right) + S_{\mathrm{matter}}[g,\Phi]
```

and the two-tetrad form, whose potential is a polynomial in the tetrads (the paper,
`eq:tetrad-wedge` and item 1 of the theorem after it):

```math
V(\beta; E_+, E_-) = \sum_{n=0}^{4} \beta_n W_n(E_+, E_-), \qquad W_n(E_+, E_-) = \det(E_+)\, e_n\left(E_+^{-1} E_-\right) \ \ \text{for} \ \det E_+ \neq 0 ,
```

beside the kinetic terms $S_{\mathrm{EH}}[E_+] + S_{\mathrm{EH}}[E_-]$. The Hassan-Rosen
action and the two Einstein-Hilbert terms are supplied, and the four-form potential is an
established one (§ 4).

### 3.4 Ultraviolet Lorentz protection (`P269`)

A diagnostic module, not yet realized on the wall (the author's statement). A
spatial cutoff in a preferred frame shifts the limiting speed of a Yukawa loop. In an
$\mathcal{N} = 1$ Wess-Zumino loop, with one cutoff applied to both legs, the three
kernels add up to

```math
K_{\mathrm{tot}}(p, q; m) = \frac{q^2/2}{D_+ D_-}, \qquad D_\pm = (p \pm q/2)^2 + m^2 ,
```

so the shift cancels at $q = 0$. The weak running of the five charges alone does not
remove it, which the author reports as a negative.

### 3.5 Internal modules (`P254`, `P256`, `P260`, `P263`)

Stochastic and spectral models that motivate the wall. The author calls them
strictly internal, with no map to four-dimensional spacetime, and states that no
`MODELS.md` row rests on them.

## 4. What is the column's own, what is supplied, and the tier of each sector

The author's answer to the admission reply's first question, shortened. The full
wording is in the [archived post](archive/d815/_INDEX.md). The author's follow-up of
2026-12-23 placed `P262` in the gravity row.

| Sector | Tier the author claims | What the assembly computes | Supplied, chosen or assumed |
| --- | --- | --- | --- |
| Wall, chiral fermions, $U(1)$ (`P258`, `P259`, `P261`) | 1 | The kink with its trapped modes and the gauge gap; the anomaly descent; the five-charge minimum; the positive one-loop Sakharov weight | The wall potential and the dielectric profile; the choice of charge set; a regulator that keeps the wall's Lorentz symmetry. Builds on Callan-Harvey and Kaplan |
| Soliton and rotor (`P264`, `P266`, `P268`) | 1 | The $B = 1$ boundary-value problem; the massless-pion shear margin; the toroidal inertia; the static Hessian for $K = 0$ to 3; the conserved spherical stress; the leading rotor rates | The four parameters, not yet derived from the wall. Builds on Adkins-Nappi and Finkelstein-Rubinstein |
| Gravity (`P262`, `P265`, `P267`, `P270`) | 1 | The equality of the two Yukawa form factors; the spin-2 spectral bound and two-reservoir slab zero-atom check (`P262`); the flat tetrad saddle with its detuned pole and bound; the infrared scale window | $S_{\mathrm{HR}}[g,f]$ in full; $S_{\mathrm{EH}}[E_\pm]$ beside the established four-form potential; the slow polarization oscillator of `P267`. Open: the measure from fermions to tetrads |
| Ultraviolet protection (`P269`) | 1 for the Wess-Zumino loop action; 2 for the running equations and the fixed-point template | The pointwise cancellation; the soft-breaking decoupling; the weak-running negative | The supersymmetric regulator, the soft mass, the fixed-point template |
| Internal modules (`P254`, `P256`, `P260`, `P263`) | Auxiliary, 2 or 3 | Motivation for the wall | No row rests on them |

The author agrees that a gravity cell resting on $S_{\mathrm{HR}}[g,f]$ or
$S_{\mathrm{EH}}[E_\pm]$ stays marked as resting on supplied kinetic terms and is judged
under the shared bar at review.

## 5. Particle and charge

**Particle.** The $B = 1$ hedgehog of § 3.2, and five massless chiral fermions on the
wall. There is no electron: the unbroken chiral $U(1)$ leaves all five massless, and
there is no vectorlike electromagnetism yet. The application lists baryons, nuclei and
mesons as not addressed, so the soliton is not claimed as a nucleon.

**Charge.** Two separate notions. The wall's chiral $U(1)$ charges are constrained by
anomaly cancellation and then chosen. The soliton's baryon number is an integer by
topology. How the soliton couples to the wall's $U(1)$ is an open tension: `P267`
treats it as neutral, and `P268` gives it a magnetic-dipole transition and a pair
channel into the five fermions.

## 6. The ledger: inputs, calibration targets, predictions

From the application.

| Kind | On the pinned candidate |
| --- | --- |
| Inputs | The wall $(v, w, v_F)$; the charge set; the coupling $e_{\mathrm{UV}} = 0.1$; the soliton benchmark $(1, 1, \sqrt{3}, 15)$; the Hassan-Rosen scales $(M_g, M_f, \beta_n)$ with matter on one metric and a proportional background; the numbers of the infrared window ($\epsilon$, $\Lambda_{\mathrm{IR}}$, $m_{\mathrm{FP}}$, $M_{\mathrm{Pl}}$) and of its slow oscillator; the ultraviolet benchmark ($g_Y$, $m_f/\Lambda$, $m_{\mathrm{soft}}/\Lambda$) |
| Calibration targets | None fitted. The Cassini bound constrains the mixing $\chi$; GW170817 is an illustrative target |
| Predictions | Structural and dimensionless only, eight items, among them the five-charge minimum, the descent ratio 3, the spin-2 bound $r_u \ge -1/3$, the shear margin above $31/30$, equal form factors for conserved spherical stress, and the detuning bound $\delta \le 27/236$. No particle mass and no coupling in physical units |

## 7. The row map, as filed

The application initially named nine rows as "Primary existing runnable coverage"
and left the rest not addressed; on 2026-12-23 the author dropped the Klein-Gordon
row from `v0.1.0` primary coverage, leaving eight named rows. Every row opens
at 🚧. The middle and last columns are the maintainers' reading of which sector each
row would rest on and of what is declared or supplied there, except where a cell says
otherwise.

| `MODELS.md` row | The sector it would rest on | What is supplied there |
| --- | --- | --- |
| Charge quantization | The wall's charge set and the soliton's winding (the application) | The choice of the set |
| de Broglie clock (Zitterbewegung) | The soliton rotor at fixed $J$, at toy ratios (the application) | The four parameters |
| Particle stability (Derrick escape) | The soliton: static checks and the massless-pion shear margin | The four parameters |
| Lorentz covariance (+ Coulomb = EM) | The shared speed on the wall, and the ultraviolet module | The regulator |
| Running coupling | The one-loop $U(1)$ running of the five charges | The coupling's starting value |
| Gravity: Newton limit (GEM) | The Hassan-Rosen sector | The whole gravity action |
| Gravity: local metric phenomena | The same, with the Cassini bound as a constraint | The whole gravity action |
| EM waves (Maxwell) | The massless gauge mode on the wall | The five-dimensional Maxwell term (declared) and its profile (supplied, by the author's table) |
| Quantum wave equation (Klein-Gordon) | Dropped from `v0.1.0` primary coverage (not claimed as emergent, 2026-12-23): `P254`'s acoustic Klein-Gordon operator sits in an auxiliary fluid example carrying no row, and the massive pion dispersion in `P264`/`P268` is declared in the chiral action rather than emergent | Not addressed in `v0.1.0` |

## 8. Consumption rules: how this column is scored

These rules are drawn from the admission reply
([discussioncomment-20598757](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20598757)),
the review standards, and [the bar](../../../../MODELS.md#summary-status): "A cell reports what the
model's own process returns."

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

## 9. Falsifiers

The author's, from the application, shortened.

| Signature | What would refute it (the author's statement) |
| --- | --- |
| Solar-system tests of gravity | A realization with $m_{\mathrm{FP}}^{-1}$ at or above about 1 AU and mixing $\chi > 3 \times 10^{-5}$, or unequal exterior form factors for static conserved spherical matter |
| Preferred-frame Lorentz violation | A shift above $10^{-16}$ at $m_{\mathrm{soft}}/\Lambda \le 10^{-6}$ refutes the Wess-Zumino window. The author counts weakly coupled preferred-frame realizations without supersymmetry as already refuted |
| The ghost of a detuned bimetric trace | Any $\delta < 0$ or $\delta > 3/4$ (a tachyon), or $\delta > 27/236$ (a ghost below ten times the infrared cutoff) |
| The soliton clock below the pion threshold | Non-rigid, finite-rotation and one-loop shifts that push the $J = 3/2 \to 1/2$ gap to $m_\pi$ or above at the benchmark |

## 10. Open tensions and documented negatives

| Kind | Item (the author's lists) |
| --- | --- |
| Open tension | No electron, no vectorlike electromagnetism, no SI unit anchor |
| Open tension | The soliton's charge under the wall's $U(1)$: `P267` against `P268` |
| Open tension | Toy ratios $(1, \sqrt{3})$ for $(m_\pi, m_V)/f_\pi$ against about $(1.5, 8.5)$ in nature; the rigid $J = 3/2$ level turns at $1.195 f_\pi$, above $m_\pi$ and above the computed branch |
| Open tension | The sign of the Sakharov weight at Stage 5 rests on one unit, $C_R = +1$ |
| Open frontier | Quantum and finite-rotation corrections to the clock (`P268`); wall dynamics behind the ultraviolet protection (`P269`); the fermion-to-tetrad measure and an induced $S_{\mathrm{EH}}[E_\pm]$ (`P270`) |
| Documented negative | `P254` (a thermal clock with no light cone), `P255` (Stage-2 screening: RS2 inherits bulk Einstein gravity and unweighted trees fail localization), `P257` (Stage-2 screening: planar Nambu-Goto bending has zero linear $h_{\mu\nu} T^{\mu\nu}$ vertex and CEV/PV exposes a detuned ghost), `P264` (the truncated one-loop NJL $O(\partial^4)$ action is unbounded below), `P265` (the 24-dimensional flat embedding), `P269` (unprotected cutoffs, and weak five-Weyl running) |

## 11. Open, and author-gated

| Item | State |
| --- | --- |
| The Klein-Gordon row | Settled 2026-12-23 ([discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694)): dropped from `v0.1.0` primary coverage (not claimed as emergent; `P254` is auxiliary and the pion mass term in `P264`/`P268` is declared in the chiral action) |
| `P255`, `P257` and `P262` | Settled 2026-12-23 ([discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694)): `P255` and `P257` sit in documented Stage-2 screening negatives (§ 10); `P262` sits under Gravity as the Stage 2 $\to$ Gravity bridge (§§ 3.3, 4) |
| The wall's fermion specification | Settled 2026-12-23 ([discussioncomment-20652694](https://github.com/openwave-labs/openwave/discussions/815#discussioncomment-20652694)): `P259` (Yukawa coupling to the dynamical $\phi^4$ kink) is the canonical Stage-2 wall specification; `P258` (kink condensate + bulk Wilson term) is the Stage 1 $\to$ 2 UV speed-splitting diagnostic (§ 3.1) |
| Outside the candidate | The opening post's comparison with another column's action, on a separate branch of the author's repository, and its Help Wanted items 2 and 3. They are between the two authors (the admission reply, section 4), and nothing of them is scored |
| The soliton's parameters | Not derived from the wall (the author's statement) |
| The first row | The author's choice, as a task the author creates on [`m13_roadmap.md`](m13_roadmap.md) |
