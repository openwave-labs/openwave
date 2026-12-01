# M5.59: the runs asked with capstone 4.7: a Coulomb-phase test on CP³, the linear cost of a unit Chern line

> Opened 2026-11-26 from the author's post on discussion #186 that releases capstone 4.7 ([discussioncomment-19930565](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19930565), 2026-11-26 18:48 UTC); staged 2026-11-29 as a plan of run 1 after the author's confirmation ([discussioncomment-19992806](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19992806), 2026-11-29 05:40 UTC, answering [discussioncomment-19983049](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19983049)). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Folded into [M5.62](m5_62_task_details.md) on 2026-11-28; staged 2026-11-29.** Run 1 is part C of M5.62, confirmed by the author on 2026-11-29 (label C1: "It stands as written. Running it last, with a cap fixed at its plan, is fine."). Run 2 was read on paper as part B of that task and struck by the author on 2026-11-29 (label B1: the identities settle it; no run). This document is the plan of part C, and its findings are written here.

## The ask (2026-11-26; the record of the stub, shortened)

| # | The run asked | What the post states | On record on OpenWave at the filing |
| --- | --- | --- | --- |
| 1 | An independent Coulomb-phase test of a pure Berry-plaquette CP³ lattice action with a fugacity on the charge of each cube, plus a short-range SU(4)-invariant disordering weight on neighbor overlaps | The author's second round, on a $12 \times 6^3$ lattice with the fugacity from 1.4 to 3.8, found the charges suppressed and mixing between hot and cold starts, the line nearly ordered (order 0.24 to 0.28 against 0.067 for independent lines; static transverse flux ratio 2.3 against 1 for a photon), and "No Coulomb window yet". The score asked: order times $\sqrt{N}$ across two sizes, a flat transverse flux, and agreement of the charge density between starts | No CP³ field and no lattice action sampled at a fugacity. The plaquettes of the M5 record are readers of the line of a relaxed field ([M5.45](m5_45_task_details.md)), not terms of an action |
| 2 | A replication of a linear cost for a unit Chern line under a quadratic stiffness $K_2 = f_\pi^2$ | The cost is $\pi K_2$ = 136 MeV per fm of radius, from the bound $\int \lvert D_\Omega z \rvert^2 \ge 2 \pi \lvert q \rvert$ on each sphere | Struck on 2026-11-29 (above); the arithmetic $\pi f_\pi^2 / \hbar c$ = 135.9 MeV per fm with $f_\pi$ = 92.4 MeV and $\hbar c$ = 197.327 MeV fm was checked by hand at the filing |

The action of run 1 as the post writes it, the third term given there as an example ("e.g.") with $c_0$ between 0.25 and 0.5:

```math
\beta_f \sum_{\square} \left( 1 - \cos f_{\square} \right) + \mu_m \sum_{\mathrm{cubes}} \lvert q \rvert + w \sum_{\langle x y \rangle} \left( \lvert z_x^{\dagger} z_y \rvert^2 - c_0 \right)^2
```

**What the capstone documents add (versions 4.7 of 2026-11-26 and 4.9 of 2026-11-28, listed in [`_CITATIONS.md`](../../theory/_CITATIONS.md); read for this plan: items 24, 25, 29, 30 and 33 of 4.7 in full, and the passages of 4.9 on gate 3, its round 2, the phases and the compact U(1) controls; evidence, not resolution).** Item 29 reports a first screen of forty runs on $8 \times 6^3$ with the native coframe action: two phases only, a disordered plasma of Chern monopoles (a density of 0.35 to 0.37 per cube) and an ordered phase free of them, whose "transverse B grows as p̂2 (Goldstone, not photon)". Item 33 reports round 2 (the native action with a cost on the monopoles, quartic κ = 0.02, 0.04, 0.08): "all 39 rows fail the kit’s equilibration, candidate and start gates"; the charge density falls from $7 \times 10^{-4}$ at $\mu_m$ = 1.4 to zero by $\mu_m \approx 3.5$; the order stays 0.244, 0.254, 0.282 for the three κ, "independent of µm , against 0.067 for independent lines (the sampler averages the order over 63 spatial slices", the text extraction of $6^3$); hot and cold charge densities agree "within 2.65σ on every rung", while the order differs by 9 to 33σ. That round ran on an anisotropic lattice ("12 × 63 with at = 0.5"). The action asked in the post is what the document names as "the minimal native change": "a pure Berry-plaquette action with a monopole cost and a short-range disordering weight", with independent compact links as the fallback. The author's side never ran it in the documents read. Version 4.9 adds two statements this plan acts on: the asked action "fails one-step reflection positivity" at $w > 0$, so that "Its w > 0 arms can be scored for static behaviour only", and a three-slice witness persists at $w = 0$: "So an action built only from composite Berry links is not reflection-positive in time, and a unitary photon reading needs independent temporal gauge links". It also reports the null control of its own kit (independent lines: order amplitudes 0.0666 and 0.0670 from hot and cold starts, "scaled squared orders 0.991 and 1.002, the independent-line values (0.0669, 1)") and compact U(1) with the Wilson action on $8^4$: "the transition lies between β = 1.00 and 1.02 (plaquette 0.592 to 0.668, monopoles 9.7 to 3.6 %)", and "at the electric coupling β = 10.905 the plaquette is 0.9768 and no monopole appears".

**The author's order and answers.** On 2026-11-27 ([discussioncomment-19938140](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19938140)) the author called run 1 "the most decisive open question of the single-field picture". On 2026-11-28 ([discussioncomment-19968726](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19968726)) they kept it as the run that asks "can a Berry connection of the field itself reach a Coulomb phase?", and valued the dual link in Villain form, compact U(1) with monopoles whose four-dimensional Coulomb phase "is known" (the answer cites a paper of 1980), "only as a known-answer control for your code". On 2026-11-29 they confirmed the test as written, last in the order A, D, E, C of M5.62, with a cap fixed at this plan.

## TASK PLANNING (2026-11-29; staged: the words are frozen before any run)

**Scope.** Part C samples one lattice action, the action of the post, on $\mathrm{CP}^3$ in four Euclidean dimensions, at a grid of couplings and at two sizes, and reads three things the post names: the order of the line against the size, the static transverse flux, and the charge density from two kinds of start. It gives one word per coupling point and one word for the run, from rules frozen here. It is the first sampler of a lattice action on OpenWave: every kernel is new code, so the plan carries controls for the code (exact action changes, integer charges, detailed balance on toys) and for each reader (synthetic fields with known answers), and a known-answer control of the same readers and the same start and thermalization rules on compact U(1) with the Wilson action, whose plaquette term is the first term of the asked action with independent links in place of composite ones. It reports words; no cell of [`MODELS.md`](../../../../../MODELS.md) changes by this plan.

**At plan time**, with code written for this plan and kept out of the repository, the following were run, and nothing else: the action and its local change on random fields of lattices $3^4$, $4 \times 3^3$ and $5 \times 4 \times 3^2$ at couplings off the grid; Metropolis chains on toys of two, four and eight sites at couplings off the grid; the readers on synthetic fields (independent lines, uniform lines, blocks, Gaussian photons, white connections, uniform compact links) at the run's shapes; and compact U(1) chains on $4^4$ and $8 \times 5^3$, smaller than any lattice of the run. The CP³ action was not sampled on any four-dimensional lattice. Numbers so obtained are marked "plan time".

**What the plan-time reads changed.** Seven facts, each with the rule it gives.

| # | Fact | Checked By | Rule |
| --- | --- | --- | --- |
| 1 | **The order reader of § 3 reproduces the author's independent-line values.** On independent Haar lines its mean is 0.0668 on $6^3$ slices (the author: 0.0669; the post: 0.067) and $\chi = L^3 \langle \Omega^2 \rangle$ is 0.997, 1.004, 1.003 at L = 6, 8, 10 (the author: 1). The mean order is $1/\sqrt{N}$ times 0.983, a bias of the square root (15 components); $\chi$ has none | C6 | $\chi$ carries the score "order times $\sqrt{N}$" (§ 6); the mean order times $\sqrt{N}$ is printed beside |
| 2 | **The flux ratio of § 3 reproduces the author's ordered value.** With $k_2 = 2 k_1$ along an axis, the form $\hat k^2$ gives $4 \cos^2(\pi / L)$: 3.00 at L = 6 (the author: "p̂2 = 3 for an ordered phase"), 3.41 at L = 8 (the author's item 25 gives 3.41, 3.73, 3.85 at L = 8, 12, 16), 3.62 at L = 10 | C7 | the momenta $(1,0,0)$ and $(2,0,0)$ in units of $2\pi/L$; $(1,1,0)$ printed beside, as capstone 4.9 proposes |
| 3 | **A plasma reads a flat transverse flux.** Independent Haar lines (a composite plasma) give $\rho_m$ = 0.387 per cube, $T_2/T_1$ = 1.00 and a longitudinal share $\Lambda_1$ = 0.48; uniform compact links give 0.467, 0.98 and 0.51 | C7 | the flux sub-word is read only with the charge sub-word: no COULOMB CANDIDATE without DILUTE (§ 6) |
| 4 | **Hot starts trap flux in a Coulomb phase.** U(1) at β = 1.5 on $8 \times 5^3$: two of three hot chains ended with one flux quantum through a temporal plane and a plaquette of 0.8106 against 0.8126 to 0.8129 on three cold chains; at β = 1.1 three of three ended in the zero sector. Annealing the hot start (β raised linearly from 0.5) left two of three trapped. A plane flux is an integer on the torus and changes only when a charge current crosses the plane | C10 at plan time | the sector reader R4 with its rule for TRAPPED (C12), the start rule of § 5, the point word COULOMB ON COLD STARTS, the replacement hot chains of stage 1b |
| 5 | **The local change is exact.** A site update touches 8 links, 24 plaquettes and 32 cubes; the local change equals the difference of the full action within $8.6 \times 10^{-13}$ (relative $8.8 \times 10^{-16}$) over 120 trials on three lattices | C1 | the sampler of § 2 evaluates only those terms |
| 6 | **The asked action is not reflection-positive by the author's analysis** (capstone 4.9, above; not checked here) | the documents | static readers only; no statement on a unitary photon, a dispersion or a pole (limit 4) |
| 7 | **The charge bands have a gap to sit in.** U(1) on $4^4$ and $8 \times 5^3$: β = 0.9 (confined) $\rho_m$ 0.194 to 0.196, $\Lambda_1$ 0.45 to 0.48; β = 1.1 (Coulomb) 0.012 to 0.015 and 0.034 to 0.040; β = 1.5: $4 \times 10^{-4}$ to $7 \times 10^{-4}$ and 0.0016 to 0.0034; the author's $8^4$ values across the transition, 9.7 and 3.6 percent of cubes | C10 at plan time | the bands of § 6, the plan's choice inside that gap |

**Limits, stated before the run.** (1) One lattice action, the post's, on an isotropic lattice (§ 1; question 2); not the author's native coframe action, not its anisotropic lattice. (2) Two sizes, $12 \times 6^3$ and $16 \times 8^3$, and a third, $20 \times 10^3$, only for candidates; finite sizes give a trend, not a limit. (3) A finite grid of couplings (§ 5): "no window in the scanned grid" is not "no Coulomb phase" of this action, and the author's own rounds found none on their action. (4) Static readers of a Euclidean ensemble: no photon pole, no dispersion, no real-time statement, and by the author's analysis (fact 6) no unitary reading of this action. (5) One lattice spacing: the continuum and the physical spacing are out of reach, and the author's prediction G3-6 on half the spacing is not scored (§ 7). (6) A screening mass below about 0.7 per spacing at L = 6 and 0.5 at L = 8 reads FLAT on the flux ratio (§ 6, the resolution of the flux sub-word). (7) Local updates do not change flux sectors where charges are absent (fact 4); the reading excludes trapped chains, which restricts the ensemble to the sector the chains hold, with the weight left out printed per point (§ 5). (8) The thresholds of § 6 are the plan's; their bases are named there.

**Definition of done.** The selftests C1 to C7 and C12 met by the task's own script before any staged row, and the stage-0 controls C8 to C11 met before stage 1, or reported with the exact failing check; every row of § 5 ended by its rule, cut by the cap, or "not run" with the rule that stopped it; every word of § 6 given or withheld by its rule; the expectations of § 8 scored; findings that embed the sub-words over the grid and the control rows; a numbers check on a different model recomputing every word from the summary JSON; an adversarial audit with its own code; the doc checker and the roadmap linter clean.

**Scope line.** **Scope**: the static order, flux and charge readers of one Euclidean lattice action on $\mathrm{CP}^3$ at the grid of § 5 and two sizes, as defined here; it licenses one word per coupling point and a run word, and does not license a statement on a photon pole, a unitary theory, the continuum, the author's native action, or any cell of the scorecard.

**Gating.** (1) The author's confirmation, met on 2026-11-29 (C1); the answers to § 9, or the user's ruling to run on the defaults. (2) The audit of this plan. (3) The user's go for M5.62, one for all parts. No rule of §§ 1 to 7 changes after the go; an answer of the author that changes a rule is folded in a dated amendment before the go.

### 1. The lattice, the field and the action

The lattice is periodic, with a long direction 0 and three directions of length L, and one unit vector of $\mathbb{C}^4$ per site, defined up to its phase:

```math
\Lambda = \mathbb{Z}_{2L} \times \mathbb{Z}_L^3 , \qquad z_x \in \mathbb{C}^4 , \quad z_x^{\dagger} z_x = 1 , \quad z_x \sim e^{i \alpha_x} z_x \qquad (1)
```

The link overlap, the plaquette flux (the phase of the product of the four overlaps around the plaquette, branch $(-\pi, \pi]$) and the charge of a three-cube (the oriented sum of its six faces):

```math
u_{x \mu} = z_x^{\dagger} z_{x + \hat\mu} , \qquad f_{x, \mu\nu} = \arg \left( u_{x \mu} \ u_{x + \hat\mu, \nu} \ \overline{u_{x + \hat\nu, \mu}} \ \overline{u_{x \nu}} \right) \qquad (2)
```

```math
q_{x, \mu\nu\rho} = \frac{1}{2 \pi} \left( f_{x + \hat\mu, \nu\rho} - f_{x, \nu\rho} - f_{x + \hat\nu, \mu\rho} + f_{x, \mu\rho} + f_{x + \hat\rho, \mu\nu} - f_{x, \mu\nu} \right) \qquad (3)
```

With $\theta_{x\mu} = \arg u_{x\mu}$, each flux is $f = \theta_1 + \theta_2 - \theta_3 - \theta_4 - 2\pi n$ with an integer $n$; every link of a cube enters two of its faces with opposite signs, so the $\theta$ cancel and $q$ is an integer by construction (C2). The four orientations of cubes at a site carry the conserved charge current of four dimensions. The action, in the post's three terms, with every plaquette, cube and link of the lattice:

```math
S[z] = \beta_f \sum_{x, \mu \lt \nu} \left( 1 - \cos f_{x, \mu\nu} \right) + \mu_m \sum_{x, \mu \lt \nu \lt \rho} \lvert q_{x, \mu\nu\rho} \rvert + w \sum_{x, \mu} \left( \lvert u_{x \mu} \rvert^2 - c_0 \right)^2 \qquad (4)
```

The weight is $e^{-S}$ times the uniform measure on each unit sphere. $S$ is invariant under a phase per site, under a global SU(4) rotation and under complex conjugation (which reverses every flux and charge); C3 checks all three. On an isotropic lattice, as the post writes the action, every coupling is the same in all four directions (question 2).

**The U(1) control (§ 4, C8 to C10).** Independent link angles $\theta_{x\mu} \in (-\pi, \pi]$ with $u_{x\mu} = e^{i \theta_{x\mu}}$ in (2) and (3), and the action

```math
S_{U(1)}[\theta] = \beta \sum_{x, \mu \lt \nu} \left( 1 - \cos f_{x, \mu\nu} \right) + \kappa \sum_{x, \mu} \left( 1 - \cos \theta_{x \mu} \right) \qquad (5)
```

At $\kappa = 0$ this is the Wilson action, the first term of (4) on independent links; at $\kappa \gt 0$ it is a charge-one Higgs field in unitary gauge. The flux, the charge, the readers of § 3, the start rule and the end rules are the same code for both.

**Equation to code (written by the builder after the go, in [`../scripts/`](../scripts/)).** (1) to (4) in `m5_62_c_lattice.py` (`overlap`, `plaq_flux`, `cube_charge`, `action_full`, `action_local`); (5) in `u1_link_update`; the readers of § 3 in `m5_62_c_reads.py`. All new code. The findings carry the permalinks.

### 2. The sampler

**The update.** A sweep visits every site once in lexicographic order. At site $x$ the proposal is $z' = (z_x + \epsilon \eta) / \lVert z_x + \epsilon \eta \rVert$ with $\eta$ a standard complex Gaussian vector; its density depends only on the angle between $z_x$ and $z'$, so it is symmetric, and the Metropolis acceptance $\min(1, e^{-\Delta S})$ gives detailed balance with respect to $e^{-S}$ on the spheres, which the phase invariance carries to $\mathrm{CP}^3$ (C4, C5). $\Delta S$ is computed from the terms that contain $z_x$: the 8 links at $x$, the 24 plaquettes with $x$ as a corner (6 planes, 4 positions) and the 32 cubes with $x$ as a corner (4 orientations, 8 positions), old against new (C1). The kernel acts on index tables of links, plaquettes (four links with signs) and cubes (six plaquettes with signs); the periodic lattice and the toys of C4 and C5 are such tables, so the toys run on the kernel the chains use. **Caching, a rule.** The kernel may cache link phases, plaquette fluxes and cube charges, provided C1, C4 and C5 run on that same kernel, and at the end of every chain its caches are compared with a full recomputation from the field (fluxes and the action within $10^{-9}$ relative, charges exactly); a mismatch voids the chain (end word FAILED). The U(1) control updates one link at a time with $\theta' = \theta + \epsilon \xi$, $\xi$ uniform on $(-1, 1)$, which touches 6 plaquettes and the $\kappa$ term.

**The step.** $\epsilon$ starts at 0.3 (CP³) or 1 (U(1)). During the first 5000 sweeps it is multiplied every 100 sweeps by $e^{a - 0.5}$, with $a$ the acceptance of those 100 sweeps, and clipped to $[0.01, 2]$ (CP³) or $[0.01, \pi]$ (U(1)); after sweep 5000 it is frozen for the rest of the chain, so that every measured sweep is a fixed Markov kernel. The final $\epsilon$ and the acceptance are printed per chain.

**The starts.** Cold: $z_x = e_1$ at every site (U(1): $\theta = 0$), an ordered start in the zero flux sector. Hot: independent Haar lines (U(1): uniform angles), a plasma start in a random flux sector. A point at one size runs two cold and two hot chains, each with its own stream.

**The streams.** The seed of a chain is $10^8 + 10^6 s + 10^3 p + 10 l + c$, with $s$ = 0 for stage 0, 1 for stages 1 and 1b, 2 for stage 2; $p$ the index of the point (stage 1: 0 to 47 as in § 5; a ladder point of stage 2: 48 plus its rank among the ladder points, sorted as the stage-1 points are; the rows of stage 0 take $p$ = 900 plus their order in § 5); $l$ = 0, 1, 2 for L = 6, 8, 10; $c$ = 0, 1 for the cold chains, 2, 3 for the hot chains, 4, 5 for replacement hot chains. An extension continues its chain's stream from the generator state saved with the chain. The hot field is drawn from a NumPy generator on the seed; the compiled chain seeds its own generator with the same integer.

**Compiled with numba**, in double precision: the update is a sequential loop with branches per site (the branch of $f$, the rounding of $q$, the accept test) on lattices of at most 20000 sites, and the parallel shape is many independent chains (§ 11), not a parallel sweep. Taichi was not chosen: a parallel sweep needs a 16-color partition of the lattice (sites that share a cube differ by at most one step in every direction), and single precision on the GPU was not shown adequate for the branch of $f$ near $\pm\pi$.

### 3. The readers

Each reader is recorded per chain as a time series: R1 and R2 every sweep, R3 every 10 sweeps, R4 every 100 sweeps.

**R1, the order of the line.** Per slice of fixed $x_0$, the mean projector and its normalized distance from the isotropic one; $\chi$ is the score:

```math
\bar P_t = \frac{1}{L^3} \sum_{\vec x} z_{t \vec x} \ z_{t \vec x}^{\dagger} , \qquad \Omega_t = \left( \frac{4}{3} \left\lVert \bar P_t - \frac{I}{4} \right\rVert_F^2 \right)^{1/2} , \qquad \chi = L^3 \left\langle \Omega_t^2 \right\rangle \qquad (6)
```

with the average over the $2L$ slices and the ensemble. A uniform line gives $\Omega = 1$ and $\chi = L^3$. For independent lines $\lVert z z^{\dagger} - I/4 \rVert_F^2 = 3/4$ and the traceless parts add with zero mean, so $\chi = 1$ exactly. A line correlated over a volume $v$ gives $\chi \approx v$ at every size larger than that volume (a plateau), an ordered line $\chi \propto L^3$. The mean of $\Omega_t$ times $\sqrt{L^3}$, the post's "order·sqrt(N)", is printed beside.

**R2, the charge density.** The mean of $\lvert q \rvert$ over the $4 \lvert \Lambda \rvert$ cubes, $\rho_m$, and its value per orientation (the three cubes with a long side, the spatial cube).

**R3, the static flux.** The spatial flux $B_1 = f_{23}$, $B_2 = f_{31} = -f_{13}$, $B_3 = f_{12}$ at each site, summed over the long direction (the static component) and transformed in the three short directions:

```math
\tilde B_i(\vec k) = \sum_{t, \vec x} B_i(t, \vec x) \ e^{-i \vec k \cdot \vec x} , \qquad \sum_i p_i \tilde B_i(\vec k) = 2 \pi \sum_t \tilde q_{t, 123}(\vec k) , \qquad p_i = e^{i k_i} - 1 \qquad (7)
```

The second identity is (3) for the spatial cubes: the longitudinal part of the flux is the charge. The transverse and longitudinal structure factors, connected (the square of the ensemble mean of $\tilde B$ subtracted, which vanishes at $\vec k \ne 0$ by translation symmetry and is printed):

```math
T(\vec k) = \frac{1}{\lvert \Lambda \rvert} \left\langle \sum_i \lvert \tilde B_i \rvert^2 - \frac{\lvert \sum_i p_i \tilde B_i \rvert^2}{\sum_i \lvert p_i \rvert^2} \right\rangle , \qquad L_{\parallel}(\vec k) = \frac{1}{\lvert \Lambda \rvert} \left\langle \frac{\lvert \sum_i p_i \tilde B_i \rvert^2}{\sum_i \lvert p_i \rvert^2} \right\rangle \qquad (8)
```

at $\vec k_1 = \frac{2\pi}{L}(1,0,0)$, $\vec k_2 = \frac{2\pi}{L}(2,0,0)$ and $\vec k_3 = \frac{2\pi}{L}(1,1,0)$, each averaged over its cubic images (3, 3 and 6). The reads: $T_1$, the ratio $R_{21} = T(\vec k_2)/T(\vec k_1)$, $R_{31}$ beside, and the longitudinal share $\Lambda_1 = L_\parallel(\vec k_1)/T(\vec k_1)$. A free photon gives a flat $T$ (the static propagator of a massless vector at zero frequency is $\delta_{ij} - k_i k_j / k^2$ up to the coupling) with $T_1$ independent of $L$; a screened flux $T \propto \hat k^2 / (\hat k^2 + m^2)$, and a white connection, $\hat k^2$:

```math
\hat k^2 = \sum_i 4 \sin^2 \frac{k_i}{2} , \qquad \frac{\hat k_2^2}{\hat k_1^2} = 4 \cos^2 \frac{\pi}{L} = 3.00 , \ 3.41 , \ 3.62 \quad (L = 6, 8, 10) \qquad (9)
```

**R4, the flux sectors.** For each of the six orientations, the flux through a lattice plane, in quanta, averaged over the parallel planes:

```math
W_{\mu\nu} = \frac{1}{2 \pi L_\rho L_\sigma} \sum_{x} f_{x, \mu\nu} \qquad (10)
```

The flux through one closed plane is $2\pi$ times an integer (the link phases cancel around a torus), and it changes only where a charge current crosses the plane; where charges are dense the plane fluxes differ between parallel planes and fluctuate from sweep to sweep (at plan time, on 100 independent Haar fields at $12 \times 6^3$, 48 had a nonzero rounded sector, with a standard deviation of 0.36 on the temporal planes). The sector of a read is the six rounded $W_{\mu\nu}$. **The sector state of a chain**, from its reads in the last half of the measured sweeps: not read when its mean $\rho_m$ there exceeds 0.05 (the dilute band of § 6; in a plasma the sector fluctuates and no state applies); else ZERO when the zero sector holds in at least 90 percent of the reads, TRAPPED when one and the same nonzero sector holds in at least 90 percent, and UNSETTLED otherwise (C12).

**Printed beside, never a word.** The acceptance and $\epsilon$; the mean of each term of (4) per plaquette, cube and link; $R_{31}$ and a fit of $\hat k^2 / (\hat k^2 + m^2)$ to $T$ at the three momenta (capstone 4.9 proposes it); the charge density per cube orientation; the number of sector changes per chain; for U(1), the mean plaquette $\langle \cos f \rangle$.

**Errors.** For each series, the integrated autocorrelation time $\tau$ by automatic windowing (the window is the first $W \ge 6 \tau(W)$), $n_{\mathrm{eff}} = N / (2 \tau)$, and the error of the mean $\sqrt{2 \tau \mathrm{var} / N}$. Ratios and $\chi$ get jackknife errors over 20 bins, each at least $10 \tau$ long. The chains of one start at one size are combined as independent estimates.

### 4. The controls

C1 to C7 and C12 run on the task's own script under `--selftest` before any staged row; C8 to C11 are rows of stage 0 (§ 5) and are read before stage 1 starts. Each has a try cap of three: between tries only a defect of the script may change, never a threshold, each change logged; the tries of every stage-0 control fit the cap of § 11. **One rule: a control not met after its try cap means no read from the instrument it guards.** C1 to C5 and C11 guard the CP³ sampler (no CP³ row runs); C6 guards the line sub-words; C7 to C10 guard the charge and flux sub-words; C12 guards the sector state. Every one of C1 to C12 guards something a COULOMB CANDIDATE needs, so a control not met makes the run word NOT READ (§ 6). Plan-time values come from separate plan-time code.

| Control | Input And Formula | The Answer It Must Return (Plan Time) | An Input That Fails It |
| --- | --- | --- | --- |
| C1, local change | 120 random fields (Haar and near-ordered) on $3^4$, $4 \times 3^3$, $5 \times 4 \times 3^2$ at $(\beta_f, \mu_m, w, c_0) = (0.7, 1.1, 2.3, 0.31)$; one site changed | $\lvert \Delta S_{\mathrm{local}} - \Delta S_{\mathrm{full}} \rvert \le 10^{-9} \max(1, \lvert S \rvert)$ (plan time: $8.6 \times 10^{-13}$ absolute, $8.8 \times 10^{-16}$ relative) | one of the 32 cubes or 24 plaquettes left out of the local sum |
| C2, integer charges | (3) on Haar and near-ordered fields at the toy sizes and at $12 \times 6^3$ | every $q$ within $10^{-9}$ of an integer; the net charge of each orientation 0 (plan time: $4.4 \times 10^{-16}$; densities 0.347 to 0.398 on the toys) | one face with its sign reversed: deviations up to 0.49998 |
| C3, invariances | a random phase per site, a random global unitary, complex conjugation, on the fields of C1 | $\lvert \Delta S \rvert \le 10^{-9} \max(1, \lvert S \rvert)$ (plan time: at most $2.3 \times 10^{-13}$) | the third term of (4) with $\mathrm{Re} \ u$ in place of $\lvert u \rvert^2$ |
| C4, balance on two sites | two sites, the third term alone, $w = 2.3$, $c_0 = 0.31$; the exact density of $t = \lvert z_1^\dagger z_2 \rvert^2$ is proportional to $3 (1 - t)^2 e^{-w (t - c_0)^2}$ | the chain's mean of $t$ within 3σ of the exact 0.247323, and each of 10 bins of its histogram within 3σ (plan time: $z$ = -0.04 and -0.60 on two chains of 400000 sweeps; bins within $10^{-3}$) | a proposal with a drift toward $e_1$ of $0.5 \epsilon$: $z$ = +11.4 |
| C5, balance on a plaquette and a cube | four sites on one plaquette at $(\beta_f, w, c_0) = (0.7, 1, 0.4)$; eight sites on one closed cube with all three terms at $(0.4, 1.0, 0.8, 0.3)$; exact means by reweighting $10^6$ independent Haar samples | $\langle \cos f \rangle$, $\langle t \rangle$ and $\langle \lvert q \rvert \rangle$ within 3σ (both errors) of the reweighted values (plan time: $z$ = -0.24 and -1.36 on the plaquette, -0.06 and -1.64 on the cube; $\langle \lvert q \rvert \rangle$ = 0.1179 against 0.3855 for independent lines) | the drift proposal of C4 |
| C6, the order reader | synthetic lines on $2L \times L^3$, L = 6, 8, 10: independent Haar lines; one uniform line; one Haar line per block of $2^4$ sites; a uniform line plus Gaussian noise of 0.5, normalized | Haar: $\chi$ within 3 percent of 1; uniform: $\chi = L^3$; blocks: $\chi$ within 3 percent of 8 at every size; noise: $\chi(8)/\chi(6)$ within 5 percent of 512/216 (plan time: 0.997, 1.004, 1.003; exact; 8.01, 7.95, 8.01; 2.366) | the reader without the factor 4/3 (Haar reads 0.75) |
| C7, the flux and charge readers | synthetic links at $2L \times L^3$, L = 6, 8 and 10: a Gaussian photon (every component with the propagator $1 / (\beta \hat k^2)$, $\beta = 2$), compact and noncompact; white Gaussian link angles of width 0.3; a Gaussian photon with $m^2 = 2$; uniform compact links; independent Haar lines through (2); 400 fields per case at L = 6, 200 at L = 8, 100 at L = 10 | photon: $R_{21}$ within $[0.85, 1.15]$ at each size, $T_1(10)/T_1(6)$ within $[0.85, 1.15]$, $\Lambda_1$ and $\rho_m$ zero; white and massive: $R_{21}$ within 15 percent of the exact forms, $4 \cos^2(\pi/L)$ = 3.00, 3.41, 3.62 and $3(1 + m^2)/(3 + m^2)$ at L = 6 with its analogs, 1.80, 2.21, 2.55; uniform links and Haar lines: $\Lambda_1 \ge 0.3$ and $\rho_m$ within 3σ of the selftest's own value (plan time, with those field counts: photon 1.06, 0.96, 0.93 (errors 0.03 to 0.06), size ratio 1.06; white 2.94, 3.38, 3.79; massive 1.74, 2.36, 2.53 (errors 0.05 to 0.13); $\Lambda_1$ 0.51 and 0.48, $\rho_m$ 0.467 and 0.387) | plaquettes summed from link angles without the branch: the plasma reads $\rho_m = 0$ and $\Lambda_1 = 0$ |
| C8, U(1) strong coupling | stage-0 row, β = 0.5, $\kappa = 0$, both sizes, cold chains | $\langle \cos f \rangle$ within 0.004 of $u + 4 u^5$ = 0.2459, with $u = I_1(\beta)/I_0(\beta)$ = 0.2425 (the first correction comes from the four cubes that hold the plaquette in four dimensions) (plan time, $4^4$: 0.2455 and 0.2461) | a link update with the sign of $\Delta S$ reversed |
| C9, U(1) weak coupling | stage-0 row, β = 4, $\kappa = 0$, both sizes, cold chains | $1 - \langle \cos f \rangle$ within 0.004 of $1/(4\beta)$ = 0.0625 (equipartition: three physical modes per site over six plaquettes per site) (plan time, $4^4$: 0.0644 and 0.0645; the author's $8^4$ value at β = 10.905, 0.9768, lies 0.0003 from $1 - 1/(4\beta)$) | the same reversed sign |
| C10, U(1) phases | stage-0 rows at both sizes: β = 0.9, 1.1, 1.5 at $\kappa = 0$, and β = 1.5 at $\kappa = 8$, by the rules of §§ 5 and 6 (the line sub-words do not apply to U(1)) | β = 0.9: PLASMA; β = 1.1: DILUTE and FLAT with the start rule met; β = 1.5: DILUTE and FLAT, with the start rule met or every hot chain TRAPPED (then read on the cold chains, the U(1) form of COULOMB ON COLD STARTS); $\kappa = 8$: DILUTE and SCREENED, the start rule met or every hot chain TRAPPED (plan time, $8 \times 5^3$: $\rho_m$ 0.194, 0.013, $6 \times 10^{-4}$, 0; $\Lambda_1$ 0.47, 0.038, 0.003, 0; $R_{21}$ 1.02, 1.01, 0.98, 2.00 against the $\hat k^2$ value 2.62; two of three hot chains trapped at β = 1.5, none at 1.1) | C7's failing input: every row reads DILUTE |
| C11, the CP³ null row | stage-0 row, $\beta_f = \mu_m = w = 0$, both sizes, two cold and two hot chains: the exact answer is independent Haar lines | $\chi$ within 3σ of 1 with σ at most 0.03; $\rho_m$, $R_{21}$ and $\Lambda_1$ within 3σ of their synthetic Haar values at that size; the start rule met (the cold start must disorder) | the drift proposal of C4: $\chi \gg 1$ |
| C12, the sector reader | sequences of 100 synthetic fields at $12 \times 6^3$: independent Haar lines; uniform compact links; a Gaussian photon at $\beta = 2$; the same photon with one flux quantum inserted through every (0, 1) plane (a uniform added flux $2\pi/(L_0 L_1)$ per plaquette) | Haar lines and uniform links: no state (their $\rho_m$ exceeds 0.05) and, read without that gate, not TRAPPED; photon: ZERO; photon with the quantum: TRAPPED, $W_{01} = 1$ (plan time: modal share 0.52, the zero sector, for both plasmas; 1.0 zero; 1.0 with $W_{01} = 1$) | a rule on the last read alone: about half of the plasma reads give a nonzero sector |

C1 to C12 cover the list set for this part: the local change against the full action, integer charges, detailed balance on toys, the order reader with independent lines and an ordered state and its $\sqrt{N}$ scaling across sizes (C6, on synthetic inputs, the only control of ORDERED), the flux reader with a free photon and screened cases, the charge reader, the sector reader, and a sampled system that returns Coulomb with the same readers and rules (C10). The author allowed a control in Villain form; the Wilson form is the plan's choice, because its plaquette term is the first term of (4) on independent links and runs on the same kernel and readers, where the Villain form needs integer plaquette variables and an update of its own. **The aligning row** ($\beta_f = \mu_m = 0$, $w = 20$, $c_0 = 1$, both sizes, two cold and two hot chains) runs in stage 0 and gates nothing: near alignment its weight is quartic in the angle between neighbors, with no quadratic stiffness, so no answer is known beforehand; it is expectation X7.

### 5. The rows, the end rules and the start rule

**Stage 0 (controls).** U(1) rows $(\beta, \kappa)$ = (0.5, 0), (0.9, 0), (1.1, 0), (1.5, 0), (4.0, 0), (1.5, 8) at L = 6 and 8, with two cold and two hot chains, and two more hot chains at (1.5, 0), (4.0, 0) and (1.5, 8): 60 chains. CP³ rows C11 and the aligning row at L = 6 and 8, two cold and two hot: 16 chains.

**Stage 1 (the coarse grid).** Every point of

```math
\mu_m \in \lbrace 3.8, 2.6, 1.4 \rbrace , \quad \beta_f \in \lbrace 0.5, 1, 2, 4 \rbrace , \quad w \in \lbrace 1, 4 \rbrace , \quad c_0 \in \lbrace 0.25, 0.5 \rbrace
```

48 points, indexed $p$ = 0 to 47 in that order ($\mu_m$ descending, then $\beta_f$, $w$, $c_0$ ascending), each at L = 6 and 8 with two cold and two hot chains: 384 chains. The range of $\mu_m$ and of $c_0$ is the author's; $\beta_f$ and $w$ are the plan's (question 1). The row file `m5_62_c_rows.json` is written from these rules before the go and lists every chain of stages 0 and 1 with its seed. The queue runs the points in index order, both sizes of a point together (its L = 8 chains started before its L = 6 chains), and no other order.

**Stage 1b (the completion of stage 1).** Each stage-1 chain that ended DRIFTING or SHORT is extended once by 20000 measured sweeps, and each point and size at which every hot chain is TRAPPED gets two replacement hot chains ($c$ = 4, 5), themselves extended once if needed; in the order of the row file. The stage-1 point words are then final, and only then is stage 2 generated.

**Stage 2 (refinement, generated by rule from the final stage-1 words).** In this order: (a) every point reading COULOMB CANDIDATE or COULOMB ON COLD STARTS at L = 10, four chains (the author's third size); (b) for each $(\beta_f, w, c_0)$ with a point reading COULOMB CANDIDATE, COULOMB ON COLD STARTS, FLUX TRAPPED or no label, the ten values of $\mu_m$ from 1.4 to 3.8 in steps of 0.2 that stage 1 did not run, at L = 6 and 8, four chains each; (c) the extensions and replacements of (a) and (b), by the rule of stage 1b; (d) the ladder points of (b) that then read COULOMB CANDIDATE or COULOMB ON COLD STARTS, at L = 10, with their extensions. The L = 10 rows are printed beside their point's word and never change it.

**A chain.** 10000 thermalization sweeps (the first 5000 tune $\epsilon$, § 2), then 20000 measured sweeps. It ends with one word:

| End | Rule |
| --- | --- |
| EQUILIBRATED | every scored series has $n_{\mathrm{eff}} \ge 100$, and the means of its first and last quarters agree within 3σ |
| DRIFTING | a scored series fails the quarter test |
| SHORT | a scored series has $n_{\mathrm{eff}} \lt 100$ and passes the quarter test |
| TRAPPED | added to the word above when the sector state of R4 is TRAPPED; ZERO, UNSETTLED or no state are printed |
| CAPPED | stopped by the cap before its last sweep (its series kept and printed, no word from it) |
| NOT RUN | cut by the cap before its start |
| FAILED | the process ended with an error twice (one rerun from its seed) |

The scored series: $\rho_m$, $\Omega_t^2$ (per sweep, averaged over slices), and $T(\vec k_1)$, $T(\vec k_2)$ and $L_\parallel(\vec k_1)$ for CP³; $\rho_m$, $\langle \cos f \rangle$, $T(\vec k_1)$, $T(\vec k_2)$ and $L_\parallel(\vec k_1)$ for U(1).

**The start rule, per point and size.** The chains compared are, for each start, its EQUILIBRATED chains that are not TRAPPED. Each scored quantity $X$ ($\rho_m$, $\chi$, $T_1$, $T_2$, $\Lambda_1$; for U(1), $\langle \cos f \rangle$ in place of $\chi$) must satisfy $\lvert \bar X_{\mathrm{hot}} - \bar X_{\mathrm{cold}} \rvert \le 3 \sqrt{\sigma_{\mathrm{hot}}^2 + \sigma_{\mathrm{cold}}^2}$, and the chains of one start agree by the same rule. Met when every quantity agrees. Otherwise: if both starts have compared chains, STARTS DISAGREE; if every hot chain is TRAPPED (after its replacements) and the cold chains are not, the sub-words are read on the cold chains alone (§ 6); if every cold chain is TRAPPED, FLUX TRAPPED. **Five quantities, the plan's choice.** The post asks for "charge-density agreement between starts"; the plan asks agreement on all five because the author's own start gate failed on the order alone (9 to 33σ) while the charges agreed, and a rule on $\rho_m$ alone would pass a line whose order depends on its start. The author's criterion, the agreement of $\rho_m$ alone, is printed for every point (AGREE or DISAGREE) whatever its word. **What excluding trapped chains leaves out.** On $2L \times L^3$ a flux quantum through a temporal plane of a free field of coupling $\beta_{\mathrm{eff}}$ costs $\pi^2 \beta_{\mathrm{eff}}$ (through a spatial plane, $4 \pi^2 \beta_{\mathrm{eff}}$): 10.9 and 14.8 for the U(1) rows at β = 1.1 and 1.5. For CP³ $\beta_{\mathrm{eff}}$ is not $\beta_f$; it is read on the cold chains as $2/T_1$ (a free photon of coupling β gives $T_1 = 2/\beta$, C7), and the six temporal unit sectors then weigh about $6 e^{-\pi^2 \beta_{\mathrm{eff}}}$ against the zero sector. That weight is printed per point; where it exceeds 0.05 (cost below about 4.8, $\beta_{\mathrm{eff}} \lt 0.48$), the reading is of a restricted ensemble, and the point's word carries the note RESTRICTED SECTOR, counted apart in the run word.

### 6. The words

**The sub-words of a point**, read on both sizes from the chains the start rule compared. Each needs every chain it reads EQUILIBRATED (after its extension) and the precision stated; else that sub-word is withheld.

| Sub-Word | Rule | Basis |
| --- | --- | --- |
| DILUTE | $\rho_m \le 0.05$ and $\Lambda_1 \le 0.10$ at both sizes | plan's choice in the gap of fact 7: U(1) Coulomb at β = 1.1, 0.012 to 0.015 and 0.034 to 0.040; the author's $8^4$ value just above the transition, 3.6 percent |
| PLASMA | $\rho_m \ge 0.10$ or $\Lambda_1 \ge 0.25$ at either size | U(1) confined at β = 0.9: 0.19 and 0.46 to 0.48; Haar lines 0.387 and 0.48 |
| DISORDERED | $\chi(8)/\chi(6) \le 1.3$ and $\chi(8) \le 64$ (an eighth of the slice), each $\chi$ with a relative error at most 0.10 | C6: independent lines 1.00 and blocks of 8 flat; 1.3 and 64 are the plan's choice |
| ORDERED | $\chi(8)/\chi(6) \ge 2.0$, same precision | C6: an ordered line 2.37 (exact on a uniform line, 2.366 on a noisy one) |
| FLAT | $0.77 \le R_{21} \le 1.30$ at both sizes and $0.77 \le T_1(8)/T_1(6) \le 1.30$, each $R_{21}$ and the size ratio with an error at most 0.10 | C7: a photon 0.96 to 1.06 and a size ratio near 1; the band is the plan's choice, symmetric in the logarithm |
| SCREENED | $R_{21} \ge 1.6$ at either size, with an error at most 0.10 | C7: the white connection 3.00 to 3.62 and the massive photon ($m^2 = 2$) 1.80, 2.21, 2.55 exact; U(1) with $\kappa = 8$, 2.00 at $8 \times 5^3$; the margin at L = 6 for $m^2 = 2$ is 0.2 |

**Resolution of FLAT and SCREENED.** For $T \propto \hat k^2/(\hat k^2 + m^2)$, $R_{21} \le 1.30$ holds for $m^2 \le 0.53$ at L = 6 and $m^2 \le 0.28$ at L = 8, where the size ratio of $T_1$ is still 0.87: a screening length longer than about 1.4 spacings at L = 6 and 1.9 at L = 8 reads FLAT (limit 6). $R_{21} \ge 1.6$ needs $m^2 \ge 1.29$ at L = 6 or $m^2 \ge 0.66$ at L = 8; between, no flux sub-word.

**The word of a point**, the first rule that applies:

| Word | Rule |
| --- | --- |
| CUT | a chain of the point at L = 6 or 8, or an extension or replacement its rules require, ended NOT RUN or CAPPED |
| NOT EQUILIBRATED | a compared chain ended DRIFTING, SHORT or FAILED after its extension |
| COULOMB ON COLD STARTS | at a size every hot chain is TRAPPED after its replacements, and the cold chains read DILUTE, DISORDERED and FLAT |
| FLUX TRAPPED | the start rule says so, or every hot chain is TRAPPED and the cold chains do not read all three Coulomb sub-words |
| STARTS DISAGREE | the start rule says so at either size |
| COULOMB CANDIDATE | DILUTE, DISORDERED and FLAT |
| NOT COULOMB | at least one of PLASMA, ORDERED, SCREENED; printed with its three sub-words |
| no label | otherwise (a sub-word withheld or in a gap) |

**The word of the run.** NOT READ when any control of C1 to C12 is not met after its try cap (each guards something a candidate needs). Otherwise, the first that applies: A WINDOW CANDIDATE IN THE SCANNED GRID when at least one point reads COULOMB CANDIDATE; COULOMB ON COLD STARTS ONLY when none does and at least one point reads COULOMB ON COLD STARTS (a Coulomb look that the start rule cannot confirm on a torus, fact 4); NO WINDOW IN THE SCANNED GRID only when every one of the 48 stage-1 points reads NOT COULOMB; else NO WINDOW AMONG THE n POINTS READ, with n the number of the 48 that read NOT COULOMB. "No window" is said only of points read as NOT COULOMB. The run word always carries "n of 48 read" and the count of every point word, stage-2 ladder points counted apart, and the RESTRICTED SECTOR notes. For each point with L = 10 rows, $\chi(10)/\chi(6)$ and the sub-words at L = 10 are printed beside (the author's three sizes, § 7), not a word.

**Which inputs give which word.** U(1) at β = 1.1 gives DILUTE and FLAT with the start rule met; at β = 1.5 DILUTE and FLAT, with the start rule met or the hot chains TRAPPED (the U(1) form of COULOMB ON COLD STARTS); U(1) rows give sub-words, not point words, since the line sub-words do not apply. A plasma gives PLASMA whatever its flux ratio; a line ordered across both sizes gives ORDERED; a CP³ point whose hot chains all trap while its cold chains read the three Coulomb sub-words gives COULOMB ON COLD STARTS, and the run word cannot then say "no window". The author's round-2 numbers, whose order differed by 9 to 33σ between starts, would give STARTS DISAGREE, whatever their flux ratio of 2.3.

### 7. The author's predictions and what is scored

The post registers no prediction for this run; it asks a test. The documents hold two items on the author's side, quoted from capstone 4.7, item 33, under the heading "Frozen before reading":

| # | The Author's Item | What This Run Does |
| --- | --- | --- |
| OW62-C1 | G3-6 (registered at 70 percent): "any window found by raising the cost at spacing a shrinks or vanishes at a/2 with L and Nt doubled at fixed bare cost per physical length" | not scored: the run holds no row at half the spacing, and the post's action fixes no rule for "fixed bare cost per physical length" for $\beta_f$, $w$ and $c_0$ |
| OW62-C2 | the criterion that replaces the fixed cut on the order: a finite-size plateau of $L^3 \langle q^2 \rangle$ "across L = 6, 8, 10" (their $q$ is the order of the line, $\chi$ of (6)) | a criterion, not a prediction: printed beside every candidate with its L = 10 rows (§ 6); no word depends on it |

**Nothing is scored.** The run's words answer the post's three items (§ 6) and the author's question of 2026-11-28; none is a prediction met or not met.

### 8. Registered expectations

Expectations of the plan's drafter only; no script uses them; scored in the findings. None was tuned to a sampled CP³ field (none was sampled).

| # | Expectation | Confidence | Contradicted By |
| --- | --- | --- | --- |
| X1 | C1 to C12 met, each at its first try | 70 percent | any control at a second try or failed |
| X2 | no point of the grid reads COULOMB CANDIDATE | 75 percent | a candidate |
| X3 | every point at $\mu_m$ = 3.8 that reaches the sub-words reads DILUTE | 80 percent | PLASMA or a withheld charge sub-word at $\mu_m$ = 3.8 |
| X4 | at $c_0$ = 0.5 and $\beta_f \ge 2$ the line reads ORDERED | 60 percent | DISORDERED at any such point |
| X5 | at least a quarter of the 48 points read STARTS DISAGREE, NOT EQUILIBRATED, FLUX TRAPPED or COULOMB ON COLD STARTS | 55 percent | fewer than 12 |
| X6 | at least one U(1) row at β = 1.5 or 4 ends with a hot chain TRAPPED | 85 percent | none |
| X7 | the aligning row ($w = 20$, $c_0 = 1$) reads ORDERED on its cold chains | 50 percent | any other line sub-word |
| X8 | the run word is NO WINDOW AMONG THE n POINTS READ, with n below 48 | 55 percent | any other run word |

### 9. Open to the author

Each question carries the default the run takes. The scope is frozen by the answer of 2026-11-29; these ask only where the post leaves a choice.

| # | Question | Default |
| --- | --- | --- |
| 1 | The post fixes neither $\beta_f$ nor $w$. Is the grid $\beta_f \in \lbrace 0.5, 1, 2, 4 \rbrace$, $w \in \lbrace 1, 4 \rbrace$ with your $c_0$ of 0.25 and 0.5 and $\mu_m$ of 1.4, 2.6, 3.8 (refined in steps of 0.2 where a candidate or an open point appears) the range you meant? | yes |
| 2 | The lattice: isotropic (one value of each coupling in all four directions, the cost on cubes of all four orientations, the weight on all links), $2L \times L^3$ at L = 6 and 8, with L = 10 for candidates; your round 2 used a temporal spacing of 0.5, and capstone 4.9 reads the action for static behavior only, as this plan does | isotropic; static readers |
| 3 | The definitions: the order of (6), which returns your independent-line values (0.0669 and 1), and the static transverse ratio at $(2,0,0)$ over $(1,0,0)$, which returns your 3 for $\hat k^2$ at L = 6; are these your kit's? | yes |

### 10. Faults of earlier plans, blindspot pass, consumers, research body

**The faults named at the reviews of the plans of this family, and the rule each gets here.**

| Fault | Rule Here |
| --- | --- |
| A control moved a ring in its plane while the rows needed motion along its normal (M5.57) | the known-answer controls run on the sizes, the starts and the rules of the rows (C10, C11), and the toys on the chains' kernel |
| The row list and the noise seeds were fixed after the go (M5.57) | every chain of stages 0 and 1 and its seed is in the row file before the go; stages 1b and 2 are generated by rules frozen in § 5, stage 2 only from final stage-1 words |
| A control ran beside the control that gates it (M5.57) | stage 0 ends and is read before stage 1 starts; the selftests run before stage 0 |
| A script defect was found at a control's first try (M5.57) | the selftests run on the task's script, not on plan-time code; a try cap of three |
| A launcher stopped and left a row out of its queue (M5.57) | the queue is the row file; the summary lists every chain with its end word, NOT RUN included |
| End rules on optimizer stops beyond the plan's sentence (M5.57) | the table of chain ends in § 5 holds a word for every way a chain can end |
| A control asked of one reader what only another returns; "met" unreachable under the defaults (audit of M5.61) | each control names the reader it checks and the instrument it guards; § 7 states that nothing is scored, and C10 shows that the words can return a Coulomb answer |

**Blindspot pass.**

| Family | Where It Lives Here | Guard |
| --- | --- | --- |
| Unvalidated instrument | every kernel is new: the action, the local change, the readers, the start and end rules | C1 to C12, each with a failing input; a failed control stops the reads it guards |
| Artifact read as result | the step $\epsilon$ (tuned, then frozen); the bin length; flux trapped in a hot start read as a disagreement of phases; the branch of $f$ at $\pm\pi$ | frozen kernel after sweep 5000; jackknife bins of at least $10\tau$; R4 and the zero-sector rule; C2 at the run's shape |
| A check that cannot fail | a flat flux ratio in a plasma (fact 3); a start rule that a true Coulomb phase fails by trapped flux | the charge sub-word before the flux sub-word; COULOMB ON COLD STARTS as its own point and run word, with C10 at β = 1.5 showing what it reads on a known Coulomb system; TRAPPED defined only in the dilute regime (C12) |
| Resolution mistaken for accuracy | a screening length near the lattice size reads FLAT; a correlation volume near the slice reads neither DISORDERED nor ORDERED | the resolution of FLAT in § 6 and limit 6; the cap $\chi(8) \le 64$; a third size for candidates |
| A diagnostic outside its regime | static readers of an action that the author's analysis finds not reflection-positive; two sizes read as a finite-size plateau | limit 4; the three-size criterion printed only |
| The plan's choices taken for the author's | $\beta_f$, $w$, the isotropic lattice, every band of § 6 | § 9; the findings name them as the plan's |

**Consumers.**

| Sub-Result | Who Reads It | The Instrument Check It Needs |
| --- | --- | --- |
| The run word and the point words | the results post of M5.62 to the author on discussion #186 | C1 to C12, the numbers check, the audit |
| The U(1) rows | the same post, as the known-answer control the author asked for | C8 to C10 |
| COULOMB ON COLD STARTS points | the same post, as a question of sampling (a global move is a later task) | C10 at β = 1.5, C12 |
| The scorecard cells of M5 | only a later ruling of the repo owner | none from this plan |

**Research body.** This document (plan, findings, review). Scripts in [`../scripts/`](../scripts/), written by the builder after the go: `m5_62_c_lattice.py` (the kernels of §§ 1 and 2, compiled), `m5_62_c_chain.py` (one chain: start, thermalization, measurement, series written), `m5_62_c_queue.py` (writes the row file by § 5, runs the pool, generates stages 1b and 2), `m5_62_c_reads.py` (C1 to C7 under `--selftest`, errors, end words, the start rule, sub-words and words, summary and plots under `--summary`). Data in [`../data/`](../data/): `m5_62_c_rows.json` (tracked), `m5_62_c_chains/<row>.npz` (time series, local, not tracked, listed in the folder manifest with the command that regenerates each), `m5_62_c_summary.json` (tracked). Plots in [`../plots/`](../plots/): `m5_62_c_grid.png` (the sub-words over the grid at both sizes), `m5_62_c_controls.png` (C8 to C11 and the aligning row). Nothing tracked over 1 MB.

### 11. Parallel shape, estimate and cap

**Parallel shape.** Every chain is one single-threaded process (the thread variables set to 1 before NumPy and numba load); chains are independent, so the pool runs up to 12 at once, the ceiling shared with parts A, D and E of M5.62. Part C is last in the order A, D, E, C and takes slots as the other parts release them; it can run on any number of slots. The queue order is the one rule of § 5: point by point in index order, both sizes of a point together. No GPU (§ 2).

**Estimate, as run rules.** The M5 record holds no sampler, so no class of an earlier task applies; the counts are the estimate. A CP³ sweep is $\lvert \Lambda \rvert$ site updates: 2592 at L = 6, 8192 at L = 8, 20000 at L = 10; each update evaluates 8 links, 24 plaquettes and 32 cubes, old and new. A chain is 30000 sweeps (50000 with its extension). Stage 0: 16 CP³ chains, $2.6 \times 10^9$ site updates, and 60 U(1) chains, $3.9 \times 10^{10}$ link updates. Stage 1: 384 chains, $6.2 \times 10^{10}$ site updates. Stages 1b and 2: as generated, within the cap. Sub-agents: one builder, one numbers check on a different model, one adversarial audit in a fresh context with a neutral brief. The user's touchpoints: the post of this plan, the go, the review; none between unless a control reaches its try cap. Autonomy: unattended from the go to the review.

**The cap of part C, in counts.** $1.2 \times 10^{11}$ CP³ site updates and $1.2 \times 10^{11}$ U(1) link updates in all stages. Three full tries of stage 0 fit it: $3 \times 3.9 \times 10^{10}$ = $1.17 \times 10^{11}$ link updates, and $3 \times 1.3 \times 10^9$ site updates for C11 beside $1.3 \times 10^9$ for the aligning row. The part is also cut at the task's wall cap, as the document of [M5.62](m5_62_task_details.md) defines it. The queue runs stage 0, stage 1 by point index, stage 1b, then stage 2 (a) to (d). What is cut first is the end of that order: stage 2 (d), (c), (b), (a), then stage 1b, then stage 1 from its last point backward. A chain stopped while running reads CAPPED, a chain never started NOT RUN; a point with such a chain, extension or replacement at L = 6 or 8 reads CUT; an L = 10 row cut is printed "not run" beside its point, whose word stands.

**Deviations.** None at the plan. Anything forced off this plan takes the conservative option (the word withheld rather than given, the stricter reading) and is logged in the progress notes and in this document as it happens.

**Not computed.** Run 2 (struck, B1); the author's native coframe action and its anisotropic lattice; rows at half the spacing (G3-6); a photon pole, a dispersion, loop operators, flux quantization tests and the flux-period test FQ-1 of capstone 4.9; a global move between flux sectors; the Villain form of the U(1) control; the auxiliary-link form of $\mathrm{CP}^{N-1}$ that capstone 4.9 points to; any number in physical units; any cell of the scorecard.

**The plan audit and its fold (2026-11-29).** A fresh-context audit of the draft found one blocker, seven majors and nine minors; each was checked against this file and the sources, and all were folded. The blocker: the run word said "no window" over points that were never read and when a line control failed, so "no window" is now said only of points read NOT COULOMB, the run word carries "n of 48 read", and every control gives NOT READ. The majors: a Coulomb point whose hot chains trap got its own point and run word, COULOMB ON COLD STARTS; TRAPPED was defined (one nonzero sector in 90 percent of the last-half reads, in the dilute regime only) with the synthetic control C12, after a plan-time read confirmed that plasma sectors fluctuate (48 of 100 Haar fields nonzero); the extensions and replacements moved to stage 1b, before the words that generate stage 2, and every cut case got a word; one queue rule, point by point with both sizes together; the U(1) cap was raised to hold three tries of stage 0; the five-quantity start rule was named as the plan's choice with its reason, and the round-2 sentence corrected to STARTS DISAGREE; the aligning control, which had no answer known beforehand, became the ungated expectation X7, leaving C6 as the control of ORDERED. The minors: item 25's values restated; the massive and white ratios recomputed with 400, 200 and 100 fields and stated against their exact forms (the earlier 2.18 and 3.42 were noise of 60 fields); the strong-coupling reference corrected to $u + 4u^5$ = 0.2459; the zero-sector basis restated for $2L \times L^3$ ($\pi^2 \beta_{\mathrm{eff}}$) with the RESTRICTED SECTOR note where it is a few units; the Wilson form named as the plan's choice; a seed rule for stage-2 points; what the U(1) rows must return, sub-word by sub-word; the wall cap moved to M5.62; a precision on $T_1(8)/T_1(6)$. Added at the coordinating session's request: the caching rule of § 2, with C1, C4 and C5 on the chains' kernel and a full recomputation of the caches at the end of every chain. The fold was not audited again. The drafter and the auditor were instances of one model family in separate contexts.

**The author's answer to the three questions of § 9 (2026-11-29, appended; no rule above changes).** The questions reached the author in the post of 2026-11-29 14:00 UTC as questions 8 to 10 of ten. The author answered the same day at 18:34 UTC ([discussioncomment-20006631](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20006631); [thread record](m5_32_convo.md)): "Defaults for all ten, with three remarks". None of the three remarks is on this part, so each question of § 9 takes its default: the grid as planned (1); the isotropic lattice with static readers (2); the two definitions as written (3). The answer is recorded in [M5.62](m5_62_task_details.md).

## FINDINGS: part C of M5.62 (2026-11-30)

> What the record holds. The selftests C1 to C7 and C12 were met at the first try, each beside an input that fails it. Of the stage-0 controls, C8 and C9 were met and **C10 and C11 were not met** at their first try; no second try was run (§ 12; § 16, item 4). C11 guards the CP³ sampler (§ 4), so **no row of stage 1 ran**, stages 1b and 2 were not generated, every one of the 48 points reads NOT RUN, and the run word is **NOT READ**. Nothing is scored (§ 7). Of the expectations of § 8, X6 and X7 came out right, X1 and X8 wrong, and X2 to X5 are not scored.

All numbers below are read from [`m5_62_c_summary.json`](../data/m5_62_c_summary.json), written by `m5_62_c_reads.py --summary` from the end files of the chains and from the two control records (the selftests and the stage-0 controls, both at try 1). The grid of couplings, the isotropic lattice, the five quantities of the start rule, the bands of § 6 and the Wilson form of the U(1) control are the plan's choices, not the author's; so are the readings this run took where the plan was silent (§ 16).

### 12. The controls

| Control | Result | Tries | Deciding Numbers | Failing Input And What It Read |
| --- | --- | --- | --- | --- |
| C1, the local change | met | 1 | 120 fields (20 Haar and 20 near-ordered on each of $3^4$, $4 \times 3^3$, $5 \times 4 \times 3^2$): largest $\lvert \Delta S_{\mathrm{local}} - \Delta S_{\mathrm{full}} \rvert$ $2.4 \times 10^{-13}$, relative $3.0 \times 10^{-16}$ | the last incident cube left out: relative $4.0 \times 10^{-3}$; the last incident plaquette left out: $5.2 \times 10^{-3}$; fails |
| C2, integer charges | met | 1 | 122 fields (those of C1 and two at $12 \times 6^3$): largest distance of a charge (3) from an integer $4.4 \times 10^{-16}$; net charge of every orientation 0; the cached integer charges equal the rounded (3) on every field | one face with its sign reversed: distances up to 0.49999; fails |
| C3, invariances | met | 1 | a phase per site, a global unitary, complex conjugation on the fields of C1: largest relative change of $S$ $1.6 \times 10^{-15}$ | $\mathrm{Re} \ u$ in the third term: relative change up to 1.52 under a phase per site; fails |
| C4, balance on two sites | met | 1 | exact $\langle t \rangle$ = 0.247323 by quadrature; two chains of 400000 measured sweeps: $z$ = -0.57 and -0.11 on the mean, largest bin $\lvert z \rvert$ 1.83 and 2.42 | the drift proposal: $z$ = +11.98 on the mean, largest bin 8.04; fails |
| C5, balance on a plaquette and a cube | met | 1 | plaquette: $z$ = +0.42 on $\langle \cos f \rangle$, +1.90 on $\langle t \rangle$; cube: +0.70, -0.99, and +0.24 on $\langle \lvert q \rvert \rangle$ (0.11786 against the reweighted 0.11772) | the drift proposal: $z$ from 10.3 to 37.8 in absolute value; fails |
| C6, the order reader | met | 1 | $\chi$ of Haar lines 1.0008, 0.9961, 0.9877 at L = 6, 8, 10; a uniform line $L^3$ exactly; blocks of $2^4$: 7.98, 8.06, 8.14; the noisy line $\chi(8)/\chi(6)$ = 2.311 against 2.370 (2.5 percent) | the reader without the factor 4/3: Haar lines read 0.751, 0.747, 0.741; fails |
| C7, the flux and charge readers | met | 1 | photon, noncompact: $R_{21}$ 0.935, 1.006, 1.025, compact: 1.044, 0.968, 0.886; $T_1(10)/T_1(6)$ 0.963 and 1.126; $\rho_m$ and $\Lambda_1$ zero; white: 3.07, 3.38, 3.33 against 3.00, 3.41, 3.62; massive: 1.78, 2.16, 2.46 against 1.80, 2.21, 2.55; uniform links: $\Lambda_1$ 0.52, 0.53, 0.51 and $\rho_m$ 0.4666, 0.4669, 0.4666 against 0.4668 for an isolated cube; Haar lines: 0.52, 0.51, 0.48 and 0.3853, 0.3848, 0.3852 against 0.3854; the identity (7) holds within $7 \times 10^{-14}$ | fluxes without the branch: uniform links and Haar lines read $\rho_m = 0$ and $\Lambda_1 \approx 10^{-31}$; fails |
| C12, the sector reader | met | 1 | Haar lines and uniform links: no state ($\rho_m$ 0.386 and 0.467) and UNSETTLED without the gate (zero share 0.67 and 0.49); photon: ZERO (share 1.0); photon with the quantum: TRAPPED, $W_{01} = 1$ (share 1.0) | a rule on the last read alone: 33 and 51 percent of the plasma reads give a nonzero sector, read TRAPPED; fails |
| C8, U(1) strong coupling | met | 1 | cold chains at β = 0.5: $\langle \cos f \rangle$ 0.24570 and 0.24574 at L = 6 and 8, against $u + 4u^5$ = 0.24585 | the sign of $\Delta S$ reversed: -0.24578; fails |
| C9, U(1) weak coupling | met | 1 | cold chains at β = 4: $1 - \langle \cos f \rangle$ 0.06468 at both sizes, against $1/(4\beta)$ = 0.0625 | the sign reversed: $\langle \cos f \rangle$ = -0.9312; fails |
| C10, U(1) phases | **not met** | 1 | β = 1.1 at L = 8: both hot chains TRAPPED, so the start rule is not met; β = 0.9: the start rule not met at L = 6, so PLASMA is withheld; β = 1.5 and $\kappa = 8$ met | fluxes without the branch at β = 0.9: $\rho_m = 0$, $\Lambda_1 \approx 10^{-31}$, not PLASMA; fails |
| C11, the CP³ null row | **not met** | 1 | L = 6: $R_{21}$ 0.9975 ± 0.0063 against the synthetic Haar 1.0861 ± 0.0219 (3.9σ); L = 8 met | the drift proposal: $\chi$ = 2.181 and 2.180; fails |

**C10, the failing checks.** The U(1) rows read as follows (the sub-words by the rules of §§ 5 and 6; per size, the state of the start rule):

| Row | Start Rule (L = 6, L = 8) | Charge, Flux | $\rho_m$ (6, 8) | $\Lambda_1$ (6, 8) | $R_{21}$ (6, 8) | Required | Met |
| --- | --- | --- | --- | --- | --- | --- | --- |
| β = 0.5 (printed) | met, met | PLASMA, FLAT | 0.3447, 0.3447 | 0.506, 0.497 | 1.011, 0.995 | none | |
| β = 0.9 | STARTS DISAGREE, met | withheld | 0.1946, 0.1946 | 0.46, 0.49 | 0.99, 1.00 | PLASMA | no |
| β = 1.1 | met, every hot chain TRAPPED | DILUTE, FLAT (cold chains at L = 8) | 0.0130, 0.0131 | 0.038, 0.039 | 0.983, 1.004 | DILUTE, FLAT, start rule met | no |
| β = 1.5 | met, met | DILUTE, FLAT | 0.00043, 0.00043 | 0.0017, 0.0017 | 0.991, 1.002 | DILUTE, FLAT, start rule met or hot chains TRAPPED | yes |
| β = 4 (printed) | met, STARTS DISAGREE | withheld | 0, 0.0012 (hot) and 0 (cold) | 0, 0.0002 | 0.99, 0.99 to 1.02 | none | |
| β = 1.5, $\kappa = 8$ | met, met | DILUTE, SCREENED | 0, 0 | 0, 0 | 2.324, 2.790 | DILUTE, SCREENED, start rule met or hot chains TRAPPED | yes |

At β = 1.1 and L = 8 the two hot chains held the sectors $W_{01} = 1$ and $W_{02} = -1$ in every read of the last half, the two cold chains the zero sector; the cold chains alone read DILUTE and FLAT, with $T_1(8)/T_1(6)$ = 0.979 ± 0.011. The rule of C10 at β = 1.1 asks the start rule met, and does not allow trapped hot chains. At β = 0.9 and L = 6 every comparison between the starts agrees, and the two cold chains differ in $T(\vec k_2)$, 3.412 ± 0.032 against 3.551 ± 0.031 (3.1σ); the start rule asks the chains of one start to agree by the same 3σ rule, so the size reads STARTS DISAGREE and its sub-words are withheld. At L = 8 alone the row reads $\rho_m$ = 0.1946, which would give PLASMA by "at either size"; the record keeps the stricter reading (§ 16), and C10 is not met under either reading because of β = 1.1. At β = 1.5 two of the four hot chains at each size ended TRAPPED and the start rule was met on the other two; one cold chain at L = 8 ended DRIFTING and is not among the compared chains.

**C11, the failing check.** On the null row the four chains at each size agree, and $\chi$ = 0.9997 ± 0.0003 at both sizes. The rule compares $\rho_m$, $R_{21}$ and $\Lambda_1$ with the synthetic Haar values of the selftest (C7, 400 fields at L = 6 and 200 at L = 8), with the two errors combined:

| Size | Quantity | Null Row | Synthetic Haar (C7) | Within 3σ |
| --- | --- | --- | --- | --- |
| L = 6 | $\rho_m$ | 0.385400 ± 0.000020 | 0.38525 ± 0.00028 | yes |
| L = 6 | $R_{21}$ | 0.9975 ± 0.0063 | 1.0861 ± 0.0219 | **no** (3.9σ) |
| L = 6 | $\Lambda_1$ | 0.4950 ± 0.0040 | 0.5214 ± 0.0190 | yes |
| L = 8 | $\rho_m$ | 0.385434 ± 0.000012 | 0.38481 ± 0.00024 | yes |
| L = 8 | $R_{21}$ | 1.0024 ± 0.0064 | 1.0258 ± 0.0563 | yes |
| L = 8 | $\Lambda_1$ | 0.4983 ± 0.0039 | 0.5125 ± 0.0254 | yes |

Printed outside the plan, never a word: independent draws of the same synthetic set at higher counts read $R_{21}$ of Haar lines at L = 6 as 0.9955 ± 0.0047 on 12000 fields (this record), and, as independent draws at the review of the record, 1.0003 ± 0.0041 on 20000 fields and 0.988 ± 0.0067 on 6000; the null row (0.9975 ± 0.0063) agrees with them, the spread of a 400-field estimate is about 0.027 (30 blocks of 400 of this record's draw) against the jackknife error 0.0219 printed for the reference, and the deviation that fails C11 sits in the 400-field reference draw, which lies 3.9σ from 1 with its own error.

![The controls C8 to C11 and the aligning row: the U(1) plaquette against its references, the charge density and the flux ratio of every U(1) chain (open marks: TRAPPED), the order of the null and aligning rows, and C11's comparison with the synthetic Haar values](../plots/m5_62_c_controls.png)

**No second try.** Between tries only a defect of the script may change (§ 4). None was found: the failing checks of C10 are reads of the chains by the rules as written, and the failing check of C11 is a comparison with a reference computed by C7 as written. The chains are not redrawn at a new try (the seed of a chain, § 2, does not depend on the try); the C11 reference is: the selftest draws C7's synthetic sets from a generator seeded with the try number, and the stage-0 read loads the selftest record of its own try. This record does not count a redraw with no defect of the script fixed as a try (§ 16, item 4), and no second try was run. By the rule of § 4, a control not met means no read from the instrument it guards: C11 guards the CP³ sampler, so no CP³ row of stages 1, 1b and 2 runs; C10 guards the charge and flux sub-words, and by itself makes the run word NOT READ (§ 6).

### 13. The rows

**Stage 0** ran in full: 60 U(1) chains, 16 CP³ chains, and the eight chains of the failing inputs of C8 to C11 (§ 16, item 7); every process ended with exit code 0, and every CP³ chain passed the comparison of its caches with the full recomputation.

| Row | L = 6 | L = 8 |
| --- | --- | --- |
| U(1) β = 0.5 | 4 EQUILIBRATED | 4 EQUILIBRATED |
| U(1) β = 0.9 | 4 EQUILIBRATED | 4 EQUILIBRATED |
| U(1) β = 1.1 | 3 EQUILIBRATED, 1 EQUILIBRATED TRAPPED (hot) | 2 EQUILIBRATED (cold), 2 EQUILIBRATED TRAPPED (hot) |
| U(1) β = 1.5 | 4 EQUILIBRATED, 2 EQUILIBRATED TRAPPED (hot) | 3 EQUILIBRATED, 2 EQUILIBRATED TRAPPED (hot), 1 DRIFTING (cold) |
| U(1) β = 4 | 3 EQUILIBRATED, 1 SHORT (hot), 1 EQUILIBRATED TRAPPED (hot), 1 DRIFTING TRAPPED (hot) | 4 EQUILIBRATED, 1 DRIFTING (hot), 1 DRIFTING TRAPPED (hot) |
| U(1) β = 1.5, $\kappa = 8$ | 6 EQUILIBRATED | 6 EQUILIBRATED |
| CP³ null row (C11) | 4 EQUILIBRATED | 4 EQUILIBRATED |
| CP³ aligning row | 4 EQUILIBRATED | 3 EQUILIBRATED, 1 EQUILIBRATED TRAPPED (hot) |

For two hot chains at β = 4 (L = 6 c5 and L = 8 c2, both DRIFTING TRAPPED) the automatic window of $\rho_m$ found no window of at least $6 \tau$ before half the series and stopped there, giving $\tau$ = 2222 and 2303; the numbers check's own window gives 1860 and 1873, and the end words do not change.

**Stages 1, 1b and 2.** The 384 chains of stage 1 are NOT RUN, by the rule of § 4 (C11 not met: C1 to C5 and C11 guard the CP³ sampler). C10, also not met, guards the charge and flux sub-words and withholds no row. No extension, replacement or refinement was generated. Every one of the 48 points reads NOT RUN with that rule; none is CUT, since neither the cap in counts nor the wall cap stopped anything. The updates spent: $2.74 \times 10^9$ CP³ site updates and $4.07 \times 10^{10}$ U(1) link updates, against the caps of $1.2 \times 10^{11}$ each.

![Cross-sections at $x_0 = 0$, $x_1 = 0$ on $16 \times 8^3$: the start of the hot chain c2 of the null row (a Haar field), the end of that chain, and the end of a cold chain of the aligning row; top, the overlap with the slice's leading direction; bottom, the flux $f_{23}$](../plots/m5_62_c_fields.png)

### 14. The words

**The points.** None was read: 48 of 48 read NOT RUN, by the rule of § 4 (C11 not met). No sub-word over the grid exists, so the grid plot of § 10 was not drawn (§ 16).

**The run word: NOT READ**, by the rule of § 6 (a control of C1 to C12 not met after its try cap). It carries "0 of 48 read"; point words: NOT RUN 48; no ladder point; no RESTRICTED SECTOR note. C10 not met is by itself enough for this word; C11 not met is what withholds the rows. Printed outside the plan: the null row agrees with the Haar value at high count, and the deviation that fails C11 sits in the 400-field reference draw (§ 12).

**Printed beside, never a word.** The aligning row ($\beta_f = \mu_m = 0$, $w = 20$, $c_0 = 1$), read by the point rules with the start rule met at both sizes: DILUTE, ORDERED and SCREENED, so it would read NOT COULOMB; on its cold chains alone $\chi$ = 173.20 at L = 6 and 408.87 at L = 8, $\chi(8)/\chi(6)$ = 2.3606 ± 0.0002 (512/216 = 2.370 for a uniform line), $\rho_m = 0$, $R_{21}$ 2.75 and 3.17. The step of the CP³ chains: 2.0 (clipped) with acceptance 1.0 on the null row, 0.093 with acceptance 0.50 on the aligning row.

### 15. The scores

**Nothing is scored** (§ 7): OW62-C1 (G3-6) is not scored, as the plan states (no row at half the spacing); OW62-C2, the plateau of $\chi$ across L = 6, 8 and 10, is a criterion printed beside candidates, and no point was read.

| # | Expectation | Confidence | Outcome |
| --- | --- | --- | --- |
| X1 | C1 to C12 met, each at its first try | 70 percent | wrong: C10 and C11 not met |
| X2 | no point of the grid reads COULOMB CANDIDATE | 75 percent | not scored (no point read) |
| X3 | every point at $\mu_m$ = 3.8 that reaches the sub-words reads DILUTE | 80 percent | not scored (no point reached the sub-words) |
| X4 | at $c_0$ = 0.5 and $\beta_f \ge 2$ the line reads ORDERED | 60 percent | not scored (no point read) |
| X5 | at least a quarter of the 48 points read STARTS DISAGREE, NOT EQUILIBRATED, FLUX TRAPPED or COULOMB ON COLD STARTS | 55 percent | not scored (no point read) |
| X6 | at least one U(1) row at β = 1.5 or 4 ends with a hot chain TRAPPED | 85 percent | right: seven hot chains, four at β = 1.5 and three at β = 4 |
| X7 | the aligning row reads ORDERED on its cold chains | 50 percent | right: $\chi(8)/\chi(6)$ = 2.3606 ± 0.0002 |
| X8 | the run word is NO WINDOW AMONG THE n POINTS READ, with n below 48 | 55 percent | wrong: the run word is NOT READ |

### 16. Deviations from the plan

1. **Readings of details the plan leaves silent** (none changes a threshold, a row or a rule): (a) $\eta$, "a standard complex Gaussian vector", has real and imaginary parts each of variance 1/2; (b) the sampler's caches hold the flux as the wrapped sum of the link phases, the form the plan states under (3), and its cube charges as integers from the plaquettes' branch integers; the full recomputation follows (2) and (3) literally, and the end of every chain compares the two; (c) a series of zero variance (for instance $\rho_m = 0$ on every sweep) has $\tau = 1/2$ and error 0; (d) the values of a set of chains: means averaged over the chains with error $\sqrt{\sum \sigma^2}/n$, each chain's error from its own autocorrelation time; $\chi$, $\Lambda_1$, $R_{21}$, $R_{31}$ and the connected $T$ by a jackknife that leaves out one of the 20 bins of one chain at a time (20 n estimates, each pooling every other bin of the set), which for a mean over chains equals the quadrature of the per-chain jackknife errors over the number of chains, within 2 percent (it is not a 20-bin jackknife that deletes bin j from every chain at once: on the C11 set at L = 6 that gives 0.0060, 0.0055 and 0.00038 for $R_{21}$, $\Lambda_1$ and $\chi$, against the printed 0.0063, 0.0040 and 0.00035; no verdict changes); ratios across sizes by propagation of the two errors; (e) "an error at most 0.10" of FLAT and SCREENED read as an absolute error on the ratio; (f) an extended chain would have been judged on all its measured sweeps (not exercised); (g) C7's phrase on $\rho_m$, "within 3σ of the selftest's own value": the reference is the density of an isolated cube with independent entries, from $10^6$ samples, which the lattice density of independent links or lines equals in expectation; (h) C12's sequences of 100 fields are read whole as the reads its rule sees; (i) in C1, 20 Haar and 20 near-ordered fields per lattice; (j) the start rule compares $T_1$ and $T_2$ as means of the per-read transverse part, and the sub-words read the connected $T$; (k) stage 0 was queued with the CP³ rows first (§ 5 orders stage 1 only); (l) C6's noisy line adds 0.5 times a complex Gaussian of variance 1 per real part, twice the variance of reading (a), which accounts for 2.311 against the plan-time 2.366 (the audit reads 2.305 with this noise and 2.357 with the sampler's); the control is met either way; (m) stage-0 chains that ended DRIFTING (β = 1.5 at L = 8, one cold chain; the β = 4 hot chains) were left out of the compared sets with no extension, since stage 1b extends stage-1 chains only.
2. **The stricter reading of C10 at β = 0.9.** The sub-words are read only where the start rule compared chains at both sizes; at L = 6 it was not met, so PLASMA is withheld, although $\rho_m$ = 0.195 at L = 8 would give it "at either size". C10 is not met under either reading.
3. **C11's reference.** The synthetic Haar value of $R_{21}$ at L = 6 from C7 (1.0861 ± 0.0219) lies 3.9σ from 1 with its own error (3.5σ from the 2000-field draw below). After the go, smoke draws of the same synthetic set with three other seeds gave 1.014, 0.988 and 1.019 (each ± 0.025), and 2000 fields gave 0.9996 ± 0.012. These draws were not part of the plan and no word uses them; the control was read against C7's value, as written.
4. **No second try of C10 and C11; a reading.** The plan allows "a try cap of three: between tries only a defect of the script may change" (§ 4). For C10 nothing changes at a new try: the chains are not redrawn. The C11 reference is redrawn at each try (C7's generator is seeded with the try number), so a second try with no change of the script would compare the same chains with a new reference. This record does not take such a redraw, with no defect of the script fixed, as a try. The other reading yields: with the try-2 seed, C7 gives $R_{21}$ = 0.9959 ± 0.0303 at L = 6 and 0.9930 ± 0.0478 at L = 8 (recomputed with the run's own functions, written only to a separate local check file), against which C11 would be met at both sizes ($\rho_m$ and $\Lambda_1$ also within 3σ), stage 1 would be allowed by § 4, and the run word would stay NOT READ by C10, which uses no draw. No second try was run; whether one is taken is the user's ruling.
5. **A crash of the stage-0 reader** (a dictionary built from a string) on its first call, before it wrote any read; fixed and rerun. The record of the stage-0 controls was then written a second time with added prints (per-start values, the failed agreements, each chain's values), with the same verdict code; both writes are try 1.
6. **The row file** `m5_62_c_rows.json` was written after the go and before any chain ran; the plan has it written before the go.
7. **The failing inputs of C8 to C11 ran as eight extra chains** at L = 6 (one cold and one hot each), with seeds by the rule of § 2 at $p$ = 990 to 993, outside the numbering of § 5; they count against the cap in counts. The failing input of C10 ("every row reads DILUTE") ran at β = 0.9 and L = 6 only, and was read as "not PLASMA" ($\rho_m = 0$, $\Lambda_1 \approx 10^{-31}$), not on every row.
8. **Smoke runs after the go**, never read for a word: on $4 \times 3^3$, three sweeps at the couplings of C1; on $8 \times 4^3$ (not a size of the rows), chains of 1600 sweeps with end words computed, at the couplings of stage-1 points 20 ($\mu_m$ = 2.6, $\beta_f$ = 1, $w$ = 1, $c_0$ = 0.25) and 15 ($\mu_m$ = 3.8, $\beta_f$ = 4, $w$ = 4, $c_0$ = 0.5) and of U(1) at β = 1.1, the one at point 20 also extended by 20000 sweeps, kept locally in the part's smoke folder; and, for the speed of the kernel, 200 sweeps of one Haar field on $12 \times 6^3$ at the couplings of points 36 and 15, a field that is not a start of any chain. No chain of stage 1 ran.
9. **The plots.** The grid plot of § 10 was not drawn (no point was read); a plot of field cross-sections, `m5_62_c_fields.png`, was added.
10. **A read of C11's chains before the control read.** While stage 0 was running, the four C11 chains at L = 6 were read in a smoke script (a check of the start-rule code), and C7's synthetic Haar set was redrawn with other seeds (item 3), before stage 0 ended and before the formal read of the controls. Nothing was changed as a result: no code, threshold, reference or queue.
11. **Corrected after review (2026-11-30).** These findings were corrected after an independent audit and a numbers check of 2026-11-30, both in fresh contexts. Changed: the lead paragraph; § 12 (the C10 table, the print beside C11, the paragraph on the second try); § 13 (the reason of the rows not run, the windows at β = 4); § 14; § 16 (items 1, 3, 4, 7, 8, 10 and this one); § 17. No control outcome, word or score changed, and no chain ran for the correction; the summary JSON was regenerated (the reason of each point, the rows files, the expectations not scored).

### 17. What this does not show

The plan's limits, stated before the run. (1) One lattice action, the post's, on an isotropic lattice; not the author's native coframe action, not its anisotropic lattice. (2) Two sizes, $12 \times 6^3$ and $16 \times 8^3$, and a third, $20 \times 10^3$, only for candidates; finite sizes give a trend, not a limit. (3) A finite grid of couplings: "no window in the scanned grid" is not "no Coulomb phase" of this action. (4) Static readers of a Euclidean ensemble: no photon pole, no dispersion, no real-time statement, and by the author's analysis no unitary reading of this action. (5) One lattice spacing; the author's G3-6 is not scored. (6) A screening mass below about 0.7 per spacing at L = 6 and 0.5 at L = 8 reads FLAT. (7) Local updates do not change flux sectors where charges are absent; the reading excludes trapped chains. (8) The thresholds of § 6 are the plan's.

In this run none of the limits was reached: no CP³ row of the grid ran, so the record says nothing about the asked action at any point of § 5, neither a window nor its absence. What ran is the instrument: the kernels, the readers and the toys passed their selftests; the U(1) control returned DILUTE and FLAT at β = 1.1 and 1.5 and DILUTE and SCREENED with $\kappa = 8$, but at β = 1.1 and L = 8 both hot chains held a flux quantum, which C10's rule at that coupling does not allow; and the null row returned $\chi$ = 1 and the plasma's charge density, with a flux ratio 3.9σ from the synthetic reference it is compared with.

Two limits of the instrument, as facts. Code paths that no control exercised: the extension of a chain, the generation of stages 1b and 2, CUT and CAPPED in the queue, FAILED, COULOMB ON COLD STARTS, RESTRICTED SECTOR, and the CP³ point word with extensions. The null row of C11 runs with every coupling zero and acceptance 1, so it exercises the proposal and the readers only; the Metropolis step on the four-dimensional lattice ran on the ungated aligning row, and on the toy lattices of C4 and C5.

Not computed (the plan's list, in full): run 2 (struck, B1); the author's native coframe action and its anisotropic lattice; rows at half the spacing (G3-6); a photon pole, a dispersion, loop operators, flux quantization tests and the flux-period test FQ-1 of capstone 4.9; a global move between flux sectors; the Villain form of the U(1) control; the auxiliary-link form of $\mathrm{CP}^{N-1}$ that capstone 4.9 points to; any number in physical units; any cell of the scorecard. Added by this run: every row of stages 1, 1b and 2.

### 18. Equation to code

All new code, in [`../scripts/`](../scripts/).

| Term | Function | File |
| --- | --- | --- |
| the lattice, its links, plaquettes (four links with signs) and cubes (six faces with signs) | `build_tables`, `lattice` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L47, L170 |
| (2), the overlap and the flux, literally | `overlap`, `plaq_flux` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L423, L437 |
| (3), the cube charge, literally | `cube_charge` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L454 |
| (4), the action from the field | `action_full` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L466 |
| the caches (link phase, $\lvert u \rvert^2$, branch integer, flux, $\cos f$, integer charge) | `init_caches` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L237 |
| the local change of (4): 8 links, 24 plaquettes, 32 cubes | `cp3_local` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L265 |
| the CP³ sweep and its Metropolis step | `cp3_sweep` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L314 |
| (5), the U(1) link update | `u1_link_update` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L366 |
| the U(1) fluxes and charges | `u1_flux` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L393 |
| the end-of-chain comparison of the caches | `cache_check` | [`m5_62_c_lattice.py`](../scripts/m5_62_c_lattice.py) L497 |
| (6), R1 | `order_read` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L53 |
| R2 | `charge_read` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L89 |
| (7) and (8), R3 | `static_ft`, `tl_per_read`, `tl_connected` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L94, L118, L128 |
| (10), R4, and the sector state | `sector_read`, `sector_state`, `sector_rule` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L110, L237, L709 |
| the errors ($\tau$ by automatic windowing, the jackknife) | `tau_int`, `series_stats`, `jackknife` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L145, L164, L188 |
| the end words of § 5 | `end_word`, `quarter_test` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L267, L174 |
| the start rule, the sub-words and the words of § 6 | `start_rule`, `subwords`, `point_word`, `summary` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L795, L846, L878, L1121 |
| C1 to C7 and C12; C8 to C11 | `selftest`; `c8_c11_stage0` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L741, L950 |
| one chain: starts, step rule, reads, checkpoint, stop flag, extension | `run` | [`m5_62_c_chain.py`](../scripts/m5_62_c_chain.py) L77 |
| the row file, the seeds, the queue, stages 1b and 2 | `write_rows`, `seed`, `gen_1b`, `gen_2` | [`m5_62_c_queue.py`](../scripts/m5_62_c_queue.py) L75, L44, L242, L264 |

### 19. The local arrays and how to regenerate them

Every command runs from the repository root with `python3 -I` and the thread variables set to 1; R is `openwave/xperiments/m5_liquid_crystal/research`.

| Arrays | Script And Mode | Command |
| --- | --- | --- |
| `R/data/m5_62_c_chains/<name>.npz` (the series of one chain: per sweep $\rho_m$ and its four orientations, $\langle \cos f \rangle$, $\Omega_t^2$ and $\Omega_t$, the acceptance; every 10 sweeps $\tilde B$ at the 12 images; every 100 sweeps the six $W$), gitignored | `m5_62_c_chain.py`, one chain of the row file | `python3 -I R/scripts/m5_62_c_chain.py <name>` (the 84 chains of stages 0 and 0f in `R/data/m5_62_c_rows.json`) |
| the checkpoints and end files of the chains (local, in the task's checkpoint folder) | the same | the same |
| `controls_selftest_try1.json`, `controls_stage0_try1.json` (local) | `m5_62_c_reads.py` | `python3 -I R/scripts/m5_62_c_reads.py --selftest --try 1`, then `--stage0 --try 1` after the chains |
| `R/data/m5_62_c_summary.json`, `R/plots/m5_62_c_controls.png`, `R/plots/m5_62_c_fields.png` (tracked) | `m5_62_c_reads.py`, the summary | `python3 -I R/scripts/m5_62_c_reads.py --summary` |
| `R/data/m5_62_c_rows.json` (tracked) | `m5_62_c_queue.py` | `python3 -I R/scripts/m5_62_c_queue.py --write-rows` |

The chains ran from the launcher of M5.62 under its ceiling of 12 single-threaded processes, two of them part C's share.

## AMENDMENT OF 2026-11-30: two control rules, accepted by the author, written before any rerun

**Why.** Stage 0 ended with C10 and C11 not met at their first try (§ 12), so no row of the grid ran. The interim post of 2026-11-30 put the two rules to the author with a default; the author answered the same day at 20:17 UTC ([discussioncomment-20036120](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20036120); [thread record](m5_32_convo.md)): "Your amendment is fine with us: C10 allows trapped hot starts at β = 1.1 and reads PLASMA at 0.9 at either size, and C11 takes a 20 000-field reference at a fixed seed. Please make it public and dated before the rerun." On the order: "the static grid stands. Put it after the barrier (question 4) if time is short." This section is that amendment. It departs from the author's "It stands as written" of 2026-11-29 in the three sentences below and in nothing else.

**The amended rules.** They replace the matching sentences of the rows C10 and C11 of § 4; every other row, threshold and rule of §§ 1 to 11 stands.

| Rule | As Written In § 4 | As Amended |
| --- | --- | --- |
| C10 at β = 1.1 | DILUTE and FLAT with the start rule met | DILUTE and FLAT, with the start rule met or every hot chain TRAPPED (then read on the cold chains), the form the row has at β = 1.5 |
| C10 at β = 0.9 | PLASMA (read in § 12 with the stricter reading: at both sizes, each with its start rule met) | PLASMA at either size whose start rule is met, as the sentence of § 6 says; a size whose starts disagree withholds its own sub-words and no more |
| C11, the reference | the synthetic Haar values of C7 at that size (400 fields at L = 6, 200 at L = 8, drawn at each try) | the values of $\rho_m$, $R_{21}$ and $\Lambda_1$ on 20000 independent Haar fields per size, drawn once with the generator seed 20261130, the same at every try; each value is the estimate on all fields, and its error the standard deviation of the 40 block estimates (500 fields each) over $\sqrt{40}$; the 3σ comparison with the two errors combined is unchanged |

**What the rerun is.** A second try of the stage-0 read of C8 to C11 under the amended rules. No chain of stage 0 is run again: their seeds do not depend on the try, and their stored series are read as they are. The selftests C1 to C7 and C12 stand at their record of try 1. If C8 to C11 are then met, stage 1 is queued by the rows file of record, and stages 1b and 2 follow by §§ 5 and 11. The counts spent in stage 0 stay counted against the caps of § 11; the wall cap is that of the task that runs the rerun.

**Not blind.** This amendment was written with the stage-0 chains and their reads known, and with draws of the reference at high counts already seen (§ 12): under the amended rules the stored chains are expected to meet C10 and C11. The amended controls therefore say less than controls fixed before the run: they say that the stored chains are consistent with the amended rules, which were chosen after seeing them. The reads of the grid stay blind: no chain of stage 1 ran before this section was written.

**What it does not change.** The action, the grid of 48 points, the sizes, the start rule, the end rules, the words of § 6, what § 7 scores, the cut order, and the limits of § 17, among them that the null row of C11 exercises the proposal and the readers only.


## FINDINGS OF THE RERUN UNDER THE AMENDMENT (2026-11-30)

> What the rerun holds. Under the amended rules, the second try of the stage-0 read met C8 to C11 on the stored chains, with no chain run again; the selftests stand at try 1. Stage 1 then ran in full: 384 chains, two replacement hot chains and eleven extensions, every CP³ cache check passed, nothing was cut. Of the 48 points, **40 read NOT COULOMB**, 4 NOT EQUILIBRATED and 4 STARTS DISAGREE; no point read COULOMB CANDIDATE, COULOMB ON COLD STARTS, FLUX TRAPPED or no label, so stage 2 generated nothing. Every point read reads DILUTE, ORDERED and SCREENED; the four NOT EQUILIBRATED points withhold their sub-words. **The run word is NO WINDOW AMONG THE 40 POINTS READ** (40 of 48 read). Nothing is scored (§ 7).

All numbers below are read from [`m5_62_c_summary_rerun.json`](../data/m5_62_c_summary_rerun.json), written by `m5_62_c_reads.py --summary --rerun`; the first run's summary, [`m5_62_c_summary.json`](../data/m5_62_c_summary.json), keeps the outcome of try 1 unchanged. The amendment above is the plan's change of two control rules, accepted by the author; the grid, the isotropic lattice, the five quantities of the start rule and the bands of § 6 stay the plan's choices.

### 20. The controls at try 2, under the amended rules

| Control | Result | Tries | Deciding Numbers |
| --- | --- | --- | --- |
| C1 to C7, C12 | met | 1 | the record of try 1 (§ 12), unchanged |
| C8 | met | 2 | the same chains and numbers as try 1: 0.24570 and 0.24574 against 0.24585 |
| C9 | met | 2 | the same: $1 - \langle \cos f \rangle$ = 0.06468 against 0.0625; its failing-input chain ended DRIFTING, and its $\langle \cos f \rangle$ of -0.9312 is read as it stands |
| C10 | met | 2 | β = 0.9: PLASMA at L = 8, whose start rule is met ($\rho_m$ = 0.1946, $\Lambda_1$ = 0.49); L = 6 (STARTS DISAGREE) withholds its own sub-words. β = 1.1: start rule met at L = 6, every hot chain TRAPPED at L = 8, the cold chains read DILUTE and FLAT ($\rho_m$ 0.0130 and 0.0131, $\Lambda_1$ 0.038 and 0.039, $R_{21}$ 0.983 and 1.004, $T_1(8)/T_1(6)$ = 0.979 ± 0.011). β = 1.5 and $\kappa = 8$ as at try 1 (at $\kappa = 8$ the stored $\rho_m$ is 0 at L = 6 and $6.1 \times 10^{-9}$ at L = 8, printed 0 in § 12) |
| C11 | met | 2 | against the fixed reference (table below); $\chi$ = 0.9997 ± 0.0003 at both sizes, the start rule met at both |

The failing inputs of C8 to C11 are those of try 1 (§ 12), each read again under the amended rules: each still fails.

**The fixed reference of C11** (20000 independent Haar fields per size, generator seed 20261130; the error is the standard deviation of 40 block estimates of 500 fields over $\sqrt{40}$):

| Size | Quantity | Null Row | Reference | Distance |
| --- | --- | --- | --- | --- |
| L = 6 | $\rho_m$ | 0.385400 ± 0.000020 | 0.385353 ± 0.000038 | 1.1σ |
| L = 6 | $R_{21}$ | 0.9975 ± 0.0063 | 1.0069 ± 0.0039 | 1.3σ |
| L = 6 | $\Lambda_1$ | 0.4950 ± 0.0040 | 0.5033 ± 0.0028 | 1.7σ |
| L = 8 | $\rho_m$ | 0.385434 ± 0.000012 | 0.385422 ± 0.000025 | 0.4σ |
| L = 8 | $R_{21}$ | 1.0024 ± 0.0064 | 1.0052 ± 0.0040 | 0.4σ |
| L = 8 | $\Lambda_1$ | 0.4983 ± 0.0039 | 0.5024 ± 0.0030 | 0.8σ |

**The check of the reference code**, run before its use (a check of this rerun, not a control of the plan): (a) $\rho_m$ within 3σ of the isolated-cube density of Haar sites, 0.38544 ± 0.00050 ($10^6$ cubes): met at both sizes; (b) the printed block error within a factor 1.5 of a 20-bin jackknife error of the same estimate: the ratios are 0.99, 0.99, 0.93 at L = 6 and 0.85, 0.81, 0.89 at L = 8 for $\rho_m$, $R_{21}$ and $\Lambda_1$: met. Its failing input, the same reference drawn with fluxes without the branch (2000 fields per size): $\rho_m = 0$ at both sizes, so (a) fails.

![The controls at try 2: C8 and C9, the charge density and the flux ratio of every U(1) chain (open marks: TRAPPED), the order of the null and aligning rows, and C11's comparison with the fixed reference](../plots/m5_62_c_controls_rerun.png)

### 21. The rows

**Stage 0**: the 84 chains of § 13, read as stored; none ran again.

**Stage 1 and 1b**: all 384 chains ran, two replacement hot chains (point 30 at L = 8, where both hot chains ended TRAPPED) and eleven extensions of 20000 measured sweeps. Every process ended with exit code 0, and every chain passed the comparison of its caches with the full recomputation.

| End (After Any Extension) | Chains |
| --- | --- |
| EQUILIBRATED | 357, and 4 more after an extension |
| EQUILIBRATED TRAPPED (hot) | 18, and 2 more after an extension |
| DRIFTING (hot, after an extension) | 4: point 2 L = 8 c2, point 10 L = 8 c3, point 12 L = 8 c2, point 14 L = 6 c3 |
| DRIFTING TRAPPED (hot, after an extension) | 1: point 30 L = 8 c5 (a replacement) |
| CAPPED, NOT RUN, FAILED | none |

Twenty-one hot chains ended TRAPPED, each in one nonzero sector in every read of the last half of its measured sweeps; no cold chain ended TRAPPED. The four DRIFTING chains that are not TRAPPED carry charges from their hot start: $\rho_m$ from $3 \times 10^{-4}$ to $9 \times 10^{-4}$ in the first quarter of their 40000 measured sweeps and zero in the last, with $\Omega^2$, $T(\vec k_1)$ or $T(\vec k_2)$ moving with it.

**Stage 2**: generated nothing. No point reads COULOMB CANDIDATE or COULOMB ON COLD STARTS (stage 2 (a) and (d)), and no triple $(\beta_f, w, c_0)$ holds a point reading COULOMB CANDIDATE, COULOMB ON COLD STARTS, FLUX TRAPPED or no label (stage 2 (b)).

**Counts**: $6.69 \times 10^{10}$ CP³ site updates (stage 0 included) and $4.07 \times 10^{10}$ U(1) link updates, against the caps of $1.2 \times 10^{11}$ each; nothing was cut by a cap. The step of the stage-1 chains froze between 0.116 and 0.329, with acceptances from 0.498 to 0.508 in the measured sweeps.

![Cross-sections at $x_0 = 0$, $x_1 = 0$ on $16 \times 8^3$: the start of a hot chain of the null row, its end, the end of a cold chain of the aligning row, and the ends of hot chains at points 0 (NOT COULOMB), 2 (NOT EQUILIBRATED) and 4 (STARTS DISAGREE); top, the overlap with the slice's leading direction; bottom, the flux $f_{23}$](../plots/m5_62_c_fields_rerun.png)

### 22. The words

**The points.** NOT COULOMB 40; NOT EQUILIBRATED 4 (points 2, 10, 12 and 14, each with one DRIFTING chain of § 21); STARTS DISAGREE 4 (points 4, 24, 27 and 33, each at L = 8 only):

| Point | $(\mu_m, \beta_f, w, c_0)$ | The Comparison That Fails (L = 8) |
| --- | --- | --- |
| 4 | (3.8, 1, 1, 0.25) | $\chi$, hot 80.856 ± 0.032 against cold 80.983 ± 0.027 (3.04σ) |
| 24 | (2.6, 2, 1, 0.25) | $T_1$, hot 0.1052 ± 0.0010 against cold 0.1093 ± 0.0008 (3.13σ) |
| 27 | (2.6, 2, 4, 0.5) | $T_2$, hot 0.2053 ± 0.0014 against cold 0.1991 ± 0.0013 (3.25σ) |
| 33 | (1.4, 0.5, 1, 0.5) | $\chi$ between the two cold chains, 70.05 ± 0.05 and 69.81 ± 0.05 (3.59σ) |

Every point whose sub-words were read, the 40 NOT COULOMB, reads **DILUTE, ORDERED and SCREENED**. The four NOT EQUILIBRATED points withhold their sub-words (§ 24, item 12); computed on their equilibrated chains and printed beside, never read, those also fall in DILUTE, ORDERED and SCREENED. The ranges over the 40 points read and the 4 printed beside:

| Read | L = 6 | L = 8 |
| --- | --- | --- |
| $\rho_m$ | 0 to $3.4 \times 10^{-5}$ | 0 to $3.4 \times 10^{-5}$ |
| $\Lambda_1$ | $10^{-31}$ to $3.8 \times 10^{-4}$ | $10^{-31}$ to $5.4 \times 10^{-4}$ |
| $\chi$ | 19.7 to 70.9 | 43.7 to 164.8 |
| $R_{21}$ | 1.90 to 2.54 | 2.28 to 2.95 |
| $R_{31}$ (printed) | 1.55 to 1.84 | 1.63 to 1.88 |

with $\chi(8)/\chi(6)$ from 2.213 to 2.327 (512/216 = 2.370 for a uniform line; ORDERED needs at least 2.0) and $T_1(8)/T_1(6)$ from 0.63 to 0.70. The largest error of a ratio is 0.002 for $\chi(8)/\chi(6)$ and 0.028 for $R_{21}$, inside the precision of § 6. $\rho_m$ agrees between the starts at every size (the post's criterion, printed: AGREE at all 96 point sizes). The largest restricted-sector weight is $8.3 \times 10^{-14}$, so no point carries the note RESTRICTED SECTOR.

![The word of each stage-1 point over the grid, with its sub-words, $\rho_m$ and $R_{21}$ at L = 6 and 8, and $\chi(8)/\chi(6)$; at the four NOT EQUILIBRATED points the sub-words are withheld and the values shown, marked [beside], are printed beside](../plots/m5_62_c_grid.png)

**The run word: NO WINDOW AMONG THE 40 POINTS READ**, by § 6: no point reads COULOMB CANDIDATE or COULOMB ON COLD STARTS, and 40 of the 48 read NOT COULOMB. Counts: NOT COULOMB 40, NOT EQUILIBRATED 4, STARTS DISAGREE 4; no ladder point; no RESTRICTED SECTOR note. No point has rows at L = 10, so the criterion of OW62-C2 is printed nowhere.

### 23. The scores

**Nothing is scored** (§ 7), as in § 15. The expectations of § 8 are scored under one rule: **wrong** when the event of the Contradicted By column occurred; **right** when the expectation's sentence holds on every point it names; otherwise **not contradicted**, with the counts. The record is the one after the rerun (the selftests at try 1, the stage-0 controls at try 2 under the amended rules, the grid as read in the rerun); X1, which asks for the first try, is scored on the first try.

| # | Expectation | Confidence | Outcome |
| --- | --- | --- | --- |
| X1 | C1 to C12 met, each at its first try | 70 percent | wrong: C10 and C11 were met only at try 2, under the amended rules |
| X2 | no point of the grid reads COULOMB CANDIDATE | 75 percent | right: none of the 48 |
| X3 | every point at $\mu_m$ = 3.8 that reaches the sub-words reads DILUTE | 80 percent | wrong: the column's event, a withheld charge sub-word at $\mu_m$ = 3.8, occurred at point 4 (STARTS DISAGREE) and at points 2, 10, 12 and 14 (NOT EQUILIBRATED, item 12 of § 24); the 11 points read there are DILUTE, and no point is PLASMA |
| X4 | at $c_0$ = 0.5 and $\beta_f \ge 2$ the line reads ORDERED | 60 percent | not contradicted: 11 of the 12 points read ORDERED, none DISORDERED; point 27 reads STARTS DISAGREE, its sub-words withheld |
| X5 | at least a quarter of the 48 points read STARTS DISAGREE, NOT EQUILIBRATED, FLUX TRAPPED or COULOMB ON COLD STARTS | 55 percent | wrong: 8 |
| X6 | at least one U(1) row at β = 1.5 or 4 ends with a hot chain TRAPPED | 85 percent | right: seven hot chains (§ 15, unchanged) |
| X7 | the aligning row reads ORDERED on its cold chains | 50 percent | right: $\chi(8)/\chi(6)$ = 2.3606 ± 0.0002 (§ 14, unchanged) |
| X8 | the run word is NO WINDOW AMONG THE n POINTS READ, with n below 48 | 55 percent | right: n = 40 |

Against the first writing of this section, two scores changed under the one rule: X3 from right to wrong, X4 from right to not contradicted.

### 24. Deviations of the rerun

1. **The generator of the reference.** "drawn once with the generator seed 20261130" is read as one NumPy generator seeded 20261130, drawing the 20000 fields at L = 6 first and then the 20000 at L = 8.
2. **The check of the reference code** is the rerun's, not the plan's: the bound of 3σ against the isolated cube and the factor 1.5 between the block error and the jackknife error are its choices; its failing input used 2000 fields per size with the seed 20261131.
3. **The amended read is a flag on the stage-0 reader** whose default keeps the rules of § 4. Run with the default into a separate local file, it reproduced the record of try 1 exactly; the record of try 1 was not written over, and try 2 was written beside it.
4. **PLASMA at either size whose start rule is met** is read as $\rho_m \ge 0.10$ or $\Lambda_1 \ge 0.25$ on the chains that size's start rule compared.
5. **An extended chain is judged on all its 40000 measured sweeps** (reading (f) of § 16, exercised here). The four NOT EQUILIBRATED points rest on it: in each, one hot chain carried charges from its start through the first quarter of its measured sweeps (§ 21). A reading on the extension alone was not taken.
6. **Extensions and replacements were queued by a local loop** that ran the generator of stage 1b at intervals while stage 1 ran; their launcher names sort after every stage-1 name, so none started before the last stage-1 chain had started.
7. **The read of the stage-1 words by `m5_62_c_queue.py --words`** ran outside the launcher, against the run's rule that a long read goes through it; the stage-2 generation, the summary and every later read ran on the launcher.
8. **A trial summary of the rerun** was written on partial data while stage 1 ran (a check of the code; written over by the final summary, never read for a word); after it, the labels of the grid plot were shortened.
9. **The summary of the first run was regenerated once** after the ledger of queued counts held stage 1 (its "queued" counts would have changed); the JSON was restored byte for byte, and the call also redrew `m5_62_c_controls.png` and `m5_62_c_fields.png` from the records of try 1 with the same code.
10. **Smoke runs of the reference code** on $8 \times 4^3$ (not a size of the rows), outputs never read for a word.
11. **Line numbers.** § 18 points at `m5_62_c_reads.py` as it stood before the rerun's additions (`summary` has moved from L1121 to L1147); § 18 is left as written, and the rows of § 26 carry the lines of the rerun.

12. **The sub-words of a NOT EQUILIBRATED point; a reading.** The plan holds three sentences on it: "The chains compared are, for each start, its EQUILIBRATED chains that are not TRAPPED" (§ 5); a point reads NOT EQUILIBRATED when "a compared chain ended DRIFTING, SHORT or FAILED after its extension" (§ 6); and each sub-word "needs every chain it reads EQUILIBRATED (after its extension) and the precision stated; else that sub-word is withheld" (§ 6). The code counts a drifting chain as compared for the point word and not for the sub-words. By the plan's rule for such cases (the word withheld rather than given), the sub-words of points 2, 10, 12 and 14 are withheld; their values on the equilibrated chains are printed beside, marked so in the summary and the grid plot. The rival reading, the sub-words read on the equilibrated chains: all four fall in DILUTE, ORDERED and SCREENED, and no word changes.
13. **Point 30; a reading.** The replacement chain c5 at L = 8 ended DRIFTING TRAPPED after its extension. Since § 5 leaves TRAPPED chains out of the compared set, it is not counted for NOT EQUILIBRATED, and point 30 reads NOT COULOMB. What drifts is $L_\parallel(\vec k_1)$ alone, at the size of round-off ($6.4 \times 10^{-32}$ in the first quarter against $6.9 \times 10^{-32}$ in the last). The rival reading, a TRAPPED chain counted as compared: point 30 reads NOT EQUILIBRATED, and 39 points are read.
14. **Rival readings, recomputed from the stored series** (a local check run on the launcher after the review; no chain ran). (a) The extended chains judged on their extension alone (item 5): all four drifting chains read EQUILIBRATED, and points 2, 10, 12 and 14 read NOT COULOMB (DILUTE, ORDERED and SCREENED), so 44 points are read. (b) The margins of STARTS DISAGREE: 3.04σ in $\chi$ at point 4, 3.13σ in $T_1$ at point 24, 3.25σ in $T_2$ at point 27, and 3.59σ in $\chi$ between the two cold chains at point 33; with a jackknife that deletes the same bin from every chain at once, $\chi$ at point 4 differs by 2.80σ (the other comparisons of that point were not recomputed under it). Over the readings recomputed, the count of points read runs from 39 to 44, and none of them gives a candidate, a ladder point or a row of stage 2.
15. **The order of stage 1b.** The two replacements of point 30 started before the extensions of points 2, 8, 10, 12, 14 and 26 (their launcher names sort first), against "in the order of the row file" of § 5; nothing was cut, so no outcome depends on it.
16. **Corrected after review (2026-11-30).** §§ 20 to 27 were corrected after an independent audit and a numbers check of the rerun's record, both in fresh contexts, which re-derived every end word, point word, count, range and control read with their own readers. Changed: the lead paragraph; § 20 (C9's failing chain, $\rho_m$ at $\kappa = 8$); § 22 (the withheld sub-words of the NOT EQUILIBRATED points, the margins, point 33's errors, the grid plot); § 23 (one scoring rule; X3 and X4 re-scored); § 24 (items 6 and 7, and items 12 to 16); § 25. No point word, run word or control outcome changed, and no chain ran; the summary of the rerun and its grid plot were regenerated.

### 25. What this does not show

**Not blind** (carried from the amendment). The amendment was written with the stage-0 chains and their reads known, and with draws of the reference at high counts already seen: under the amended rules the stored chains were expected to meet C10 and C11. The amended controls therefore say less than controls fixed before the run: they say that the stored chains are consistent with the amended rules, which were chosen after seeing them. The reads of the grid stay blind: no chain of stage 1 ran before the amendment was written. Before it, smoke chains had run at the couplings of grid points 20 and 15 on $8 \times 4^3$, a smaller lattice, with end words computed (§ 16, item 8).

The plan's limits (§ 17, carried). (1) One lattice action, the post's, on an isotropic lattice; not the author's native coframe action, not its anisotropic lattice. (2) Two sizes, $12 \times 6^3$ and $16 \times 8^3$; no point read a candidate, so no row at $20 \times 10^3$ ran; finite sizes give a trend, not a limit. (3) A finite grid of couplings: "no window among the 40 points read" is not "no Coulomb phase" of this action, and it says nothing of the 8 points that read STARTS DISAGREE or NOT EQUILIBRATED, nor of couplings off the grid. (4) Static readers of a Euclidean ensemble: no photon pole, no dispersion, no real-time statement, and by the author's analysis no unitary reading of this action. (5) One lattice spacing; the author's G3-6 is not scored. (6) A screening mass below about 0.7 per spacing at L = 6 and 0.5 at L = 8 reads FLAT. (7) Local updates do not change flux sectors where charges are absent; the reading excludes trapped chains, here 21 hot chains of stages 1 and 1b (one of them a replacement). (8) The thresholds of § 6 are the plan's. And the two limits of the instrument of § 17: COULOMB ON COLD STARTS, RESTRICTED SECTOR, CUT, CAPPED and FAILED were not exercised in this rerun either, and stage 2 generated nothing, so its code ran on an empty list; the null row of C11 exercises the proposal and the readers only; the aligning row has $\beta_f = \mu_m = 0$, so the plaquette and cube terms never entered a four-dimensional Metropolis step on any control, only on the toy lattices of C4 and C5 and in the 386 chains of stages 1 and 1b.

Not computed: the plan's list of § 17, in full; and stage 2, which its rule left empty.

### 26. Equation to code: the new code of the rerun

| Term | Function | File |
| --- | --- | --- |
| the fixed reference of C11: 20000 Haar fields per size, seed 20261130, 40 blocks | `haar_reference`, `build_reference` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L1527, L1573 |
| the check of the reference (isolated cube, block against jackknife error) | `reference_check` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L1558 |
| the amended rules of C10 (β = 1.1 in the form of 1.5; PLASMA at either size whose start rule is met) and of C11 (the fixed reference) | `c8_c11_stage0` with `amended=True` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L955, L1005, L1047 |
| the summary of the rerun and the grid plot | `summary` with `rerun=True`, `grid_plot` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L1147, L1341 |
| the withheld sub-words of a NOT EQUILIBRATED point, printed beside (§ 24, item 12) | `point_word` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L943 |
| the one scoring rule of the expectations (§ 23) | `rerun_scores` | [`m5_62_c_reads.py`](../scripts/m5_62_c_reads.py) L1271 |
| stages 1b and 2, exercised here for the first time | `complete_point`, `gen_1b`, `gen_2` | [`m5_62_c_queue.py`](../scripts/m5_62_c_queue.py) L208, L242, L264 |

### 27. The local arrays of the rerun and how to regenerate them

Every command runs from the repository root with `python3 -I` and the thread variables set to 1; R is `openwave/xperiments/m5_liquid_crystal/research`.

| Arrays | Script And Mode | Command |
| --- | --- | --- |
| the fixed reference `c11_reference_20261130.json` (local) | `m5_62_c_reads.py`, the reference | `python3 -I R/scripts/m5_62_c_reads.py --reference` |
| `controls_stage0_try2.json` (local) | `m5_62_c_reads.py`, the stage-0 read under the amended rules | `python3 -I R/scripts/m5_62_c_reads.py --stage0 --try 2 --amended` |
| `R/data/m5_62_c_chains/1_*.npz` (the series of the 386 chains of stages 1 and 1b), gitignored | `m5_62_c_chain.py`, one chain; an extension continues from the chain's checkpoint | `python3 -I R/scripts/m5_62_c_chain.py <name>`, then `--extend` for the eleven extended chains (the extensions listed in the local ledger `queued_ledger.json`); rows in `R/data/m5_62_c_rows.json` and `R/data/m5_62_c_rows_generated.json` |
| `R/data/m5_62_c_rows_generated.json` (tracked: the two replacement chains) | `m5_62_c_queue.py`, stage 1b | `python3 -I R/scripts/m5_62_c_queue.py --gen-1b`, repeated until every point is complete |
| `R/data/m5_62_c_summary_rerun.json`, `R/plots/m5_62_c_grid.png`, `R/plots/m5_62_c_controls_rerun.png`, `R/plots/m5_62_c_fields_rerun.png` (tracked) | `m5_62_c_reads.py`, the summary of the rerun | `python3 -I R/scripts/m5_62_c_reads.py --summary --rerun` |

The chains ran from the launcher of M5.62 under its ceiling of 12 single-threaded processes; part C held its share of two and, while other parts left slots unused, up to ten.
