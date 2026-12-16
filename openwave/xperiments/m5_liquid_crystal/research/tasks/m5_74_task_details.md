# M5.74: the kicked relaxation at 3/2, where the ½ line goes along its negative direction

> Opened 2026-12-14 (UTC) on the author's answer to the results of [M5.73](m5_73_task_details.md) ([discussioncomment-20379836](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20379836)): "Agreed: the positive-norm pair-to-director vector at coupling 0.051, δ = 0.03, ε = δ/10 (value −5.680709). Please also run the opposite sign of the kick, and report the endpoint's spectator split, which axis it picks, and the energy drop." Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md). It follows [M5.70](m5_70_task_details.md), whose supplementary read found the negative values ([findings](m5_70_hessian_findings.md)), and M5.73, whose checks they survived ([findings](m5_73_findings.md)).

**Status: planned and staged on 2026-12-14 (UTC), audited once and revised; the author answered the plan's questions on 2026-12-15 (UTC), the defaults standing; amended once on 2026-12-15 (UTC), before the scripts were frozen (§ 14, with a correction in § 15); run the same day ([findings](m5_74_findings.md)).** The TASK PLANNING below fixed the grid, the carry, the kicks, the relaxation, the readouts, the words, the controls and the budget before any kicked state existed. The plan went to the author in the post of 2026-12-15 (UTC), and the answer of the same day is recorded in [its own section](#the-authors-answers-of-2026-12-15-utc); the run followed the user's go.

## The task

Start from the stored ½ line of M5.70 at the key the author names (coupling 0.051, δ = 0.03, ε = δ/10), displace it along the stored vector of positive kinetic norm at the half-integer number 3/2 (value −5.680709, a pair-to-director vector), with both signs of the displacement, and relax the energy. Report where each relaxation ends: the energy drop, the split of the two spectator axes at the endpoint, and which axis the endpoint picks.

## The author's expectation, stated before any plan

"So I would pre-register an expectation for your kick: the 3/2 kick lowers the energy, and the endpoint splits the spectator pair, with the two signs of the kick (or the two spectator choices) reaching mirror-equivalent endpoints of equal energy. If your endpoint differs, that is the more interesting outcome."

The author adds that a calculation on the author's side (in a release candidate of the review, not read on OpenWave) found that "the core escapes into a split of the two spectator axes, and the pair-spectator amplitude then decays back to ~10⁻⁶. The two spectator axes are equivalent, and the action selects neither." These sentences are recorded as the author's statements, evidence and not resolution; the plan fixes its own words before any run and does not tune a method toward them.

## The author's reading of the trend at zero coupling, with two tests

The expression that described the zero-coupling values of M5.73 was rewritten by the author as

```math
-\frac{(2\nu - 1)^2}{8 \nu^2} = -\frac{1}{2} \left( \frac{\ell}{\nu} \right)^2 , \qquad \ell = \nu - \frac{1}{2}
```

with the reading: "It does not depend on the radius. So it looks like pure angular algebra of the quartic on that background, with no radial balance: the quartic-only action has no quadratic gradient term to supply one. This is a hint, not a derivation. A separable ansatz at zero coupling should show whether it is exact in the continuum." A second test named by the author: whether a quadratic term acting only on the minor block removes the zero-coupling trend. Both are candidates for this task's plan, or for a short task of their own; the plan decides and says why (§ 9: a short task of their own).

## A read the author names as separate

"Your rows have no quadratic term, so the kinetic operator of record comes from the time-space commutators and depends on the gradients. Its sign on the lowest two vectors, on one stored background, would settle the dynamics. It is not needed for the kick, since the positive-norm vector is already negative." The plan states whether this read is taken here or left out, with the reason (§ 9: left out, filed with the two tests).

## TASK PLANNING (2026-12-14; staged: the words are fixed before any kick)

This section governs the run. Its object is the ½ line of key H-2 of M5.70's Hessian read (reading A2, $`K_\lambda / \sqrt{\kappa H}`$ = 0.051, δ = 0.03, ε = δ/10, the wall 8) and its two stored vectors at ν = 3/2: the pair-to-director vector the author named and the pair-to-time vector beside it. The record of M5.70 (NOT READ at every unit) and the findings of M5.73 are not changed by this task. The author's answers are evidence, not resolution. Equations (E1) to (E7), the controls C-1 to C-10 and the probes P1 to P8 are this plan's; equation numbers below 30 name the task page and amendment 2 of [M5.70](m5_70_task_details.md), and (K2) names the kinetic form of [M5.73](m5_73_task_details.md) § 4. The resolutions are named by the read's radial grid and the number of angles: A24, B24, A48.

**Audits.** The plan was audited once in a fresh context: 1 blocker, 6 major and 5 minor findings, each checked on a toy or in symbols and folded. The blocker: the comparison of the two signs of the kick was decided before the run, because a turn of 120° in space with a third of a turn of the pair plane maps the 3/2 harmonic onto its negative, besides the flip of the director axis; its fix: the two signs became a control of the code (C-6), and the comparison that carries a word is the author's other clause, the two spectator choices, with a kick along the stored pair-to-time vector (§§ 3, 6). The major findings: the axis readout followed from the flip of the time axis (now the sector each descent stays in, with the count over all entries, § 5); the words DOES NOT FALL and RETURNS TO THE LINE could not be reached by the record kicks, and the driver's exact steps carry no energy test (both stated, a flag added, § 4); the decoupling was claimed beyond what was shown (now a narrower statement and a conjecture, (E5), on which nothing rests); sixteen angles did not hold the kick's harmonic family at order-one size (now 24 and 48, chosen on a toy that carries it, P7); instruments without a control (C-7 to C-10); the agreement across resolutions without bars (§ 6). The minor ones: the author's value and the grids that run (§ 2), a per-entry bar on the local Hessian (C-3), what the vector's carry check tests (§ 2), the largest deviation in the split's rule (§ 6), and the sizes and memory (§ 8). A recheck of the revision found 2 major and 3 minor new findings, all folded. The major ones: the control of the two signs asked a bit-level match under the turn by $`2\pi/3`$, which is not exact to the bit, and voided every word on a miss that could be a branch of the descent; its fix: the code control keeps the director flip at the bit level on runs without the common perturbation, and every comparison under the turn is a print (C-6, with a toy, P9); and the word on the two spectator choices read EQUAL on poorly resolved drops; both words now need FALLS and a resolved drop for both kicks. The minor ones: the angular flag reads the top members of the kicks' own family, with a toy of a displaced core (P10); C-7 in the size; the bars across resolutions stated as absolute or relative; and what C-7 does not exercise of the driver, stated with the guards of the record (§ 4). A last check found one major and two minor points, folded: the common perturbation became one field of the continuum on every resolution with a second seed as a print, after the toy P9 showed a descent moved by order one from round-off (§§ 3, 6, 12); a sentence on the turn that held by construction was removed; and the limit of the angular flag for a displaced core was stated (§§ 4, 13).

**Scope.**

| Part | In This Task | Not In This Task |
| --- | --- | --- |
| object | key H-2's continued line on the read's radial grids A and B (stored, read only); its pair-to-director and pair-to-time vectors at ν = 3/2, recomputed by the read's code; the + sign of each; the − sign of the pair-to-director vector as a print, and with n = 0 on A24 as a code control (C-6); amplitudes $`10^{-2}`$ and, on A24, $`10^{-1}`$ | the other keys, ε = δ/30, the other walls; grids C, B′ and C′, so no variation of the inner cut (the budget, § 8) |
| functional | IE-G of M5.70 (the action (1') as the read discretized it) extended to fields that depend on the angle: (E1), the same three terms at the same Gauss points | any other functional; a kinetic term; a time evolution |
| relaxation | a descent of the static functional on the cross-section, uniform along the line, to a local minimum within a stated band (§ 4) | bending and helical modes of the endpoint; the endpoint's dynamics |
| the trend and the separate read | stated and filed (§ 9) | the separable ansatz, the quadratic term on the minor block, the kinetic operator of record |

**Definition of done.** The words of § 6 given, or the control of § 7 that was not met named with its consequence; every readout of § 5 printed for every run that ended; the carry checks of § 2 printed on each resolution; the summary JSON, the findings page and the figures written; the doc checker clean on every touched page; the files of M5.70 and M5.73 unchanged (C-10).

**Gating.** The plan's independent audit with its findings folded; the plan's post on the thread and the author's answer to it (every question of § 10 carries a default that lets the task run, and an answer after the run changes no word); then the user's go.

**Run budget.** Sized in § 8 in machine-free units: about $`3.3 \times 10^{9}`$ node-evaluations, $`6.0 \times 10^{8}`$ local-Hessian points, $`1.1 \times 10^{5}`$ banded factorizations and 4100 ring assemblies at every cap; one process for the controls and the carries, then a pool of at most 12 single-threaded processes, one per relaxation. One go is capped at 48 hours of wall time; the plan aims at 30, and the cut order of § 8 applies if the projection of the timing unit passes 30.

**Blindspot pass.** The six recurring failure families, read against this task's instruments:

| Family | Risk Here | Answer |
| --- | --- | --- |
| unvalidated instrument | the polar functional (E1), the local Hessian at a point that is not of the sector form, the ring assembly and count, the readers: new code; the read's driver on (E1): a new use | the new code meets a known answer before it touches the line (C-1 to C-4, C-8, C-9); on each resolution the carried line reproduces the read's energy, stationarity and value (§ 2) before any kick. The driver on (E1) is exercised only in part before the record runs: C-7 runs its exact phase on (E1) and C-6 its damped phase at the bit level of the director flip, while the damped phase under negative curvature to a minimum, the switch to exact steps and the end test near the band are first exercised by the record runs themselves (§ 4) |
| artifact read as result | an endpoint set by the angular grid, the inner cut, the wall, the route, the band of the end test, an energy rise in an exact step | three resolutions with one rule and named bars (§ 6); the flags of § 4; a second path on A24 (§ 4); the counts at three shifts at every endpoint; the energy at every step |
| unfalsifiable check | the two signs of one kick are images under two exact symmetries; each kick's descent keeps its own spectator sector by a third; RETURNS and DOES NOT FALL cannot be reached by the record kicks | the two signs are a control of the code (C-6), with no word on the author's expectation; the axis readout is the sector and the count over all entries (§ 5); the words for the energy and the endpoint rest on measured sizes and agreements; RETURNS is reached by C-7 |
| resolution mistaken for accuracy | a drop or a split read on one grid; an endpoint the angular grid cannot hold | each word asks the readouts of § 6 to agree on A24, B24 and A48 within named bars; the rotation diagnostic and the top-number content at every endpoint; the line's energy per grid is the grid's own |
| ceiling-to-point creep | an endpoint read as the global minimum, the continuum's, or the only one; an energy at a cap read as an endpoint | the words license a local minimum of (E1) within the band, reached from this kick; an energy at a cap is an upper bound with no endpoint word |
| wrong diagnostic for the regime | a descent read as a dynamics; a spectator split defined where (1') distinguishes the two spectator axes (vacuum eigenvalues 1 and g = 3) while the author's control may not | § 4 says what the descent is not; questions 1 and 2 |

**Consumers.**

| Consumer | What It Reads | Instrument Check It Needs |
| --- | --- | --- |
| the author's registered expectation | the energy and endpoint words of each kick and the word on the two spectator choices (§ 6) | § 2, C-1 to C-9 |
| the results post on the thread | the words, the drops with their spreads, the splits, the sectors, the control of the two signs, the figures | all of § 7 |
| a later task on the dynamics or the trend (§ 9) | the endpoint fields (local), the statement (E5) | C-3, C-4 |

**Research body.** The script `m5_74_kick.py` in [`../scripts/`](../scripts/) (the polar functional (E1) and its gradient, the local Hessian at a general point, the ring assembly and count, the carry, the kicks, both paths, the readers, the words, the controls; it imports [`m5_70_hessian.py`](../scripts/m5_70_hessian.py), [`m5_70_regular.py`](../scripts/m5_70_regular.py), [`m5_70_radial.py`](../scripts/m5_70_radial.py), [`m5_68_radial.py`](../scripts/m5_68_radial.py) and [`m5_73_checks.py`](../scripts/m5_73_checks.py) unchanged); `m5_74_report.py` (the summary and the figures); the summary `m5_74_summary.json` in [`../data/`](../data/); the findings `m5_74_findings.md` beside this page; the figures `m5_74_sections.png` (the field at the start and at the endpoint of each kick) and `m5_74_descent.png` (the energy along each descent) in [`../plots/`](../plots/). The endpoint fields stay local under `research/checkpoints/m5_74/run/`, with a manifest.

### 1. The object, the grid and the functional

**The displacement in the lab frame.** The line is $`M = U(\varphi/2) \tilde M(\rho) U(\varphi/2)^{\mathsf T}`$, uniform along its axis. The pair-to-director vector is a complex amplitude $`Z(\rho)`$ on the entries $`(a_{13}, a_{23})`$ at ν = 3/2 (its pair-to-time weight is below $`4 \times 10^{-10}`$ on every grid of the read). With $`w = \delta M_{13} + i \ \delta M_{23}`$ the pair-to-director part of the lab perturbation (the director paired with each axis of the pair plane), (E2) of M5.73 gives

```math
\delta M = U(\tfrac{\varphi}{2}) \ \mathrm{Re} \left[ Z(\rho) e^{i \nu \varphi} \right] U(\tfrac{\varphi}{2})^{\mathsf T} : \qquad w(\rho, \varphi) = \tfrac{1}{2} \left( z_{13} + i z_{23} \right) e^{2 i \varphi} + \tfrac{1}{2} \left( \bar z_{13} + i \bar z_{23} \right) e^{- i \varphi} , \qquad \nu = \tfrac{3}{2} \qquad (E2)
```

So the displacement changes only the entries $`M_{13} = M_{31}`$, $`M_{23} = M_{32}`$ of the lab field, with lab numbers 2 and −1 around the axis; it is single-valued, vanishes at the axis as $`\rho^1`$ and $`\rho^2`$, and is uniform along the line. The pair-to-time vector is the same with the time axis in place of the director ($`M_{01}`$, $`M_{02}`$). In the co-rotating frame each is one antiperiodic harmonic; its nonlinear products hold the multiples of 3/2: the numbers 0, 3, 6, 9 on the periodic entries and 3/2, 9/2, 15/2, 21/2 on the antiperiodic ones.

**The grid: the co-rotating polar grid of M5.68 amendment 2, on the read's radial grids.** The field is carried as $`\tilde M(\rho_k, \varphi_j)`$ at the nodes of a read's radial grid and at $`N_\varphi`$ equally spaced angles, with the angular derivative (12) of M5.68 amendment 2 (periodic entries: integer numbers $`\lvert n \rvert \lt N_\varphi / 2`$, the Nyquist number held at zero; antiperiodic entries: half-integer numbers $`\lvert \nu \rvert \le (N_\varphi - 1)/2`$) and $`D_\varphi \tilde M = \partial_\varphi \tilde M + \tfrac{1}{2} [J, \tilde M]`$.

| Candidate | Taken | Reason |
| --- | --- | --- |
| the disk in polar coordinates, co-rotating, spectral in angle, on the read's radial grids | yes | the line is independent of the angle there, so the stored continued line and the recomputed vectors are carried with no interpolation; on a field independent of the angle the functional is IE-G exactly (P1: $`3.9 \times 10^{-16}`$); its second variation at the line at a number below $`N_\varphi / 2`$ is the read's (20) on the same radial grid, because the angle sum is exact for the harmonics of a second-order density; the graded radii keep the read's resolution of the core (the vectors' mean radius 0.0615, the line's half-gap from about $`10^{-10}`$ at the first Gauss point) |
| a truncated set of angular harmonics coupled by the quartic | no | the eigenvalue terms (the pin and A2) are not polynomial and need angle samples anyway; evaluated by samples it is the grid above |
| a Cartesian grid | no | a uniform grid that resolves the core at radius 0.06 on the disk of radius 8 needs of order $`10^{8}`$ nodes, and its axis is not a node of the field's structure |

**The resolution ladder.** A24 (the base: grid A, 751 radial nodes, 24 angles), B24 (twice the radial density), A48 (twice the angles). The numbers of angles are multiples of 6, so the turns by $`2\pi/3`$ and by π are exact shifts of the grid. Basis (P7): a constructed field that carries the kick's whole family at order-one size (the line's frame turned in the core toward the director by up to θ₀ radians with the 3/2 pattern) holds, at θ₀ = 1, $`3.1 \times 10^{-11}`$ of its change at the two top numbers on 24 angles against $`7.0 \times 10^{-5}`$ on 16 and $`1.4 \times 10^{-3}`$ on 12, and its energy within $`1.5 \times 10^{-11}`$ of the value on 96 angles; at θ₀ = 2.5, $`7.1 \times 10^{-7}`$ at the top numbers on 24 angles against $`4.6 \times 10^{-3}`$ on 16. A second toy (P10) displaces the toy line's core by 0.1 off the axis: on 24 angles its energy lies $`2.4 \times 10^{-4}`$ from the value on 96 and $`1.1 \times 10^{-5}`$ on 48, while its weight at the family's top members stays at $`5.0 \times 10^{-8}`$; a displaced core shows in the energy and in the rotation diagnostic, not in the weights (§ 4). Each word of § 6 asks the same readouts on all three resolutions.

**The boundary.** The wall ring at ρ = 8 is held at the line's values at every angle (as in the read). The axis node carries one constant lab matrix $`M_0`$ (ten numbers), represented at the angles by $`\tilde M(0, \varphi_j) = U(\varphi_j / 2)^{\mathsf T} M_0 U(\varphi_j / 2)`$: the read's axis rule (only lab number 0 free) carried to fields that depend on the angle. Held besides: the Nyquist content of the periodic entries on every ring. Nothing else is held. The rotation about the axis (a turn in space with a half turn of the pair plane) is a symmetry of the functional and of the held wall, exact on the grid for multiples of $`2\pi / N_\varphi`$ (P4: $`1.4 \times 10^{-15}`$) and not for a fraction of a step, where its error falls fast with $`N_\varphi`$ (P4b); it is not held. The turn of the (time, director) frame is null in the continuum and priced by the grid at the order of the radial spacing (P6); it is not held.

**The third dimension is left uniform.** The kicks are uniform along the line and the functional does not depend on the axial position, so a descent from a uniform start stays uniform. What this leaves out is whether an endpoint is stable against bending or helical perturbations (§ 13).

**The functional (E1),** per unit length, with the read's six Gauss points $`t_q`$, weights $`W_q`$, elements $`L_k`$, and $`d = (0, \delta, 1, g)`$, κ = H = 1, g = 3, under A2 (18):

```math
E_{\mathrm{PG}} = \sum_{k, q, j} W_q L_k \rho_{kq} \frac{2\pi}{N_\varphi} \left[ \kappa \left\lVert \left[ A_{kj} , \frac{B_{kqj}}{\rho_{kq}} \right] \right\rVert_F^2 + K_\lambda F_{A2} \left( \tilde M_{kqj} ; A_{kj}, \frac{B_{kqj}}{\rho_{kq}} \right) + H \sum_a \left( \lambda_{(a)} (\tilde M_{kqj}) - d_{(a)} \right)^2 \right] \qquad (E1)
```

with $`\tilde M_{kqj} = (1 - t_q) \tilde M_{k,j} + t_q \tilde M_{k+1,j}`$, $`A_{kj} = (\tilde M_{k+1,j} - \tilde M_{k,j}) / L_k`$ and $`B_{kqj} = (1 - t_q) (D_\varphi \tilde M)_{k,j} + t_q (D_\varphi \tilde M)_{k+1,j}`$. Reused unchanged: the read's terms and Gauss points; [`quartic_i`](../scripts/m5_68_radial.py#L181), [`fourier_D`, `fourier_D_anti`](../scripts/m5_68_radial.py#L649) of M5.68; [`eig_dens`](../scripts/m5_70_regular.py#L76) of the energy rows for A2 and its gradient; the pin by the ordered eigenvalues; the read's [`local_hessians`](../scripts/m5_70_hessian.py#L760) and [`block_matrices`](../scripts/m5_70_hessian.py#L1442) for the vectors; the read's driver [`continuation`](../scripts/m5_70_hessian.py#L1486) and count [`_count`](../scripts/m5_70_hessian.py#L920); M5.73's lab-frame evaluation [`lab_change`](../scripts/m5_73_checks.py#L347), written apart from the read's assembly, as a second evaluation of the energy along each vector (§ 3). New: (E1)'s vectorized evaluation and its gradient; the local Hessian at a point that is not of the sector form (the read's jet holds only at sector points and refuses any other, so a general form is written and checked, C-3); the ring assembly of the Hessian of (E1) into a banded matrix (rings as blocks, dense in angle through $`D_\varphi`$).

### 2. The carry

On each resolution, before any kick. The stored file is read with `allow_pickle=False` and its sha256 checked against the end file's `continuation.profile_sha256`; the line is the stored continued profile at every angle; each vector is recomputed by the read's code unchanged, as M5.73's B (iii) did: the half-integer block at ν = 3/2 assembled on the stored profile, [`inverse_vector`](../scripts/m5_70_hessian.py#L1151) at the grid's own stored value (seed 7071), normalized to $`\lVert v \rVert_{\mathsf G} = 1`$.

**The author's value and the grids that run.** The value the author quotes, −5.680709, is the stored value of the pair-to-director vector on the finest radial grids of the read, C and C′, neither of which runs here. The grids that run hold it at −5.680795867 (A) and −5.680726440 (B), the pair-to-time vector at −5.681091571 (A) and −5.681022157 (B): $`1.5 \times 10^{-5}`$ and $`3.0 \times 10^{-6}`$ relative from the author's number, the read's grid error, far below every bar of § 6. A run on A or B reads the same vector at its own grid's value; it does not restate the author's seven digits, and the spread between A24 and B24 is what it shows of the grid's effect.

| Check | Rule | Basis | Word If Missed |
| --- | --- | --- | --- |
| L1, the energy | (E1) at the carried line against IE-G by the read's code on the same radial grid within $`10^{-13}`$ relative; the stored `E_continued` printed beside | P1: $`3.9 \times 10^{-16}`$ on the closed form | NOT CARRIED (no kick on that resolution) |
| L2, stationarity | the half decrement of (E1) at the line with the shifted Hessian $`\mathsf H + 10 \ \mathsf G`$ at most $`10^{-24}`$ of the energy | the continued ends met $`10^{-26}`$ on the sector; at every other number the gradient vanishes, the line being independent of the angle, and on the pair-to-spectator entries by the flips of § IV of amendment 2 | NOT CARRIED |
| L3, the vectors | each content by [`vector_content`](../scripts/m5_70_hessian.py#L1175) against the stored content of the same grid: $`f_{\mathrm{core}}`$ and each $`f_E`$ within $`10^{-6}`$, the mean radius within $`10^{-6}`$ of itself. This reruns the read's code on the read's input: it tests that the vector is reproduced, not any new code | M5.73's rule; the two values at 3/2 are $`5.2 \times 10^{-5}`$ relative apart | NOT REPRODUCED (no kick along that vector there) |
| L4, the values | the quotient of the assembled Hessian of (E1) at the line along $`\mathrm{Re}[Z e^{i \nu \varphi}]`$ against the grid's stored value within $`10^{-8}`$ relative | the angle sum is exact for the harmonics involved; the read's values are bisected to $`10^{-9}`$ of themselves, ten times inside the bar | NOT CARRIED |
| L5, the count at the line | the values of the assembled Hessian below $`-10^{-5}`$, counted over the ring blocks by `_count`: 88 real directions on A24 and B24, the sum of the read's counts at that rung over ν = ½ to 23/2 in the stored end files; on A48 printed (the numbers above 23/2 were not read) | the read's counts; integer numbers count 0 there | NOT CARRIED |

A resolution with a missed check runs no relaxation, and every word of § 6 that needs it reads NOT DECIDED with the check named.

### 3. The kicks

**The amplitude, relative to the vector's norm.** With $`\lVert v \rVert_{\mathsf G} = 1`$, $`\rho_*`$ the node of the vector's largest entry and $`b(\rho_*)`$ the line's half-gap there, M5.73's [`amp_ladder`](../scripts/m5_73_checks.py#L404) rule:

```math
X_{\pm}(s) = X_{\mathrm{line}} \pm a(s) \ \mathrm{Re} \left[ Z e^{i \nu \varphi} \right] + n , \qquad a(s) = s \ \frac{b(\rho_*)}{\lVert Z(\rho_*) \rVert_\infty} , \qquad \lVert n \rVert_{\mathsf G} = 10^{-6} \ a(s) \qquad (E3)
```

**Two exact symmetries relate the two signs of one kick.** The flip of the director axis $`\mathcal D = \mathrm{diag}(1, 1, 1, -1)`$, acting by conjugation, reverses $`a_{13}, a_{23}, m_{03}`$ and leaves the line and (E1) unchanged (P4: to the bit). The rotation about the axis by $`2\pi/3`$, a shift of the co-rotating samples (exact on 24 and 48 angles), multiplies the 3/2 harmonic by $`e^{-i\pi} = -1`$ and also leaves the line and (E1) unchanged (the audit's toy and P4: $`8 \times 10^{-16}`$ of the kick). With n = 0 each maps $`X_+`$ onto $`X_-`$, and an equivariant descent maps one sign's path onto the other's: the comparison of the two signs is decided before the run in exact arithmetic. On the grid the director flip is exact to the bit in the energy and the gradient, the turn only in the energy (the audit's toy: the gradient differs by $`1.0 \times 10^{-15}`$ relative), and a round-off difference can grow along a descent with negative directions (P9: after 200 damped steps the turned + state lies 0.43 of the + state's change from the toy line away from the − state). So the code control (C-6) is the director flip at the bit level on runs with n = 0, and every comparison under the turn is a print; none is a word; the time flip $`\mathcal T = \mathrm{diag}(-1, 1, 1, 1)`$ and the rotation do the same for the pair-to-time kick. The comparison that can carry a word is the author's other clause, the two spectator choices: a descent of the static functional does not see the kinetic norm, so the pair-to-time vector (value −5.681005 on C, negative under (K2)) is as admissible a start as the pair-to-director one, and no symmetry of (1') maps one onto the other (the vacuum eigenvalues of the time and director slots are g = 3 and 1).

| Item | Value |
| --- | --- |
| the record kicks | pair-to-director + and pair-to-time +, s = $`10^{-2}`$, on A24, B24 and A48 |
| the second sign | pair-to-director −, s = $`10^{-2}`$, with $`n`$, on A24, B24 and A48: the print of the two signs (C-6 (b)) |
| the code-control runs | pair-to-director + and −, s = $`10^{-2}`$, with n = 0, on A24 (C-6 (a)) |
| the second seed | each record kick, s = $`10^{-2}`$, on A24, with the same continuum field drawn from the generator seeded 7475 at the same amplitude: a print (§ 6) |
| the second amplitude | both record kicks at s = $`10^{-1}`$, on A24 |
| the common perturbation $`n`$ | one field of the continuum, the same on every resolution, for every kick and both paths: $`n = \sum_{e, m} \mathrm{Re} [ c_{e,m} e^{i m \varphi} ] \ \exp ( - (\ln \rho - \ln \bar \rho)^2 / 2 )`$ with the entries e, the numbers m the smallest size holds (integer $`\lvert m \rvert \le 11`$ on the six periodic entries, half-integer $`\lvert m \rvert \le 23/2`$ on the four antiperiodic ones), complex normal coefficients $`c_{e,m}`$ drawn once from the generator seeded 7474 in a stated order (entry, then number), $`\bar \rho`$ = 0.0615 (the vectors' mean radius); sampled at every grid's nodes, zero on held nodes; its amplitude fixed once so that (E3) holds on A24, and the same field used unscaled on B24 and A48. Its role: each kick's start is fixed by the flip of the other spectator axis (the pair-to-director start by $`\mathcal T`$, the pair-to-time start by $`\mathcal D`$), so without $`n`$ a descent stays in that sector exactly (§ 5); $`n`$ puts $`10^{-6}`$ of the kick into the other sector, so that an endpoint unstable against it can leave it. Growth of that part far beyond its start means the sector endpoint is not a minimum against the other spectator choice |
| the pre-test amplitudes | s = $`10^{-2}`$, $`10^{-2.5}`$, $`10^{-3}`$, no $`n`$ |

**Before any relaxation: the energy falls as the stored value predicts.** On each resolution, for each vector, at the pre-test amplitudes,

```math
R(a) = \frac{\Delta E(a) + \Delta E(-a)}{\mu_g \ a^2} , \qquad \Delta E(a) = E_{\mathrm{PG}} \left( X_{\mathrm{line}} + a \ \mathrm{Re} [ Z e^{i \nu \varphi} ] \right) - E_{\mathrm{PG}} (X_{\mathrm{line}}) \qquad (E4)
```

the change summed per sample against the line's sample, $`\mu_g`$ the grid's stored value. MET: two adjacent pre-test amplitudes with $`\lvert R - 1 \rvert \le 10^{-4}`$ (M5.73's rule). The same ratio by M5.73's `lab_change`, unchanged, must also read MET. Once L4 is met, $`R \to 1`$ as $`a \to 0`$ follows, so the pre-test checks (E1) away from the quadratic limit and the second evaluation, not the sign of the value. Printed: $`\Delta E(a) - \Delta E(-a)`$ (zero by the symmetries); at every start, $`\Delta E`$ against the line. A start whose $`\Delta E`$ is not negative is not relaxed and is printed NOT A DESCENT START.

### 4. The relaxation

**What it is, and what it is not.** A descent of the static functional (E1) on the cross-section, from the kicked start to a local minimum within a stated band. It is not the time evolution of record: no kinetic term, no time, no inertia; the path and its intermediate states carry no physical meaning, and only the endpoints and the energies are read. The kinetic sign of a vector is not an input of the descent.

**Path I, the record: the read's damped-Newton driver, unchanged.** The read's `continuation` is imported unchanged and called with the energy of (E1), and with its gradient and the upper banded matrix of $`\mathsf H + \sigma_b \mathsf G`$, where $`\mathsf H`$ is the exact Hessian of (E1) assembled over the rings and $`\mathsf G`$ the lumped area weight times $`2\pi / N_\varphi`$ times the Frobenius weight of each entry; no half-gap index and no stay-near index (they belong to the sector solve). Its step rule, as the read fixed it: while the banded Cholesky factorization fails, a damped step with the Levenberg shift λ times the absolute diagonal, λ from $`10^{-6}`$, raised tenfold at most 30 times until the factorization succeeds and the step lowers the energy, a kept step lowering λ tenfold; once it succeeds, full Newton steps. Its exact steps carry no energy test (lines 1548 to 1579 of the read's script): the run records the energy at every step, and a step that raises the energy, or an endpoint above its start, raises the flag ENERGY ROSE (§ 6).

| Item | Rule (The Plan's Choices) | Basis |
| --- | --- | --- |
| the band $`\sigma_b`$ | $`10^{-5}`$: the end test asks no value of the Hessian below $`-10^{-5}`$ in the metric $`\mathsf G`$, over all ten entries | the line's values nearest zero lie inside the band $`(-10^{-6}, 10^{-6})`$ of M5.70's readout 1 or just above it, at $`+1.0 \times 10^{-6}`$ to $`+4.4 \times 10^{-6}`$ (readout 2); the rotation's value at an endpoint is a grid error (P4b). A negative value between $`-10^{-5}`$ and 0 is not excluded at an endpoint (a limit every endpoint sentence carries) |
| caps | 200 damped steps, 30 raises per damped step, 30 exact steps; a descent needing more damped steps reads NOT CONVERGED, its energy an upper bound | P5: the constructed two-well needed 31 to 41 damped and 5 to 13 exact steps; M5.70's continuations at most 44 damped |
| the end test (the endpoint) | the read's: the factorization of $`\mathsf H + \sigma_b \mathsf G`$ succeeds and the half decrement is nonnegative and at most $`10^{-24}`$ of the energy | P5 reached it in 5 to 13 exact steps; the stored ends reached $`4 \times 10^{-29}`$ to $`7.5 \times 10^{-28}`$ on the sector |
| printed at every endpoint | the counts of values below $`-10^{-6}`$, $`-10^{-5}`$, $`-10^{-4}`$ by `_count` over the ring blocks; the quotient of the rotation generator $`\partial_\varphi \tilde M`$; the gradient's largest entry over the largest term-wise contribution; the energy at every step | |

The line itself cannot pass the end test (its values reach −5.68, far below the band), so no record kick can read RETURNS TO THE LINE; that word is reached by C-7.

**What the controls exercise of the driver, and what they do not.** C-7 runs the driver on (E1) in the subspace where the line was certified a minimum, so it enters the exact phase at once: it exercises the exact steps and the end test on (E1), not the damped phase. C-6 (a) runs the damped phase on (E1) from the record start with n = 0 and checks it at the bit level of the director flip; P9, on a toy of the grid family with a core and negative values (−267 in the metric), ran 200 damped steps through the read's driver with the two signs images to the bit, the energy falling from $`6.95 \times 10^{-5}`$ to $`2.15 \times 10^{-5}`$ and no switch to exact steps within the cap. So the damped phase under negative curvature to a minimum, the switch to exact steps and the end test near the band are first exercised by the record runs. What guards the record against a defect there: path II on A24, whose route differs and whose end phase is the same; the agreement across three resolutions; the energy at every step, with ENERGY ROSE blocking FALLS; the counts at three shifts at every endpoint. What none of them would catch: a defect of the end test or of the band's shift that acts alike on every resolution and on both paths (they share the end phase), and a minimum the descent never reaches from these starts. A toy that reaches a minimum through the switch was not built at plan time: the exact Hessian is the run's new code, and the toy's difference-quotient Hessian on 30 radii did not bring the toy line to a definite end within the cap (P9).

**Path II, a second path on the smallest size.** On A24, s = $`10^{-2}`$, both record kicks: L-BFGS-B as the energy rows used it (memory 50, scipy's), in the variables $`y = L^{\mathsf T} (x - x_{\mathrm{line}})`$ with $`L L^{\mathsf T} = \mathsf H_{\mathrm{line}} + 10 \ \mathsf G`$ factorized once (the line's Hessian shifted above its lowest value, −5.681, at every number: the stated preconditioner); cap 15000 evaluations; then path I's driver from its last point, with at most 30 damped and 30 exact steps, to the same end test. Shared with path I: the start (with $`n`$), the functional and its gradient, the Hessian assembly (at the line for the preconditioner, at the end for the end test), the end phase and the end test. Not shared: the route from the start to the end phase. Its role: an endpoint reached by two routes is not a property of the route.

**When there is no endpoint, or the endpoint is flagged.**

| Case | Recorded |
| --- | --- |
| a cap spent, or the raises spent within a damped step, or the exact phase not ended (a failed factorization in the exact phase ends the run) | NOT CONVERGED with the driver's reason; the state at the stop saved; its energy printed as an upper bound on the lowest energy reachable from the start; the readouts printed as "at the stop", with no endpoint word |
| an exact step raised the energy, or the endpoint lies above its start | the flag ENERGY ROSE, with the step and the size; the energy word of that kick cannot be FALLS (§ 6) |
| the change from the line reaches the wall: the fraction $`W`$ of $`\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2`$ at $`\rho \ge 4`$ above 0.1 | the endpoint's word stands, with the flag REACHES THE WALL: a property of the disk of radius 8 |
| the change leaves what the angular grid holds: the fraction of $`\lVert x - x_{\mathrm{line}} \rVert_{\mathsf G}^2`$ above $`10^{-3}`$ at the two top members of the kicks' own family (periodic 6 and 9 on 24 angles, 18 and 21 on 48, the Nyquist member being held; antiperiodic 15/2 and 21/2 on 24, 39/2 and 45/2 on 48), or at the two top numbers of each kind, or the rotation diagnostic (§ 5) above $`10^{-2}`$ of the drop. The rotation diagnostic is the reading that sees a displaced core: on P10's toy the weights at the top numbers stay below $`10^{-7}`$ while the diagnostic reads $`4.1 \times 10^{-4}`$ of the energy on 24 angles. A limit: since the flag fires at $`10^{-2}`$ of the drop, a displacement like P10's escapes it whenever the drop exceeds about 4 percent of the line's energy; its error then enters only through the spread across resolutions (on P10 the energy error is $`2.4 \times 10^{-4}`$ of the energy on 24 angles against $`1.1 \times 10^{-5}`$ on 48), that is through $`e_E`$ and the rule of FALLS, and through the rotation diagnostic printed at every endpoint | the flag AT THE ANGULAR LIMIT; the endpoint word is NOT RESOLVED IN THE GRID |
| the change gathers at the inner cut: its fraction at $`\rho \lt 10^{-5}`$ above $`10^{-3}`$ | the flag AT THE INNER CUT; no resolution here varies the cut, so the endpoint word is NOT RESOLVED IN THE GRID |
| a run past the wall cap of the go | CUT, its state saved, its energy an upper bound, no word from it |

### 5. What is read at the endpoint

**What the symmetries fix: the sector of each descent.** The line and the pair-to-director start are fixed by the time flip $`\mathcal T`$, so the gradient's time-odd entries ($`m_{03}, a_{01}, a_{02}`$) vanish identically along the descent (the audit's toy: exactly 0) and, with n = 0, the descent never leans the time axis; likewise the pair-to-time start is fixed by $`\mathcal D`$ and its descent never leans the director. "Which axis the endpoint picks" is therefore not free in this run: each kick picks its own spectator axis by construction. What the run can read, and reads in its place: (a) the sector each descent stays in, measured as the other sector's share $`A_{\mathrm{other}} = \lVert x_{\mathrm{other}} \rVert_{\mathsf G} / \lVert n_{\mathrm{other}} \rVert_{\mathsf G}`$ at the endpoint against its start (1 at the start; "stays in its sector" when at most 10, "leaves its sector" when above $`10^{3}`$, printed in between); (b) at each endpoint, the end test over all ten entries, which says whether the endpoint is a minimum against the other spectator choice as well (the counts at three shifts printed).

**A statement on the spectator block, and a conjecture.** Where the four pair-to-spectator entries vanish everywhere, $`\tilde M = W \oplus S`$ with $`W`$ the pair block and $`S`$ the spectator block. Shown, under the stated assumption that at every Gauss sample both eigenvalues of $`W`$ lie below both of $`S`$: every term of (E1) splits ($`D_\varphi`$ and the commutator keep the blocks apart, $`J`$ acting inside the pair plane; the ordered eigenvalues are those of $`W`$ then $`S`$; A2's two pairs are the two blocks), so

```math
E_{\mathrm{PG}} [W \oplus S] = E_W [W] + E_S [S] , \qquad E_S \ge 0 ; \qquad \text{in the continuum, } E_S = 0 \iff S = R \ \mathrm{diag}(g, 1) R^{\mathsf T} \ \text{ everywhere} \qquad (E5)
```

($`E_S = 0`$ needs the spectrum (1, g) at every point, then A2 vanishes, and with $`\partial_i S = \omega_i [G, S]`$ the commutator vanishes.) Hence, for a fixed pair block, the lowest energy over spectator blocks is reached at a turned vacuum, which carries no split. P6 checked the split and the sign on toys (the spectator part independent of $`W`$ to round-off); on the grid a turned vacuum costs a radial discretization error (P6). Not shown: that a local minimum or a stationary point among such fields has no split. Along a straight path from a turned vacuum to the vacuum the pin reads 0, 0.5, 2.0, 0.5, 0 (the audit's counterexample), so $`E_S`$ is not monotone along scalings and a local minimum with a split is not excluded. Conjecture (not used): a descent endpoint whose pair-to-spectator entries vanish carries no spectator split. No word, bar or row of § 6 rests on (E5) or on the conjecture.

**The readouts,** on each resolution, for every endpoint (and "at the stop" for a run without one). Core averages are over $`\rho \le \rho_{0.9}`$ (0.3791 on A and B), with the lumped area times $`2\pi / N_\varphi`$ as the weight; $`\lambda_{(3)}`$ and $`\lambda_{(4)}`$ are the two spectator eigenvalues (vacuum 1 and g, the director-like and the time-like), compared with the line's own at the same node:

```math
S_d = \left\langle \lambda_{(3)} - \lambda_{(3)}^{\mathrm{line}} \right\rangle_{\mathrm{core}} , \quad S_t = \left\langle \lambda_{(4)} - \lambda_{(4)}^{\mathrm{line}} \right\rangle_{\mathrm{core}} , \quad P_c = \max_{\mathrm{nodes}} \left\lvert \lambda_{(c)} - \lambda_{(c)}^{\mathrm{line}} \right\rvert , \quad \Sigma = \max \left( \lvert S_d \rvert , \lvert S_t \rvert , P_3 , P_4 \right) , \quad A_{\mathrm{ps}} = \frac{\lVert x_{\mathrm{anti}} \rVert_{\mathsf G}}{\lVert x_{\mathrm{anti}}^{\mathrm{start}} \rVert_{\mathsf G}} \qquad (E6)
```

with $`x_{\mathrm{anti}}`$ the four pair-to-spectator entries; Σ takes the largest deviation at any node so that a split with angular structure, which cancels in the averages, is not missed.

| # | Readout | Definition |
| --- | --- | --- |
| O1 | the energy drop | $`\Delta E = E_{\mathrm{line}} - E_{\mathrm{end}}`$ per unit length, against the grid's own line ($`6.2005780 \times 10^{-5}`$ on A, $`6.2003886 \times 10^{-5}`$ on B); the energy at every step |
| O2 | the spectator split | $`S_d`$, $`S_t`$, $`P_3`$, $`P_4`$ and Σ of (E6); the radial profiles of the angle averages and of the largest deviation at each radius; the change of the spectator gap $`\langle (\lambda_{(4)} - \lambda_{(3)}) - (g - 1) \rangle_{\mathrm{core}}`$ |
| O3 | the sector | $`A_{\mathrm{other}}`$ and the end test over all entries (above) |
| O4 | the pair-to-spectator residual | $`A_{\mathrm{ps}}`$ of (E6), and its two parts |
| O5 | the core | the tilt $`\tfrac{1}{2} \mathrm{tr} (P_w (I - \Pi))`$ of the weak pair's eigenprojector $`P_w`$ out of the co-rotating pair plane ($`\Pi`$ its projector), its core largest; the radius of the node of the smallest weak half-gap (0 for the line) |
| O6 | the grid's reach | $`W`$ (the wall), the top-number fraction, the inner-cut fraction (§ 4); the rotation diagnostic $`\max_\alpha \lvert E(\mathcal R_\alpha x) - E(x) \rvert`$ over shifts of ⅛, ¼, ½ of a step ($`\mathcal R_\alpha`$ the spectral shift of the co-rotating samples); the energy by M5.73's lab-frame density on 96 lab angles, beside (E1)'s |
| O7 | the sections | the lab field on the disk of radius 0.5 at the start and at the endpoint of each kick: $`\lambda_{(3)} - 1`$, $`\lambda_{(4)} - g`$, the weak half-gap, $`\lvert w \rvert`$ of (E2) and its pair-to-time twin |

**The distance modulo the rotation,** for the two routes and for the control of the two signs:

```math
d(x, y) = \min_\alpha \frac{\lVert \mathcal R_\alpha x - y \rVert_{\mathsf G}}{\lVert y - x_{\mathrm{line}} \rVert_{\mathsf G}} \qquad (E7)
```

the minimum over α taken on the $`N_\varphi`$ steps and 16 subdivisions of each, then refined by golden-section search to $`10^{-8}`$ of a step.

### 6. The words

Every word is fixed here, with its bar, before any kick; every word is given per record kick on the amplitude s = $`10^{-2}`$ by path I, on the three resolutions; the s = $`10^{-1}`$ runs and path II enter where named. An answer of the author after the run changes no word; it is recorded as a dated note beside the word it bears on.

**The readouts compared across resolutions, and their bars** (r over A24, B24, A48; "relative" means a difference divided by the A24 value): the endpoint word itself and the flags (equal); the sector reading, stays, leaves or between (equal); the drop by the rule of FALLS (absolute, against $`e_E`$); Σ with $`\lvert \Sigma_r - \Sigma_{\mathrm{A24}} \rvert \le 0.1 \ \Sigma_{\mathrm{A24}}`$ (relative), the same eigenvalue carrying it (the larger of $`\lvert S_d \rvert + P_3`$ and $`\lvert S_t \rvert + P_4`$) with the same sign of its deviation (equal); $`A_{\mathrm{ps}}`$ on the same side of the absolute level $`10^{-3}`$ on all three and, above it, within a factor 2 of the A24 value (relative: $`\tfrac{1}{2} \le A_r / A_{\mathrm{A24}} \le 2`$); the largest tilt with $`\lvert \tau_r - \tau_{\mathrm{A24}} \rvert \le 0.1 \ \tau_{\mathrm{A24}}`$ (relative); the radius of the core's zero below the absolute level $`10^{-3}`$ on all three, or within 0.1 of the A24 radius (relative). A description agrees across resolutions when every one of these does.

**The energy, per record kick.**

| Word | Rule | Licenses | Does Not License |
| --- | --- | --- | --- |
| FALLS | the pre-test MET on every resolution (§ 3); an endpoint on every resolution, none flagged ENERGY ROSE; with $`\Delta E_r`$ the drop on resolution r and $`e_E = \sum_{r \ne \mathrm{A24}} \lvert \Delta E_r - \Delta E_{\mathrm{A24}} \rvert`$: $`\Delta E_{\mathrm{A24}} \gt e_E + 10^{-8} E_{\mathrm{line}}`$; printed as $`\Delta E_{\mathrm{A24}} \pm e_E`$, with "resolved" when $`e_E \le 0.1 \ \Delta E_{\mathrm{A24}}`$ | (E1) at key H-2 and the wall 8 has, on each resolution, a local minimum within the band reached by a descent from the kick, lower than the line by the drop printed | a value of the continuum functional; the global minimum; stability along the line; a decay under a dynamics; any other key; anything at another inner cut |
| DOES NOT FALL | kept for the control C-7 only: the pre-test NOT MET with a plateau of $`R`$ at or below 0, or RETURNS TO THE LINE (in C-7, on A24); neither is reachable by a record kick once L4 is met (§§ 3, 4) | in C-7: the descent returned | |
| NOT DECIDED | every other case (a resolution not carried, no endpoint on a resolution, ENERGY ROSE, $`\Delta E_{\mathrm{A24}} \le e_E + 10^{-8} E_{\mathrm{line}}`$, a guarding control not met), with what is missing named | nothing | |

**The endpoint, per record kick.**

| Word | Rule |
| --- | --- |
| RETURNS TO THE LINE | kept for the control C-7 only: an endpoint with $`\lVert x_{\mathrm{end}} - x_{\mathrm{line}} \rVert_{\mathsf G} \le 10^{-3} \ a(s)`$ and $`\lvert E_{\mathrm{end}} - E_{\mathrm{line}} \rvert \le 10^{-8} E_{\mathrm{line}}`$ (in C-7, on A24) |
| SPLITS THE SPECTATOR PAIR | an endpoint on every resolution with $`\Sigma_{\mathrm{end}} \ge \max (10 \ \Sigma_{\mathrm{start}}, 10^{-6})`$ and the description agreeing across resolutions (above). Two readings, by the residual: "the pair-to-spectator amplitude decayed" when $`A_{\mathrm{ps}} \le 10^{-3}`$ on every resolution; "with a tilted core" otherwise. The sentence names the eigenvalue that carries the split and the sector reading |
| ANOTHER ENDPOINT | an endpoint on every resolution, neither word above, the description agreeing across resolutions; the readouts O2 to O5 printed, among them "no spectator split" ($`\Sigma_{\mathrm{end}} \lt \max(10 \ \Sigma_{\mathrm{start}}, 10^{-6})`$) |
| NOT CONVERGED | no endpoint on some resolution (§ 4); the energies at the stops printed as upper bounds |
| NOT RESOLVED IN THE GRID | endpoints on every resolution and the description not agreeing across them, or the flag AT THE ANGULAR LIMIT or AT THE INNER CUT on one |

The flags REACHES THE WALL and ENERGY ROSE are carried in the sentence of whatever word is given. **The second seed, a print that voids nothing:** for each record kick on A24 the endpoints from the seeds 7474 and 7475 are compared by $`\lvert E_{7474} - E_{7475} \rvert \le 10^{-9} E_{\mathrm{line}}`$ and d of (E7) at most $`10^{-4}`$ ("the same endpoint"), otherwise "the endpoint depends on the common perturbation", with both endpoints described. The words of the energy and of the endpoint are given on the seed 7474; where the endpoint depends on the seed, each keeps its word with the qualifier "one of a family: the endpoint depends on the common perturbation at the level of $`10^{-6}`$ of the kick", and the second drop is printed beside; the word on the two spectator choices then reads NOT DECIDED, "an endpoint depends on the perturbation". Path II enters A24: where its endpoint lies at $`d \gt 10^{-4}`$ (E7) from path I's, or at an energy more than $`10^{-9} E_{\mathrm{line}}`$ away, the endpoint word reads NOT DECIDED, "the route decides the endpoint", with both endpoints described. The s = $`10^{-1}`$ starts are printed beside; where one ends at another endpoint than s = $`10^{-2}`$ (by the same bars), the sentence says "the endpoint depends on the kick's amplitude".

**The two spectator choices** (the pair-to-director and the pair-to-time record kicks), with $`\Delta E_{\mathrm{dir}}`$, $`\Delta E_{\mathrm{time}}`$ their drops on A24 and $`e_{\mathrm{dir}}`$, $`e_{\mathrm{time}}`$ their spreads by the rule of FALLS:

| Word | Rule | Licenses | Does Not License |
| --- | --- | --- | --- |
| EQUAL | both kicks read FALLS, resolved ($`e \le 0.1 \ \Delta E`$ for each), and $`\lvert \Delta E_{\mathrm{dir}} - \Delta E_{\mathrm{time}} \rvert \le e_{\mathrm{dir}} + e_{\mathrm{time}} + 10^{-8} E_{\mathrm{line}}`$ (absolute) | at key H-2, with both drops resolved, the endpoints reached by leaning the director and by leaning the time axis lie at drops equal within the resolutions' spread, although no symmetry of (1') relates them | that the action selects neither axis beyond this key and this spread; anything about the kinetic norm, which the descent does not see |
| DIFFERENT | both kicks read FALLS, resolved, and $`\lvert \Delta E_{\mathrm{dir}} - \Delta E_{\mathrm{time}} \rvert \gt 10 (e_{\mathrm{dir}} + e_{\mathrm{time}}) + 10^{-7} E_{\mathrm{line}}`$ (absolute); the lower one named | with both drops resolved, (E1) prefers the lower spectator choice at this key by the difference printed | which choice a dynamics would take |
| NOT DECIDED | every other case: a kick that does not read FALLS or whose drop is not resolved, a difference between the two bars | nothing | |

**The author's expectation against these words.** The expectation reads: the kick lowers the energy (FALLS), the endpoint splits the spectator pair with the pair-to-spectator amplitude decayed (SPLITS, first reading), and the two signs or the two spectator choices reach mirror-equivalent endpoints of equal energy. Here the two signs are a code control and a print (C-6), whose outcome the symmetries fix in exact arithmetic, and they bear on the expectation in neither direction.

| Outcome | Against The Expectation |
| --- | --- |
| FALLS; SPLITS THE SPECTATOR PAIR, the amplitude decayed; EQUAL | agrees in full |
| FALLS; SPLITS THE SPECTATOR PAIR, with a tilted core; EQUAL | agrees in the fall, the split and the equal energies; differs in the residual |
| DIFFERENT, or ANOTHER ENDPOINT | differs |
| NOT CONVERGED, NOT RESOLVED IN THE GRID, NOT DECIDED | no statement either way |

### 7. Controls

One rule: a control not met after three tries means no word from what it guards; between tries only a defect of the control's own script may change, never a bar, a grid, an amplitude, a seed or a known answer, and each change is logged. "Run" marks an input run on a constructed problem at plan time (§ 11); "derived" one that runs in the go. No known answer below is a number the control helps to score.

| # | Control | Known Answer, Bar | The Input That Fails It | Guards |
| --- | --- | --- | --- | --- |
| C-1 | (E1) on fields independent of the angle | IE-G by the read's code within $`10^{-13}`$ relative on the closed form on grids A and B at 24 and 48 angles (run on A at 8 and 16: $`3.9 \times 10^{-16}`$) | $`D_\varphi`$ without $`\tfrac{1}{2} [J, \cdot \ ]`$ (derived) | L1, every energy |
| C-2 | the gradient of (E1) | central differences on toy fields with gaps of order one, within $`10^{-6}`$ of the largest gradient entry (run on a toy of 40 radii: $`10^{-9}`$ to $`10^{-7}`$ on entries above $`10^{-5}`$) | the adjoint of $`D_\varphi`$ without its $`[J, \cdot \ ]`$ part (derived) | both paths |
| C-3 | the local Hessian at a general point | (a) at sector points equal to the read's `local_hessians`; (b) at general points with gaps of order one, against central differences of the gradient of the density; (c) at general points with the weak half-gap from $`10^{-2}`$ to $`10^{-10}`$, against the read's basis-free [`hessian_projector`](../scripts/m5_70_hessian.py#L1318) in 40 digits. Bars, both on every entry: within $`10^{-12}`$ (a), $`10^{-6}`$ (b), $`10^{-8}`$ (c) of the largest entry, and each entry above $`10^{-10}`$ of the largest within $`10^{-6}`$ of itself, so that errors in the small entries are seen; L4 checks besides the whole assembly along each carried vector | the weak-strong blocks of the derivative inputs left out of the second-order rotation (the read's sector form forced at a general point) (derived) | L2, L4, path I |
| C-4 | the ring assembly | (a) products with random vectors against central differences of (E1)'s gradient at a toy point with gaps of order one, within $`10^{-6}`$; (b) at the closed form, the assembled Hessian on $`\mathrm{Re}[Z e^{i \nu \varphi}]`$ against the read's block at the same number on the same radial grid within $`10^{-10}`$ relative, at ν = ½, 3/2, 7/2 and n = 0, 1, 3 | the antiperiodic rows of $`D_\varphi`$ replaced by the periodic matrix (derived) | L4, L5, path I |
| C-5 | the driver on constructed problems | (i) the chain two-well: both signs at mirror endpoints, energies equal within $`10^{-9}`$, distance at most $`10^{-4}`$ (run, P5); (ii) the same tilted by $`10^{-5}`$: energies $`8.4 \times 10^{-5}`$ relative apart (run); (iii) a stable chain: returns (run); (iv) the read's `continuation_paths` (C-28 of M5.70), unchanged: every outcome of the driver, a failed factorization in the exact phase included, reads its own word | (i) to (iii) are each other's failing inputs (run); (iv) its own | path I |
| C-6 | the two signs | (a) the code control: on A24, the pair-to-director kick with n = 0, both signs run to their ends: every iterate of the − sign the image by $`\mathcal D`$ of the + sign's, equal to the bit, and the endpoints' energies equal to the bit (P9: 200 damped steps on a toy, equal to the bit); (b) a print, which voids nothing: on each resolution the − sign with $`n`$ against the + sign with $`n`$, and on A24 the n = 0 pair, under $`\mathcal D`$ and under the turn by $`2\pi/3`$: "turned copies of one another" when $`\lvert E_+ - E_- \rvert \le 10^{-9} E_{\mathrm{line}}`$ and d of (E7) at most $`10^{-4}`$, otherwise "different: a branch of the descent", with both endpoints described | (a) a term breaking the director flip added to (E1), $`10^{-12}`$ of the energy, linear in $`a_{13}`$ at one node: the iterates part (derived) | (a) every word (a code fault voids them); (b) nothing |
| C-7 | a return on (E1) itself | on A24, in the subspace fixed by $`\mathcal D`$, $`\mathcal T`$ and the angle (the line's own sector: entries $`s, u, e_0, e_3`$, independent of the angle, where the read's continuation certified the line a minimum), the line displaced along a smooth bump of the trace $`s`$ at s = $`10^{-2}`$ and at s = 1: path I with its end test on that subspace reads RETURNS TO THE LINE and DOES NOT FALL, the endpoint within $`10^{-3}`$ of the kick's size from the stored line, the phases that ran printed | the same start with the end test over all ten entries: the line must not pass it (its count below $`-10^{-5}`$ is 88, L5) (derived). A record kick cannot be used: its start lies in the span of the line's negative directions, so neither it nor any kick at 3/2 can read RETURNS | DOES NOT FALL, RETURNS |
| C-8 | the count on ring blocks that are not sector points | a block-tridiagonal matrix made by turning, ring by ring, a diagonal matrix with a known number of negative entries by random orthogonal matrices (dense rings, 24 and 48 angles): `_count` equals that number at three shifts; the line on A24 and B24 (L5) | the count without the Schur update (derived) | the end test's counts, L5 |
| C-9 | the readers on synthetic fields | (a) the line: Σ = 0, $`A_{\mathrm{ps}}`$ = 0; (b) the line with its weak pair turned toward the director by a known angle profile: the known $`S_d`$, $`S_t`$, $`P_c`$ within $`10^{-10}`$ relative, the tilted-core reading; (c) a field with a planted fraction $`10^{-2}`$ at the two top numbers, one with a planted fraction at $`\rho \lt 10^{-5}`$, one at $`\rho \ge 4`$: each fraction within $`10^{-10}`$; (d) a field and its spectral shift by a known α (a fraction of a step): (E7) finds α within $`10^{-8}`$ of a step and d below $`10^{-12}`$; (e) a pair of fields $`10^{-5}`$ apart in drop: DIFFERENT | the time and director columns swapped in the split's reader: (b) reads the other eigenvalue; the shift's sign reversed: (d) misses α (derived) | the readouts, every word |
| C-10 | the stored files untouched | M5.73's C-6: listings with sha256 of every file under `research/checkpoints/m5_70/` and `m5_73/run/` and of the imported scripts, before the first control and after the last process, identical; caches set to this run's folder, no bytecode written | one byte changed in a copied toy folder (derived) | every word |

### 8. Sizes, parallel shape, run rules and the cut order

**Units, independent of the machine:** a node-evaluation (one energy-and-gradient evaluation of (E1) per node; an energy alone counted as one); a local-Hessian point (one 30 × 30 local Hessian at one Gauss point and angle); a ring assembly (the Hessian of one resolution assembled once); a banded factorization (one Cholesky of a resolution's banded matrix), and a banded copy (one copy of it, made at every damped try); a triangular solve pair (path II's preconditioner applied once). A node is one radial node at one angle: A24 18024, B24 36024, A48 36048. The banded matrices: about $`1.75 \times 10^{5}`$ unknowns with a bandwidth of about 470 on A24 ($`8.2 \times 10^{7}`$ numbers), $`3.5 \times 10^{5}`$ and 470 on B24 ($`1.6 \times 10^{8}`$), $`3.6 \times 10^{5}`$ and 950 on A48 ($`3.4 \times 10^{8}`$).

**A run of path I at its caps:** 231 Hessians (200 damped and 31 exact), 6200 energies (31 tries per damped step), 6431 banded factorizations and 6200 banded copies; so 6431 node-evaluations and 1386 local-Hessian points per node, and 231 ring assemblies.

| Part | Runs | At Caps |
| --- | --- | --- |
| path I on A24 | 9: the two record kicks at s = $`10^{-2}`$ and $`10^{-1}`$, the second sign, the two code-control runs, the two second-seed runs | $`1.04 \times 10^{9}`$ node-evaluations, $`2.25 \times 10^{8}`$ local-Hessian points, 2079 ring assemblies |
| path I on B24 | 3: the two record kicks, the second sign | $`7.0 \times 10^{8}`$, $`1.5 \times 10^{8}`$, 693 |
| path I on A48 | 3: the same | $`7.0 \times 10^{8}`$, $`1.5 \times 10^{8}`$, 693 |
| path II on A24 | 2: the two record kicks | $`5.8 \times 10^{8}`$ (15000 evaluations, then at most 61 Hessians and 930 energies each), $`1.3 \times 10^{7}`$, 124; 30000 triangular solve pairs, 2 preconditioner factorizations |
| carries and pre-tests | 3 resolutions | under $`10^{7}`$ node-evaluations; 6 vector recomputations by the read's code; 3 counts (L5) |
| C-7 | 2 runs on A24 at path I's caps (s = $`10^{-2}`$ and 1), counted on the full grid | $`2.3 \times 10^{8}`$ node-evaluations, $`5.0 \times 10^{7}`$ local-Hessian points, 462 ring assemblies |
| other controls | toys, synthetic fields, constructed blocks | under $`10^{8}`$ node-evaluations, $`10^{7}`$ local-Hessian points |
| **all, at caps** | 19 runs | **$`3.3 \times 10^{9}`$ node-evaluations, $`6.0 \times 10^{8}`$ local-Hessian points, about 4100 ring assemblies, $`1.1 \times 10^{5}`$ banded factorizations and $`1.1 \times 10^{5}`$ banded copies** |

**Memory, as a rule.** Local Hessians are assembled element by element and never held whole. A run holds at most two banded arrays of its resolution (the matrix and the shifted copy, factorized in place) besides fields of order 100 numbers per node. The launcher starts a run only while the sum of the declared banded arrays of the running runs stays under a fixed number of values set at the launch from the machine's memory and recorded with the scripts' hashes; a run that would pass it waits.

**Parallel shape.** One single-threaded process runs C-10's first listing, the timing unit, C-1 to C-5, C-8 and C-9, then the carries and pre-tests on the three resolutions, in that order. Then a pool of at most 12 single-threaded processes, one per run, longest first: the A48 runs, the B24 runs, then the A24 runs, path II and C-7's two runs (C-7 guards only the words it alone can reach, so it need not precede the record runs). The kicks, the signs, the amplitudes and the resolutions are independent and run in parallel. Then one process for the readers, the words, the summary, the figures and C-10's second listing.

**The timing unit and the projection** (before any control): 20 energy-and-gradient evaluations, 2 Hessians (local Hessians, ring assembly) and 20 banded factorizations and copies on A24 and on A48, on toy fields of the same size; wall times and counts only, nothing read, the state discarded. The projection: the slowest run at its caps (an A48 run), and the total over 12 slots with the memory rule, the larger of the two, against 30 hours.

**The cut order,** once, before the controls, while the projection passes 30 hours. At the slow end of the timing unit the larger term is the slowest run (an A48 run with the serial part before the pool), which no cut of other runs shortens; so while that term passes 30 hours the first step is (A) the damped cap to 100 on A48 (a descent needing more reads NOT CONVERGED there), then (B) the damped cap to 100 on B24. While the total over 12 slots passes, the steps in this order: (1) the second sign on B24 and A48 (the print of the two signs then on A24 alone); (2) the second seed (the seed dependence no longer read); (3) the s = $`10^{-1}`$ runs (the amplitude no longer read); (4) path II (the endpoint word then says "one route"). Never cut: the controls (the code-control runs of C-6 and the runs of C-7 among them), the carries, the record kicks at s = $`10^{-2}`$ on A24, B24 and A48. If the projection still passes 48 hours when the list is spent, the go does not start and the plan returns for an amendment; what does not fit is named for the roadmap's COMPUTE HELP WANTED table.

| Run Rule | Standard |
| --- | --- |
| scripts | copied and hashed at the launch; the hashes in the summary |
| stored files | read only; each profile's sha256 checked against its end file before it is read; C-10 |
| checkpoints | every run saves its state (field, λ, counters, the energies so far) every 10 steps and at any stop; a resume continues from it with the same arithmetic |
| the wall cap | 48 hours from the go; a running run is saved and reads CUT; nothing needs a decision mid-run |
| a code fault | an exception, or a value that is not finite where a finite one is required: a guard is written that changes no arithmetic of an evaluation that did not raise, and the run repeats from the start; both reads are kept; the record is the second read when every number the first completed is identical in the second, the first otherwise, with the differences listed |

### 9. The two tests of the zero-coupling trend and the separate read: out of this task

| Item | Here | Reason | Filed |
| --- | --- | --- | --- |
| a separable ansatz at zero coupling for $`-\tfrac{1}{2} (\ell / \nu)^2`$ | out | a derivation in symbols on the closed form of zero coupling, checked by the read's blocks on the zero-coupling ends; it shares no instrument with the kick (no polar grid, no descent), and its known answers and controls are of another kind | a short task of its own, to be opened as a roadmap row after this task, with the next items |
| a quadratic term acting only on the minor block | out | a change of the functional: its form and coefficient are in a document of the author not read on OpenWave, and it needs new line solves and a new Hessian read at zero coupling | the same short task, after the author has written the term |
| the sign of the kinetic operator of record on the lowest two vectors | out | it needs the map of the entries of (1') off the spatial block to the covariant tensor, which the record does not fix (M5.73 question 1); the author states it is not needed for the kick | the same short task, after the author has fixed the map |

None of the three enters a word here.

### 10. Questions open to the author

The words of § 6 are given under these defaults; an answer that comes after the run is recorded as a dated note and changes no word.

| # | Question | Default |
| --- | --- | --- |
| 1 | Is "the endpoint's spectator split" read as the change of the two spectator eigenvalues (the director-like, vacuum 1, and the time-like, vacuum g = 3) in the core, averaged and at its largest (E6)? | yes |
| 2 | Which feature of the author's control lets an endpoint keep a spectator split while the pair-to-spectator amplitude decays: two spectator axes of equal vacuum eigenvalue, another term, or something else? | the words as fixed |
| 3 | Is "the two spectator choices" the comparison meant, with both choices kicked (the pair-to-director vector and the pair-to-time vector at 3/2), and the two signs of one kick run as a code control and a print, since a turn of 120° and the flip of the spectator axis map them onto each other? | yes: both kicks run, both comparisons reported as in §§ 6 and 7 |
| 4 | "Which axis the endpoint picks": each kick's descent keeps its own spectator axis by the flip of the other one, so the run reads the sector each descent stays in (with a common perturbation of $`10^{-6}`$ that lets it leave) and whether each endpoint is a minimum against the other choice (§ 5). Is that the readout meant? | yes |
| 5 | The separable ansatz, the quadratic term on the minor block and the sign of the kinetic operator of record in one short task after this one, the term and the map as the author writes them (§ 9)? | yes |

### 11. Plan-time probes

Run on toy fields (the closed form of zero coupling at IE's seed, with random or constructed perturbations; never a stored line displaced along a stored vector), on constructed problems and in symbols; local, not tracked. No kicked state of the stored line was formed or evaluated, and no relaxation started from it.

| # | Read | Consequence |
| --- | --- | --- |
| P1 | a prototype of (E1) on grid A's radii at 8 and 16 angles, on the closed form, against IE-G by the read's code: $`3.9 \times 10^{-16}`$ relative; its gradient against central differences on a toy of 40 radii: $`10^{-9}`$ to $`10^{-7}`$ on entries above $`10^{-5}`$, up to $`5.8 \times 10^{-4}`$ on entries of $`4 \times 10^{-8}`$ (difference noise) | the grid and L1; C-1, C-2 |
| P2 | the cost of one energy-and-gradient evaluation, of the read's local Hessian per point at sector points, of a count over ring blocks and of a banded factorization (one thread; the rates are kept with the probes, not here) | § 8 |
| P3 | the cost of the ring assembly's kernel at 16 and 32 angles (kept with the probes) | § 8 |
| P4 | a rough toy (every harmonic, amplitude 0.3 of $`b_0`$): the flips of the director axis and of the time axis leave (E1) unchanged to the bit; a rotation by one grid step changes it by $`1.4 \times 10^{-15}`$ (16 angles) and $`8.3 \times 10^{-15}`$ (32); by ⅛ to ½ of a step, by up to $`4.4 \times 10^{-3}`$ | the symmetries of § 3, (E7), C-6, the rotation not held |
| P4b | a smooth toy (numbers up to 3, amplitude 0.3 of $`b_0`$): the rotation diagnostic at half a step is $`3.9 \times 10^{-2}`$, $`1.1 \times 10^{-4}`$, $`4.1 \times 10^{-8}`$ at 8, 16, 32 angles | the flag AT THE ANGULAR LIMIT |
| P5 | the read's `continuation`, unchanged, on a chain two-well of 200 nodes (caps 300 and 30, the decrement bar $`10^{-24}`$): symmetric, both signs at mirror endpoints (energies equal to the bit, distance $`2.1 \times 10^{-17}`$, 37 damped and 5 exact steps) with a common perturbation not mirrored; tilted by $`10^{-5}`$, energies $`8.4 \times 10^{-5}`$ relative apart, distance $`1.1 \times 10^{-5}`$; tilted by $`10^{-3}`$, one endpoint for both signs; a stable chain returns (13 exact steps) | path I, its caps, C-5 |
| P6 | block-diagonal toys: the spectator part of (E1) does not depend on the pair block (to round-off, on A16, A32, B16 and 64 angles); a turned spectator vacuum costs $`1.0 \times 10^{-3}`$ on grid A and $`2.5 \times 10^{-4}`$ on grid B (the same at 16, 32 and 64 angles: a radial grid error) | (E5); the turn not held |
| P7 | a constructed field carrying the kick's whole family at order-one size (the line's frame turned toward the director in the core by up to θ₀ with the 3/2 pattern), at 12 to 48 angles against 96: at θ₀ = 1, the weight at the two top numbers $`1.4 \times 10^{-3}`$ (12), $`7.0 \times 10^{-5}`$ (16), $`3.1 \times 10^{-11}`$ (24), below $`10^{-17}`$ (32, 48), the energy within $`1.5 \times 10^{-11}`$ on 24; at θ₀ = 2.5, $`4.6 \times 10^{-3}`$ (16), $`7.1 \times 10^{-7}`$ (24), $`2 \times 10^{-20}`$ (48); at θ₀ = 0.3, 24 angles exact to round-off | 24 and 48 angles |
| P8 | the costs at 24 and 48 angles: energy and gradient, the ring assembly's kernel, the banded factorization and its copy (kept with the probes) | § 8 |
| P9 | the read's `continuation`, unchanged, on a toy of the grid family: the prototype of (E1) on the axis and 30 radii from $`10^{-3}`$ and 6 angles, the toy line of zero coupling at H-2's coupling (lowest values −267 and −185 in the metric), kicked ± by a constructed 3/2 pair-to-director harmonic, n = 0, the Hessian by difference quotients: 200 damped steps each, no switch to exact steps, the energy from $`6.95 \times 10^{-5}`$ to $`2.15 \times 10^{-5}`$; the − sign the image of the + sign by $`\mathcal D`$ to the bit; under the turn by $`2\pi/3`$ the + state lies 0.43 of its change from the toy line away from the − state, although the turn moves the gradient by $`10^{-15}`$ only: round-off moved the toy's descent by order one | C-6: the director flip at the bit level, the turn a print; § 4 |
| P10 | a constructed field with the toy line's core displaced by 0.01 and 0.1 off the axis, on grid A at 24, 48 and 96 angles: at 0.1 the energy on 24 angles $`2.4 \times 10^{-4}`$ from 96 and $`1.1 \times 10^{-5}`$ on 48, the weight at the family's top members $`5.0 \times 10^{-8}`$ and $`2.7 \times 10^{-11}`$, the rotation diagnostic $`4.1 \times 10^{-4}`$ and $`2.3 \times 10^{-5}`$ of the energy; at 0.01 the energy within $`10^{-6}`$ | the angular flag (§ 4) |

The audit's own toys were rerun at the fold: on a toy line with a constructed 3/2 harmonic, the + start turned by $`2\pi/3`$ equals the − start within $`8 \times 10^{-16}`$ of the kick (16 angles) and $`1.9 \times 10^{-15}`$ (48), the time flip leaves the + start unchanged and the gradient's time-odd entries are exactly 0; on the pin, the path through diag(2, 2) reads 0, 0.5, 2.0, 0.5, 0.

### 12. Not blind

Read before the plan was written: the author's two answers (the archived files of discussion comments 20375900 and 20379836), the stub, the task pages and findings of M5.70 and M5.73, and from the stored end files of key H-2 on the five grids: the values at ν = 3/2 (the three below the band on each grid), their contents, the counts per rung, the continuation records, the line's energies, $`\rho_{0.9}`$ and the profiles' shapes. Nothing of the stored line was displaced, no kicked energy was evaluated, and no relaxation started from it.

Known before the run, by construction: the two signs of one kick are images of each other under the flip of its spectator axis and under the turn by $`2\pi/3`$, so their comparison is fixed in exact arithmetic and serves as a code control at the bit level of the director flip and as a print under the turn (C-6, P9); each kick's descent stays in its own spectator sector by the flip of the other axis, except through the common perturbation (§ 5); the line cannot pass the end test, so no record kick reads RETURNS TO THE LINE, and once L4 is met the pre-test cannot give DOES NOT FALL; the driver's exact steps take no energy test, so an endpoint is not guaranteed to lie below its start (the flag ENERGY ROSE). Known from the toy P9, with what it is: a toy of 30 radii and 6 angles with a difference-quotient Hessian, whose descent reached no endpoint within its cap; under the turn by $`2\pi/3`$, which moves the gradient by $`10^{-15}`$ only, its + state ended 0.43 of its change away from its − state. It warns that the descent may be sensitive to perturbations at the level of round-off, so that an endpoint may be one member of a family; hence one continuum field for $`n`$ on every resolution and the second seed (§§ 3, 6). Known as the author's statements: the expectation and the calculation it cites (an escape into a split of the spectator axes, the pair-to-spectator amplitude decaying to about $`10^{-6}`$, equivalent spectator axes), before this plan; (E5) was written with them known, and nothing rests on it. Not known: whether each descent ends on the three resolutions, at which drop, with which split, residual, tilt and sector, whether the two routes agree, and whether the two spectator choices end at equal drops.

What guards against steering: the grid, the functional, the bars, the caps, the band, the amplitudes, the seeds, the readouts' formulas, the agreement rule across resolutions and the words were fixed here before any kick; every bar rests on a constructed problem, a toy or the read's own numbers, never on a kicked state; no readout is chosen after the run, and no word is reachable by a choice left free.

### 13. Not computed

| Item | Why |
| --- | --- |
| the separable ansatz, the quadratic term on the minor block, the kinetic operator of record | § 9: one short task of its own, a roadmap row to open after this task |
| an endpoint's stability against bending and helical perturbations; its Hessian beyond the counts at three shifts | the cross-section only (§ 1) |
| the − sign of the pair-to-time kick | the image of its + sign under the time flip and the turn by $`2\pi/3`$ |
| a displaced core whose angular error lies below the flag (rotation diagnostic under $`10^{-2}`$ of the drop) | not flagged; it is seen in the spread across resolutions ($`e_E`$) and in the rotation diagnostic, printed at every endpoint (§ 4) |
| the inner cut varied (grids B′, C′); grid C | the budget (§ 8); a change gathering at the inner cut reads NOT RESOLVED IN THE GRID |
| other keys, ε = δ/30, other walls | the object of the author's ask; the budget |
| the time evolution, any kinetic term | a descent of the static functional (§ 4) |
| a value of the continuum functional; the global minimum | the words license a local minimum of (E1) within the band |
| the release candidate the author cites | not downloaded, not read |

### 14. Amendment 1 (2026-12-15 UTC: after the go, before the scripts were frozen and before anything ran on the stored line)

**What was found.** Three rules of this plan could not be met by correct output, or missed what they were written to read. They were found when the code was audited in a fresh context before the run, on toys and constructed problems.

| # | Rule As Written | What Was Found |
| --- | --- | --- |
| 1 | § 4: "an exact step raised the energy, or the endpoint lies above its start \| the flag ENERGY ROSE", which blocks FALLS (§ 6) | near a minimum the last exact steps change the energy by less than the round-off of its evaluation (on toys of the planned size the summed energy carried a relative round-off of order $`10^{-15}`$, and a last exact step moved it by order $`10^{-16}`$), so a comparison with no bound can flag a descent that is correct and take FALLS from it |
| 2 | C-9 (d): "(E7) finds α within $`10^{-8}`$ of a step and d below $`10^{-12}`$", with (E7) "refined by golden-section search to $`10^{-8}`$ of a step" | d grows linearly with the error of α, so a refinement to $`10^{-8}`$ of a step leaves d of order $`10^{-10}`$ at a shift that is not a point of the scan; the two bars hold together only at a point of the scan, where the second holds by construction |
| 3 | (E7): "the minimum over α taken on the $`N_\varphi`$ steps and 16 subdivisions of each", with $`\mathcal R_\alpha`$ the spectral shift of the co-rotating samples (§ 5) | the shift by one turn reverses the antiperiodic entries of the co-rotating samples and returns the field only after two turns, so a scan over one turn covers half of the family of shifted copies: two endpoints that are shifted copies of one another through the second turn would have read as different |

**The amendment.**

1. The flag ENERGY ROSE is given when an exact step raises the energy by more than $`10^{-12} \ \lvert E_{\mathrm{line}} \rvert`$ of the run's resolution, or when the endpoint lies above its start by more than that. A smaller rise is recorded with its step and its size and is printed, with the measured round-off of the energy's evaluation beside it, and gives no flag. The bound sits above that round-off and four orders below the $`10^{-8} E_{\mathrm{line}}`$ of the rule of FALLS.
2. C-9 (d) reads: at a shift on a point of (E7)'s scan, α within $`10^{-8}`$ of a step and d below $`10^{-12}`$; at a shift off the scan's points, α within $`10^{-8}`$ of a step and d at most $`10^{-8}`$. Its failing input is unchanged. No rule of this plan reads d below $`10^{-4}`$.
3. In (E7) the minimum over α is taken over two turns: $`2 N_\varphi`$ steps with 16 subdivisions of each, then the golden-section refinement as written. The minimum over the first turn alone is printed beside it.

Nothing else of the plan changed: no word, no other bar, no grid, amplitude, seed, cap, control or size (the scan of (E7) is a reader's cost and does not move the sizes of § 8 at their printed digits). The amendment was made on the user's word, before the scripts were frozen: nothing had run on the stored line, no control had run at its own input, and no kicked state existed. The record prints every energy rise against both rules, C-9 (d) against both readings, and (E7) over one turn and over two.

### 15. Correction to § 14 (2026-12-15 UTC, recorded after the run)

§ 14 states that "no control had run at its own input" when the amendment was made. That was wrong. While the code was being built, and before the amendment was written, C-1, C-3, C-4, C-8 and C-9 had been run on inputs that the record later used, with readings the same to the printed digits or of the same order; C-5 had been started and had stopped on an error of its script; C-2 had been run on another input. None of them reads the stored line, so the other two statements of § 14 hold: nothing had run on the stored line, and no kicked state existed. It was found by the audit of the record.

What it bears on is C-9 (d). Its reading off the scan's points, d = $`4.3 \times 10^{-10}`$, was known when the bar there was changed from $`10^{-12}`$ to $`10^{-8}`$, so the change of that bar came after a reading that missed it, and not before any reading, as § 14 says. The reason § 14 gives for the change stands by itself: a search refined to $`10^{-8}`$ of a step cannot return a d below $`10^{-12}`$ there. The consequence is stated beside the words: under the bar as first written C-9 was not met, and since C-9 guards every word, both endpoint words would have read NOT DECIDED ("a guarding control not met") in place of NOT CONVERGED. No word that makes a statement on the line depends on it, since the run gave none.

## The author's answers of 2026-12-15 (UTC)

The plan's five questions (§ 10) went to the author as questions 2 to 6 of the post of 2026-12-15 ([discussioncomment-20408913](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20408913)), whose question 1 belongs to [M5.71.2](m5_71_2_task_details.md). The answer ([discussioncomment-20415072](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20415072); [thread record](m5_32_convo.md); evidence, not resolution) came before any run and closed with "Go ahead with M5.74 on your defaults, with Q1 and Q3 read as above." No word, bar, control, grid or size of §§ 1 to 13 changed.

| § 10 | Post | The Author's Answer | What It Changed In This Plan |
| --- | --- | --- | --- |
| 1 | Q2 | "Yes: the change of the two spectator eigenvalues (vacuum 1 and g = 3) in the core, averaged and at its largest." | the default confirmed (E6) |
| 2 | Q3 | Something else, "and our clause does not transfer". The author's control was a compact four-component core, $`Q = f(r) (S \cos\varphi + T \sin\varphi)`$ with an invariant soft potential $`\lambda (\lVert Q \rVert^{2} - 1)^{2} / 4`$: "Its spectator eigenvalues vanish in the vacuum, and a proper rotation in the spectator plane maps one choice onto the other. That symmetry is what made the two axes equivalent there. The split then grew spontaneously (gap 1.41) while the pair-to-spectator amplitude fell to 2×10⁻⁶." At the key of the kick the vacuum eigenvalues differ (1 and 3), "so no such rotation exists", and the sentence on equivalent axes "was stated for the control, not for the key. Keep the words as fixed." | the default confirmed: the words of § 6 stay as fixed; the sentence "The two spectator axes are equivalent, and the action selects neither" is read as a statement on the control, not on key H-2; the dated opinion below |
| 3 | Q4 | "Yes: both spectator choices kicked at 3/2. The two signs of one kick are run as a control of the code and a print, as the turn and the flip map them onto each other." | the default confirmed (§§ 3, 6, C-6) |
| 4 | Q5 | "Yes: the sector each descent stays in, and whether each endpoint is a minimum against the other choice." | the default confirmed (§ 5) |
| 5 | Q6 | "Yes, as one short task after the kick, with the term and the map as written in our reply to M5.73." | the default confirmed (§ 9) |

**The author's dated opinion, before any run.** With the answer to question 2 of § 10 (question 3 of the post) the author added: "We add a dated note, as an opinion (**H**): we now expect DIFFERENT, with the director-like choice (vacuum 1, nearer the pair) falling further." It speaks on the comparison of the two spectator choices only; the fall and the split of the expectation registered on 2026-12-14 are not withdrawn by it. Both statements stand in the record, each with its date, and the table of § 6 keeps reading the outcomes against the registered expectation. Against the dated opinion, "falling further" is read as the larger drop, $`\Delta E_{\mathrm{dir}} > \Delta E_{\mathrm{time}}`$, both drops being printed by § 5:

| Outcome Of The Two Spectator Choices | Against The Registered Expectation (2026-12-14) | Against The Dated Opinion (2026-12-15) |
| --- | --- | --- |
| EQUAL | agrees | differs |
| DIFFERENT, the drop of the pair-to-director kick the larger | differs | agrees |
| DIFFERENT, the drop of the pair-to-time kick the larger | differs | differs in the direction |
| NOT DECIDED | no statement either way | no statement either way |

## What a plan has to settle

Each point is settled in the TASK PLANNING above.

1. **The grid and the functional.** The co-rotating polar grid on the read's radial grids at 24 and 48 angles, (E1) as IE-G extended in angle, the wall held, the axis node a constant lab matrix, the third dimension uniform; the carry with its five checks on each of the three resolutions (§§ 1, 2).
2. **The kick.** Both spectator choices kicked (the pair-to-director and the pair-to-time vectors), the − sign of the first as a code control and a print, fixed by two symmetries in exact arithmetic, two amplitudes on the base grid, a common perturbation that lets a descent leave its sector; the pre-test on (E1) and on M5.73's lab-frame evaluation (§ 3).
3. **The relaxation.** The read's damped-Newton driver unchanged as the record path, with the energy recorded at every step; a preconditioned L-BFGS as the second path on the smallest size; the band and the end test, the caps, and what is recorded without an endpoint, after an energy rise, at the wall, at the grid's angular limit or at the inner cut (§ 4).
4. **Words fixed before the run.** For the energy and the endpoint of each kick and for the two spectator choices, with their bars, the agreement rule across resolutions and what they do not license; how each outcome stands against the author's expectation (§§ 5, 6).
5. **Controls that can fail.** C-1 to C-10, among them the symmetries reproduced by the code, a return on (E1) itself, a constructed two-well with mirror endpoints and its broken version, the count on blocks that are not sector points, the readers on synthetic fields (§ 7).
6. **The run budget.** About $`3.3 \times 10^{9}`$ node-evaluations at every cap against one go of 48 hours, the plan's aim of 30, the memory rule, the pool shape and the cut order (§ 8).
7. **The two tests of the zero-coupling trend and the read of the kinetic operator of record.** Out, with the reasons, filed as one short task (§ 9).

## TASK REVIEW (2026-12-15 UTC; approved 2026-12-16)

**Task Duration:** 05:54 (from the go to the review; one go, one read)
**Usage Cap Triggered:** NO

**Results.** The run went through from one frozen set of scripts: 20 runs, the ten controls met, each failing input failing, the stored files of M5.70 and M5.73 unchanged. Each of the 17 kicked runs spent its damped cap with no endpoint ([findings](m5_74_findings.md)).

| Read | Status |
| --- | --- |
| The endpoint of each of the two kicks: NOT CONVERGED | ✅ measured; the words rest on three readings of the plan, each listed with what the other reading gives (findings § 3) |
| The energy of each kick, and the two spectator choices: NOT DECIDED | ✅ measured |
| Against the author's registered expectation (2026-12-14) and the dated opinion (2026-12-15): no statement either way | ✅ by the plan's tables |
| On more angles, after the words: the 13 stops of path I that started with the common perturbation had risen from their start, so their fall on the run's own grid came from sampling the energy at the same angles that carry the field | ⚠️ a read with no word (findings § 8b), confirmed by an independent evaluation at six of the stops |
| On more angles, after the words: the kick without the perturbation fell to 1.8e-06 of the line's energy below the line, and path II to 1.3e-03 | ⚠️ the same read; neither is an endpoint |

![The energy below the line along every descent, against the damped step, on the run's own grid](../plots/m5_74_descent.png)

**Issues / blockers.**

| Issue | Family |
| --- | --- |
| The energy was sampled at the angles that carry the field, so fine angular detail read cheaper than it is; the plan's second evaluation of the energy showed it, and the first form of the findings page did not say so | resolution mistaken for accuracy |
| § 14 stated that no control had run at its own input before the amendment; several had, the one whose bar changed among them. § 15 corrects it. Under the bar as first written the two endpoint words would have read NOT DECIDED | unvalidated instrument |
| The descent was slow where it was right: the kick without the perturbation crept for its whole cap, while the second route fell about a thousand times further in 65 evaluations and stopped on a stalled line search | artifact read as result |

**Checks of the record.** The numbers check found no wrong value. The audit of the record found no blocker and 6 major points, its recheck 3 more; all were folded, and the last fold was not checked again.

**Deviations from plan.** Amendment 1 (§ 14) with its correction (§ 15); the script split into two files; the readings of findings § 11, three of them laxer than the plan's words.

**Action needed.** The same question with an energy that cannot fall by its sampling: [M5.75](m5_75_task_details.md). The two tests of the zero-coupling trend and the kinetic operator of record (§ 9): [M5.76](m5_76_task_details.md). The results go to the author in one post.

**Scope**: 17 descents of the discrete functional (E1) at one key and one wall, each stopped at its step cap; no statement on where the line ends, which axis it picks, the equality of the two choices, the continuum, or a motion in time.

**Findings.** The kicked ½ line reached no endpoint on any grid. Most of the apparent fall in energy came from sampling the energy too coarsely in angle; the second route's fall, about 0.13 percent of the line's energy, held on finer sampling, so states of lower energy than the line lie near it. The author's expectation was neither supported nor contradicted.

**Research docs created / updated.** [`m5_74_findings.md`](m5_74_findings.md); [`m5_74_summary.json`](../data/m5_74_summary.json); the scripts [`m5_74_kick.py`](../scripts/m5_74_kick.py), [`m5_74_run.py`](../scripts/m5_74_run.py), [`m5_74_report.py`](../scripts/m5_74_report.py), [`m5_74_angles.py`](../scripts/m5_74_angles.py); the figures [`m5_74_descent.png`](../plots/m5_74_descent.png) and [`m5_74_sections.png`](../plots/m5_74_sections.png); this page.
