# M5.71.4: entities that can stretch, in an elastic medium, against the clock law

> Opened 2026-12-17 as the fourth task of the series [M5.71](m5_71_task_details.md) (the medium under the field), on the user's decision at the review of [M5.71.3](m5_71_3_task_details.md). Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). It follows from what M5.71.3 found: a rigid entity cannot give the field's clock law, because its split is part of its shape and cannot grow with the charge.

**Status: planned on 2026-12-17, audited, rewritten, rechecked and revised (§ 9); the user's go given the same day; amended once before the freeze of the script (§ 10) and once after the words of the first read (§ 11).; run on 2026-12-17 in two reads, the second the record: [findings](m5_71_4_findings.md), [summary](../data/m5_71_4_summary.json).** A derivation at the desk: symbolic algebra and short scripts, minutes of compute. The results go to the author in one post with those of M5.71.3; on the user's decision this plan is not posted before the run.

## The question

What an entity has to be able to do, and what its surroundings have to do to it, for a medium to carry the field's clock law: the split of the minor axes growing as the square root of the charge, at a rate the medium fixes. And whether such a clock keeps: whether the medium has a wave at the clock's rate that could carry its charge away.

## What the author's papers already give

Read as text, with their own grades (S derived or computed, C conditional, H hypothesis, O open): the review at version 3.0 and "The de Broglie clock" at version 4.0, both of 2026-12-15 ([`_CITATIONS.md`](../../theory/_CITATIONS.md)). Evidence, not resolution; none was reproduced before the run.

| What Is Stated | Place | Its Use Here |
| --- | --- | --- |
| labelled paths, "the comoving coordinates of continuum mechanics", are "the effective theory of fluids, solids and supersolids" | review, Sec. 13.2 (S for the structure) | an elastic medium is already one of the author's candidates, G1. That the deformation $`F`$ of § 1 is its spatial part for one entity is this plan's reading |
| the unbroken "internal minor rotation" of the labels is "an internal twin of the clock (H: a candidate for a conserved internal charge)" | review, Sec. 13.2 | the second charge of (N2); the identification is this plan's reading |
| "With the medium's displacement ξ as the vector potential and an auxiliary microrotation locked to ½∇×ξ", incompressibility gives "exactly two transverse modes"; "a relative pin raises the optical gap while keeping the photon massless" | review, Sec. 13.3 (S, C) | the lock of § 1 and the waves of part 6: the same medium, with a body that can also stretch |
| "clock branch protected: tilts gapped, rotor barred" by a "Cosserat optical gap (C)" | review, Table 4 | parts 3 and 5 |
| the clock branch "holds only where charged tilts are gapped or the long axis is pinned, since otherwise the charge passes to a tumbling rotor" | review, abstract | B5, part 5 |
| five options for the twist about the long axis: gauge, free, pinned with its gap above the clock, pinned with its gap below, free and synchronized (the last marked H) | review, p. 78 and Table 7 (S, C) | part 3 asks which option each of the two charges of (N2) takes |
| "The price is leakage (S). Massless modes that carry the charge let a broad cloud take it at vanishing cost. A mode gap above ω, or a quantized sector, is needed"; a core localizes only with "a topological sector, or an attractive nonlinearity of Q-ball type" (S for the algebra, O for a field theory); and a free twist must "close its open torsional channel at the clock rate" (C) | clock paper, § 4.2; review, p. 78 | part 6, and the sign of part 4 |
| "A medium with a rest frame needs its light and matter speeds tuned to" one part in $`10^{11}`$ | review, Sec. 13.1 (C) | printed beside the speeds of part 6 |

## TASK PLANNING (2026-12-17; the words are fixed before the run)

**Scope.** One entity with a shape and an orientation, and its surroundings; the conditions B1 to B5 and the law, by the rules of [M5.71.3](m5_71_3_task_details.md) §§ 4 and 5 with the reading of B2 fixed in § 2; the count by its § 6; the small waves of a medium of such entities. Mechanics only. Not in scope: a lattice in motion, a mean field over many entities, any number in M5's units.

**Definition of done.** Every claim of § 4 given its word, or recorded as not shown with the step named; the prints and the map of part 6; every check of § 5 met or recorded with what it withholds; the findings page, the summary and one plot written; the doc checker clean.

**Gating.** The audit; the user's go. **Run budget.** None: desk work, one process, minutes.

**Blindspot pass.**

| Family | Risk Here | Answer |
| --- | --- | --- |
| unfalsifiable check | the probes of § 7 already hold the algebra of parts 1 to 5 | said there; each step has an altered input that fails it; part 6 was not known before the run beyond one probe |
| artifact read as result | a minimizer that stops above the clock, read as the least state (it happened before the freeze of M5.71.3) | the clock state is always a candidate; a start counts only with a converged gradient |
| wrong diagnostic for the regime | the pattern read in the body's own frame, where no turn in space moves it (the first version of this plan) | the field is read from the stretch in space, (N4) |
| ceiling-to-point creep | a relation of one spring law, or an empty band of one set of stiffnesses, read as a property of the medium | a relation counts only for every law; part 6 gives a map and no word for "the medium" |

**Consumers.** The post to the author with M5.71.3; the author's choice of the next candidate; the series' test of value.

**Research body.** One script `m5_71_4_stretch.py` in [`../scripts/`](../scripts/); the summary `m5_71_4_summary.json` in [`../data/`](../data/); the findings `m5_71_4_findings.md` beside this page; the plot `m5_71_4_clock_and_waves.png` in [`../plots/`](../plots/) (the energy of each member against the charge; the waves of (N5) with the clock's frequency; the map of 6c).

### 1. The entity and its surroundings

A small body deforms uniformly: a point at $`X`$ in the body sits at $`F X`$, $`\det F \gt 0`$. With $`m`$ the second moment of its mass, the same about every axis,

```math
T = \tfrac{m}{2} \ \mathrm{tr} \left( \dot F^{T} \dot F \right) , \qquad F = B \ U , \qquad B = \mathrm{the \ turn \ of \ the \ body} , \qquad U = U^{T} \gt 0 \qquad (N1)
```

In the cross-section, $`F = R(\alpha) \ \mathrm{diag}(p, q) \ R(- \beta)`$: the stretch stands at the angle $`\alpha`$ in space and $`\beta`$ in the body, and the body is turned by $`\chi = \alpha - \beta`$. The split is $`\delta = p - q`$, zero at rest, where $`p = q = 1`$, as the static split is zero in the author's convention of 2026-12-13. For an energy of $`p`$ and $`q`$ alone there are two conserved charges, the angular momentum $`L`$ and the circulation $`C`$:

```math
L = \frac{\partial T}{\partial \dot\alpha} , \quad C = \frac{\partial T}{\partial \dot\beta} \qquad (N2) , \qquad T_{\mathrm{turn}} = \frac{(L + C)^{2}}{4 m \ \delta^{2}} + \frac{(L - C)^{2}}{4 m \ (p + q)^{2}} \qquad (N3)
```

A pattern that turns through a body at rest ($`\dot\chi = 0`$) has $`L = C`$ and only the first term, with an inertia quadratic in the split. A body that turns as a whole without a split has $`L = - C`$ and only the second.

**The field** is read from the stretch in space, which a turn in space does move:

```math
Q := \left( F F^{T} \right)^{1/2} = B \ U \ B^{T} , \ \mathrm{up \ to \ its \ trace} \qquad (N4)
```

It stands at the angle $`\alpha`$ with the split $`\delta`$. It equals $`U`$ only for a body that has not turned. The readings $`F F^{T}`$ and $`\ln Q`$ are carried where a claim rests on an order beyond the first.

**The energy of the stretch.** Central springs of one law in every direction $`n`$ of the body, with rest length $`r_0(n)`$: $`W(F) = \langle f(\lvert F n \rvert / r_0(n)) \rangle_n`$, $`f(1) = f'(1) = 0`$, $`f''(1) = k`$. In the cross-section $`r_0 = 1`$. In three dimensions $`r_0(n) = \lvert \mathrm{diag}(1, 1, \ell) \ n \rvert`$ with $`\ell = 2`$, a body whose long axis is a line of its material. Two laws are carried, Hooke's $`\tfrac{k}{2} (r - 1)^{2}`$ and $`\tfrac{k}{8} (r^{2} - 1)^{2}`$, and the general one through $`k_3 = f'''(1)`$, $`k_4 = f''''(1)`$. This construction is the plan's.

**The surroundings.** Two ways to hold a body's turn, which are not the same:

| The Lock | Its Energy | A Common Turn Of All Bodies, The Medium At Rest |
| --- | --- | --- |
| to the medium's displacement, the review's "locked to ½∇×ξ" | $`\kappa (3 - \mathrm{tr} \ (B_{\xi}^{T} B))`$, $`B_{\xi}`$ the turn of the medium at that place; with the medium at rest, $`\kappa (3 - \mathrm{tr} \ B)`$, and $`2 \kappa (1 - \cos \chi)`$ in the cross-section | costs $`\kappa`$ per body |
| to the neighbors' orientation only | $`\tfrac{\kappa}{2} \sum (3 - \mathrm{tr} \ (B_k^{T} B_l))`$ | costs nothing |

The medium is taken at rest: its turning as a whole is excluded, as for a medium held at its far edge, whose inertia grows with the square of its size. Every word on the locked member names this. The turn of space and labels together about $`e_L`$, with the medium at rest, is the symmetry that leaves one charge, $`J = L + C`$; on a lattice it holds only to the order at which the lattice looks isotropic, an assumption named with it.

### 2. The readings fixed here

| Reading | Fixed As |
| --- | --- |
| the charge held | $`J`$ for the displacement-locked members, the only one they conserve; $`L`$ for the free and the neighbor-locked ones, the angular momentum that the author's answers name as the charge, with $`C`$ free to adjust. Those two conserve $`C`$ as well; a body whose inside rubs against itself would keep only $`L`$, and this is the reading taken. The other one, $`C`$ kept at the value of a pattern that turns through a body at rest ($`C = L`$), gives the locked member's energy and is printed beside; $`L`$ with $`C = 0`$ held for the irrotational one, the inside of a superfluid without a vortex |
| B2, on a body with an inner angle | the inertia is read at fixed charge: with the split held at each value of the family, $`I_{\mathrm{eff}} = J^{2} / 4 T_{\min}`$ ($`L`$ for $`J`$ where $`L`$ is held), $`T_{\min}`$ the least turning energy of the member at that charge; MET when $`I_{\mathrm{eff}}`$ is one nonzero constant times $`\delta^{2}`$ on the whole family $`0 \lt \delta \le 1`$ at $`p + q = 2`$ |
| ZERO AT EVERY CHARGE on the free member | read from the symmetry of the least state: the energy at $`\delta`$ and at zero compared at every charge of the law, not from a minimizer's small number |
| B5 | every variable of the body free, its tilt and its stretch relaxed together; the global least among the clock and at least 20 converged starts |

### 3. The members

| Member | The Body | Its Surroundings |
| --- | --- | --- |
| free | cross-section | none |
| neighbor-locked | cross-section, all bodies alike | the second lock |
| displacement-locked | cross-section | the first lock, $`\kappa / k = 10^{-2}, 1, 10^{2}`$ |
| irrotational | cross-section | none; $`C = 0`$ held |
| three dimensions, material axis | $`\ell = 2`$ | none; the first lock on the twist about the material axis only (the swing and twist of $`B`$ about it, $`2 \kappa (1 - \cos \psi)`$); the first lock in full |
| the medium | displacement $`\xi`$ and the body's small deformation $`P`$ (stretch and turn) at every place | part 6 |

### 4. The claims, with the expected words

Words of M5.71.3 §§ 4 to 6, by its rules. CONFIRMED is the word of an identity or a step: both sides built independently, reduced to zero in symbols, with a numerical side within $`10^{-10}`$ relative at 200 random points.

| Part | Claim | Expected | Rests On |
| --- | --- | --- | --- |
| 1 | (N3), and (N4) standing at $`\alpha`$ with the split $`\delta`$ | CONFIRMED | identities |
| 2 | free: the least state at fixed $`L`$ has no split (the body turns as a whole): B1, B2 LACKS, B3, B4 MET, ZERO AT EVERY CHARGE. Neighbor-locked, all alike: the same words | as stated | computed states; a step for the neighbor lock |
| 3 | displacement-locked: for every $`\kappa \gt 0`$ the least state at fixed $`J`$ has $`\chi = 0`$ and $`L = C`$; $`T = m \delta^{2} \dot\alpha^{2}`$; B1 to B4 MET, THE LAW. The field's raw kinetic term, $`\tfrac{1}{2} \mathrm{tr} \ \dot Q^{2}`$ times $`m`$, follows from (N1) for a body held at $`B = 1`$ and is not assumed. In the review's options (Table 7): the pattern's turn is free (ii); the body's is pinned, (iii) or (iv) as its gap $`\sqrt{2 \kappa / m}`$, read for a body at rest, lies above or below the clock's rate, printed | as stated | steps; the least state computed at three $`\kappa`$ |
| 3a | irrotational: $`I_{\mathrm{eff}} = m (p^{2} - q^{2})^{2} / 2 (p^{2} + q^{2})`$; B1, B3, B4 MET, THE LAW; B2 LACKS by its rule, with the same constant as part 3 at leading order printed | as stated | steps |
| 4 | the relaxed quartic of the split, with its sign, for the general law. Negative: the clock's rate falls with the charge, the attractive case | CONFIRMED; negative for both laws carried | a step |
| 5 | B5, material axis: no lock LACKS; twist lock LACKS; full lock MET above a threshold and LACKS below it. In the limit of small charge the pull on the tilt does not vanish and the threshold is $`\kappa_c = \tfrac{1}{2} m (\ell^{2} + 1) \Omega_c^{2}`$, with the stretch held | as stated; $`\kappa_c`$ CONFIRMED as a limit in symbols, and within 1 % of the computed threshold with the stretch held; the threshold with the stretch relaxed printed, within 5 % | computed states; a step |
| 5a | the cost: a texture of the long axis that is not the turn of a displacement costs the full lock an energy per body without a gradient in it; the neighbor lock prices it by gradients only | CONFIRMED | a step |
| 6 | does the clock keep its charge: the three steps below | 6a, 6b: $`D \ge 0`$ and HOLDS TOGETHER across $`e_L`$ for both laws carried, FLAT along it at $`A = 0`$; 6c: no expected word | steps; computed |
| 7 | the count: a relation among the field's inputs counts only if it holds for every law $`f`$; a difference, only for every law and under the three readings of $`Q`$. The relaxed quartic depends on $`k_3`$ and $`k_4`$. One relation holds for every central law, between the resistance to a change of size and to a split (in the cross-section $`k (8 S^{2} + \delta^{2}) / 16`$ with $`S`$ the change of the mean); in three dimensions it is the equality of the two elastic constants of such a solid. The field has no size variable, so it reaches no input of the field | nothing REMOVED; displacement-locked and irrotational: REBUILDS WITH MORE FREEDOM | steps |

**Part 6, the waves and the clock.** The medium per unit volume, $`G = \nabla \xi`$ and $`P`$ the body's own small deformation, both 3×3, with $`\mathrm{dev}`$, $`\mathrm{skew}`$ and $`\mathrm{tr}`$ the symmetric traceless part, the antisymmetric part and the trace:

```math
w = \mu_e \lvert \mathrm{dev}(G - P) \rvert^{2} + \tfrac{K_e}{2} \mathrm{tr}(G - P)^{2} + \mu_c \lvert \mathrm{skew}(G - P) \rvert^{2} + \mu_m \lvert \mathrm{dev} \ P \rvert^{2} + \tfrac{K_m}{2} \mathrm{tr}(P)^{2} + \tfrac{A}{2} \lvert \nabla P \rvert^{2} , \qquad t = \tfrac{\rho}{2} \dot\xi^{2} + \tfrac{m}{2} \lvert \dot P \rvert^{2} \qquad (N5)
```

$`\mu_c`$ is the lock to the displacement ($`\kappa`$ per body and per cell, $`\mu_c = \kappa / a^{3}`$), and $`A`$ the direct coupling of neighboring shapes, the one that gives the field its gradient term (M5.71.3's $`K a^{2}`$); it prices a gradient of the body's turn as well. The bodies of this part are round at rest, with no long axis of their own; $`e_L`$ is the axis the split turns about. The places sit on a lattice of spacing $`a`$, so every derivative along a wave number $`k`$ is the lattice's own, $`k \to (2 / a) \sin(k a / 2)`$.

A uniform clock at small charge is the uniform stretch wave itself: its split turns at half the frequency $`\omega_0 = \sqrt{2 (\mu_e + \mu_m) / m}`$. Whether a clock of finite size keeps its charge is read in three steps, each a statement on small charge and on (N5) only:

| Step | What Is Read | Words |
| --- | --- | --- |
| 6a | the bend of the stretch waves at long wavelength, $`D`$ in $`\omega = \omega_0 + \tfrac{1}{2} D k^{2}`$, in closed form, for $`k`$ along $`e_L`$ and across it | CONFIRMED for the closed form |
| 6b | its sign together with the sign of part 4. $`D \gt 0`$ and a rate that falls with the charge: the clock's frequency moves out of the band of its own waves, and a lump holds together (the sign condition of a focusing envelope; in three dimensions it does not decide the lump's own stability). $`D \gt 0`$ and a rate that rises: the charge spreads into stretch waves. $`D = 0`$: the charge neither spreads nor gathers along that direction at this order | HOLDS TOGETHER, SPREADS, FLAT, per law and direction |
| 6c | whether another wave of the medium has the frequency $`\omega_0`$ at some wave number $`k_*`$: the transverse waves of the displacement (the review's light), its longitudinal one, the body's turn. A lump of size $`R`$ reaches it only through its content at $`k_*`$, which for a smooth lump falls off faster than any power of $`k_* R`$. Which waves the turning split can feed at all is read from their symmetry about $`e_L`$ | NO CHANNEL (no wave there), or CHANNEL AT $`k_*`$ with the wave named |

| Parameter Of 6c | Values |
| --- | --- |
| units | $`\mu_e = K_e = 1`$, $`\rho = 1`$, $`a = 1`$ |
| the lock $`\mu_c`$ | 0, 0.3, 1, 3 |
| the body's own stiffness $`\mu_m = K_m`$ | 0.25, 1, 4 |
| the direct coupling $`A`$ | 0, 0.05, 0.2, 1 |
| the second moment $`m`$ | 0.08 (a body that fills its cell has $`\rho a^{2} / 12`$), 0.25, 1, 4 (heavier than a cell allows, to show where the channel opens) |

Printed beside the 192 points: the same for the second harmonic $`2 \omega_0`$, which the third-order terms of (N4)'s energy drive; the case of an incompressible medium (the longitudinal wave removed); the speeds of the two displacement waves at long wavelength and of the stretch waves, with the review's demand of one speed beside; the split at which each law's rate has fallen by 1 %. The record states the direction in which each parameter moves $`k_*`$, and a closed condition where one is found. No word is given for "the medium", and nothing is claimed on waves of higher order, on a lump actually built, or on times.

**What the outcome would mean.** By the series' rule, a level that gives the law, removes no input and predicts no difference rebuilds the field with more freedom, and the record says so. What would remain is a mechanism: where the kinetic term comes from, what bars the rotor and at what price, and whether light and a clock that keeps fit in one medium. Whether that is worth a further step is the author's to say, and it is asked in the post.

### 5. Checks

| # | Check | Known Answer, Bar | The Input That Fails It | Guards |
| --- | --- | --- | --- | --- |
| K-1 | (N1) to (N4) | symbols; 200 random points within $`10^{-10}`$ | $`U`$ read in place of (N4) on a turned body: it stands at $`\beta`$ | all |
| K-2 | an integrator of the free body, full $`F`$ | $`L`$, $`C`$ and the energy within $`10^{-10}`$ relative over 50 turns | the displacement lock on: $`C`$ drifts while $`J`$ holds | 2, 3 |
| K-3 | the averaged spring energy against a ring of masses tied to the center | 5 and 12 masses: the gap, no angle in the third order, and the quartic, within $`10^{-8}`$ relative | 4 masses: the gap depends on the angle | 2 to 4, 7 |
| K-4 | the readers of the law and of the conditions, written again here | they give the words of M5.71.3's `m5_71_3_readers.py` (sha256 `3a2b7b0984ff2c23f3b107722ad05988fd5e335c20baf428a8ed271e1eb7bf81`) on 20 synthetic records, its cache folder redirected | an inertia that does not vanish with the split: not the law | 2 to 5 |
| K-5 | the global least | a toy whose other state is lower by construction | the clock left out of the candidates, an unconverged start above it read as the least | 2, 3, 5 |
| K-6 | the tilt reader | M5.71.3's uniform tensor under the raw term, $`- 3/8`$ at leading order; and the full lock at $`\kappa = 0.1 k`$ with the stretch held, $`2 \kappa - m (\ell^{2} + 1) \Omega_c^{2}`$ within 2 % | the change of the inertia with the tilt left out: no pull, 0.200 in place of 0.072 | 5 |
| K-7 | the locked clock as a motion | from the clock point with the lock on, the pattern turns steadily and the split keeps its value within $`10^{-6}`$ over 50 turns | started with $`C = 0`$: not steady | 3 |
| K-8 | the waves | (N5) on a periodic chain of 64 places, written as a matrix in real space and diagonalized, against the formula, within $`10^{-10}`$; for a body without inertia the two speeds $`\sqrt{\mu_s / \rho}`$ and $`\sqrt{(K_s + \tfrac{4}{3} \mu_s) / \rho}`$ with the stiffnesses in series, 0.7071 and 1.0801 at unit values | the continuum's $`k`$ in place of the lattice's: off at the edge by a factor $`\pi / 2`$; the lock's term dropped on both sides at $`A = 0`$: three more waves at zero frequency | 6 |

A check not met after three tries gives no word to what it guards; between tries only a defect of the script changes. Seed 71411. The rules for a checked step, NOT SHOWN, code faults, the freeze and changes after a word are those of M5.71.3 (§§ 5 and 11). The law is read at its 17 charges, the tilts at $`J = 10^{-6}, 10^{-4}, 10^{-2}`$.

### 6. Not computed

| Item | Why |
| --- | --- |
| a lattice of such bodies in motion, a clock of finite size | it would test a derivation that first has to earn it; part 6 says what such a run would have to avoid |
| couplings of three or more entities, which could carry R-curv | a separate candidate (M5.71.3 § 2) |
| the sources of light, gravity, the scale between the entities and the field | walls of the series head |
| quantized circulation, the option of a synchronized vacuum | the members are classical, the medium is at rest |

### 7. Not blind

| Probe | Read At Plan Time |
| --- | --- |
| Q1, symbols | (N3); $`T`$ at $`\dot\chi = 0`$; the irrotational inertia; Hooke's $`V = \tfrac{k}{16} \delta^{2} + \dots`$ with the relaxed quartic $`- \tfrac{3}{1024} k \delta^{4}`$ |
| Q2 | the relaxed quartic of a general law, $`- \delta^{4} (3 k^{2} + 2 k k_3 - k k_4 + 2 k_3^{2}) / 1024 k`$, for the second law eight times Hooke's; the inertia of all three kinds of body rises with the tilt of the long axis |
| Q3 | (N5) at $`\mu_e = \mu_m = \rho = m = 1`$ in the continuum: with $`A = 0`$ and $`\mu_c`$ = 1 or 3, no wave between 1.85 (or 1.51) and 2.00 $`= \omega_0`$; at $`\mu_m = 4`$ or $`A = 0.2`$ a wave there, but only at $`k a`$ of 2 and more, where the continuum is not the lattice: on the lattice those crossings are gone |
| Q5, the lattice | at points off the grid, $`D \ge 0`$ at every one and zero for the two waves along $`e_L`$ with the split's symmetry at $`A = 0`$; a crossing only for a heavy body, $`m = 3`$ |
| Q4, symbols | the pull on the tilt, $`- m (\ell^{2} + 1) \Omega_c^{2}`$ at $`p = q = 1`$ |
| the audit | in its own three-dimensional construction at $`\ell = 2`$, the full lock failed at $`\kappa = 0.01 k`$ and held at 0.1, 1 and 100; the twist lock failed at each |

Every expected word of § 4 follows from these or from the definitions; the run certifies them and can change the ones that rest on computed states. That a deformed drop or a vibrating ring carries angular momentum this way is textbook mechanics; what is new to the series is its reading against the field's law, and part 6.

### 8. Questions this task prepares for the author

Asked in the post with the results: (1) whether a mechanism that fixes no number is worth a further step; (2) which candidate comes next; (3) whether the lock may hold the long axis too, since the lock that keeps the clock upright also prices every texture a displacement cannot follow, the hedgehog among them; (4) whether the displacement of the review's light and the body that carries the clock are meant as one medium.

### 9. Audit

The first version was audited by a second reader before any run: 2 blockers, 4 major and 4 minor findings, each folded. The blockers: the field was read from the stretch in the body's own frame, which no turn in space moves, now (N4); and the full lock was expected to hold the long axis at every stiffness, where it holds it above a threshold only, now part 5. The major ones of the first reading: the three-dimensional energies were not written (§ 1); the lock was not tied to the review's, and a lock between neighbors was not told apart from it (§ 1, part 2); a failing input that passed (K-3); B2 undecided on a body with an inner angle (§ 2). Part 6 was added in the rewriting, from the author's condition that a clock must not leak. The recheck of the rewritten plan found 5 major and 3 minor points, each folded: part 6 had asked only whether a wave exists near the clock's frequency and had cut a continuum at the lattice's edge, now its three steps on the lattice's own waves; the charge held on the neighbor-locked member was not fixed; the threshold of part 5 was confirmed against the wrong computed number; and the second value of K-6 could not fail. The last revision was not read again before the scripts were written.

### 10. Amendment 1 (2026-12-17, with the user's go, before the freeze of the script)

The script was written and tested on constants of its own, from end to end and with words. Nothing had been read at the plan's constants. Three checks carry no constants (K-1, K-4 and K-5: identities on general symbols, synthetic records and toys), so those tests had run them as they are, and the steps of each part that carry no constants as well. An audit of the script, which also read this plan's last revision, found parts 1 to 5 and 7 to hold and part 6 to need the corrections below. They are made here before any result of the run exists.

| # | The Plan's Words | What Was Wrong | The Amended Reading |
| --- | --- | --- | --- |
| 1 | part 3, "its gap $`\sqrt{2 \kappa / m}`$"; part 6, "$`\mu_c = \kappa / a^{3}`$" | the lock of § 1 is $`\kappa \chi^{2}`$ at small angle and (N1) gives $`m \dot\chi^{2}`$ | the gap is $`\sqrt{\kappa / m}`$, and $`\mu_c = \kappa / 2 a^{3}`$ |
| 2 | 6b, a word "per law and direction", expected HOLDS TOGETHER across $`e_L`$ | across $`e_L`$ the turning split is a mix of three waves, with weights 3/8, 1/2 and 1/8, two of which are not clocks; the sign of part 4 does not apply to them | the word is read along $`e_L`$ only, where the split is one wave with the bend $`A / m \omega_0`$: FLAT at $`A = 0`$, else by the sign of the quartic. Across $`e_L`$ the three bends are printed, with no word |
| 3 | 6b, "its sign together with the sign of part 4" | part 4's quartic is the free body's; a body held in a medium has another, since the medium also resists its change of size | the sign is named as the body's own nonlinearity; the quartic of a round body held in the medium at the stiffness ratio $`\mu_e / \mu_m`$ is printed beside for both laws, with the ratio at which its sign turns |
| 4 | 6c, "the lattice's own" wave number, scanned along a wave number $`k`$ | read on the axes only; along a diagonal of a cubic lattice the wave vector grows longer | $`q_j = (2 / a) \sin(k_j a / 2)`$ in every direction; five directions (along $`e_L`$, across it on an axis, the two kinds of face diagonal, the body diagonal) and a grid of the whole zone. NO CHANNEL needs no crossing in any of them |
| 5 | 6c, "which waves the turning split can feed at all is read from their symmetry" | the symmetry about $`k`$ alone keeps a wave the split cannot feed, the body's turn about $`k`$ | a wave counts only where it overlaps the turning split, the overlap printed; the others are listed beside |
| 6 | part 6, "the same for the second harmonic $`2 \omega_0`$"; K-6, "$`2 \kappa - m (\ell^{2} + 1) \Omega_c^{2}`$ ... 0.200 in place of 0.072" | a split that turns in a circle drives nothing at $`2 \omega_0`$ at second order; the number 0.072 came from another construction of the body | the selection rule is given as a step in place of the scan; K-6's second value is computed from the body of § 1, and the bar of its first value is 2 % |

**What it can change.** Parts 1 to 5 and 7: nothing. Part 6: 6b is read along $`e_L`$ only and may read FLAT, HOLDS TOGETHER or SPREADS; 6c may find a channel on a diagonal where the axes have none.

### 11. Amendment 2 (2026-12-17, with the user's go, after the words of the first read)

⚠️ Made after the words and the numbers of the first read had been read, under the rule of M5.71.3 § 11 that this plan takes over: a change after a word has been read needs the user's go and a dated amendment, with both reads kept.

**The first read.** It ended with its words. Seven checks were met. K-2 was not: its known answer held (the free body kept $`L`$, $`C`$ and the energy within $`4 \times 10^{-12}`$), but its failing input, the same body with the displacement lock on, was to show $`C`$ drifting while $`J`$ holds, and $`J`$ drifted by $`4.8 \times 10^{-3}`$. K-2 guards parts 2 and 3, so 63 words of the free, locked and irrotational members read no word, and 8 outcomes of the count read NOT DECIDED. Every other word read as expected.

**Why.** The failing input's starting state, a choice of the script, throws the body so hard that it turns inside out: $`\det F`$ falls below zero, outside the domain of § 1. There the average of the springs over a finite set of directions no longer keeps the symmetry that conserves $`J`$. From a start one fifth as strong, read outside the record, the body stays inside its domain, $`J`$ holds within $`10^{-14}`$ and $`C`$ drifts, as the check intends.

| What Changes | What Does Not |
| --- | --- |
| the starting state of K-2's failing input: one that stays inside $`\det F \gt 0`$ over the 50 turns, with that condition tested and the check not met if it is left | K-2's known answer, its bars, every other check, part, word rule, reading and constant |

The whole run repeats from the start as read 2, and both reads are kept. Read 2 is the record whatever it reads. The numbers behind the withheld words of read 1 pointed to the expected words, so the change was not made blind, and the findings say so beside the words that depend on it.

**Correction to this section (2026-12-17, after read 2, from the writing of the findings).** Read 1 gave NOT DECIDED to 12 outcomes of the count, not 8: the 8 of the locked and irrotational members, and the 4 of the free and neighbor-locked ones. And no result file of the two reads is equal byte for byte, since each stores the number of its read; leaving that number out, 7 of the values that both reads hold differ, all in the record of K-2.

## TASK REVIEW (2026-12-17; approved the same day)

**Task Duration:** 03:20 (from the go to the review; one go, two reads)
**Usage Cap Triggered:** NO

**Results.** The second read is the record ([findings](m5_71_4_findings.md)). All eight checks were met, each with its failing input failing. Of 1451 words, 103 had an expected word and each read as expected.

| Read | Status |
| --- | --- |
| A body locked to the medium's displacement, and an irrotational body: THE LAW, B1 to B4 MET on the first, the kinetic term of the field derived and not assumed | ✅ certified by checked steps and computed states; rests on amendment 2 |
| A free body and a body locked to its neighbors only: no split at any charge, under the reading that the circulation adjusts | ✅ the same; under the other reading the free body has the locked member's energy |
| The long axis: held by the full lock at stiffnesses 1 and 100 times the springs', not at 0.01; the threshold in closed form within 0.04 % of the computed one with the stretch held | ✅ the same |
| The count: nothing REMOVED; REBUILDS WITH MORE FREEDOM on the members that give the law | ✅ as expected before the run |
| The waves: along the axis of the turn no wave that the turning split can feed has the clock's frequency at any of 192 points; off that axis one does at 81, opened by the direct coupling of neighboring shapes | ✅ measured; not known before the run |

**Issues / blockers.**

| Issue | Family |
| --- | --- |
| The words of parts 2, 3 and 3a rest on amendment 2, made after the words of the first read | unvalidated instrument (a check's failing input left the body's domain) |
| The plan's first version of part 6 asked a question that did not decide leakage, and was corrected before the freeze (amendment 1) | wrong diagnostic for the regime |
| A printed count of the incompressible case is 72 in the record and 74 on a recount, by round-off at the end of the scan | resolution mistaken for accuracy |

**Deviations from plan.** The two amendments (§§ 10 and 11) and the [findings](m5_71_4_findings.md) § 9, each with its direction. The last revision of the findings was not read again by the second reader.

**Action needed.** The results go to the author in one post with those of [M5.71.3](m5_71_3_task_details.md). By the series' rule, stated before any work, a level that rebuilds the field with more freedom stops the series; the post says so and asks whether the mechanism is worth a further step, and which candidate comes next.

**Scope**: one stretchable body under the locks named, and the small waves of one model medium on a cubic lattice; it does not license a statement on a clock's stability, on the author's medium, on elastic media or superfluids in general, or any number in M5's units.

**Findings.** An elastic medium of bodies that can stretch carries the field's clock law when each body's turn is held by the medium, and the field's kinetic term then follows from the body's inertia. It removes no input of the field. Whether one medium can carry light, the field's gradient term and a clock that keeps its charge is open: the coupling that lets a clock hold together is the one that opens waves at its frequency.

**Research docs created / updated.** [`m5_71_4_findings.md`](m5_71_4_findings.md); [`m5_71_4_summary.json`](../data/m5_71_4_summary.json); the scripts [`m5_71_4_stretch.py`](../scripts/m5_71_4_stretch.py), [`m5_71_4_report.py`](../scripts/m5_71_4_report.py); the plot [`m5_71_4_clock_and_waves.png`](../plots/m5_71_4_clock_and_waves.png).

## The author's answers of 2026-12-18 (UTC)

The author answered the post that carried this task's result ([discussioncomment-20504117](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20504117); evidence, not resolution). The answers are recorded in full on the page of the series head, [M5.71](m5_71_task_details.md#the-authors-answers-of-2026-12-18-utc); the series closed on them. What bears on this task: the lock is not to hold the long axis as a static lock, since a cost per body with no gradient would confine every charge (answer 3); the displacement of the model medium "is not part of the action of record"; and "If you keep $`\xi`$, the direct coupling need not be weak against the lock. What matters is scale separation", the leakage of a clock being, in the author's reading (graded H by the author), a matter of the core's size against the spacing, with a reading of it offered and not run (answer 4). No word of this record changes.
