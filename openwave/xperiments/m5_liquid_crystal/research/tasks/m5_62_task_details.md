# M5.62: one consolidated run of the author's open asks: the neutral profile, held separations, line dynamics, a Coulomb-phase lattice

> Opened 2026-11-28 by the user's ruling: the asks of the author's posts of 2026-11-21 to 2026-11-28 on discussion #186, held until then as [M5.53](m5_53_task_details.md) and [M5.58](m5_58_task_details.md) to [M5.61](m5_61_task_details.md), run as one task under one go, with one review and one results post. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

## TASK PLANNING (2026-11-28; opened, not staged: each part that runs is planned and audited before the go)

**Scope.** Between 2026-11-25 and 2026-11-28 the author released capstones 4.6 to 4.9 and asked runs of OpenWave with each: three with 4.6, two with 4.7, four with 4.8, three with 4.9, beside a held ladder asked in the answer to [M5.57](m5_57_task_details.md) and a pinned ladder offered on 2026-11-21. Each ask was filed as it came. This task holds them as parts of one run. The parts are independent: each has its own controls, words and score, and a part that fails a control ends without a label and stops no other part. The scope freezes at the author's confirmation, asked in one post; an ask that arrives after it goes to a later task.

| Part | What it is | Was | State |
| --- | --- | --- | --- |
| A | The charge profile of the neutral baryon analog: the charge instrument of record on stored states | [M5.61](m5_61_task_details.md) | planned and audited; that document is this part's plan, unchanged |
| B | The splay-free elastic term on the oriented long axis | an ask of the post on capstone 4.8, second in the author's order of 2026-11-28 | read on paper (below); the run as asked enters if the author still wants it after that reading |
| C | An independent Coulomb-phase test of a Berry-plaquette CP³ lattice action | run 1 of [M5.59](m5_59_task_details.md) | no plan; a sampling of a lattice action, a method the M5 record does not hold |
| D | The energy against a held separation: two rings held by the line moment, the hold accepted by its response; as a second rung, two ½ lines pinned on thin cylinders | [M5.60](m5_60_task_details.md); [M5.53](m5_53_task_details.md) | no plan |
| E | Line dynamics: the crossing of two lines of different class at a finite speed; the three runs asked with capstone 4.6 (a decay film, reconnection, clock locking) | the third check of the post on capstone 4.9; [M5.58](m5_58_task_details.md) | no plan |
| F | The Kähler contraction of the commutator against the Frobenius one, on projector textures | the second check of the post on capstone 4.9 | a question to the author (below) |
| none | The tilt test: a B = 1 configuration relaxed with no quadratic stiffness on the light's directions | the first check of the post on capstone 4.9 | a question to the author (below) |

**Held, not in this task.** [M5.43](m5_43_task_details.md) (Card C at zero spacing) and rung T1 of the author's post of 2026-11-23 (a shell test on a clock carried at fixed angular momentum, which has no row) are in neither order the author gave on 2026-11-27 and 2026-11-28; they stay on hold unless the author asks for them. The rotating version of part A is the author's "later". The dual-link lattice in Villain form is kept as an optional known-answer control of the code of part C. No frozen packet is asked of OpenWave.

**The order of the run.** A, D, E, C. Part C comes last, with a cap on its lattice sizes and its sweeps fixed at its plan, since its cost is not known before that plan exists. This departs from the author's order of 2026-11-28, which has the Coulomb-phase test third, before the held ladder and the runs of capstone 4.6, and from their word of 2026-11-27 that it is the most decisive open question; the post that asks the confirmation says so and asks.

**What capstone 4.9 adds (version 4.9 as deposited on 2026-11-28, listed in [`_CITATIONS.md`](../../theory/_CITATIONS.md); read: Part I, the passage on the splay-free candidate, the passage on the two contractions, the tilt, and the paragraph on the two realizations of a massless vector; the rest was not read; evidence, not resolution).**

- For part A. The document describes a one-field baryon as a tilted texture that is "neutral at every radius", and states: "The neutron's measured ⟨r²⟩ = −0.116 fm² is nearly the Foldy term (−0.127 fm²), so a smooth neutral texture is compatible with it; a positive core with a negative shell would need cores where the gap closes". The prediction registered for part A on 2026-11-28 is a negative second moment. The plan of M5.61 expects a profile that is zero by symmetry if the stored state kept the inversion symmetry of its seed, and scores that as not met by default; its first question to the author is put in the light of this passage.
- For part B. Among the conditions of the splay-free candidate the document lists three tilt components, "so that every direction has two polarizations. A uniaxial director's two tilts give only one polarization across the director; the biaxial frame or the time axis's three tilts suffice".
- For part C. The document keeps two realizations of a massless vector on record: the rank-four texture, and "the director in a Coulomb phase with costly hedgehogs", for which it reports no Coulomb-phase signature in the window its own lattice round tested.
- For part E. On lines of different class the document keeps two cases: a forced crossing leaves a bridge with two junctions, or, as in "the only native 3D test (gradient flow, equal gaps)", the lines hang five to six core radii apart "and no bridge forms". "A dynamic crossing run (finite approach speed, unequal gaps) decides between them".
- For part F. The document states that "tr(M [A, B]) = 0 identically for real symmetric M, A, B", "so 2108's real tensor cannot carry the Kähler term, and the complexified frame is necessary", and that the two contractions coincide on CP¹, "which is why the director never had to choose".

### Part B, read on paper

The term the author asks is $K \lvert \nabla \times \hat n \rvert^2$ on the oriented long axis $\hat n$ as a frame variable ($K_1 = 0$, $K_2 = K_3 = K$), with the one-constant term ($K_1 = K_2 = K_3$) as the control that carries the linear cost, in place of run 2 of [M5.59](m5_59_task_details.md). The author registered three predictions on 2026-11-28: (1) a hedgehog of $\hat n$ is pure splay, so its energy stays flat with the box; (2) a rotating tilt source radiates transverse waves falling as $1/r$, both handednesses at the same speed; (3) longitudinal tilts do not propagate.

**Three identities (derived at the filing; checked symbolically by two separate codes; not a run).** For a unit vector field, $\lvert \nabla \times \hat n \rvert^2$ is the sum of the squared twist $(\hat n \cdot \nabla \times \hat n)^2$ and the squared bend $\lvert \hat n \times \nabla \times \hat n \rvert^2$. On the radial hedgehog:

```math
\nabla \times \hat r = 0 , \qquad (\nabla \cdot \hat r)^2 = \frac{4}{r^2} , \qquad \lvert \nabla \hat r \rvert^2 = \frac{2}{r^2}
```

For a small tilt $\delta \hat n = (a, b, 0) \, e^{i k \cdot x}$ of a uniform $\hat n_0 = \hat z$, with $k_\parallel$ the component of $k$ along $\hat n_0$ and $k_\perp$ the rest, the term has two modes:

```math
\lvert k \times \delta \hat n \rvert^2 : \qquad \lambda_1 = k^2 \quad (\delta \hat n \perp k_\perp) , \qquad \lambda_2 = k_\parallel^2 \quad (\delta \hat n \parallel k_\perp)
```

**What the identities give on the three predictions (a reading on paper, not a score: the predictions were registered for a run).** (1) With $K_1 = 0$ the hedgehog costs nothing at any radius. With three equal constants the cost is linear in the radius $R$: $16 \pi K R$ for $K \left[ (\nabla \cdot \hat n)^2 + \lvert \nabla \times \hat n \rvert^2 \right]$, and $8 \pi K R$ for $K \lvert \nabla \hat n \rvert^2$, which differs from it by the saddle-splay surface term; the author's statement of 2026-11-18 for the tensor term is $16 \pi L_1$ per unit of box. A lattice run would read only the residue of the discretization. Every curl-free unit field costs nothing as well, so the term alone holds no hedgehog in place. (3) With a kinetic term quadratic in $\partial_t \hat n$, the mode $\lambda_2$ has no restoring force for $k$ across $\hat n_0$. (2) The mode $\lambda_1$ has one phase speed in every direction and the mode $\lambda_2$ that speed times $\lvert \cos \theta \rvert$, with $\theta$ the angle between $k$ and $\hat n_0$: the two handednesses share one speed along $\hat n_0$ only, which on a hedgehog is the radial direction for wavelengths short against $r$. This is the condition capstone 4.9 states for a uniaxial director. The fall as $1/r$ was not derived.

The author asked a run here, second in their order ("One run, two Lagrangians"). The identities are put to them as a reading; the run as asked (the two energies against the box, a driven source, plane waves of known speed) enters this task if the author still wants it after that reading.

### Parts F and the tilt test: questions to the author

- **F.** The fields on OpenWave are real and symmetric, and by the identity the document states the Kähler term vanishes on them. On the projector of the oriented long axis taken as a point of CP¹, the two contractions coincide, and the Kähler form is the charge instrument of record up to a constant factor (checked numerically at the filing). So the comparison is empty on the stored textures unless a complex projector is built from them: which projector, and from which states?
- **The tilt test.** The document sets it on a complex coframe that carries a B = 1 winding beside the light's directions. The M5 record holds no B = 1 winding of that kind and no light directions: what is the configuration, and which directions are the light's, on a real 3 × 3 or 4 × 4 tensor?

### Open at the plans of the parts that run

- **A.** Nothing: the plan is [M5.61](m5_61_task_details.md), with its four questions to the author.
- **C.** The list of [M5.59](m5_59_task_details.md): the definitions of the line, of the plaquette flux and of the cube charge; the sampler and how thermalization is shown; the order and the transverse flux as readers, each with a case that returns the other answer; the two sizes and the couplings; the cap of this part.
- **D.** The seven items of [M5.60](m5_60_task_details.md) (the three clauses of the acceptance as numbers, the response along the normal, what a curve against the fitted separation bounds, the transverse drift, the lowest branch, the free pair, the faults of the plan of M5.57). For the second rung, the items of [M5.53](m5_53_task_details.md): the action, the radius of the cylinders and the profile on them, and the base control that M5.50 did not meet. It is in neither order the author gave on 2026-11-27 and 2026-11-28, and stays in only if they confirm it.
- **E.** For the crossing: the two classes and how each line is seeded, the gaps, the approach speed and how it is imposed, the box and its faces, and the rule that tells a bridge with two junctions from two lines that hang. For the three runs of [M5.58](m5_58_task_details.md): its own list (the heavy state and the kick, a closed loop as a rule of the tracer, the axis class of an ejected filament as a reader, the slow mode and a 1:3 lock told from a transient).

**Definition of done.** Written with the plans.

**Gating.** (1) The author's confirmation, part by part: a part they do not confirm stays out of this task. Part A carries the defaults of its plan and may run on them by the user's ruling. Parts D and E hold asks that are in the author's order of 2026-11-28 (the held ladder of two rings, the three runs of capstone 4.6); asking a new yes for them is this task's choice, since capstone 4.9 came after that order. (2) For each of C, D and E that stays, a plan with its audit. (3) The user's go, one for all parts.

**Blindspot pass, consumers, research body, parallel shape.** Written with the plans.
