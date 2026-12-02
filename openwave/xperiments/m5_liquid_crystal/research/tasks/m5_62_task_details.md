# M5.62: one consolidated run of the author's open asks: the neutral profile, held separations, line dynamics, a Coulomb-phase lattice

> Opened 2026-11-28 by the user's ruling: the asks of the author's posts of 2026-11-21 to 2026-11-28 on discussion #186, held until then as [M5.53](m5_53_task_details.md) and [M5.58](m5_58_task_details.md) to [M5.61](m5_61_task_details.md), run as one task under one go, with one review and one results post. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

## TASK PLANNING (opened 2026-11-28; staged 2026-11-29: the scope is frozen by the author and every part that runs has an audited plan)

### The scope as frozen by the author's answer (2026-11-29)

The author answered label by label on 2026-11-29 05:40 UTC ([discussioncomment-19992806](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19992806); [thread record](m5_32_convo.md)), and closed with the scope in their own words: "A (on these answers), D1, E1 and C, in the order A, D, E, C". The tables and the questions below this section are the proposal as it was put to them on 2026-11-28; where the two differ, this section governs.

| Label | The author's answer | What it does to the task |
| --- | --- | --- |
| A1 | The prediction stays as registered; a read of ZERO BY SYMMETRY scores as not met; no restatement after capstone 4.9, the record of M5.22.1 being public | the default of the plan of [M5.61](m5_61_task_details.md) |
| A2 | No rule ties the sign of the neutral state to the proton's; a nonzero moment reads NONZERO, NO SIGN | the default; "met" cannot be reached in this run |
| A3 | The electron-branch hedgehog as the control, at 48³ and 32³ | the default |
| A4 | Charges assigned to cores, each read on a closed surface around that core alone | the default |
| B1 | The identities settle predictions 1 and 3 on paper; prediction 2 holds along $\hat n_0$ only; no run | part B is struck |
| C1 | The test stands as written; last in the order, with a cap fixed at its plan | part C runs; plan in [M5.59](m5_59_task_details.md) |
| D1 | Two held rings on the lowest branch, with the acceptance rule of 2026-11-27 | part D runs; plan in [M5.60](m5_60_task_details.md) |
| D2 | Struck from this batch | the pinned ladder of [M5.53](m5_53_task_details.md) stays out |
| E1 | Two classes whose third class, the bridge, is the cheapest; unequal gaps at $\delta = 0.32$ with an equal-gap control; two approach speeds, about 0.3 and 0.6 of the line's transverse wave speed; a pair of one class as a control, which should reconnect | part E runs, the crossing alone; plan in § Part E below |
| E2 | Struck from this batch | the three runs of [M5.58](m5_58_task_details.md) stay out |
| F1 | Agreed: on real symmetric fields the comparison is empty; no run | part F is struck |
| T1 | Agreed, no run: the test needs a complex coframe | the tilt test stays out |

**What the answer adds, in the author's words (evidence, not resolution).** On A2: tying the sign of the neutral state to the proton's "needs the charge glued to the baryon's isospin rotation (Q = I₃ + B/2), and the present functional doesn't contain that". On E1: on the real $3 \times 3$ tensor the lines are topological ($\pi_1 = Q_8$), while in a complex frame "they escape and can end on charges", as computed in a note of the author's side that was not read on OpenWave; "So your result decides the real-frame case of the colour reading". On T1: the author's side runs the tilt test itself, a relaxation in three dimensions of B = 1 in one SU(4) coframe with no stiffness on the light's directions, and corrects its own record: the so(3) "type 2" tilt of capstone 4.9 carries $\lvert B \rvert = 4$, not 1.

**The parts that run, and where each plan lives.** A: [M5.61](m5_61_task_details.md), unchanged. D: [M5.60](m5_60_task_details.md). E: § Part E of this document. C: [M5.59](m5_59_task_details.md). The order is A, D, E, C. An ask that arrives after 2026-11-29 goes to a later task.

### The run as one job (2026-11-29)

**The four plans.** Each part is run from its own plan, and no rule of a plan changes after the go. Each plan was drafted on 2026-11-29 and audited the same day in a fresh context with a neutral brief and the auditor's own code; every finding was checked and folded, and no fold was audited again. The drafter and the auditor of a plan were instances of one model family, in separate contexts.

| Part | Plan | Audit | What The Fold Changed Most |
| --- | --- | --- | --- |
| A | [M5.61](m5_61_task_details.md), of 2026-11-28 | no blocker, four majors, nine minors | point objects for unresolved charges; ZERO split into two words; the lepton control |
| D | [M5.60](m5_60_task_details.md) | no blocker, seven majors, nine minors | the branch at $g_0 = 0.1$ removed (it fails two fixed-field controls); three rules that would have fired on every run or never closed |
| E | § Part E below | one blocker, six majors, seven minors | each line's axis tracked on its own (the first reader mixed the two lines); words read from the history after the touch, so that every outcome can be reached |
| C | [M5.59](m5_59_task_details.md) | one blocker, seven majors, nine minors | "no window" said only of points read; a word for a point whose hot starts trap; the stages reordered |

**Independence.** Each part has its own controls, words and score. A control not met in one part ends the reads that control guards in that part and stops nothing in another. No part reads a result of another part.

**The pool.** All long jobs of the task run from one launcher that holds a ceiling of 12 single-threaded processes; no part starts a long job outside it. Part A is one short job and runs first. The other parts hold shares of the ceiling, D six, E four, C two, and a share its part does not use goes to the others in the order D, E, C. Inside its share each part follows the queue of its own plan.

**The order and the wall cap of the task.** The order A, D, E, C is the order of the shares and of the review; all parts report in one post. The task has one wall cap: 48 hours from the go, counted across resumes. At the cap every part is cut by the cut order of its own plan: rows not started read "not run" or CUT, running rows are stopped, and every word that needed a cut row is withheld by the rule its plan gives. Part C also holds a cap in update counts (its plan), and the rows of parts D and E hold their own iteration and step caps. The cap is the task's choice; it has no basis in a measured cost, since two classes of row have no record (a held chain on the larger grids of part D; the sampler of part C).

**What is new code.** Part A: one reader. Part D: one end rule beside the scripts of M5.57, which are reused unchanged. Part E: the seeds, the readers and the queue, on the stepper of M5.47 and the model of M5.42, both unchanged. Part C: everything (the M5 record holds no sampler). Each part's controls run on the task's own scripts before any of its rows.

**Sub-agents.** One builder per part, in separate contexts, each from its plan; per part, a numbers check by recomputation on a different model and an adversarial audit in a fresh context with a neutral brief, before the review.

**Definition of done.** The definition of done of each of the four plans, met or reported with the exact failing check; one findings section per part, in the document of its plan; one review for the task, in this document; the doc checker and the roadmap linter clean; one results post on discussion #186.

**Gating.** (1) The plans posted to the author in one post, with the questions each plan leaves open (four in part D, three in part E, three in part C; every question carries the default the run takes), and the author's answer, or the user's ruling to run on the defaults; an answer that changes a rule is folded into its plan in a dated amendment before the go. (2) The user's go, one for all parts. Gate (1) was met on 2026-11-29 (§ The author's answer to the plans).

**Limits of the task as a whole.** Four toy studies on three different actions: the functional of the M5.22 census (A), the action of M5.51 with the midpoint weight (D), the action of M5.42 with the time part of M5.47 (E), and the lattice action the author wrote on 2026-11-26 (C). No result of one transfers to another, and no cell of [`MODELS.md`](../../../../../MODELS.md) changes by this plan.

### The author's answer to the plans (2026-11-29)

The plans went to the author in one post on 2026-11-29 14:00 UTC ([discussioncomment-20001129](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20001129)) with ten questions, numbered in the post in the order of the parts: 1 to 4 for part D, 5 to 7 for part E (EQ1 to EQ3 of E.12), 8 to 10 for part C. The author answered the same day at 18:34 UTC ([discussioncomment-20006631](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20006631); [thread record](m5_32_convo.md)): "Defaults for all ten, with three remarks". Gate (1) of § The run as one job was met by that answer.

| Remark | The author's words | What it does to the task |
| --- | --- | --- |
| Question 5 (EQ1, the action of part E) | "yes, this action. For this crossing test the small quadratic $L_1 = 0.03$ is fine." | the default; nothing changes |
| Question 7 (EQ3, the middle class) | "as seeded, and report. A split of J is expected", and "Please print the holonomies of the pieces." | the default; one print is added to part E (E.16), with its control |
| OW62-E1 | "keep it registered as stated." | the scoring table of E.10 is unchanged |

Parts A, D and C are untouched: every question of [M5.60](m5_60_task_details.md) and of [M5.59](m5_59_task_details.md) takes its default, and the plan of [M5.61](m5_61_task_details.md) had its answers on 2026-11-29 05:40 UTC. No row, word, threshold or scoring rule of any plan changed; the one addition is a print, written in E.16 before the go.

**What the answer adds, in the author's words (evidence, not resolution).** The post announces capstone 4.10, which was not read on OpenWave when this section was written (the post carries no address for it). On the action: its item 59 "finds that a quadratic gradient of the eigenvalues hurts the lepton masses + proton window, so for particle runs I would prefer eq. 42's quartic without $L_1$ where it can be avoided". That is a preference for later particle runs; part E is the crossing test, for which the author accepts $L_1 = 0.03$. On the middle class: "in a real frame the gaps add ($g_{13} = g_{12} + g_{23}$), so the middle class splits into the other two (capstone: −26 %; your 43.5 % on this potential)". On the crossing: the capstone "notes that our relaxations showed non-commuting lines hanging under tension (effective-models paper, Fig. 15), and that two once-linked lines must have commuting classes (the Hopf link group is Z²)", so that a crossing of J and K "leaves a −1 tether"; and "A HANG or TETHER word would therefore be informative, not only a miss."

### The proposal as put to the author (2026-11-28)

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

## PART E: THE PLAN OF THE LINE CROSSING (2026-11-29; staged: the words are frozen before any run)

### E.1 Scope, what the plan-time reads changed, limits, done, gating

**The ask, in the author's words (evidence, not resolution).** The third check of the post of 2026-11-28 18:38 UTC ([discussioncomment-19982654](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19982654)): "A dynamic crossing of two different-class lines (finite speed, unequal gaps): do they form a bridge with two junctions, or just hang?" The answer of 2026-11-29 05:40 UTC ([discussioncomment-19992806](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-19992806)), label E1: "Two classes whose third class (the bridge) is the cheapest, so that a bridge has its best chance. Use unequal gaps with δ = 0.32, plus an equal-gap control. Use two approach speeds, about 0.3 and 0.6 of the line's transverse wave speed. Include a same-class pair as a control: it should reconnect." The same answer adds that on the real $3 \times 3$ tensor the lines are topological ($\pi_1 = Q_8$), that in a complex frame they are not, and: "So your result decides the real-frame case of the colour reading". Label E2 struck the three runs of [M5.58](m5_58_task_details.md); they are not in this part.

**What capstone 4.9 says on the crossing (read: the passages on color as the choice of axis, Fig. 4, the vortex effective layer and the bundle hints; evidence, not resolution).** Two cases are kept. "If a forced crossing leaves a bridge with two junctions", the document's counting follows; and in "the only native 3D test (gradient flow, equal gaps)" the non-commuting lines hang 5 to 6 core radii apart "and no bridge forms". "A dynamic crossing run (finite approach speed, unequal gaps) decides between them." The figure caption sketches the rule: "same-class lines reconnect; different classes hang, and a forced crossing leaves a bridge with two junctions." A third picture is in the passage on the rules of $Q_8$: "The line left when an i-line and a j-line cross carries their commutator −1, a 2π rotation and twice a half-turn line", which in one-constant elasticity splits, so that "crossing an i-line and a j-line therefore leaves a rung of two parallel half-turn lines, at about twice a half-turn line’s energy per length". On unequal gaps: "splitting the middle class into the other two lowers its energy by 26 %, so fusion into the third class can cost energy". The passages read do not name the functional of the native test, its definition of a core radius, its box or its faces; no prediction with a number or a probability is registered for this run.

**What the plan-time reads changed (probes on analytic and synthetic fields and on synthetic time sequences only; no relaxation, no dynamics).**

| Read | What It Showed | What It Changed |
| --- | --- | --- |
| The 3D stack of [M5.21.2b](m5_21_2b_task_details.md) with the canonical kinetic, by derivation | at $\varepsilon = 0$ (its T2 setting) no quadratic gradient term: a texture turned about one fixed axis has all its gradients along one matrix, every commutator vanishes, a straight line's far field costs nothing and exerts no force, and the vacuum carries no transverse wave; at the $\varepsilon^* \approx 2 \times 10^{-3}$ of its T1 row the bulk speed is $\sqrt{2 \varepsilon^*} \approx 0.06$, but the kinetic term has no commutator part, so the action is not covariant and a line's transverse speed is not fixed by its tension | that stack gives no derived transverse speed: the run uses the covariant action of E.2 |
| The product of two harmonic half-turn fields of classes J and K | a wall across the branch sheet of the outer line: the largest jump between neighboring nodes 0.900, against 0.131 for one straight line on the same grid | the seed with disjoint supports of E.5 (largest jump 0.131; the two product orders identical to 0.0) |
| Seed-level energy per length of a straight line of each class (an analytic family in the core radius $r_s$; half-width 12, spacing 0.1) | optima at δ = 0.32: I 0.044 at $r_s = 1.03$, K 0.733 at 0.63, J 2.529 at 0.69; at $r_s = 0.6$: I 0.053, K 0.736, J 2.621; J over I plus K is 3.25 at the optima and 3.32 at $r_s = 0.6$; at δ = 0.5: I 0.171 at 0.88, K 0.272 at 0.61, J as at 0.32 | I is the cheapest class at both δ, so the pair is J and K with the bridge I; J is the middle class the document says splits: a precondition on the classes of the seeded lines was added (E.9) |
| The tracer of [M5.23.2](m5_23_2_task_details.md) | it thresholds the minor split $\lambda_2 - \lambda_1$; the cores of J and K close the upper split | the core set uses the least adjacent split (E.4) |

**Limits (what the run can and cannot say).** (1) The action is the plan's choice (E.2, question EQ1): the passages read name no functional. (2) Toy parameters ($L_1 = 0.03$, $\kappa = v = 1$), seed cores of 1.2 to 1.6 spacings, two spacings: a word holds on this lattice action; it is not a continuum limit. (3) Every word is read inside the causal ball of E.4 (radius $24 - t$ about the crossing point, 5 at the end) and up to $t = 19$; the time left after contact is 10.7 at $u = 0.3$ and 14.8 at $u = 0.6$ if the lines do not slow (E.5); an outcome that settles later is not seen, and a pair that slows enough reads APPROACHING or NOT SETTLED. (4) One geometry: perpendicular skew lines, a symmetric approach along their common normal, zero offset. (5) One seed construction (disjoint supports) and analytic seeds that are not static; the rest control X0 says what the seed does alone. (6) The real symmetric $3 \times 3$ tensor only; the author's complex-frame case is outside this run. (7) No result here is the evolution of the verified 4 × 4 Lagrangian of the canonical (§ 2 of [`m5_theory_canonical.md`](../m5_theory_canonical.md)). (8) The junctions of a real bridge or tether are not synthesized at plan time: the topology words are shown on synthetic core sets and the middle classes on synthetic strands (E.7).

**Definition of done.** The controls of E.7 met or recorded as not met with their costs applied; every row of E.8 run to its end or recorded with its end word; every crossing row carries one word of E.9 or "no label" with the rule that withheld it; OW62-E1 scored or "not scored" by E.10; the findings embed the closest approach against time, the core sets at the snapshots that establish each word, and the energy series; a numbers check on a different model and an adversarial audit in a fresh context with a neutral brief; `check-docs --changed` clean.

**Gating.** The audit of this plan (folded, end of this part), the plan posted to the author with the questions of E.12, their answer or the user's ruling to run on the defaults (§ The run as one job), and the user's one go for parts A, D, E and C. Part E is third in the order. Each question carries the default the run takes.

### E.2 The action and the gaps

The static part is the action of [M5.42](m5_42_task_details.md) (the founding quartic of the author's 2108 paper, its eq. 42, as the header of [`m5_42_eq42.py`](../scripts/m5_42_eq42.py) states), at $J = 0$, on the mirror-averaged stencil; the time part is the one of [M5.47](m5_47_task_details.md) § 1, coded in [`m5_47_evolve.py`](../scripts/m5_47_evolve.py) (`Field`, `RK4`, `stage`), unchanged:

```math
S = \int dt \ h^3 \sum_n \Big[ L_1 \lVert \dot M \rVert^2 + \kappa \sum_i \lVert [\dot M, \partial_i M] \rVert^2 - L_1 \sum_i \lVert \partial_i M \rVert^2 - \kappa \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2 - v \sum_{k=1}^{3} \big( \mathrm{tr} \ M^k - c_k \big)^2 \Big]
```

with $c_k = 1 + \delta^k$, $L_1 = 0.03$, $\kappa = v = 1$ (the values of M5.47), the outer shell of nodes held, the classical fourth-order scheme of M5.47 (RK4) on $(M, p)$. In the continuum the density is

```math
\mathcal{L} = - L_1 \eta^{\mu\nu} \langle \partial_\mu M, \partial_\nu M \rangle - \frac{\kappa}{2} \eta^{\mu\alpha} \eta^{\nu\beta} \langle [\partial_\mu M, \partial_\nu M], [\partial_\alpha M, \partial_\beta M] \rangle - v V(M) , \qquad \eta = \mathrm{diag}(-1, 1, 1, 1)
```

invariant under boosts with speed 1, term by term: the rate enters the $L_1$ term with the weight of the gradients, the time-space commutators enter with the weight of the space-space ones, and the potential has no derivative. This is why this action carries the run: it is the one time evolution of the record whose quadratic and quartic parts are both covariant (M5.47 K6: the massless vacuum branches on $\omega^2 = \hat k^2$ to 0.025 percent), so the transverse speed of E.6 is derived, not fitted. The 3D stack of the canonical (§ 4, the M5.21.2b row; § 5.3, the canonical-kinetic row) gives no derived transverse speed (E.1).

**The gaps.** The vacuum is $D = \mathrm{diag}(1, \delta, 0)$ with eigenvectors $e_1, e_2, e_3$; the adjacent gaps are $1 - \delta$ and $\delta$, unequal at $\delta = 0.32$ (0.68 and 0.32) and equal at $\delta = 0.5$. The document uses δ for the same quantity ("OpenWave’s own functional (T1, δ = 0.3", in its replay of the census), where T1 is the trace-target term set of M5.21.2b), so the reading is taken without a question. Plan-time masses of the coded potential at the vacuum, $v \lambda / 2 L_1$ on the metric of the six components (the formula of `vacuum_hessian`, re-derived in plan-time code): three massless rotations at both δ, and

| δ | Light | Mid | Heavy |
| --- | --- | --- | --- |
| 0.05 (the record, M5.47 K6) | 0.1057 | 60.09 | 473.47 |
| 0.32 | 2.4601 | 51.748 | 495.92 |
| 0.5 | 3.5705 | 43.341 | 538.51 |

The vacuum stays isolated and positive in the three amplitude directions at both δ. The heavy mass sets the step: at $h = 0.375$, $\hat k^2_{\max} = 12 / h^2 = 85$, so $\omega_{\max} \Delta t = 0.50$ at $\Delta t = 0.02$, inside the stability range of the scheme; M5.47 ran $\Delta t = 0.02$ at $h = 0.25$.

### E.3 The classes, their costs and the pictures of a crossing

**Classes.** A half-turn line about $e_a$ turns the other two eigenvectors by π once around it. Its class in $\pi_1 = Q_8$ is $\pm i$, $\pm j$ or $\pm k$; this plan names the conjugacy classes by the axis: I about $e_1$ (eigenvalue 1), J about $e_2$ (δ), K about $e_3$ (0). The rotated eigenvalues differ by $\Delta_I = \delta$, $\Delta_J = 1$, $\Delta_K = 1 - \delta$. The algebra used: $i^2 = j^2 = k^2 = ijk = -1$, $jk = i$, $kj = -i$, so the product of a J and a K line is of class I, and their commutator is

```math
j k j^{-1} k^{-1} = -1
```

The conjugacy classes are $\lbrace 1 \rbrace$, $\lbrace -1 \rbrace$, $\lbrace \pm i \rbrace$, $\lbrace \pm j \rbrace$, $\lbrace \pm k \rbrace$; the reader returns them, not the sign of a half turn. The commutators of $Q_8$ are $\pm 1$ only (plan time: all 64 pairs).

**Costs.** Far from the core the field is $R_a(\theta) D R_a(\theta)^{\mathsf T}$, $\theta = \varphi / 2$; every gradient is along $[G_a, M]$, so the quartic term vanishes there and only the $L_1$ term remains, with $\lVert \partial M \rVert^2 = 2 \Delta_a^2 \lvert \nabla \theta \rvert^2$:

```math
\frac{E_a}{\ell} = \pi L_1 \Delta_a^2 \ln \frac{R}{r_c} + E_{a,\mathrm{core}}
```

The far-field ratios I : K : J are 0.102 : 0.462 : 1 at δ = 0.32 and 0.25 : 0.25 : 1 at δ = 0.5. At $L_1 = 0.03$ the core dominates on these boxes: the seed-level values of E.1 (far field and core together) give the same order, I cheapest at both δ. So the pair is J and K, the third class I. The far-field ratio of the split of a J line into I and K is 0.565 at δ = 0.32 (43.5 percent lower), not the document's 26 percent; the seed-level ratio is 0.31 at the optima. Equal gaps do not make I and K equal on this potential: the cubic trace is not symmetric under $\lambda \to 1 - \lambda$ (seed level 0.171 against 0.272 at δ = 0.5).

**The pictures a crossing can leave** (none is assumed; the readers of E.4 must tell them apart):

| Picture | Topology | What The Readers See |
| --- | --- | --- |
| BRIDGE (zipping) | the lines fuse along a segment of the product class between two triple junctions; the lines never pass | one core component; each junction joins one half of A with one half of B; the middle reads I; once the junctions leave the causal ball, one component with two ports whose middle reads I |
| TETHER (the commutator) | the lines pass and stay joined; the connection carries $-1$ in total | one component, the order of the lines along their normal reversed, the separating plane between them reading $-1$ |
| REBOUND | the lines touch (their core sets join) and separate again without passing | after the touch, two components, each with its own ports, the order kept |
| HANG | the lines stop apart and never touch | two components with own ports at every snapshot, the order kept, the least distance reached before the end |
| RECONNECT | the partners are exchanged (topologically allowed only for commuting classes) | components each holding one half of A and one half of B, or, once the lines retract out of the ball, no component holding two halves of one line |
| PASS | the lines cross and separate with nothing between them; for J and K this contradicts the topology | two components, own ports, the order reversed |

**The variants of a tether, by the junction algebra.** With the lines A (class j) and B (class k) passed, the class of a segment changes at each junction by the class of the strand that leaves it (plan-time products in $Q_8$):

| Connection | Strands Between The Lines | A Between Its Junctions | B Between Its Junctions | The Separating Plane Reads |
| --- | --- | --- | --- | --- |
| one line of class −1 | one, $-1$ | $-j$, class J | $-k$, class K | $-1$ |
| rung of two I strands | two, $i$ and $i$, attached at distinct points | $ji = -k$, class K | $ki = j$, class J | $i \cdot i = -1$ |
| rung of two J strands | two, $j$ and $j$ | $jj = -1$ | $kj = -i$, class I | $-1$ |
| rung of two K strands | two, $k$ and $k$ | $jk = i$, class I | $kk = -1$ | $-1$ |

So a rung changes the class of the stretch of each line between its attachment points, and a circle around one strand of a rung reads that strand's class, not $-1$. The read that is the same on every variant is the holonomy around all the strands at once, on a circle in the plane that separates the passed lines (E.4 (d)).

### E.4 The readers

All readers are new code in one script (E.13), run on the task's own script under `--selftest` first.

**(a) The class reader: a lift-free holonomy.** On a closed circle of center $c$, normal $\hat t$, radius $\rho$ and 720 points, $M$ is sampled by trilinear interpolation; at each point the eigenframe $F$ (columns in ascending eigenvalue, the first flipped if $\det F \lt 0$) gives a unit quaternion $q(F)$, defined up to right multiplication by $Q_8$ (the sign of each eigenvector). The lift is carried along the circle:

```math
q_{n+1} = \underset{g \in Q_8}{\arg\max} \ \langle q_n , q(F_{n+1}) \, g \rangle , \qquad h = q_0^{-1} q_N \in Q_8
```

The class of $h$ is returned up to conjugacy; $h$ lies in $Q_8$ by construction (the last frame is the first), so its distance to $Q_8$ is a consistency print, not a test. A read is valid only if the least adjacent eigen-gap on the circle is at least $g_* = \frac{1}{2} \min(\delta, 1 - \delta)$ (0.16 at δ = 0.32, 0.25 at δ = 0.5) and the largest rotation between neighboring points is at most 30 degrees; otherwise it is INVALID. Basis: the melted-core loop of H5 reads a gap of 0.107 and the circle across the wall of the harmonic product (H6) a step of 87.7 degrees, both flagged; the controls that must pass read gaps of 0.30 or more and steps of 0.62 degrees or less.

**(b) The core set, the causal ball and the ports.** A node is in the core set if its least adjacent eigen-gap $\min(\lambda_2 - \lambda_1, \lambda_3 - \lambda_2)$ is below $g_*$ (the criterion of [`m5_23_2_tracer.py`](../scripts/m5_23_2_tracer.py) with both splits in place of the minor one; its 26-connected assembly reused). The read region at time $t$ is the causal ball about the box center of radius $\rho(t) = H - 3 - t$ (E.5): 24 − t on the crossing box, 5 at its end. The ports are the 26-connected clusters of core nodes within $1.5 h$ of the ball's surface, each named by the dominant one of its $x$ and $y$ coordinates (x+, x−: the halves of line A; y+, y−: the halves of B). A component is the 26-connected set of core nodes in the ball that holds a port. The lines touch at the first snapshot at which one component holds a port of each line.

**(c) The pairing.** If one component holds all four ports, the geodesic distances inside the core set between ports (shortest paths on the 26-neighbor graph, weighted by the length of each step) give the sums of the three pairings; the least sum is the junction pairing, and the middle length is $m = (s_2 - s_1)/2$, with $s_1 \le s_2$ the two least sums. A cross pairing (an x port with a y port) with $m \ge 0.5$ is the BRIDGE geometry; $m \lt 0.5$ is a crossing in progress (X). The middle segment is the overlap of the two geodesics that cross it.

**(d) The separating-plane reads.** BRIDGE: the plane through the midpoint of the middle segment, normal to the line joining its ends (with two ports only, normal to the line joining the ports). TETHER: the horizontal plane at the mid-height between the two lines' off-center heights of (e). In the plane, circles about the box axis (TETHER) or the midpoint (BRIDGE) of radius 2, 3, 4 and 5, capped at $\rho(t) - 1$; the read is the class on the largest valid circle. Printed beside it: the number of core clusters on the disk (the strands that pierce it) and the class of each on a circle of radius 1.0 about it.

**(e) The tracks, the distance and the order.** Each line is tracked, never searched for in a slab that holds the other line (a slab across A at $x = 0$ holds all of B). In a plane across the line (A: $x = c$; B: $y = c$), the line's point is the centroid of the core nodes within 1.0 of its point at the previous snapshot, weighted by $g_* - g$; at $t = 0$ the previous point is the seeded one. The off-center heights $z_A$ and $z_B$ are the means over the planes $c = \pm 2, \pm 3, \pm 4$, which the other line does not cross; the order is the sign of $z_A - z_B$. The distance $d(t)$ is the distance between the tracked points of A in $x = 0$ and of B in $y = 0$, read until the lines touch.

**(f) The classes of the seeded lines.** In the planes $x = \pm 2$ (A) and $y = \pm 2$ (B): the number of core clusters within 1.5 of the tracked point, and the class on the smallest valid circle of radius 1.0 or 1.5 about it.

**(g) Speeds.** The speed of a moving line is the least-squares slope of its off-center height (planes $c = 0, \pm 1, \pm 2$ for one line alone) against time over the stated window, snapshots every 0.25. The speed of a pulse along a line is the slope of its position $\sum x \, y_c^2 / \sum y_c^2$, $y_c(x)$ the tracked displacement in each plane, over $1 \le t \le 7$.

**(h) Lengths by class (printed, not used by any rule).** Each tracked point is labelled by its non-degenerate eigenvalue: within $g_* / 2$ of 1, δ or 0 gives I, J or K; else unlabelled.

**(i) The energy.** $E = T + U$ over all nodes; the drift is $\max_t \lvert E(t) - E(0) \rvert$.

### E.5 The seeds, the box and the faces

**The pair.** Line A along $x$ at $y = 0$, $z = z_A = +d_0$, class $a$; line B along $y$ at $x = 0$, $z = z_B = -d_0$, class $b$; $d_0 = 3$, so the lines start 6 apart (10 seed core radii, above the document's 5 to 6 core radii of hang) and would meet over the box center. Each angle lives in its own half-space, with a zero on the midplane (an image line):

```math
\theta_A = \tfrac{1}{2} \big[ \mathrm{atan2}(z - z_A, y) - \mathrm{atan2}(-z - z_A, y) \big] \ \ (z \gt 0) , \qquad \theta_A = 0 \ \ (z \le 0)
```

and $\theta_B$ the same in the $(x, z)$ plane about $z_B$, times $\mathrm{sgn}(z_B)$, on $z \lt 0$. In each half-space the core blend $D'$ replaces the two eigenvalues turned by that line by $m \pm w(r) \Delta / 2$, $m$ their mean, $w = 1 - e^{-(r / r_s)^2}$, $r$ the distance to that line, $r_s = 0.6$ for every row (the plan's choice, between the seed-level optima of K, 0.63, and J, 0.69, at δ = 0.32; E.1). The field is

```math
M = R_A R_B D' R_B^{\mathsf T} R_A^{\mathsf T} , \qquad R_A = e^{\theta_A G_a} , \quad R_B = e^{\theta_B G_b}
```

**The order of the product.** At every node one of $R_A$, $R_B$ is the identity, so the two orders give the same field (plan time: identical to 0.0) and no wall appears (the harmonic product of E.1 has one). Before any dynamics the seed holds A above B, unlinked; reaching A below B needs a connection carrying $-1$ (TETHER), and fusing them needs two junctions (BRIDGE). Seeds whose supports overlap, where the order matters, are not run (E.15).

**The same-class pair.** The same construction with $a = b = K$ (the plan's choice: K is a seeded class of the main pair and not the middle class, so the control is not confounded by a split of J; I is the bridge class). Two K lines commute, so they may pass, rebound, hang or reconnect.

**The motion.** Each line moves toward the midplane at speed $u$ in the frame of the box (question EQ2): $z_A(t) = d_0 - u t$, $z_B(t) = -d_0 + u t$, each line's coordinates contracted along $z$ by $\gamma = (1 - u^2)^{-1/2}$ (its angle and core distance, and its image's), the composite rebuilt at $t = \pm \tau$, $\tau = 10^{-4}$, and $\dot M(0) = [M(\tau) - M(-\tau)] / 2 \tau$, multiplied by a smooth taper from 0 on the held shell to 1 at distance 2 from it. For one static line this is its exact boost; for the analytic pair it is not exact, which controls M and X0 measure. No random input exists in this part.

**The box and the faces.** A cube of half-width $H = 27$, the outer shell held at the seed (the stepper of M5.47). Held faces pin the line ends; free faces let lines drain (the canonical, the boundary-integrity row); periodic faces cannot hold a single half-turn line: the loop around a periodic cell's boundary is the commutator of the holonomies along its two periods, the commutators of $Q_8$ are $\pm 1$ only, and the loop encloses the line, of class $\pm i$, $\pm j$ or $\pm k$. The faces are kept out of the read by causality: the plan takes no signal of the action to be faster than 1 (exact for the quadratic part; for the quartic part an assumption that control B tests); the taper begins 2 inside the shell; with a margin of 1 the causal ball has radius $H - 3 - t$, and the read ends when that radius reaches 5, at $t_{\mathrm{end}} = H - 8 = 19$.

**The time after contact (design numbers, free motion).** The core sets of two seed lines join at a separation near 1.0, so each line travels about 2.5 before contact:

| $u$ | Contact Near | Time Left To $t_{\mathrm{end}} = 19$ | Causal Radius At Contact |
| --- | --- | --- | --- |
| 0.3 | 8.3 | 10.7 | 15.7 |
| 0.6 | 4.2 | 14.8 | 19.8 |

A bridge whose junctions run at speed 1 stays inside the ball until about $t = 16$ at $u = 0.3$; lines that slow before contact shorten the time left. $d_0 = 2.5$ would add 1.7 at $u = 0.3$ and start the lines only 8 seed radii apart; it was not chosen, so that a hang at 5 to 6 core radii starts from well above it. What the run cannot see: an outcome that settles after $t = 19$.

### E.6 The speed

**Derivation.** For a static line $M_s(y, z)$ along $x$, the field $M(t, x, y, z) = M_s(y - f(x - t), z)$ has $\dot M = -\partial_x M$ at every point, so every time-space term of $\mathcal{L}$ cancels its space-space partner along $x$: $\lVert \dot M \rVert^2 - \lVert \partial_x M \rVert^2 = 0$, $[\dot M, \partial_x M] = 0$, $\lVert [\dot M, \partial_z M] \rVert^2 - \lVert [\partial_x M, \partial_z M] \rVert^2 = 0$, and $[\dot M, \partial_y M] = [\partial_x M, \partial_y M] = 0$ since both are along $\partial_y M_s$. The field equations reduce to the static ones of $M_s$, so a transverse wave of any shape and amplitude travels along a straight line at speed 1, for every class and every δ: the line's transverse wave speed is $c_T = 1$, the bulk speed. In the same way the boost of $M_s$ along $z$ is an exact moving line: for a covariant action the tension of a straight line equals its inertia per length. On the lattice the speed falls below 1 by the dispersion of the stencil, $1 - \hat k / k \approx (kh)^2 / 24$, under 0.5 percent at the pulse of the calibration ($k = 1 / 1.5$, $h = 0.5$).

**The approach speeds.** $u = 0.3$ and $u = 0.6$ in units of $c_T = 1$, each line in the frame of the box: the lines close at $2u$ (0.6 and 1.2), and the speed of one in the rest frame of the other is $2u / (1 + u^2)$, 0.550 and 0.882 (EQ2).

**What the calibration guards.** The speed is derived for every class; control C checks, on a relaxed K line, that the lattice and the stepper carry it (and that the estimator tells a wrong speed). It is run on K only: a J line that splits on relaxation (XE1) says nothing about the speed, and the crossing row's own precondition decides what a seeded J line was at contact (E.9).

### E.7 The controls

One rule for every control: a control not met after its try cap (three; between tries only a defect of the script may change, never a threshold, each change logged) means no read from the instrument it guards. The plan-time values come from separate plan-time code. A line marked "print" is a consistency print, not a control.

| Control | Input | The Answer It Must Return | An Input That Fails It | It Guards |
| --- | --- | --- | --- | --- |
| H1, one line | straight lines along $z$ of classes I, J, K at δ = 0.32 ($r_s = 0.8$); circles of radius 3 around, 1.5 beside | I, J, K around; 1 beside; valid (plan time: as stated, gap 0.32, step 0.26 degrees) | a frame without the sign choice of (a): the lift jumps | every class read |
| H2, a full turn | a $2\pi$ turn about $e_1$ and about $e_3$ | −1 (plan time: −1, both) | an $SO(3)$ reader (no lift): it returns 1 | TETHER |
| H3, a product | two parallel lines J and K with disjoint supports, 4 apart; circles around each and around both; two K lines in both senses | J, K, and I around both; two K lines: −1 in the same sense, 1 in opposite senses (plan time: as stated) | the two lines in one support: a wall, an invalid read | BRIDGE |
| H4, float32 (print) | H1 and the pair seed cast to float32 | the same classes (plan time: as stated) | none | |
| H5, a melted core | a J line, circle of radius 0.3 | INVALID (plan time: least gap 0.107 against 0.16) | the gap bound removed: a class is returned (K at plan time) | every class read |
| H6, the seeds | the J/K and K/K seeds at $d_0 = 3$: circles around A at $x = 0$ and 4, around B at $y = 0$ and −4, a horizontal circle of radius 4 at $z = 1.5$ (in A's support, not linking A); both product orders | J (A), K (B), 1 (horizontal), valid; orders identical; largest neighbor jump equal to one line's (plan time: J, J, K, K, 1; 0.0; 0.131 and 0.131) | the harmonic product: jump 0.900, and the circle around A at $x = 0$ INVALID (step 87.7 degrees) | the seed |
| H7, the separating plane | straight strands along $z$ through the plane $z = 0$, read on circles of radius 3 and 5 in it: one −1 line; rungs of two I, two J, two K strands of one sense 3 apart; one I line; a J and a K strand; two I strands of opposite senses; and a J line along $x$ 1.5 below a circle of radius 3 | −1 on the line and on the three rungs (piercings 1, 2, 2, 2); I on the I line and on the J and K pair; 1 on the opposite pair; 1 above the J line, valid (plan time: all as stated, least gap 0.316 or more) | a circle around one strand of a rung: I, not −1 | TETHER, BRIDGE |
| P1, pairing | synthetic core tubes of radius 0.8 in a ball of radius 6 at spacing 0.25: an H bridge (middle 4.2 along a diagonal), an H tether (vertical middle 3), an X, two separate lines, two L shapes | cross pairing with $m \ge 0.5$; same-line pairing; $m \lt 0.5$; two components with own ports; two components with mixed ports (plan time: $m$ = 5.60, 0.99, 0.00; components as stated) | a tether 1.6 long (the tubes touch): $m$ near 0 | the pairing of BRIDGE |
| W1, the words from the history | synthetic sequences of gap fields of line polylines (snapshots every 0.25, ball of radius 6, window 1.5, core radius 0.6), each middle's class supplied as H7 returns it: a hang that stops at 3.6 and recedes; an approach to the end; a touch and rebound; a bridge whose junctions run out of the ball at speed 1; a reconnection whose lines retract out of it; a tether of one −1 line; a tether of a rung of two I strands; a pass; a bridge followed by a reconnection | HANG ($d_{\min}$ 3.58); APPROACHING; REBOUND; BRIDGE; RECONNECT; TETHER; TETHER; PASS; no label, UNSETTLED (plan time: all as stated) | the rule of the first draft (one window at the end of the read): no label on the bridge, the reconnection and the rebound | every word of E.9 |
| W2, the tracks | the J/K and K/K seeds at $t = 0$, $h = 0.5$ and 0.375; the J/K seed rebuilt at separations 6 to 2 in steps of 0.3 | order kept, $d = 6.0000$ at $t = 0$; $\lvert d - d_{\mathrm{true}} \rvert \le 0.15$ along the approach, order kept (plan time: 0.0000; 0.117 at 0.5, 0.084 at 0.375) | the slab reader of the first draft: 26 and 34 tied nodes at gap 0, the order read reversed | $d$, the order, HANG, REBOUND, PASS, TETHER |
| S, the estimators | a synthetic line moving at $u$ = 0.3 and 0.6 (the seed rebuilt every 0.25); a synthetic pulse moving at 1.0 and 1.1 on a K line; both spacings | line speed within 3 percent (plan time: 1.40, 0.84 percent at $h = 0.5$; 0.27, 0.52 percent at 0.375); pulse speed within 0.005 (plan time: errors 0.0000 and 0.0001) | the nearest node with a two-point slope: errors up to 6.25 percent | controls M and C |
| K0 to K5 | the controls of the stepper of M5.47 § 4 on the J/K seed at δ = 0.32 and at 0.5 on a grid of half-width 8, $N = 33$, with its thresholds | as M5.47 § 8 | a force that is not the gradient of the reported energy | the stepper |
| V | the vacuum job V1 of M5.47 at δ = 0.32 and 0.5 (noise 10⁻⁵, length 24, step 0.01) | every branch within 1 percent of $\hat k^2 + m^2$ with the masses of E.2 | a coupling or δ not the coded one | the stepper at the new δ |
| C, the speed | rows P and P0 (E.8) on the relaxed K line, both spacings | P: speed within 0.03 of 1 (basis: dispersion under 0.5 percent and S); P0: speed off 1 by more than 0.03; peak amplitude (print) | P0 reading within 0.03 of 1: the control cannot tell a wrong inertia | the lattice speed unit of every crossing row |
| M, one moving line | rows M (E.8), both spacings | speed within 3 percent of $u$ over $0.5 \le t \le 2.5 / u$ (basis: S); the energy outside a tube of radius 3 about the axis at the end, as a share of $T(0)$, printed, flagged above 0.2 | lattice pinning that slows a line | the crossing rows of that class, δ, $u$ and spacing; if the J line of M reads SPLIT by (f), its row is reported and the crossing rows' precondition decides |
| B, the box | X2 and its copy X2b on $H = 21$; M-K32-6 and its copy on $H = 22$ | in the causal ball, $\max \lvert \Delta M \rvert \le 10^{-6}$ for $t \le 13$ (X2b) and $t \le 10$ (M) | a signal faster than 1 from the faces | every crossing word |
| D, the step | X1h and X2h (half the step) against X1 and X2 at $h = 0.5$ | drift at least 8 times smaller; the same word; $d_{\min}$ within 0.15 (basis: W2) | a drift that does not fall with the step | the words of X1 and X2 |
| T, two thresholds | every crossing row, the core set at $`g_*`$ and at $`0.7 g_*`$ | the same word | a word set by the threshold | that row's word |

H1 to H7, P1, W1, W2 and S run on the task's script before any row; K0 to K5 and V before any dynamics; C and M before the crossing rows; B, D and T are read from the rows.

### E.8 The rows

The spacings of every row are $h = 0.5$ and $h = 0.375$; every box holds both as whole numbers of steps ($N = 2H / h + 1$).

**Calibration rows (straight lines along $x$ through the center, faces held at the analytic seed, $r_s = 0.6$).**

| Row | What | δ, Classes | Box, Spacing | End Rule | Reads |
| --- | --- | --- | --- | --- | --- |
| R | relaxation by L-BFGS-B over the free nodes on `m5_42_eq42.Model` at $J = 0$, as the chains of [`m5_42_relax.py`](../scripts/m5_42_relax.py), no restart | 0.32 and 0.5; I, J, K (6 lines) | $H = 12$; $N = 49$ and 65 | CONVERGED: $\max \lvert \partial U / \partial m \rvert / h^3 \le 10^{-3}$ at the optimizer's end; CAPPED at 10000 iterations; ABNORMAL at any other stop | tension $T_a$ = $U$ of the slab $\lvert x \rvert \le 6$ over 12; $r_c$ = the radius at which the azimuthal mean of the least gap reaches $g_*$; INTACT, SPLIT or no label (E.9) |
| P | a right-moving pulse $f(x) = e^{-(x + 4)^2 / 4.5}$ on the end of R ($M = M_s(y - f(x), z)$, $\dot M = f'(x) \partial_y M_s$) | 0.32 and 0.5; K | $H = 12$, $N = 49$ and 65; $t \le 8$, $\Delta t = 0.02$ | runs to its length | the tracked displacement per plane; the pulse position against time; its speed |
| P0 | the failing input of C: P at δ = 0.32 with the commutator term of the time part removed (new code: one flag of the stage) | 0.32; K | as P | runs to its length | its speed |
| M | one moving line: the pair seed with the other line absent | M-J32-3, M-J32-6, M-K32-3, M-K32-6 (δ = 0.32, $u$ = 0.3, 0.6), M-J50-6, M-K50-6 | $H = 18$, $N = 73$ and 97; $t \le 10$; M-K32-6 also on $H = 22$, $N = 89$ | runs to its length | speed; the energy outside a tube of radius 3; the classes by (f) |

A row P whose line R read SPLIT or no label is not run, and control C is then not met for that δ.

**Crossing rows.** Box $H = 27$ ($N = 109$ and 145), faces held, $t_{\mathrm{end}} = 19$, $\Delta t = 0.02$, snapshots of the causal ball every 0.25 (float32) and of the full field at $t = 0, 9, 19$.

| Row | δ | Classes A / B | $u$ | Purpose |
| --- | --- | --- | --- | --- |
| X1 | 0.32 | J / K | 0.3 | the ask, slow |
| X2 | 0.32 | J / K | 0.6 | the ask, fast |
| X0 | 0.32 | J / K | 0 | the rest control: what the seed does alone |
| Q1 | 0.5 | J / K | 0.3 | the equal-gap control, slow |
| Q2 | 0.5 | J / K | 0.6 | the equal-gap control, fast |
| S1 | 0.32 | K / K | 0.3 | the same-class control, slow |
| S2 | 0.32 | K / K | 0.6 | the same-class control, fast |
| X1h, X2h | 0.32 | J / K | 0.3, 0.6 | X1 and X2 at $h = 0.5$ with $\Delta t = 0.01$ (control D) |
| X2b | 0.32 | J / K | 0.6 | X2 at $h = 0.5$ on $H = 21$ ($N = 85$), $t_{\mathrm{end}} = 13$ (control B) |

Steps per row: $t_{\mathrm{end}} / \Delta t$ (950 for a crossing row, 1900 for X1h and X2h, 650 for X2b, 500 for M, 400 for P and P0), on $N^3$ nodes.

**How a row ends.** Every dynamics row has one end word: COMPLETE (ran to $t_{\mathrm{end}}$, every state finite, the drift within its bound), DRIFT (ran to $t_{\mathrm{end}}$ with the drift above its bound: no word from that row), NON-FINITE (stopped at a non-finite value or a non-positive inertia matrix, M5.47's `bad` count: no word), CUT (not run or stopped at the wall cap of E.14: no word). The drift bound is $5 \times 10^{-3} \ T(0)$ for $u \gt 0$ and $10^{-4} \ U(0)$ for X0, the plan's choice (M5.47 K11 read 0.45 to 0.54 percent of a small perturbation's energy over 72 at this step).

### E.9 The words

Every threshold below is the plan's choice unless a basis is named. $r_c$ is the mean of the $r_c$ of rows R for the two classes of the row at that δ and spacing (for K / K, that of K; if R reads SPLIT or no label for J, that of K alone); it scales nothing in the rules and is printed with $d_{\min} / r_c$. Snapshots are every 0.25; the window is $W = 1.5$ (seven snapshots).

**The calibration words (rows R).** INTACT: in the slab $\lvert x \rvert \le 6$ one core component, one core cluster per plane near the track, its class by (f) the seeded one. SPLIT: two clusters per plane more than $2h$ apart, with classes whose product is the seeded one. Otherwise no label. These words are reported; they gate only row P.

**The precondition of a crossing word (CLASSES KEPT).** By (f), at $t = 0$ and at the reference snapshot (the first touch; if the lines never touch, the snapshot of least $d$): one core cluster near each track and the seeded class on all four planes. If it fails: no label, CLASS LOST BEFORE CONTACT (or BEFORE THE CLOSEST APPROACH), with the reads printed.

**The configurations of a snapshot** (from (b) to (e)):

| Configuration | Rule |
| --- | --- |
| BRIDGE | one component with four ports, cross pairing, $m \ge 0.5$ (basis: P1, the X at 0.00 and the 3-long tether at 0.99); its separating plane reads I, valid |
| BRIDGE, CONTINUED | one component with two ports; its separating plane reads I, valid (the junctions outside the ball) |
| TETHER | one component holding all ports of both lines; the order reversed; the horizontal separating plane reads −1, valid |
| RECONNECT | every component with ports holds exactly one x port and one y port |
| RECONNECT, CONTINUED | no component holds two ports of one line (the lines retracted, wholly or in part, out of the ball) |
| APART, KEPT | two components, $\lbrace$ x+, x− $\rbrace$ and $\lbrace$ y+, y− $\rbrace$, the order kept |
| APART, REVERSED | the same, the order reversed |

**The words, read from the whole history.**

| Word | Rule | Fails When |
| --- | --- | --- |
| HANG | the lines never touch; APART, KEPT at every snapshot; the least $d$ reached before $t_{\mathrm{end}} - 2$ | the lines touch; or the least $d$ is in the last 2 (no label, APPROACHING) |
| REBOUND | after the touch, the first window of APART, KEPT, and APART, KEPT at every later snapshot | a later snapshot in another configuration (UNSETTLED) |
| BRIDGE | after the touch, the first window that starts with BRIDGE and holds BRIDGE or BRIDGE, CONTINUED at each snapshot, and the same at every later snapshot | as above |
| TETHER | after the touch, the first window of TETHER, and TETHER at every later snapshot; printed: the strands on the plane and their classes (E.3, the variants) | as above |
| RECONNECT | after the touch, the first window that starts with RECONNECT and holds RECONNECT or RECONNECT, CONTINUED, and the same later | as above |
| PASS | after the touch, the first window of APART, REVERSED, and the same later | for J / K this contradicts the topology: no label, flagged as a fault of the reader or the seed; for K / K it is a word |
| no label | no window after the touch (NOT SETTLED), a later contradiction (UNSETTLED), a failed precondition or control, APPROACHING | |

Only the first window after the touch counts. HANG and REBOUND are both answers to "or just hang?": the first never joins the core sets, the second joins them and separates; W1 shows that each word is reached by its own sequence.

**When a word stands.** The word of a crossing row stands only if the same word is read at both spacings and at both core thresholds (control T), the row ended COMPLETE at both spacings, and controls C, M and B (and D for X1, X2) are met; otherwise the row reads no label with the rule that withheld it, and both spacings' reads are printed.

**Printed beside every word.** $d(t)$ and $d_{\min} / r_c$ (beside the document's 5 to 6); the touch time and the time left after it; the time at which a bridge's junctions or a reconnection's lines leave the ball; the four classes of (f); the separating-plane class, its radius, its strands and their classes; the lengths by class; $E$, $T$, $U$ and the drift; the word of X0 at the same δ; for Q1 and Q2 the words of X1 and X2 beside (the equal-gap comparison, no score).

### E.10 The author's words and the score

The author registered no numbered prediction and no probability for this part. One sentence of the answer states an outcome:

| # | The Author's Words | Met | Not Met | Not Scored |
| --- | --- | --- | --- | --- |
| OW62-E1 | "Include a same-class pair as a control: it should reconnect." | RECONNECT stands for S1 and for S2 | PASS, REBOUND or HANG stands for S1 or S2 | anything else (no label on either row) |

The two speeds are the plan's choice (the sentence names none), so "met" asks the word at both. The two cases of the document (a bridge with two junctions; lines that hang with no bridge) are reported as the words of X1 and X2 and are not scored: the document registers no prediction for the dynamic run and says that the run "decides between them". The 5 to 6 core radii of its native test (gradient flow, equal gaps, a functional and a core radius not named in the passages read) are printed beside $d_{\min} / r_c$ and score nothing. **What the defaults allow:** every outcome of the table can be reached (W1).

### E.11 Registered expectations

The drafter's expectations; no script uses them; scored in the findings.

| # | Expectation | Confidence | Contradicted By |
| --- | --- | --- | --- |
| XE1 | R reads SPLIT for J at δ = 0.32 on at least one spacing | 60 percent | INTACT on both |
| XE2 | control C met with the speed of P within 0.01 of 1 | 85 percent | a speed off by more |
| XE3 | X1 and X2 end with a word other than BRIDGE (no label included) | 65 percent | BRIDGE stands for X1 or X2 |
| XE4 | no row reads PASS for J / K | 95 percent | PASS on any J / K row |
| XE5 | OW62-E1 is met | 50 percent | not met or not scored |
| XE6 | every crossing row ends COMPLETE at both spacings | 75 percent | any DRIFT or NON-FINITE |
| XE7 | X1 or X2 reads CLASS LOST BEFORE CONTACT | 35 percent | the precondition met on both |

### E.12 Open to the author

| # | Question | Default |
| --- | --- | --- |
| EQ1 | The passages read name no functional. The run uses the action of M5.42 (your 2108 eq. 42 at $J = 0$) with the time part of M5.47, covariant with speed 1, at $L_1 = 0.03$, $\kappa = v = 1$; on the 3D stack of the lepton series a line has no derived transverse speed (none at $\varepsilon = 0$; about 0.06 in the bulk at $\varepsilon^*$, with no commutator in the kinetic term). Is that the action you want? | this action |
| EQ2 | "About 0.3 and 0.6 of the line's transverse wave speed": each line at that speed in the frame of the box (closing at twice it), or one line at rest and the other at that speed? | each line, symmetric (E.6) |
| EQ3 | If the middle-class line J does not stay one line before contact (your 26 percent passage; seed-level energy 3.25 times that of I and K together here): run the pair as seeded and report, or replace the pair? | run as seeded; the crossing row's precondition decides, and the word is withheld (CLASS LOST BEFORE CONTACT) with the reads printed; no other pair in this task |

### E.13 Faults of the earlier plans, blindspot pass, consumers, research body

**The faults of the plans of M5.57 and M5.61, and the rule each gets here.**

| Fault | Rule Here |
| --- | --- |
| A control moved a ring in its plane while the rows needed motion along its normal (M5.57) | controls M and C run the crossing's own seed and motion (along the common normal), at the row's δ, class, speed and spacing |
| The row list and the noise seeds were fixed after the go (M5.57) | every row, box, spacing, step, length and seed parameter is in E.5 and E.8; no random input exists |
| A control ran beside the control that gates it (M5.57) | the order of E.7: reader controls, then the stepper and V, then R, P, P0 and M, then the crossing rows |
| A script defect found at a control's first try (M5.57) | the controls run on the task's own script, not on plan-time code |
| A launcher stopped and left a read out of its queue (M5.57) | one queue file lists every row of E.8; the summary lists each with its end word or CUT |
| End rules on optimizer stops beyond the plan's sentence (M5.57) | rows R have three end words and no restart; an ABNORMAL end gives no calibration word |
| A control asked of one reader what only another returns, and costs of failure reversed (M5.61 audit) | each control names the instrument it guards; one rule: a failed control means no read from it |
| "Met" unreachable under the defaults (M5.61 audit) | E.10 states that every outcome can be reached, and W1 shows each word |

**Blindspot pass.**

| Family | Where It Lives Here | Guard |
| --- | --- | --- |
| Unvalidated instrument | the holonomy, the separating plane, the pairing, the tracks, the history rules, the core set on J and K cores, the estimators, the stepper at δ = 0.32 and 0.5 and at large amplitude | H1 to H7, P1, W1, W2, S, K0 to K5 and V on the task's script; T |
| Artifact read as result | a read region that only a hang stays inside (the first draft); lattice pinning stopping a slow line (a false HANG); the seed's own relaxation or a split read as the crossing; reflections from the faces; the core threshold; the step | words from the history in a causal ball that shrinks from 24 (W1); M at $u = 0.3$; X0 and the precondition; the causal window and B; T; D |
| A check that cannot fail | B inside the causal window is weak by construction (it fails only on a signal faster than 1 or a defect of the scheme); PASS for J / K is excluded by topology; the distance of $h$ to $Q_8$ and the float32 reads | B is named as a guard of the window only; PASS is a fault flag, not a word; the last two are prints |
| Resolution mistaken for accuracy | seed cores of 1.2 to 1.6 spacings; node-located positions | sub-node estimators with thresholds set from S and W2; two spacings; no continuum statement |
| A diagnostic outside its regime | the tracer of M5.23.2 (minor split only); a slab reader that meets the other line; the holonomy near a core; a circle around one strand of a rung; the far-field cost formula at these boxes (core-dominated) | both splits; tracks; the validity bounds; the separating plane (H7); seed-level energies printed beside the formula |
| The plan's choices taken for the author's | the action, $L_1$, $d_0 = 3$, $r_s = 0.6$, the symmetric speed, the faces, the support construction, K as the class of the same-class pair, RECONNECT asked at both speeds for OW62-E1, every threshold of E.9 | named as the plan's in the findings; E.12 |
| Not blind | the document's sketch (different classes hang; a forced crossing leaves a bridge) and the expectations E.11 were known at the plan | quoted in E.1; no rule depends on them |

**Consumers.**

| Sub-Result | Who Reads It | The Instrument Check It Needs |
| --- | --- | --- |
| The words of X1 and X2 | the results post on discussion #186; the author's "real-frame case of the colour reading" | H1 to H7, P1, W1, W2, S, C, M, B, D, T, the audit |
| OW62-E1 | the same post | the same, on S1 and S2 |
| $c_T$, the tensions and $r_c$ of rows R | the same post; a later line-dynamics task | C; the end words of R |
| A canonical row (a recipe or an anti-recipe of line dynamics on this action) | [`m5_theory_canonical.md`](../m5_theory_canonical.md) at the review, if the review asks | the review |
| The scorecard cells of M5 | only a later ruling of the repo owner | none from this plan |

**Research body.** This document (plan, findings, review). Scripts in [`../scripts/`](../scripts/), written by the builder after the go: `m5_62_e_seeds.py` (the seeds of E.5), `m5_62_e_reads.py` (the readers of E.4; H1 to H7, P1, W1, W2 and S under `--selftest`; the words and the score), `m5_62_e_run.py` (rows R, P, P0, M and the crossing rows, the controls K0 to K5 and V; it imports [`m5_47_evolve.py`](../scripts/m5_47_evolve.py), [`m5_42_eq42.py`](../scripts/m5_42_eq42.py) and [`m5_23_2_tracer.py`](../scripts/m5_23_2_tracer.py) unchanged; the flag of P0 is new code in the task's script), `m5_62_e_report.py` (summary and plots). Summaries `m5_62_e_*.json` in [`../data/`](../data/) (tracked, each under 1 MB); snapshots `m5_62_e_*.npz` local, indexed by the manifest, with their regeneration commands in the findings; plots `m5_62_e_*.png` in [`../plots/`](../plots/).

### E.14 The parallel shape, the size and the cut order

**Parallel shape.** Each row is one single-threaded process (numba at float64, the stepper of M5.47, the thread variables set to 1 before NumPy loads), run from the shared pool of at most 12 long single-threaded jobs across parts A, D, E and C. Part E needs at most 7 slots at once (the crossing rows of one spacing) and runs with fewer, in the order of the queue below. No GPU: float32 holds for the class reader (H4) but the drift bound of E.8 was not shown at float32, so the stepper stays at float64.

**The size, in classes of record.** The stepper's unit of cost is one node-step (one RK4 step on one node, the kernel of M5.47). The largest row of M5.47, Ud ($81^3$ nodes, 3600 steps), is $1.91 \times 10^9$ node-steps. A crossing row is $109^3 \times 950 = 1.23 \times 10^9$ at $h = 0.5$ (0.64 Ud) and $145^3 \times 950 = 2.90 \times 10^9$ at $h = 0.375$ (1.51 Ud); X1h and X2h 1.29 Ud each; X2b 0.21 Ud; the six rows M at both spacings 2.04 Ud and their copy 0.18 Ud; P, P0 and V 0.34 Ud together. The part's stepper total is $3.91 \times 10^{10}$ node-steps, 20.4 Ud. Rows R: twelve L-BFGS-B chains capped at 10000 iterations on $49^3$ and $65^3$, the class of the M5.42 chains at half-box 12. Sub-agents: one builder, one numbers check on a different model, one adversarial audit in a fresh context with a neutral brief. The user's touchpoints: the post of this plan, the go, the review. Autonomy: unattended from the go to the review.

**The queue and the cut order.** Part E is cut at the wall cap of the task, the one cap the session coordinating the run fixes for all parts. Its queue: the controls of E.7; R; P and P0; M; X2 at both spacings, X2h, X2b; X1 at both spacings, X1h; S1 and S2 at $h = 0.5$, then at 0.375; X0 at 0.5, then at 0.375; Q1 and Q2 at 0.5, then at 0.375. At the cap the rows not finished are cut from the end of the queue, so the cut order is Q1 and Q2 at 0.375, then at 0.5, X0 at 0.375, then at 0.5, S1 and S2 at 0.375, then at 0.5, then X1h together with the word of X1. Every row whose word needs another row stands earlier in the queue than that row or with it. A cut row reads CUT, and every word that needed it reads no label (cap).

### E.15 Deviations and not computed

**Deviations.** None at the plan. Anything forced off this plan after the go takes the conservative option (the word withheld rather than given) and is logged here as it happens. At plan time one control expectation was written wrong and corrected before it was frozen: H3's two K lines read 1 for the construction labelled "same sense" and −1 for "opposite sense"; the construction's sign factor $\mathrm{sgn}(z_B)$ reverses the sense, and the reader was right; the labels of H3 above are the corrected ones.

**Not computed.** The three runs of M5.58 (struck, E2); the 3D stack of M5.21.2b and the verified 4 × 4 Lagrangian; seeds with overlapping supports, where the product order matters; the pairs I / K and I / J; δ other than 0.32 and 0.5; offsets other than zero and angles other than 90 degrees; free or periodic faces; any read after the causal window; a relaxed seed for the pair; synthetic fields of real junctions; the document's native test and its 26 percent (their functional not read); the author's complex-frame note; any number in physical units; any cell of the scorecard.

**The plan audit and its fold (2026-11-29).** An audit of the draft in a fresh context, with its own code on synthetic fields and no run of any row, found one blocker, six majors and seven minors; each was checked with plan-time code before the fold, and all were folded. The blocker: the slab reader of the axis tied across both lines at $t = 0$ (26 tied nodes at $h = 0.5$) and read the order reversed, so the axes are now tracked from the seeded points and the order read off-center (E.4 (e), W2). The majors: the read ball of radius 5 with one window at the end withheld BRIDGE and RECONNECT, so the words are read from the history of the snapshots in a causal ball that shrinks from 24, with continuations for junctions and lines that leave it, the box raised to $H = 27$ and the time after contact stated (E.4, E.5, E.9, W1); the tether read failed on real tethers and on rungs, so the junction algebra of the variants was worked out and the middle is read on a separating plane (E.3, E.4 (d), H7); CLASSES KEPT had no rule without contact, now the snapshot of least distance (E.9); a touch and rebound had no word, now REBOUND (E.9); node-level positions could not resolve the thresholds of M and D, now sub-node estimators with thresholds from S and W2; control C was coupled to the relaxation of J, now run on K only, the precondition deciding J (E.6). The minors: the seed-level energies and the frozen $r_s$ restated (E.1, E.5); the checks that could not fail given failing inputs or named prints (H4, H6, the distance to $Q_8$, P0); the cap that could not fire replaced by the task's wall cap and a consistent cut order (E.14); the spacings of R, P and M aligned with the crossing rows, now 0.5 and 0.375 everywhere (E.8); the statement on the stack of M5.21.2b corrected for $\varepsilon^*$ (E.1, EQ1); K for the same-class pair and both speeds for OW62-E1 named as the plan's choices (E.5, E.10, E.13); the reason against periodic faces restated by the commutators of $Q_8$ (E.5). Nothing was left unfolded. The fold was not audited again. The drafter of the plan and its auditor were instances of one model family, in separate contexts.

### E.16 Amendment of 2026-11-29: the author's answer, and the print of the pieces

Written after the author's answer of 2026-11-29 18:34 UTC (§ The author's answer to the plans) and before the go. The three questions of E.12 take their defaults: the action of E.2 (EQ1), each line at its speed in the frame of the box (EQ2), the pair run as seeded with the precondition of E.9 deciding (EQ3). No row, word, threshold, control or scoring rule of E.1 to E.15 changes. The amendment adds one print with its control, names the circle that one rule of E.9 left unnamed, and records how two sentences of the answer are read.

**(j) The pieces of a line (a print, asked by the author: "Please print the holonomies of the pieces").** In each plane of (f) of every seeded line: the connected clusters of core nodes of that plane within 5.0 of the tracked point of (e), and the number of clusters of the plane farther out. For each cluster: its centroid, weighted as in (e); its label by (h); and its holonomy by (a), the element $h \in Q_8$ and its class, on the smallest valid circle among the radii 0.75, 1.0 and 1.5 about the centroid whose radius is below the distance to the nearest other cluster of the plane. A cluster with no such circle prints NOT RESOLVED with the read that failed. Beside the clusters: the distance between each pair of them, and the class on a circle about their common centroid whose radius is the largest distance of a cluster from it plus 1.5 (the line as a whole). The print is made for rows R at the end of the relaxation; for rows M and X0 at $t = 0$ and at every whole time to the end; for the other crossing rows at $t = 0$, at every whole time up to the reference snapshot of E.9, and at that snapshot. After the touch the strands on the separating plane are already printed with their classes by (d). The print enters no word and no score.

**The circle of the SPLIT rule.** The calibration word SPLIT of E.9 asks for two clusters "with classes whose product is the seeded one" and names no circle for them. Those classes are the ones of print (j). A cluster that prints NOT RESOLVED gives no label, as E.9 already rules ("Otherwise no label"). This is the amendment's choice; its basis is control H8.

**Control H8, the pieces (run with H1 to H7 on the task's script before any row; the rule of E.7 applies).**

| Control | Input | The Answer It Must Return | An Input That Fails It | It Guards |
| --- | --- | --- | --- | --- |
| H8, the pieces | two parallel straight lines I and K with disjoint supports (product class J), 1.0 to 4.0 apart, core radius 0.6, at δ = 0.32 and 0.5 and at both spacings; one straight J line | at 1.5 apart or more: I and K on the circles of radius 0.75, valid, and J around both; on every circle of radius below the separation: the piece's own class or INVALID, never another class; the single line: one cluster, J at radius 0.75 (plan time: as stated in all four combinations of δ and spacing; at 1.0 apart the circles of radius 0.75 read I and K at δ = 0.32, $h = 0.5$ and INVALID on one piece or both in the other three) | a circle of radius 1.5 about one piece of a pair 1.0 apart at δ = 0.32: J, valid (it encloses both pieces); a circle of radius 1.0 or 1.5 across the other piece: INVALID | print (j) and the classes of the SPLIT rule |

**What the control bounds.** On synthetic pieces of core radius 0.6, print (j) resolves two pieces from 1.5 apart; closer pieces can print NOT RESOLVED, and the class of the line as a whole is still read around both. The relaxed cores of the run may be wider; the print states each circle's radius, least gap and validity, so that a NOT RESOLVED is told from a class.

**The sentence on the split, not scored.** "A split of J is expected" states an outcome and is recorded here with the author's reason (the gaps add, so the middle class splits into the other two). It is not scored: it came as a remark on a default, and it names no row, no time and no separation at which the split is to be seen, while the rows differ in exactly those (a relaxation with held faces, a line at rest for 19 time units, a line in motion). The calibration words of rows R, print (j) on every row that holds a J line, and the drafter's XE1 are reported beside it.

**OW62-E1, kept as registered.** The table of E.10 stands: met if RECONNECT stands for S1 and for S2; not met if PASS, REBOUND or HANG stands for S1 or S2; not scored for anything else, which includes TETHER or BRIDGE standing for either row. The author's context (a crossing of J and K "leaves a −1 tether"; "A HANG or TETHER word would therefore be informative, not only a miss") is quoted beside the words of X1, X2, Q1 and Q2, which stay unscored as E.10 rules: the answer names it as context from capstone 4.10 and registers no prediction for those rows. The TETHER configuration of E.9 (the horizontal separating plane reads −1) is the reader for that statement, and W1 shows that TETHER and HANG are each reached by their own sequence.

**The registered expectations of E.11 stand as written.** They were registered before the answer and are scored as registered.

**Limits of this amendment.** It was written after the audit of the plan and was not audited. Its numbers come from one plan-time probe on synthetic fields, with the holonomy code of control H3; no row of E.8 was run.

## FINDINGS OF PART E (2026-11-30)

> What the record holds. The reader controls H1 to H8, P1, W1, W2 and S were met at the first try, each against its failing input. V was met at both $\delta$. **K4 and K5 were not met** on the J/K seed at $\delta = 0.32$ and $0.5$: at step 0.015 the drift of $E$ was $9.81 \times 10^{-2}$ and $1.60 \times 10^{-1}$ of the starting $T$, against a bound of $10^{-4}$, and the back run did not return. By the rule of E.7, a control not met gives no read from the instrument it guards, here the stepper. So **no dynamics row was queued** (P, P0, M and every crossing row of E.8 read "not run"), **every word of E.9 reads no label**, and **OW62-E1 is not scored**. The control path itself returns the record of M5.47 to the printed digits (E.18). The twelve rows R ended CONVERGED by the gate of E.8 (three with the optimizer message ABNORMAL, a reading listed in E.21): the I and K lines read INTACT at both $\delta$ and both spacings, and the J lines read no label at both, with class K on the circles of (f): a class named in the rank frame, which two eigenvalue branches exchange on a ring around the core (E.19).

All numbers below come from [`m5_62_e_summary.json`](../data/m5_62_e_summary.json), which `m5_62_e_report.py` writes from the control records and the end files of the rows. E.13 names its own choices: the action, $L_1$, $d_0 = 3$, $r_s = 0.6$, the symmetric speed, the faces, the support construction, K for the same-class pair, both speeds for OW62-E1 and every threshold of E.9. These are the plan's choices, not the author's, as are the readings this part took where the plan was silent (E.21).

### E.17 The controls

| Control | Result | Tries | Deciding Numbers | Failing Input |
| --- | --- | --- | --- | --- |
| H1, one line | met | 1 | I, J, K around (radius 3) and 1 beside (radius 1.5), valid, at spacings 0.5 and 0.375; least gap 0.318 to 0.320, largest step 0.26 to 0.27 degrees | the frame without the sign choice: INVALID on all six, steps 34.2 to 119.7 degrees |
| H2, a full turn | met | 1 | $-1$ about $e_1$ and about $e_3$, both spacings | the reader in SO(3) without the lift: 1 on all four |
| H3, a product | met | 1 | J, K, and I around both (4 apart); two K lines: $-1$ in the same sense, 1 in opposite senses; both spacings | the two lines in one support: J around both and I around the J line (wrong classes, valid; largest neighbor jump 1.13) |
| H4, float32 (print) | same classes | 1 | the three lines and both lines of the pair seed read the same class in float32 | none |
| H5, a melted core | met | 1 | radius 0.3: INVALID (least gap 0.075 at 0.5 and 0.089 at 0.375, against 0.16) | the gap bound removed: K at both spacings |
| H6, the seeds | met | 1 | J/K at 0.32 and 0.5, K/K at 0.32, both spacings: J (A at $x$ = 0 and 4), K (B at $y$ = 0 and $-4$), 1 (horizontal, radius 4, $z$ = 1.5); the two product orders identical (difference 0.0); the largest neighbor jump equal to that of the line seeded alone (J/K: 0.4031 at 0.5, 0.3310 at 0.375; K/K: 0.2741 and 0.2251) | the harmonic product: jump 1.361, the circle around A at $x = 0$ INVALID (step 81.6 degrees) |
| H7, the separating plane | met | 1 | radius 3 and 5: $-1$ on the $-1$ line and on the rungs of two I, two J and two K (piercings 1, 2, 2, 2; the strands read I, I; J, J; K, K); I on the I line and on the J and K pair; 1 on two I of opposite senses; 1 above the J line along $x$; least gap 0.307 (plan time: 0.316 or more); both spacings | a circle around one strand of a rung: I |
| H8, the pieces | met | 1 | from 1.5 apart: I and K on the circles of radius 0.75, valid, and J around both, at both $\delta$ and both spacings; no circle below the separation read another class; the single J line: one cluster, J at radius 0.75. At 1.0 apart the circles of radius 0.75 read I on the I piece and INVALID on the K piece, except at $\delta = 0.5$, spacing 0.375 (INVALID on both); plan time had I and K both read at $\delta = 0.32$, spacing 0.5, where the K piece reads INVALID here (INVALID is allowed by the answer) | 1.0 apart at $\delta = 0.32$: radius 1.5 about one piece reads J, valid; radius 1.0 across the other reads INVALID |
| P1, pairing | met | 1 | H bridge: cross pairing, $m$ = 4.18 (plan time: 5.60); H tether: same-line pairing, $m$ = 0.99; X: $m$ = 0.00; two lines: two components with own ports; two L shapes: two components with mixed ports | the tether 1.6 long: $m$ = 0.00 |
| W1, the words from the history | met | 1 | hang: HANG ($d_{\min}$ 3.58); approach to the end: APPROACHING; touch and rebound: REBOUND; bridge: BRIDGE; reconnection: RECONNECT; tether of one $-1$ line and of a rung of two I: TETHER, TETHER; pass: PASS; bridge then reconnection: no label, UNSETTLED | one window at the end of the read: no label on the bridge, the reconnection and the rebound (and HANG on the approach to the end) |
| W2, the tracks | met | 1 | $d$ = 6.0000, order kept at $t = 0$ (J/K and K/K, both spacings); along the rebuilt approach from 6 to 2.1, the largest $\lvert d - d_{\mathrm{true}} \rvert$ is 0.117 at 0.5 and 0.084 at 0.375, order kept | the slab reader: 26 and 34 tied nodes at gap 0, the order read reversed at both spacings |
| S, the estimators | met | 1 | line speed errors at 0.5: 1.13, 1.41, 0.38, 1.35 percent (J at $u$ = 0.3, K at 0.3, J at 0.6, K at 0.6); at 0.375: 0.35, 0.38, 0.58, 1.55 percent; pulse speed errors 0.0000 and 0.0000 at 0.5, 0.0001 and 0.0001 at 0.375 | the nearest node with a two-point slope: line errors up to 19.0 percent, pulse errors up to 0.025 |
| K0 to K3 | met | 1 | on the J/K seed (half-width 8, $N$ = 33), both $\delta$: $U$ and force against `m5_42_eq42` to 0.0; $T = \tfrac12 I \Omega^2$ to $8.6 \times 10^{-16}$ and $5.9 \times 10^{-15}$; the gradients of $T$ ($\partial T / \partial \dot M$, $\partial T / \partial M$) to $2.16 \times 10^{-9}$ and $2.38 \times 10^{-9}$ of the largest entry ($\delta = 0.32$), $2.33 \times 10^{-9}$ and $1.79 \times 10^{-9}$ (0.5); $\mathcal{A}$ symmetric and positive (least eigenvalue 0.0600, largest 4.7786), solve residual $2.4 \times 10^{-15}$, the same digits at both $\delta$ | a force 1 percent off the gradient: relative force gap $1.0 \times 10^{-2}$ against $10^{-12}$ |
| **K4** | **not met** | 1 | E1 on the J/K seed, drift over the starting $T$ at step 0.015: $9.81 \times 10^{-2}$ ($\delta = 0.32$) and $1.60 \times 10^{-1}$ (0.5), against $10^{-4}$; at 0.03: 2.76 and 4.31; ratio 28.1 and 27.0 (inside 12 to 48) | as K0 |
| **K5** | **not met** | 1 | return over the displacement at the turn, step 0.015: 0.787 and 0.855, against 0.01; the return at 0.03 over the return at 0.015: 0.99 and 0.87, against at least 8 | as K0 |
| V | met | 1 | worst gap of $\omega^2$ from $\hat k^2 + m^2$: 0.078 percent ($\delta = 0.32$) and 0.056 percent (0.5), bound 1 percent; masses of the coded Hessian 2.4601, 51.748, 495.92 and 3.5705, 43.341, 538.51, as in E.2 | the masses of $\delta = 0.05$ in the read of a short vacuum run at 0.32: worst gap 1064 percent |
| C, M, B, D, T | not run | 0 | read from rows P, P0, M and the crossing rows, which K0 to K5 gate | |

**The K3 digits at both $\delta$.** In the half-space $z \gt 0$ the J line of the seed is $R_J D' R_J^{\mathsf T}$ with $D' = \mathrm{diag}(\tfrac12 + \tfrac{w}{2}, \delta, \tfrac12 - \tfrac{w}{2})$ and $R_J$ a rotation about $e_2$, so $\delta$ enters there as the constant $\delta \, e_2 e_2^{\mathsf T}$, which no difference of $M$ sees; $\mathcal{A}$ is built from the differences only, and on $z \gt 0$ the two seeds give the same $\mathcal{A}$ to $2.5 \times 10^{-12}$ (checked), where its largest eigenvalue sits ($z = 3$, the J core). On $z \lt 0$ the K line's field depends on $\delta$ and so does $\mathcal{A}$ (they differ by up to 0.99); $U$ (K0) and the K2 errors differ between the two runs, which were made at their own $\delta$.

**Why one try.** E.7 allows three tries, and between tries only a defect of the script may change. Without a defect, a second try of K4 and K5 could only repeat the same deterministic numbers. The search of E.18 found no defect, so no second try ran.

### E.18 K4 and K5: the defect search and three prints (outside the plan)

The coordinating session asked for these reads after K4 and K5 ended. They change no threshold, input or rule of the plan, and none of them is a row.

**The known answer of the control path.** The functions of `m5_62_e_run.py --k` that compute K4 and K5 were run on the input of record of M5.47: the job E1 on B0a ($\delta = 0.05$, half-width 8, $N = 33$). The run used the same E1, the same steps 0.015 and 0.03, and the same definitions of the drift, the starting $T$, the return and the displacement at the turn.

| Read | This Path | M5.47 § 8 |
| --- | --- | --- |
| K4 drift over the starting $T$, step 0.015 | $8.018 \times 10^{-8}$ | $8.02 \times 10^{-8}$ |
| K4 drift over the starting $T$, step 0.03 | $2.415 \times 10^{-6}$ | $2.42 \times 10^{-6}$ |
| K4 ratio | 30.13 | 30.1 |
| K5 return over the turn, step 0.015 | $4.184 \times 10^{-6}$ | $4.18 \times 10^{-6}$ |
| K5 gain, 0.03 against 0.015 | 29.56 | 29.6 |

The evidence that the failure of K4 and K5 belongs to the input, the J/K seed, and not to the script: the path returns the record of M5.47 on its own input to the printed digits (table above); K0 to K3 are met on the J/K seed itself (E.17); and on the J/K seed the drift falls with the step at the order of the scheme (ratio 28.1 and 27.0 for a halving of the step).

**Three prints.** These come from a rerun of the E1 of `--k` on the J/K seed (half-width 8, $N = 33$), with counters added.

| Print | $\delta = 0.32$ | $\delta = 0.5$ |
| --- | --- | --- |
| (a) bad events (non-positive inertia matrix, non-finite value), forward and back, at steps 0.03 and 0.015 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| (b) the starting $T$ against $U(0)$ | 0.4847 against 48.467 (1.00 percent) | 0.4171 against 41.709 (1.00 percent) |
| (b) at the turn, step 0.015: the fall of $U$, the rise of $T$ | 16.00, 15.96 (33.0 and 32.9 times the starting $T$) | 13.77, 13.71 (33.0 and 32.9 times) |
| (b) the drift at step 0.015 against the energy released (the fall of $U$) | $3.0 \times 10^{-3}$ | $4.8 \times 10^{-3}$ |
| (c) the largest return error at step 0.015, and where it sits | 0.722 at $(-5.5, -0.5, 3.0)$: 0.5 from the axis of line A (J), 8.1 from line B, 2.5 from the held shell | 0.763 at $(-4.5, -0.5, 3.0)$: 0.5 from line A, 7.5 from line B, 3.5 from the held shell |
| (c) the least gap of the seed on the nodes | 0 on the axes (198 nodes below $`g^*`$); 0.070 at the node of (c) | 0 (66 nodes below $`g^*`$); 0.250 at the node of (c) |

One sentence per print. (a) No node lost a positive inertia matrix and no value became non-finite. (b) The bound of K4 is $10^{-4}$ of a starting $T$ that is one percent of $U(0)$, and by the turn the seed converted about 33 times that $T$ into kinetic energy. (c) The largest return error sits next to the core of the J line, away from the faces.

**The plan's own facts, side by side.** The control ran on the analytic J/K seed, as E.7 orders, with the starting $T$ of the control of M5.47 (one percent of $`U(0)`$). The drift bound of the crossing rows of E.8 is measured against their own $T(0)$, the kinetic energy of the moving pair, which this control does not measure. Nothing is said here about rows that did not run.

### E.19 The rows

| Row | How It Ended |
| --- | --- |
| R (twelve) | CONVERGED, all twelve (below) |
| P, P0 (six) | not run: gated by K0 to K5 (E.7) |
| M (thirteen, with the copy on $H = 22$) | not run: gated by K0 to K5 |
| X1, X2, X0, Q1, Q2, S1, S2 at both spacings; X1h, X2h, X2b | not run: gated by K0 to K5 |

The record uses "not run" for a row gated by a control that was not met: such a row was never queued, while CUT, the end word E.8 gives for "not run or stopped at the wall cap", names the wall cap, which no row of this part reached.

**Rows R.** L-BFGS-B on `m5_42_eq42.Model` at $J = 0$, half-width 12, faces held at the analytic line along $x$, $r_s = 0.6$. CONVERGED means $\max \lvert \partial U / \partial m \rvert / h^3 \le 10^{-3}$ at the optimizer's end (the reading of E.21, item 12). The optimizer's message is RR (relative reduction of $F$) or AB (ABNORMAL). $T_a$ is the plan's value, $U$ of the slab $\lvert x \rvert \le 6$ over 12, with every plane of the slab at full weight, so that it spans 12.5 (spacing 0.5) or 12.375 (0.375) of length; $T_a / \ell$ is the energy per unit length (the trapezoid over the planes of the slab, end planes at half weight, over 12); $T_a$ reads 4.2 percent (spacing 0.5) and 3.1 percent (0.375) above $T_a / \ell$, so a comparison between the two spacings is read on $T_a / \ell$, not on $T_a$.

| Row | $\delta$ | Spacing | End | Message | Iterations | Gate | $T_a$ | $T_a / \ell$ | $r_c$ | (f) Classes, $x = \pm 2$ | Word |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R-I32 | 0.32 | 0.5 | CONVERGED | AB | 286 | $1.7 \times 10^{-7}$ | 0.0334 | 0.0321 | 1.050 | I, I | INTACT |
| R-J32 | 0.32 | 0.5 | CONVERGED | RR | 579 | $2.2 \times 10^{-6}$ | 0.4675 | 0.4488 | 0.339 | K, K | no label |
| R-K32 | 0.32 | 0.5 | CONVERGED | RR | 336 | $4.3 \times 10^{-7}$ | 0.2911 | 0.2794 | 0.341 | K, K | INTACT |
| R-I50 | 0.5 | 0.5 | CONVERGED | RR | 306 | $1.0 \times 10^{-7}$ | 0.0991 | 0.0952 | 1.021 | I, I | INTACT |
| R-J50 | 0.5 | 0.5 | CONVERGED | RR | 509 | $4.8 \times 10^{-6}$ | 0.5149 | 0.4943 | 0.721 | K, K | no label |
| R-K50 | 0.5 | 0.5 | CONVERGED | AB | 311 | $6.4 \times 10^{-8}$ | 0.1220 | 0.1172 | 0.794 | K, K | INTACT |
| R-I32 | 0.32 | 0.375 | CONVERGED | RR | 302 | $1.0 \times 10^{-7}$ | 0.0331 | 0.0321 | 1.053 | I, I | INTACT |
| R-J32 | 0.32 | 0.375 | CONVERGED | AB | 790 | $2.8 \times 10^{-6}$ | 0.4643 | 0.4502 | 0.337 | K, K | no label |
| R-K32 | 0.32 | 0.375 | CONVERGED | RR | 403 | $3.8 \times 10^{-6}$ | 0.2895 | 0.2808 | 0.338 | K, K | INTACT |
| R-I50 | 0.5 | 0.375 | CONVERGED | RR | 325 | $3.3 \times 10^{-7}$ | 0.0983 | 0.0953 | 1.025 | I, I | INTACT |
| R-J50 | 0.5 | 0.375 | CONVERGED | RR | 701 | $9.5 \times 10^{-6}$ | 0.5109 | 0.4954 | 0.718 | K, K | no label |
| R-K50 | 0.5 | 0.375 | CONVERGED | RR | 336 | $4.7 \times 10^{-7}$ | 0.1213 | 0.1176 | 0.787 | K, K | INTACT |

**The words of rows R, by the rule of E.9.** The I and K lines read INTACT: one core component in the slab $\lvert x \rvert \le 6$, one core cluster near the track in each of its 25 (spacing 0.5) or 33 (0.375) planes, and the seeded class by (f) on both planes. The four J lines read no label. INTACT fails because the class by (f) is K, not J. SPLIT fails because, although each plane holds two core clusters within 5.0 of the track, their weighted centroids coincide (separation 0.00, not more than $2h$). The slab holds two core components. These words gate only row P, which K0 to K5 had already gated.

**What the J lines are, as printed.** In the plane $x = 0$, the relaxed J line has a center where the two largest eigenvalues coincide ($-0.165$, 0.769, 0.769 at $\delta = 0.32$; $-0.097$, 0.809, 0.809 at 0.5). Around it lies a ring of core nodes where the two smallest eigenvalues come within $`g^*`$: at radius 3.9 to 5.3 for $\delta = 0.32$ (core nodes 3.91 to 5.26; the azimuthal mean of the least gap below $`g^*`$ from 3.88 to 5.28; at radius 4 the eigenvalues are 0.091, 0.224, 1.011) and at 2.6 to 3.8 for 0.5 (core nodes 2.65 to 3.77; the azimuthal mean from 2.64 to 3.78). Within radius 1.5, at $\delta = 0.32$, the profile of the least gap of the J line lies on that of the K line (largest difference 0.0054 at spacing 0.5 and 0.0064 at 0.375; figure below). At $\delta = 0.5$ it does not: the J profile lies above the K profile by up to 0.052 within radius 1.5 (0.329 against 0.301 at radius 1.0, spacing 0.5), and $r_c$ is 0.72 against 0.79. A print added at the build, not in the plan, reads the class on circles about the axis in the plane $x = 0$. At $\delta = 0.32$: K at radius 0.5 to 3, INVALID at 4 and 5 (on the ring). At $\delta = 0.5$: INVALID at 0.5, K at 1 to 2, INVALID at 3 (on the ring), J at 4 and 5. Both spacings read the same. On the I and K lines, the same circles read the seeded class from radius 1.5 (I) or from 0.5 or 1.0 (K) out to 5.

**The eigenvalue branches across the ring (a print outside the plan, added at the review of the record).** Along the rays $+y$ and $+z$ from the axis in the plane $x = 0$ of each end field, the three eigenvalue branches were followed by continuity (from node to node, the eigenvector of largest absolute overlap with the previous node's; `branches` in `m5_62_e_report.py`, written into the summary). On R-J32 at spacing 0.5, the branch lowest at the center ($-0.165$) rises to the middle far-field value (0.319 at radius 9), and a branch that starts at 0.769 falls to 0.001; the two exchange rank between radius 4 (0.091 against 0.224) and radius 5 (0.211 against 0.105), on the ring. On R-J50 at 0.5 the same exchange falls between radius 3 (0.197 against 0.287) and radius 4 (0.408 against 0.083). On R-K32 at 0.5 the branch lowest at the center stays lowest ($-0.166$ at the center, $-0.001$ at radius 10), with no exchange; R-K50 likewise. Spacing 0.375 reads the same at the radii read (0, 3, 6, 9, 12). Inside the ring the eigenvalues of the J line equal those of the K line (radius 1: $-0.118$, 0.518, 0.940 against $-0.119$, 0.520, 0.939 at $\delta = 0.32$). The reader of (a) orders the eigenframe by the rank of the eigenvalues. On the relaxed J lines two branches exchange rank on the ring, so the class K that (f) and the circle profile print inside the ring is named in a frame whose rank labels differ from the far field's by that exchange, and it is not comparable with the seeded class. No control of E.7 holds a field of this kind (H5 holds a melted core only). The seed and the lattice are symmetric about the line's axis and the part has no random input, so nothing in the relaxation selects a direction in which a piece could leave the axis. The faces are held at the analytic J line.

![Rows R at spacing 0.5: the plane x = 0 of the seed and of the end, the least gap and the middle eigenvalue (white: the core threshold g*)](../plots/m5_62_e_rows_R_050.png)

![Rows R at spacing 0.375: the same cross-sections](../plots/m5_62_e_rows_R_0375.png)

![Rows R: the azimuthal mean of the least gap against the radius in the plane x = 0, both spacings (g* black)](../plots/m5_62_e_rows_R_gap_profiles.png)

**Print (j), the pieces of a line (E.16), on rows R at the end of the relaxation.** The planes $x = 2$ and $x = -2$ read the same on every row. No cluster lies farther out than 5.0. Elements are named by class, with the sign of the reader's lift.

| Rows | Clusters Within 5.0 | Label (h) | Holonomy Of Each Piece | The Line As A Whole (Radius 1.5) |
| --- | --- | --- | --- | --- |
| R-I32, R-I50 (both spacings) | 1 | I | $+\mathrm{I}$, on the circle of radius 1.5 (radius 0.75 and 1.0 INVALID) | I |
| R-K32 (both spacings) | 1 | unlabelled | $-\mathrm{K}$, radius 0.75 | K |
| R-K50 (both spacings) | 1 | K | $-\mathrm{K}$, radius 1.0 | K |
| R-J32 (both spacings) | 2 (164 and 1 nodes at 0.5; 276 and 1 at 0.375), centroids 0.00 apart | unlabelled | NOT RESOLVED: no circle of radius 0.75, 1.0 or 1.5 is below the distance to the other cluster | K |
| R-J50 (both spacings) | 2 (88 and 5 nodes at 0.5; 172 and 9 at 0.375), centroids 0.00 apart | K | NOT RESOLVED, for the same reason | K |

### E.20 The words, the score, the expectations

| Row | Word |
| --- | --- |
| X1, X2, X0, Q1, Q2, S1, S2 | no label: not run (K0 to K5 not met, so no read from the stepper, E.7) |

**OW62-E1** ("Include a same-class pair as a control: it should reconnect.") is **not scored**. Because the rows did not run, neither RECONNECT nor any of PASS, REBOUND or HANG stands for S1 or S2.

The two cases of the document (a bridge with two junctions, or lines that hang with no bridge) have no word beside them, and neither does the author's context of 2026-11-29 (a crossing of J and K "leaves a −1 tether"; "A HANG or TETHER word would therefore be informative, not only a miss"): X1, X2, Q1 and Q2 did not run.

**The sentence on the split, not scored** (E.16): "A split of J is expected". As E.16 orders, these stand beside it: the calibration words of the J lines are no label at both $\delta$ and both spacings (not SPLIT, because the two clusters of each plane are concentric); print (j) reads them NOT RESOLVED; the class by (f) is K, a class named in the rank frame, which two eigenvalue branches exchange on a ring around the core (E.19); and XE1, below.

Each expectation is scored by one rule, the letter of its own row of E.11 (its statement and its contradiction clause).

| # | Expectation | Confidence | Outcome |
| --- | --- | --- | --- |
| XE1 | R reads SPLIT for J at $\delta = 0.32$ on at least one spacing | 60 percent | not met: no label at both spacings; its contradiction clause (INTACT on both) did not occur |
| XE2 | control C met with the speed of P within 0.01 of 1 | 85 percent | not scored: no row ran (no speed of P exists for the statement or its contradiction clause) |
| XE3 | X1 and X2 end with a word other than BRIDGE (no label included) | 65 percent | holds by its letter only: no row ran (X1 and X2 read no label) |
| XE4 | no row reads PASS for J / K | 95 percent | holds by its letter only: no row ran |
| XE5 | OW62-E1 is met | 50 percent | not met; contradicted by its letter (not scored counts as contradicted): no row ran |
| XE6 | every crossing row ends COMPLETE at both spacings | 75 percent | not met by its letter only: no row ran; its contradiction clause (any DRIFT or NON-FINITE) did not occur |
| XE7 | X1 or X2 reads CLASS LOST BEFORE CONTACT | 35 percent | not scored: no row ran (the precondition of its contradiction clause was never read) |

**Not in these findings, because no row ran:** the closest approach against time, the core sets at the snapshots that establish a word, the energy series of the rows, and the field cross-sections of the crossing rows. The Definition of done of E.1 names these for the crossing rows.

### E.21 Deviations

1. The readers were debugged against the control inputs in smoke runs before try 1 of the reader controls. The outputs were discarded and never read for a word. No threshold changed.
2. H1 to H7 ran at both spacings, 0.5 and 0.375 (the plan names none). A control counted as met only if met at both.
3. H3's failing input ("a wall, an invalid read"). On the task's reader, the trilinear interpolation spreads the wall over one cell, so the read is a wrong class (valid), not INVALID. The lines of the failing input stand at $(0, -2)$ and $(0, 2)$, so that the outer line's branch cut crosses the circle off the pair's axis; on the axis the wall vanishes by symmetry. The control fails on this input.
4. H6, "largest neighbor jump equal to one line's", was read as equal to within $10^{-9}$, relative to the larger of the two lines each seeded alone. The jump is the Frobenius norm of the difference of neighboring $3 \times 3$ matrices: the plan names no norm, and its plan-time values 0.131 and 0.900 use another one.
5. E.4 (e): a plane with no core node within 1.0 of the previous point holds no point at that snapshot and keeps its previous point; a height is the mean over the planes that hold a point; $d$ needs both points in the planes 0. The seeded K core reaches $`g^*`$ only within about 0.31 of its axis, so at spacing 0.5 a moving K line is often not resolved by a node.
6. E.4 (c): the overlap of the two geodesics is the longest run of nodes of one that lie within 1.0 (the radius of the tracker of (e)) of the other. Two shortest paths through a core tube several nodes wide need not share a node.
7. S ran on two synthetic lines, J as line A and K as line B (the classes of rows M); the plan names one line.
8. E.4 (j) and E.16: a cluster is within 5.0 when its weighted centroid is; the distance to the nearest other cluster is measured between weighted centroids.
9. K0 to K5 were not met, so no dynamics row was queued, and every word of E.9 and the score of E.10 are withheld. This is the stricter reading of E.7, together with the rule that a control gating rows gates them in the queue.
10. A defect of print (j) was fixed after rows R ended. The nearest other cluster was matched by position, so a cluster concentric with another had none; it is now matched by identity. The rows were not rerun: their end fields were re-read (`--reread-R`). No calibration word changed.
11. Two prints were added at the build, outside the plan, and enter no word: the class on circles of radius 0.5 to 5 about the axis of each row R (E.19), and the defect search with its three prints (E.18), which the coordinating session asked for.
12. The end words of rows R are read from the gate: E.8 gives "CONVERGED: $\max \lvert \partial U / \partial m \rvert / h^3 \le 10^{-3}$ at the optimizer's end; CAPPED at 10000 iterations; ABNORMAL at any other stop", read here as "any other stop" being a stop before the cap with the gate not met. Three rows ended with the optimizer's message ABNORMAL (a line search that could not lower $F$) with the gate met: R-I32 at spacing 0.5 (gate $1.7 \times 10^{-7}$, 286 iterations), R-J32 at 0.375 ($2.8 \times 10^{-6}$, 790) and R-K50 at 0.5 ($6.4 \times 10^{-8}$, 311); they read CONVERGED. Under the other reading (the message decides), the three end ABNORMAL, which E.13 gives no calibration word: R-I32 at 0.5 and R-K50 at 0.5 would lose INTACT, and R-J32 at 0.375 its print (j); nothing downstream changes, since rows P were already gated by K0 to K5.
13. The SPLIT rule's "two clusters per plane more than $2h$ apart" was measured, for the word as for print (j), between the weighted centroids of the two clusters, which coincide on the J lines (0.00). Measured between their nearest nodes instead (checked), the two clusters are 3.69 to 3.91 apart ($\delta = 0.32$) and 2.06 to 2.24 apart (0.5) over the planes of the slab, more than $2h$; the word would still be no label, because SPLIT also asks for classes of the two clusters whose product is J, and the two clusters are concentric about the axis, where the circles of print (j) read NOT RESOLVED (centroid distance) or K about both (the circle profile of E.19 at radius 0.75 to 1.0), whose product is $\pm 1$, not J.
14. 2026-11-30: the findings were corrected after an independent audit and a numbers check of 2026-11-30, in the lead blockquote, E.17 (K0 to K3, H7, H8, P1, the K3 digits), E.18 (the basis of the defect search; the side-by-side paragraph, whose multiples were removed), E.19 (the end words and messages, the two tensions, the J and K profiles, the ring extents, the word "not run"), E.20 (one rule for the expectations) and E.21 (items 12 to 14); the summary JSON was regenerated.
15. 2026-11-30, added at the review of the record by the coordinating session, a print outside the plan entering no word or score: the eigenvalue branches followed by continuity along two rays of each relaxed J and K line (E.19), with the limit it backs carried into the lead blockquote, E.19, E.20 and E.22; the summary JSON was regenerated (`branches_R_outside_the_plan`).

### E.22 What this does not show

The limits of E.1 stand. The action is the plan's choice (E.2, EQ1), with toy parameters ($L_1 = 0.03$, $\kappa = v = 1$) on two spacings and no continuum limit. The run has one geometry, one seed construction and the real symmetric $3 \times 3$ tensor only, and nothing here is the evolution of the verified $4 \times 4$ Lagrangian. Beyond those limits, this run shows no dynamics at all. It did not read whether two lines of different class bridge, tether, hang or rebound under this action, whether a same-class pair reconnects, or the transverse speed of a relaxed line on the lattice. The failure of K4 and K5 is a statement about E1 on the analytic seed with the bounds of M5.47 (E.18); it says nothing about the drift of a crossing row, since none ran. The lines of rows R were relaxed with faces held at the analytic seed on half-width 12, so their words and prints are not statements about a free line. The class K read inside the ring of the relaxed J lines is named in the rank frame of the reader, which two eigenvalue branches exchange on that ring (E.19), and is not comparable with the seeded class; the relaxation, symmetric about the axis and without random input, selects no direction in which a piece could leave the axis.

**Not computed** (from E.15, which stands): the runs of M5.58; the 3D stack of M5.21.2b and the $4 \times 4$ Lagrangian; seeds with overlapping supports; the pairs I / K and I / J; $\delta$ other than 0.32 and 0.5; other offsets and angles; free or periodic faces; any read after the causal window; a relaxed seed for the pair; synthetic fields of real junctions; the document's native test and its 26 percent; the author's complex-frame note; any number in physical units; any cell of the scorecard. Added by this run: every row of E.8 other than R, and the controls C, M, B, D and T.

### E.23 Equation-to-code map (new code)

| Term | Function | File |
| --- | --- | --- |
| $\theta_A$, $\theta_B$ of E.5 (half-spaces, image lines, contraction by $\gamma$) | `pair_M` | [`m5_62_e_seeds.py`](../scripts/m5_62_e_seeds.py) |
| the core blend $D'$, $w = 1 - e^{-(r / r_s)^2}$ | `blend`, `weight` | `m5_62_e_seeds.py` |
| $R_a = e^{\theta G_a}$, $M = R_A R_B D' R_B^{\mathsf T} R_A^{\mathsf T}$ | `rot`, `compose`, `pair_M` | `m5_62_e_seeds.py` |
| the rate $[M(\tau) - M(-\tau)] / 2 \tau$ and the taper | `pair_state`, `taper` | `m5_62_e_seeds.py` |
| the lines and strands of H1 to H8, the harmonic product | `line_M`, `strands_M`, `harmonic_product_M`, `calib_line_M` | `m5_62_e_seeds.py` |
| (a) $q(F)$, the lift over $Q_8$, $h = q_0^{-1} q_N$, validity | `quat`, `_lift`, `holonomy` | [`m5_62_e_reads.py`](../scripts/m5_62_e_reads.py) |
| (b) the core set (least adjacent gap below $`g^*`$), ports, components | `gaps_of`, `Snap`, `ports_and_components` | `m5_62_e_reads.py` |
| (c) the pairing sums, $m = (s_2 - s_1)/2$, the middle | `geodesics`, `pairing` | `m5_62_e_reads.py` |
| (d) the separating plane | `plane_read` | `m5_62_e_reads.py` |
| (e) tracks, heights, $d$, order; (f); (h); (j) | `track_point`, `track_line`, `height`, `classes_f`, `label_h`, `pieces_j` | `m5_62_e_reads.py` |
| the configurations and the words of E.9 | `configuration`, `history_word` | `m5_62_e_reads.py` |
| (g) the speed estimators | `lsq_slope`, `moving_heights`, `line_speed`, `pulse_tracks`, `pulse_speed` | `m5_62_e_reads.py` |
| K0 to K5 on the seed, E1, the defect search and its prints | `controls_k`, `run_e1`, `e1_of_record`, `e1_diag` | [`m5_62_e_run.py`](../scripts/m5_62_e_run.py) |
| V (the vacuum job and its read) | `vacuum_v1` | `m5_62_e_run.py` |
| rows R, the tension ($U$ of the slab over 12), $r_c$, the calibration words | `run_R`, `udens`, `u_slab`, `core_radius`, `calib_word` | `m5_62_e_run.py` |
| the flag of P0 (unused: P0 did not run) | `FieldP0` | `m5_62_e_run.py` |
| the dynamics rows and their reads (unused) | `run_dynamics`, `pulse_state`, `read_P`, `read_M`, `read_X` | `m5_62_e_run.py` |
| the summary and the plots | `report`, `plots` | [`m5_62_e_report.py`](../scripts/m5_62_e_report.py) |

The stepper, the action and the tracer's assembly are imported unchanged from `m5_47_evolve.py`, `m5_42_eq42.py` and `m5_23_2_tracer.py`.

### E.24 Regeneration

Run from the repository root, with one thread per process. The heavy arrays stay local, under `research/checkpoints/m5_62/e/`.

| Output | Command |
| --- | --- |
| the reader controls | `python -I openwave/xperiments/m5_liquid_crystal/research/scripts/m5_62_e_reads.py --selftest --out <file>` |
| K0 to K5, V | `python -I .../scripts/m5_62_e_run.py --k 0.32` (and 0.5); `--v 0.32` (and 0.5) |
| the defect search and its prints | `python -I .../scripts/m5_62_e_run.py --e1-record`; `--e1-diag 0.32` (and 0.5) |
| a row R (end field `rows/<row>/end.npz`, end file `rows/<row>.end.json`) | `python -I .../scripts/m5_62_e_run.py --row R-J32-050` (the twelve names: `--list`); remove an existing end file first |
| the summary (with the branch print of E.19) and the plots | `python -I .../scripts/m5_62_e_report.py` |

## INTERIM RECORD (2026-11-30): three parts ended, part D running, an interim post to the author

The go was given on 2026-11-30 at 17:46 UTC, under the one wall cap of § The run as one job. Three parts ended that day; part D ran on. This section records the state at the interim post; the review of the task is written when part D ends.

| Part | How It Ended | Words And Scores | Record |
| --- | --- | --- | --- |
| A | every control met; the plan's inversion read (V2) failed on all twelve stored states | the neutral state: ZERO at both spacings, BELOW THE BAND by the rule of the plan; OW61-1 not scored; printed beside, a half-turn symmetry of the stored fields that makes the zero exact | [M5.61](m5_61_task_details.md), findings §§ 9 to 17 |
| D | running | none yet | [M5.60](m5_60_task_details.md) |
| E | the reader controls and the vacuum control met; K4 and K5 of the stepper not met on the analytic seed, so no dynamics row was queued | every word of E.9: no label (not run); OW62-E1 not scored; twelve relaxed single lines read, with the print of the pieces | § Findings of part E above |
| C | ten of twelve controls met; C10 and C11 not met at their first try, so no row of the grid ran | 48 of 48 points NOT RUN; the run word NOT READ; nothing scored | [M5.59](m5_59_task_details.md), findings §§ 12 to 19 |

**The checks.** Each of the three records was checked before this section was written: a recomputation of its numbers with separate code on a different model, and an adversarial audit in a fresh context with a neutral brief. The audits found one blocker each in parts A and C (a sentence of the record, in both cases; no outcome) and none in part E; every finding was folded into the record, and the folds were read but not audited again. The builder and the auditor of a record were instances of one model family, in separate contexts.

**The author's post of 2026-11-30.** While part D ran, the author released capstone 5.0 ([thread record](m5_32_convo.md)). Its two volumes were read on OpenWave that day for what bears on the four parts. The post and the record withdraw or change no request of this task; the record says in Part I that a dynamic crossing run decides between its two cases of a crossing, and lists the crossing of part E among its next gates (item 56); its base action carries no kinetic term of the frame ($Z \lVert \partial M \rVert^2$), a term the action of part E carries with a small weight ($L_1 = 0.03$), while the action of part D has $L_1 = 0$ and a gradient term weighted by the potential, zero in the vacuum; it still carries the lattice action of 2026-11-26 with its analysis of reflection positivity, and names a positive reference with independent temporal links; and the post adds three suggestions for outside runs (a gap-closing barrier, a comparison of two forms of the curvature term, a linking diagnostic), which were not filed as tasks when this section was written.

**The user's rulings of 2026-11-30.** Part D runs on to its end or to the wall cap. No second try of the stage-0 controls of part C is taken: the reading of [M5.59](m5_59_task_details.md) § 16, item 4, stands, and the grid waits for the author's answer. The first findings and the questions below go to the author in one interim post on discussion #186 before the run ends; the results of part D follow in a later post. This departs from the one results post of § The run as one job, and is recorded as a deviation of the task.

**A repair of markup (2026-11-30).** After the interim landing, the pages of the three documents were read in a browser. Fourteen formulas showed as source, where the page had taken an underscore or an asterisk between two formulas for emphasis, or a dollar sign next to a letter, a quotation mark or a closing parenthesis for text: five in the plan of part E and its findings (the two thresholds of control T, the two sets of the word APART, KEPT, one energy in E.18, the core threshold in E.19, the signed classes of print (j)), two places in the plan of [M5.61](m5_61_task_details.md) (§ 1 and V5), and three in [M5.59](m5_59_task_details.md) (§ 3, C9 and § 16). Their markup was repaired; no symbol, number or word of a plan or of a finding changed.

**The questions put to the author in the interim post.** (1) Part E: from which seed and on which action and time part the crossing should be planned again, the controls of the stepper not being met on the analytic seed, and the relaxed J line not being the seeded one. (2) Part C: whether the grid of the lattice action of 2026-11-26 is still wanted, and with which rule for the two controls that were not met, or whether the run is better spent on the positive reference the record names. (3) Part A: how the author reads the score of OW61-1 beside the half-turn symmetry. (4) Which of the three suggestions of the post of 2026-11-30 comes first after this task.

**The author's answer to the interim post (2026-11-30 20:17 UTC; [thread record](m5_32_convo.md)).** "Thank you, and please keep part D running."

| Question | The Author's Answer | What It Does |
| --- | --- | --- |
| 1 (a), the seed of the crossing | "Yes": a pair relaxed at rest, with the stepper's controls repeated on that seed | a new plan of the crossing, a later task |
| 1 (b), what a J line is | "Yes": the relaxed J structure crossed with a K line and reported as such; "one cheap static row first: break the axial symmetry with a small seeded tilt and see whether a piece leaves the axis" | the same plan, with the static row first |
| 1 (c), the action | "Yes": the action of M5.42 with $L_1 = 0.03$ and the time part of M5.47 | the same plan |
| 1, added by the author | "Run at δ = 0.5," or with a finer spacing at δ = 0.32, "so that every core spans at least about two spacings" | the same plan; a limit of the reads of this run, below |
| 2, the lattice | "Your amendment is fine with us"; public and dated before the rerun; "the static grid stands", after the barrier "if time is short" | an amendment of the plan of [M5.59](m5_59_task_details.md) before any rerun |
| 3, the score of OW61-1 | "Keep the frozen \"not scored\". Beside it, record our reading: **not met.**" | recorded beside the score in [M5.61](m5_61_task_details.md) § 14 |
| 4, after this task | "the gap-closing barrier first", with a form that can be coded on the real frame | a new task |

**A limit of the reads of part E at δ = 0.32, from the author's answer (evidence, not resolution).** The author reports that on their lattice a line's core "costs nothing unless the lattice resolves it", and reads our table: "Your core radii at δ = 0.32 (0.34 for K and J) are below your spacing of 0.375", while the lines at δ = 0.5, with core radii from 0.72 to 1.03, "are resolved". The core radii are those of E.19 (0.34 at δ = 0.32 for the K and J lines, at spacings 0.5 and 0.375). The reads of the K and J lines at δ = 0.32 (their energies, their core radii, the equality of the J line's inner eigenvalues with the K line's) therefore carry this limit: their cores span less than one spacing in radius. The I lines, and every line at δ = 0.5, have core radii from 0.72 to 1.05. No word of this run changes by it; a new plan of the crossing takes the author's condition as a rule.

**Also in the answer, not read or checked on OpenWave.** Two results of the author's side since capstone 5.0: that the complex four-line flag of 5.0 has no line defects, so that part E, on the real frame, "is therefore the 2108-relevant line work"; and that a smooth B = 1 texture of the real frame unwinds on their lattice through lines whose cores the lattice does not resolve. Their scripts are offered "on request"; none was requested or read.


## TASK REVIEW (2026-12-01)

**Task Duration:** 27:21 (from the go, 2026-11-30 12:46 EST, to the review, 2026-12-01 16:08 EST)
**Usage Cap Triggered:** NO

**Results.** All four parts ended inside the wall cap of 48 hours; nothing was cut. ⚠️ Part A ([M5.61](m5_61_task_details.md) §§ 9 to 17): every control met; the neutral state reads ZERO at both spacings, and the plan's inversion read failed on all twelve stored states, so the word is BELOW THE BAND and OW61-1 is not scored; printed beside, a half-turn symmetry of the stored fields that makes the zero exact, and the author's own reading of the score, "not met". ❌ Part E (§§ E.17 to E.24 above): the reader controls met; two controls of the stepper not met on the analytic seed, so no dynamics row ran, every word of E.9 reads no label and OW62-E1 is not scored; twelve single lines were relaxed, and the relaxed J line was found to be a structure of its own. ⚠️ Part C ([M5.59](m5_59_task_details.md) §§ 12 to 27): at the first try two stage-0 controls were not met and no row of the grid ran; under an amendment the author accepted, public before the rerun and declared not blind, 384 chains ran: 40 of 48 points read NOT COULOMB, 4 NOT EQUILIBRATED, 4 STARTS DISAGREE; the run word is NO WINDOW AMONG THE 40 POINTS READ; nothing is scored. ❌ Part D ([M5.60](m5_60_task_details.md) §§ 13 to 21): C0 to C6 met (C6 at its second try); the lowest branch reads COAXIAL at spacing 0.5 and TURNED at 0.375; C7 at 0.5 not met, C7 at 0.375 no label (FELL), C8 not met at both spacings; by the plan's rules no held ladder ran, $M_c$ carries no value and OW57-2 is not scored.

**Issues / blockers.** (1) No prediction of the author was scored in this task: each part stopped at a control or a rule of its own plan before the scored read. (2) The held ladder failed a second time, in another way than in [M5.57](m5_57_task_details.md): there the hold met its target with a ring's center short of it; here the hold moved the rings over the first targets, and at the next the rings turned and stayed apart while the held moment met its target (part D § 15; a print, since those rows are not in hold). The moment that is held does not fix the separation and the orientation the ladder needs. (3) A fault of the plan of part D, found by the audit of its record: the plan states that the rings of the pair at spacing 0.5 sit 0.013 from a node plane; the stored end has them 0.013 from the midplane, so the targets of C8 at 0.5, kept as written by the plan's rule, put the rungs within 0.04 of node planes, the placement the plan states it avoids (part D § 18). C8 at 0.5 is not met on another clause whatever the step identity reads. (4) The stepper of part E was not validated on an analytic seed; the crossing was planned again from relaxed states ([M5.63](m5_63_task_details.md), closed at its static stage; [M5.65](m5_65_task_details.md)).

**Checks.** Each part's record was recomputed with separate code on a different model and audited in a fresh context with a neutral brief before it was reported; every finding was folded. Parts A and C: one blocker each, a sentence of the record in both cases and no outcome. Part E: no blocker. The rerun of part C: one blocker, a score written against its own table, folded. Part D: no blocker, one major (item 3 above) and twelve minors.

**Deviations from plan.** Those listed in each part's record. Of the task itself: the results went to the author in two interim posts (2026-11-30 and 2026-12-01) before the last part ended, by the repo owner's rulings, where § The run as one job names one results post; part C was run a second time under a dated amendment. The repo owner approved this review with the deviations as listed.

**Action needed.** The results post to the author on discussion #186 for part D and for the static rows of M5.63 (the [thread record](m5_32_convo.md) holds its row), with the question whether a held ladder is still wanted: a third one needs a hold that also fixes the orientation of the rings, a new instrument with its own controls (holding the fitted centers was set aside by the author on 2026-11-27 as "not differentiable through the fit"). A later plan checks each stated position of a stored state against the stored field before it places targets on it.

**Scope.** Four actions and four sets of static or sampled states, each with the limits its part states. The record supports: a zero moment of the neutral state that is exact by a symmetry of the stored fields; a relaxed J line that is not the seeded one; no Coulomb window among the 40 points read of one isotropic lattice action on the sizes run; a lowest free pair that is coaxial at spacing 0.5 and turned 36.4° at 0.375; and that the one-moment hold of part D is not accepted at either spacing. It supports no statement on OW61-1, OW62-E1, OW57-1 or OW57-2, on a crossing of two lines, on the energy against a held separation, or on a Coulomb phase of the author's native action.

**Model documents.** The model briefing, the canonical registry and the scorecard state nothing this review changes.

**Findings.** Each of the four parts ended at a control or a rule of its own plan before the read its prediction is scored on, so no prediction of the author was scored. Beside that, the neutral state's moment is zero by symmetry, the relaxed J line is a structure of its own, the lattice action shows no Coulomb window on the sizes run, and the pair of rings, pushed together by the hold, turned and stayed apart.

**Research docs created / updated.** This document (the frame, the plan and findings of part E, the interim record, this review); [M5.61](m5_61_task_details.md), [M5.60](m5_60_task_details.md) and [M5.59](m5_59_task_details.md) with the findings of parts A, D and C; the scripts [`m5_61_reads.py`](../scripts/m5_61_reads.py), `m5_62_d_*.py`, `m5_62_e_*.py`, `m5_62_c_*.py` in [`../scripts/`](../scripts/); the summaries `m5_61_summary.json` and `m5_62_*_summary*.json` in [`../data/`](../data/); the plots `m5_61_*.png` and `m5_62_*.png`, embedded in the findings; the [roadmap](../m5_roadmap.md) row and change-log entries; the [thread record](m5_32_convo.md).

## After the review: the author's answer (2026-12-02)

The author answered the results post on 2026-12-02 at 06:55 UTC ([discussioncomment-20073321](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20073321); [thread record](m5_32_convo.md)) and took its four defaults. On the held ladder: "Third ladder: none. We agree with your reading of part D, that one moment of the pair does not fix the separation and the orientation together; a second instrument is not worth its controls now." The ladder of [M5.57](m5_57_task_details.md) and [M5.60](m5_60_task_details.md) is not run a third time and OW57-2 stays not scored. The other answers are recorded where they act: the gate on a moving core and the reading of the box print in [M5.65](m5_65_task_details.md); the floor, the gap and the direction of the bound in [M5.64](m5_64_task_details.md).
