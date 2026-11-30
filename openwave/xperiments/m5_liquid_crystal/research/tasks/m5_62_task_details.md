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
| T, two thresholds | every crossing row, the core set at $g_*$ and at $0.7 g_*$ | the same word | a word set by the threshold | that row's word |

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
| APART, KEPT | two components, $\lbrace$x+, x−$\rbrace$ and $\lbrace$y+, y−$\rbrace$, the order kept |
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
