# M5.64: the gap-closing barrier of a B = 1 texture on the real frame

> Opened 2026-11-30 from the author's posts of that day on discussion #186: the release of capstone 5.0 ([discussioncomment-20035493](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20035493), 19:43 UTC), which names the barrier as a place "Where your stacks could decide fastest", and the answer to the interim post of M5.62 ([discussioncomment-20036120](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20036120), 20:17 UTC), which puts it first after that task and gives it a form that can be coded. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: staged (2026-12-02), amended twice the same day, a third time on 2026-12-03 and a fourth time on 2026-12-04 (the four amendment sections); stage S ran under the go of 2026-12-02 and stage S2 (the print rows) under the go of 2026-12-03.** The plan at the end of this document (§ TASK PLANNING) freezes every row, rule and word before any run; nothing runs before its audit, the author's answer to its questions or the user's ruling to run on the defaults, and the user's go.

## The ask (2026-11-30)

From the release post: "Relax a B = 1 texture in a potential written in the eigenvalue gaps", with $W \propto \Delta^p$ and $p$ from 8 to 10, "Then compute the least action of a path that closes a gap and unwinds B." From the answer: "the gap-closing barrier first", and "It is reframed by tonight": if the clock charge is exact, the barrier governs the processes that change B by two; if a term odd in lepton number exists, it "governs the proton directly. Either way it is the number to compute."

The form the author gives, "on the real frame", quoted or restated row by row (evidence, not resolution; nothing of it was checked on OpenWave when this document was opened):

| Item | The Author's Words |
| --- | --- |
| Field | $M = R \ \mathrm{diag}(\lambda_1, \lambda_2, \lambda_3) R^{\mathsf T}$, "with axis 1 the charge axis"; the spectrum ordered, $\lambda_3$ free, $\lambda_2 = \lambda_3 + s_{23} e^a$, $\lambda_1 = \lambda_2 + s_{12} e^b$ |
| Energy | $c_2 \lVert \partial M \rVert^2 + c_4 \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2$; $W = K \sum_{\mathrm{gaps}} (1 - (g/s)^2)^2$, "whose heights scale as s^p with p = 10 as tested"; "optionally" a term $c_6 (B^0)^2$ |
| B to hold | "the Hopf charge of the axis-1 director (Whitehead integral)"; "Track the Q₈ plaquette holonomy at every step, so that an escape through lines is seen and not mistaken for a smooth unwinding." |
| Seeds | "the smooth texture, and the line knot (a J-line through an I-loop)" |
| Action of a path | "a string-method path in configuration space from the knot to the unwound state", with $S = \int ds \sqrt{2 M_{\mathrm{eff}}(s) (E(s) - E_0)}$ and $M_{\mathrm{eff}}$ "from M5.47's time part" |
| Resolution | "cores of at least 3 spacings, set by K" |
| What to report | "E(s), the gap minima, where axis 1 first becomes undefined (a hedgehog point or a J/K half-line core), and S" |

The target of the release post: a product of the barrier and a size of 10 to 20 GeV fm. The author names records: capstone 5.0, Part I, Secs. I.5, I.7 and I.8 (the proton row of the experimental ledger), and a kit of their scripts (`knot3d.py`, `q8_lines.py`) "which we can share"; no script of the author was requested or read when this document was opened.

A warning of the same answer bears on any such run: a smooth B = 1 texture of the real frame "with an energy built from M alone, unwinds within a few hundred steps" on their lattice, through half-lines of $Q_8$ when the gaps are stiff and through a partly melted core when they are soft, since a line's core "costs nothing unless the lattice resolves it".

## What a plan has to settle

1. The discrete Hopf charge of a director and its controls (a known texture of charge 1, a trivial one, a failing input), and the plaquette holonomy in $Q_8$ as a reader with its own controls; the readers of part E of [M5.62](m5_62_task_details.md) are a start for the second.
2. The parameters the author leaves open ($c_2$, $c_4$, $K$, $s_{12}$, $s_{23}$, the grid, the faces), each as the plan's choice or as a question to the author.
3. The string method: its images, its end states, its convergence rule, and a control on a path whose least action is known.
4. The resolution rule (cores of at least three spacings) as a gate on every state read.
5. What the lattice trap of the author's answer means for the smooth seed: a control that tells an unwinding through unresolved lines from a path of the continuum.
6. Units: the plan reads numbers in lattice units; any number in GeV fm needs the author's map.

## The author's post of 2026-12-01: a kit, and three points that change the ask

The author answered the note of 2026-11-30 at 05:35 UTC ([discussioncomment-20044536](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20044536); [thread record](m5_32_convo.md)) and attached a kit as a zip file: their current B = 1 relaxation, a gauge-covariant reader of the $Q_8$ plaquette with unit tests, an audit of the degree of a smooth lift, a nearest-bond stencil, the 16 cases on their cluster, and a README with every value they tested. The older `q8_lines.py` named above is withdrawn by the same post ("Please do not use our older `q8_lines.py`"). The kit was downloaded on 2026-12-01 (a zip of 11289 bytes, md5 `861d45fefadf2179a917bb751dede560`: six files, 24108 bytes), screened, and its README read; none of its code was run. Its README says to read it as data and to write new code from the equations. Whatever it holds is evidence, not resolution, until checked on OpenWave.

| Point | The Author's Words | What It Changes In A Plan |
| --- | --- | --- |
| Stencil | "Centred differences read only every other site, so a checkerboard field costs zero energy in them. Use nearest bonds for the tensor terms." | the engine of the M5.42 action already writes its terms on one-sided differences between neighbors ([`m5_42_eq42.py`](../scripts/m5_42_eq42.py)); the $c_4$ term is new code and takes the same stencil, with a control on a checkerboard field |
| Continuum references | units $c_2 = 1$, $c_4 = 4$, vacuum spectrum (1, 0.4, 0): "hard-gap floor E ≥ 909.58 for \|B\| = 1"; "hard radial B = 1 solution: E = 1457.67, winding rms radius 2.61"; "A relaxed lattice energy below the floor means B was lost." | two numbers a control can be held to, once the plan has checked their derivation or reproduced them |
| What the barrier is | "With soft gaps, the static infimum of the B = 1 sector is zero. So a barrier exists only from a metastable branch, or with a protection term." | item 5 of the list below becomes the first question: a plan has to name the metastable branch (or the protection term) the barrier is measured from, and what it reports when no such branch is found |
| Where B changes | B "can change only where that axis is undefined, at a single point event"; "please record, on each path, where and when axis 1 first becomes undefined: λ₁ = λ₂ or λ₁ = λ₃ at a point"; "also check that no Q₈ plaquette or ambiguous link appears before that, to rule out lattice slip" | the report of each path, and a reader of the first degeneracy with its own controls |

## The author's post of 2026-12-01 20:34 UTC: capstone 5.1 and what to record

The author announced capstone 5.1 ([discussioncomment-20063697](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20063697); [thread record](m5_32_convo.md)) with four points on the barrier. The two PDF volumes were downloaded that day and Part I, Sec. I.0b, which the post cites, was read; nothing of it was checked on OpenWave (evidence, not resolution).

| Point | The Author's Words | What It Changes In A Plan |
| --- | --- | --- |
| The events in a 3×3 real frame | "a gap closes on codimension-2 sheets. So a B-changing history sweeps a degeneracy worldsheet, with action = tension × area"; in the 4×4 real tensor B changes instead through four point events | the report of each path: "where the protecting gap first closes, and the area and duration of that sheet". A reader of the set where a gap is closed along a path (its extent in space at each image, its extent along the path), with its own controls; the earlier post asked for the first point where axis 1 becomes undefined, and the two are reported together |
| Soft gaps | "With soft gaps the static infimum of the B = 1 sector is zero, so any protection must come from hard gaps or a protection term." The capstone adds that with the gaps soft the tension of the sheet is zero | as in the post of 05:35 UTC: the plan names the hard-gap branch or the protection term the barrier is measured from |
| A floor to test | every history obeys $S_E \ge \frac{\sqrt{2}}{n+1} h_{\min}^{n+1} \sqrt{\lambda_6} \ v_h \lvert \Delta B \rvert$ if the action holds a smooth sextic $\lambda_6 h^{2n} B_\mu B^\mu$ and a stiffness $\frac{1}{2} v_h^2 (\partial h)^2$ of the gap $h$; "If your action has those terms, h_min of the relaxed knot and the measured path action test it." | the form of the ask above holds the sextic only as an option, $c_6 (B^0)^2$, with no factor of the gap, and its gradient term is $c_2 \lVert \partial M \rVert^2$, not a stiffness of the gap alone: the action of M5.42 has neither term. A plan either adds both terms as the author defines them (then $n$, the normalization of $h$ and the map from $c_2$ to $v_h$ are questions to the author) or states that the floor is not tested |
| What the number means | "A classical unwinding alone is not a decay"; "Your barrier numbers are therefore lower bounds on the decay action, not its value." | a limit every record of this task states: the action of a path is a lower bound on a decay action, with a lepton part not computed (the direction of the bound is corrected by the author's answer of 2026-12-02, in the section below: an upper bound on the least action over paths) |
| No Gauss law for B | "This is a consistency point, not a request to compute anything." | nothing |

The capstone section sorts two readings of which frame carries B and calls the 3×3 reading, the one this task computes in, "a weak branch" kept "until its orientations are relaxed"; that is the author's reading of other data and changes no item of the ask.

## The author's answer of 2026-12-02: the floor is not tested, the gap is the top pair, a path's action is an upper bound

The author answered the results post that closes M5.62 on 2026-12-02 at 06:55 UTC ([discussioncomment-20073321](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20073321); [thread record](m5_32_convo.md)) and took its four defaults, "with one addition to 3 and one correction to the plan of M5.64." Nothing of it was checked on OpenWave when this section was written (evidence, not resolution).

| Point | The Author's Words | What It Changes In A Plan |
| --- | --- | --- |
| The floor | "do not test it. Record h_min and the action of each path, as you propose" | the plan adds neither the sextic term nor the stiffness of the gap; it reports $h_{\min}$ and the action of each path, and states that the floor is not tested |
| Which gap $h$ is | the protecting gap "is the gap between the two TOP eigenvalues of the hard block. A pin on the norm alone is bypassed through a double top eigenvalue"; "So h should be that top-pair gap." | in the ordered spectrum of the form above the top pair is $\lambda_1$ and $\lambda_2$, so $h$ reads as $\lambda_1 - \lambda_2 = s_{12} e^b$, the gap whose closing leaves axis 1 undefined. "The hard block" is defined neither in the form of the ask nor in the section of capstone 5.1 that was read, and the author cites work of their side later than that release, not read: the reading of $h$ on the 3×3 real frame and its normalization (by $s_{12}$ or not) are the plan's, put to the author as a default |
| The closure region | "if it is cheap also the size of the region where the gap is closed (its radius or area at the moment of closure)"; a sextic term "would make a point-like closure cost about c6/a²", a statement "being checked" on their side; "so that number would let the floor be evaluated later without rerunning" | joins the reader the post of 2026-12-01 20:34 UTC asked for (where the gap first closes, the area and duration of the sheet). On a lattice "closed" needs a threshold on $h$ and the region a measure in spacings: both are set in the plan with a control. The length $a$ of the estimate is not defined in the post |
| The direction of the bound | "The decay action is the least action over all paths, so the action of any one path is an UPPER bound on it (a lower bound on the rate), not a lower bound. A lower bound needs an inequality over all paths"; "Please state it that way with each number." | corrects the row "What the number means" of the section above, and the sentence of our post of 2026-12-01 21:32 UTC that followed it. Every record of this task states the action of a path as an upper bound on the least action over paths; a path the string method has converged is a minimum-energy path, which need not be a least-action path, and stays an upper bound. The other limit of the earlier post (a classical unwinding without a lepton "is not a decay") is stated apart, and no number of this task is called a bound on a physical rate |
| The order | "Order: M5.64 first." | this task is planned before [M5.65](m5_65_task_details.md) |

## TASK PLANNING (2026-12-02; staged: the words are frozen before any run)

### 1. Scope, what the plan-time reads changed, limits, done, gating

**Scope.** The ask of the stub, in the form the author gave it on 2026-11-30 and amended on 2026-12-01 and 2026-12-02 (the sections above): relax a B = 1 texture of the real frame in a potential written in the eigenvalue gaps, find the branch a barrier can be measured from, and compute the action of a path from that branch to the unwound state, recording $E(s)$, the minima of both gaps, $h_{\min}$ with $h$ the top-pair gap, where and when axis 1 first becomes undefined, whether a $Q_8$ plaquette or an ambiguous link appears before that, and the size, area and duration of the set where the gap is closed. The task runs in two stages, both frozen here: a static stage S (§ 5) and a path stage P (§ 6), whose rows follow from stage S's words by rules fixed now. The go names the stages it covers (S alone, or S and P); no rule needs a human decision between the stages. Every action this task reports carries one of two sentences. On a reported row, the sentence the author asked for: **the action of one path is an upper bound on the least action over paths (the decay action), up to the quadrature difference printed beside it**; not its value and not a lower bound. On a print row: **the action of one path of the lattice functional, an upper bound on that functional's least action over paths; with cores below the gate it is not a bound of either sign on the model's least action** (the author: a core "costs nothing unless the lattice resolves it").

**What the resolution rule leaves of the ask (§ 4).** At the K where the B = 1 branch is expected to hold in the box of the rows (K of about 300 and above, fact 7), the core of a closing top gap has a half-gap radius of about 0.09 or less (fact 8), and a core of three spacings across needs a grid of at least 197 nodes per axis on half-width 6. No grid of this plan (at most 144 per axis) reaches it, so **by design no path row of this plan can report a barrier of the model**. Stage S reads what can be read on these grids: the three-dimensional threshold of the branch in the cube, how B is lost on these grids, and the transverse size of the cores that form. **What a static loss can say here:** every top-gap closure of stage S is below the gate by design (design ratios of at most 1.10), so a loss through a closing gap reads LOST, UNRESOLVED CLOSURE (§ 5); the loss words tell whether, on this lattice, the frame turned with the top gap open before a top gap closed under half its vacuum value, or the reverse. That is a property of the lattice rows, not a statement of how a resolved texture unwinds. Stage P runs at most two PRINT rows on the branch, whose every number is marked a print from a core below the gate; the rule for reported rows stays frozen for a later amendment with finer grids. Question Q1 puts the conflict to the author.

**What the plan-time reads changed.** Probes on analytic fields, one-dimensional radial solves (in infinite space and in balls), a one-dimensional line-core solve, a two-dimensional toy and a stencil control; no field of the plan was relaxed on a three-dimensional grid and no path between field states was searched. Numbers so obtained are marked "at plan time".

| # | Fact | Checked By | Rule It Gives |
| --- | --- | --- | --- |
| 1 | **The two continuum references are reproduced.** The hard radial B = 1 solution: $E$ = 1457.674 with $E_2$ = 728.83 and $E_4$ = 728.85, winding rms radius 2.6089 (the author: 1457.67, $E_2 = E_4$ = 728.84, 2.609). The floor 909.58 follows from two identities of the frame (§ 2, equation (3)), checked on 200 random frames to $3 \times 10^{-15}$: $4 \sqrt{c_2 c_4} \cdot 3 \lvert g_{12} g_{13} g_{23} \rvert \cdot 16 \pi^2$ = 909.5827 | one-dimensional solve on a mapped grid (800, 1600, 3200 cells: 1457.679, 1457.675, 1457.674); the identities on random frames | both are controls of the plan (R1, R2); the floor holds only where the spectrum is frozen, so "below 909.58" is a read of the hard rows alone |
| 2 | **On the hedgehog ansatz the functional is the standard radial quartic sigma model** with $\alpha = \frac{8}{3} c_2 S_I$ = 4.0533 and $\beta = \frac{32}{3} c_4 S_J$ = 24.644 (equation (4)); the angular means were fitted as cosine series in $f$ with residual $3 \times 10^{-14}$ | the angular quadrature against closed forms | the radial references are exact for the ansatz; capstone 5.1 reports a prolate state below the radial value (1444.74), so 1457.67 is not a three-dimensional minimum and no control asks a relaxed state to reach it |
| 3 | **The box of the kit compresses the texture.** The radial solution held in a ball of radius 6 has $E$ = 1548.34 (rms 2.113); in balls of radius 7.5, 9, 12 and $6 \sqrt 3$ (the cube's corner): 1509.49, 1489.64, 1472.04, 1479.20 | the same solve with $f(R) = 0$ | the cube of half-width 6 lies between the inscribed and the circumscribed ball; the hard rows print $E$ beside these and beside the author's lattice value at half-width 6 (1466.2, capstone 5.1, their stencil) |
| 4 | **Placed on the lattice of the plan, the ball solution converges to its continuum value.** The profile $f(r)$ of the ball of radius 6 (3200 cells) is interpolated linearly in $r$ at each node's distance from the box centre, $f = 0$ beyond 6, and $M = R(q) \Lambda R(q)^{\mathsf T}$ is built at the node; the action of M5.42 (mirror-averaged nearest bonds, $L_1 = c_2 = 1$, $\kappa = c_4 = 4$, $v = 0$) reads 1565.372, 1558.855, 1554.758, 1551.269 at $N$ = 48, 72, 96, 144 against 1548.342 (relative 1.10, 0.68, 0.41, 0.19 percent; the first two rechecked at plan time; another placement of the profile moves them by about $10^{-4}$ relative) | the kernel of `m5_42_eq42.py` on the analytic field | control R3; the engine's normalization is the author's: $E_2 = c_2 \int \lVert \partial M \rVert^2$ and $E_4 = c_4 \int \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2$, Frobenius norms, no factor one half |
| 5 | **The quartic term is not new code.** The action of M5.42 already carries $\kappa \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2$ on one-sided differences between neighbors (the stub's row "Stencil" calls it new code). New code: the gap potential $W$, the hard branch's chain rule, the readers, the path engine | reading of `m5_42_eq42.kernel` | § 2 |
| 6 | **A checkerboard of one matrix costs nothing in any quartic stencil.** With $M = M_0 + \epsilon (-1)^{i+j+k} A$ every difference at a node is the same matrix, so every commutator vanishes on nearest bonds as on centred differences (plan time: $U_4$ = 0 exactly in both; $U_2$ = 16.96 on nearest bonds, 0 centred). A checkerboard of two matrices on two axes, $M_0 + \epsilon [(-1)^i A + (-1)^j B]$, reads $U_4$ = 4.356 on nearest bonds and 0 centred | the M5.42 kernel and a centred stencil on a grid of 17 | the stencil control (C4) uses the two-matrix field for the quartic term and the one-matrix field for the quadratic term |
| 7 | **On the ansatz, a B = 1 branch with soft gaps exists only at large K, and the box raises the threshold.** One K for both gaps, $w = 10$, continued downward from a kept branch and checked from the hard seed: in infinite space kept at K = 220 and lost at 210; in a ball of radius 6 (inscribed in the cube) kept at 350 ($h_{\min}$ = 0.527, rms 1.898) and lost at 325; in a ball of radius $6 \sqrt 3$ = 10.39 (circumscribed) kept at 250 ($h_{\min}$ = 0.527, rms 2.142) and lost at 240. Two cell counts (300 and 600) agree to $2 \times 10^{-5}$ in infinite space | one-dimensional solve of the ansatz with radial eigenvalues (equation (4) with the spectrum free) | the threshold of the cube is expected between about 245 and 340; the rows take K = 150 (below both balls), 300 (inside the band), 500 and 1000 (above both). A design reference of an ansatz, not a control and not the scored object; the expectations of § 9 are not blind to it |
| 8 | **The core of a closing top gap is set by the quartic term**, not by $\sqrt{c_2 / K}$: the half-gap radius $r_{1/2}$ of a straight K line (its closing pair $\lambda_1 = \lambda_2$) is 0.333, 0.184, 0.122, 0.110, 0.0923, 0.0812, 0.0682 at K = 2, 20, 100, 150, 300, 500, 1000; without the quartic term 0.0247, 0.0143, 0.0078 at K = 100, 300, 1000. At large K it falls as $K^{-1/4}$ | one-dimensional line-core solve (equation (5)), three seeds per K agreeing to the printed digits | the design table of § 4 |
| 9 | **The readers of B work on the frames of M** (no lift variable): on the kit's seed the Hopf charge of axis 1 reads 0.98977, 0.99549, 0.99748, 0.99753 at $N$ = 48, 72, 96, 97 (error falling as $h^2$); the texture of charge 2 reads 1.944, 1.975, 1.986, 1.986; a pair +1, −1 reads 0.000; the reversed texture −0.990, −0.995, −0.997, −0.998; the degree of the lift is an exact integer, the same for two points of $S^3$ | the readers of § 3 on analytic textures | the integer tolerance (§ 3) |
| 10 | **An under-resolved smooth texture shows plaquettes with every gap open.** The kit's profile with a compact radius of 1.4 at $N$ = 48 (5.5 spacings) and of 0.8 at $N$ = 96 (6.3 spacings): 48 non-identity plaquettes, least link margin 0.045 and 0.024. At 1.0 ($N$ = 96) the read is 0.961 with least margin 0.182 (0.962 and 0.135 at $N$ = 97) | the same readers | an ambiguous link or a non-identity plaquette before axis 1 is undefined is the slip signal, whether a line slipped or the texture outran the grid (§ 3 (d)) |
| 11 | **A gap closed between nodes is seen by the plaquettes, not by the nodes.** On synthetic K rings the plaquettes that turn $e_1$ by π lie on the ring (mean radius 1.988, 0.992, 0.476 for rings of radius 2, 1, 0.5); a ring 0.06 off a node plane leaves a least node gap of 0.052 | the same readers on fields built from formulas | top-gap closure is read on plaquettes and on nodes, both (§ 3 (e)) |
| 12 | **The action of a minimum-energy path can far exceed the least action.** On the toy of control P1 with 24 images the string recovers the path through the lower saddle and its action (0.158912 against 0.158944 in closed form); the least action, along the other axis, is 0.101965: a lowering from a straight path toward that axis finds 0.102673, a lowering started as the rows start it, from the string with a seeded perturbation, stays near the string (0.158949) | the toy (§ 7, P1) | the path stage runs both methods and reports both, each as an upper bound; § 6 (c) states what a lowering from the string can miss |
| 13 | **The size of a closed set must be read across it, not by its volume.** The radius of the largest ball inscribed in the half-gap set (§ 3 (g)) reads synthetic closures built from the profile of fact 8: lines and rings of radius 0.3 to 2 with a true half-gap radius of 1.5 spacings read 1.29 to 1.42 spacings, of 1.0 read 0.78 to 0.94, of 2.0 read 1.78 to 1.91, the same for a ring of radius 0.3 and for a line across the box; point cores read lower (1.12 to 1.15 at 1.5, 1.66 to 1.68 at 2.0), at $N$ = 96, 97 and 144 | control C8 | the gate of § 4 is read on the transverse radius; an equivalent-volume radius grows with a line's length and was dropped |

**Limits (what the run can and cannot say).** (1) One action, the author's form with the plan's choices of § 2; one seed, the smooth texture (question Q3); one box of half-width 6 with held faces; no line knot. (2) The ansatz of fact 7 sets the K of the rows; the run may find the three-dimensional threshold elsewhere, and K below 150 or above 1000 is not run. (3) **No barrier of the model is reported by this plan:** at every K expected to hold the branch in the box, the design ratio of § 4 is at most 1.10 on the plan's grids, below the 1.5 of the gate; the print rows give lattice numbers from cores below the gate, never called a barrier. (4) Every action is the action of one path: on a reported row an upper bound on the least action over paths, on a print row an upper bound on the lattice functional's least action only (the two sentences above); never a lower bound, never a rate; the quadrature difference of § 6 (a), whose sign is not known, is printed beside each. (5) A classical unwinding without a lepton "is not a decay" (the author, 2026-12-01); no number here is a bound on a physical rate. (6) The floor of capstone 5.1 is not tested (the author, 2026-12-02); $h_{\min}$ and the actions are recorded for a later test. (7) Lattice units only; no number in GeV fm (the units map is the author's). (8) The minimum-energy path depends on the initial path; one initial path is run (§ 6).

**Definition of done.** The controls of § 7 met on the task's script before the rows they guard, or recorded as not met with their costs applied; every row of the stages the go covers run to an end word or recorded CUT; every row's word given or withheld by its rule; the record of § 6 (e) for every path row that ran; findings that embed the energy along each path, the gap minima along it and the closure set at the first closure image; a numbers check on a different model and an adversarial audit in a fresh context with a neutral brief; `check-docs --changed` clean.

**Gating.** The audit of this plan, folded; the plan posted to the author with the questions of § 10, then their answer or the user's ruling to run on the defaults; the user's go, naming the stages it covers. A dated amendment folds any answer that changes a rule, before the go.

### 2. The action, the variables and the branches

**The energy.** The field is a real symmetric 3 × 3 matrix $M$ on an $N^3$ grid of half-width 6, spacing $h = 12 / (N - 1)$, the outer shell held at the vacuum $\Lambda = \mathrm{diag}(1, 0.4, 0)$ (the kit's constant boundary). Eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$, gaps $g_{12} = \lambda_1 - \lambda_2$, $g_{23} = \lambda_2 - \lambda_3$, vacuum gaps $s_{12} = 0.6$, $s_{23} = 0.4$. On the mirror-averaged nearest-bond stencil of [M5.42](m5_42_task_details.md) (`m5_42_eq42.kernel`, with $L_1 = c_2 = 1$, $\kappa = c_4 = 4$, $v = 0$):

```math
E = h^3 \sum_n \Big[ c_2 \sum_i \lVert \partial_i M \rVert^2 + c_4 \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2 + W(M_n) \Big] \qquad (1)
```

```math
W(M) = K \Big[ \big( 1 - (g_{12} / s_{12})^2 \big)^2 + \big( 1 - (g_{23} / s_{23})^2 \big)^2 \Big] + w \Big( \frac{1}{3} \mathrm{tr} \ M - \frac{1.4}{3} \Big)^2 , \qquad w = 10 \qquad (2)
```

The gradient of $W$ is $\sum_k (\partial W / \partial \lambda_k) \ v_k v_k^{\mathsf T}$ with $v_k$ the unit eigenvectors (a 3 × 3 symmetric eigen-solve per node, new code). The $g_{12}$ term depends on $g_{12}^2$ and is smooth where $\lambda_1 = \lambda_2$; the $g_{23}$ term has a kink there (through $\lambda_2$), whose jump vanishes as $g_{23} \to s_{23}$. Where two eigenvalues agree to $10^{-10}$ the pair's two terms are replaced by their mean times the projector on the pair's plane (the mean of the one-sided gradients).

**The time part** is the one of [M5.47](m5_47_task_details.md) § 1, coded in [`m5_47_evolve.py`](../scripts/m5_47_evolve.py), with $L_1 \to c_2$ and $\kappa \to c_4$, on the same stencil weights $w_n$, $w_d$:

```math
T(\dot M) = h^3 \sum_n \Big[ c_2 \, w_n \lVert \dot M \rVert^2 + c_4 \sum_{i, s} w_d \lVert [\dot M, \partial_i^s M] \rVert^2 \Big]
```

It gives configuration space the field-dependent metric $\mathrm{d}\ell^2 = 2 T(\mathrm{d}M)$; along a path $M(s)$, $M_{\mathrm{eff}}(s) = 2 T(\partial_s M)$, so that $\frac{1}{2} M_{\mathrm{eff}} \dot s^2$ is the kinetic energy (§ 6). The potential carries no rate.

**The variables, and the differences from the kit and from the author's words (all the plan's choices).**

| Item | The Kit Or The Author | This Plan | Reason |
| --- | --- | --- | --- |
| Soft rows | a unit quaternion $q$ and the spectrum as $(\lambda_3, a, b)$ with gaps $s e^{a}$, $s e^{b}$ | the six components of $M$ (the engine of M5.42) | in log gaps a gap can never close; in components eigenvalues cross freely and no lift exists to break |
| Regulator | $c_q \lVert \partial q \rVert^2$ on the lift | none | there is no lift variable; a frame that jumps by a $D_2$ element between nodes costs nothing in $M$, and the readers of § 3 report it |
| Hard rows | `--hard 1`: spectrum frozen, $q$ the variable | spectrum frozen at $\Lambda$, a unit quaternion per node, $M = R(q) \Lambda R(q)^{\mathsf T}$, the gradient by the chain rule from equation (1) (new code) | the frozen branch, as the author's |
| Mean pin | $w = 10$ on the mean eigenvalue | kept, $w = 10$ | it fixes the one direction of the spectrum $W$ leaves free; it does not protect a gap (the author's sentence on a pin on the norm concerns the hard block, not this term) |
| One K | one K for both gaps, as the kit's energy reads | one K for both gaps | the kit's energy has one K; the author's form says W's heights "scale as s^p with p = 10 as tested", which read per gap would give the top gap a K $(0.6 / 0.4)^{10} \approx 57.7$ times the lower gap's. The plan takes the kit's reading and puts the other to the author (question Q6) |
| Stencil | E4 on same-sign bond pairs | the mirror average of M5.42: all four sign pairs, weight one quarter | the engine of record; both are nearest-bond, both read the two-matrix checkerboard (fact 6) |
| The sextic $c_6 (B^0)^2$ | optional; $B^0$ from the lift | not carried, $c_6 = 0$ | $B^0$ needs a lift that does not exist across a closure, and the author dropped the floor test (2026-12-02) |
| The holonomy | the author: "Track the Q₈ plaquette holonomy at every step" | on the static rows every 10 iterations and at every stop; on the paths at every image of every read (every 10 iterations of a method, every image of each final path and of each refinement) | a read costs about one evaluation of the energy, so a read at every iteration would double the static rows; what a read every 10 iterations can miss: a plaquette that appears and vanishes between two reads, and the order of two first signals within one interval, which then reads ORDER NOT READ (never a wrong order) |

**The gap $h$.** The protecting gap is "the gap between the two TOP eigenvalues of the hard block" (2026-12-02); on the 3 × 3 frame the plan reads $h = g_{12} = \lambda_1 - \lambda_2$, the gap whose closing leaves axis 1 undefined, printed in lattice units and over $s_{12}$ (question Q4).

**The floor and its derivation (the reference R2).** With $\partial_i R = R \ \Omega_i$ and body currents $\omega_i$, for $M = R \Lambda R^{\mathsf T}$:

```math
\lVert \partial_i M \rVert^2 = 2 \sum_a I_a \omega_{ia}^2 , \qquad \lVert [\partial_i M, \partial_j M] \rVert^2 = 2 \sum_c J_c \big( (\omega_i \times \omega_j)_c \big)^2 , \qquad I_a = (\lambda_b - \lambda_c)^2 , \quad J_c = \prod_{d \ne c} (\lambda_d - \lambda_c)^2
```

with $(a, b, c)$ a permutation. Pairing $I_c$ with $J_c$ and using $\lvert C_c \rvert \lvert C_a \times C_b \rvert \ge \lvert \det \Omega \rvert$ on the columns of $\Omega$, with $\sqrt{I_c J_c} = \lvert g_{12} g_{13} g_{23} \rvert$ for every $c$ and $\int \lvert \det \Omega \rvert \ge 16 \pi^2 \lvert B \rvert$:

```math
E_2 + E_4 \ge 12 \sqrt{c_2 c_4} \ \lvert g_{12} g_{13} g_{23} \rvert \ 16 \pi^2 \lvert B \rvert = 909.58 \lvert B \rvert \qquad (3)
```

It holds where the spectrum is frozen. With soft gaps the product of the gaps enters under the integral and the bound falls with them, so "a relaxed lattice energy below the floor means B was lost" is a read of the hard rows only.

**The radial references (R1 and the design references).** On $q = (\cos f, \sin f \ \hat x)$ with radial eigenvalues, the angular means give

```math
E = 4 \pi \int_0^R r^2 \mathrm{d}r \Big[ c_2 \Big( \tfrac{8}{3} S_I \big( f'^2 + \tfrac{2 \sin^2 f}{r^2} \big) + \sum_a \lambda_a'^2 \Big) + c_4 \Big( \tfrac{32}{3} S_J \big( \tfrac{2 \sin^2 f f'^2}{r^2} + \tfrac{\sin^4 f}{r^4} \big) + \tfrac{16}{3} S_H \tfrac{\sin^2 f}{r^2} \Big) + W \Big] \qquad (4)
```

with $S_I = \sum g^2$, $S_J = \sum_c J_c$, $S_H = \sum_{a \lt b} (\lambda_a' - \lambda_b')^2 (\lambda_a - \lambda_b)^2$ (checked against the angular quadrature to $10^{-14}$), $f(0) = \pi$, and at $r = R$ (infinite, or the ball's radius) $f = 0$ and the vacuum spectrum. The hard case is equation (4) at the vacuum spectrum; the soft ansatz of fact 7 has $f$, $\lambda_3$, $g_{23}$, $g_{12}$ free. The line core of fact 8, per unit length of a straight K line with $\lambda_2$, $\lambda_3$ held and $\lambda_1 = \lambda_2 + g$:

```math
\frac{E}{\ell} = 2 \pi \int_0^R r \, \mathrm{d}r \Big[ c_2 \Big( g'^2 + \frac{g^2}{2 r^2} \Big) + c_4 \frac{(g g')^2}{2 r^2} + K \big( 1 - (g / s_{12})^2 \big)^2 + \frac{w}{9} (g - s_{12})^2 \Big] , \qquad g(0) = 0 \qquad (5)
```

### 3. The readers

All readers are new code in one script (§ 11), built on frames from $M$: at each node the eigenvectors in descending eigenvalue are the columns $(e_1, e_2, e_3)$, the third flipped if the determinant is negative; they give a rotation and a unit quaternion defined up to $Q_8$. **The convention:** a half turn about $e_1$, $e_2$, $e_3$ is class I, J, K, and the quaternion components $x$, $y$, $z$ of a link or plaquette element are turns about $e_1$, $e_2$, $e_3$. The readers of [`m5_62_e_reads.py`](../scripts/m5_62_e_reads.py) (`quat`, `qmul`) are a start, but its `class_of` assumes columns in ascending eigenvalue, where $x$ is a turn about $e_3$; reused unchanged on these frames it would swap I and K, and control C3 (straight lines of each class) catches that swap. The earlier Hopf code of this model, [`m5_11_p2_hopfion.py`](../scripts/m5_11_p2_hopfion.py), is not reused: its controls are not on record for a director of a biaxial frame.

**(a) Open and closed nodes.** A node is top-closed if $h \lt h_{\mathrm{th}} = 0.1 \ s_{12} = 0.06$ (axis 1 undefined at the node, to the threshold), top-open if $h \ge s_{12} / 2$; lower-closed if $g_{23} \lt 0.1 \ s_{23}$, lower-open if $g_{23} \ge s_{23} / 2$. The robustness read repeats every closure read at $0.05 \ s_{12}$ and $0.05 \ s_{23}$.

**(b) Links and plaquettes.** On each link the relative quaternion $q_n^{\ast} q_m$ is assigned its nearest element of $Q_8$ (largest absolute component); its margin is the largest absolute component minus the second. A link is ambiguous if its margin is below 0.1. For a turn by θ about a frame axis the margin is $\cos(\theta / 2) - \sin(\theta / 2)$, so 0.1 is a turn of 81.9 degrees; basis: the resolved controls of facts 9 and 10 read margins of 0.135 or more, the under-resolved ones 0.045 or less. A plaquette's element is the ordered product of its four links; its class is 1, −1, I, J or K. The classes J and K turn $e_1$ by π; the class I turns $e_2$ and $e_3$.

**(c) B, two readers.** (i) The Hopf charge of axis 1. The director $e_1$ is made a vector by carrying its sign along the lattice (first row along $x$, then $y$, then $z$, as the kit's lift), which is consistent only if no plaquette is of class J or K and no link is ambiguous; otherwise B is NOT READ. The flux of each plaquette is the signed solid angle of its four directors (two triangles), the potential $A$ solves $\nabla \times A = \mathcal{B}$ in the divergence-free gauge by FFT on a box padded to twice its width:

```math
\mathcal{B}_k = \tfrac{1}{2} \epsilon_{kij} \, e_1 \cdot ( \partial_i e_1 \times \partial_j e_1 ) , \qquad H = \frac{1}{16 \pi^2} \int A \cdot \mathcal{B} \ \mathrm{d}^3 x
```

(ii) The degree of the frame's lift, where every plaquette is of class 1 and no link is ambiguous: the quaternions are lifted by nearest $Q_8$ alignment along the same order, each cube is split into six tetrahedra on one main diagonal, and the degree is the signed count of tetrahedra whose four corner quaternions hold a fixed generic point of $S^3$ in their positive cone (each sign times the tetrahedron's orientation), at two points that must agree. The sign of both readers is fixed so that the kit's seed reads +1. **Integer tolerance:** a read counts as the integer $n$ if $\lvert H - n \rvert \le 0.15$ (basis: the reads of facts 9 and 10 with no ambiguous link differ from their integer by 0.056 at most); otherwise B is NOT INTEGER. The degree is exact or NOT READ. A state reads B = 1 if the Hopf read is 1 and the degree, where read, is 1; it reads B = 0 likewise.

**(d) The slip signal: the author's check as written.** "On the lattice, also check that no Q₈ plaquette or ambiguous link appears before that." A slip signal at a read is any non-identity plaquette or any ambiguous link, except those that belong to a closing top gap, by one rule for both: a plaquette with a corner, or a link with an end, that is not top-open ($h \lt s_{12} / 2$). The closure's own core does not appear before itself. Basis: the core of fact 8 is nearly linear near its axis ($g / s_{12} \approx 0.53 \ r / r_{1/2}$), so a line passing near a link leaves both ends far above $h_{\mathrm{th}}$ while the frame turns fast between them; on ring-birth phases built from that profile (control C7b) an exemption only at top-closed ends reads a slip at the closure read on 34 of 40 phases at a true half-gap radius of $1.5 h$ and 21 of 40 at $2.0 h$, this rule on 0 of 40 at both. A frame that turns with the top gap open at every corner and end still reads as slip: at plan time 96 slip signals and no closure both on the under-resolved texture of fact 10 (compact radius 0.8, $N$ = 96) and on a K line with a true half-gap radius of $0.25 h$ or $0.40 h$ placed midway between nodes. Plaquettes around a resolved core of the lower gap (class I, the top gap open at every corner) count as slip signals under the author's words; the plan's narrower reading, which would not count them, is printed beside every read and put to the author as question Q5 (default: the author's words).

**(e) Top-gap closure (axis 1 undefined).** A top-closed node, or a plaquette of class J or K with at least one corner that is not top-open (a resolved $\lambda_1 = \lambda_2$ line between nodes; fact 11). A plaquette of class J or K with all four corners top-open is a slip signal, not a closure. The closure point is the top-closed node of least $h$, or, with none, the node of least $h$ among the corners of the resolved J and K plaquettes (a point of the set: the centroid of a loop lies off it). **Lower-gap closure** (a lower-closed node, or an I plaquette with a corner that is not lower-open) is read apart and printed; it is not a closure of axis 1.

**(f) The order of first signals.** In a history (the reads of § 5) or along a path (the images of § 6): $k_u$ is the first read with a top-gap closure, $k_q$ the first with a slip signal, $k_b$ the first at which B does not read 1 (NOT READ included). The words of §§ 5 and 6 are given by ordered tests, the first test that holds deciding; in both, $k_q = k_u$ (ORDER NOT READ) is tested before the order is used. A read is compared with another only at the cadence of the reads.

**(g) The transverse radius of a closure and the closure set.** At a read with top-gap closure: about the closure point, a local cube of half-width $6h$; $M$ interpolated trilinearly on a sub-grid of spacing $h/4$; $\Sigma$ the sub-points with $h \lt s_{12} / 2$ connected (26 neighbors) to the sub-point nearest the closure point; then

```math
\rho_t = \max_{p \in \Sigma} \ \min_{p' \notin \Sigma} \lvert p - p' \rvert - \frac{h}{8}
```

the radius of the largest ball inscribed in the half-gap set (an exact Euclidean distance transform): the half-width of a tube, the radius of a point core, independent of a line's length and monotone in the core's width (fact 13). Beside it: the extent of the top-closed set (nodes and the centres of the resolved J and K plaquettes), its count, its largest distance from its centroid, the loop radius (the mean distance of the resolved plaquette centres from their centroid), and its line length $L$ as the sum over resolved J and K plaquettes of $h / (\lvert t_x \rvert + \lvert t_y \rvert + \lvert t_z \rvert)$, $t$ the unit tangent fitted to the plaquette centres within $2h$ (new code; control C3).

**(h) The texture.** The energy and its parts; the energy centroid and the rms radius $r_E$ of the energy density; $h_{\min}$, the least $g_{23}$ and their positions.

### 4. The resolution rule

The author asks for "cores of at least 3 spacings, set by K". The core that K sets in this field is the core of a closing top gap, where axis 1 is undefined; its size in the continuum is the half-gap radius $r_{1/2}(K)$ of fact 8, and on a state it is read as $\rho_t$ of § 3 (g). The plan reads "3 spacings" as a diameter (question Q1, the author's reading of 2026-12-02 for the core gate of [M5.65](m5_65_task_details.md)): a true half-gap radius of $1.5 h$. **The gate on the read is $\rho_t \ge 1.25 h$**: by control C8, lines and rings with a true half-gap radius of $1.5 h$ read 1.29 to 1.42 spacings and pass, those of $1.0 h$ read 0.94 or less and fail. On a point core the read depends on the frame: with a constant frame, or one that turns over six core radii, a true $1.5 h$ reads 1.125 and $2.0 h$ 1.64 to 1.68; with a frame that turns within two core radii, 0.94 to 0.99 and 1.22 to 1.24, and $2.5 h$ 1.55. For a point closure the gate therefore asks a true half-gap radius of about $2.0 h$ with a slow frame and about $2.5 h$ with a frame turning across the core: it is conservative on points. The design ratio $r_{1/2} / h$ on the grids of half-width 6 ($h$ = 0.2553, 0.1690, 0.1263, 0.0839, 0.0628 at $N$ = 48, 72, 96, 144, 192; the kit's three grids first; the plan runs 48 to 144):

| K | $r_{1/2}$ | N = 48 | N = 72 | N = 96 | N = 144 | N = 192 | N For 1.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 (kit) | 0.333 | 1.30 | 1.97 | 2.63 | 3.97 | 5.30 | 56 |
| 20 (kit) | 0.184 | 0.72 | 1.09 | 1.45 | 2.19 | 2.92 | 99 |
| 150 | 0.110 | 0.43 | 0.65 | 0.87 | 1.31 | 1.75 | 165 |
| 300 | 0.0923 | 0.36 | 0.55 | 0.73 | 1.10 | 1.47 | 197 |
| 500 | 0.0812 | 0.32 | 0.48 | 0.64 | 0.97 | 1.29 | 223 |
| 1000 | 0.0682 | 0.27 | 0.40 | 0.54 | 0.81 | 1.09 | 265 |

The last column is the least $N$ on half-width 6 at which the design ratio reaches 1.5; the radius reading (3 spacings as a radius) needs about twice as many nodes per axis (about 391 at K = 300). **No pair of a K expected to hold the branch in the box (300 and above, fact 7) with a grid of this plan reaches 1.5; the best is 1.10 (K = 300, $N$ = 144).** The author's K = 2 meets it from $N$ = 56 and K = 20 from 99, but neither holds a branch on the ansatz. The texture itself is resolved on every grid of the plan (its rms radius is near 2; the readers stay clean down to compact radii of about seven spacings, fact 10). The table is the design; the gate is the measured $\rho_t$.

### 5. Stage S: the static rows

**The seed.** The kit's profile $f = \pi (1 - s)^3 (1 + 3 s)$, $s = \min(r / 4, 1)$, on $q = (\cos f, \sin f \ \hat x)$, $M = R(q) \Lambda R(q)^{\mathsf T}$, centred on the box centre (between nodes on the even grids), plus a fixed perturbation of amplitude $10^{-3}$ per interior component (a standard normal field from the generator seeded 6401; on the hard rows added to $q$, then normalized). No other random input.

**The relaxation and the end rule.** L-BFGS-B over the free components on equation (1), under the continuation of [M5.63](m5_63_task_details.md) S40.3 unchanged in its mechanics (segment 1: memory 20, `ftol` $10^{-15}$, `gtol` 0; at a stop above the gate, a restart from the last iterate with fresh memory, `ftol` 0, `gtol` $10^{-6} h^3$, at most three; a restart with no iteration ends it). The gate is $G = \max \lvert \partial E / \partial m \rvert / h^3$. M5.63 showed most rows stopping just above such a gate at the floor of the energy's precision, so a stopped end gets a second test:

| End Word | Rule |
| --- | --- |
| CONVERGED | $G \le 10^{-5}$ at a stop |
| SETTLED | the continuation ended with $10^{-5} \lt G \le 10^{-3}$, and the repeat test passes: from the end plus a fixed perturbation of amplitude $10^{-4}$ per interior component (generator seeded 6402), a second continuation under the same rule (capped at 2000 iterations) ends with $\lvert E_2 - E_1 \rvert \le 10^{-9} \lvert E_1 \rvert$, the same B read, $h_{\min}$ within $10^{-4}$, the energy centroid within $0.05 h$, and no plaquette, slip signal or closure that the first end did not have |
| LOOSE | the continuation ended with $10^{-5} \lt G \le 10^{-3}$ and the repeat test failed |
| ABNORMAL | the continuation ended with $G \gt 10^{-3}$ |
| CAPPED | the iteration cap reached: 10000 at $N \le 96$, 15000 at 144 (wins over CONVERGED, as in M5.63) |
| CUT | the wall cap of § 12 |

The four numbers of the repeat test are the plan's choices: $10^{-9}$ is about fifty times the largest relative change the restarts of M5.63 made at their stops ($2.2 \times 10^{-11}$) and far below the energy a perturbation of $10^{-4}$ adds; $10^{-4}$ is the printed digit of $h_{\min}$; $0.05 h$ is a tenth of the centroid bar of M5.63's RESTART MOVED in spacings; 2000 iterations is a fifth of the smallest cap. The test uses the end of the row, not a new state: a state that still creeps down lowers its energy under a fresh memory by more than the bound, and a state on a flat direction returns to its reads (control C6 shows the first).

**The reads.** Every 10 iterations and at every stop: § 3 (b) to (h) on the current iterate (§ 2, the row on the holonomy). The history is the sequence of these reads.

**The word of a row (the hard rows and the soft rows alike), by the first test that holds, in this order.**

| Test | Condition | Word |
| --- | --- | --- |
| 1 | the row was cut before its end | CUT |
| 2 | at the end, B is NOT READ or NOT INTEGER | B NOT READ AT END; printed: the end word, the closure and slip reads at the end, $\rho_t$ and the extent of the top-closed set, whether that set lies within $r_E$ of the energy centroid (a loop inside the texture's core, the case the release post calls "a hedgehog's own ring core"), and the last integer B read |
| 3a | at the end B reads an integer other than 1, and $k_q = k_u$ | LOST, ORDER NOT READ |
| 3b | the same, and no slip signal and no top-gap closure at or before $k_b$ | LOST, NO SIGNAL |
| 3c | the same, and $k_q \lt k_u$, or a slip signal and no closure | LOST, SLIP; printed: $r_E$ at $k_q$ over $r_E$ at the start (below 0.5 printed as SHRANK, THEN SLIPPED) |
| 3d | the same, otherwise (a closure first) | LOST, CLOSURE if $\rho_t \ge 1.25 h$ at $k_u$; LOST, UNRESOLVED CLOSURE if not (the gate of § 4, as on a path) |
| 4 | B = 1 at the end, end CONVERGED or SETTLED, no slip signal and no top-gap closure at the end | HELD |
| 5 | any other case | no label; printed: the end word, the last B read, $k_q$, $k_u$, $k_b$ |

On the hard rows, $E_2 + E_4$ below 909.58 at a read with B = 1 is a fault of the reader or the row (printed as FLOOR BROKEN), since equation (3) holds there.

**The rows of stage S** (18 rows; half-width 6, faces held, the seed above):

| Row | Branch | K | N | Purpose |
| --- | --- | --- | --- | --- |
| H48, H72, H96 | spectrum frozen | none | 48, 72, 96 | the instrument on a state that cannot close a gap; $E$ beside fact 3 and the author's 1466.2; the author's report of zero plaquettes on their hard runs |
| S150-48, -72, -96 | soft | 150 | 48, 72, 96 | below both balls of fact 7: the loss words on real rows |
| S300-48, -72, -96, -144 | soft | 300 | 48 to 144 | inside the band of fact 7: the threshold of the cube |
| S500-48, -72, -96, -144 | soft | 500 | 48 to 144 | above both balls |
| S1000-48, -72, -96, -144 | soft | 1000 | 48 to 144 | the deepest |

**Rows at $N$ = 192 are not run.** At every K of the rows that may hold the branch, the design ratio at 192 is below 1.5 (1.47 at K = 300, the K closest to the threshold), so they would give no reported path, and the threshold and the loss mode are read at 96 and 144; each such row would cost about three times a row at 144 in node-evaluations.

**The branch word at K** (from the two finest grids that ran for that K: 72 and 96 for K = 150, 96 and 144 otherwise): METASTABLE AT K if both read HELD; NOT METASTABLE AT K if both read a LOST word; no label otherwise (a row reading B NOT READ AT END counts toward neither). The threshold of the cube is reported as the interval between the largest K read NOT METASTABLE and the smallest read METASTABLE, when both exist and every K read NOT METASTABLE lies below every K read METASTABLE; otherwise the threshold reads NOT MONOTONE, the branch word of each K is printed and no interval is reported. **If no K reads METASTABLE, the task reports that no metastable B = 1 state was found at the K and grids of the plan and that no barrier is measured;** stage P runs no row, and this is a result, not a failure.

### 6. Stage P: the paths

**Which rows.** Two kinds, both by rule. **Reported rows:** each HELD row S-K-N of a METASTABLE K whose design ratio (§ 4) is at least 1.5. On the grids of this plan this set is empty at every K expected to hold the branch (§ 4); if the run finds K = 150 METASTABLE, its rows at 72 and 96 still have ratios below 1.5, so **stage P of this plan has no reported row**, and the rule stays frozen for an amendment with finer grids. **Print rows:** at most two, the HELD rows at $N$ = 96 and $N$ = 144 of the lowest METASTABLE K (one if that K has no row at 144). Every number of a print row is marked a print from a core below the gate and is never called a barrier of the model; its words are those of (f), each followed by PRINT, and every action it prints carries the print sentence of § 1.

**(a) The ends and the action.** Image 0 is the end of S-K-N, with energy $E_0$; the last image is the vacuum $\Lambda$ ($E = 0$). The action of a path $\gamma$ and its Euclidean time:

```math
S[\gamma] = \int_0^{s_x} \mathrm{d}s \sqrt{2 M_{\mathrm{eff}}(s) \big( E(s) - E_0 \big)} = \int_0^{\ell_x} \mathrm{d}\ell \sqrt{2 \big( E - E_0 \big)} , \qquad \mathrm{d}\tau = \frac{\mathrm{d}\ell}{\sqrt{2 (E - E_0)}}
```

with $\mathrm{d}\ell^2 = 2 T(\mathrm{d}M)$ (§ 2) and $s_x$ the exit: the first point after the highest image where $E$ returns to $E_0$, by linear interpolation of $E$ between sub-points. The path between images is piecewise linear in the six components; $S$ is evaluated on each segment subdivided in 4 and in 8 ($E$ and the metric at the sub-points); the reported $S$ is the one at 8, and if the two differ by more than $10^{-3}$ relative it is printed as QUADRATURE NOT SETTLED. **The number is the action of that piecewise-linear path: on a reported row, the action of one path is an upper bound on the least action over paths (the decay action), up to the quadrature difference printed beside it; on a print row, the action of one path of the lattice functional, an upper bound on that functional's least action over paths; with cores below the gate it is not a bound of either sign on the model's least action.** The quadrature difference (between subdivisions 4 and 8) has no known sign and is printed beside every action. Where $E$ is undefined for the integrand:

| Case | Rule And Print |
| --- | --- |
| $E \lt E_0$ at a sub-point before the highest image, by at most $10^{-8} \lvert E_0 \rvert$ (ten times the repeat test's bound, the plan's choice) | the integrand is taken as 0 there; the deepest dip is printed |
| the same dip by more | START NOT AT MINIMUM ((f)): image 0 was not the lowest point before the barrier; no action from that row; printed: the action computed from the lowest point before the highest image, marked as such |
| top-gap closure only at images past the exit $s_x$ | CLOSURE AFTER EXIT ((f)): the barrier is passed before the gap closes; $\tau$, the duration and the area are not defined there; printed: the closure's $\ell$ beyond the exit and the reads of (d) |
| a closure interval that straddles the exit | the duration and the area over its part before the exit, printed as PARTIAL, with the $\ell$ of the part after it |

**(b) The minimum-energy path (method 1).** 24 images; the initial path is the linear interpolation in the six components from image 0 to the vacuum (one initial path; limit (8) of § 1). Each iteration: the force on every movable image is minus the gradient with its component along the path removed (tangent by the upwinded difference of the neighboring images); every movable image takes one step of FIRE (its standard constants; the largest step $1 / \sqrt{\lambda_{\max}}$, $\lambda_{\max}$ the largest eigenvalue of the second derivative at image 0 by 30 products of central gradient differences); then the images are reset to equal arc length in the metric $2T$. After 500 iterations the highest image climbs (its force along the path reversed). Ends: CONVERGED (the root mean square of the perpendicular force per free component over $h^3$ at most $10^{-4}$ on every movable image, the climbing image's largest component at most $10^{-4} h^3$, and the barrier $\Delta E = E_{\max} - E_0$ changing by at most $10^{-6}$ of itself over the last 200 iterations), CAPPED (4000 iterations), STALLED (the FIRE step below a thousandth of its largest for 200 iterations), ABNORMAL (a non-finite value), CUT.

**(c) The direct lowering of the action (method 2).** From the refined path of method 1 ((d) below) plus a fixed perturbation of amplitude $10^{-3}$ per interior component of each interior image (generator seeded 6403), so that no symmetry of the minimum-energy path holds the lowering on it, the discretized action of (a) (subdivision 4) is lowered over the interior images by FIRE on its gradient (new code: the gradient of $E$ and of the metric at the sub-points, chain rule; control P3), with the images reset to equal arc length every 50 iterations. Ends: CONVERGED ($S$ changing by at most $10^{-5}$ of itself over 200 iterations), CAPPED (4000), STALLED, ABNORMAL, CUT. If its action ends above method 1's by more than $10^{-3}$ of it (the quadrature tolerance), method 2 reads NOT LOWER and its action is printed only. The least action over paths is at most the action of the lowered path, which is at most (to that tolerance) the action of the minimum-energy path it started from (fact 12); both are reported, each with its sentence. **What a lowering from the minimum-energy path can miss:** it lowers the action among paths near that path; a route through another region of configuration space, as the toy's route along its other axis (0.1020 against 0.1589), is not reached.

**(d) Refinement, fixed now, on the path of method 1 only, before method 2 starts.** After method 1 ends CONVERGED: (i) where B reads 1 on image $k$ and 0 on image $k + 1$ with no slip signal and no top-gap closure read on any image, and (ii) where the top-gap closure interval holds fewer than 5 images, each segment concerned (for (i) the bracketing pair; for (ii) every segment from the last image before the interval to the first image after it) is replaced by a sub-string of 6 interior images between its two fixed ends. A sub-string is relaxed by the perpendicular force and the equal-arc reset of method 1, with no climbing image; it ends CONVERGED when its perpendicular force meets method 1's bound (the climbing and barrier tests do not apply), or at its cap of 2000 iterations. A sub-string that ends other than CONVERGED is discarded: its images take no part in any record or in the action, and its round counts. At most two rounds, the second on the segments the first still leaves under (i) or (ii). After two rounds a path still under (i) reads B CHANGE UNRESOLVED ((f)); under (ii) its duration and area print UNDER-SAMPLED with the count of images. The kept images are part of method 1's path for every record and for its action, and method 2 starts from that refined path; method 2's own path is not refined, and its reads are made on its images.

**(e) What each path records** (on every image, the refined ones included, and on the final path of each method):

| Record | Definition |
| --- | --- |
| $E(s)$, $\Delta E$ | the energy and its parts per image against arc length $\ell$; $\Delta E$ at the climbing image |
| The gap minima | $h_{\min}(s)$ and the least $g_{23}(s)$, with positions; $h_{\min}$ of image 0 |
| B | the reads of § 3 (c) per image |
| Axis 1 first undefined | the image $k_u$, its $\ell$ and $\tau$ (time measured from the climbing image), the closure point, its distance from the energy centroid of image 0, and whether the top-closed set at $k_u$ is a point (one node or one plaquette cluster within $2h$) or a line |
| Slip before it | $k_q$ and the slip reads, with the plan's narrower read beside (§ 3 (d)); the word of (f) |
| The closure core at closure | $\rho_t$ at $k_u$, in lattice units and in spacings; the loop radius and the closed set's extent |
| The sheet | the closure interval, the images with closure; its duration $D = \int \mathrm{d}\tau$ and area $A = \int L(\tau) \ \mathrm{d}\tau$ over it (trapezoid on the images, before the exit) |
| The action | $S$ of each method with the sentence of (a); $M_{\mathrm{eff}}(s)$ per segment |

The duration and the area are the plan's definitions: the Euclidean time follows from the metric and $E - E_0$ along the path; the area integrates the line length of the closed set over that time (a coordinate area, not the area of the induced metric of the sheet).

**(f) The words of a path.** A word is read on the final path of each method separately (method 1's word and method 2's word), by the first test that holds, in this order; every word has the same status, and on a print row each is followed by PRINT.

| Test | Condition | Word |
| --- | --- | --- |
| 1 | the method was cut or not run | CUT |
| 2 | the method's end word is not CONVERGED | NOT CONVERGED; printed: its end word, $\Delta E$, $S$, $k_q$, $k_u$, the B reads |
| 3 | method 2 only: its action above method 1's by more than $10^{-3}$ of it | NOT LOWER (its action printed only) |
| 4 | a dip below $E_0$ before the highest image beyond the tolerance of (a) | START NOT AT MINIMUM |
| 5 | after refinement, B changes between two adjacent images with no signal read | B CHANGE UNRESOLVED |
| 6 | $k_q = k_u$ | ORDER NOT READ |
| 7 | $k_q \lt k_u$, or a slip signal and no closure | LATTICE SLIP: no barrier number; $\Delta E$ and $S$ printed as lattice prints |
| 8 | the first top-gap closure lies past the exit | CLOSURE AFTER EXIT |
| 9 | $\rho_t \lt 1.25 h$ at $k_u$ | UNRESOLVED CLOSURE: numbers printed, not reported |
| 10 | B = 1 on the last image before $k_u$ with a read, B = 0 on the first image after the closure interval with a read, and the same $k_u$ within one image and the same order at the robustness thresholds of § 3 (a) | GAP CLOSURE; on a reported row only this word reports $\Delta E$ and $S$ as the barrier and the action of the row |
| 11 | any other case | no label; printed: $\Delta E$, $S$, $k_q$, $k_u$, the B reads and $\rho_t$ |


**The number of the task.** For each K, a barrier and actions are stated only from a reported row reading GAP CLOSURE, from the finest such grid, with the coarser rows' prints beside. Under this plan's grids no K has one (above).

### 7. The controls

One rule: a control not met after three tries (between tries only a defect of the script may change, never a threshold, each change logged) means no read from the instrument it guards. The values marked "plan time" come from separate plan-time code; the run repeats them on the task's script before the rows they guard. Grids: every reader control runs on an even grid of the plan and on an odd twin (97), so that an object centred on a node and one centred between nodes are both read.

**The toy of P1.** With $r = \sqrt{x^2 + y^2}$, $\epsilon = 0.2$, $a_4 = 0.8$, $\mu = 0.1$:

```math
V(x, y) = r^2 - 2 r^3 + a_4 r^4 + \epsilon y^2 , \qquad \mathrm{d}\ell^2 = \mathrm{d}x^2 + \mu \ \mathrm{d}y^2 , \qquad E_0 = V(0, 0) = 0
```

Its stationary points away from the origin and the two minima: a saddle on the $x$ axis ($r$ = 0.4336, $V$ = 0.053245, second derivatives −1.398 and 0.400) and a local maximum of $V$ on the $y$ axis ($y$ = 0.5785, $V$ = 0.103990, second derivatives −1.329 and −0.400); there is no saddle on the $y$ axis, and the least-action route along it crosses a slope, not a pass. The toy is symmetric under $y \to -y$, so a lowering started exactly on the $x$-axis path has no force off it; P1 starts it as the rows do, with a seeded perturbation. The actions along the two axes, to the exits $r_x = (1 - \sqrt{1 - a_4}) / a_4$ = 0.69098 and $r_y$ = 1:

```math
S_x = \int_0^{r_x} \sqrt{2 \big( r^2 - 2 r^3 + a_4 r^4 \big)} \ \mathrm{d}r = 0.158944 , \qquad S_y = \sqrt{\mu} \int_0^{r_y} \sqrt{2 \big( (1 + \epsilon) y^2 - 2 y^3 + a_4 y^4 \big)} \ \mathrm{d}y = 0.101965
```

(one-dimensional integrals, evaluated by adaptive quadrature to $10^{-12}$). The string runs from $(0, 0)$ to the second minimum on the $x$ axis, $r = (3 + \sqrt{9 - 8 a_4}) / 4 a_4$ = 1.4414; the lowering runs from $(0, 0)$ to $(0, 1.25)$, where $V \lt 0$.

| Control | Input | Known Answer And Threshold | An Input That Fails It | It Guards |
| --- | --- | --- | --- | --- |
| R1, the hard radial reference | equation (4) at the vacuum spectrum, 3200 cells | 1457.67 within 0.02 and rms 2.609 within 0.001 (plan time: 1457.674, 2.6089) | the quartic weight $\frac{32}{3} S_J$ halved | the normalization of every energy compared with the author's |
| R2, the floor | equation (3) on 200 random frames and the identities behind it | identities to $10^{-12}$ relative; 909.58 (plan time: $3 \times 10^{-15}$; 909.5827) | the commutator weight $J_c$ replaced by $I_c$ | FLOOR BROKEN on the hard rows |
| R3, the lattice | the ball solution placed on $N$ = 48, 72, 96, 144 as in fact 4 | relative error below 1.5, 1.0, 0.6, 0.3 percent, falling with $h$ (plan time: 1.10, 0.68, 0.41, 0.19 percent) | $E_2$ with a factor one half | equation (1) as coded |
| C1, B on analytic textures | on $N$ = 48, 72, 96, 97: the kit's seed; the texture of charge 2 ($f = 2 \pi (1 - s)^3 (1 + 3 s)$, $s = \min(r/4, 1)$); the reversed seed ($q \to q^{\ast}$); a pair, the seed of compact radius 2.4 at $x = -2.5$ times the reversed one at $x = +2.5$ | Hopf 1, 2, −1, 0 within 0.15 and degrees 1, 2, −1, 0 at both points, the charge 2 at 72, 96 and 97 (at 48 its least margin is 0.124, printed) (plan time: fact 9) | the sign of $e_1$ not carried (each node's sign as the eigen-solver returns it): NOT READ or a non-integer | every B read |
| C2, the slip signal | the seed with compact radius 1.4 at $N$ = 48 and 0.8 at $N$ = 96 and 97; compact radius 1.0 at $N$ = 96 and 97 | slip signal and B NOT READ on the first two; a read of 1 with no ambiguous link on the third (plan time: 48 plaquettes with every gap open on each, least margins 0.045, 0.024 and 0.012; 0.961 with least margin 0.182 at 96, 0.962 and 0.135 at 97) | the margin bound removed and plaquettes not read: a B read is returned on the under-resolved field | the slip signal, LOST, SLIP |
| C3, closure and classes | at $N$ = 96 and 97: K rings ($\lambda_1 = 0.4 + g$, $d$ the distance to the ring, the frame turned by half the angle about the ring's core) with two core profiles, the plan's own (the profile of fact 8 at K = 300, rescaled to true half-gap radii of $1.5 h$ and $2.0 h$) and a Gaussian ($g = 0.6 (1 - e^{-(d / r_s)^2})$, $r_s$ = 0.3 or 0.15), of radius 2, 1, 0.5, 0.25, in coordinate planes and tilted by 30 degrees, on and 0.06 off a node plane; straight lines of class I, J and K along an axis and along a diagonal | resolved J or K plaquettes on the rings and the K lines, I plaquettes around the I line; the class of each line; ring radius within 0.05; $L$ by the fitted-tangent estimator of § 3 (g) within 10 percent on the rings of radius 1 and 2 and on the lines, printed on the smaller rings (plan time, $N$ = 97, Gaussian core 0.3: radius 1.988, 0.992, 0.476, 0.213; $L$ 12.549 for $4 \pi$ (ring of radius 2), 6.286 for $2 \pi$ (radius 1, tilted), 2.937 for π (6.5 percent low), 1.252 for $\pi / 2$ (20 percent low), 12.125 for the line along $z$ across the box, 20.720 for the body diagonal of length 20.785) | closure read on nodes only: the ring off a node plane with a thin core is missed; `class_of` of M5.62 on these frames: I and K swapped | top-gap closure, $L$, the sheet, the classes |
| C4, the stencil | the one-matrix and the two-matrix checkerboards of fact 6 on the M5.42 kernel, and the kernel's $U_4$ against an independent loop over bond pairs | $U_2 \gt 0$, $U_4 = 0$ on the first; $U_4 \gt 0$ equal to the loop to $10^{-12}$ relative on the second | a centred stencil: $U_2 = U_4 = 0$ on both | the energy at lattice scales |
| C5, the gradient | equation (1) with $W$ and the hard chain rule, against central differences at 200 random entries, on the seed and on a field with nodes where $\lambda_1 = \lambda_2$ exactly | relative error $10^{-6}$ (at the degenerate nodes, against the mean of the one-sided differences) | the pair rule removed: an eigenvector of a degenerate pair chosen at random | every relaxation |
| C6, the end rule | the end of H48 and its state stopped after 200 iterations | the end passes the repeat test; the stopped state fails it ($E$ falls by more than $10^{-9}$ of itself) | none for the stopped state: a test that passes it is not met | SETTLED |
| C7, reachability of the static words | synthetic histories of reads, from analytic fields through the readers' code at $N$ = 96, each with the core profile of fact 8 and, beside, a Gaussian: the seed kept (HELD); the seed shrunk from compact radius 4 to 0.8 (LOST, SLIP); the seed with its centre melted (both gaps times a profile of true half-gap radius $2.5 h$) and unwound through $f(0)$ from π to 0 (LOST, CLOSURE), and the same at $1.0 h$ (LOST, UNRESOLVED CLOSURE); one history whose melt and first plaquette fall on one read (LOST, ORDER NOT READ); one whose integer B read changes between two reads with neither signal (LOST, NO SIGNAL); the seed with a K loop of radius 0.5 kept in its core to the end (B NOT READ AT END) | each word from its history | the order rule replaced by "the last signal": SLIP and CLOSURE swap; NOT READ counted as a loss: the kept loop reads LOST | the words of § 5 |
| C7b, ring birth | 40 phases at $N$ = 96: K rings of radius growing from 0.05 to 1.0 with the profile of fact 8 at true half-gap radii of $1.5 h$ and $2.0 h$, centres offset at random within half a spacing, tilts at random (generator seeded 13) | closure on every phase, and no slip signal at the closure read on at least 38 of 40 at each radius (plan time: closure on 40 of 40; slip on 0 of 40 at both); a K line of true half-gap radius $0.25 h$ and $0.40 h$ midway between nodes and the texture of compact radius 0.8 read slip and no closure (plan time: 96 slip signals each) | the exemption only at top-closed ends: slip at the closure read on 34 and 21 of 40 | the exemption of § 3 (d), ORDER NOT READ |
| C8, the transverse radius | at $N$ = 96, 97 and 144 (192 at the go if any row needs it): a point core, rings of radius 0.3, 0.6 (tilted), 1.0 (0.31 off a node plane), 2.0 (tilted), a line along $z$ and a line along the body diagonal, each with the profile of fact 8 at K = 300 (1000 at 144) rescaled to a true half-gap radius of 0.75, 1.0, 1.25, 1.5, 2.0, 2.5 spacings | lines and rings read within $-0.25 h$ and $+0.05 h$ of the truth; the read rises with the true width at fixed geometry; the reads of one width differ by at most $0.2 h$ across ring radii and lines; true $1.5 h$ passes the gate, true $1.0 h$ fails; points read with a constant frame and with a hedgehog frame turning over two and over six core radii, the read printed per frame (plan time: true 1.5: 1.29 to 1.42; 1.0: 0.78 to 0.94; 2.0: 1.78 to 1.91; points, constant frame 1.125 at 1.5, 1.66 to 1.68 at 2.0, 2.18 at 2.5; frame turning within two core radii 0.94 to 0.99, 1.22 to 1.24, 1.55) | the radius of the sphere of equal volume: rings of radius 0.15 to 1.0 with a true half-gap radius of 0.77 spacings pass | the gate of § 4, UNRESOLVED CLOSURE |
| P1, the toy | the potential above, 24 images (the rows' number), also 32: (a) method 1 from $(0, 0)$ to the second minimum; (b) method 2 run as the rows run it, from the converged path of (a) plus a perturbation of 0.02 in $y$ on the interior images (generator seeded 6403); (c) method 2 from a straight path to $(0, 1.25)$ | (a) $S_x$ within $10^{-3}$ relative; (b) $S_x$ within $10^{-3}$ (the least action near the string), and not NOT LOWER; (c) $S_y$ within $10^{-2}$ (plan time, 24 images: (a) $2.0 \times 10^{-4}$; (b) 0.158949, and 0.159002 and 0.158964 at a perturbation of 0.05 with two seeds, 0.158404 at 0.2; (c) $7.0 \times 10^{-3}$; 32 images: (a) $8.8 \times 10^{-5}$, (c) $8 \times 10^{-4}$) | the Euclidean metric in place of the mass metric (0.1595 instead of 0.1020 in (c)); the factor 2 removed (0.0726) | methods 1 and 2 |
| P2, the metric | $T$ on the twist of M5.47 K1 at $c_2 = 1$, $c_4 = 4$ on $N$ = 48 | $T = \frac{1}{2} I \Omega^2$ with $I$ from `m5_42_eq42.kernel`, to $10^{-12}$ relative | the commutator part of $T$ dropped | $M_{\mathrm{eff}}$ and every action |
| P3, the action's gradient | the discretized action on a linear path from the seed to the vacuum at $N$ = 48, 6 images | central differences at 200 random entries, relative $10^{-6}$ | the metric's dependence on $M$ dropped from the gradient | method 2 |
| P4, the quadrature | the action of the linear path of P3 at subdivisions 4, 8, 16 | 4 against 8 within $10^{-3}$ | none (a print of the rule of § 6 (a)) | QUADRATURE NOT SETTLED |
| P5, reachability of the path words | synthetic image sequences at $N$ = 96 through the readers, each with the core profile of fact 8 and, beside, a Gaussian: the seed melted at its centre with a half-gap radius of $2.5 h$, then unwound (GAP CLOSURE); the same with $1.0 h$ (UNRESOLVED CLOSURE); the seed shrunk past the grid, then unwound (LATTICE SLIP); a sequence whose energy returns below $E_0$ before the closure (CLOSURE AFTER EXIT); one with a dip below $E_0$ before the highest image (START NOT AT MINIMUM); one whose B changes between two images with neither signal (B CHANGE UNRESOLVED after two rounds that add only interpolated images); NOT CONVERGED and NOT LOWER are set from the methods' end values (P1) | each word | the order of § 3 (f) reversed; the gate on the equivalent-volume radius (the $1.0 h$ melt then passes) | the words of § 6 (f) |

R1, R2, P1 and P4 run first; C1 to C5, C7, C7b, C8, P2, P3 and P5 before any row; C6 after H48 and before any SETTLED word is given.

### 8. The author's predictions and the score

The author registered no prediction of this computation in lattice units. The release post names a target, a product of the barrier and a size of at least 10 to 20 GeV fm, which needs a map of units the plan does not have; capstone 5.0's ledger states that "the gap-closing saddle computed to 0.5 % is a prediction for Hyper-K", graded conditional and open there, with no number for this action; capstone 5.1 registers a continuum value for the author's own hard-gap lattice run (1444 to 1460 at half-width 9), which is not a row of this task. **Nothing is scored.** The run reports, per K and grid: the static word; $E$, its parts and $h_{\min}$ of the relaxed state; the cores' $\rho_t$ where a closure was read; the threshold interval of the cube; for every print row, the record of § 6 (e), the word of each method, $\Delta E$, and $S$ of both methods, each marked a print and stated with the print sentence of § 1.

### 9. Registered expectations of the drafter

Not blind: the ansatz of fact 7 and the line cores of fact 8 were computed before these were written. No script uses them; they are scored in the findings.

| # | Expectation | Confidence | Contradicted By |
| --- | --- | --- | --- |
| XE1 | H48, H72 and H96 read HELD with no non-identity plaquette | 85 percent | any other word |
| XE2 | $E$ of H96 between 1440 and 1500 | 70 percent | outside |
| XE3 | NOT METASTABLE AT K = 150 | 80 percent | METASTABLE or no label |
| XE4 | METASTABLE AT K = 500 and at K = 1000 | 65 percent | either NOT METASTABLE or no label |
| XE5 | the rows below the threshold lose B by LOST, UNRESOLVED CLOSURE rather than LOST, SLIP at $N$ = 96 | 50 percent | LOST, SLIP or another word on any of them |
| XE6 | method 1 of a print row reads GAP CLOSURE, PRINT or UNRESOLVED CLOSURE, PRINT (closure before slip) | 45 percent | any other word |
| XE7 | where both methods converge on a print row, the lowered action is below the string's by more than 5 percent | 50 percent | less or equal |
| XE8 | on the first closure image of every path row with closure, the closed set is a point or a loop within $3 r_{1/2}(K)$ of the closure point | 60 percent | a longer line |

### 10. Open to the author

The scope is frozen by the author's form; six choices are left open, each with the default the run takes. The first decides what the task can deliver.

| # | Question | Default |
| --- | --- | --- |
| Q1 | The resolution conflict. In the box of the kit the B = 1 branch is expected to hold from K of about 300 (fact 7: between 250 and 350 on the ansatz in the inscribed and the circumscribed balls), where the half-gap radius of a closing top gap is about 0.09 (fact 8). "Cores of at least 3 spacings" as a diameter then needs about $N$ = 200 nodes per axis on half-width 6 (197 at K = 300, 223 at 500, 265 at 1000); as a radius about 390. The grids of this plan stop at 144 (design ratio 1.10 at best). Open choices: a finer grid at one K (a row of about $N$ = 200 and its paths); a weaker gate; a protection term or other parameters that widen the core (a larger $c_4 / c_2$, for one); or the print rows as the first record. Is the diameter reading right, and which choice? | stage S on the defaults, the print rows of § 6, no reported barrier; the diameter reading |
| Q2 | The K. The rows take one K for both gaps at 150, 300, 500 and 1000, to bracket the threshold of the cube read on the ansatz (your K = 2 and 20 lose the branch there, as on your lattice). The right set? | as stated |
| Q3 | The line knot (a J line through an I loop). The relaxed J line of M5.62 part E was a structure of its own, so a seeded knot cannot be controlled before a run | the smooth texture only; the line knot is left to a later task, and the run says nothing about its branch or its barrier |
| Q4 | $h = \lambda_1 - \lambda_2$ on the 3 × 3 frame, in lattice units and over $s_{12}$, for "the gap between the two TOP eigenvalues of the hard block" ("h should be that top-pair gap") | as stated |
| Q5 | "no Q₈ plaquette or ambiguous link appears before that": should plaquettes around a resolved core of the lower gap (class I, with that gap closed at a corner and the top gap open) count as a slip of axis 1? | your words as written: they count; the narrower read is printed beside |
| Q6 | The heights. Your form says W's heights "scale as s^p with p = 10 as tested"; the kit's energy has one K for both gaps. Read per gap, the top gap's K would be $(0.6 / 0.4)^{10} \approx 57.7$ times the lower gap's, which changes where the branch holds and how the lower gap melts | one K for both gaps, as the kit's energy |

The other differences from the kit (§ 2) are the plan's choices and stated as such; they are not put as questions.

### 11. Faults of the earlier plans, blindspot pass, consumers, research body

**Faults and the rule each gets here.**

| Fault | Rule Here |
| --- | --- |
| Most rows of M5.63 stage S stopped just above their gate at the floor of the energy's precision, and gave no word | the repeat test of § 5 (SETTLED), with control C6 showing that a stopped state that still creeps fails it |
| Each part of M5.62 stopped at a control of its own plan before the scored read | nothing is scored; the plan states before the run that no barrier is reported on its grids, and a run that finds no branch reports that as its result (§§ 1, 4 to 6) |
| The stepper of M5.62 part E was not validated on its seed before the plan counted on it | no dynamics in this task; the path methods are validated on a toy with closed forms at the rows' image count (P1) and on the lattice functional (P2 to P4) before any path row |
| A stated position of an object against the grid was never checked against the field (M5.62 part D) | no position is assumed: the closure point and the centroid are read; the centre of the seed sits between nodes on the even grids, as in the kit, and every reader control runs on an even grid and on the odd twin 97 |
| Rows fixed after the go (M5.57) | every row of both stages, its grid, cap and seed is listed here; stage P's rows follow from stage S's words |
| A word no outcome could reach (M5.61 audit) | C7 and P5 reach every word through the readers' own code |
| A size gate that grows with what it does not measure (this plan's first draft: a radius of equal volume, which a long thin line passes) | the transverse radius $\rho_t$ with control C8 |
| Controls built on a core profile the rows do not have (this plan's first draft: Gaussian cores, on which an asymmetric slip exemption looked harmless) | every control that builds a core runs on the profile of fact 8, the Gaussian beside it (C3, C7, C7b, C8, P5) |

**Blindspot pass.**

| Family | Where It Lives Here | Guard |
| --- | --- | --- |
| Unvalidated instrument | $W$ at a degenerate pair; the Hopf reader on a director; the degree; the plaquettes from eigenframes and their classes; the slip exemption near a closing gap; the transverse radius; the string, the lowering, the metric | C5, C1, C2, C3, C7b, C8, P1 to P4 |
| Artifact read as result | the lattice slip of the author's warning; the end of a relaxation at the energy's floor; the step of the path methods; a node threshold missing a line between nodes; the box | the slip signal and the order rule; SETTLED; two methods and the convergence words; plaquette closure (C3); fact 3 printed beside every energy; facts 3 and 7 for the box |
| A check that cannot fail | the integer tolerance on a clean smooth field (no valid field was found at plan time that reads a non-integer); FLOOR BROKEN; P4 | each named as a print or a guard against a script fault, not as evidence |
| Resolution mistaken for accuracy | a number read at cores below the gate | no reported row on this plan's grids; print rows marked as prints |
| A diagnostic outside its regime | the floor with soft gaps; the radial ansatz for a three-dimensional state, and in infinite space for a boxed one; the line-core radius for a loop or a point | the floor read on hard rows only; the ansatz used for design only, in the two balls; $\rho_t$ measured on the path |
| The plan's choices taken for the author's | the variables, no regulator, the stencil, the mean pin, the read cadence, K, the grids, the seed's perturbation, $h_{\mathrm{th}}$, the margin bound, the tolerance, the gate, the numbers of the repeat test, the initial path, the refinement, the definitions of duration and area | § 2, § 5 and § 10; named in the findings |

**Consumers.**

| Sub-Result | Who Reads It | The Check It Needs |
| --- | --- | --- |
| The branch words and the threshold of the cube | the results post on discussion #186; the answer to Q1 | C1 to C8, the end words |
| How B is lost below the threshold; the cores' $\rho_t$ | the same | C2, C3, C7, C8 |
| The print rows' $\Delta E$, $S$, $h_{\min}$, closure core, sheet | the same, marked prints; the author's later floor test | P1 to P5, the sentence of § 6 (a) |
| A cell of the scorecard | only a later ruling of the repo owner | none from this plan |

**Research body.** This document. Scripts in [`../scripts/`](../scripts/), written by the builder after the go: `m5_64_energy.py` (equations (1) and (2), the hard chain rule; it imports [`m5_42_eq42.py`](../scripts/m5_42_eq42.py) unchanged), `m5_64_reads.py` (§ 3; controls C1 to C3, C7, C8 and P5 under `--selftest`), `m5_64_refs.py` (R1 to R3, equations (4) and (5)), `m5_64_static.py` (stage S, C4 to C6), `m5_64_path.py` (stage P, P1 to P4; the time part as in [`m5_47_evolve.py`](../scripts/m5_47_evolve.py)), `m5_64_report.py`. Summaries `m5_64_*.json` in [`../data/`](../data/) (tracked, each under 1 MB); fields and paths `m5_64_*.npz` local, indexed by the manifest, with their regeneration commands in the findings; plots `m5_64_*.png` in [`../plots/`](../plots/).

### 12. The parallel shape, the size and the cut order

**Parallel shape.** Every process is single-threaded (numba at float64, the thread variables set to 1 before NumPy loads), from a pool of at most 12 jobs. Stage S: one process per row, at most 12 at once, the rows at $N$ = 144 started first. Stage P: the images of one path are independent within an iteration, so a path row runs as one coordinator and up to 11 workers, each advancing its share of the images; the print rows run one at a time. No GPU: the repeat test of § 5 reads energies to $10^{-9}$ of themselves, beyond float32.

**Memory rule.** An L-BFGS-B row with memory $m$ holds about $2m + 6$ copies of the field of $6 N^3$ float64 values, and the Hopf reader three complex vector fields on the padded box of $(2N)^3$ points: about $8 \cdot 6 N^3 (2m + 6) + 1152 N^3$ bytes, with $m = 20$ about 0.37, 1.2, 3.0 and 10.0 GB at $N$ = 48, 72, 96, 144 while a read runs. A path row holds three bands of its images (positions, velocities, forces), the sub-points of one segment per worker and the reader: about $8 \cdot 6 N^3 (3 P + 2 \cdot 11) + 1152 N^3$ bytes with $P$ images, 5.0 GB at $N$ = 96 and 16.9 GB at 144 with $P = 24$, more after refinement. Rule: the sum over the running processes stays below a ceiling fixed at the go; a row that would cross it waits in the queue.

**The size, in classes of record.** The unit is one node-evaluation of equation (1) with its gradient (a read counts about one). A static row is of the class of the L-BFGS-B rows of M5.63 at $81^3$ to $97^3$ (370 to 4268 iterations there), with an eigen-solve per node added; at its cap and with a read every 10 iterations it is about $1.2 \times$ the cap $\times N^3$: $1.3 \times 10^9$, $4.5 \times 10^9$, $1.1 \times 10^{10}$ and $5.4 \times 10^{10}$ at $N$ = 48, 72, 96, 144; stage S at its caps is about $2.5 \times 10^{11}$. A path row: method 1 costs about two evaluations per image per iteration (the gradient and the metric of the reparameterization), $2 \cdot 22 \cdot 4000 = 1.8 \times 10^5$ per node at its cap; method 2 evaluates the energy, its gradient and the metric at 4 sub-points per segment, about $23 \cdot 4 \cdot 2 \cdot 4000 = 7.4 \times 10^5$ per node; refinement adds at most $2 \cdot 3 \cdot 6 \cdot 2000 \cdot 2 = 1.4 \times 10^5$; so about $1.1 \times 10^6 N^3$: $9.4 \times 10^{11}$ at $N$ = 96 and $3.2 \times 10^{12}$ at 144, and the two print rows at their caps about $4.1 \times 10^{12}$. Sub-agents: one builder, one numbers check on a different model, one adversarial audit in a fresh context with a neutral brief. The user's touchpoints: the post of this plan, the go, the review.

**The queue and the cut order.** The task is cut at its wall cap, fixed at the go. Queue: R1, R2, P1, P4; the other controls; H48 then C6; the static rows (144 first); if the go covers stage P, the print row at 96, then at 144, each with method 1 before method 2. At the cap, every row or method still running or waiting is cut, the state of a running one saved; a cut static row reads CUT, and a path row that waits on it reads CUT, not run. The order in which the cap is reached is the queue's, so what the cap removes first is the end of the queue: method 2 of the print row at 144, then its method 1, then method 2 at 96, then its method 1, then the static rows still running. Every word that needed a cut row reads no label (cap).

### 13. Deviations and not computed

**Deviations.** None at the plan. Anything forced off this plan after the go takes the conservative option (the word withheld rather than given) and is logged here as it happens.

**Not computed.** A reported barrier of the model (no grid of the plan meets the gate at a K expected to hold the branch); rows at $N$ = 192 and above; the line knot; the sextic $c_6 (B^0)^2$ and the floor test; the quaternion field with its regulator and the log gaps of the kit; separate K for the two gaps; K outside 150 to 1000 (the author's K = 2 and 20 included); boxes other than half-width 6 and free or periodic faces; initial paths other than the linear one; any dynamics; the area of the sheet in its induced metric; any number in physical units; any cell of the scorecard.

## The author's answer of 2026-12-02 18:57 UTC: six rulings, one registered read, a term for a later task

The author answered the plan post on 2026-12-02 at 18:57 UTC ([discussioncomment-20088379](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20088379); [thread record](m5_32_convo.md)): "Thank you, the plan is careful and the conflict is real." The post cites capstone 5.2, released the same day ([doi:10.5281/zenodo.23994958](https://doi.org/10.5281/zenodo.23994958), its Sec. I.0c). The capstone was not read when this section was written, and nothing of the post was checked on OpenWave (evidence, not resolution). The rules of the plan above change only through a dated amendment.

**What the author says of the defaults.** "The defaults are the unprotected case." With $c_6 = 0$ and a pin on the mean gap (the author's words for the defaults), capstone 5.2 "finds no continuum protection": "a pin on the mean gap (or on the norm) is bypassed through a doubled top eigenvalue. The top gap closes while the pinned quantity stays at its vacuum value, so the pin costs nothing on that path". What remains is the quartic term, whose least action grows as the logarithm of a size over the core cutoff: "it is set by the core cutoff. Your section 2 already shows this: where a branch holds, the core is below one spacing. So the print rows are a useful record of the lattice, not a barrier of the model." The author states the limit of that reading: capstone 5.2 is written for a 4 × 4 tensor, and "as far as I can see the bypass and the bound below carry over to your 3×3 frame, but that is conditional".

| Question | The Author's Ruling | What It Changes In The Plan |
| --- | --- | --- |
| Q1, the conflict | three spacings is a diameter; "Take the print rows as the first record, with one registered read that tests 5.2 instead of an unscored print. Along each path, record the mean-pin energy at the state where the top gap first closes."; "5.2 predicts it stays below 5 % of the path's barrier height", the largest $E(s)$ minus $E(0)$, "because the closure goes through a doubled top eigenvalue. If the pin carries the barrier instead, 5.2's bypass claim fails for your pin." | the gate and the rows stand; the print rows stay the only path rows. One read is registered on them, the first prediction of the author on a number of this task (§ 8 found none). An amendment has to fix what the post leaves open: the pin's energy as a total or as its change from image 0; the path it is read on; the case of no closure before the exit and of no barrier; and what the read can tell at $w = 10$ against K of 150 and more |
| Q2, the K | the set 150, 300, 500, 1000 stands | none |
| Q3, the line knot | "The smooth texture only; the knot is for a later task." | none |
| Q4, the gap | yes, $h = \lambda_1 - \lambda_2$: "the gap nearest the top: the one 5.2 pins" | none |
| Q5, the slip signal | "The narrower read. Plaquettes around a resolved core of the lower gap, with the top gap open, are not a slip of axis 1."; in capstone 5.2 B "is the degree of the top line and the lower sectors are soft"; "Print both reads; score on the narrower." | a default changes: the slip signal that orders the words of §§ 5 and 6 becomes the narrower read, and the read by the author's first words is printed beside. An amendment has to define the narrower read on plaquettes and on ambiguous links alike, and control it on a core of the lower gap |
| Q6, the heights | one K for both gaps in this task; the $p = 10$ "heights were a reading of the kit's energy as a whole" | none |

**A term for a protected barrier.** "For a protected barrier later (M5.65 or after)" the author proposes a sextic on the full strain with a pin on the top gap, and registers a read on it. It is outside this task and is filed, in the author's words, as the stub [M5.66](m5_66_task_details.md).

**A lattice reference.** The author reports that two codes of their side on axially symmetric continuum grids agree on the binding of B = 2 in a calibration of capstone 5.2, and that their Cartesian grids read it lower: "it is worth an axial or continuum control before reading binding from your engine". No binding is read in this task, which holds one B = 1 texture; its continuum control of the energy is R3 (fact 4: the lattice reads the ball solution 1.10 to 0.19 percent high at $N$ = 48 to 144).

## PLAN AMENDMENT 1 (2026-12-02; frozen before any run)

This amendment folds the author's answer of 2026-12-02 18:57 UTC (the section above; archived verbatim in [`../archive/d186/`](../archive/d186/)). It replaces the sentences listed in A5 and adds rules; every other sentence of §§ 1 to 13 stands. It was audited once in a fresh context with a neutral brief (no blocker, one major and eight minor findings, all folded; the folds were checked by hand against the word tables of §§ 5 and 6 and not audited again). **What was read of capstone 5.2:** volume 1, Part I, Sec. I.0c, paragraphs 1 to 3 and Table 6; nothing of it was recomputed (evidence, not resolution). **Plan-time probes of the amendment:** synthetic fields through the readers of § 3 at $N$ = 96 and 97, synthetic fields through the kernel of [`m5_42_eq42.py`](../scripts/m5_42_eq42.py) at $N$ = 24 and 48, and a one-dimensional line-core solve; no field of the plan was relaxed on a three-dimensional grid and no path was searched.

### A1. The rulings that change nothing, and what capstone 5.2 says of the defaults

| Question | The Author's Ruling | The Sentence Of The Plan It Confirms |
| --- | --- | --- |
| Q1 | three spacings "is a diameter"; "Take the print rows as the first record" | § 4, the reading of three spacings as a diameter; § 6: "stage P of this plan has no reported row" and its two print rows |
| Q2 | "The set $K$ = 150, 300, 500, 1000 is right." | § 5, the rows of stage S |
| Q3 | "The smooth texture only; the knot is for a later task." | § 1, limit (1); § 13, the line knot not computed |
| Q4 | "Yes, $h = \lambda_1 - \lambda_2$" | § 2, "The gap $h$" |
| Q6 | "One $K$ for both gaps in this task." | § 2, the row "One K" |

The author's remarks on the defaults ("The defaults are the unprotected case"; the print rows "a useful record of the lattice, not a barrier of the model") agree with limits (3) and (4) of § 1 and change no rule. Table 6 of the capstone states, in its row "pin on the nearest gap", that "pins on the norm or the mean gap are bypassed through a doubled top eigenvalue" (graded S/C there), and paragraph 3 carries the protection by a pin "on the nearest gap" entering its inequality as $H (1 - h^2)^2$ beside a sextic $c_3 \sigma_3$. In this plan's energy the K term on the top gap, $K (1 - (g_{12} / s_{12})^2)^2$, has that form with $H = K$ and $h = g_{12} / s_{12}$; the w term of equation (2) is a pin on the mean eigenvalue (the trace), neither the norm nor the mean gap, and the action holds no pin on a mean gap. The plan post of 2026-12-02 named the w term "The mean pin", so the plan reads the "mean-pin energy" of the author's read as the w term (the plan's reading; no other term of the action pins a mean). Closing the top gap is not free here (it costs the K term), and what the energy lacks is the sextic: without it the closing core shrinks as $K^{-1/4}$ (fact 8), which is the reading this amendment gives to "the unprotected case" and to "set by the core cutoff". The capstone's statements that the quartic-only action is logarithmic in the core cutoff and that the bound with the sextic scales as $c_3^{2/3} H^{1/3}$ are the author's; neither was checked.

### A2. Q5: the slip signal is the narrow one

The ruling: "The narrower read. Plaquettes around a resolved core of the lower gap, with the top gap open, are not a slip of axis 1."; "Print both reads; score on the narrower."

**The two signals.** The WIDE slip signal is the slip signal of § 3 (d) as written. The NARROW slip signal is the wide one minus (i) every plaquette of class I with at least one corner that is not lower-open ($g_{23} \lt s_{23} / 2$), and (ii) every ambiguous link with at least one end that is not lower-open whose two largest absolute components are the scalar and $x$, or $y$ and $z$. Both kinds are already top-open at every corner and end (the wide signal holds no other). A class I plaquette or an $e_1$-turn link with every corner or end lower-open (a lower-gap line the grid does not see) stays a narrow slip signal.

**Why the pair $(y, z)$.** The frame of a node is defined up to $Q_8$, so a link's relative quaternion is defined up to multiplication by $Q_8$ on either side, which maps a turn about $e_1$, $(\cos \phi, \sin \phi, 0, 0)$, to $(0, 0, \cos \phi, \mp \sin \phi)$ or $(0, 0, \sin \phi, \cos \phi)$. The pair (scalar, $x$) alone depends on the eigen-solver's signs: at plan time it left one narrow signal on a resolved lower-gap ring of radius 2 in the seed (a link $(0.013, -0.022, -0.752, 0.659)$, a turn of about 82 degrees about $e_1$ times $j$); with both pairs, none.

**Where the narrow signal is used.** $k_q$ of § 3 (f), hence every word of § 5 (tests 3a to 3d and HELD, test 4) and of § 6 (f) (tests 6 and 7) and the branch word that follows from them; the repeat test of § 5, whose last clause becomes: no narrow slip signal, no top-gap closure and no plaquette of class J or K at the second end unless the first end had one of that kind (presence by kind, not by location or count), while the class I plaquettes exempt under (i) do not enter the test and their count is printed for both ends (a lower-gap line that moves by one plaquette under the test's perturbation would otherwise turn a held row LOOSE); refinement (i) of § 6 (d); the threshold of control C7b. **The wide read is printed beside every narrow read**: at each read its count; per row and per path method, $k_q$ under it and the word the row or path would have had under it.

**What does not change, and one rule of § 3 (c) that does.** The closure reads of § 3 (e), the lower-gap closure read (printed apart), the margin bound, the degree reader (it needs a lift, so every plaquette of class 1 and no ambiguous link: a state with a lower-gap line has no degree read), the integer tolerance. The validity of the Hopf reader changes: an ambiguous link of the two pairs above does not make B NOT READ, since its two candidate elements act alike on $e_1$ (1 and $i$ fix it, $j$ and $k$ reverse it), so the sign carried along the lattice does not depend on the assignment; a plaquette of class J or K, or an ambiguous link of any other pair, still does. Without this change the narrow ruling is inconsistent: at plan time the strict rule left the Hopf reader NOT READ on 34 to 39 of 40 phases of each set of resolved lower-gap ring births below, so a lower-gap ring born before a top-gap closure would set $k_b$ with no narrow signal and no closure, and test 3b of § 5 would read LOST, NO SIGNAL for a loss through a closure. Under the amended rule B NOT READ needs a J or K plaquette or a link ambiguous about $e_2$ or $e_3$; none appeared on any resolved lower-gap core of the probes. Where it appears, the words of §§ 5 and 6 apply as written (B NOT READ AT END on a static row; images without a read are skipped on a path).

**Two repairs of the order rule of § 3 (f).** (1) "$k_q = k_u$" holds only where both exist (test 3a of § 5, test 6 of § 6 (f)); with neither signal a row goes on to test 3b. (2) $k_b$ is the first read at which B reads an integer other than 1; the first read at which B does not read 1 (NOT READ and NOT INTEGER included) is printed as $k_n$ and enters no test. Reason: a link ambiguous about $e_2$ or $e_3$ with an end that is neither top-open nor top-closed ($0.06 \le h \lt 0.3$) is exempt from the slip signal, is not a closure, and leaves the Hopf reader NOT READ; with NOT READ setting $k_b$, test 3b would read LOST, NO SIGNAL for a loss whose closure is read a few reads later. The audit of this amendment found no such link on 160 synthetic fields with a top gap dipping before a closure ($N$ = 48 and 72): rare, and ruled. With both repairs test 3 of § 5 partitions the rows whose end reads an integer other than 1: both signals first seen at one read (3a); no signal up to $k_b$ (3b); a narrow slip first, or alone (3c); a closure first (3d).

**Control C7c, the narrow signal** (new; before any row, with C7b). Inputs at $N$ = 96 and 97, each with the profile of fact 8 rescaled to the lower gap ($g_{23} = (s_{23} / s_{12}) \ g(d / \mathrm{scale})$, the frame turned by half the angle about $e_1$) and a Gaussian beside: (a) 40 phases of I rings born from radius 0.05 to 1.0, centres within half a spacing, tilts at random (generators seeded 110 and 111), at true half-gap radii of $1.5 h$ and $2.0 h$; (b) I lines along $z$, along $x$ (parallel to $e_1$) and along the body diagonal, at the box centre and offset by $(0.24, 0.40, 0.16) h$ and $(0.5, 0.5, 0) h$, at the same radii; (c) the input that must fail: the same lines at true $0.25 h$ and $0.40 h$; (d) the K inputs of C7b. Known answers and thresholds: on (a) no narrow signal on at least 38 of 40 phases of each set, and a wide signal on at least 30; on (b) no narrow signal on any line; on (c) the narrow count equals the wide count, above zero, on every placement with all corners lower-open (midway between node columns); on (d) the counts of C7b. Plan time: (a) narrow 0 of 40 on all eight sets, wide 39 or 40 of 40; (b) narrow 0 on all 36, wide 96 to 383; (c) narrow equal to wide (96 to 383) on every midway placement; (d) K ring births 0 of 40 wide and narrow at both radii and both grids, the thin K line midway at $N$ = 96 and the texture of compact radius 0.8 equal (96 and 96; 84 at 97). The input that fails it: the narrow rule applied without the lower-open condition (the midway lines of (c) read no signal). **A limit it shows:** an unresolved lower-gap line that passes within its half-gap radius of a node is read as a lower-gap closure and exempted (on (c), every placement through or near a node column), the same limit as the thin K line on a node column (C7b at $N$ = 97 reads closure, not slip). The lower-gap core has no size gate, and the wide read printed beside shows such cases.

**Control C1b, the Hopf reader with a lower-gap core** (new; with C1). The seed with a lower-gap ring of radius 0.6, 1.0 and 2.0 in its frame ($R = R_{\mathrm{seed}} R_{e_1}(\theta)$, so the director is the seed's exactly) at true $1.5 h$ and $2.0 h$, $N$ = 96: Hopf equal to the seed's own read to $10^{-12}$, narrow signal silent. Plan time: 0.997478, the seed's read exactly, on all six with 8 to 25 $e_1$-turn ambiguous links, narrow 0, wide 52 to 169; at true $0.25 h$ narrow 37 to 104, Hopf 0.99748. The input that fails it: the strict rule of § 3 (c) (NOT READ on all six).

**Reachability (C7 and P5 gain four histories).** (1) The seed with a resolved lower-gap ring (true $2.0 h$) born in its core and kept: HELD under the narrow read, no label under the wide (test 4 fails on the slip at the end). (2) The same, then the centre melted at true $2.5 h$ and unwound: LOST, CLOSURE narrow, LOST, SLIP wide. (3) P5's GAP CLOSURE sequence with that ring present from image 1: GAP CLOSURE narrow, LATTICE SLIP wide. (4) The same three with the ring at true $0.25 h$ midway between nodes: the slip words under both. Plan time: the end state of (1) was read (narrow 0, wide 52 to 169, Hopf 0.99748); the histories run at the go.

### A3. The registered read OW64-1

The author: "Along each path, record the mean-pin energy at the state where the top gap first closes. 5.2 predicts it stays below 5 % of the path's barrier height, $`\max E(s) - E(0)`$, because the closure goes through a doubled top eigenvalue. If the pin carries the barrier instead, 5.2's bypass claim fails for your pin."

**The quantity.** $E_{\mathrm{pin}}(k) = h^3 \sum_n w \big( \frac{1}{3} \mathrm{tr} \ M_n - \frac{1.4}{3} \big)^2$ on image $k$; $\Delta E = \max_k E(k) - E_0$ over the images of the final path of the method. Two ratios, both printed: $\rho_{\mathrm{tot}} = E_{\mathrm{pin}}(k_u) / \Delta E$ and $\rho_{\mathrm{chg}} = (E_{\mathrm{pin}}(k_u) - E_{\mathrm{pin}}(0)) / \Delta E$ (the post leaves the total or the change open).

**What the read can tell on this action: nothing beyond an identity.** With $t = \mathrm{tr} \ M$ and $\tilde M = M - \frac{t}{3} \mathbf{1}$, the Frobenius norm splits $\tilde M$ from $\mathbf{1}$, a multiple of $\mathbf{1}$ commutes with everything, and the K terms depend on the gaps only, so on the stencil of equation (1), for every $w$:

```math
E[M] = E_{w = 0}[\tilde M] + h^3 \sum_n \Big[ \frac{c_2}{3} \sum_i (\partial_i t)^2 + w \Big( \frac{t}{3} - \frac{1.4}{3} \Big)^2 \Big] , \qquad T(\dot M) = T(\dot{\tilde M}) + h^3 \sum_n \frac{c_2}{3} w_n \dot t^2 \qquad (A1)
```

The trace is a free field of its own, held at 1.4 on the faces, whose minimum is $t \equiv 1.4$ with a pin energy of zero, whatever the rest of the field does. On every relaxed state and every converged path the pin energy is the residual of that free field, and a closure costs the pin nothing. Plan time: through the M5.42 kernel on random fields at $N$ = 24 and 48, $U_2$ splits to $2 \times 10^{-14}$ relative, $U_4$ is unchanged to $2 \times 10^{-16}$, the gaps to $2 \times 10^{-15}$. Two statements of the drafting check: on a closure at held $\lambda_2$, $\lambda_3$ (equation (5)) the pin over the top-gap density is $(w/9) s_{12}^4 / (K (s_{12} + g)^2) \le 0.4 / K$ (0.27 percent at K = 150), and $\mathrm{diag}(0.6, 0.6, 0.2)$ costs the K term of the top gap alone. A straight K line with all three eigenvalues free (equation (5) with $\lambda_3$, $g_{23}$, $g_{12}$ free, the pin as in equation (2), $R = 3$, 3000 cells) against the held core of equation (5):

| K | $r_{1/2}$ Free (Held) | Pin Share, Held: Line, Core | Pin Share, Free | Free, On The Axis | Free, $\max \lvert t - 1.4 \rvert$ |
| --- | --- | --- | --- | --- | --- |
| 150 | 0.1104 (0.1100) | 0.051, 0.061 percent | $9 \times 10^{-14}$ | 0.610, 0.610, 0.180 | $2.4 \times 10^{-6}$ |
| 300 | 0.0926 (0.0923) | 0.027, 0.031 percent | $5 \times 10^{-13}$ | 0.608, 0.608, 0.183 | $2.8 \times 10^{-6}$ |
| 500 | 0.0814 (0.0812) | 0.016, 0.019 percent | $1 \times 10^{-14}$ | 0.607, 0.607, 0.185 | $4.0 \times 10^{-6}$ |
| 1000 | 0.0683 (0.0682) | 0.0084, 0.0093 percent | $6 \times 10^{-14}$ | 0.606, 0.606, 0.188 | $4.3 \times 10^{-6}$ |

("Core": $r \le 2 r_{1/2}$. The held solve at K = 300 stopped on a line-search failure at fact 8's radius.) The relaxed core closes at fixed trace, through $\lambda_1 = \lambda_2 \approx 0.61$; even the held family, which does not bypass the pin, puts under 0.1 percent of a core's energy in it. **OW64-1 is a check that cannot fail on this action, at any $w$:** a MET confirms identity (A1), not the bypass claim of the capstone for a pin of its kind. Stated before the run; the read is kept because the author registered it, it is reported with its word, and it is not counted as evidence for or against the capstone (§ 11, the family of checks that cannot fail).

**Where it is read and the words.** On the final path of each method of each print row, at image $k_u$ of that path; one word per method and per row, never merged:

| Test | Condition | Word |
| --- | --- | --- |
| 1 | no path row (no METASTABLE K, or a go without stage P), or the method CUT | NOT SCORED, NOT RUN |
| 2 | the method's path word (narrow, § 6 (f)) is not GAP CLOSURE, PRINT or UNRESOLVED CLOSURE, PRINT | NOT SCORED; the numbers printed where $k_u$ exists |
| 3 | $\Delta E \lt 0.2$ | NOT SCORED, BARRIER BELOW FLOOR |
| 4 | $\rho_{\mathrm{tot}} \lt 0.05$ and $\rho_{\mathrm{chg}} \lt 0.05$ | MET, NOT DISCRIMINATING |
| 5 | both at or above 0.05 | NOT MET if the residual of identity (A1) on images 0 and $k_u$ (each side through the task's energy code) is at most $10^{-10}$ relative; otherwise no label, SCRIPT FAULT. Printed: both residuals and the trace sector's energy of both images |
| 6 | any other case | no label |

**How a NOT MET is read (the plan's choice, stated before the run).** The author's sentence: "If the pin carries the barrier instead, 5.2's bypass claim fails for your pin." By identity (A1) the pin of this action is the energy of a free field that no other term sources, so it cannot resist a closure. A NOT MET is reported with the author's sentence beside it and with this reading: a trace field off its minimum on that image, that is a path not converged in the trace sector or the seeded perturbation at a small barrier, not a pin that carries the barrier. The bound of $10^{-10}$ is four orders above the plan-time residual of the identity.

Test 2: only these words make the first top-gap closure the event before the exit. The floor of test 3: the seeded perturbation of § 6 (c), $10^{-3}$ per component, puts about $(w/9) \cdot 3 \cdot 10^{-6} \cdot 12^3 \approx 0.0058$ of pin energy in an image; over 0.05 that is 0.12, raised to 0.2 (the plan's choice).

**Prints beside every word (not scored).** $E_{\mathrm{pin}}(0)$, $E_{\mathrm{pin}}(k_u)$, $\Delta E$, both ratios; the REFERENCE ratios, the same with $E_{\mathrm{ref}}(k) = (w/9) h^3 \sum_n (g_{12} - s_{12})^2$ (the pin the same top-gap field would carry at held $\lambda_2$, $\lambda_3$) in place of $E_{\mathrm{pin}}$; the trace sector's energy at $k_u$ (the bracket of (A1)); at the closure point the three eigenvalues and $t$; the largest $\lvert t - 1.4 \rvert$ over the top-closed nodes and over the nodes with $h \lt s_{12} / 2$ in the cube of § 3 (g). References: (0.6, 0.6, 0.2) and 0 at fixed trace, (0.4, 0.4, 0) and 0.6 at held $\lambda_2$, $\lambda_3$.

**Control C9, the pin** (new; with C5). (a) Identity (A1) through the task's energy code on random fields at $N$ = 24 and 48, to $10^{-12}$ relative (plan time, M5.42 kernel: above). (b) K rings of radius 1 (fact 8 at K = 300, true $1.5 h$) at $N$ = 96 and 97, closed at fixed trace ($\lambda_3 = (s_{12} - g) / 3$) and at held $\lambda_2$, $\lambda_3$: $E_{\mathrm{pin}}$ against 0 (to $10^{-12}$ absolute) and against $(w/9) h^3 \sum_n (g - s_{12})^2$ (to $10^{-12}$ relative). Plan time: $1.2 \times 10^{-28}$, and 0.225494 against 0.225494 at 96 (0.221090 at 97); the held ring's pin is $6.0 \times 10^{-4}$ of its K term. Inputs that fail it: a pin on the mean gap, $w (\frac{1}{2}(g_{12} + g_{23}) - 0.5)^2$ (0.507 on the fixed-trace ring); the factor $\frac{1}{3}$ dropped (the held ring reads nine times its closed form). It guards OW64-1.

**§ 6 (e) gains two rows.** "The pin and $W$": per image $E_{\mathrm{pin}}$, the two K terms and the trace sector's energy; at $k_u$ and at the highest image, the budget of $E - E_0$ by term (the quadratic and the quartic gradient terms, the K term of each gap, the w term). "OW64-1": at $k_u$ the prints above and the word.

**§ 8 becomes:** one read is registered, OW64-1, by the author on 2026-12-02 after reading the plan and before any run, on print rows only. It is computed and reported with its word. By identity (A1) it cannot return the other word on this action, so its word is not counted as a score for or against the capstone, and it reads the lattice functional with cores below the gate (limit (3) of § 1). Everything else of § 8 stands: nothing is scored as evidence.

**§ 9 gains one expectation** (not blind: identity (A1) and the core solve above were computed first). XE9: on every path where OW64-1 reaches tests 4 to 6, the word is MET, NOT DISCRIMINATING; 95 percent; contradicted by NOT MET or no label on any such path.

### A4. The rest

**The lattice reference.** No binding is read in this task; R3 stays its continuum control of the energy (the section above). **The term for a later task** is filed as [M5.66](m5_66_task_details.md); nothing of it is designed here. **Rows, grids, caps, cut order, parallel shape and memory:** unchanged. Added cost: the narrow and wide reads use the same links and plaquettes (no evaluation); the trace prints at $k_u$ cost under one evaluation per path; C1b, C7c and C9 are synthetic controls of the class of C7b. No node-evaluation is added to any row.

### A5. Which sentences this amendment replaces

| Section | Old Rule | New Rule |
| --- | --- | --- |
| § 3 (c) (i) | B NOT READ if any link is ambiguous | B NOT READ if a link is ambiguous between elements that act differently on $e_1$ (A2) |
| § 3 (d), last two sentences | the author's words count I plaquettes; the narrower read printed | the narrow signal (A2) is the slip signal of record; the wide one printed |
| § 3 (f) | $k_q$ from the slip signal | $k_q$ from the narrow signal; the wide $k_q$ printed |
| § 3 (f) | $k_b$ the first read at which B does not read 1, NOT READ included; "$k_q = k_u$" | $k_b$ the first read with an integer B other than 1, $k_n$ printed; $k_q = k_u$ only where both exist (A2) |
| § 5, repeat test, last clause | "no plaquette, slip signal or closure that the first end did not have" | presence by kind of a narrow slip signal, a top-gap closure, a J or K plaquette; exempt class I plaquettes printed, not tested (A2) |
| § 6 (d), refinement (i) | "with no slip signal and no top-gap closure read on any image" | the narrow signal |
| § 6 (e), row "Slip before it" | the narrower read beside | the wide read beside |
| § 6 (e) | eight records | plus "The pin and $W$" and "OW64-1" (A3) |
| § 7 | C1 to C8, P1 to P5 | plus C1b, C7c, C9; C7b's threshold on the narrow signal; C7 and P5 plus four histories |
| § 8 | "Nothing is scored." | one registered read, OW64-1, reported with its word and not counted as evidence (A3) |
| § 11, the blindspot row "A check that cannot fail" | the integer tolerance, FLOOR BROKEN, P4 | plus OW64-1, by identity (A1) |
| § 9 | XE1 to XE8 | plus XE9 |
| § 10, Q5 | default: the author's words as written | ruled: the narrower read |

### A6. Open to the author, deviations, not computed

**Open to the author, with the results post.** The w term pins the trace, which identity (A1) splits from every other term, so no $w$ lets it carry a barrier and OW64-1 reads the identity. The action of the kit holds no pin on a mean gap or on the norm, so the bypass of Table 6 has no term to act on here: each gap is pinned by its own K term, and a closing top gap pays the K term of that gap. The run prints, for every path, the budget of $E - E_0$ by term at $k_u$ and at the highest image (A3). Question: which read of that budget, if any, tests the capstone on this action? Default: the budget printed, nothing scored. An action with a pin on the mean gap or on the norm in place of the two K terms would make a read of this kind discriminating; it is a different action and is not run.

**Deviations.** None at the plan (the first draft of rule (ii) of A2 took the pair (scalar, $x$) alone; A2 gives why both pairs).

**Not computed.** Of capstone 5.2: volume 2, the sources archive, and volume 1 beyond Sec. I.0c paragraphs 1 to 3 and Table 6; none of its numbers was recomputed. A pin that couples to the gaps, or a stiffer pin; a size gate on lower-gap cores; the four histories of A2 beyond the end state of (1).

## PLAN AMENDMENT 2 (2026-12-02; written during the run of stage S, not blind to one row)

Control C6 of § 7 takes "the end of H48 and its state stopped after 200 iterations". H48 ended CONVERGED at the vacuum with B = 0 and an energy of $10^{-13}$, where the energy clause of the repeat test compares two energies near zero; C6 was not met at its first try, and by § 7 no SETTLED word could be given in the run. The purpose of the control (§ 5: a settled end passes the repeat test, a state that still creeps down fails it) does not depend on which hard row supplies the end.

**The rule.** C6 is run on the first hard row, in the order H72, H96, whose end reads B = 1: "the end" and "its state stopped after 200 iterations" as written, every threshold of § 5 and of C6 unchanged, three tries as in § 7. If neither row ends with B = 1, or the control is not met on that row, C6 stays not met and no SETTLED word is given. The first try on H48 stays in the record as a deviation of the run.

**What was known when this was written** (22:20 UTC): the end of H48 and its reads; the reads of the other 17 rows up to that time, none of which had ended (H72 and H96 read B = 1 at iterations 1110 and 470). **What was not known:** the end of any other row, and whether any row ends in the band where SETTLED applies. The amendment can restore a word (SETTLED, and through it HELD); it cannot change a LOST word, which does not use the end word (§ 5, test 3). It was not audited when written; the audit of the record of stage S covers it.

## FINDINGS OF STAGE S (2026-12-02)

Stage S alone ran, under the go of 2026-12-02 (stage P was not covered by it). The plan in force was §§ 1 to 13, amendment 1 and amendment 2. The words below are given by the frozen tables of § 5 (as amended by A2) and by nothing else. The narrow slip signal is the signal of record, and the word under the wide signal is printed beside it. Every number is in lattice units. A read that carries no word is marked **print**.

**Lead.** No soft row kept B = 1 with a word.

| K | Result | Branch Word |
| --- | --- | --- |
| 150 | lost B on both grids that decide it | NOT METASTABLE AT K |
| 300 | lost B on both grids that decide it | NOT METASTABLE AT K |
| 500 | lost B on both grids that decide it | NOT METASTABLE AT K |
| 1000 | both rows ($N$ = 96 and 144) ended ABNORMAL with B reading 1 | no label |

No K reads METASTABLE, so by § 5 the task reports that **no metastable B = 1 state was found at the K and grids of the plan and that no barrier is measured**. Stage P has no row under this result. Beside that sentence stands K = 1000: its two finest rows ended with B reading 1 at $E$ near 1483 and carry no word (**prints**), so the sentence says that no word METASTABLE was given, not that a branch is absent at K = 1000.

Of the hard rows:

| Row | Word | Energy | Note |
| --- | --- | --- | --- |
| H96 | HELD | $E$ = 1491.40 | SETTLED; control C6 was met on H72 under amendment 2. Under the plan as frozen at the go (C6 on H48, not met) H96 reads no label |
| H48 | LOST, SLIP | | |
| H72 | no label | $E$ = 1489.20, **print** | ended ABNORMAL |

**The end words of the four rows that kept B = 1 were set by where the minimizer stopped.** H72, H96, S1000-96 and S1000-144 each ended on a stop at the floor of the energy's precision (the last stop: a relative reduction of the energy, or a restart with no iteration), at gates of $2.1 \times 10^{-3}$, $8.7 \times 10^{-4}$, $7.1 \times 10^{-3}$ and $9.8 \times 10^{-3}$ against the bar of $10^{-3}$ between the band and ABNORMAL. H72 and H96 kept B = 1 with no plaquette at any read, at nearly the same energy and with matching histories; the one reads no label and the other HELD because of the side of that bar on which the stop fell, not because of a difference between the states that were read. The repeat continuation of H96 itself stopped ABNORMAL after 199 iterations with the energy unchanged to $3.4 \times 10^{-13}$: the repeat test, as § 5 defines it, shows that a state does not creep down in energy; it does not show that the state meets the gradient gate.

### 1. The equations as coded

The action is equations (1) and (2) of § 2, with $c_2 = 1$, $c_4 = 4$, $K$ one height for both gaps, $w = 10$, half-width 6 and the faces held at $\Lambda = \mathrm{diag}(1, 0.4, 0)$:

$$
E = h^3 \sum_n \Big[ c_2 \sum_i \lVert \partial_i M \rVert^2 +
c_4 \sum_{i \lt j} \lVert [\partial_i M, \partial_j M] \rVert^2 +
W(M_n) \Big]
$$

$$
W = K \Big[ \big( 1 - (g_{12} / s_{12})^2 \big)^2 + \big( 1 - (g_{23} / s_{23})^2 \big)^2 \Big] +
w \Big( \frac{1}{3} \mathrm{tr} \ M - \frac{1.4}{3} \Big)^2
$$

The gate of a stop is $G = \max \lvert \partial E / \partial m \rvert / h^3$ over the free components. On the hard rows these are the four components of a quaternion per node, with $M = R(\hat q) \Lambda R(\hat q)^{\mathsf T}$ and $\hat q = q / \lvert q \rvert$.

The Hopf read of axis 1 is

$$
H = \frac{1}{16 \pi^2} \int A \cdot \mathcal{B} \ \mathrm{d}^3 x , \qquad \nabla \times A = \mathcal{B} , \qquad \mathcal{B}_k = \tfrac{1}{2} \epsilon_{kij} \, e_1 \cdot ( \partial_i e_1 \times \partial_j e_1 )
$$

with the flux of each plaquette taken as the signed solid angle of its four directors. The transverse radius at a closure is

$$
\rho_t = \max_{p \in \Sigma} \ \min_{p' \notin \Sigma} \lvert p - p' \rvert - \frac{h}{8}
$$

**Equation-to-code map** (new code of this task; the gradient terms are the M5.42 kernel, imported unchanged):

| Term Or Read | Function | File |
| --- | --- | --- |
| $c_2 \lVert \partial M \rVert^2$, $c_4 \lVert [\partial_i M, \partial_j M] \rVert^2$ (mirror-averaged nearest bonds) | `kernel` | [`m5_42_eq42.py#L107`](../scripts/m5_42_eq42.py#L107) |
| $W$, its gradient and the rule at a degenerate pair | `wpot` | [`m5_64_energy.py#L192`](../scripts/m5_64_energy.py#L192) |
| The 3 × 3 eigen-solve (cyclic Jacobi) | `jacobi3`, `eig_field` | [`m5_64_energy.py#L68`](../scripts/m5_64_energy.py#L68), [`#L174`](../scripts/m5_64_energy.py#L174) |
| Equation (1) over six components (the soft rows) | `Soft.evaluate` | [`m5_64_energy.py#L451`](../scripts/m5_64_energy.py#L451) |
| The hard branch and its chain rule | `q_to_M`, `Hard.evaluate` | [`m5_64_energy.py#L466`](../scripts/m5_64_energy.py#L466), [`#L494`](../scripts/m5_64_energy.py#L494) |
| The seed of § 5 | `tex_q`, `seed_m6`, `seed_q` | [`m5_64_energy.py#L395`](../scripts/m5_64_energy.py#L395) |
| The energy density, $r_E$, the centroid | `edens`, `wdens`, `texture` | [`m5_64_energy.py#L260`](../scripts/m5_64_energy.py#L260), [`m5_64_reads.py#L352`](../scripts/m5_64_reads.py#L352) |
| Frames, links, plaquettes (§ 3 (a), (b)) | `frames`, `links_of`, `plaquettes_of` | [`m5_64_reads.py#L92`](../scripts/m5_64_reads.py#L92) |
| Hopf read of axis 1 (§ 3 (c) (i), A2) | `e1_signs`, `hopf` | [`m5_64_reads.py#L167`](../scripts/m5_64_reads.py#L167) |
| Degree of the lift (§ 3 (c) (ii)) | `lift_of`, `_degree`, `degree_of` | [`m5_64_reads.py#L219`](../scripts/m5_64_reads.py#L219) |
| Narrow and wide slip signals, closure, lower closure (§ 3 (d), (e), A2) | `read_state` | [`m5_64_reads.py#L380`](../scripts/m5_64_reads.py#L380) |
| $\rho_t$, loop radius, line length (§ 3 (g)) | `transverse_radius`, `tangent_length` | [`m5_64_reads.py#L308`](../scripts/m5_64_reads.py#L308) |
| The word of a static row (§ 5, A2) | `static_word` | [`m5_64_reads.py#L553`](../scripts/m5_64_reads.py#L553) |
| The continuation and the repeat test (§ 5) | `run_cont`, `repeat_test`, `repeat_compare` | [`m5_64_static.py#L168`](../scripts/m5_64_static.py#L168), [`#L383`](../scripts/m5_64_static.py#L383) |
| Equation (4), equation (5), the frame identities | `radial`, `line_core`, `frame_identities` | [`m5_64_refs.py#L57`](../scripts/m5_64_refs.py#L57) |
| Branch words, threshold, XE1 to XE5, plots | `row_words`, `branch_words`, `expectations` | [`m5_64_report.py#L69`](../scripts/m5_64_report.py#L69) |

### 2. The controls

Every control was run on the task's scripts before the rows it guards, with two exceptions: C6, which runs after H48 by § 7 and on H72 by amendment 2, and C7c, whose second try ended after the rows had started (D9). Each failing input was run once. Plan-time numbers came from separate plan-time code.

| Control | Tries | Read | Plan Time | The Failing Input And What It Read |
| --- | --- | --- | --- | --- |
| R1 | 1, met | $E$ = 1457.6742, rms 2.6089 | 1457.674, 2.6089 | quartic weight halved: $E$ = 1030.73, fails |
| R2 | 1, met | identities to $3.6 \times 10^{-15}$; floor 909.5827 | $3 \times 10^{-15}$; 909.5827 | $J_c$ replaced by $I_c$: identity off by 16.0, fails |
| R3 | 1, met | 1.100, 0.679, 0.414, 0.189 percent at $N$ = 48, 72, 96, 144 (ball $E$ = 1548.341) | 1.10, 0.68, 0.41, 0.19 | $E_2$ with a factor one half: about 20 percent low, fails |
| C1 | 1, met | seed 0.98977, 0.99549, 0.99748, 0.99753; charge 2: 1.944, 1.975, 1.986, 1.986; reversed: the negatives; pair 0.000; both degrees exact | fact 9, the same digits | sign of $e_1$ not carried: NOT INTEGER or NOT READ on every non-trivial texture, fails |
| C1b | 1, met | Hopf 0.9974776 on all six, equal to the seed's read; narrow 0; wide 48, 78, 138 | 0.997478; narrow 0; wide 52 to 169 | strict rule of § 3 (c): NOT READ on all six, fails |
| C2 | 1, met | compact radius 1.4 ($N$ 48) and 0.8 ($N$ 96, 97): narrow 72, 96, 84 (at $N$ 48: 48 plaquettes and 24 links), B NOT READ; radius 1.0: B = 1, 0.961 and 0.962, margins 0.182 and 0.135 | 0.961, 0.962; 0.182, 0.135 | margin bound and plaquettes off: B is read (NOT INTEGER, 0.27 and 0.47) on the under-resolved fields, fails |
| C3 | 1, met | 184 rows at $N$ 96, 97: ring radius within 0.037; $L$ within 2.4 percent low to 9.6 percent high (radius 1) and 0.6 percent low to 5.4 percent high (radius 2); lines 12.126 (along $z$) and 20.720 (diagonal); each line's class right | 1.988, 0.992; $L$ 12.549, 6.286, 12.125, 20.720 | closure on nodes only: 32 rows miss closure; `class_of` of M5.62: I and K swapped on 32 rows; both fail |
| C4 | 1, met | one-matrix: $U_4$ = 0; two-matrix: $U_4$ equal to the loop over bond pairs to $10^{-16}$ | $U_4$ 0 and 4.356 at the plan's amplitude | centred stencil: $U_2 = U_4 = 0$ on both, fails |
| C5 | 2, met (D2) | seed $2.2 \times 10^{-7}$; degenerate nodes $2.8 \times 10^{-8}$; hard $5.4 \times 10^{-8}$ | bar $10^{-6}$ | pair rule removed: 1.90, fails |
| C6 | H48: 1, not met (D8); H72: 1, met (amendment 2) | H72 (ended ABNORMAL, B = 1): the end passes the repeat test ($\lvert \Delta E \rvert / E = 1.5 \times 10^{-13}$, centroid moved by $1.5 \times 10^{-5} h$); the state stopped after 200 iterations fails it ($E$ fell from 1512.947 to 1489.198, $1.6 \times 10^{-2}$ of itself) | (a) passes, (b) fails | none by the plan |
| C7 | 2, met (D3) | every word of § 5 reached on the core profile of fact 8 and on a Gaussian; A2 histories (1) HELD narrow, no label wide; (2) LOST, CLOSURE narrow, LOST, SLIP wide; thin ring: no label, then LOST, SLIP under both | the A2 histories ran at the go | "the last signal": changes 6 of 22 words, not the swap the plan names (D4); NOT READ counted as a loss: the kept loop reads LOST, CLOSURE; both fail |
| C7b | 1, met | closure 40 of 40 at true $1.5 h$ and $2.0 h$; narrow slip at the closure read 0 of 40 at both; thin K lines and the texture of radius 0.8: 96 slip signals, no closure | 40 of 40; 0 of 40; 96 | exemption only at top-closed ends: slip on 40 and 39 of 40, fails (plan time: 34 and 21) |
| C7c | 2, met (D7) | (a) narrow 0 of 40 on all eight sets, wide 39 or 40; (b) narrow 0 on all 36; (c) narrow = wide > 0 on every placement with every node lower-open; (d) narrow silent 40 of 40, thin K lines 96 and 97, texture 96 and 84, narrow = wide | the same numbers | narrow rule without the lower-open condition: the midway thin lines read narrow 0 (wide 96 to 383), fails |
| C8 | 2, met (D3) | lines and rings at true 0.75, 1.0, 1.25, 1.5, 2.0, 2.5 spacings read 0.67 to 0.78, 0.88 to 0.99, 1.13 to 1.22, 1.38 to 1.48, 1.88 to 1.94, 2.36 to 2.43 ($N$ 96, 97, 144); spread at most 0.12; monotone; 1.5 passes and 1.0 fails on every geometry; points ($N$ 97, constant frame) 0.58, 0.74, 1.02, 1.31, 1.76, 2.34; a point between nodes with a constant frame ($N$ 96, 144) reads no closure | 1.29 to 1.42 at 1.5; 0.78 to 0.94 at 1.0; points 1.125 at 1.5 | equal-volume radius: rings of radius 0.15 to 1.0 at true 0.77 read 1.58 to 2.12 and pass, fails |
| C9 | 1, met | identity (A1) to rounding at $N$ 24, 48; fixed-trace ring $E_{\mathrm{pin}} = 1.2 \times 10^{-28}$; held ring 0.224347 ($N$ 96), 0.223481 (97), equal to the closed form | 0.225494, 0.221090 (the plan's own ring) | pin on the mean gap: 0.505 on the fixed-trace ring; factor $\frac{1}{3}$ dropped: 9.000 times; both fail |

Two failing inputs failed in another way than the plan says:

- **C7, "the last signal".** The histories SLIP and CLOSURE each carry one kind of signal, so the rule leaves them unchanged. It changes the words of the histories UNRESOLVED, ORDER and A2 (2) with a thin ring (Gaussian) instead.
- **C7b, the exemption only at top-closed ends.** It reads a slip at 40 and 39 of 40 phases, against 34 and 21 at plan time.

P1 to P5 and history (3) of A2 were not run (D1).

### 3. The rows

The word is from § 5 with the narrow signal; the word under the wide signal is beside it. $k_q$, $k_u$, $k_b$ are given as iterations: the reads come every 10 iterations and at every stop. Every LOST row ended at the vacuum ($E$ below $10^{-9}$, B = 0).

| Row | End | Iteration, Gate, Last Stop | Word (Narrow) | Wide | $k_q$, $k_u$, $k_b$ | Deciding Numbers |
| --- | --- | --- | --- | --- | --- | --- |
| H48 | CONVERGED | 2056, $5.0 \times 10^{-7}$, relative reduction | LOST, SLIP | LOST, SLIP | 30, none, 230 | slip at 30: 75 signals (48 plaquettes, 22 J, 16 K, 10 I, all corners top-open) and 27 links, least margin 0.0002; $r_E$ ratio 0.94 |
| H72 | ABNORMAL | 1235, $2.1 \times 10^{-3}$, a restart with no iteration | no label | no label | none | **print:** B = 1 (0.99791), $E$ = 1489.198, no plaquette |
| H96 | SETTLED | 1482, $8.7 \times 10^{-4}$, relative reduction | HELD | HELD | none | B = 1 (0.99888, degree 1); $E$ = 1491.404 ($E_2$ 667.07, $E_4$ 824.33); repeat test passed ($\lvert \Delta E \rvert / E = 3.4 \times 10^{-13}$); no non-identity plaquette at any read |
| S150-48 | CONVERGED | 1583, $1.3 \times 10^{-6}$ | LOST, SLIP | LOST, SLIP | 20, 30, 180 | 6 ambiguous links at 20, B still 1; closure at 30 |
| S150-72 | CONVERGED | 1680, $6.6 \times 10^{-6}$ | LOST, ORDER NOT READ | the same | 50, 50, 350 | at 50: closure (10 top-closed nodes, 58 J or K plaquettes) and 18 narrow signals |
| S150-96 | CONVERGED | 1457, $3.4 \times 10^{-6}$ | LOST, ORDER NOT READ | the same | 60, 60, 250 | at 60: closure (5 nodes, 56 plaquettes) and 8 narrow signals (46 wide) |
| S300-48 | CONVERGED | 2008, $2.2 \times 10^{-6}$ | LOST, SLIP | LOST, SLIP | 40, none, 290 | 138 narrow signals at 40, no closure at any read; $r_E$ ratio 0.90 |
| S300-72 | CONVERGED | 2187, $3.4 \times 10^{-6}$ | LOST, ORDER NOT READ | the same | 70, 70, 460 | at 70: closure (4 nodes, 40 plaquettes) and 12 narrow signals |
| S300-96 | CONVERGED | 2368, $1.5 \times 10^{-6}$ | LOST, ORDER NOT READ | the same | 80, 80, 380 | at 80: closure (33 plaquettes) and 25 narrow signals |
| S300-144 | CONVERGED | 2785, $1.0 \times 10^{-6}$, projected gradient | LOST, CLOSURE | LOST, CLOSURE | 130, 120, 660 | closure first at 120 (18 top-closed nodes, 40 J or K plaquettes, no slip signal); $\rho_t$ = 0.142 = 1.70 spacings, at or above the gate of 1.25 |
| S500-48 | CONVERGED | 2784, $9.9 \times 10^{-7}$ | LOST, SLIP | LOST, SLIP | 40, none, 460 | 8 ambiguous links at 40; $r_E$ ratio 0.87 |
| S500-72 | CONVERGED | 2601, $3.8 \times 10^{-6}$ | LOST, ORDER NOT READ | the same | 100, 100, 430 | at 100: closure (5 plaquettes) and 134 narrow signals |
| S500-96 | CONVERGED | 3299, $9.4 \times 10^{-7}$ | LOST, SLIP | LOST, SLIP | 110, 120, 670 | 4 ambiguous links at 110 with no closure; closure at 120; $r_E$ ratio 0.79 |
| S500-144 | CONVERGED | 3313, $7.2 \times 10^{-7}$ | LOST, ORDER NOT READ | the same | 170, 170, 700 | at 170: closure (4 nodes, 40 plaquettes) and 27 narrow signals |
| S1000-48 | CONVERGED | 3745, $3.1 \times 10^{-6}$ | LOST, SLIP | LOST, SLIP | 70, none, 660 | 89 narrow signals at 70; $r_E$ ratio 0.79 |
| S1000-72 | CONVERGED | 3593, $7.5 \times 10^{-7}$ | LOST, SLIP | LOST, SLIP | 150, none, 600 | 35 ambiguous links at 150; $r_E$ ratio 0.73 |
| S1000-96 | ABNORMAL | 3446, $7.1 \times 10^{-3}$, relative reduction | no label | no label | none | **print:** B = 1 (0.99883), $E$ = 1483.163, $h_{\min}$ = 0.590 |
| S1000-144 | ABNORMAL | 3803, $9.8 \times 10^{-3}$, relative reduction | no label | no label | none | **print:** B = 1 (0.99950), $E$ = 1483.553, $h_{\min}$ = 0.590 |

Some points on the table:

- **No row was CUT or relaunched.** Every LOST word was given on a row that ended CONVERGED, but the LOST words do not use the end word (§ 5, test 3).
- **No LOST, SLIP row printed SHRANK, THEN SLIPPED.** Its $r_E$ ratio stayed at 0.73 or above.
- **No hard read broke the floor.** It held at every read with B = 1.
- **The closure set inside the core.** At $k_u$ the top-closed set of every row with a closure lay within $r_E$ of the energy centroid (the case the release post calls a ring core). Its loop radius was 0.20 to 0.60 and its count 4 to 68.
- **The robustness read.** At the thresholds of 0.05 it gave the same first closure read on every row. As coded it repeats the node threshold only, and every first closure read held at least 4 closure plaquettes, so it could not differ here: a print, not a check.
- **One closure at or above the gate, read at its onset.** On S300-144, the one LOST, CLOSURE word, $\rho_t$ at $k_u$ = 120 was 1.70 spacings, with $h_{\min}$ = 0.037, just under the threshold of 0.06. At the next reads it was 1.48 (130), 1.15 (140, below the gate of 1.25) and 1.38 (150): the half-gap set narrowed as the gap closed. The word is the one test 3d gives, which reads $\rho_t$ at $k_u$; control C8 set the gate on cores that are fully closed, not on a gap still dipping. On the other rows with a closure, $\rho_t$ at $k_u$ was 0.43 to 1.05 spacings ($N$ = 48 to 96) and 0.78 (S500-144), all below the gate. The design ratio of § 4 is 1.10 at K = 300, $N$ = 144. These are static losses on the lattice and no barrier.

**The hard rows against the references.** H96 ended at $E$ = 1491.404. The references beside it:

| Reference | Value |
| --- | --- |
| Ball of radius 6 | 1548.34 |
| Ball of radius $6 \sqrt 3$ | 1479.20 |
| The author's lattice value at half-width 6 | 1466.2 (capstone 5.1, their stencil) |
| The infinite-space radial solution | 1457.67 |

H72 (**print**) ended at 1489.198.

![The node plane nearest z = 0 at N = 144 and 96: the top gap, the lower gap and the energy density of the seed, of S300-144 at its first closure read and at its end (LOST, CLOSURE), of S1000-144 at its end (no label, a print) and of H96 at its end (HELD).](../plots/m5_64_sections.png)

![The histories of E, h_min and r_E at every read, per K and grid. Dashed lines are rows with no word (prints).](../plots/m5_64_histories.png)

![The loss histories of the 14 LOST rows: narrow and wide slip counts and the count of top-closed nodes plus closure plaquettes, with k_q, k_u and k_b marked.](../plots/m5_64_losses.png)

### 4. Branch words and the threshold

| K | Grids | Words | Branch Word |
| --- | --- | --- | --- |
| 150 | 72, 96 | LOST, ORDER NOT READ; LOST, ORDER NOT READ | NOT METASTABLE AT K |
| 300 | 96, 144 | LOST, ORDER NOT READ; LOST, CLOSURE | NOT METASTABLE AT K |
| 500 | 96, 144 | LOST, SLIP; LOST, ORDER NOT READ | NOT METASTABLE AT K |
| 1000 | 96, 144 | no label; no label | no label |

**The threshold.** No K reads METASTABLE, so no interval is reported. The task reports, in the plan's sentence, that no metastable B = 1 state was found at the K and grids of the plan and that no barrier is measured. By § 6, stage P has no print row and no reported row.

### 5. Scores

**The author's registered read.** OW64-1 is NOT SCORED, NOT RUN: it is read on the print rows of stage P, which did not run under this go and has no row under the branch words above.

**The drafter's expectations** (not blind, § 9):

| # | Expectation | Confidence | Read | Score |
| --- | --- | --- | --- | --- |
| XE1 | H48, H72, H96 read HELD with no non-identity plaquette | 85 percent | LOST, SLIP; no label; HELD | contradicted |
| XE2 | $E$ of H96 between 1440 and 1500 | 70 percent | 1491.404 | met |
| XE3 | NOT METASTABLE AT K = 150 | 80 percent | NOT METASTABLE AT K | met |
| XE4 | METASTABLE AT K = 500 and at K = 1000 | 65 percent | NOT METASTABLE AT K; no label | contradicted |
| XE5 | the rows below the threshold lose B by LOST, UNRESOLVED CLOSURE rather than LOST, SLIP at $N$ = 96 | 50 percent | S150-96, S300-96: LOST, ORDER NOT READ; S500-96: LOST, SLIP | contradicted |

For XE1, the word HELD of H96 rests on amendment 2; under the plan as frozen at the go it reads no label, and XE1 is contradicted either way. For XE5, no threshold interval exists, so the rows read are the rows at $N$ = 96 of every K that reads NOT METASTABLE (the plan's reading). XE6 to XE9 belong to stage P and are not scored.

### 6. Deviations

| # | Sentence Concerned | What Was Done |
| --- | --- | --- |
| D1 | § 7, the order of the controls | Under the go for stage S alone, the controls P1, P2, P3, P4, P5 and history (3) of amendment A2 were not run; they run before any path row under a go that covers stage P. |
| D2 | C5, "against the mean of the one-sided differences" | Try 1 compared with a fourth-order central difference. At a degenerate pair that difference carries an error of order $\epsilon$ from a term $t \lvert t \rvert$, and the worst read was $7.7 \times 10^{-3}$. This was a defect of the control script. Try 2 takes each one-sided derivative by a third-order one-sided difference and compares with their mean; it was met. |
| D3 | § 3 (g), "$p' \notin \Sigma$" | The reader of try 1 counted $p'$ only inside the local cube, so a line leaving the cube at a corner read 0.375 spacings high (C8 try 1 not met). This was a defect of the reader, fixed so that every point outside the cube counts as outside $\Sigma$. C8 and C7 (whose words read $\rho_t$) were rerun on the fixed reader, before any row. |
| D4 | C7, failing input "SLIP and CLOSURE swap" | The failing input fails the control in another way than the plan says (section 2 above). |
| D5 | § 3 (c), "B = 1 if the Hopf read is 1 and the degree, where read, is 1" | Where the degree is read and disagrees with the Hopf read, or its two points disagree, B reads NOT READ (the stricter reading). This did not occur on any row. |
| D6 | A2 (4), "the slip words under both" | History (1) with a thin ring keeps B = 1 with a slip signal at its end, for which the word table gives no label (test 5). That was taken as its expected word. |
| D7 | C7c (d), "on (d) the counts of C7b" | Try 1 scored (d) by the whole known answer of C7b at both grids, closure on every phase included. At $N$ = 97 one ring birth of 40 at $1.5 h$ read no closure; C7b itself is stated at $N$ = 96, where it read 40 of 40. Try 2 scored (d) by C7b's slip counts, the signal C7c controls, and printed the closure count. Under the other reading C7c is not met at $N$ = 97 by that one phase. |
| D8 | C6, "the end of H48 and its state stopped after 200 iterations" | H48 lost B and ended CONVERGED at the vacuum. There the energy clause of the repeat test compares two energies near zero, and the end failed it ($\lvert \Delta E \rvert / E = 0.85$), so C6 was not met at its first try on H48. Tries 2 and 3 on H48 were not run, because the input is deterministic and no defect of the script was found. Amendment 2 then set C6 on the first hard row, in the order H72, H96, whose end reads B = 1. That row is H72, which ended ABNORMAL; it was taken by that rule and not by its end word. C6 was met there at its first try. The record of the amendment: it was written at 22:20 UTC on 2026-12-02 and committed at 22:25 UTC. The end file of H72 is stamped 22:23 UTC, two minutes before the commit. When the amendment was written and committed, the end of H48 was the only end that had been read. Its paragraph "What was known when this was written" is true as of 22:20 UTC. The iterations the amendment gives for H72 and H96 (1110 and 470) were read at 22:20:33 UTC. For amendment 2, the C6 runner of `m5_64_static.py` gained an argument naming the source row; nothing else of it changed. |
| D9 | A2, control C7c: "new; before any row, with C7b" | C7c was not met at its first try, which ended at 22:04 UTC. The 18 rows were queued and the first of them started at 22:06 UTC, while the second try ran; it was met at 22:19 UTC. The rows therefore started before C7c was met. Between the two tries only the scoring of part (d) changed (D7); the reader `m5_64_reads.py` was last changed at 21:57 UTC, before the first try and before any row, so every row was read by the reader that the second try controlled. No word depends on that order. |

### 7. What this does not show

**These are the plan's limits, repeated.**

- One action, with the plan's choices of § 2: one K for both gaps, the mean pin, the mirror-averaged stencil, the six components of $M$ and no regulator.
- One seed, the smooth texture; no line knot.
- One box of half-width 6, with held faces.
- K from 150 to 1000 and grids from 48 to 144 only.
- **The losses describe the lattice rows, not how a resolved texture unwinds.** By § 4 no K expected to hold the branch reaches the core gate on these grids. The one $\rho_t$ at or above the gate (S300-144, 1.70 spacings) was read at the onset of the closure and fell below the gate two reads later (§ 3).
- **K = 1000 has no word.** Both of its rows ended ABNORMAL with B reading 1. Their energies and reads are prints, and nothing here says whether a metastable branch exists at that K. Their stops are stops of the minimizer at the floor of the energy's precision with a gradient above the bar of the gate; no repeat test ran on them, since it runs only in the band.
- **H96 is HELD on the frozen spectrum, which cannot close a gap.** It measures no barrier. Its word rests on amendment 2, which was written after the control of the end rule had failed on H48 and moved that control's input, where § 13 asks for the conservative option after the go: under the plan as frozen at the go H96 reads no label. The control as run passed on an end outside the band (H72, ABNORMAL).
- **The words NOT METASTABLE say that this descent, from this seed, lost B.** On every LOST row the first signal came between iterations 20 and 170 of a quasi-Newton descent started from the kit's seed, far from a relaxed state (the hard rows that kept B needed more than 1200 iterations to stop). The words are the plan's words for these rows. They do not show that the lattice functional has no local minimum with B = 1 at those K: a descent started from a relaxed state would test that, and no such start is in the plan.
- **A point closure between nodes can be missed.** By control C8 a point closure between nodes with a constant frame reads no closure at $N$ = 96 and 144, and every grid of the rows is even, so the centre of the seed sits between nodes.
- **No path was computed.** No action, no $\Delta E$, no closure sheet, no duration or area, and no read of OW64-1. Every action of the plan would be an upper bound on a least action over paths, and none exists here.
- **No number here bounds a decay or a rate.** A classical unwinding without a lepton "is not a decay" (the author, 2026-12-01).
- The floor of capstone 5.1 is not tested.
- No number in physical units.

**Not computed.** A reported barrier of the model; stage P (the paths, P1 to P5, the print rows); rows at $N$ = 192 and above; the line knot; the sextic $c_6 (B^0)^2$ and the floor test; the quaternion field of the kit with its regulator and log gaps; separate K for the two gaps; K outside 150 to 1000; other boxes and faces; any dynamics; any number in physical units; any cell of the scorecard.

### 8. The local arrays and how to regenerate them

Every heavy array is kept local in `research/checkpoints/m5_64/s/` (ignored by git). The summary JSON [`m5_64_stage_s.json`](../data/m5_64_stage_s.json) and the three plots are tracked. Commands run from `research/scripts/` with the conda environment's Python and `-I`. Every run is deterministic: seeded generators 6401 and 6402, and one thread.

| Array | Command |
| --- | --- |
| `rows/<ROW>/cont/end.npz`, `stop.npz`, `snap_first_*.npz`, `history.jsonl`, and `rows/<ROW>.end.json` (`repeat/` for H96) | `python -I m5_64_static.py --row <ROW> --deadline <EPOCH>` for each of the 18 rows (`--list` prints them) |
| `controls/c6/` (H48), `controls/c6_H72_try1/` | `python -I m5_64_static.py --c6 --deadline <EPOCH>` and `python -I m5_64_static.py --c6 --c6-row H72 --c6-tag _H72_try1 --deadline <EPOCH>` |
| `controls/R_try1.json`, `refs/line_core_K*.npz` | `python -I m5_64_refs.py --selftest-r --out <FILE>` |
| The reader controls | `python -I m5_64_reads.py --selftest C1,C1b,C2,C3,C7,C7b,C7c,C8 --out <FILE>` |
| C4, C5, C9 | `python -I m5_64_static.py --selftest C4,C5,C9 --out <FILE>` |
| Summary JSON and plots | `python -I m5_64_report.py` |

## TASK REVIEW OF STAGE S (2026-12-02; approved 2026-12-03)

**Task Duration:** 06:01 (from the go at 16:29 to the review at 22:30, local time of 2026-12-02)
**Usage Cap Triggered:** NO

**Results.**

| K Or Row | Outcome | Word |
| --- | --- | --- |
| K = 150, 300, 500 | ✅ B lost on the two finest grids of each | NOT METASTABLE AT K |
| K = 1000 | 🔶 B = 1 at $N$ = 96 and 144, $E$ near 1483, both rows stopped above the gate | no label (prints) |
| H48 | ✅ B lost by a slip | LOST, SLIP |
| H72 | 🔶 B = 1, $E$ = 1489.20, stopped above the gate | no label (print) |
| H96 | ✅ B = 1, $E$ = 1491.40 | HELD (rests on amendment 2) |

No K read METASTABLE: by § 5 no metastable B = 1 state was found at the K and grids of the plan, no barrier is measured, and the path stage has no row. The controls of the stage were met (the five path controls were not run under a go for stage S alone). A recomputation in a fresh context reproduced all 18 words, the branch words and every control verdict (no blocker, no major, five minor corrections). An adversarial audit in a fresh context found two blockers of wording and record (a control met after the rows had started, now D9; a sentence on the closure cores), three majors of caveat and four minors; all were folded and no word changed. The audit ran on the same model as the writer of the record; the recomputation on another.

**Issues / blockers.** (1) The end words of the four rows that kept B = 1 were set by where the minimizer stopped at the floor of the energy's precision (family: artifact read as result). (2) The words NOT METASTABLE say that this descent from this seed lost B; every loss began within the first 170 iterations, and no row started from a relaxed state. (3) The word HELD of H96 rests on amendment 2, written during the run; under the plan as frozen at the go it reads no label. (4) The one closure at or above the core gate was read at its onset and fell below the gate two reads later.

**Deviations from plan.** D1 to D9 of the findings. The three that bear on the reading: the path controls not run (D1); the control of the end rule moved by amendment 2 after its first try failed on H48 (D8); control C7c met after the rows had started, on an unchanged reader (D9).

**Action needed.** A results post to the author with three points: the words of the stage and their limits; the identity that keeps the registered read OW64-1 from discriminating on this action; two prints proposed before any further stage (descents from a relaxed B = 1 state at K below 1000, and the repeat test on the two ends at K = 1000). Any such print needs a dated amendment and its own go.

**Scope.** The result licenses statements about 18 lattice rows of one action, one seed and one box under one minimizer; it licenses no statement about a barrier, a path, a decay, or the existence of a metastable branch at any K.

**Findings.** On the grids and K of the plan no row with soft gaps kept B = 1 with a word: at K = 150 to 500 the texture lost B early in the descent, and at K = 1000 it kept B = 1 on the two finest grids but stopped above the convergence gate. No barrier is measured. The result is limited by the stops of the minimizer and by a seed far from a relaxed state.

**Research docs created / updated.** This document (amendment 2, the findings of stage S, this review); scripts [`m5_64_energy.py`](../scripts/m5_64_energy.py), [`m5_64_reads.py`](../scripts/m5_64_reads.py), [`m5_64_refs.py`](../scripts/m5_64_refs.py), [`m5_64_static.py`](../scripts/m5_64_static.py), [`m5_64_report.py`](../scripts/m5_64_report.py); summary [`m5_64_stage_s.json`](../data/m5_64_stage_s.json); plots [`m5_64_histories.png`](../plots/m5_64_histories.png) (the key plot), [`m5_64_sections.png`](../plots/m5_64_sections.png), [`m5_64_losses.png`](../plots/m5_64_losses.png); the [roadmap](../m5_roadmap.md).

## The author's answer of 2026-12-03: the registered read withdrawn, both prints taken, a prediction on the budget

The author answered the results post of stage S on 2026-12-03 at 13:57 UTC ([discussioncomment-20109839](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20109839); [thread record](m5_32_convo.md)): "Thank you, this is a clean record, and the deviations are disclosed exactly as they should be." Nothing of the post was checked on OpenWave when this section was written beyond what the sections above already hold (evidence, not resolution). The rules of the plan change only through a dated amendment.

| Point | The Author's Words | What It Changes |
| --- | --- | --- |
| The registered read OW64-1 | "Section 2 is correct, and it corrects me."; the read "is \"met\" on any converged path, by identity. I withdraw it; \"not scored, not run\" is the right record." | OW64-1 is withdrawn by its author. Amendment 1's rules for it (A3) have no row left to act on; the record of stage S stands |
| The premise of 2026-12-02 | the kit "has no pin on a mean gap"; the premise "does not apply to your action. What it lacks is the sextic, and without it the closing core shrinks toward the spacing, as you say." | the reading of amendment 1 (A1) is confirmed by the author. A capstone 5.3 is named in passing; it was not linked and not read |
| Print (a) and print (b) | "Yes to both prints, and the start is right" | the repeat test on the two ends at K = 1000, and the continuation from K = 1000 to 500 to 300 at $N$ = 96 and 144, under a dated amendment |
| The end rule of the prints | "state the bar relative to the stiffness, e.g. gradient norm divided by" $\sqrt{K}$ "(or the relative energy change per 100 iterations below" $10^{-7}$ "), fixed before the rows run" | two examples, not one rule: the amendment fixes one bar with its basis before any print row, and says which rows it is not blind to (the two ends at K = 1000 were known) |
| The read of a path | "The budget by term is the right read, and with it one registered prediction (conditional, from 5.2's scaling without the sextic)": at the first closure the K term of the top gap carries the barrier, "not the gradient terms"; and the closing core radius scales as $K^{-1/4}$, a ratio of 0.84 from K = 500 to 1000, read "only where the core is at least one spacing; otherwise record it as lattice-limited" | a prediction in two parts on rows of the path stage. The amendment has to fix what "carries" means in numbers, check at plan time that each part can return either word on this action, and state that the ratio 0.84 equals the plan-time ratio of the line cores of fact 8 (0.0682 over 0.0812), so that part is not blind |
| Which path rows | "Run the path rows only where the prints of question 1 show a held state at both" grids, "with the budget printed. If no" K "holds from the continuation start, stop stage S there; that is itself a result, and M5.66 (with the sextic) becomes the next stage." | the print rows of § 6 run only at a K whose prints hold at $N$ = 96 and 144; with none, the task ends at its static stage |
| The frozen-spectrum energies | the differences of 1.7 and 0.75 percent are "within what different stencils and end rules give"; "I would not trace it now." | none |

**On the identity of M5.66.** "Your M5.66 identity checks." The author adds a consequence, recorded in [M5.66](m5_66_task_details.md): on a frozen spectrum the sextic on the full strain vanishes where a gap closes, "So M5.66 should run on the soft rows."

## PLAN AMENDMENT 3 (2026-12-03; frozen before the print rows)

This amendment folds the author's answer of 2026-12-03 (the section above; archived verbatim in [`../archive/d186/`](../archive/d186/)). It fixes the print rows the author took (a stage S2), their end rule and words, the rule for which path rows run, and the registered prediction OW64-2; it replaces the sentences listed in § VI and adds rules; every other sentence of §§ 1 to 13 and of amendments 1 and 2 stands, and the record of stage S stands as written. **Not blind:** it was written after the whole of stage S (its findings, its summary JSON, the 18 end files and read histories, the stored end fields and snapshots). **Plan-time probes:** the energy and gradient of equation (1), through the task's code, on the stored end fields and snapshots of stage S and on synthetic edits of them; arithmetic on the read histories; a one-dimensional solve of equation (5). No relaxation, descent or path search ran on a three-dimensional grid, and no repeat test ran. The amendment was audited once in a fresh context with a neutral brief and its own code (no blocker, one major and eleven minor findings, all folded; the folds were not audited again).

### I. The end rule of the print rows, set against the stiffness

**What a gate on the gradient means here.** Near a stationary state, with $G_{n,c} = (\partial E / \partial m_{n,c}) / h^3$ the gradient density of component $c$ at node $n$ and $\kappa$ the second derivative of the energy density along it, a residual $G$ means a displacement $G / \kappa$ from the stationary state and an energy above it of $\frac{1}{2} h^3 G^2 / \kappa$ per node. In the eigenframe of a node the six components of $M$ split into two gap directions, the trace and three rotations, with these diagonal stiffnesses:

```math
\kappa_L = \frac{12 c_2}{h^2} , \qquad H_\lambda = \kappa_L \mathbf{1} + \frac{8 K}{s_{12}^2} a a^{\mathsf T} + \frac{8 K}{s_{23}^2} b b^{\mathsf T} + \frac{2 w}{9} u u^{\mathsf T} , \qquad a = (1, -1, 0) , \ b = (0, 1, -1) , \ u = (1, 1, 1) \qquad (6)
```

$\kappa_L$ is the quadratic gradient term's (each component enters six bonds); $H_\lambda$ acts on the three eigenvalue components, where the K term adds $8K / s^2$ per gap at the vacuum gap; a rotation sees $\kappa_L$ alone, since $W$ depends on the eigenvalues only and is stationary at the vacuum spectrum. The quartic term's diagonal is left out (it would raise $\kappa$ and lower the estimate below). On the print rows' grids the gap directions are about 9 to 134 times stiffer than a rotation ($\kappa_L$ = 752 at $N$ = 96 and 1704 at 144; $16 K / s_{12}^2$ = 13333 at K = 300 and 44444 at 1000; $16 K / s_{23}^2$ = 30000 and 100000, along unit vectors). **The bar $10^{-3}$ of § 5 is a bar on $\max \lvert G \rvert$ set against no stiffness:** at one value it allows displacements and energies that differ by these factors between directions. The author's first example, $G / \sqrt{K}$, is the square root of the energy per node for the gap directions only; K stiffens no rotation and not the trace, and the frozen spectrum has no K.

**The rule (one).** The rest measure of a state is the diagonal estimate of the energy above the nearby stationary state:

```math
\varepsilon = \frac{h^3}{2} \sum_n \Big[ d_n^{\mathsf T} H_\lambda^{-1} d_n + \frac{\lVert \omega_n \rVert^2}{\kappa_L} \Big] \qquad (7)
```

with $d_n$ the diagonal of the gradient density (as a symmetric matrix) in the node's eigenframe and $\omega_n$ its three off-diagonal entries times $\sqrt 2$. **A print row's continuation ends AT REST if it ended at a stop other than the cap with $\varepsilon \le 10^{-10} \max(\lvert E \rvert, 1)$, NOT AT REST if it ended at a stop above that bar**, CAPPED and CUT as in § 5. The continuation itself (L-BFGS-B, the restarts while $G \gt 10^{-5}$, at most three, a restart with no iteration ending it) is unchanged; $G$ is printed. At K = 1000, $N$ = 96 the bar is $1.5 \times 10^{-7}$: a residual on one node then means a displacement below $6 \times 10^{-5}$ in a gap component or $5 \times 10^{-4}$ in a rotation, and spread over the texture (a volume of about 30) below $10^{-6}$ and $4 \times 10^{-6}$.

**The candidates read on stage S** (plan time; the four ends that kept B = 1, then states that still move):

| State | $G$ | $G / \sqrt{K}$ | $\varepsilon / \lvert E \rvert$ |
| --- | --- | --- | --- |
| S1000-96, end | $7.1 \times 10^{-3}$ | $2.2 \times 10^{-4}$ | $8.5 \times 10^{-13}$ |
| S1000-144, end | $9.8 \times 10^{-3}$ | $3.1 \times 10^{-4}$ | $4.1 \times 10^{-13}$ |
| H72, end (rotations only) | $2.1 \times 10^{-3}$ | no K | $3.8 \times 10^{-13}$ |
| H96, end (rotations only) | $8.7 \times 10^{-4}$ | no K | $1.3 \times 10^{-13}$ |
| S1000-96, -144 ends shifted by one node along $x$ | 6.0, 9.0 | 0.19, 0.29 | $1.1 \times 10^{-4}$, $7.1 \times 10^{-5}$ |
| the same ends moved $10^{-3}$ of the way to that shift | 3.7, 1.7 | 0.12, 0.053 | $4.6 \times 10^{-7}$, $8.8 \times 10^{-8}$ |
| H72 after 200 iterations (control C6) | 58 | no K | $1.0 \times 10^{-3}$ |
| first slip or closure snapshots (S500-96, S500-144, S300-144, S1000-48, S1000-72) | 840 to 16000 | 27 to 920 | 0.05 to 0.22 |

The author's second example, a relative energy change per 100 iterations below $10^{-7}$, was read on all 18 histories (energies every 10 iterations). On the 14 rows that lost B no window before $k_b$ fell below 0.06. On the four rows that kept B = 1 it was first met at iterations 710 (H72), 830 (H96), 2160 (S1000-96) and 2380 (S1000-144); after that the energy still fell, in total, by $5.2 \times 10^{-9}$, $1.1 \times 10^{-8}$, $1.1 \times 10^{-7}$ and $1.7 \times 10^{-7}$ of itself and $r_E$ moved by $1.1 \times 10^{-4}$ to $1.2 \times 10^{-3}$ before the stop, which on the two soft rows came about 1300 and 1400 iterations later. It is met long before the state stops moving at the printed digits, and a tighter energy bar is met only at the floor of the energy's precision (the last windows read $1.5$ to $2.5 \times 10^{-11}$), which is where the minimizer stops in any case. It is not taken. $G / \sqrt{K}$ separates the states of the table too, but weighs a rotation as if K stiffened it; $\varepsilon$ is that measure written per direction. **The basis of the bar** (the plan's choice): $10^{-10}$ is about 100 times the largest end read ($8.5 \times 10^{-13}$) and 10 times below the repeat test's energy bound, so a state passing it holds less estimated energy than the repeat test resolves.

**Not blind.** The rule and its bar were fixed after these four ends were read, and all four meet it; under it H72 and H96 read alike, where § 5 split them by the side of $10^{-3}$ their stops fell on. Nothing of this changes a word of stage S.

**The repeat test is kept, beside the rule.** The audit of stage S found that the repeat test passes any state stuck at the floor of the energy's precision: it shows no creep, not a met gradient gate. The rest measure shows the gradient; it cannot see a saddle ($\varepsilon = 0$ there) and it underestimates soft modes: on the ends shifted by one node the true excess was 0.632 and 0.419 against $\varepsilon$ = 0.158 and 0.105 (a factor 4). A saddle or a soft creep can lower the energy in the repeat test's second continuation by more than $10^{-9}$ of itself; it is not shown that a weakly unstable direction is left within 2000 iterations from a perturbation of $10^{-4}$, so HOLDS does not exclude a saddle. HOLDS needs both: the rest measure at the end and the repeat test of § 5 (as amended by A2) unchanged. On the two ends of print (a) the rest measure is known in advance (met), so their word is decided by the repeat test alone; and the failing inputs of C10 are synthetic edits, since no stop of the minimizer at the floor of the energy's precision has been seen to fail the rest measure.

**Control C10, the end rule** (new; before any print row; three tries as in § 7). (a) Inputs that pass: the stored ends of S1000-96 and S1000-144 (plan time $8.5 \times 10^{-13}$, $4.1 \times 10^{-13}$). (b) Inputs that must fail: the same ends with the interior shifted by one node along $x$ (each interior node at index $i \ge 2$ takes the value of node $i - 1$), and moved $10^{-3}$ of the way to that shift (plan time: the table). (c) The estimate against what it estimates: on each end plus the repeat test's perturbation ($10^{-4}$, generator 6402), $\varepsilon$ over the energy excess between 0.8 and 1.25 (plan time 1.05 and 1.12). The input that fails it: the K terms dropped from $H_\lambda$ (plan time ratios 128 and 55). Its inputs of (a) are the ends print (a) reads: C10 checks the instrument, not those rows.

### II. The print rows (stage S2)

| Row | Print | K | N | Start | Iteration Cap |
| --- | --- | --- | --- | --- | --- |
| PA1000-96, PA1000-144 | (a) | 1000 | 96, 144 | the stored end of S1000-N; no descent: the rest measure and the repeat test only | the repeat test's 2000 |
| PB500-96, PB500-144 | (b) | 500 | 96, 144 | the stored end of S1000-N plus $10^{-4}$ times a standard normal field on every interior component (generator seeded 6406) | 10000 at 96, 15000 at 144 |
| PB300-96, PB300-144 | (b) | 300 | 96, 144 | the end of PB500-N plus the same (generator seeded 6407); only if PB500-N reads HOLDS | the same |

**The start.** The author: "the start is right" (the end at the next higher K on the same grid). A descent from a state with an exact symmetry keeps it, and no rule of the plan reads the symmetry of a stored end, so the start takes a seeded perturbation: the repeat test's amplitude, twelve orders above rounding and below the printed digit of $h_{\min}$; it adds 1.64 and 1.77 to the energy of the K = 1000 ends at K = 1000 (0.86 and 0.98 when the same start is evaluated at K = 500, the K of the PB500 rows; plan time and the audit), about 0.1 percent. The PB500 rows run whatever print (a) reads: their start is the stage S end, which reads B = 1. **A PB300 row whose PB500 row on its grid does not read HOLDS is not run and reads NOT RUN, START NOT HELD** (a LOST start, or a B = 1 end that is not at rest or failed the repeat test). This gate is the plan's choice: the author's sentence "If no K holds from the continuation start, stop stage S there" concerns what follows the prints, not the order of the print rows.

**Reads and mechanics.** As stage S: § 3 (b) to (h) every 10 iterations and at every stop, the narrow slip signal of record and the wide one printed, `run_cont` unchanged, the end word of § I. The repeat test runs on every end that is AT REST and reads B = 1.

**The word of a print row**, by the first test that holds:

| Test | Condition | Word |
| --- | --- | --- |
| 1 | cut before its end | CUT |
| 2 | not run by the rule above | NOT RUN, START NOT HELD |
| 3 | tests 2 and 3 of § 5 (as amended by A2), on the row's own history from its start | B NOT READ AT END, or the LOST word, unchanged |
| 4 | B = 1 at the end, AT REST, no narrow slip signal and no top-gap closure at the end, the repeat test passed | HOLDS |
| 5 | any other case | no label; printed: the end word, $\varepsilon$, $G$, the repeat test's clauses, the last B read |

**HOLDS AT K** if both grids read HOLDS; otherwise no label, the two row words printed. A print word gives no word to § 5's table; the record of stage S stands (K = 1000 no label, H96 HELD under amendment 2). HOLDS says that a lattice state with B = 1 is at rest by § I and returns under the repeat test, from this start, with closing cores below the gate; it is not METASTABLE AT K and not a branch of the model.

**What print (a) reads at plan time.** Both stored ends are AT REST under § I (above), read B = 1 with no plaquette at any read of stage S: their word is HOLDS if the repeat test passes and no label if it fails, and that test did not run at plan time. A K = 1000 that reads HOLDS AT K counts for ruling 3 of the author, whose "prints of question 1" include print (a).

### III. Which path rows run

The author's ruling 3: "Run the path rows only where the prints of question 1 show a held state at both $N = 96$ and $144$, with the budget printed. If no $K$ holds from the continuation start, stop stage S there; that is itself a result, and M5.66 (with the sextic) becomes the next stage." **Print path rows run at every K reading HOLDS AT K, two rows per K ($N$ = 96 and 144), queued from the lowest such K upward**, image 0 the end of that K's print row on that grid (for K = 1000 the stored end that print (a) read). This is the ruling as written. The cap of two print rows of § 6 is lifted: part b of OW64-2 needs path rows at two K, and the reads of stage S do not let the design table rule it out in advance (§ IV). The go of the path stage fixes its wall cap, and the cut order removes the rows of the highest K first, so the lowest K that holds is read first. **If no K reads HOLDS AT K, no path row runs and the task ends at its static stage;** M5.66 is the next stage by the author's words. Reported rows: none, unchanged. The path stage needs its own go, and P1 to P5, C9 and history (3) of A2 run before its rows (D1).

**One repair of § 6 (c).** The perturbation that starts method 2 is $10^{-5}$ per interior component of each interior image, not $10^{-3}$. Plan time: $10^{-4}$ added 1.64 and 1.77 to an image at K = 1000; the energy goes as the square of the amplitude, so $10^{-3}$ would put about 170 in every image before the lowering starts, while $10^{-5}$ puts 0.016 and 0.018, still far above rounding.

### IV. The author's prediction OW64-2, and OW64-1 withdrawn

The author, 2026-12-03, "one registered prediction (conditional, from 5.2's scaling without the sextic): at the first closure the top-gap $K$ term carries the barrier, not the gradient terms; and the closing core radius scales as $K^{-1/4}$ (ratio $0.84$ from $K = 500$ to $1000$). Since your cores are already below one spacing, read the ratio only where the core is at least one spacing; otherwise record it as lattice-limited." Both parts are read on path rows only.

**Part a, the budget.** On image $k$ of the final path of each method, $\Delta_t(k) = E_t(k) - E_t(0)$ for the five terms of equation (1) as the code returns them ($U_2$, $U_4$, $W_{12}$, $W_{23}$, $W_{\mathrm{pin}}$), summing to $E(k) - E_0$; read at $k_u$ (the read that gets the word) and at the highest image (printed). Two readings of "carries": (i) $\Delta_{W_{12}} \gt \Delta_{U_2} + \Delta_{U_4}$; (ii) $\Delta_{W_{12}} \gt \max(\Delta_{U_2}, \Delta_{U_4})$. One word per method and path row:

| Test | Condition | Word |
| --- | --- | --- |
| 1 | no path row, or the method CUT | NOT SCORED, NOT RUN |
| 2 | the method's path word (§ 6 (f), narrow) is not GAP CLOSURE, PRINT or UNRESOLVED CLOSURE, PRINT | NOT SCORED |
| 3 | $E(k_u) - E_0 \lt 0.2$ (ten times the energy the amended perturbation of § III puts in an image) | NOT SCORED, BARRIER BELOW FLOOR |
| 4 | the five changes do not sum to $E(k_u) - E_0$ within $10^{-10}$ of it | no label, SCRIPT FAULT |
| 5 | (i) and (ii) | MET |
| 6 | neither | NOT MET |
| 7 | one of them | no label, READINGS DISAGREE |

**What the read can return on this action (plan time).** (1) A relaxed straight line core (equation (5)): under $r \to \lambda r$ the quartic term scales as $\lambda^{-2}$, the K and pin terms as $\lambda^2$, and the quadratic term is invariant except at the outer radius, where $g^2 / 2r^2$ gives $-\pi c_2 g(R)^2$; stationarity at $\lambda = 1$ gives, per unit length,

```math
E_W - E_4 = \frac{\pi}{2} c_2 s_{12}^2 = 0.56549 \qquad (8)
```

($E_W$ the K and pin terms). The one-dimensional solve read 0.56550 to 0.56611 at K = 300, 500, 1000, outer radius 1.5 and 3, 3000 and 6000 cells, with $r_{1/2}$ = 0.0923, 0.0812, 0.0682 as fact 8; at K = 1000, radius 3: $E_2$ = 4.62, $E_4$ = 25.01, $E_W$ = 25.57. Identity (8) gives $E_W \gt E_4$ and the solve gives $E_W \gt E_2$ (14.1 to 25.6 against 3.5 to 4.6), so (ii) holds on a resolved line, and (i) fails wherever $E_2 \gt \pi c_2 s_{12}^2 / 2$ (3.49 to 4.62 here): a resolved line reads READINGS DISAGREE, fixed in advance. (2) A point closure in a frame that barely turns, a cone of radius $a$ at held $\lambda_2$, $\lambda_3$: in the continuum $\Delta_{W_{12}} / \Delta_{U_2} \approx 0.64 \ K a^2$, which vanishes with $a$ (a point closure at fixed frame costs nothing in the continuum). Through the task's code, on edits of the stored ends about 4.6 from their centre along $x$, $\Delta_{W_{12}}$ over $\Delta_{U_2} + \Delta_{U_4}$ at $a = h$: 6.6 (K = 1000, $N$ = 96), 2.9 (1000, 144), 0.86 (the end of S1000-144 evaluated at K = 300), with $\Delta_{U_4}$ below 0.04; along $y$ and $z$ the audit of this amendment read 3.0 to 4.2, 1.3 to 1.8 and 0.39 to 0.54, with $\Delta_{U_4}$ up to 0.39. MET at K = 1000 and NOT MET at K = 300, $N$ = 144 in every direction (there reading (ii) fails by 2 percent along $x$). (3) The same edit at the least gap inside the texture's core, where the frame turns (not relaxed): at $a = h$ the quartic change dominates (4.1 to 5.9 against $\Delta_{W_{12}}$ = 0.59 to 2.0) and the word is NOT MET; at $a = 3h$, $N$ = 96, $\Delta_{W_{12}}$ dominates (54.6 against 3.9). **So either word can be returned, but which one is set by the closing core's size against the spacing and by whether it is a point or a line, and on the print rows the design radii are below the gate (§ 4).** The word is reported with the closure's geometry at $k_u$ (§ 6 (e)) and $\rho_t$, and it is not counted as evidence for or against capstone 5.2. A first closure is read at its onset, not on a relaxed core (S300-144: $\rho_t$ of 1.70, 1.48, 1.15, 1.38 spacings at four successive reads), so case (1) applies only once the core has closed.

**Part b, the core radius.** The read is $\rho_t$ at $k_u$ (§ 3 (g)) in spacings, on the final path of each method; beside it, $\rho_t$ at the image of least $h_{\min}$ within the closure interval before the exit. "At least one spacing" is read as $\rho_t \ge 1.0 h$, a radius (the plan's reading: "your cores are already below one spacing" holds for the design half-gap radii, 0.54 to 0.97 spacings at K = 500 and 1000, and not for diameters); by C8 a read of $1.0 h$ needs a true half-gap radius of about 1.01 to 1.12 spacings on a line or a ring, and about 1.23 on a point core. One word per method, grid and pair of K with path rows (the author's pair is 500 and 1000; any other pair is read against $(K_1 / K_2)^{1/4}$ and printed), by the first test that holds: NOT SCORED, NOT RUN (no path row); NOT SCORED, ONE K (path rows at one K only); NOT SCORED (the path word of either row is not GAP CLOSURE, PRINT or UNRESOLVED CLOSURE, PRINT); LATTICE-LIMITED (either read is below $1.0 h$); NOT RESOLVED, POINT CORE (either closed set at $k_u$ is a point by § 6 (e), which C8 reads lower and by its frame); then by the band of C8 for lines and rings, which puts the true radius between the read minus $0.05 h$ and the read plus $0.25 h$: with $[\rho^-, \rho^+]$ that interval in lattice units at each K, the ratio lies in $[\rho^-_{K_2} / \rho^+_{K_1}, \ \rho^+_{K_2} / \rho^-_{K_1}]$ for $K_2 \gt K_1$; MET if that band holds the predicted ratio and not 1, NOT MET if it does not hold the predicted ratio, NOT RESOLVED if it holds both the predicted ratio and 1 (no scaling). Every path row prints its read, with LATTICE-LIMITED where it is below $1.0 h$. **What can be said in advance:** by the design table of § 4 a half-gap radius of one spacing or more is reached only at K = 300, $N$ = 144 (1.10); K = 500 reads 0.64 and 0.97, K = 1000 0.54 and 0.81. But the reads of stage S ran above their design values at the onset of a closure (1.70 against 1.10 on S300-144), so the design table does not decide the word. A band of $0.3 h$ on reads near one spacing is wide against the 16 percent that separate 0.84 from 1: NOT RESOLVED is the likely word wherever both reads pass $1.0 h$, and the plan says so before the run. **Not blind:** 0.84 is $2^{-1/4}$ = 0.8409, and fact 8 gives 0.0682 over 0.0812 = 0.840 (0.8401 in the solve above; from K = 300 to 500, 0.880 against $(3/5)^{1/4}$ = 0.880).

**OW64-1 is withdrawn** by its author ("I withdraw it; "not scored, not run" is the right record"). Of A3 of amendment 1 there remain the prints: $E_{\mathrm{pin}}$ at $k_u$, both ratios and the reference ratios, the trace sector, and the budget rows of § 6 (e), printed on every path row with no word; C9 stays, guarding those prints. XE9 is withdrawn (it scored OW64-1 only). **§ 8 becomes:** OW64-1 withdrawn (2026-12-03); OW64-2 registered by the author on 2026-12-03, after the record of stage S and before any print or path row, conditional by the author's word; its words are reported as above and not counted as evidence; nothing else is scored.

**Open to the author, with the results post.** (1) Whether either reading of "carries" is theirs. Default: MET needs both, and both are printed. (2) Whether path rows at more than one K are wanted for part b at their cost, given the band above. Default: every K that holds, the lowest first, as ruling 3 reads.

### V. Size, parallel shape, memory and cut order

In the units of § 12 (node-evaluations of equation (1) with its gradient): a PB row at its cap is of the class of the stage S rows at K = 1000 (3446 and 3803 iterations there), $1.1 \times 10^{10}$ at $N$ = 96 and $5.4 \times 10^{10}$ at 144, so the four at their caps $1.3 \times 10^{11}$; a repeat test (no reads) at most $2000 N^3$, $1.8 \times 10^{9}$ and $6.0 \times 10^{9}$, six at most; the rest measure one evaluation. Stage S2 at its caps: about $1.5 \times 10^{11}$, about 0.6 of stage S. **Parallel shape:** one single-threaded process per row; C10 first; then PA1000-96, PA1000-144, PB500-96 and PB500-144 at once (4 of the 12 slots); each PB300 row starts when its PB500 row has its word. **Memory:** § 12's rule, at most $2 \times 10.0 + 2 \times 3.0$ = 26 GB while reads run. **Cut order:** the wall cap is fixed at the go; a running row is cut with its state saved, a waiting row reads CUT, not run; the cap removes PB300-144, then PB300-96, then the PB500 rows, then print (a); a word that needed a cut row reads no label (cap). Nothing between the rows needs a human decision.

**Which functions change.** `m5_64_static.py` gains `rest_measure` (equation (7), one eigen-solve per node), `control_C10`, and `do_print` for the six rows (it reuses `Row`, `Row.perturbed`, `run_cont`, `repeat_test` unchanged); `m5_64_reads.py` gains `print_word` (`static_word` with test 4 replaced); `m5_64_report.py` gains `print_words` (HOLDS AT K, the K of the path rows). The path script reads the budget and OW64-2. `read_state`, `static_word`, `run_cont`, `do_row` and the stage S words do not change.

### VI. Which sentences this amendment replaces

| Section | Old Rule | New Rule |
| --- | --- | --- |
| § 5, end rule | CONVERGED, SETTLED, LOOSE, ABNORMAL by $G$ against $10^{-5}$ and $10^{-3}$ | on print rows: AT REST or NOT AT REST by the rest measure (§ I); stage S rows unchanged |
| § 5, test 4 | HELD | on print rows: HOLDS (§ II) |
| § 5, the branch word | METASTABLE AT K | on print rows: HOLDS AT K (§ II); the words of stage S stand |
| § 5, "If no K reads METASTABLE ... stage P runs no row" | no path row without a METASTABLE K | the words of stage S stand; whether a path row runs follows the print words (§ III) |
| § 6, "Which rows", print rows | at most two: the HELD rows at 96 and 144 of the lowest METASTABLE K | the rows at 96 and 144 of every K reading HOLDS AT K, the lowest first; none: the task ends at its static stage (§ III) |
| § 6 (a), image 0 | the end of S-K-N | the end of that K's print row on that grid |
| § 6 (c), the perturbation | $10^{-3}$ per component | $10^{-5}$ (§ III) |
| § 6 (e), "OW64-1" | the word of OW64-1 | prints only; plus the two parts of OW64-2 (§ IV) |
| § 7 | C1 to C9, P1 to P5 | plus C10, before any print row |
| § 8 | OW64-1 registered | OW64-1 withdrawn; OW64-2 registered, not counted as evidence (§ IV) |
| § 9 | XE1 to XE9 | XE9 withdrawn |
| § 11, blindspot, "Artifact read as result" | the families listed | plus OW64-2 part a, a word set by the lattice cutoff (§ IV) |
| § 12, queue and cut order | stage S, then stage P | stage S2 (§ V); stage P on its own go |
| A3, word table of OW64-1 | the words of OW64-1 | no word; the prints stay |

### VII. What was known, deviations, not computed

**Known when this was written:** all of stage S (above), the author's answer of 2026-12-03, and the plan-time probes of § I and § IV. **Not known:** any repeat test on the K = 1000 ends, and any descent at K = 500 or 300 from them. **Deviations:** none at the plan. **Not computed:** capstone 5.3, named by the author and not read; the differences of the frozen-spectrum energies from the author's lattice values (the author: "I would not trace it now"); the Newton decrement beyond its diagonal estimate (the soft modes it misses are left to the repeat test); the protected barrier of M5.66; any number in physical units.

## FINDINGS OF STAGE S2 (2026-12-03)

Stage S2 alone ran, under the go of 2026-12-03 at 15:20 UTC: the six print rows of amendment 3 § II and control C10. No path row ran under this go. The plan in force was §§ 1 to 13, amendments 1 and 2, and amendment 3, frozen at commit `6d9654bd` before the go. The words below are given by the word table of amendment 3 § II and by nothing else, with the narrow slip signal of record and the word under the wide signal beside it. Every number is in lattice units. One print was added after the rows started (section 5 below); it gives no word.

**Lead.** All six print rows read HOLDS, under the narrow and the wide signal alike.

| K | Rows | Words | HOLDS AT K |
| --- | --- | --- | --- |
| 1000 | PA1000-96, PA1000-144 (print (a): the stored ends of stage S, no descent) | HOLDS; HOLDS | HOLDS AT K |
| 500 | PB500-96, PB500-144 (print (b): from the K = 1000 ends) | HOLDS; HOLDS | HOLDS AT K |
| 300 | PB300-96, PB300-144 (print (b): from the K = 500 ends) | HOLDS; HOLDS | HOLDS AT K |

By the rule of amendment 3 § III, **print path rows run at K = 300, 500 and 1000**, two rows per K ($N$ = 96 and 144), queued from K = 300 upward, image 0 the end of that K's print row on that grid. They need a go of the path stage, before which P1 to P5, C9 and history (3) of A2 run (D1). No path row ran under this go.

**What HOLDS says, and what it does not.** HOLDS says that a lattice state with B = 1 is at rest by the rest measure of § I and returns under the repeat test, from this start, with closing cores below the gate of § 4. It does not exclude a saddle: the rest measure is zero at a saddle, and it is not shown that the repeat test leaves a weakly unstable direction within its second continuation, which is capped at 2000 iterations and stopped after 290 to 347 on these rows. HOLDS does not show that these states are local minima of the lattice functional: nothing in this record tells a local minimum from a state on which the minimizer stopped. It is not METASTABLE AT K and not a branch of the model. The words of stage S stand as written (K = 150, 300 and 500 NOT METASTABLE AT K for descents from the seed, K = 1000 no label). A loss of B in stage S from the seed does not exclude a local minimum with B = 1 at the same K, and the rows here are descents from another start.

### 1. The equations as coded

The rest measure of a state (equation (7) of § I), with $G_n$ the gradient density of $E$ at node $n$ as a symmetric matrix, $d_n$ its diagonal in the node's eigenframe and $\omega_n$ its three off-diagonal entries times $\sqrt 2$:

$$
\varepsilon = \frac{h^3}{2} \sum_n \Big[ d_n^{\mathsf T} H_\lambda^{-1} d_n + \frac{\lVert \omega_n \rVert^2}{\kappa_L} \Big] ,
\qquad \kappa_L = \frac{12 c_2}{h^2}
$$

$$
H_\lambda = \kappa_L \mathbf{1} + \frac{8 K}{s_{12}^2} a a^{\mathsf T} + \frac{8 K}{s_{23}^2} b b^{\mathsf T} + \frac{2 w}{9} u u^{\mathsf T} ,
\qquad a = (1, -1, 0) , \quad b = (0, 1, -1) , \quad u = (1, 1, 1)
$$

A print row's continuation ends AT REST if it ended at a stop other than the cap with $\varepsilon \le 10^{-10} \max(\lvert E \rvert, 1)$. The added print of section 5 reads, for a field $f$ on the grid and each lattice direction $i$, over the nodes whose two neighbors along $i$ lie inside the grid (both sums over the same nodes):

$$
\rho_i [f] = \frac{\sum_n \lVert f(n + e_i) - 2 f(n) + f(n - e_i) \rVert^2}{\sum_n \lVert f(n + e_i) - f(n) \rVert^2}
$$

and $\rho [f]$ the same ratio with both sums taken over the three directions (Frobenius norm for a matrix field).

**Equation-to-code map** (new code of stage S2; the continuation, the repeat test, the energy and every reader of stage S are unchanged and listed in the findings of stage S):

| Term Or Read | Function | File |
| --- | --- | --- |
| $\kappa_L$ and $H_\lambda$ | `rest_matrix` | [`m5_64_static.py#L840`](../scripts/m5_64_static.py#L840) |
| $\varepsilon$, equation (7), and the bar | `rest_measure` | [`m5_64_static.py#L850`](../scripts/m5_64_static.py#L850) |
| The shift of control C10 (b) | `shifted_x` | [`m5_64_static.py#L882`](../scripts/m5_64_static.py#L882) |
| The check of the stored ends | `check_stored_ends` | [`m5_64_static.py#L894`](../scripts/m5_64_static.py#L894) |
| Control C10 | `control_C10` | [`m5_64_static.py#L909`](../scripts/m5_64_static.py#L909) |
| The six rows (§ II): start, continuation, end word, repeat test, gate of PB300 | `build_print_rows`, `do_print` | [`m5_64_static.py#L824`](../scripts/m5_64_static.py#L824), [`#L965`](../scripts/m5_64_static.py#L965) |
| The word of a print row (§ II) and HOLDS AT K | `print_word`, `holds_at_k` | [`m5_64_reads.py#L613`](../scripts/m5_64_reads.py#L613), [`#L655`](../scripts/m5_64_reads.py#L655) |
| $\rho_i$ and $\rho$; the four field sets of the added print | `roughness`, `roughness_reads` | [`m5_64_reads.py#L734`](../scripts/m5_64_reads.py#L734), [`#L756`](../scripts/m5_64_reads.py#L756) |
| The words from the histories, HOLDS AT K, the K of the path rows, the summary | `print_words`, `s2_roughness`, `main_s2` | [`m5_64_report.py#L321`](../scripts/m5_64_report.py#L321), [`#L483`](../scripts/m5_64_report.py#L483), [`#L506`](../scripts/m5_64_report.py#L506) |

### 2. The script checks and control C10

Every check below ran on the task's scripts before the first print row started. Control C10 was met at 15:30 UTC; the four first rows started at 15:57 UTC.

| Check | Read |
| --- | --- |
| Regression of stage S (a check of the code) | The scripts only gained functions and command-line modes; no function of stage S changed. The self-tests C1, C1b, C2, C3, C4, C5, C7, C7b, C7c, C8, C9 and R1 to R3 (C6 was not rerun), with their failing inputs, gave results equal key for key to the control files of stage S, and the report regenerated [`m5_64_stage_s.json`](../data/m5_64_stage_s.json) and the three plots of stage S byte for byte from the run folder of stage S |
| Word-table check of `print_word` (a check of the code, not a control of the plan) | 24 synthetic histories and end records: each of the five tests of § II reached (CUT; NOT RUN, START NOT HELD; B NOT READ AT END and the five LOST words; HOLDS; no label), each beside an input that must not reach it (the same history not cut; a run held start; B lost on the way and 1 at the end; the repeat test failed or not run; NOT AT REST; CAPPED; a narrow slip signal or a closure at the end; the HOLDS input for test 5); CUT wins over NOT RUN; HOLDS AT K on four pairs |
| The stored ends | at K = 1000 through this code, the end of S1000-96 reads $E$ = 1483.1631204058 and the end of S1000-144 1483.5534949527, equal to the $E$ of their end files (1483.163 and 1483.553 in the findings of stage S) to every printed digit |

| Control C10 | Tries | Read | Plan Time | The Failing Input And What It Read |
| --- | --- | --- | --- | --- |
| (a) the stored ends pass | 1, met | $\varepsilon / \lvert E \rvert$ = $8.51 \times 10^{-13}$ ($N$ = 96), $4.07 \times 10^{-13}$ (144), against the bar $10^{-10}$ | $8.5 \times 10^{-13}$, $4.1 \times 10^{-13}$ | |
| (b) the inputs that must fail | 1, met | shifted by one node along $x$: $1.06 \times 10^{-4}$, $7.05 \times 10^{-5}$; moved $10^{-3}$ of the way: $4.56 \times 10^{-7}$, $8.76 \times 10^{-8}$; all four fail | $1.1 \times 10^{-4}$, $7.1 \times 10^{-5}$; $4.6 \times 10^{-7}$, $8.8 \times 10^{-8}$ | these inputs are the failing inputs of the bar |
| (c) the estimate against what it estimates | 1, met | $\varepsilon$ over the energy excess on each end plus the repeat test's perturbation: 1.051, 1.116 (band 0.8 to 1.25) | 1.05, 1.12 | the K terms dropped from $H_\lambda$: 128.4 and 55.4, out of the band, fails |

C10 checks the instrument on the two ends that print (a) reads, not those rows.

### 3. The rows

| Row | Start | Iterations, Restarts | End | $G$ | $\varepsilon / \max(\lvert E \rvert, 1)$ | Repeat Test | B At The End | Word (Narrow) | Wide |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PA1000-96 | the stored end of S1000-96 | none (no descent) | AT REST | $7.1 \times 10^{-3}$ | $8.51 \times 10^{-13}$ | passed: $\lvert \Delta E \rvert / E = 2.4 \times 10^{-12}$, $h_{\min}$ moved $1.1 \times 10^{-8}$, centroid $1.7 \times 10^{-6} h$ | 1 (Hopf 0.99883, degree 1) | HOLDS | HOLDS |
| PA1000-144 | the stored end of S1000-144 | none (no descent) | AT REST | $9.8 \times 10^{-3}$ | $4.07 \times 10^{-13}$ | passed: $4.7 \times 10^{-12}$, $2.5 \times 10^{-10}$, $5.9 \times 10^{-6} h$ | 1 (0.99950, 1) | HOLDS | HOLDS |
| PB500-96 | the end of S1000-96 plus $10^{-4}$ (6406), $E$ = 1479.722 at K = 500 | 1623, three restarts | AT REST | $6.3 \times 10^{-3}$ | $6.37 \times 10^{-13}$ | passed: $3.3 \times 10^{-12}$, $4.6 \times 10^{-8}$, $2.1 \times 10^{-6} h$ | 1 (0.99875, 1) | HOLDS | HOLDS |
| PB500-144 | the end of S1000-144 plus $10^{-4}$ (6406), $E$ = 1480.259 | 2114, three restarts | AT REST | $4.6 \times 10^{-2}$ | $9.49 \times 10^{-13}$ | passed: $1.4 \times 10^{-11}$, $2.6 \times 10^{-8}$, $6.0 \times 10^{-6} h$ | 1 (0.99947, 1) | HOLDS | HOLDS |
| PB300-96 | the end of PB500-96 plus $10^{-4}$ (6407), $E$ = 1466.951 at K = 300 | 2007, one restart (with no iteration) | AT REST | $4.2 \times 10^{-3}$ | $4.57 \times 10^{-13}$ | passed: $4.0 \times 10^{-12}$, $4.7 \times 10^{-9}$, $2.6 \times 10^{-6} h$ | 1 (0.99856, 1) | HOLDS | HOLDS |
| PB300-144 | the end of PB500-144 plus $10^{-4}$ (6407), $E$ = 1467.583 | 2932, three restarts | AT REST | $2.1 \times 10^{-2}$ | $5.65 \times 10^{-13}$ | passed: $9.5 \times 10^{-12}$, $1.6 \times 10^{-7}$, $6.1 \times 10^{-6} h$ | 1 (0.99939, 1) | HOLDS | HOLDS |

Some points on the table:

| Point | Read |
| --- | --- |
| Ends | No row was CUT, CAPPED, CRASHED or relaunched, and each PB300 row ran because its PB500 row read HOLDS |
| Signals | At every read of every row (one read of the stored end for each PA row; 167, 216, 203 and 298 reads for the PB rows, every 10 iterations and at every stop) B read 1, with no non-identity plaquette, no ambiguous link (least link margin 0.838 to 0.916), no top-gap or lower-gap closure, and no narrow or wide slip signal: $k_q$, $k_u$, $k_b$ and $k_n$ do not exist on any row |
| The ends | $h_{\min}$ 0.590, 0.590 (K = 1000), 0.577, 0.577 (500), 0.545, 0.546 (300); the least $g_{23}$ 0.396, 0.396, 0.391, 0.391, 0.380, 0.380; $r_E$ 2.637, 2.638, 2.574, 2.576, 2.434, 2.444. The top gap stayed above 0.54 at every node of every end, far from the closure threshold of 0.06 |
| The repeat tests | Every second continuation stopped after 290 to 347 iterations with its gradient gate above $10^{-3}$ (the minimizer's stops at the floor of the energy's precision), as in stage S. The kinds clause found no new kind on any row, and no exempt class I plaquette was read at either end. Under § I the six second ends read $\varepsilon / \max(\lvert E \rvert, 1)$ = $1.66 \times 10^{-12}$, $9.40 \times 10^{-13}$, $6.09 \times 10^{-13}$, $6.71 \times 10^{-13}$, $2.41 \times 10^{-13}$ and $4.86 \times 10^{-13}$ (rows in the order of the table; read in the audit of this record and reproduced), all AT REST |
| The gradient gate | Printed, not used: $G$ at the ends ran from $4.2 \times 10^{-3}$ to $4.6 \times 10^{-2}$, above the bar $10^{-3}$ that § 5 used for stage S. The end rule of the print rows is the rest measure of § I, which the six ends passed by factors of about 100 to 240 below its bar |

**The five terms of the energy at each end** (prints; $E = U_2 + U_4 + W_{12} + W_{23} + W_{\mathrm{pin}}$):

| Row | $U_2$ | $U_4$ | $W_{12}$ | $W_{23}$ | $W_{\mathrm{pin}}$ | $E$ |
| --- | --- | --- | --- | --- | --- | --- |
| PA1000-96 | 650.617 | 823.942 | 6.432 | 2.172 | $6.4 \times 10^{-14}$ | 1483.163 |
| PA1000-144 | 652.712 | 822.285 | 6.397 | 2.160 | $2.2 \times 10^{-13}$ | 1483.553 |
| PB500-96 | 630.471 | 824.393 | 14.409 | 4.818 | $7.6 \times 10^{-13}$ | 1474.092 |
| PB500-144 | 632.926 | 822.552 | 14.287 | 4.778 | $6.7 \times 10^{-13}$ | 1474.544 |
| PB300-96 | 588.268 | 829.430 | 31.662 | 10.331 | $6.2 \times 10^{-13}$ | 1459.691 |
| PB300-144 | 592.825 | 826.617 | 30.829 | 10.078 | $6.2 \times 10^{-13}$ | 1460.349 |

![The four descents of print (b): the energy with the rest measure at the start and at the end (dots; the bar dotted), the least top gap h_min and the least lower gap, the Hopf read, and the narrow and wide slip counts with the closure count, at every read. Every row reads HOLDS.](../plots/m5_64_s2_histories.png)

![The node plane nearest z = 0: the top gap h at the start and at the end of each print row (color scale 0.54 to 0.605) and the energy density at the end. For the PA rows the start is the end (no descent). Every row reads HOLDS.](../plots/m5_64_s2_sections.png)

### 4. HOLDS AT K and the path rows

| K | Words ($N$ = 96, 144) | HOLDS AT K |
| --- | --- | --- |
| 300 | HOLDS, HOLDS | HOLDS AT K |
| 500 | HOLDS, HOLDS | HOLDS AT K |
| 1000 | HOLDS, HOLDS | HOLDS AT K |

The rule of amendment 3 § III gives print path rows at K = 300, 500 and 1000, the lowest first, each from the end of that K's print row on that grid (for K = 1000 the stored ends that print (a) read). Every number of such a row would be a print from a core below the gate; reported rows remain none. The words of this section give no word to the table of § 5, and the record of stage S stands.

### 5. An added print: the grid-scale roughness of the soft sector (not in the frozen plan)

**Why it was added.** On 2026-12-03 at 19:04 UTC the author posted on discussion #186 ([discussioncomment-20117021](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20117021); [thread record](m5_32_convo.md)) that their action gives commuting gradients of the soft (minor-block) sector "no static cost", that the quadratic gradient term of the kit on all six components "probably already prevents this", and: "If a run shows energy draining into grid-scale soft texture, this is the reason." The print reads whether the ends of the print rows carry texture at the grid scale. It was added after that post and after five of the six rows had ended (PA1000-96, PA1000-144, PB500-96, PB300-96, PB500-144), and defined when all six had ended. It has no threshold and gives no word. The same post repeats, for a lattice, "test the scaling, not the number", with $H$ "chosen so the core spans at least 2 spacings"; that sentence concerns the protected barrier of [M5.66](m5_66_task_details.md), where it is recorded, and it changes no rule of the path rows of § 4, whose design ratios (0.54 to 1.10) stay below the gate.

**What it reads.** The ratio $\rho$ of section 1 on (a) $M$, (b) the sorted eigenvalue fields $\lambda_1 \ge \lambda_2 \ge \lambda_3$, (c) the gaps $g_{12}$ and $g_{23}$, and (d) the minor block $M_{\mathrm{minor}} = M - \lambda_1 e_1 e_1^{\mathsf T}$, with $e_1$ the top eigenvector per node. (d) is defined because the top gap is open at every node of these fields ($h_{\min}$ in the table). A field smooth on a length $L$ reads about $(h / L)^2$, which falls as $h^2$ under refinement; a node-to-node alternation reads 4; white noise reads 3. A script check on synthetic fields showed the reader:

| Field | $N$ = 24 | $N$ = 48 |
| --- | --- | --- |
| Gaussian of width 1.5 | 0.1752 | 0.04309 (ratio 0.246; $(h_{48} / h_{24})^2$ = 0.239) |
| The seed's matrix field, without noise (a texture at coarse spacing) | 1.802 | 0.649 (ratio 0.360 against 0.239: not in the $h^2$ regime at these spacings) |
| The same plus a checkerboard of amplitude $10^{-3}$, $10^{-2}$, $10^{-1}$, 1 | 0.200, 1.67, 3.94, 3.999 | 0.143, 2.90, 3.985, 3.9998 |
| A checkerboard alone | 4 | 4 |
| White noise | 3.005 | 2.997 |

**The ends** ($\rho$ summed over the three directions; the values per direction are in the summary JSON):

| Row | $M$ | $\lambda_1$ | $\lambda_2$ | $\lambda_3$ | $g_{12}$ | $g_{23}$ | $M_{\mathrm{minor}}$ | $h_{\min}$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PA1000-96 | 0.0542 | 0.0268 | 0.0283 | 0.0266 | 0.0269 | 0.0270 | 0.0477 | 0.590 |
| PA1000-144 | 0.0239 | 0.0117 | 0.0120 | 0.0117 | 0.0117 | 0.0118 | 0.0212 | 0.590 |
| PB500-96 | 0.0563 | 0.0295 | 0.0317 | 0.0292 | 0.0298 | 0.0294 | 0.0493 | 0.577 |
| PB500-144 | 0.0247 | 0.0127 | 0.0131 | 0.0127 | 0.0127 | 0.0127 | 0.0219 | 0.577 |
| PB300-96 | 0.0615 | 0.0385 | 0.0431 | 0.0377 | 0.0392 | 0.0376 | 0.0533 | 0.545 |
| PB300-144 | 0.0268 | 0.0160 | 0.0169 | 0.0158 | 0.0162 | 0.0156 | 0.0235 | 0.546 |

| K | Ratio $\rho(144) / \rho(96)$: $M$, $\lambda_1$, $\lambda_2$, $\lambda_3$, $g_{12}$, $g_{23}$, $M_{\mathrm{minor}}$ | $(h_{144} / h_{96})^2$ |
| --- | --- | --- |
| 1000 | 0.440, 0.436, 0.422, 0.438, 0.434, 0.438, 0.444 | 0.441 |
| 500 | 0.439, 0.431, 0.412, 0.433, 0.428, 0.432, 0.444 | 0.441 |
| 300 | 0.436, 0.417, 0.391, 0.420, 0.413, 0.415, 0.441 | 0.441 |

Every end reads $\rho$ between 0.012 and 0.062 on every field set, two orders below the 3 to 4 of noise and alternation, and each ratio between the grids lies between 0.39 and 0.444 against 0.441. The start fields of the PB rows carry the seeded perturbation of the plan ($10^{-4}$), which raises their $\rho$ by construction: on the eigenvalue and gap fields of those starts it reads 2.3 to 3.0, on $M$ and $M_{\mathrm{minor}}$ 0.022 to 0.057 (in the JSON). **What the print can say:** it reads texture at the grid scale on the stored ends; it does not read where energy went during a descent, and it has no bar.

### 6. Scores and the record of the end rule

**The author's prediction OW64-2** is read on path rows only. No path row ran under this go, so its record is NOT SCORED, NOT RUN. OW64-1 stays withdrawn by its author. Nothing else is scored.

**The end rule is the plan's** (§ I), and it is neither of the two examples the author gave: $G / \sqrt{K}$ weighs a rotation as if K stiffened it, and the relative energy change per 100 iterations was met on the histories of stage S long before the states stopped moving. **It was not blind** to the four ends of stage S that kept B = 1 (H72, H96, S1000-96, S1000-144): the rule and its bar were fixed after those ends were read, and all four met it at plan time. The two K = 1000 ends are the inputs of print (a), so the rest measure of their word was known before the run, and their word was decided by the repeat test alone. **A limit of the rule as it met these rows:** every stop of the minimizer at the floor of the energy's precision read so far passes the rest measure by a factor of 60 or more (the four ends of stage S, the six ends here and the six second ends of the repeat tests), so on these rows AT REST never separated one stop from another; the word HOLDS of the PB rows was in practice set by B kept with no signal at any read and by the repeat test.

### 7. Deviations

| # | Sentence Concerned | What Was Done |
| --- | --- | --- |
| D1 | § 7, the order of the controls (repeated from stage S) | Under the go for stage S2 alone, no path row runs: the controls P1 to P5 and history (3) of A2 were not run. |
| S2-R1 | Amendment 3 § II, test 3: "on the row's own history from its start"; print (a): "no descent" | The history of a PA row is one read, of the stored end at K = 1000 (its start and its end). The repeat test's second continuation carries no reads, as in stage S. |
| S2-R2 | The smoke of the new code before the rows | The smokes ran on grids of 20 and 24 nodes per axis, on fields that are not stored ends of stage S, as descents to their stop or cap, to reach the branches of the row code; their output was discarded and never read for a word. |
| S2-A1 | ADDED PRINT, the grid-scale roughness of the soft sector (section 5) | Not in the frozen plan. Added after the author's post of 2026-12-03 19:04 UTC and after five of the six rows had ended, defined when all six had ended; read on the stored starts and ends only; no threshold, no word, and no effect on any word of this stage. |

### 8. What this does not show

**These are the plan's limits, repeated, and the limits of this stage.** One action, with the plan's choices of § 2; one history of starts (the kit's seed descended at K = 1000 in stage S to the stored ends, which carry no label there, then continued to 500 and 300); one box of half-width 6 with held faces; grids of 96 and 144 nodes per axis.

**HOLDS is not a barrier and not a branch of the model.** It does not exclude a saddle, it is not METASTABLE AT K, and the closing cores at these K are below the gate of § 4 on these grids (design ratios 0.54 to 1.10).

**The rest measure is a diagonal estimate.** It misses soft modes (at plan time it read the true excess of a shifted end low by a factor of about 4); the repeat test is kept beside it for that reason.

**The words of stage S stand.** The descents of stage S from the seed lost B at K = 150, 300 and 500; the rows here started from the stored K = 1000 ends of stage S (no label there; HOLDS in print (a)) and kept B = 1. Neither record says what another start would do.

**No path was computed:** no action, no $\Delta E$, no closure sheet, no budget by term, and no read of OW64-2. **No number here bounds a decay or a rate:** a classical unwinding without a lepton "is not a decay" (the author, 2026-12-01). The floor of capstone 5.1 is not tested. No number is in physical units.

**What was known.** Capstone 5.3, named in amendment 3 as not read, was released on 2026-12-03; its Sec. I.0c was read by the maintainers after the rows started. Nothing of the rows depends on it.

**Not computed.** A reported barrier of the model; stage P (the paths, P1 to P5, the print path rows); the budget by term and OW64-2; rows at $N$ = 192 and above; the line knot; the sextic $c_6 (B^0)^2$ and the floor test; K outside 300 to 1000 for print rows; other starts, boxes and faces; any dynamics; any number in physical units; any cell of the scorecard.

### 9. The local arrays and how to regenerate them

Every heavy array is kept local in `research/checkpoints/m5_64/s2/` (ignored by git). The summary JSON [`m5_64_stage_s2.json`](../data/m5_64_stage_s2.json) and the two plots are tracked. Commands run from `research/scripts/` with the conda environment's Python and `-I`; every run is deterministic (seeded generators 6402, 6406 and 6407, one thread) and reads the stored ends of stage S in `research/checkpoints/m5_64/s/rows/`.

| Array | Command |
| --- | --- |
| `rows/<ROW>/cont/end.npz`, `stop.npz`, `history.jsonl`, `repeat/end.npz`, `rows/<ROW>.end.json` | `python -I m5_64_static.py --print-row <ROW> --deadline <EPOCH>` for each row (`--list-s2` prints them), PB300-N after PB500-N on its grid |
| `controls/C10_try1.json`, `controls/C10.json` | `python -I m5_64_static.py --c10 --tag try1` |
| `checks/print_word_check.json`, `checks/roughness_check.json` | `python -I m5_64_reads.py --print-word-check --out <FILE>` and `python -I m5_64_reads.py --roughness-check --out <FILE>` |
| Summary JSON, the added print and the two plots | `python -I m5_64_report.py --s2` |

### 10. The checks of this record

The record was checked twice in fresh contexts before it was presented: a recomputation of its numbers with separate code on the stored fields (the energies and their terms, the gradient, the rest measure written from equation (7), the gaps, the Hopf read and the plaquettes of the six ends, the starts and their seeded perturbation, the repeat tests' clauses, control C10, the added print), and an audit of the rules as applied, with a neutral brief. Neither found a word, a score or a deciding number wrong. Their corrections are folded above: four last digits and one comparator of section 5, the list of self-tests that ran, the second ends under § I, the seed row of the roughness check, and the limits stated in the lead, in section 6 and in section 8. Not recomputed by the checks: the degree read of the lift, the signals at the reads between the ends (the stored values were read), and the two plots.

## TASK REVIEW OF STAGE S2 (2026-12-03; approved 2026-12-03)

**Task Duration:** 07:38 (from the go at 10:20 to the review at 17:58, local time of 2026-12-03)
**Usage Cap Triggered:** NO

**Results.**

| K | Rows | Outcome | Word |
| --- | --- | --- | --- |
| 1000 | PA1000-96, PA1000-144 | ✅ the stored ends of stage S read at rest and passed the repeat test, B = 1, $E$ = 1483.163 and 1483.553 | HOLDS, HOLDS: HOLDS AT K |
| 500 | PB500-96, PB500-144 | ✅ descents from the K = 1000 ends kept B = 1 at every read, ended at rest and passed the repeat test, $E$ = 1474.092 and 1474.544 | HOLDS, HOLDS: HOLDS AT K |
| 300 | PB300-96, PB300-144 | ✅ descents from the K = 500 ends, the same, $E$ = 1459.691 and 1460.349 | HOLDS, HOLDS: HOLDS AT K |

Control C10 was met at its first try, before any row started. At every read of every row B read 1 with no slip signal, no closure and no plaquette; the top gap stayed above 0.54. The rule of amendment 3 § III gives print path rows at K = 300, 500 and 1000; none ran. A recomputation in a fresh context with separate code reproduced the energies and their terms, the gradients, the rest measure, the gaps, the Hopf reads, the starts, the repeat tests, control C10 and the added print (no blocker, no major, four last digits corrected). An adversarial audit in a fresh context found no blocker and no major, and ten minor corrections of wording and limits, all folded; the folds were not audited again.

**Issues / blockers.** (1) HOLDS does not exclude a saddle, and nothing in the record tells a local minimum of the lattice functional from a state on which the minimizer stopped; the second continuation of each repeat test ran 290 to 347 iterations (family: unvalidated instrument, in part). (2) The rest measure did not separate one stop from another on these rows: every stop of the minimizer read so far passes it by a factor of 60 or more, so the word was in practice set by B kept with no signal and by the repeat test (family: unfalsifiable check on the real rows; control C10 shows the measure failing on synthetic edits). (3) The end rule was not blind to the two K = 1000 ends, whose word rested on the repeat test alone. (4) The closing cores are below the gate at all three K on these grids, so a path row from these states is a print.

**Deviations from plan.** D1 (the path controls not run under this go); the readings S2-R1 and S2-R2; and one added print, S2-A1 (the grid-scale roughness of the soft sector), not in the frozen plan, added after the author's post of 2026-12-03 19:04 UTC and after five rows had ended, with no threshold and no word.

**Action needed.** A results post to the author: the six words and their limits; the end rule, which is neither of the author's two examples, with its reason and the gradient reads beside it; the added print; and the questions that the path stage needs answered (path rows at three K or at the pair the author's ratio names; which reading of "carries" is theirs; which form of the sextic [M5.66](m5_66_task_details.md) runs). The path stage needs its own go, with its controls before its rows.

**Scope.** The result licenses statements about six lattice rows of one action, one history of starts and one box on two grids: these states are at rest by the plan's measure and return under a small seeded perturbation. It licenses no statement about a metastable branch of the model, a barrier, a path or a decay.

**Findings.** Started from the K = 1000 ends of stage S, the B = 1 texture stays at rest at K = 1000, 500 and 300 on both grids, with no slip or closure signal at any read and every repeat test passed, where the descents of stage S from the seed had lost B at K = 300 and 500. By the author's ruling of 2026-12-03 the path rows are called for at the K that hold; no path ran and no barrier is measured.

**Research docs created / updated.** This document (the findings of stage S2, this review); scripts [`m5_64_static.py`](../scripts/m5_64_static.py), [`m5_64_reads.py`](../scripts/m5_64_reads.py), [`m5_64_report.py`](../scripts/m5_64_report.py) (additions only); summary [`m5_64_stage_s2.json`](../data/m5_64_stage_s2.json); plots [`m5_64_s2_histories.png`](../plots/m5_64_s2_histories.png) (the key plot) and [`m5_64_s2_sections.png`](../plots/m5_64_s2_sections.png); the [roadmap](../m5_roadmap.md) row and change-log; the note on capstone 5.3 in [M5.66](m5_66_task_details.md); the [thread record](m5_32_convo.md) and the [archive](../archive/d186/).

## The author's answer of 2026-12-04: path rows at all three K, reading (ii) is the registered read, an optional print of the lowest Hessian eigenvalue

The author answered the results post of stage S2 on 2026-12-04 at 04:21 UTC ([discussioncomment-20127181](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20127181); [thread record](m5_32_convo.md)): "I agree with your three limits, and especially the first: \"holds\" is not a local minimum." Nothing of the post was checked on OpenWave when this section was written beyond what the sections above already hold (evidence, not resolution). The rules of the plan change only through a dated amendment.

| Point | The Author's Words | What It Changes |
| --- | --- | --- |
| The six rows | the rows, the repeat tests and the smoothness print "answer what I asked" | none: the record of stage S2 stands with its three limits |
| An optional print | "One optional print would separate the two cheaply: the lowest eigenvalue of the lattice Hessian at one end per" K "(a few Lanczos steps on Hessian-vector products). A positive value would make \"holds\" a minimum on that grid; a negative one names the unstable direction. If you add it, take it as a print with no bar, as with the smoothness read." | a new print, not in any frozen section: an amendment has to fix its definition, its end rule and what its number can show before it runs (below) |
| The added print S2-A1 | "The smoothness print settles my soft-sector remark for your kit."; the ratios of § 5 of the findings "mean no energy went into grid-scale texture. Your quadratic gradient on all six components does what the v1 action lacks." | the conclusion is the author's; the record of § 5 keeps the print without a bar and without a word |
| Question 1, which K | "Keep your default: all three, lowest first." | none: § III of amendment 3 stands (path rows at K = 300, 500 and 1000, two grids each, queued from the lowest, cut from the highest) |
| Part b of OW64-2 on these grids | the ratio "will most likely read \"not resolved\" whichever pair runs. Record it as untested here rather than reorder for it. The lowest" K "has the largest core, so it is the most informative row for the budget."; later, the ratio "needs a finer grid at" K = 300 and 500 "(cores of at least 1.25 spacings), not a different order." | the words of part b (§ IV of amendment 3) stay; an amendment adds that a word of LATTICE-LIMITED or NOT RESOLVED is recorded as the prediction untested on these grids. The finer grid is a later row, not planned |
| Question 2, the reading of "carries" | "Mine is (ii)"; "meaning it is the largest single term at the first closure, not larger than the gradient terms together."; "Score (ii) as the registered read and print (i) beside it." | tests 5 to 7 of the table of part a (§ IV of amendment 3) change: the word follows reading (ii) alone and reading (i) is printed. The default of the results post (MET needs both) is replaced |
| The standing of that word | "I agree the word should go with the closure's geometry: on cores near one spacing it says more about the lattice than about the continuum, as your synthetic point closures show." | unchanged: the word is reported with the closure's geometry and is not counted as evidence for or against capstone 5.2 |
| Question 3, the sextic of M5.66 | "It is defined where the top gap closes, and" $\tilde D$ "is not." | recorded in [M5.66](m5_66_task_details.md): its rows run $\sigma_3(S)$ |

**What an amendment has to settle before the path stage (notes made when this section was written; nothing below was computed).**

1. **Part a under reading (ii).** By the plan-time reads of § IV of amendment 3, a relaxed resolved line core reads (ii) true (identity (8) and the one-dimensional solve), the synthetic point closures of radius one spacing read (ii) true at K = 1000 and false at K = 300 at $N$ = 144 (by 2 percent along $x$), and an edit at the least gap inside the texture's core reads false at one spacing and true at three. Either word can therefore be returned, and which one is still set by the size of the closing core against the spacing. The amendment restates the word table on (ii) and keeps that sentence beside it.
2. **The lowest eigenvalue of the lattice Hessian.** (a) A Lanczos value is the Rayleigh quotient of a vector, so it lies at or above the least eigenvalue: a negative value shows a direction of descent whatever the number of steps, while a positive value shows a minimum only once the iteration has converged, and the print needs an end rule for that (the residual of the lowest pair against its value), fixed before it runs. (b) A localized texture in a box has directions that cost almost nothing in the continuum (its three translations, and its rotations where it is not symmetric); on the lattice with held faces their eigenvalues are small and of a sign set by where the texture sits against the nodes. The print therefore needs the overlaps of the lowest vectors with $\partial_x M$, $\partial_y M$ and $\partial_z M$ of the end, so that a small value along a translation is not read as a direction toward B = 0, and it needs more than the single lowest pair. (c) The products of the Hessian with a vector are central differences of the gradient, as § 6 (b) already uses for the largest eigenvalue; their step and their rounding floor set the smallest eigenvalue that can be told from zero, to be stated with the print. (d) The spectrum is stiff (the K terms and the lattice Laplacian set its top), so the number of steps is not known in advance; the amendment fixes a cap and the word of a capped print. (e) Which end per K: the author asks for one; the ends at $N$ = 96 cost least, and the ends at $N$ = 144 are those with the larger cores.
3. **Order.** A negative eigenvalue along a direction that is not a translation would make image 0 of that K's path rows a saddle, where test 4 of § 6 (f) (START NOT AT MINIMUM) is the expected word; the print costs less than a path row, so it runs before the path rows of its K, with no bar and no gate on them, as the author asks.

## PLAN AMENDMENT 4 (2026-12-04; frozen before the Hessian print and the path rows)

This amendment folds the author's answer of 2026-12-04 (the section above; archived verbatim in [`../archive/d186/`](../archive/d186/)). It scores part a of OW64-2 on reading (ii) (§ I), adds the author's instruction to part b (§ II), and fixes the print the author offered and the maintainers took, the lowest eigenvalues of the lattice Hessian at the end of each K's print row at 96 nodes (§ III, the rows HE). It replaces the sentences listed in § IV; every other sentence of §§ 1 to 13, of amendments 1 to 3 and of the records of stages S and S2 stands. Of the notes that close the section above, note 1 holds and is refined for the straight core (§ I); note 2 holds, except that its statement on the size of the soft eigenvalues was not tested (the quotients read at plan time bound them from above only, § III (4)); note 3 holds (§ III (9)). The amendment was audited in a fresh context before it was frozen; where a sentence carries a number of that audit it says so. **Plan-time probes:** one-dimensional line-core solves with the five terms apart; the energy of the six ends of stage S2 and of synthetic edits of them; on those ends, single Hessian-vector products, a power estimate of the largest eigenvalue and the Rayleigh quotients of the three translation vectors; full Hessians on toy grids of 8 and 12 nodes; the print's solver on four analytic states at 48 nodes. No relaxation, descent, repeat test, continuation or path search ran on a three-dimensional grid, and no search for the lowest eigenvalue ran on a stored end.

### I. Part a of OW64-2: the word follows reading (ii)

The author: "Mine is (ii): $\Delta W_{12} > \max(\Delta U_2, \Delta U_4)$, meaning it is the largest single term at the first closure, not larger than the gradient terms together. Your straight-core check, where (ii) holds and (i) fails, is the case I had in mind. Score (ii) as the registered read and print (i) beside it." The word table of part a (§ IV of amendment 3) keeps tests 1 to 4 (no path row or CUT; a path word other than the two closure words; $E(k_u) - E_0 \lt 0.2$; the sum check) and replaces tests 5 to 7:

| Test | Condition | Word |
| --- | --- | --- |
| 5 | $\Delta_{W_{12}} \gt \max(\Delta_{U_2}, \Delta_{U_4})$ and $\Delta_{W_{12}} \gt 0$ at $k_u$ (reading (ii)) | MET |
| 6 | otherwise | NOT MET |

Printed beside the word: the five changes; the ratio $\rho_{ii} = \Delta_{W_{12}} / \max(\Delta_{U_2}, \Delta_{U_4})$ to three digits and which term is the larger (not defined where both gradient changes are at or below zero; the word then follows the two inequalities); the largest of the five changes, by name; reading (i), true or false, with $\rho_i = \Delta_{W_{12}} / (\Delta_{U_2} + \Delta_{U_4})$. READINGS DISAGREE is retired, and the default of the results post of 2026-12-04 ("met needs both") is replaced by the ruling. The condition $\Delta_{W_{12}} \gt 0$ is the plan's reading of the author's gloss, "the largest single term at the first closure": a term whose change is not positive carries no barrier. The rule as ruled compares $W_{12}$ with the two gradient terms only, so a closure whose barrier sits in $\Delta_{W_{23}}$ or $\Delta_{W_{\mathrm{pin}}}$ can read MET, and the largest of the five is printed so that such a case shows. The word keeps its standing: reported with the closure's geometry and $\rho_t$ at $k_u$, not counted as evidence for or against capstone 5.2; the author: "I agree the word should go with the closure's geometry: on cores near one spacing it says more about the lattice than about the continuum, as your synthetic point closures show."

**The straight core with the terms apart.** Equation (8) of amendment 3 holds for $E_W$, the potential terms together. The same scaling with the terms of the code apart, on a relaxed straight line, gives per unit length

```math
W_{12} - U_4 = \frac{\pi}{2} c_2 s_{12}^2 - W_{23} - W_{\mathrm{pin}} \qquad (9)
```

so on a relaxed line $W_{12}$ exceeds $U_4$ while the potential that is not $W_{12}$ stays below 0.565, and reading (ii) holds if $W_{12}$ also exceeds $U_2$ (14.1 to 25.6 against 4.0 to 4.6 below). The solves (outer radius 3, 3000 cells; "held" is equation (5), "free" the core of amendment 1 with all three eigenvalues free):

| K | Core | $U_2$ | $U_4$ | $W_{12}$ | $W_{23}$ | $W_{\mathrm{pin}}$ | $\rho_{ii}$ | $\rho_i$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 300 | held | 4.272 | 13.578 | 14.135 | 0 | 0.0085 | 1.041 | 0.792 |
| 300 | free | 4.028 | 13.574 | 14.137 | 0.0029 | below $10^{-11}$ | 1.041 | 0.803 |
| 500 | held | 4.421 | 17.607 | 18.166 | 0 | 0.0066 | 1.032 | 0.825 |
| 500 | free | 4.177 | 17.604 | 18.167 | 0.0024 | below $10^{-11}$ | 1.032 | 0.834 |
| 1000 | held | 4.622 | 25.012 | 25.573 | 0 | 0.0046 | 1.022 | 0.863 |
| 1000 | free | 4.377 | 25.010 | 25.573 | 0.0018 | below $10^{-11}$ | 1.023 | 0.870 |

The left side of (9) read 0.5570 to 0.5609 (held) and 0.5628 to 0.5638 (free), as (9) gives (the audit of this amendment read 0.557 to 0.564 with its own solve); an outer radius of 1.5 moves $\rho_{ii}$ by less than 0.001, and 6000 cells change nothing at the printed digits. **So (ii) holds on a relaxed straight core at all three K by 2.2 to 4.1 percent, within a few percent of a tie:** the margin is fixed near 0.56 while $U_4$ grows with K. The author's straight-core check stands for $W_{12}$ alone at that margin (a point for the results post, § V). It is a relaxed continuum line with a core of 0.07 to 0.09 (fact 8), not a lattice closure at its onset.

**The other two cases, under (ii), on the states the path rows start from.** The edits of cases (2) and (3) of amendment 3 § IV (the top gap scaled by $\min(d / a, 1)$ within a ball of radius $a$, $\lambda_2$, $\lambda_3$ and the frame held; no relaxation) on the six ends of stage S2 at their own K, $\rho_{ii}$:

| Edit | $a$ | $N$ = 96: K = 300, 500, 1000 | $N$ = 144: K = 300, 500, 1000 |
| --- | --- | --- | --- |
| a point in the vacuum region, centred on the node nearest to 4.6 from the centre along $\pm x$, $+y$, $+z$ | $h$ | 2.05 to 2.22; 2.82 to 3.71; 5.16 to 7.42 | 0.84 to 0.98; 1.17 to 1.63; 2.14 to 3.27 |
| at the node of least $h$ in the texture's core | $h$ | 0.098; 0.170; 0.342 | 0.041; 0.072; 0.145 |
| the same | $2 h$ | 1.51; 2.19; 4.09 | 0.50; 0.77; 1.48 |
| the same | $3 h$ | 7.25; 8.12; 14.15 | 1.31; 1.95; 3.68 |

A point closure of one spacing in the vacuum region reads MET on every end but K = 300 at $N$ = 144 (NOT MET by 2 to 16 percent); one at the core's least gap reads NOT MET at one spacing and MET at three on every end. **At one spacing the placement against the nodes decides the word:** the same edit of the vacuum region centred on the exact point, off the nodes, reads 4.81 to 4.88 at K = 300, $N$ = 144 (MET) and 7.3 to 33 on the other ends (the audit of this amendment). **Either word is reachable on the rows' own image 0, and which one is set by the size of the closing core against the spacing and by where it sits, against the texture and against the nodes** (the sentence of amendment 3 § IV, kept). No threshold is added to $\rho_{ii}$: no probe gives it a noise model on a path image, and the printed ratio shows a word decided by a few percent as such.

### II. Part b of OW64-2, and the K of the path rows

The author: "Keep your default: all three, lowest first."; on part b: "Record it as untested here rather than reorder for it. The lowest $K$ has the largest core, so it is the most informative row for the budget." § III of amendment 3 stands unchanged: print path rows at K = 300, 500 and 1000, two grids each, queued from K = 300 and cut from K = 1000. **Part b keeps its words**; beside LATTICE-LIMITED, NOT RESOLVED and NOT RESOLVED, POINT CORE the record states "the prediction of a $K^{-1/4}$ ratio is untested on these grids". The threshold stays one spacing on $\rho_t$, from the author's words of 2026-12-03 ("read the ratio only where the core is at least one spacing"). The later remark that the ratio "needs a finer grid at" K = 300 and 500 "(cores of at least 1.25 spacings)" names a later row, not planned here. Read as a design half-gap radius (the plan's reading), 1.25 spacings on half-width 6 need, by fact 8, $N$ = 164 at K = 300 and 186 at K = 500; read as the gate on $\rho_t$ (§ 4, a design ratio of 1.5), 197 and 223.

### III. The Hessian print (the rows HE)

The author: "One optional print would separate the two cheaply: the lowest eigenvalue of the lattice Hessian at one end per $K$ (a few Lanczos steps on Hessian-vector products). A positive value would make "holds" a minimum on that grid; a negative one names the unstable direction. If you add it, take it as a print with no bar, as with the smoothness read." The print has no bar, gives no word to any row, and leaves HOLDS and HOLDS AT K as they stand.

**(1) The operator.** With $m$ the free components (the six components of $M$ at the interior nodes, in the order the minimizer moved them, $(00, 01, 02, 11, 12, 22)$) and $E$ equation (1) with (2):

```math
H_{ab} = \frac{\partial^2 E}{\partial m_a \partial m_b} , \qquad H v = \omega^2 G v , \qquad G = h^3 \bigoplus_n A_n , \qquad T(\dot m) = \frac{1}{2} \dot m^{\mathsf T} G \dot m \qquad (10)
```

$A_n$ is the 6 × 6 matrix of the time part of § 2 at node $n$ (`a_field` of [`m5_47_evolve.py`](../scripts/m5_47_evolve.py) with $L_1 \to c_2$, $\kappa \to c_4$ on the averaged weights), so $\mathrm{d}m^{\mathsf T} G \ \mathrm{d}m = 2T(\mathrm{d}M)$ is the metric of § 6 (a). $\omega^2$ is the squared angular frequency of a small oscillation about the end in the time of § 2 (lattice units; in the vacuum a rotation wave of wave number $k$ has $\omega^2 = k^2$). **The sign does not depend on the inner product:** by Sylvester's law of inertia the numbers of negative, zero and positive eigenvalues are those of $H$ for every positive definite $G$, so the counting of the off-diagonal components never sets the sign (the proposal this amendment started from took the metric for that reason). The metric sets the magnitudes, the vectors, the residual norm and the overlaps of (4); $G$ of § 2 is taken so that the print and the paths share one metric and the number is a squared frequency. The minimizer moved the raw components under its own quasi-Newton metric; a change of linear coordinates leaves $H$ the same bilinear form. The ends are not exact stationary points (largest gradient density $4.2 \times 10^{-3}$ to $4.6 \times 10^{-2}$), so the print gives, with every label, $\lVert g \rVert_{G^{-1}} = (g^{\mathsf T} G^{-1} g)^{1/2}$ (the audit of this amendment read $6.6 \times 10^{-4}$ to $1.1 \times 10^{-3}$ on four of the ends) and, beside each vector of negative curvature, $g^{\mathsf T} v$ and $\lvert g^{\mathsf T} v \rvert / \lvert \omega^2 \rvert$. Every statement of the print is about the Hessian at the end, not at a stationary point near it ((5)).

**(2) The products.** Central differences of the gradient of `Soft.evaluate` ([`m5_64_energy.py`](../scripts/m5_64_energy.py)), $\delta$ the largest change of a component:

```math
H v \approx \frac{\nabla E(m + \epsilon v) - \nabla E(m - \epsilon v)}{2 \epsilon} , \qquad \epsilon = \frac{\delta}{\max_a \lvert v_a \rvert} , \qquad \delta = 10^{-6} \qquad (11)
```

At plan time, on each of the six ends, seven $G$-unit test vectors (two white, two smoothed over three spacings, the three translation vectors of (4); generator 64041) at $\delta$ from $10^{-2}$ to $10^{-7}$:

| Read | PB300-96 | PB500-96 | PA1000-96 | PB300-144 | PB500-144 | PA1000-144 |
| --- | --- | --- | --- | --- | --- | --- |
| Largest $\lvert u^{\mathsf T} H v - v^{\mathsf T} H u \rvert$, $\delta = 10^{-2}$ | $9.7 \times 10^{-3}$ | $1.7 \times 10^{-2}$ | $3.5 \times 10^{-2}$ | $3.5 \times 10^{-3}$ | $5.0 \times 10^{-3}$ | $9.3 \times 10^{-3}$ |
| the same, $\delta = 10^{-4}$ | $9.7 \times 10^{-7}$ | $1.7 \times 10^{-6}$ | $3.5 \times 10^{-6}$ | $3.5 \times 10^{-7}$ | $5.0 \times 10^{-7}$ | $9.3 \times 10^{-7}$ |
| the same, $\delta = 10^{-6}$ | $9.7 \times 10^{-10}$ | $1.4 \times 10^{-9}$ | $2.2 \times 10^{-9}$ | $2.8 \times 10^{-10}$ | $6.6 \times 10^{-10}$ | $1.9 \times 10^{-9}$ |
| the same, $\delta = 10^{-7}$ | $9.1 \times 10^{-9}$ | $1.0 \times 10^{-8}$ | $2.5 \times 10^{-8}$ | $4.8 \times 10^{-9}$ | $4.2 \times 10^{-9}$ | $9.4 \times 10^{-9}$ |
| Floor $\varphi$ | $1.3 \times 10^{-7}$ | $2.4 \times 10^{-7}$ | $5.2 \times 10^{-7}$ | $1.3 \times 10^{-7}$ | $2.5 \times 10^{-7}$ | $5.3 \times 10^{-7}$ |
| Vector noise $\nu$ | $1.6 \times 10^{-6}$ | $2.6 \times 10^{-6}$ | $5.1 \times 10^{-6}$ | $1.4 \times 10^{-6}$ | $2.3 \times 10^{-6}$ | $4.5 \times 10^{-6}$ |

The asymmetry falls by 100 per decade of $\delta$ (the truncation of (11)) down to $10^{-6}$ and rises at $10^{-7}$ (rounding): $\delta = 10^{-6}$ is taken. **The floor** $\varphi$ of an end is the largest, over the three translation vectors, of $\lvert R(10^{-6}) - R(10^{-5}) \rvert$, $\lvert R(10^{-6}) - R(10^{-7}) \rvert$ and their mutual asymmetry at $10^{-6}$ ($R$ the Rayleigh quotient at that step); it carries the truncation of the larger step, so it over-estimates the error at $10^{-6}$. The vector noise $\nu$ is the largest $\lVert H v (10^{-5}) - H v (10^{-6}) \rVert_{G^{-1}}$ over the smooth and translation vectors. A value with $\lvert \omega^2 \rvert \le 10 \varphi$ is not told from zero. **Against a matrix built another way** (toy grid of 12 nodes, K = 300): the matrix built column by column from (11) against second differences of the energy alone (Richardson-corrected steps $10^{-4}$ and $2 \times 10^{-4}$) at 200 random entries, 40 diagonal, differs by at most $4.1 \times 10^{-8}$ (the vacuum, a twisted vacuum) and $1.6 \times 10^{-6}$ (a texture) of the larger diagonal entry, and is symmetric to $10^{-10}$ of its largest entry.

**(3) The solver and its end rule.** LOBPCG (`scipy.sparse.linalg.lobpcg`), a block method, on the standard form of (10): with $L_n L_n^{\mathsf T} = h^3 A_n$ per node and $u = L^{\mathsf T} m$, the operator $L^{-1} H L^{-\mathsf T}$ has the eigenvalues $\omega^2$, and the Euclidean residual of $u$ is the $G^{-1}$-norm residual of (10). **The preconditioner has two sectors,** split in each node's eigenframe: on the three eigenvalue components, the inverse of $h^3 H_\lambda$ of equation (6) (the stiffness of amendment 3 § I); on the three rotation components, the inverse of the quadratic gradient term's Hessian (the lattice Laplacian with held faces, solved exactly by a sine transform), projected back on that sector. Plain Lanczos is not used: the spectrum is stiff (largest eigenvalue $1.8 \times 10^4$ to $5.8 \times 10^4$ against translation quotients of 0.069 to 0.40, (4)), and on the toy grid of 12 nodes LOBPCG without a preconditioner had not converged after 400 iterations (residuals $3 \times 10^{-2}$ to $4 \times 10^{-1}$ on the vacuum and a twisted vacuum), with the node-block stiffness of § I alone it needed 78 to 193 iterations, with the two sectors 21 to 40 (the vacuum, a twisted vacuum) and 138 to 154 (a texture with negative directions).

| Item | Rule | Basis |
| --- | --- | --- |
| Pairs | a block of 12 vectors; the lowest 8 Ritz pairs read | three translations, three rotations and two more, so that a soft mode is never the only pair read |
| Starts | run A: the six reference vectors of (4) and six random vectors (generator 6408); run B: twelve random vectors (generator 6409) | two independent starts, the soft directions in one |
| End rule of a run | CONVERGED when each of the lowest 8 Ritz pairs has a residual of at most $\tau = 10^{-4}$, recomputed for the stored vectors with fresh products; until then the run goes on from its current block | a Ritz value with residual $r$ lies within $\lVert r \rVert$ of an eigenvalue; $\tau$ is about twenty times the largest $\nu$ and about a two-thousandth of the box's lowest rotation mode (0.2056, H1); it has no basis against the lowest eigenvalue of an end, which is not known; the solver's own stop is not the rule (on a twisted vacuum it stopped with three of the 8 residuals at 1.2 to $3.2 \times 10^{-4}$) |
| Agreement | the lowest values of runs A and B within $2 \tau$ | a lowest mode missed by one start |
| Cap | 250 iterations per run, at most 3000 products | at 48 nodes the vacuum and a twisted vacuum met $\tau$ in 23 to 30 iterations (about 250 products); two unrelaxed textures (the kit's seed, and the same with a quarter of its turn) ran to 250, their negative values (the lowest $-30.25$ and $-11.07$) read from the first iterations. No texture with a positive Hessian was at hand at plan time (a relaxed one needs a descent), so the cap has no basis on the rows and NOT CONVERGED AT CAP is a likely label on each of them; the blocks of a capped run are stored |

**What a value shows.** A Ritz value is a Rayleigh quotient of its vector, so at every step it lies at or above the least eigenvalue: a value below $-10 \varphi$, recomputed for its stored vector at $\delta = 10^{-6}$ and $10^{-5}$, shows a direction of negative curvature whatever the number of steps. A converged positive lowest value shows an eigenvalue within $\tau$ of it, not that none lies lower: a mode with a negligible component in both start blocks can be missed. The two starts and the soft directions in run A are a guard, not a proof. A run at its cap still prints its Ritz values with their residuals: each is an upper bound on the least eigenvalue, and an eigenvalue lies within $\lVert r \rVert$ of each.

**(4) The directions that cost little.** A localized texture in a box has three translations and, since its biaxial frame is not invariant under spatial rotations of the texture, three rotations; with the held faces of a cube both cost the box and the lattice. Reference vectors, by the task's central difference on the interior nodes: $t_i = \partial_i M$, and $r_k = \epsilon_{kab} (x_a - c_a) \partial_b M$ about the energy centroid $c$ of § 3 (h). For each of the lowest 8 Ritz vectors $u$ ($G$-unit) the print gives $o_t = \lVert P_t u \rVert_G^2$ and $o_r = \lVert P_r u \rVert_G^2$, $P_t$ and $P_r$ the $G$-orthogonal projectors on the two spans. **Class:** TRANSLATION-LIKE if $o_t \ge 0.5$; ROTATION-LIKE if $o_r \ge 0.5$ and not translation-like; OTHER otherwise (0.5: most of the $G$-norm in the span; the plan's choice, controlled by H4). The spans are nearly orthogonal (on the kit's seed at 48 nodes the cosines of their principal angles are 0.195, 0.189, 0.108). **The scale at plan time** (the quotients of the translation vectors in $\omega^2$; those of the rotation vectors on the real ends were not read):

| End | $t_x$ | $t_y$ | $t_z$ | Floor $\varphi$ | Largest Eigenvalue, 30 Power Steps |
| --- | --- | --- | --- | --- | --- |
| PB300-96 | 0.0761 | 0.1976 | 0.1065 | $1.3 \times 10^{-7}$ | $1.76 \times 10^4$ |
| PB500-96 | 0.0979 | 0.2565 | 0.1373 | $2.4 \times 10^{-7}$ | $2.90 \times 10^4$ |
| PA1000-96 | 0.1447 | 0.3983 | 0.1999 | $5.2 \times 10^{-7}$ | $5.75 \times 10^4$ |
| PB300-144 | 0.0694 | 0.1556 | 0.1020 | $1.3 \times 10^{-7}$ | $1.83 \times 10^4$ |
| PB500-144 | 0.0828 | 0.1891 | 0.1221 | $2.5 \times 10^{-7}$ | $2.96 \times 10^4$ |
| PA1000-144 | 0.0967 | 0.2289 | 0.1414 | $5.3 \times 10^{-7}$ | $5.81 \times 10^4$ |

Each quotient bounds the least eigenvalue of its end from above and shows nothing of how stiff the soft modes are: the raw difference $\partial_i M$ pays for its tails at the held faces. With the vectors windowed to zero between radius 4 and 5.9, the audit of this amendment read 0.048, 0.134 and 0.060 on PB300-96, against 0.0761, 0.1976 and 0.1065. None of the eighteen quotients of the table is negative; whether a soft eigenvalue lies near the floor is not known.

**(5) A negative direction.** For each Ritz vector of class OTHER whose recomputed quotient is below $-10 \varphi$, the print gives: its value and $g^{\mathsf T} v$; its overlaps; its weight per node $\lVert u_n \rVert^2$, the weight's centroid, its root-mean-square radius, the centroid's distance from the energy centroid and the share of the weight within $r_E$ of it; and the reads of § 3 on $m \pm a v$ at the two amplitudes whose largest component change is 0.01 and 0.05 (the energy change against $\frac{1}{2} a^2 \omega^2$, $h_{\min}$, the least $g_{23}$, the Hopf read, the slip counts, the closure read). No descent is run along it. **What each outcome licenses.** The ends are not stationary ((1)), so each statement is about the Hessian at the end. A negative direction of class OTHER says that the lattice functional curves downward along that vector at the end, on that grid at that K. It does not say that a stationary point near the end is a saddle (the threshold $-10 \varphi$ is set against the noise of the products, not against the gradient, and $\lvert g^{\mathsf T} v \rvert / \lvert \omega^2 \rvert$ is printed for that reason), and it says nothing of where a descent along the vector would lead, B = 0 included. No negative value with the end rule met says that, within the floor and the caveat of (3), the Hessian at the end is positive definite. The quadratic model then puts a stationary point within the $G$-distance $d = \lVert g \rVert_{G^{-1}} / \omega^2_{\min}$ of the end, a minimum if the Hessian stays positive over that distance, which the print does not test; $d$ is printed in $G$-units and in units of $h \lVert t_x \rVert_G$, the $G$-length of a shift of the texture by one spacing. Neither changes HOLDS or HOLDS AT K, gives a word to a row, or says anything of the continuum or of the model's branch.

**(6) The labels**, one per end, by the first test that holds:

| Test | Condition | Label | Reached By |
| --- | --- | --- | --- |
| 1 | the print did not start (H1 or H2 not met, or the wall cap passed before its first product) | NOT RUN | a guard |
| 2 | H3 not met on that end | PRODUCTS NOT CONTROLLED | a guard (H3 was met on all six ends at plan time by the same products, § IV) |
| 3 | a vector of class OTHER with a recomputed quotient below $-10 \varphi$, in either run | NEGATIVE DIRECTION | a Hessian with a negative direction away from the soft directions (the textures of H2 and at 48 nodes) |
| 4 | H4 not met on that end, and a vector with a recomputed quotient below $-10 \varphi$, in either run | NEGATIVE DIRECTION, CLASS NOT READ | a guard: the sign does not depend on the class |
| 5 | vectors with quotients below $-10 \varphi$, all TRANSLATION-LIKE or ROTATION-LIKE | NEGATIVE ALONG SOFT DIRECTIONS ONLY | a texture near an energy maximum against the nodes; not excluded (the quotients of (4) are upper bounds) |
| 6 | cut at the wall cap, no value of tests 3 to 5 | CUT | the cap |
| 7 | both runs CONVERGED, their lowest values within $2 \tau$, the lowest above $\tau$ | NO NEGATIVE DIRECTION, CONVERGED: "within the floor of the products and the end rule, the Hessian of the lattice functional at the end is positive definite on this grid at this K; a mode absent from both starts can be missed; the end is not stationary, and the distance $d$ of (5) is printed beside" | an end with a positive Hessian (at plan time the vacuum and the twisted vacuum; no texture) |
| 8 | a run at its cap without meeting the end rule, no value of tests 3 to 5 | NOT CONVERGED AT CAP | likely on every row: the cap has no basis on a texture ((3)) |
| 9 | any other case (the runs disagree; the lowest converged value between $-10 \varphi$ and $\tau$) | no label | a guard |

No label is a word of §§ 5 and 6 or of amendments 1 to 3. Printed with every label: both runs' lowest 8 values, residuals, overlaps and classes, the products used, $\varphi$, $\nu$ and the largest eigenvalue's estimate.

**(7) The controls** (§ 7: a control not met after three tries means no read from the instrument it guards):

| Control | Input | Known Answer And Threshold | The Input That Fails It | It Guards |
| --- | --- | --- | --- | --- |
| H1, the vacuum | $\Lambda$ uniform at $N$ = 96, K = 300, runs A and B (A with twelve random vectors: the references vanish) | the lowest three (the frame rotations, stiff only through the lattice Laplacian with held faces) equal $\frac{12}{h^2} \sin^2 \frac{\pi}{2 (N - 1)}$, 0.2055980, and the next level $\frac{4}{h^2} \big[ \sin^2 \frac{\pi}{N - 1} + 2 \sin^2 \frac{\pi}{2 (N - 1)} \big]$, 0.4111211, to $10^{-5}$ relative, both runs CONVERGED (plan time: the full spectra on toy grids of 8 and 12 nodes within $10^{-6}$; the solver at 48 nodes CONVERGED in 23 and 26 iterations, the lowest three within $4.3 \times 10^{-7}$) | the metric without the factor 2 of the off-diagonal components: the rotation modes read twice their value (plan time, 8 nodes: 0.404377 against 0.202189) | every row HE |
| H2, the solver on toys | 12 nodes, K = 300: (a) the vacuum turned about $z$ by $0.3 \ e^{-(r / 1.8)^2}$ (half-width 6); (b) the kit's profile, compact radius 2.1, half-width 3; the full matrix of (2) and its full eigen-solve | (a) no negative value (plan time: lowest 0.203352, twice); (b) at least one (plan time: eight, the lowest $-1.167502$); the lowest five of both runs within $10^{-6}$ of the full solve at a residual bound of $10^{-7}$ (plan time: $1.2 \times 10^{-7}$ and $1.7 \times 10^{-9}$) | no preconditioner, 400 iterations: not converged, errors up to $10^{-2}$ on (a) | the solver; tests 3, 7, 8 |
| H3, the products | each end: the seven test vectors of (2) at $\delta = 10^{-5}$, $10^{-6}$, $10^{-7}$ | $\varphi \le 10^{-5}$ and $\nu \le 10^{-5}$ (plan time: the table of (2)) | $\delta = 10^{-2}$: translation quotients moved by up to 0.52 | that row |
| H4, the classes | each end: $\sqrt{o} \ \hat t + \sqrt{1 - o} \ w$ and $\sqrt{o} \ \hat r + \sqrt{1 - o} \ w$ with $\hat t$, $\hat r$ $G$-unit in the spans and $w$ $G$-orthogonal to both (smoothed random, generator 6410), $o$ = 0.8 and 0.2 | overlaps equal to $o$ within $10^{-10}$; classes TRANSLATION-LIKE, OTHER, ROTATION-LIKE, OTHER (plan time on the kit's seed at 48 nodes: to $10^{-14}$, all four right) | the spans orthonormalized in the raw six components: 0.46 and 0.42 for a built 0.8, read OTHER | tests 3 and 5 |

A failed H1 or H2: no row HE runs (NOT RUN). A failed H3 on an end: PRODUCTS NOT CONTROLLED. A failed H4 on an end: no class is read there; a quotient below $-10 \varphi$ then reads test 4, and tests 3 and 5 are not reached.

**(8) The rows.** The author asks for one end per K:

| Row | End | K | N | Place In The Queue |
| --- | --- | --- | --- | --- |
| HE300-96 | the end of PB300-96 | 300 | 96 | first |
| HE500-96 | the end of PB500-96 | 500 | 96 | second |
| HE1000-96 | the stored end of S1000-96 (read by PA1000-96) | 1000 | 96 | third |

**The cost** in the units of § 12 (a product is two evaluations of equation (1) with its gradient): a row at its cap, about 6000 products, is $1.2 \times 10^4 N^3$ node-evaluations, $1.1 \times 10^{10}$ at 96 (one static row at its cap); H3, H4, the reads of (5) and the checks of the end rule (8 products each) add under 100 products. The three rows, about $3.2 \times 10^{10}$, are under 1 percent of the six print path rows at their caps ($1.2 \times 10^{13}$, § 12). **The ends at 144 nodes are left out:** the author asks for one end per K, a row there costs $3.6 \times 10^{10}$ and about 32 GB (extrapolated, (9)), and a path row takes the whole pool of § 12, so such a row could run only ahead of every path row. Those ends are image 0 of the path rows at 144 and their cores are the larger; a later amendment can add them.

**(9) Order, go, cap.** The rows HE are the first unit of the go of the path stage. Queue: H1 and H2 (beside P1 to P5, C9 and history (3) of A2, D1); then the three rows HE at once, each after H3 and H4 on its end; then the path rows in the order of amendment 3 § III. The first path row starts when the three rows HE have ended (each run is capped, so each row ends) or been cut, whatever their labels: the print is no gate on the path rows. A failed H1 or H2 gives NOT RUN to the three rows, and the path rows start. The wall cap fixed at the go covers the rows HE; a row HE cut at it reads CUT. **Parallel shape:** one single-threaded process per row (run A, then run B), three at once, 3 of the 12 slots; no row HE overlaps a path row. **Memory** (the LOBPCG blocks, about six blocks of 12 vectors of $6 (N - 2)^3$ values, the metric's factors and the gradient's buffers): read at plan time about 2.5 GB at 48 nodes and 10 GB at 96 per process, about 30 GB for the three; the sum stays below the ceiling fixed at the go (§ 12). Nothing needs a human decision mid-run.

**(10) What the path stage reuses.** § 6 (b) takes FIRE's largest step from "the largest eigenvalue of the second derivative at image 0 by 30 products of central gradient differences". FIRE moves the raw six components with unit mass, so that number is the largest eigenvalue of $H$ in their Euclidean product, not an $\omega^2$ of (10). The products of (11) serve § 6 (b) unchanged. The 30-step power estimate in the Euclidean product is a routine of the new script with its start vector fixed (generator 6411), and each path row runs it on its own image 0. Plan time, from the probes' start: 295, 291, 477 at K = 300, 500, 1000 on 96 nodes; 184, 172, 190 on 144; from another start the audit of this amendment read 286 at K = 300 on 96 nodes, still rising by 0.25 percent a step. Such an estimate lies below the largest eigenvalue and depends on its start by a few percent, so the step of § 6 (b) is slightly long, as § 6 (b) is frozen.

**Which functions change.** A new script `m5_64_hessian.py`: the products of (11); the metric of (10) through `m5_47_evolve.a_field` (imported unchanged); the standard form, the preconditioner and the two runs; the reference vectors, overlaps and classes; the reads of (5) through `m5_64_reads.read_state` and `texture` (unchanged); the labels; H1 to H4; the Euclidean power estimate. `m5_64_report.py` gains `hessian_labels`. The path script `m5_64_path.py` imports the products and the power estimate from it. No function of stages S and S2 changes.

### IV. Which sentences this amendment replaces

| Section | Old Rule | New Rule |
| --- | --- | --- |
| Amendment 3 § IV, part a, tests 5 to 7 | MET if (i) and (ii); NOT MET if neither; READINGS DISAGREE if one | MET if (ii) with a positive $\Delta_{W_{12}}$, NOT MET if not; (i), $\rho_{ii}$, $\rho_i$ and the largest of the five changes printed (§ I) |
| Amendment 3 § IV, case (1) | "a resolved line reads READINGS DISAGREE, fixed in advance" | a relaxed resolved line reads MET by 2.2 to 4.1 percent, with reading (i) false (§ I) |
| Amendment 3 § IV, "Open to the author" | defaults: MET needs both; every K that holds, the lowest first | ruled: (ii), (i) printed; all three K, the lowest first (§§ I, II) |
| Amendment 3 § IV, part b | the words | the words, and "untested on these grids" beside LATTICE-LIMITED, NOT RESOLVED, NOT RESOLVED, POINT CORE (§ II) |
| § 6 (b), the largest eigenvalue | "by 30 products of central gradient differences" | the products of (11); the estimate by the seeded routine of § III (10), run by each path row on its image 0 |
| § 7 | C1 to C10, P1 to P5 | plus H1 to H4 (§ III (7)) |
| § 8 | OW64-2 part a on (i) and (ii) | part a on (ii); the print gives no word and no score |
| § 11, blindspot, "Unvalidated instrument" | the guards listed | plus the print's products, solver and classes: H1 to H4 |
| § 11, blindspot, "A check that cannot fail" | the checks listed | plus H3: on these ends it repeats products read at plan time, so it guards the script of record against the probes, not the ends |
| § 12 and amendment 3 § V, the queue | stage P on its own go | the rows HE first in the go of the path stage, then the path rows (§ III (9)) |

### V. What was known, what is not blind, deviations, not computed, open to the author

**Known when this was written:** the plan, amendments 1 to 3, the records of stages S and S2, the author's answer of 2026-12-04, and the probes of §§ I and III. On the real ends of stage S2: the energy and its five terms on the ends and on synthetic edits of them (§ I); the products of the step scan (seven vectors, six steps), the 30-step power estimates in both products and the quotients of the three translation vectors (§ III (2), (4)). **Not blind:** $\delta$, the floor's definition, the thresholds of H3 and $\tau$ were fixed after those products were read; every end meets H3 at plan time, and every end is known to have an eigenvalue at or below its least translation quotient (0.069 to 0.145; at or below 0.048 on PB300-96 by the windowed vectors of the audit). § I was restated after the point-closure ratios on the six ends were read; no word of part a uses them. **Not known:** any Ritz value on a stored end, the lowest eigenvalue of any end and its sign; the rotation quotients on the real ends; how stiff the soft modes are; whether the end rule can be met on a texture within the cap.

**Deviations.** None at the plan. The proposal this amendment started from took the metric of § 2 so that the sign would not depend on the counting of the off-diagonal components; the sign never depends on it (§ III (1)), and the metric is kept for the reasons given there.

**Not computed.** The lowest eigenvalue of any stored end (it is the print); the rows HE at 144 nodes; the Hessian at a stationary point (the ends are not stationary); a lower bound on it (Temple or Lehmann bounds need a gap estimate the print does not have); the rotation quotients on the real ends; any descent, path or dynamics; the finer grid of part b; the continuum Hessian; any number in physical units.

**Open to the author.** Nothing has to be asked before the run. For the results post of the path stage: (1) reading (ii) holds on a relaxed straight core by 2.2 to 4.1 percent ($\rho_{ii}$ = 1.022 to 1.041), its margin fixed near 0.56 by equation (9) while $U_4$ grows with K, so the straight-core check the author cites stands for $W_{12}$ alone at that margin; (2) under (ii) a point closure of one spacing in the vacuum region reads NOT MET at K = 300 on 144 nodes when centred on a node and MET when centred off the nodes, and MET on the other ends either way: at that size the placement against the nodes decides the word; (3) the print's operator, metric and labels, with the sentence of test 7 beside any positive Hessian it reports.
