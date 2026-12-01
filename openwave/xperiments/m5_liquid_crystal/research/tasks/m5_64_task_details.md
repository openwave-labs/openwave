# M5.64: the gap-closing barrier of a B = 1 texture on the real frame

> Opened 2026-11-30 from the author's posts of that day on discussion #186: the release of capstone 5.0 ([discussioncomment-20035493](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20035493), 19:43 UTC), which names the barrier as a place "Where your stacks could decide fastest", and the answer to the interim post of M5.62 ([discussioncomment-20036120](https://github.com/vantasnerdan/substrate-framework/discussions/186#discussioncomment-20036120), 20:17 UTC), which puts it first after that task and gives it a form that can be coded. Roadmap row: [`m5_roadmap.md`](../m5_roadmap.md). Thread record: [`m5_32_convo.md`](m5_32_convo.md).

**Status: a stub.** No plan was written when this document was opened; nothing runs before a plan, its audit and the user's go.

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
| What the number means | "A classical unwinding alone is not a decay"; "Your barrier numbers are therefore lower bounds on the decay action, not its value." | a limit every record of this task states: the action of a path is a lower bound on a decay action, with a lepton part not computed |
| No Gauss law for B | "This is a consistency point, not a request to compute anything." | nothing |

The capstone section sorts two readings of which frame carries B and calls the 3×3 reading, the one this task computes in, "a weak branch" kept "until its orientations are relaxed"; that is the author's reading of other data and changes no item of the ask.
