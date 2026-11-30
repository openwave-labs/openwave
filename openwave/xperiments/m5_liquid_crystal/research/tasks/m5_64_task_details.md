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
